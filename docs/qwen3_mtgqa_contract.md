# Qwen3-VL-8B × MT-GQA: ReComp / FullLoad / HyperInfer / Ours 실행 계약

작성 2026-12-07. 실행 전에 동결한다. 드라이버의 freeze 단계가 이 문서의 SHA-256을 `config.json`에 기록하고, 모든 요청 단계가 시작할 때 이 문서와 소스 파일의 SHA-256을 다시 확인한다.

## 1. 범위

- 세 번째 모델 `Qwen/Qwen3-VL-8B-Instruct`를 MT-GQA(398장 / 4,061대화 × 3턴)에서 네 방법으로 잰다: ReComp, FullLoad, HyperInfer, Ours.
- IMPRESS는 gate와 DEV 40장 파일럿에서만 돌린다(HyperInfer 검증용, 파일럿 표의 참고 행).
- 측정 보고다. GO/NO-GO 판정은 없다. 보고서의 방법 이름은 ReComp, FullLoad, IMPRESS, HyperInfer, Ours만 쓴다.
- 기존 코드·결과는 고치지 않는다. 새 파일만 추가한다. 예외는 지시된 한 곳: `docs/hyperinfer_port_contract.md`에 "GQA 적응" 행(w) 추가.
- ConvBench, MT-VQA는 이 실행의 대상이 아니다.

## 2. 환경과 참조

- 환경: `mllm_ft` (python 3.10, transformers 4.57.6, torch 2.5.1+cu121, bitsandbytes 0.49.2), RTX 4090 1장. 환경은 바꾸지 않았다.
- 모델: `Qwen/Qwen3-VL-8B-Instruct`, revision `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`(고정), NF4 double-quant, compute BF16, decoder와 ViT 모두 eager attention, 모든 가중치 GPU.
- 0단계 결과: `results/qwen3_stage0_20261207T105653Z/stage0.json` (`scripts/266_qwen3_stage0.py`).
- HyperInfer·IMPRESS의 기준: README §49 구현(`mmimpress/impress_official.py`, `mmimpress/hyperinfer_v2.py`), 공개 코드 https://github.com/ISCS-ZJU/HyperInfer commit `91df7a2fc12581c6780a6485c5b50e7fd9ef9d0e`, 원본 대조표 `docs/hyperinfer_port_contract.md`.
- Ours의 기준: README §51의 Ours(image-only VisionZip 중요도, 균등 25%, 원래 토큰 순서, packed store, 비동기 읽기). PyramidKV 배분 없음.
- 데이터: `data/mt_gqa/dialogues.json` (SHA-256 `2c47cfad…4224`). gate 4장(49대화), DEV 40장(378대화), main 398장(4,061대화)의 구성은 LLaVA 본실험(`runs/mt_gqa_main_v2_20261124T051939Z/manifest.json`)과 같다.

## 3. 0단계 확인 결과 (구현 전에 보고한 내용)

1. **로드·생성.** NF4 / eager attention으로 로드되고 생성된다(로드 후 6.4 GB, 최대 8.1 GB). 막히는 항목 없음.
2. **head 구조.** decoder 36 layer, query head 32, KV head 8, head dim 128. grouped-query attention: `repeat_kv`가 KV head를 4번씩 반복하므로 query head h는 KV head h // 4의 key를 쓴다. **query head 0·1·2는 모두 KV head 0의 key를 쓴다**(모델 코드 + 표식 텐서 + 모델 attention 재계산으로 확인). q와 k는 head별 RMSNorm(`q_norm`, `k_norm`)을 거친 뒤 RoPE를 받는다. 토큰당 KV: layer당 K 2,048 B + V 2,048 B, 36 layer 합 147,456 B (LLaVA 524,288 B).
3. **이미지 전처리.** processor 기본값은 min/max pixels 65,536 / 16,777,216(64–16,384 토큰). 본실험은 Qwen2.5-VL 포팅과 같은 256–1024 토큰 범위가 되도록 **min_pixels 262,144, max_pixels 1,048,576**(토큰 하나 = 32×32 px)으로 둔다. MT-GQA 398장의 N: 기본값 min 96 / 중앙 260 / 평균 267.5 / 최대 400, 본실험 설정 min 260 / 중앙 280 / 평균 282.7 / 최대 400.
4. **DeepStack.** `pixel_values`가 있을 때만 ViT 중간 feature가 decoder layer 0·1·2 출력의 이미지 위치에 더해진다. 캐시를 쓰는 요청은 입력에 이미지 토큰이 없으므로 DeepStack 항이 0번 호출된다. DeepStack의 효과는 저장된 prefix K/V에 이미 들어 있다(layer 1 이후의 K/V는 DeepStack이 더해진 hidden state에서 계산됨).
5. **interleaved MRoPE.** cache의 key는 회전 후 값이다. prefix의 logical position은 요청과 무관하게 같고, suffix는 `[이미지 앞 텍스트 수] + max(grid h, grid w) + 1`부터 1차원 텍스트 위치를 받는다(모델의 `get_rope_index`와 대조, 매 픽셀 요청에서 assert). 저장한 Visual KV를 원래 logical position 그대로 다시 쓴다 — Qwen2.5 경로와 같은 방식.
6. **중요도.** VisionZip 공식 레포(JIA-Lab-research/VisionZip, 최신 commit `8f86b55`)에는 Qwen3-VL용 코드가 없다(`Qwen2_5_VL`만 있음). 따라서 **`mmimpress/qwen25/vision.py`와 같은 정의**를 Qwen3-VL ViT에 적용한다: 마지막 ViT 블록(27번째)의 softmax 뒤 attention → head별로 query 행 합(받은 attention) → head 평균 → 2×2 merger 묶음 평균. Qwen3-VL ViT는 모든 블록이 전역 attention이라 window 순서 복원이 없다. 요청의 vision forward 한 번에서 읽는다(추가 forward 없음).

## 4. 방법

공통: prefix = `[이미지 앞 텍스트 | 이미지 토큰 N개 | <|vision_end|>]`. KV는 native BF16 비트 그대로 저장한다(16-bit 컨테이너, 변환 없음). 이미지 앞 텍스트의 K/V(`sys_kv.pt`)는 store를 열 때 GPU에 올려 둔다(LLaVA 포팅의 system 행과 같은 취급). `<|vision_end|>`는 LLaVA의 줄바꿈 토큰처럼 "항상 읽는 구분 토큰"으로 둔다(visual-local index N, 선택 후보도 예산도 아님).

| 방법 | T1 | T2–T3 |
|---|---|---|
| ReComp | 픽셀부터 계산 | 매 턴 픽셀부터 계산 (ViT + DeepStack + decoder) |
| FullLoad | 픽셀부터 계산, prefix KV 전체를 raster store에 저장 | Visual KV 전체를 layer 순서로 읽는다. worker 1개가 layer 0, 1, …의 K·V 블록을 계산보다 앞서 읽고(`LayerReadAhead`, 앞서 읽는 수 제한 없음), 각 layer의 hook이 자기 블록을 cache에 넣는다. mask 없음 |
| Ours | 픽셀부터 계산, image-only 중요도 상위 k = ceil(0.25·N)개 토큰(모든 layer 같은 k, 같은 토큰)과 `<|vision_end|>`의 K/V를 **원래 토큰 순서**로 packed 파일 하나에 저장 | packed 파일을 `preadv` 한 번으로 읽어(worker) 짧은 cache `[텍스트 | 선택 토큰 | vision_end]`를 만든다. hook·mask 없음. 질문을 쓰지 않는다 |
| HyperInfer | 픽셀부터 계산, T1 attention 통계와 함께 IMPRESS 배치 store에 저장 | 아래 |
| IMPRESS (gate·파일럿) | HyperInfer와 같은 store | HyperInfer에서 KV prefetch를 뺀 것(다음 layer probe key 미리 읽기는 있음) |

**HyperInfer / IMPRESS** — §49 구현을 그대로 쓴다. `mmimpress/qwen3/serve.py`의 selector는 `impress_official.OfficialImpressSelector`, `hyperinfer_v2.HyperInferSelector`의 하위 클래스이고, 선택(`select_tokens`), Jaccard, 투표, 저장 순서(`layer_order`), prefetch 작업(`run_prefetch_job`), 멈춤은 그 모듈의 함수를 그대로 부른다. Qwen3에 맞춘 것은 두 곳뿐이다.

- probe head = **query head 0·1·2** (공개 코드 `--sele-head 0 1 2`). hidden state → probe query/key 계산은 모델 순서대로: `input_layernorm` → `q_proj`/`k_proj` → head별 `q_norm`/`k_norm` → MRoPE. 세 probe head가 쓰는 key는 KV head 0의 key다.
- probe key 사본(`probe_k.bin`)에는 **KV head 0의 key만** 저장한다(토큰·layer당 256 B; MHA 모델이면 3 head분 768 B) + prefix 행 중요도 trailer(float32 3×(N+1)). → 원본 대조표 w행.
- 나머지는 §49와 같다: 전체 행(prefix 행은 T1에서 저장, suffix 행은 요청 때 계산) attention 열 합 중요도, head별 상위 25%(k = ceil(0.25·N)), 평균 pairwise Jaccard ≥ 0.3이면 투표로 k개 선택하고 나머지는 mask, 아니면 그 layer 전체를 mask 없이 사용, K/V 분리 파일, 64토큰 chunk, T1의 전체 head·전체 행 열 합으로 layer별 내림차순 재배치(`<|vision_end|>`가 맨 앞), 다음 layer probe key와 예측 chunk(K → V) prefetch, 현재 layer의 GPU 계산이 끝나면(`torch.cuda.synchronize()` 반환) 새 읽기를 시작하지 않음, 빠진 chunk만 동기 읽기.

store는 이미지마다 그 이미지 첫 대화의 T1에서 만든다(각 store 종류를 쓰는 arm 중 그 대화 순서에서 먼저 오는 arm의 T1 forward에서 capture). 이후 대화의 T2–T3는 그 store를 읽는다. 이미지가 끝나면 store를 지운다.

## 5. 공통 조건 (LLaVA 본실험과 같음)

- greedy, 생성 상한 16토큰, batch 1, seed 1234. EOS는 모델 generation config의 두 id.
- 프롬프트: chat template. system "You are a helpful assistant. Give concise factual answers.", 첫 user 턴에 이미지 + 질문, 질문 뒤에 "\nAnswer using a single word or short phrase."(Qwen2.5 포팅과 같음). 이전 턴은 실제 chat 턴으로 넣고, 답은 **그 방법 자신이 생성한 답**이다.
- T1은 모든 방법이 픽셀부터 계산한다.
- 저장 KV를 읽는 세 방법: 요청 전에 store의 모든 파일을 `posix_fadvise(DONTNEED)`로 page cache에서 내린다(타이머 밖, 파일은 쓸 때 fsync). 읽기는 미리 만들어 둔 worker thread 1개가 한다(host 메모리까지). GPU 복사와 cache 기록은 요청 thread가 한다.
- TTFT: 프롬프트 조립 직전(`factory()` 호출 직전)부터 첫 출력 토큰이 host에 올 때까지(`cuda.synchronize` 포함). ReComp와 T1은 이미지 파일 디코딩·전처리·ViT를 포함한다.
- 대화 안에서는 T1을 모든 arm, 그다음 T2를 모든 arm, T3를 모든 arm 순으로 돌리고, arm 순서는 대화의 전역 순번(데이터 파일 순서)만큼 회전한다.
- 모든 요청 앞뒤로 기록 한 줄을 fsync한다(LLaVA 실행과 같은 절차).
- **장치 특성(측정해 둔 것).** 이 SSD(SK hynix P41 2 TB, 커널 APST 기본 설정)는 약 80 ms 이상 I/O가 없으면 절전 상태로 가고, 그 뒤 첫 읽기에 40–65 ms의 복귀 지연이 붙는다(12.7 MB cold read: 평소 3.9 ms, 유휴 뒤 37–67 ms; 4 KiB를 먼저 읽으면 그 읽기가 지연을 받고 다음 큰 읽기는 4 ms). thread나 GPU 작업과는 무관하다. 요청 직전의 fsync가 장치를 깨워 두므로 측정 요청의 첫 읽기는 이 지연을 받지 않는다. 이는 LLaVA 실행들과 같은 조건이며, 세 방법 모두에 같게 적용된다. 파일럿 보고서에 Ours의 읽기 시간 분포로 확인값을 적는다.
- 프로세스가 시작될 때 기록하지 않는 예열 요청을 돌린다(픽셀 요청 2회, 임시 store로 각 경로 2회).
- GPU를 다른 프로세스가 쓰고 있으면 시작하지 않고, 이미지마다 다시 확인한다.

## 6. gate (4장 → DEV 40장). 하나라도 FAIL이면 본실험을 시작하지 않고 보고한다

gate 단계와 DEV 단계는 네 방법에 gate용 arm 8개를 더한 12개 arm을 같은 방식으로 돌린다: IMPRESS, HyperInfer(prefetch 끔), HyperInfer(NaN 주입), HyperInfer(반복), HyperInfer(유지 100%), FullLoad loader(IMPRESS 배치 store), Ours(동기), Ours(반복).

| # | gate | 기준 |
|---|---|---|
| 1 | 기존 테스트 | `python -m unittest discover -s tests`를 두 환경(transformers 4.57.6, 5.13.1)에서 돌려, `docs/qwen3_mtgqa_baseline_failures.json`에 적힌(이 작업 전부터 있던) 실패 외의 실패가 없다 |
| 2 | 선택 로직 대조 | `tests/test_qwen3_port.py`가 공개 코드 checkout(commit `91df7a2`)과 함께 skip 없이 통과. Qwen3 selector의 선택(query head 0·1·2, sidecar의 KV head 0 key)을 모델 자신의 연산(`repeat_kv`, 전체 KV)으로 만든 attention과 대조하고, 그 행렬을 공개 `_sele_important_tokens`에 넣어 대조. 공유 함수의 공개 코드 대조(`tests/test_impress_official.py`, `tests/test_hyperinfer_v2.py`)도 통과 |
| 3 | 정합성 | store 3종 모두: 디스크에서 다시 읽어 조립한 KV = 그 store를 만든 forward(같은 프롬프트)의 prefix KV, 비트 일치. IMPRESS 배치는 저장 순서를 원래 순서로 되돌려 비교하고 probe key 사본·trailer도 비교. **FullLoad의 생성 토큰 = ReComp 일치율은 보고 항목**(기준 아님) |
| 4 | Ours | (a) 모든 layer k = ceil(0.25·N), (b) store의 K·V 행 = FullLoad store의 같은 토큰 행(파일 비트 일치), (c) 질문 무관: 그 이미지 두 번째 대화의 T1 forward에서 다시 계산한 선택 = 저장된 선택, (d) 동기 = 비동기(토큰, 읽기 바이트·호출), (e) 두 번 실행 동일 |
| 5 | HyperInfer | (a) 유지 100% = 같은 store의 FullLoad loader(토큰, K·V 바이트), (b) prefetch 끔 ≡ IMPRESS(토큰, layer별 선택, layer별 Jaccard, 바이트, 읽기 호출), (c) 출력 = 같은 세션의 IMPRESS(토큰, layer별 선택), (d) 읽지 않은 KV를 쓰지 않음: visual 행을 NaN으로 채우고 시작해, mask되지 않은 NaN 행이 attention에 들어간 적이 없고 출력이 유한하며 토큰이 같다(읽지 않은 행에 NaN이 실제로 남아 있던 요청이 있어야 함), (e) 멈춤: 멈춤 시각 뒤에 시작 결정이 난 읽기 0건, (f) 두 번 실행 동일 |
| 6 | T1 | 모든 대화에서 T1 생성 토큰이 네 방법에서 같다(gate용 arm 포함 12개 arm에서도 같은지 함께 판정) |

- 새 경로의 단위 테스트: `tests/test_qwen3_port.py`(작은 실제 Qwen3 decoder로 store 3종, GQA probe 경로, selector, prefetch, NaN 검사).
- DEV 40장 파일럿 보고서(`results/<run>/pilot_report.md`): gate 결과, DEV 표(IMPRESS 포함), HyperInfer의 **layer별 평균 Jaccard, fallback 비율, K·V chunk 읽기 비율, prefetch로 채운 비율, layer당 계산 시간**을 LLaVA-NeXT·LLaVA-1.5의 같은 값(`runs/mt_gqa_hyperinfer_v2_20261125T034057Z`의 DEV 40장 HyperInfer 요청에서 같은 식으로 계산)과 나란히 적는다. 본실험 예상 소요 시간과 예상 장치 쓰기량도 여기에 적는다.

## 7. 본실험과 보고

- 398장 / 4,061대화 × 3턴 × 4 arm = 48,732요청, 한 실행에서 대화마다 arm 순서를 돌린다.
- 보고(`results/<run>/report.md`, `arms.csv`, `paired.csv`, `report.json`):
  - followup(T2–T3) EM, 턴별 EM, TTFT 평균·p50·p95, SSD MB/followup, 읽기 호출 수/followup, T1 TTFT 평균(capture가 붙지 않은 T1 요청).
  - 짝지은 차이와 TTFT 비율: Ours − HyperInfer, Ours − FullLoad, Ours − ReComp, HyperInfer − FullLoad. 같은 (대화, 턴)의 두 요청을 짝짓고, 이미지를 복원 추출하는 paired bootstrap 10,000회(seed 1234)의 95% CI.
  - HyperInfer: fallback 비율, 평균 Jaccard, prefetch로 채운 비율, layer별 표.
- EM: 소문자화, 구두점 제거, a/an/the 제거 후 정답과 완전 일치(기존 MT-GQA 실행과 같은 정규화).
- 실행 중 `results/<run>/status.json`에 진행 요청 수, 예상 종료 시각, 누적 장치 쓰기량(커널 `/sys/block/<dev>/stat`, 장치 전체)을 적는다.

## 8. 실행

- 드라이버: `scripts/run_qwen3_mtgqa.sh runs/qwen3_mtgqa_<UTC>` — `setsid nohup`으로 자기 자신을 새 세션에서 다시 실행한다. 같은 명령으로 중단 뒤 이어서 실행한다(끝난 단계는 건너뛰고, 요청 단계는 commit되지 않은 첫 이미지부터).
- 이미지 단위 commit: 한 이미지의 모든 요청이 끝나고 검사(요청 수, 이력 일치, 픽셀 요청은 vision forward 1회·저장 요청은 0회, 저장 요청은 cold read)를 통과하면 `COMMITTED.json`을 쓴다. 중단된 이미지는 처음부터 다시 한다(중단된 시도의 기록은 `<image>.interrupted_NN`으로 남기고 결과에 쓰지 않는다).
- 코드: `mmimpress/qwen3/`(runner, store, serve, vision), `scripts/266`(0단계), `267`(평가), `268`(gate), `269`(보고), `scripts/run_qwen3_mtgqa.sh`, `tests/test_qwen3_port.py`.

## 9. 지시에 없어서 정한 것

1. `<|vision_end|>`를 prefix에 포함하고 "항상 읽는 구분 토큰"으로 다룬다. Ours는 k개 선택 토큰에 더해 이 토큰 1개를 저장·사용한다(k = ceil(0.25·N)은 이미지 토큰만 센다). HyperInfer·IMPRESS에서는 LLaVA의 줄바꿈 토큰과 같은 취급이다(후보 아님, 항상 읽음, 저장 순서 맨 앞).
2. 이미지 앞 텍스트(system 프롬프트 등)의 K/V는 store를 열 때 GPU에 올려 두고 요청 때 읽지 않는다(세 방법 공통, LLaVA 포팅과 같음).
3. "SSD에서 조립한 KV = 같은 프롬프트의 일반 forward KV"는 그 store를 만든 T1 forward의 KV와 비교한다. suffix 길이가 다른 forward끼리는 BF16 마지막 비트가 달라(0단계에서 확인: 36개 layer 모두 비트 불일치) 다른 요청의 forward와는 비트 비교가 성립하지 않는다. FullLoad와 ReComp의 토큰 일치율을 보고하는 이유도 이것이다.
4. Ours의 동점 처리: 중요도가 같으면 index가 작은 토큰이 먼저다.
5. HyperInfer의 T1 통계: prefix 행(이미지 앞 텍스트 + 이미지 + vision_end 행)의 probe head 열 합은 store를 만든 T1 forward에서 읽어 trailer에 저장한다. 저장 순서 점수는 그 forward의 전체 head·전체 행 열 합이다(§49와 같음).
6. T1 TTFT 평균에서는 store capture가 붙은 T1 요청(이미지당 3건)을 뺀다. capture가 forward 안에서 통계를 읽기 때문이다. followup 지표에는 영향이 없다.
7. gate용 arm 8개는 DEV 단계에서도 돌린다(40장에서 같은 gate를 다시 판정).
8. LLaVA 두 모델의 layer별 값은 기존 보고서의 본실험 값이 아니라 같은 DEV 40장의 raw 기록에서 같은 식으로 다시 계산한다.
9. 재시작 단위는 이미지다(LLaVA 실행은 대화 단위). 이미지 하나가 수십 초라 단순한 쪽을 택했다.
