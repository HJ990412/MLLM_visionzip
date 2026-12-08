# Qwen3-VL-8B × MT-GQA 재측정 (Ours의 GPU 복사를 LLaVA와 같게): HyperInfer(논문의 GQA 규칙)와 Ours(layer별 비동기 읽기) 실행 계약

작성 2026-12-08. `docs/qwen3_mtgqa_v2_contract.md`(README 60절 실행의 계약)에서 **Ours hook의 host → GPU 복사 방식 하나만** 바꾼 계약이다(4절 마지막 항목, 9절 1번). 실행 전에 동결한다. 드라이버의 freeze 단계가 이 문서의 SHA-256을 `config.json`에 기록하고, 모든 요청 단계가 시작할 때 이 문서와 소스 파일, 기준 실행 기록의 SHA-256을 다시 확인한다.

## 1. 범위

- README 59절 실행(`runs/qwen3_mtgqa_20261207T114138Z`, 이하 "59절 실행")에서 **HyperInfer와 Ours 두 방법의 구현을 바꿔** MT-GQA 398장 / 4,061대화 × 3턴을 다시 잰다.
- **60절 실행(`runs/qwen3_mtgqa_v2_20261207T155319Z`)을 다시 하는 이유.** 60절 실행은 Ours(layer별 읽기)의 hook에만 non-blocking GPU 복사를 썼다. LLaVA 실험에서는 FullLoad와 Ours가 모두 blocking 복사(`Tensor.to(device)`)였고 Qwen3의 FullLoad·HyperInfer도 blocking 복사이므로, 60절의 Ours 행은 다른 방법·다른 모델의 Ours와 조건이 달랐다. 사용자 지시(2026-12-08): Qwen3도 LLaVA와 똑같이 한다. 이 실행은 Ours의 복사를 blocking으로 두고 60절의 절차 전체(gate 4장 → DEV 40장 → 본실험)를 다시 한다. HyperInfer는 60절과 같은 구현을 같은 실행 안에서 다시 잰다(Ours와 대화마다 번갈아 돌리기 위해서다).
- **ReComp와 FullLoad는 다시 재지 않는다.** 59절 실행의 같은 이미지·대화·턴 기록과 짝짓는다.
- 측정 보고다. 판정은 두지 않는다. 보고서의 방법 이름은 ReComp, FullLoad, IMPRESS, HyperInfer, Ours만 쓴다(구현 차이는 괄호 안에 적는다).
- 기존 코드·결과는 고치거나 덮어쓰지 않는다. 60절 실행의 코드(`mmimpress/qwen3/{store_v2,serve_v2}.py`, `tests/test_qwen3_v2.py`)는 수정 없이 쓰고(`gpu_copy="blocking"`은 이미 있는 옵션이다), 평가·gate·보고 스크립트와 드라이버는 새 파일(`scripts/273–275`, `scripts/run_qwen3_mtgqa_v3.sh`)이다. 60절 실행의 기록은 그대로 두고 참고 행으로 쓴다.
- ConvBench, MT-VQA, 보존 비율 sweep은 이 실행의 대상이 아니다.

## 2. 실행 조건 (59절 실행과 같음)

- 환경 `mllm_ft`(transformers 4.57.6, torch 2.5.1+cu121), RTX 4090 1장. 모델 `Qwen/Qwen3-VL-8B-Instruct` revision `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`, NF4 double-quant / compute BF16, eager attention.
- 전처리 min/max pixels 262,144 / 1,048,576(256–1024 토큰), KV는 native BF16 비트 그대로, greedy 16토큰, batch 1, seed 1234, 같은 프롬프트.
- 저장 KV를 읽는 요청 전에 store의 모든 파일을 page cache에서 내린다(cold SSD, 타이머 밖). TTFT = 프롬프트 조립 직전부터 첫 출력 토큰이 host에 올 때까지.
- T1은 모든 arm이 픽셀부터 계산한다. T2–T3는 각 arm 자신의 생성 이력을 쓴다. 대화 안에서 T1 → T2 → T3 순으로 모든 arm을 돌리고, arm 순서는 대화의 전역 순번만큼 회전한다(arm이 둘인 본실험에서는 대화마다 번갈아 먼저 돈다).
- 모든 요청 앞뒤로 기록 한 줄을 fsync한다. 프로세스 시작 때 기록하지 않는 예열 요청을 돌린다. 이미지 단위 commit, 이미지 단위 재시작.
- freeze 단계가 모델 설정이 59절 실행의 `config.json`과 같은지, gate / DEV / main의 이미지·대화 구성이 59절 실행의 `manifest.json`과 같은지 확인한다(다르면 시작하지 않음).
- 그 밖에 여기 적지 않은 것은 `docs/qwen3_mtgqa_contract.md`(59절 실행의 계약) 그대로다.

## 3. HyperInfer: 논문의 GQA 규칙 (`probe_unit="kv_head"`)

- 근거: HyperInfer 논문(IEEE TC 게재본) IV-A "Importance metric" 문단의 마지막 문장 — "For GQA models, token scores from query heads sharing the same KV head are summed before selecting that KV head's top-ranked KVs." 레포의 `papers/HyperInfer.md`에 이 문장이 **있다**(확인함). 공개 코드(commit `91df7a2`)에는 GQA 코드가 없으므로 이 문장이 유일한 기준이다.
- 규칙:
  - probe head = **KV head 0·1·2**. KV head g의 점수 = 그 head를 쓰는 query head 4개(4g … 4g+3)의 attention 열 합을 더한 값. 행 범위(prefix + suffix 전체), causal softmax, q/k RMSNorm → MRoPE 순서 등 나머지 정의는 59절과 같다.
  - probe key 사본(`probe_k.bin`) = KV head 0·1·2의 key(토큰·layer당 768 B) + prefix 행 중요도 trailer(float32 3 × (N+1), 12 B). T1에서 저장하는 prefix 행 중요도도 KV head 단위다(각 KV head의 query head 4개 합).
  - KV head별 상위 k = ceil(0.25·N). 세 집합의 평균 pairwise Jaccard ≥ 0.3(기존 임계값)이면 투표 선택, 아니면 그 layer 전체를 mask 없이 사용한다. 선택 결과는 KV head 8개 전체에 적용한다.
  - 저장 순서(T1 통계, 모든 head·전체 행 열 합의 내림차순), 64토큰 chunk, K/V 분리 파일, 다음 layer probe key와 예측 chunk prefetch, 현재 layer 계산이 끝나면 새 읽기를 시작하지 않는 것은 그대로다(같은 함수를 부른다).
- 구현: `mmimpress/qwen3/store_v2.py`(`write_official_store(probe_unit=…)`), `mmimpress/qwen3/serve_v2.py`(`Turn1StatsKV`, `Qwen3ImpressSelectorKV`, `Qwen3HyperInferSelectorKV`, `request_hyperinfer(probe_unit=…)`). 기본값 `"query_head"`는 59절의 함수를 그대로 부른다. store의 `meta.json`에 `probe_unit`이 기록되고, 요청의 단위와 store의 단위가 다르면 오류다.
- 이전 규칙(`"query_head"`, 59절): probe head = query head 0·1·2(셋 다 KV head 0의 key), probe key 사본 = KV head 0의 key(256 B).
- 대조표: `docs/hyperinfer_port_contract.md` w행을 고쳤다(논문에 서술이 있음 / 이식은 그 서술을 따름 / 우리가 정한 것 두 가지 / 59절 방식은 이전 방식).

## 4. Ours: layer별 비동기 읽기 (`readahead="layer_stream"`)

- LLaVA의 Ours(`mmimpress/packed_serve.py`, `mmimpress/llava15/serve.py`의 `readahead="layer_stream"`)와 같은 방식이다. worker 1개가 packed 파일을 layer 0, 1, …, 35 순서로 구간별로 읽고(`mmimpress/readahead.py`의 `LayerReadAhead`, 앞서 읽는 수 제한 없음 — Qwen3 FullLoad가 쓰는 것과 같은 구조), 각 layer의 pre-hook이 자기 구간이 도착하면 GPU에 올려 그 layer의 cache에 쓴 뒤 계산한다. layer l을 계산하는 동안 worker는 뒤 layer를 계속 읽는다.
- 읽기는 TTFT 타이머가 시작된 뒤에만 한다(타이머 시작 → 프롬프트 조립·토큰화 → worker 읽기 시작 → cache tensor 할당 → prefill).
- store 형식(`kv_packed.bin`, shape (36, 2, 8, k+1, 128) BF16), 저장하는 토큰, k = ceil(0.25·N), 원래 토큰 순서, 읽는 바이트는 59절과 같다. 바뀌는 것은 읽는 순서와 호출 수뿐이다: `preadv` 1회 → layer당 1회(36회). layer l의 구간 = [K (head 8 × (k+1)행) | V (같은 크기)].
- **구조 토큰.** `<|vision_end|>`는 각 layer 구간의 K·V 블록 마지막 행이다. 따라서 layer l의 `<|vision_end|>`는 layer l의 선택 토큰과 같은 읽기 호출로 들어온다. 이미지 앞 텍스트(system 프롬프트, `<|vision_start|>` 등)의 K/V는 59절과 같이 store를 열 때 `sys_kv.pt`에서 GPU에 올려 두며 요청 때 읽지 않는다.
- 구현: `mmimpress/qwen3/store_v2.py`(`packed_layer_ranges`, `read_packed_range`), `mmimpress/qwen3/serve_v2.py`(`PackedStreamSelector`, `request_ours(readahead=…)`). 기본값 `"none"`은 59절의 `request_ours`(한 번 읽기)를 그대로 부른다.
- **host → GPU 복사 방식.** Ours(layer별 읽기)의 모든 arm은 page-locked host buffer에서 **blocking 복사**(`gpu_copy="blocking"`, `Tensor.to(device)`)를 쓴다. LLaVA Ours의 hook(`mmimpress/packed_serve.py`, `mmimpress/llava15/serve.py`)과 같은 호출이고, LLaVA·Qwen3의 FullLoad hook도 같은 blocking 복사다. non-blocking 복사(`gpu_copy="non_blocking"`, 60절 실행의 본실험 arm)는 이 실행에서 쓰지 않는다. Ours(한 번 읽기)는 59절과 같이 계산 시작 전에 buffer 전체를 blocking 복사 한 번으로 올린다.

## 5. gate (4장 → DEV 40장). 하나라도 FAIL이면 본실험을 시작하지 않고 보고한다

gate 단계와 DEV 단계는 14개 arm을 같은 방식으로 돌린다.

- 본실험 arm 2개: HyperInfer(새 규칙), Ours(layer별 읽기).
- 파일럿 arm 4개: HyperInfer(이전 규칙), IMPRESS(새 규칙), Ours(한 번 읽기), FullLoad.
- gate용 arm 8개: HyperInfer(prefetch 끔 / NaN 주입 / 반복 / 유지 100%), FullLoad loader(새 규칙의 IMPRESS 배치 store), Ours(동기 / 반복 / NaN 주입).

| # | gate | 기준 |
|---|---|---|
| 1 | 기존 테스트 | `python -m unittest discover -s tests`를 두 환경(transformers 4.57.6, 5.13.1)에서 돌려, `docs/qwen3_mtgqa_baseline_failures.json`에 적힌(Qwen3 작업 전부터 있던) 실패 외의 실패가 없다 |
| 2 | 3절의 테스트 | `tests/test_qwen3_v2.py`가 skip 없이 통과: (a) 작은 실제 Qwen3 decoder에서 모델이 계산한 attention을 KV head별로 합쳐 만든 점수·선택과 일치, (b) query head 수 = KV head 수인 모델에서 새 규칙 = 기존 규칙(store 바이트, 선택, 출력), (c) 기존 공개 함수 대조 테스트(`tests/test_qwen3_port.py`, `tests/test_impress_official.py`의 `PublicEquivalenceTests`, `tests/test_hyperinfer_v2.py`; 공개 코드 checkout `91df7a2`)도 skip 없이 통과 |
| 3 | 정합성 | store 4종(FullLoad, IMPRESS 배치 두 단위, Ours) 모두: 디스크에서 다시 읽은 값 = 그 store를 만든 forward의 prefix KV, 비트 일치(IMPRESS 배치는 probe key 사본·trailer 포함) |
| 4 | Ours | (a) layer별 읽기 = 한 번 읽기: 생성 토큰, 읽기 바이트, k, cache 행이 같고 읽기 호출은 36회 / 1회, (b) 동기(요청 thread가 hook 안에서 읽음) = 비동기, (c) 두 번 실행 동일, (d) store의 K·V 행 = FullLoad store의 같은 토큰 행(파일 비트 일치), (e) 질문 무관(그 이미지 두 번째 대화의 T1 forward에서 다시 계산한 선택 = 저장된 선택), (f) 아직 읽지 않은 layer의 KV를 쓰지 않음: host buffer와 GPU의 visual 행을 NaN으로 채우고 시작해, 각 layer의 첫 attention 호출 때 그 layer의 행은 유한하고 출력도 유한하며 **뒤 layer의 행은 모두 아직 NaN**이고 토큰이 같다, (g) 모든 layer k = ceil(0.25·N), (h) store = 59절 실행의 store(파일 SHA-256, 선택 토큰, 중요도 비트), (i) layer별 읽기 arm 넷(본실험 arm·동기·반복·NaN 주입)의 모든 followup 요청이 `readahead="layer_stream"`, `gpu_copy="blocking"`으로 실행됨 |
| 5 | HyperInfer(새 규칙) | (a) 새 규칙 arm은 KV head 단위로 실행되고 probe 읽기가 토큰·layer당 768 + 12 B, 이전 규칙 arm은 256 + 12 B, (b) 유지 100% = 같은 store의 FullLoad loader(토큰, K·V 바이트), (c) prefetch 끔 ≡ IMPRESS(새 규칙)(토큰, layer별 선택, layer별 Jaccard, 바이트, 읽기 호출), (d) 출력 = 같은 세션의 IMPRESS(새 규칙)(토큰, layer별 선택), (e) 읽지 않은 KV를 쓰지 않음(NaN 주입), (f) 멈춤: 멈춤 시각 뒤에 시작 결정이 난 읽기 0건, (g) 두 번 실행 동일 |
| 6 | T1 | 모든 대화에서 모든 arm의 T1 생성 토큰 = 59절 실행이 그 대화에 기록한 T1 토큰. 14개 arm 사이에서도 같다 |

- 새 경로의 단위 테스트: `tests/test_qwen3_v2.py`(작은 실제 Qwen3 decoder: KV head 단위 store·T1 통계·selector·prefetch·NaN 검사, 그룹이 없는 모델에서의 동일성, packed 파일의 layer별 읽기와 NaN 검사).
- DEV 40장 파일럿 보고서(`results/<run>/pilot_report.md`)는 같은 세션에서 돌린 다음 arm을 나란히 적는다: HyperInfer(새 규칙), HyperInfer(이전 규칙), IMPRESS(새 규칙), Ours(layer별 읽기), Ours(한 번 읽기), FullLoad(실행 간 변동 확인용 — 59절 실행의 DEV 40장 기록과 비교). 60절 실행의 DEV 40장 기록(HyperInfer(새 규칙), Ours(layer별 읽기, blocking 복사 — 이 실행과 같은 구현), Ours(non-blocking 복사))을 참고 행으로 옆에 적는다.
  - HyperInfer 새/이전: layer별 평균 Jaccard, fallback 비율, probe 읽기 바이트와 시간, K·V chunk 읽기 비율, prefetch로 채운 비율, 선택 계산 시간, EM, TTFT.
  - Ours 방식별: TTFT, 읽기 호출 수, 읽기 대기 시간, hook 시간, 계산과 겹친 읽기의 비율(= 1 − 요청 thread가 읽기를 기다린 시간 / 읽기 시간 합).
  - 본실험 예상 소요 시간과 예상 장치 쓰기량.

## 6. 본실험

- 398장 / 4,061대화 × 3턴 × 2 arm(HyperInfer(새 규칙), Ours(layer별 읽기)) = 24,366요청. 한 실행에서 대화마다 두 arm을 번갈아 돌린다.
- 이미지마다 그 이미지 첫 대화의 T1에서 store 2종(IMPRESS 배치(KV head 단위), packed)을 만들고, 이미지가 끝나면 지운다.
- 이미지를 commit할 때 59절 실행의 같은 이미지 기록과 대조한 값을 남긴다: 대화별 T1 토큰이 같은지, packed store의 SHA-256·선택 토큰·중요도 비트가 같은지, N이 같은지.

## 7. 보고 (`results/<run>/report.md`, `arms.csv`, `paired.csv`, `report.json`)

- 네 방법 표: ReComp·FullLoad는 59절 실행의 기록(실행일 표기), HyperInfer·Ours는 이 실행. followup EM, 턴별 EM, TTFT 평균·p50·p95, SSD MB/followup, 읽기 호출 수/followup.
- 짝지은 차이(같은 (대화, 턴)의 두 요청, 이미지를 복원 추출하는 paired bootstrap 10,000회, seed 1234, 95% CI)와 TTFT 비율: Ours − HyperInfer, Ours − FullLoad, Ours − ReComp, HyperInfer − FullLoad.
- 참고 행: 59절의 HyperInfer·Ours와의 차이(HyperInfer(새) − HyperInfer(59절), Ours(새) − Ours(59절)), 60절의 HyperInfer(같은 구현)·Ours(non-blocking 복사)와의 차이와 생성 토큰이 같은 요청의 비율.
- HyperInfer 세부(fallback, Jaccard, prefetch 채움, probe 읽기, layer별 표), Ours 세부(읽기 호출, 읽기 대기, hook, 겹친 비율), `<|vision_end|>`를 읽는 구간.
- 실행 중 `results/<run>/status.json`에 진행 요청 수, 예상 종료 시각, 누적 장치 쓰기량(커널 `/sys/block/<dev>/stat`, 장치 전체)을 적는다.

## 8. 실행

- 드라이버: `scripts/run_qwen3_mtgqa_v3.sh runs/qwen3_mtgqa_v3_<UTC>` — `setsid nohup`으로 자기 자신을 새 세션에서 다시 실행한다. 같은 명령으로 중단 뒤 이어서 실행한다(끝난 단계는 건너뛰고, 요청 단계는 commit되지 않은 첫 이미지부터).
- 순서: freeze → 기존 테스트 → 3절의 테스트 → gate 4장 → gate 판정 → DEV 40장 → gate 판정 → 진입 판정 → 파일럿 보고서(본실험 예상 포함) → 본실험 → 보고서.
- 코드: `mmimpress/qwen3/store_v2.py`, `mmimpress/qwen3/serve_v2.py`, `scripts/273_eval_qwen3_mt_gqa_v3.py`(평가), `274_validate_qwen3_mt_gqa_v3.py`(gate), `275_report_qwen3_mt_gqa_v3.py`(보고), `scripts/run_qwen3_mtgqa_v3.sh`, `tests/test_qwen3_v2.py`. 스크립트 273–275는 60절의 270–272에서 Ours의 복사 방식, arm 구성(non-blocking arm 없음), gate 4-(i), 60절 참고 행만 바꾼 것이다. 59절의 모듈(`mmimpress/qwen3/{runner,store,serve,vision}.py`, `scripts/267–269`)은 수정 없이 불러 쓴다.

## 9. 60절 계약과 다른 점, 지시에 없어서 정한 것

1. **Ours(layer별 읽기)의 host → GPU 복사는 blocking 복사다(사용자 지시: LLaVA와 똑같이).** 60절 계약의 9절 1번(non-blocking 복사를 본실험 arm으로 둠)은 이 실행에 적용하지 않는다. blocking 복사에서는 layer마다 hook이 앞 layer의 GPU 계산이 끝나기를 기다린다. 60절 실행의 DEV 40장에서 이 방식은 53.3 ms였고, 한 번 읽기는 44.5 ms, FullLoad는 59.8 ms였다. 즉 Qwen3에서는 layer별 읽기가 한 번 읽기보다 느릴 것으로 예상되며, 그대로 재서 보고한다.
2. **FullLoad와 HyperInfer의 GPU 복사는 59절·60절과 같은 blocking 복사다.** 이 실행에서 세 방법의 복사 방식이 같아진다.
2-1. **HyperInfer도 다시 잰다(지시에 없어서 정한 것).** 구현은 60절과 같다. 지시의 "두 arm을 한 실행에서 대화마다 번갈아 돌린다"를 지키기 위해서이며, Ours − HyperInfer가 같은 실행 안의 짝이 된다. 60절의 HyperInfer 기록과의 차이(같은 구현의 실행 간 변동)를 참고 행에 적는다.
2-2. **gate 4장과 DEV 40장도 다시 돌린다(지시에 없어서 정한 것).** 60절 실행의 gate는 non-blocking arm을 기준으로 판정했으므로, blocking arm을 기준으로 Ours의 gate(layer별 읽기 = 한 번 읽기, 동기 = 비동기, 반복, NaN 주입)를 다시 판정한다. non-blocking 복사 arm은 넣지 않는다(파일럿 arm 4개, 전체 14개).
3. probe로 쓰는 KV head = 앞의 3개(0·1·2), 선택을 KV head 8개 전체에 적용 — 지시에 있는 대로이며 논문 서술만으로는 정해지지 않는다는 점을 대조표 w행에 적었다.
4. 새 동작을 기존 파일의 옵션으로 넣지 않고 새 모듈(`store_v2.py`, `serve_v2.py`)의 옵션으로 넣었다. 기존 파일은 이전 실행들이 SHA-256으로 동결한 소스다. 새 모듈의 함수는 기본값에서 기존 함수를 그대로 부른다(테스트: 기본값으로 쓴 store가 기존 함수의 store와 바이트 일치).
5. Ours의 worker 읽기는 프롬프트 토큰화가 끝난 직후에 시작한다(59절의 한 번 읽기와 같은 시점).
6. 파일럿에 IMPRESS(새 규칙)를 넣었다. gate용 arm 8개는 DEV 40장에서도 돌린다(40장에서 같은 gate를 다시 판정).
7. "T1 생성 토큰이 59절 실행의 기록과 같다"는 gate·DEV에서는 gate로 판정하고, 본실험에서는 이미지마다 대조해 보고서의 확인 항목에 적는다(gate 4장과 DEV 40장은 본실험 398장에 포함되므로 59절 본실험 기록과 대조한다).
8. 실행 간 변동은 FullLoad 외에 HyperInfer(이전 규칙)와 Ours(한 번 읽기)도 59절 실행의 DEV 40장 기록과, HyperInfer(새 규칙)와 Ours(layer별 읽기, blocking 복사)는 60절 실행의 DEV 40장 기록과 비교해 함께 적는다(같은 구현을 여러 실행에서 잰 값).
9. HyperInfer의 T1 통계를 KV head 단위로 읽기 위해 T1 forward의 통계 수집 클래스를 요청 동안만 바꿔 끼운다(모델 계산과 생성 토큰은 같다 — gate 6이 확인).
