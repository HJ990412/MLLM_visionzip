# Qwen3-VL-8B × MT-GQA 본실험 — 두 해상도 설정, 최종 구성: 실행 계약

작성 2026-12-10. 실행 전에 동결한다. 드라이버의 freeze 단계가 이 문서의 SHA-256을 각 실행의 `config.json`에 기록하고, 모든 요청 단계가 시작할 때 이 문서·소스 파일·0단계 결과·기준 실행 기록의 SHA-256을 다시 확인한다. "내가 정한 것"이라고 적은 항목은 지시문에 없어서 실행 전에 내가 정한 것이다(9절에 모아 적는다).

## 1. 범위

- Qwen3-VL-8B를 세 번째 모델로 싣기 위해 MT-GQA를 **최종 구성**으로 잰다. 방법은 ReComp, FullLoad, HyperInfer, Ours 네 가지다.
- 이미지 해상도 설정 두 가지(S-low, S-high)를 모두 재고 모두 보고한다. 한쪽을 고르지 않는다.
- 측정 보고다. 판정은 두지 않는다.
- 기존 코드·결과는 고치거나 덮어쓰지 않는다. 새 파일만 더한다: `scripts/283`(0단계), `284`(평가), `285`(gate), `286`(보고), `scripts/run_qwen3_mtgqa_res.sh`(드라이버), 이 문서. 요청 함수는 README 62절의 `mmimpress/qwen3/serve_v3.py`와 `mmimpress/gpu_copy.py`를 수정 없이 쓴다.
- ConvBench와 MT-VQA는 이 실행의 대상이 아니다.

## 2. 0단계 결과: S-high 설정 (`results/qwen3_res_stage0_20261210T030503Z/stage0.json`, SHA-256은 `config.json`에 기록)

- 규칙: `min_pixels = max_pixels = P`, P = n × 1,024(visual token 하나 = 32 × 32 픽셀). n = 1,600 … 2,200 전부에서 MT-GQA 398장의 visual token 수를 processor의 `smart_resize`로 세어, **평균이 2,000에 가장 가까운 P**를 고른다(같으면 작은 P).
- MT-GQA 이미지는 모두 P보다 작아서(98,500–409,600픽셀) 가로·세로를 sqrt(P / (h·w))배 한 뒤 각각 32의 배수로 **올림**한다. 그래서 토큰 수는 P / 1,024보다 조금 많다.

| 픽셀 값 P (P / 1,024) | 최소 | p25 | 중앙 | 평균 | p75 | 최대 | 이미지당 Visual KV (평균) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1,843,200 (1,800) | 1,813 | 1,813 | 1,820 | 1,826.1 | 1,836 | 1,872 | 269.3 MB |
| 1,945,600 (1,900) | 1,908 | 1,938 | 1,938 | 1,940.9 | 1,944 | 1,984 | 286.2 MB |
| 1,991,680 (1,945) | 1,950 | 1,989 | 1,989 | 1,991.9 | 1,998 | 2,035 | 293.7 MB |
| **1,992,704 (1,946)** | **1,952** | **1,989** | **1,989** | **1,999.3** | **2,009** | **2,035** | **294.8 MB** |
| 1,996,800 (1,950) | 1,952 | 1,989 | 1,989 | 2,002.1 | 2,028 | 2,040 | 295.2 MB |
| 2,048,000 (2,000) | 2,000 | 2,028 | 2,035 | 2,034.0 | 2,035 | 2,088 | 299.9 MB |
| 2,097,152 (2,048) | 2,058 | 2,072 | 2,116 | 2,099.2 | 2,120 | 2,132 | 309.5 MB |

- **S-high = `min_pixels = max_pixels = 1,992,704`.** 398장을 실제 image processor로 다시 세어 위 산술과 같음을 확인했다. Visual KV = 토큰당 147,456 B(36 layer × K·V × KV head 8 × 128 × BF16).
- **S-low = `min_pixels` 262,144 / `max_pixels` 1,048,576**(README 59절): 최소 260 / p25 260 / 중앙 280 / 평균 282.7 / p75 300 / 최대 400토큰, 이미지당 Visual KV 평균 41.7 MB.
- S-high에서 eager attention(decoder와 vision tower 모두)으로 T1이 GPU 메모리 안에서 돈다: 토큰이 가장 많은 이미지(2,035토큰)에서 store capture 세 종류와 T3 모양의 픽셀 요청까지, 최대 할당 16.11 GiB, 최대 예약 19.57 GiB / 23.65 GiB(RTX 4090). 픽셀부터 도는 요청의 TTFT는 약 1.4–1.7초다(S-low 약 0.11초).

## 3. 실행 조건 (해상도 외에는 README 59절과 같음)

- 환경 `mllm_ft`(transformers 4.57.6, torch 2.5.1+cu121), RTX 4090 1장. 모델 `Qwen/Qwen3-VL-8B-Instruct` revision `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`, NF4 double-quant / compute BF16, eager attention.
- KV는 native BF16 비트 그대로 저장한다(읽을 때 dtype 변환 없음). greedy, 생성 상한 16토큰, batch 1, seed 1234, 같은 프롬프트.
- 저장 KV를 읽는 요청 전에 store의 모든 파일을 page cache에서 내린다(타이머 밖). TTFT = 프롬프트 조립 직전부터 첫 출력 토큰이 host에 올 때까지.
- T1은 모든 방법이 픽셀부터 계산한다. T2–T3는 각 방법 자신의 생성 이력을 쓴다. ReComp는 T2–T3도 픽셀부터 계산한다.
- 대화 안에서 T1 → T2 → T3 순으로 모든 arm을 돌리고, arm 순서는 대화의 전역 순번만큼 회전한다.
- 모든 요청 앞뒤로 기록 한 줄을 fsync한다(요청 직전 SSD가 절전에 들어가지 않게 하는 기존 harness의 순서 그대로). 프로세스 시작 때 기록하지 않는 예열 요청을 돌린다(그 단계의 모든 arm, 그 단계 첫 이미지로 만든 임시 store). 이미지 단위 commit, 이미지 단위 재시작.
- 이미지마다 그 이미지 첫 대화의 T1에서 store 3종(FullLoad용 raster, HyperInfer용 IMPRESS 배치(KV head 단위 probe), Ours용 packed)을 만들고 디스크에서 다시 읽어 forward의 KV와 비트 단위로 대조한 뒤, 이미지가 끝나면 지운다.
- freeze 단계가 확인한다: 모델 설정이 픽셀 범위를 빼고 59절 실행의 `config.json`과 같다. 픽셀 범위는 S-low에서만 59절과 같다. gate / DEV / main의 이미지·대화 구성이 59절 실행의 `manifest.json`과 같다. 설정 값이 0단계 결과와 같다.

## 4. 방법 (최종 구성: `gpu_copy="worker_stream"`)

- **ReComp**: 매 턴 픽셀부터.
- **FullLoad**: worker 1개가 layer 순서로 K·V block을 읽고(비동기), 읽은 것을 page-locked buffer에서 자기 CUDA stream으로 GPU에 복사한다. layer의 hook은 그 복사의 event를 기다린 뒤 cache에 쓴다.
- **HyperInfer**: README 60절의 논문 GQA 규칙(`probe_unit="kv_head"`, KV head 0·1·2, 각 KV head를 쓰는 query head 4개의 점수 합, KV head별 상위 25%, 평균 pairwise Jaccard ≥ 0.3이면 투표·아니면 layer 전체). prefetch한 K·V chunk는 worker가 GPU로 복사한다. **probe key와 빠진 K·V는 주 thread가 읽고 복사하고 기다린다.**
- **Ours**: 균등 25%(모든 layer k = ceil(0.25·N)), 원래 토큰 순서, packed 파일을 layer당 한 구간씩 worker가 layer 순서로 읽고(비동기) GPU로 복사한다. 질문을 쓰지 않는다.
- 세 방법 모두 `mmimpress/qwen3/serve_v3.py`의 `request_fullload` / `request_hyperinfer` / `request_ours`에 `gpu_copy="worker_stream"`을 넘긴 것이다(62절의 `fullload_ws`, `hyperinfer_ws`, `ours_ws` arm과 같은 호출). 미리 읽는 한도는 두지 않는다(`max_ahead=None`, 기존 값).
- 타이머 밖 준비는 62절과 같다: 프로세스 시작 때 worker stream을 만들고 page-locked 메모리의 크기 구간을 한 번씩 할당·반납한다. store context의 page-locked arena는 그 context의 첫 저장 요청 때 잡는다(걸린 시간을 `gpu_copy_prepare_ms`로 남긴다).

## 5. gate (설정마다 4장 → DEV 40장). FAIL이면 그 설정의 본실험을 시작하지 않고 보고한다

gate 단계와 DEV 단계는 14개 arm을 같은 방식으로 돌린다: 본실험 arm 4개(`recomp`, `fullload`, `hyperinfer`, `ours`) + gate용 arm 10개.

| gate용 arm | 내용 |
|---|---|
| `impress` | IMPRESS(KV head 0·1·2, K·V prefetch 없음). 이 gate용으로 gate·DEV에서만 돈다 |
| `hyperinfer_off` | HyperInfer의 K·V prefetch를 끈 것 |
| `hyperinfer_keep100` | HyperInfer 유지 100% |
| `fullload_on_impress_store` | HyperInfer의 store를 FullLoad loader로 읽은 것 |
| `hyperinfer_nan` | HyperInfer, 시각 행 전체와 올릴 GPU tensor를 NaN으로 채우고 시작 |
| `hyperinfer_repeat` | HyperInfer 두 번째 실행 |
| `fullload_nan` | FullLoad, 올릴 GPU tensor와 host arena를 NaN으로 채우고 시작 |
| `ours_sync` | Ours 동기(각 layer의 hook이 자기 구간을 직접 읽고 복사) |
| `ours_repeat` | Ours 두 번째 실행 |
| `ours_nan` | Ours, host buffer·GPU의 시각 행·올릴 tensor를 NaN으로 채우고 시작 |

비교는 같은 이미지·대화·턴의 요청끼리 한다. 판정 스크립트는 `scripts/285_validate_qwen3_mt_gqa_res.py`다.

| # | 지시문의 gate | 기준 |
|---|---|---|
| 0 | (실행 확인, 내가 정한 것) | 모든 이미지의 visual token 수가 그 설정의 범위다. worker 복사 arm의 모든 저장 요청이 worker_stream으로 돌았다(올린 tensor를 전부 놓음. FullLoad·Ours: upload 수 = 읽기 호출 수, upload 바이트 = 읽은 바이트. HyperInfer: upload 수·바이트 = prefetch된 chunk 수·바이트). IMPRESS·prefetch 끔·Ours 동기 arm은 upload가 없다. Ours arm은 layer당 한 구간, HyperInfer·IMPRESS arm은 KV head 단위 |
| 1 | SSD에서 조립한 KV = 그 store를 만든 T1 forward의 KV | store 3종 모두: 디스크에서 다시 읽어 조립한 값 = 그 store를 만든 T1 forward의 prefix KV, 비트 일치(HyperInfer store는 probe key 사본·trailer 포함) |
| 2 | Ours | (a) 모든 layer k = ceil(0.25·N), (b) store의 K·V 행 = FullLoad store의 같은 토큰 행(파일 비트 일치), (c) 질문 무관(그 이미지 두 번째 대화의 T1 forward에서 다시 계산한 선택 = 저장된 선택), (d) 동기 = 비동기(생성 토큰, 읽기 바이트, 읽기 호출 수, k, cache 행), (e) 두 번 실행 동일(생성 토큰, 읽기 바이트, 읽기 호출 수) |
| 3 | HyperInfer | (a) 유지 100% = 같은 store의 FullLoad loader(생성 토큰, K·V 바이트), (b) prefetch 끔 ≡ IMPRESS(생성 토큰, layer별 선택, layer별 Jaccard, 읽기 바이트, 읽기 호출 수, layer별 chunk 수), (c) 출력 = 같은 세션의 IMPRESS(생성 토큰, layer별 선택, layer별 Jaccard), (d) 멈춤 확인: 멈춤 시각 뒤에 시작 결정이 난 읽기 0건(진행 중이던 읽기 하나만 그 뒤에 끝날 수 있음), (e) 두 번 실행 동일(생성 토큰, layer별 선택) |
| 4 | 복사가 끝나지 않았거나 읽지 않은 KV를 쓰지 않는다(NaN 주입) | (a) FullLoad: NaN arm의 생성 토큰 = 보통 arm, 요청 뒤 cache의 시각 행에 NaN·Inf 없음. (b) Ours: NaN arm의 생성 토큰 = 보통 arm, 각 layer의 첫 attention 호출 때 그 layer의 행과 출력이 유한하고 **뒤 layer의 행은 모두 아직 NaN**. (c) HyperInfer: NaN arm의 생성 토큰·layer별 선택 = 보통 arm, mask되지 않은 NaN 행이 attention에 들어간 적 없음, 출력 유한, 읽지 않은 행이 실제로 NaN이었던 요청이 있음. 세 NaN arm 모두 올릴 GPU tensor를 NaN으로 채우고 그 채움이 끝난 뒤 복사를 건다 |
| 5 | T1 생성 토큰이 네 방법에서 같다 | 모든 대화에서 ReComp·FullLoad·HyperInfer·Ours의 T1 생성 토큰이 같다(gate용 arm 10개도 같아야 한다) |
| 6 | S-low: 파일럿의 생성 토큰이 기존 기록과 같다 | S-low의 gate 4장·DEV 40장에서 네 방법의 모든 요청(T1–T3)의 생성 토큰 = 같은 이미지·대화·턴의 기존 기록. ReComp·FullLoad는 59절 실행(`runs/qwen3_mtgqa_20261207T114138Z`), HyperInfer·Ours는 60절 실행(`runs/qwen3_mtgqa_v2_20261207T155319Z`)의 본실험 기록(gate 4장과 DEV 40장은 본실험 398장에 포함된다). S-high에는 이 gate가 없다 |
| 7 | 기존 테스트에 새 실패가 없다 | `python -m unittest discover -s tests`를 두 환경(transformers 4.57.6, 5.13.1)에서 돌려 `docs/qwen3_mtgqa_baseline_failures.json`에 적힌 실패 외의 실패가 없다. 타이밍에 달린 기존 테스트 하나(`test_qwen3_v2.NoGroupingTests.test_selection_and_output_are_the_same`의 `kv_prefetch='async'` 경우)는 62절 계약(`docs/gpu_copy_contract.md` 5절 gate e)의 규칙대로, 실패한 단언이 읽기 호출 수 비교이고 두 요청의 읽기 바이트가 같을 때에 한해 새 실패로 세지 않고 기록·보고한다. 체인 시작 때 한 번 돌리고 두 설정에 함께 쓴다(코드가 같다) |

- gate 7이 FAIL이면 어느 설정도 시작하지 않는다. 한 설정의 gate 0–6 중 하나라도 FAIL이면(4장 단계든 DEV 단계든) 그 설정의 뒤 단계와 본실험을 시작하지 않고, 다른 설정은 진행한다(9절 2번). 기준은 실행 뒤에 바꾸지 않는다.
- 이미지 audit(요청 집합, 프롬프트 이력, 픽셀 요청의 vision forward 수, 저장 요청의 cold 읽기)이 실패하면 그 단계가 중단된다.

## 6. 본실험

- 설정마다 398장 / 4,061대화 × 3턴 × 4 arm = 48,732요청. 네 arm을 한 실행(한 프로세스)에서 대화마다 순서를 돌려 가며 돌린다. **S-low를 먼저(gate → DEV → 본실험), S-high를 다음에** 돌린다.
- 본실험은 토큰 불일치로 멈추지 않는다. S-low에서는 이미지를 commit할 때 네 방법의 모든 요청의 생성 토큰을 기존 기록(59절: ReComp·FullLoad, 60절: HyperInfer·Ours)과 대조해 불일치 수를 남기고 보고한다.
- 각 설정의 본실험 직전에 그 설정의 DEV 40장 실측으로 예상 소요 시간과 장치 쓰기량을 계산해 `results/<run>/pilot_report.md`와 `status.json`에 적고 바로 진행한다. 실행 전(측정 없이) 예상은 freeze 단계가 `results/<run>/prerun.json`에 적는다.
- 실행 전 예상(0단계, 기존 실행, 설정마다 이미지 1장짜리 리허설의 값으로 계산): S-low는 gate + DEV 약 0.9시간, 본실험 약 1.7시간, 장치 쓰기 약 55 GB(59절 본실험의 실측 이미지당 약 122 MB × 442장). S-high는 gate + DEV 약 3.6시간, 본실험 약 11.9시간, 장치 쓰기 약 0.33 TB(이미지당 store 3종 약 735 MB × 442장).

## 7. 보고 (`results/qwen3_mtgqa_res_<TAG>/report.md`, `arms.csv`, `paired.csv`, `report.json`)

- 설정별 표: followup EM, 턴별 EM, TTFT 평균·p50·p95, SSD MB/followup, 읽기 호출 수.
- 설정별 짝지은 차이(같은 (대화, 턴)의 두 요청, 이미지를 복원 추출하는 bootstrap 10,000회, seed 1234, 95% CI)와 TTFT 비율: Ours − HyperInfer, Ours − FullLoad, Ours − ReComp, HyperInfer − FullLoad.
- HyperInfer: fallback 비율, 평균 Jaccard, prefetch로 채운 비율, hook 시간.
- 두 설정을 나란히 놓은 요약표: 이미지당 토큰 수, Visual KV 크기, 네 방법의 EM과 TTFT, Ours/FullLoad·Ours/HyperInfer·HyperInfer/FullLoad 비율. 참고로 LLaVA-1.5(576토큰)와 LLaVA-NeXT(2,144토큰)의 62절 DEV 40장 값(worker_stream arm)을 같은 표에 적는다(62절에는 ReComp arm이 없어 그 칸은 비운다).
- S-low: 기존 기록과의 토큰 불일치 수. gate 결과, GPU 메모리 최대 사용량, 실제 소요 시간과 장치 쓰기량(커널 `/sys/block/<dev>/stat`, 장치 전체).

## 8. 실행

- 드라이버: `scripts/run_qwen3_mtgqa_res.sh <TAG>` — `setsid nohup`으로 자기 자신을 새 세션에서 다시 실행한다. flock으로 한 번에 하나만 돈다. 같은 명령으로 중단 뒤 이어서 실행한다(끝난 단계는 건너뛰고, 요청 단계는 commit되지 않은 첫 이미지부터). GPU를 쓰는 다른 프로세스가 있으면 끝날 때까지 기다린 뒤 시작한다.
- 순서: 기존 테스트 → S-low(freeze → gate 4장 → 판정 → DEV 40장 → 판정 → 진입 판정 → 파일럿 보고서(본실험 예상) → 본실험) → S-high(같은 순서) → 보고서.
- 실행 디렉터리 `runs/qwen3_mtgqa_res_{slow,shigh}_<TAG>`, 결과 `results/qwen3_mtgqa_res_<TAG>/`(체인)와 `results/<run 이름>/`(설정별 상태·파일럿 보고서).
- 측정 중에는 다른 GPU·디스크 작업과 단위 테스트를 돌리지 않는다.

## 9. 내가 정한 것 (지시문에 없던 결정)

1. **S-high 후보의 범위와 단위.** P를 1,024픽셀(토큰 하나) 단위로 1,600–2,200 × 1,024 전 구간에서 훑었다. 평균이 2,000에 가장 가까운 값이 둘(1,946과 1,947 × 1,024, 분포가 같음)이라 작은 쪽을 골랐다.
2. **한 설정의 gate가 FAIL이어도 다른 설정은 진행한다.** 지시문의 "FAIL이면 그 설정의 본실험을 시작하지 않고 보고한다"를 설정 단위로 읽었다. 기존 테스트(gate 7)는 두 설정 공통이라 FAIL이면 둘 다 시작하지 않는다.
3. **gate 0(실행 확인)**을 더했다. 지시문의 gate 목록에는 없지만, 각 arm이 최종 구성(worker 복사, layer별 읽기, KV head 단위)과 그 설정의 해상도로 실제로 돌았는지를 본실험 전에 확인한다(62절 gate 0과 같은 내용).
4. **gate용 arm도 worker_stream으로 돈다**(유지 100%, 같은 store의 FullLoad loader, 반복, NaN 주입). "동기 = 비동기"의 동기 arm은 worker가 없으므로 hook이 직접 읽고 blocking 복사한다(61절의 동기 arm과 같은 호출). IMPRESS와 prefetch 끔 arm은 K·V prefetch가 없어 worker 복사가 일어나지 않는다.
5. **"두 번 실행 동일"은 지시문대로 Ours와 HyperInfer에 둔다.** FullLoad에는 NaN arm만 둔다(지시문의 NaN 주입 항목이 방법을 가리지 않으므로 세 방법 모두에 NaN arm을 둠).
6. **HyperInfer의 읽기 바이트·호출 수는 반복 gate에 넣지 않는다.** prefetch되는 양이 계산이 끝나는 시점에 달려 있어 같은 구현을 두 번 돌려도 달라진다(62절 계약 5절). 생성 토큰과 layer별 선택으로 판정한다.
7. **S-low gate 6의 기준 기록은 59절·60절 실행의 본실험 기록이다.** 그 기록은 `gpu_copy="main_thread"`(기존 방식)로 만든 것이고, 62절이 DEV 40장에서 두 복사 방식의 생성 토큰이 같음을 확인했다. gate 6은 T1뿐 아니라 T2–T3까지 모든 요청을 대조한다.
8. **gate 단계와 DEV 단계에서도 모든 arm이 T1을 픽셀부터 계산한다**(기존 harness와 같음). S-high에서는 이 때문에 gate·DEV가 약 3.6시간 걸린다.
9. **S-low의 packed store가 59절 실행의 store와 같은지**(파일 SHA-256, 선택 토큰, 중요도 비트)는 gate로 두지 않고 기록·보고만 한다.
10. **GPU 메모리 최대 사용량**을 요청마다 남긴다(`torch.cuda.reset_peak_memory_stats`를 타이머 밖, 요청 직전에 부른다. 저장 요청은 62절과 같고 픽셀 요청에는 이번에 더했다).
11. **새 단위 테스트 파일은 만들지 않았다.** 새 코드는 평가·판정·보고 스크립트뿐이고 요청 경로는 62절의 코드 그대로다(그 테스트 `tests/test_gpu_copy.py`는 gate 7의 suite에 들어 있다). 새 harness는 실행 전에 설정마다 이미지 1장짜리 리허설(실행 이름에 `_dev_`, 결과에 쓰지 않음)로 확인한다.
12. **참고 행의 LLaVA 값**은 62절 보고서(`results/gpu_copy_mtgqa_20261208T081352Z/report.json`)의 DEV 40장 worker_stream arm 값을 그대로 옮긴다.
