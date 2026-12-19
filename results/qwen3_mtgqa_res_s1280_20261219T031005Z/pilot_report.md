# Qwen3-VL-8B × MT-GQA, S-1280: gate와 DEV 40장 파일럿 (qwen3_mtgqa_res_s1280_20261219T031005Z)

계약 `docs/qwen3_mtgqa_res1280_contract.md` (SHA-256 `9852eaf3e2954cf3853a1ebcc5755574067f6cd08ee46e2ac0f30871eef6ffa4`). 설정 S-1280: min_pixels 1,310,720 / max_pixels 1,310,720. 최종 구성(`gpu_copy="worker_stream"`). 측정 보고이며 판정은 없다.

## 1. gate 결과

| gate | 4장 | DEV 40장 |
|---|---|---|
| 0. 모든 arm이 자기 구성(worker 복사, 읽기 방식, KV head 단위)과 이 설정의 해상도로 돌았다 | **PASS** | **PASS** |
| 1. SSD에서 조립한 KV = 그 store를 만든 T1 forward의 KV (비트 일치, store 3종) | **PASS** | **PASS** |
| 2a. Ours: 모든 layer k = ceil(0.25·N) | **PASS** | **PASS** |
| 2b. Ours: store 행 = FullLoad store의 같은 토큰 행 | **PASS** | **PASS** |
| 2c. Ours: 질문 무관 | **PASS** | **PASS** |
| 2d. Ours: 동기 = 비동기 | **PASS** | **PASS** |
| 2e. Ours: 두 번 실행 동일 | **PASS** | **PASS** |
| 3a. HyperInfer: 유지 100% = 같은 store의 FullLoad loader | **PASS** | **PASS** |
| 3b. HyperInfer: prefetch 끔 ≡ IMPRESS | **PASS** | **PASS** |
| 3c. HyperInfer: 출력 = 같은 세션의 IMPRESS | **PASS** | **PASS** |
| 3d. HyperInfer: 멈춤 뒤에 시작된 읽기 없음 | **PASS** | **PASS** |
| 3e. HyperInfer: 두 번 실행 동일 | **PASS** | **PASS** |
| 4a. NaN 주입: FullLoad | **PASS** | **PASS** |
| 4b. NaN 주입: Ours | **PASS** | **PASS** |
| 4c. NaN 주입: HyperInfer | **PASS** | **PASS** |
| 5. T1 생성 토큰이 네 방법에서 같다 | **PASS** | **PASS** |
| 7. 기존 테스트에 새 실패가 없다 (두 환경, 체인 공통) | **PASS** | — |

- 4장: **PASS** — 4장 / 49대화 / 2,058요청.
- DEV 40장: **PASS** — 40장 / 378대화 / 15,876요청.
- 본실험 진입 판정: **PASS** ({'tests': 'PASS', 'gate': 'PASS', 'dev': 'PASS'})

- transformers 4.57.6: 테스트 1172개, 실패·오류 5건 — 이 작업 전부터 있던 것 5건, 새 실패 **0건** → PASS
- transformers 5.13.1: 테스트 1172개, 실패·오류 7건 — 이 작업 전부터 있던 것 6건, 새 실패 **0건**, 타이밍에 달린 기존 테스트 1건(62절 규칙대로 기록만) → PASS

## 2. DEV 40장 표 (378대화 × 3턴; IMPRESS는 gate용으로 여기서만 실행)

이미지당 visual token 수 N: 최소 1,290 / p25 1,302 / 중앙 1,316 / 평균 1,312.1 / p75 1,320 / 최대 1,350. 이미지당 Visual KV 평균 193.5 MB(최대 199.1 MB). Ours가 남기는 토큰 평균 328.3개.

| 방법 | followup EM | T1 EM | T2 EM | T3 EM | TTFT 평균 (ms) | p50 | p95 | SSD MB/followup | 읽기 호출/followup | T1 TTFT 평균 (ms) |
|---|---|---|---|---|---|---|---|---|---|---|
| ReComp | 66.01 | 65.87 | 68.25 | 63.76 | 726.6 | 725.0 | 744.7 | 0.00 | 0.0 | 721.5 |
| FullLoad | 66.01 | 65.87 | 68.25 | 63.76 | 100.5 | 100.3 | 106.3 | 193.58 | 72.0 | 721.5 |
| IMPRESS | 64.81 | 65.87 | 67.20 | 62.43 | 165.2 | 163.8 | 170.6 | 150.19 | 126.4 | 721.8 |
| HyperInfer | 64.81 | 65.87 | 67.20 | 62.43 | 159.1 | 156.5 | 171.3 | 150.21 | 394.6 | 721.5 |
| Ours | 64.42 | 65.87 | 66.67 | 62.17 | 43.5 | 42.8 | 44.4 | 48.54 | 36.0 | 721.7 |

짝지은 차이 (같은 (대화, 턴), 이미지 단위 bootstrap 10,000회, seed 1234):

| 비교 (A − B) | followup EM 차이 (pp) [95% CI] | TTFT 차이 (ms) [95% CI] | TTFT 비율 A/B [95% CI] |
|---|---|---|---|
| HyperInfer − IMPRESS | +0.00 [+0.00, +0.00] | -6.1 [-7.3, -5.0] | 0.963 [0.956, 0.970] |
| Ours − HyperInfer | -0.40 [-2.47, +1.86] | -115.6 [-116.8, -114.3] | 0.273 [0.270, 0.277] |
| Ours − FullLoad | -1.59 [-3.39, +0.39] | -57.0 [-58.1, -55.8] | 0.433 [0.427, 0.440] |
| Ours − ReComp | -1.59 [-3.48, +0.50] | -683.2 [-686.3, -680.1] | 0.060 [0.059, 0.061] |
| HyperInfer − FullLoad | -1.19 [-2.69, +0.25] | +58.6 [+57.3, +59.8] | 1.584 [1.567, 1.599] |

HyperInfer (followup 요청 평균):

- fallback 비율(layer·요청 평균) **11.9%**, fallback layer가 하나라도 있는 요청 100.0%, 평균 Jaccard **0.388**, prefetch로 채운 비율(layer 1 이후 사용 집합 중) **48.0%**, hook 시간 **115.0 ms**/followup.
- K·V chunk 읽기 비율 57.4%. prefetch로 읽은 양 35.17 MB, 읽고 쓰지 않은 양 0.02 MB, 주 thread가 동기로 읽은 양 78.18 MB / followup. probe 읽기 36.86 MB.
- hook 안: 선택 계산 19.0 ms, 빠진 KV 동기 읽기 42.7 ms, GPU 적재 12.4 ms, GPU 동기화 대기 17.8 ms. prefill 158.3 ms. 멈춤 뒤에 시작된 읽기 0건 / 작업 26,460건.

- GPU 메모리 최대 할당 11.72 GiB, 최대 예약 17.32 GiB (gate용 arm 포함).

## 3. 본실험 예상

- 요청 수 48,732 (398장 / 4,061대화 × 3턴 × 4 arm).
- 예상 소요 시간: **약 6.3시간** (요청당 0.469 s; 대화 하나의 네 arm 요청 합 5.31 s + 요청 사이 작업 요청당 0.013 s, 이미지당 1.2 s; DEV 40장 실측 기준).
- 예상 장치 쓰기량: **약 196.3 GB** (store 3종 이미지당 482.0 MB × 398장 = 191.8 GB + 기록·상태 파일 등 요청당 81.4 kB; 커널의 장치 전체 쓰기 카운터 기준이라 다른 프로세스의 쓰기도 포함).
- 지금까지: gate 4장 2026-12-19 03:11 – 03:25 UTC, DEV 40장 2026-12-19 03:25 – 05:10 UTC; 장치 쓰기 gate 2.6 GB, DEV 21.1 GB. 실행 전 예상(측정 없이): 이 설정 전체 8.7시간, 217 GB.

