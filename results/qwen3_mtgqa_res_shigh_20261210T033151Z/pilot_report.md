# Qwen3-VL-8B × MT-GQA, S-high: gate와 DEV 40장 파일럿 (qwen3_mtgqa_res_shigh_20261210T033151Z)

계약 `docs/qwen3_mtgqa_res_contract.md` (SHA-256 `91bbf871f1f8a670296e1fdeebbe6ab5b6fcbe843c8ed8587dc7a071d84161e2`). 설정 S-high: min_pixels 1,992,704 / max_pixels 1,992,704. 최종 구성(`gpu_copy="worker_stream"`). 측정 보고이며 판정은 없다.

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
- transformers 5.13.1: 테스트 1190개, 실패·오류 5건 — 이 작업 전부터 있던 것 5건, 새 실패 **0건** → PASS

## 2. DEV 40장 표 (378대화 × 3턴; IMPRESS는 gate용으로 여기서만 실행)

이미지당 visual token 수 N: 최소 1,961 / p25 1,987 / 중앙 1,989 / 평균 1,996.7 / p75 2,002 / 최대 2,035. 이미지당 Visual KV 평균 294.4 MB(최대 300.1 MB). Ours가 남기는 토큰 평균 499.6개.

| 방법 | followup EM | T1 EM | T2 EM | T3 EM | TTFT 평균 (ms) | p50 | p95 | SSD MB/followup | 읽기 호출/followup | T1 TTFT 평균 (ms) |
|---|---|---|---|---|---|---|---|---|---|---|
| ReComp | 65.74 | 65.61 | 68.78 | 62.70 | 1459.7 | 1460.0 | 1526.5 | 0.00 | 0.0 | 1417.7 |
| FullLoad | 65.87 | 65.61 | 69.31 | 62.43 | 136.6 | 134.3 | 161.6 | 294.57 | 72.0 | 1417.9 |
| IMPRESS | 64.68 | 65.61 | 67.99 | 61.38 | 199.2 | 198.8 | 210.0 | 226.80 | 144.9 | 1417.7 |
| HyperInfer | 64.68 | 65.61 | 67.99 | 61.38 | 196.8 | 195.9 | 205.1 | 226.80 | 302.2 | 1417.9 |
| Ours | 65.08 | 65.61 | 66.14 | 64.02 | 44.0 | 43.4 | 46.5 | 73.82 | 36.0 | 1417.4 |

짝지은 차이 (같은 (대화, 턴), 이미지 단위 bootstrap 10,000회, seed 1234):

| 비교 (A − B) | followup EM 차이 (pp) [95% CI] | TTFT 차이 (ms) [95% CI] | TTFT 비율 A/B [95% CI] |
|---|---|---|---|
| HyperInfer − IMPRESS | +0.00 [+0.00, +0.00] | -2.4 [-3.5, -1.3] | 0.988 [0.982, 0.993] |
| Ours − HyperInfer | +0.40 [-1.74, +2.60] | -152.8 [-154.2, -151.3] | 0.223 [0.221, 0.226] |
| Ours − FullLoad | -0.79 [-3.06, +1.76] | -92.6 [-98.7, -86.6] | 0.322 [0.308, 0.336] |
| Ours − ReComp | -0.66 [-2.97, +1.93] | -1415.7 [-1428.0, -1403.9] | 0.030 [0.030, 0.030] |
| HyperInfer − FullLoad | -1.19 [-2.82, +0.35] | +60.2 [+53.2, +66.9] | 1.440 [1.373, 1.513] |

HyperInfer (followup 요청 평균):

- fallback 비율(layer·요청 평균) **10.9%**, fallback layer가 하나라도 있는 요청 100.0%, 평균 Jaccard **0.388**, prefetch로 채운 비율(layer 1 이후 사용 집합 중) **19.0%**, hook 시간 **154.4 ms**/followup.
- K·V chunk 읽기 비율 57.2%. prefetch로 읽은 양 20.61 MB, 읽고 쓰지 않은 양 0.01 MB, 주 thread가 동기로 읽은 양 150.10 MB / followup. probe 읽기 56.09 MB.
- hook 안: 선택 계산 20.3 ms, 빠진 KV 동기 읽기 75.0 ms, GPU 적재 17.3 ms, GPU 동기화 대기 18.5 ms. prefill 195.9 ms. 멈춤 뒤에 시작된 읽기 0건 / 작업 26,460건.

- GPU 메모리 최대 할당 18.44 GiB, 최대 예약 22.95 GiB (gate용 arm 포함).

## 3. 본실험 예상

- 요청 수 48,732 (398장 / 4,061대화 × 3턴 × 4 arm).
- 예상 소요 시간: **약 11.3시간** (요청당 0.838 s; 대화 하나의 네 arm 요청 합 9.71 s + 요청 사이 작업 요청당 0.014 s, 이미지당 1.4 s; DEV 40장 실측 기준).
- 예상 장치 쓰기량: **약 290.7 GB** (store 3종 이미지당 728.6 MB × 398장 = 290.0 GB + 기록·상태 파일 등 요청당 0.0 kB; 커널의 장치 전체 쓰기 카운터 기준이라 다른 프로세스의 쓰기도 포함).
- 지금까지: gate 4장 2026-12-10 05:51 – 06:15 UTC, DEV 40장 2026-12-10 06:16 – 09:17 UTC; 장치 쓰기 gate 3.8 GB, DEV 25.9 GB. 실행 전 예상(측정 없이): 이 설정 전체 15.8시간, 326 GB.

