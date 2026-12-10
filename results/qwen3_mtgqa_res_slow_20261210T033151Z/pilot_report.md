# Qwen3-VL-8B × MT-GQA, S-low: gate와 DEV 40장 파일럿 (qwen3_mtgqa_res_slow_20261210T033151Z)

계약 `docs/qwen3_mtgqa_res_contract.md` (SHA-256 `91bbf871f1f8a670296e1fdeebbe6ab5b6fcbe843c8ed8587dc7a071d84161e2`). 설정 S-low: min_pixels 262,144 / max_pixels 1,048,576. 최종 구성(`gpu_copy="worker_stream"`). 측정 보고이며 판정은 없다.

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
| 6. S-low: 생성 토큰 = 기존 기록 (ReComp·FullLoad 59절, HyperInfer·Ours 60절) | **PASS** | **PASS** |
| 7. 기존 테스트에 새 실패가 없다 (두 환경, 체인 공통) | **PASS** | — |

- 4장: **PASS** — 4장 / 49대화 / 2,058요청.
- DEV 40장: **PASS** — 40장 / 378대화 / 15,876요청.
- 본실험 진입 판정: **PASS** ({'tests': 'PASS', 'gate': 'PASS', 'dev': 'PASS'})

- transformers 4.57.6: 테스트 1172개, 실패·오류 5건 — 이 작업 전부터 있던 것 5건, 새 실패 **0건** → PASS
- transformers 5.13.1: 테스트 1190개, 실패·오류 5건 — 이 작업 전부터 있던 것 5건, 새 실패 **0건** → PASS

## 2. DEV 40장 표 (378대화 × 3턴; IMPRESS는 gate용으로 여기서만 실행)

이미지당 visual token 수 N: 최소 260 / p25 260 / 중앙 272 / 평균 280.1 / p75 300 / 최대 361. 이미지당 Visual KV 평균 41.3 MB(최대 53.2 MB). Ours가 남기는 토큰 평균 70.1개.

| 방법 | followup EM | T1 EM | T2 EM | T3 EM | TTFT 평균 (ms) | p50 | p95 | SSD MB/followup | 읽기 호출/followup | T1 TTFT 평균 (ms) |
|---|---|---|---|---|---|---|---|---|---|---|
| ReComp | 64.95 | 66.14 | 66.14 | 63.76 | 110.4 | 108.0 | 117.4 | 0.00 | 0.0 | 107.9 |
| FullLoad | 64.68 | 66.14 | 65.61 | 63.76 | 44.0 | 43.1 | 50.2 | 41.42 | 72.0 | 107.9 |
| IMPRESS | 65.21 | 66.14 | 67.72 | 62.70 | 114.3 | 113.3 | 119.1 | 34.35 | 108.5 | 107.9 |
| HyperInfer | 65.21 | 66.14 | 67.72 | 62.70 | 103.8 | 102.5 | 105.6 | 41.91 | 300.3 | 107.9 |
| Ours | 62.70 | 66.14 | 64.55 | 60.85 | 42.3 | 41.8 | 43.0 | 10.48 | 36.0 | 107.9 |

짝지은 차이 (같은 (대화, 턴), 이미지 단위 bootstrap 10,000회, seed 1234):

| 비교 (A − B) | followup EM 차이 (pp) [95% CI] | TTFT 차이 (ms) [95% CI] | TTFT 비율 A/B [95% CI] |
|---|---|---|---|
| HyperInfer − IMPRESS | +0.00 [+0.00, +0.00] | -10.5 [-11.5, -9.4] | 0.908 [0.900, 0.917] |
| Ours − HyperInfer | -2.51 [-5.29, +0.38] | -61.5 [-62.4, -60.5] | 0.408 [0.402, 0.414] |
| Ours − FullLoad | -1.98 [-5.04, +1.05] | -1.7 [-2.5, -0.9] | 0.962 [0.944, 0.980] |
| Ours − ReComp | -2.25 [-5.18, +0.68] | -68.1 [-70.1, -66.3] | 0.383 [0.375, 0.391] |
| HyperInfer − FullLoad | +0.53 [-1.29, +2.39] | +59.8 [+58.8, +60.7] | 2.360 [2.322, 2.393] |

HyperInfer (followup 요청 평균):

- fallback 비율(layer·요청 평균) **14.6%**, fallback layer가 하나라도 있는 요청 100.0%, 평균 Jaccard **0.389**, prefetch로 채운 비율(layer 1 이후 사용 집합 중) **91.6%**, hook 시간 **55.9 ms**/followup.
- K·V chunk 읽기 비율 57.5%. prefetch로 읽은 양 31.80 MB, 읽고 쓰지 않은 양 7.56 MB, 주 thread가 동기로 읽은 양 2.22 MB / followup. probe 읽기 7.89 MB.
- hook 안: 선택 계산 13.9 ms, 빠진 KV 동기 읽기 2.0 ms, GPU 적재 3.5 ms, GPU 동기화 대기 16.9 ms. prefill 103.0 ms. 멈춤 뒤에 시작된 읽기 0건 / 작업 26,460건.

- GPU 메모리 최대 할당 6.57 GiB, 최대 예약 7.89 GiB (gate용 arm 포함).

기존 기록과의 대조 (DEV 40장, 네 방법의 T1–T3 모든 요청):

- ReComp (README 59): 불일치 0 / 1,134요청
- FullLoad (README 59): 불일치 0 / 1,134요청
- HyperInfer (README 60): 불일치 0 / 1,134요청
- Ours (README 60): 불일치 0 / 1,134요청
- packed store가 59절 실행의 store와 같은 이미지(파일 SHA-256, 선택 토큰): 40 / 40장.

## 3. 본실험 예상

- 요청 수 48,732 (398장 / 4,061대화 × 3턴 × 4 arm).
- 예상 소요 시간: **약 1.7시간** (요청당 0.125 s; 대화 하나의 네 arm 요청 합 1.38 s + 요청 사이 작업 요청당 0.004 s, 이미지당 0.3 s; DEV 40장 실측 기준).
- 예상 장치 쓰기량: **약 47.7 GB** (store 3종 이미지당 110.2 MB × 398장 = 43.9 GB + 기록·상태 파일 등 요청당 76.8 kB; 커널의 장치 전체 쓰기 카운터 기준이라 다른 프로세스의 쓰기도 포함).
- 지금까지: gate 4장 2026-12-10 03:33 – 03:38 UTC, DEV 40장 2026-12-10 03:38 – 04:11 UTC; 장치 쓰기 gate 0.7 GB, DEV 5.7 GB. 실행 전 예상(측정 없이): 이 설정 전체 2.8시간, 55 GB.

