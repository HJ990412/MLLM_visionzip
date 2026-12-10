# Qwen3-VL-8B × MT-GQA 본실험: 두 해상도 설정, 최종 구성 (20261210T033151Z)

계약 `docs/qwen3_mtgqa_res_contract.md` (SHA-256 `91bbf871f1f8a670296e1fdeebbe6ab5b6fcbe843c8ed8587dc7a071d84161e2`). 모델 `Qwen/Qwen3-VL-8B-Instruct` revision `0c351dd0…`, NF4 / eager attention, transformers 4.57.6, RTX 4090. greedy, 생성 상한 16, seed 1234, 요청 전 page cache drop, T1은 모든 방법이 픽셀부터, T2–T3는 자기 방법의 생성 이력. 방법은 모두 최종 구성(`gpu_copy="worker_stream"`): FullLoad는 layer 순서 비동기 읽기 + worker 복사, HyperInfer는 논문 GQA 규칙(KV head 0·1·2) + prefetch분 worker 복사, Ours는 균등 25%·원래 순서·layer 순서 비동기 읽기 + worker 복사. **측정 보고이며 판정은 두지 않는다.**

## 1. 설정

| 설정 | min_pixels / max_pixels | 이미지당 visual token (398장: 최소 / p25 / 중앙 / 평균 / p75 / 최대) | 이미지당 Visual KV (평균) | 상태 |
|---|---|---|---|---|
| S-low | 262,144 / 1,048,576 | 260 / 260 / 280 / 282.7 / 300 / 400 | 41.7 MB | 본실험 완료 |
| S-high | 1,992,704 / 1,992,704 | 1,952 / 1,989 / 1,989 / 1,999.3 / 2,009 / 2,035 | 294.8 MB | 본실험 완료 |

- S-high의 픽셀 값은 0단계(`scripts/283`, `results/qwen3_res_stage0_20261210T030503Z/stage0.json`)에서 P = n × 1,024 (n = 1,600 … 2,200) 가운데 398장의 평균 토큰 수가 2,000에 가장 가까운 값으로 정했다. MT-GQA 이미지는 모두 그보다 작아 확대되고, 가로·세로가 32의 배수로 올림되어 토큰 수가 P / 1,024보다 조금 많다.

## 2. 두 설정 요약

본실험(398장 / 4,061대화, followup 8,122요청):

| 항목 | Qwen3-VL-8B S-low | Qwen3-VL-8B S-high |
|---|---|---|
| 측정 단위 | 본실험 398장 | 본실험 398장 |
| 이미지당 visual token 수 (평균, 최소–최대) | 282.7 (260–400) | 1,999.3 (1,952–2,035) |
| 이미지당 Visual KV 크기 (MB) | 41.7 | 294.8 |
| ReComp followup EM | 64.00 | 64.52 |
| FullLoad followup EM | 64.01 | 64.59 |
| HyperInfer followup EM | 62.74 | 64.05 |
| Ours followup EM | 59.36 | 62.08 |
| ReComp TTFT 평균 (ms) | 111.6 | 1462.2 |
| FullLoad TTFT 평균 (ms) | 44.8 | 146.8 |
| HyperInfer TTFT 평균 (ms) | 103.7 | 196.8 |
| Ours TTFT 평균 (ms) | 42.3 | 45.0 |
| TTFT 비율 Ours / FullLoad | 0.944 | 0.307 |
| TTFT 비율 Ours / HyperInfer | 0.408 | 0.229 |
| TTFT 비율 HyperInfer / FullLoad | 2.312 | 1.341 |
| TTFT 비율 Ours / ReComp | 0.379 | 0.031 |

같은 DEV 40장(378대화, followup 756요청)에서, 참고로 LLaVA 두 모델의 62절 값(worker_stream arm; 62절에는 ReComp arm이 없다)과 함께:

| 항목 | Qwen3-VL-8B S-low | Qwen3-VL-8B S-high | LLaVA-1.5-7B (62절) | LLaVA-NeXT-7B (62절) |
|---|---|---|---|---|
| 측정 단위 | DEV 40장 | DEV 40장 | DEV 40장 | DEV 40장 |
| 이미지당 visual token 수 (평균, 최소–최대) | 280.1 (260–361) | 1,996.7 (1,961–2,035) | 576.0 (576–576) | 2,184.0 (1,440–2,880) |
| 이미지당 Visual KV 크기 (MB) | 41.3 | 294.4 | 302.0 | 1166.9 |
| ReComp followup EM | 64.95 | 65.74 | — | — |
| FullLoad followup EM | 64.68 | 65.87 | 67.33 | 69.18 |
| HyperInfer followup EM | 65.21 | 64.68 | 66.27 | 61.38 |
| Ours followup EM | 62.70 | 65.08 | 64.95 | 68.12 |
| ReComp TTFT 평균 (ms) | 110.4 | 1459.7 | — | — |
| FullLoad TTFT 평균 (ms) | 44.0 | 136.6 | 111.5 | 412.6 |
| HyperInfer TTFT 평균 (ms) | 103.8 | 196.8 | 233.9 | 720.4 |
| Ours TTFT 평균 (ms) | 42.3 | 44.0 | 54.8 | 95.7 |
| TTFT 비율 Ours / FullLoad | 0.962 | 0.322 | 0.492 | 0.232 |
| TTFT 비율 Ours / HyperInfer | 0.408 | 0.223 | 0.234 | 0.133 |
| TTFT 비율 HyperInfer / FullLoad | 2.360 | 1.440 | 2.099 | 1.746 |
| TTFT 비율 Ours / ReComp | 0.383 | 0.030 | — | — |

- LLaVA의 Visual KV 크기는 FullLoad가 followup 한 번에 읽은 바이트(FP16 store), Qwen3의 값은 토큰당 147,456 B(36 layer, BF16) × 평균 토큰 수다.
- LLaVA-NeXT의 토큰 수는 62절 DEV 40장 실행 기록의 이미지별 content token 수다(anyres라 이미지마다 다르다).

## 3. S-low (min_pixels 262,144 / max_pixels 1,048,576)

실행 `runs/qwen3_mtgqa_res_slow_20261210T033151Z` — 상태: **본실험 완료**.

이미지당 visual token 수 N: 최소 260 / p25 260 / 중앙 280 / 평균 282.7 / p75 300 / 최대 400. 이미지당 Visual KV 평균 41.7 MB(최대 59.0 MB). Ours가 남기는 토큰 평균 70.8개.

본실험 398장 / 4,061대화 × 3턴 × 4 arm = 48,732요청 (2026-12-10 04:11 – 05:51 UTC, 프로세스 시작 1회):

| 방법 | followup EM | T1 EM | T2 EM | T3 EM | TTFT 평균 (ms) | p50 | p95 | SSD MB/followup | 읽기 호출/followup | T1 TTFT 평균 (ms) |
|---|---|---|---|---|---|---|---|---|---|---|
| ReComp | 64.00 | 61.98 | 64.20 | 63.80 | 111.6 | 109.1 | 126.8 | 0.00 | 0.0 | 109.0 |
| FullLoad | 64.01 | 61.98 | 64.15 | 63.88 | 44.8 | 43.3 | 53.7 | 42.01 | 72.0 | 109.0 |
| HyperInfer | 62.74 | 61.98 | 62.62 | 62.87 | 103.7 | 102.4 | 106.1 | 42.37 | 302.4 | 109.0 |
| Ours | 59.36 | 61.98 | 59.15 | 59.57 | 42.3 | 41.9 | 43.3 | 10.62 | 36.0 | 109.0 |

짝지은 차이 (같은 (대화, 턴)의 두 요청, 이미지 단위 bootstrap 10,000회, seed 1234, 95% CI):

| 비교 (A − B) | followup EM 차이 (pp) [95% CI] | TTFT 차이 (ms) [95% CI] | TTFT 비율 A/B [95% CI] |
|---|---|---|---|
| Ours − HyperInfer | -3.39 [-4.34, -2.46] | -61.4 [-61.6, -61.1] | 0.408 [0.407, 0.410] |
| Ours − FullLoad | -4.65 [-5.64, -3.71] | -2.5 [-2.9, -2.2] | 0.944 [0.936, 0.951] |
| Ours − ReComp | -4.64 [-5.60, -3.71] | -69.3 [-70.3, -68.5] | 0.379 [0.376, 0.382] |
| HyperInfer − FullLoad | -1.27 [-1.82, -0.70] | +58.8 [+58.5, +59.2] | 2.312 [2.296, 2.328] |

HyperInfer (followup 요청 평균):

- fallback 비율(layer·요청 평균) **14.4%**, fallback layer가 하나라도 있는 요청 100.0%, 평균 Jaccard **0.388**, prefetch로 채운 비율(layer 1 이후 사용 집합 중) **92.1%**, hook 시간 **55.8 ms**/followup.
- K·V chunk 읽기 비율 57.6%. prefetch로 읽은 양 32.16 MB, 읽고 쓰지 않은 양 7.61 MB, 주 thread가 동기로 읽은 양 2.21 MB / followup. probe 읽기 8.00 MB.
- hook 안: 선택 계산 13.8 ms, 빠진 KV 동기 읽기 2.0 ms, GPU 적재 3.3 ms, GPU 동기화 대기 17.2 ms. prefill 102.9 ms. 멈춤 뒤에 시작된 읽기 0건 / 작업 284,270건.

- Ours: 읽기 36회 / 10.62 MB, hook 1.5 ms, prefill 41.6 ms. FullLoad: 읽기 72회 / 42.01 MB, hook 6.4 ms, prefill 44.0 ms.
- T1 생성 토큰이 네 방법에서 같은 이미지: 398 / 398장.
- GPU 메모리 최대 할당 6.83 GiB, 최대 예약 7.90 GiB.

기존 기록과의 생성 토큰 대조 (본실험 398장, T1–T3 모든 요청; 본실험은 불일치로 멈추지 않고 수만 센다):

| 방법 | 기준 기록 | 요청 수 | 불일치 | T1 / T2 / T3 | 불일치가 있는 이미지 |
|---|---|---|---|---|---|
| ReComp | README 59 | 12,183 | **0** | 0 / 0 / 0 | 0 |
| FullLoad | README 59 | 12,183 | **0** | 0 / 0 / 0 | 0 |
| HyperInfer | README 60 | 12,183 | **0** | 0 / 0 / 0 | 0 |
| Ours | README 60 | 12,183 | **0** | 0 / 0 / 0 | 0 |

- packed store가 59절 실행의 store와 같은 이미지(파일 SHA-256, 선택 토큰): 398 / 398장. visual token 수가 같은 이미지: 398 / 398장.

DEV 40장 (gate용 실행; IMPRESS는 여기서만):

| 방법 | followup EM | T1 EM | T2 EM | T3 EM | TTFT 평균 (ms) | p50 | p95 | SSD MB/followup | 읽기 호출/followup | T1 TTFT 평균 (ms) |
|---|---|---|---|---|---|---|---|---|---|---|
| ReComp | 64.95 | 66.14 | 66.14 | 63.76 | 110.4 | 108.0 | 117.4 | 0.00 | 0.0 | 107.9 |
| FullLoad | 64.68 | 66.14 | 65.61 | 63.76 | 44.0 | 43.1 | 50.2 | 41.42 | 72.0 | 107.9 |
| IMPRESS | 65.21 | 66.14 | 67.72 | 62.70 | 114.3 | 113.3 | 119.1 | 34.35 | 108.5 | 107.9 |
| HyperInfer | 65.21 | 66.14 | 67.72 | 62.70 | 103.8 | 102.5 | 105.6 | 41.91 | 300.3 | 107.9 |
| Ours | 62.70 | 66.14 | 64.55 | 60.85 | 42.3 | 41.8 | 43.0 | 10.48 | 36.0 | 107.9 |

gate:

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

실행 기록:

- gate 4장: 2026-12-10 03:33 – 03:38 UTC, 장치 쓰기 0.7 GB, 요청당 0.129 s.
- DEV 40장: 2026-12-10 03:38 – 04:11 UTC, 장치 쓰기 5.7 GB, 요청당 0.124 s.
- 본실험: 2026-12-10 04:11 – 05:51 UTC, 장치 쓰기 50.8 GB, 요청당 0.123 s.
- 이 설정 전체 장치 쓰기(첫 표본부터): 57.2 GB. 실행 전 예상 2.8시간 / 55 GB; DEV 기준 본실험 예상 1.7시간 / 48 GB.

## 4. S-high (min_pixels 1,992,704 / max_pixels 1,992,704)

실행 `runs/qwen3_mtgqa_res_shigh_20261210T033151Z` — 상태: **본실험 완료**.

이미지당 visual token 수 N: 최소 1,952 / p25 1,989 / 중앙 1,989 / 평균 1,999.3 / p75 2,009 / 최대 2,035. 이미지당 Visual KV 평균 294.8 MB(최대 300.1 MB). Ours가 남기는 토큰 평균 500.3개.

본실험 398장 / 4,061대화 × 3턴 × 4 arm = 48,732요청 (2026-12-10 09:18 – 20:51 UTC, 프로세스 시작 9회):

| 방법 | followup EM | T1 EM | T2 EM | T3 EM | TTFT 평균 (ms) | p50 | p95 | SSD MB/followup | 읽기 호출/followup | T1 TTFT 평균 (ms) |
|---|---|---|---|---|---|---|---|---|---|---|
| ReComp | 64.52 | 62.60 | 64.93 | 64.10 | 1462.2 | 1466.3 | 1525.5 | 0.00 | 0.0 | 1422.0 |
| FullLoad | 64.59 | 62.60 | 65.01 | 64.17 | 146.8 | 149.2 | 171.0 | 294.93 | 72.0 | 1421.6 |
| HyperInfer | 64.05 | 62.60 | 64.57 | 63.53 | 196.8 | 195.5 | 207.4 | 227.91 | 291.8 | 1421.6 |
| Ours | 62.08 | 62.60 | 62.10 | 62.05 | 45.0 | 43.6 | 54.3 | 73.91 | 36.0 | 1421.6 |

짝지은 차이 (같은 (대화, 턴)의 두 요청, 이미지 단위 bootstrap 10,000회, seed 1234, 95% CI):

| 비교 (A − B) | followup EM 차이 (pp) [95% CI] | TTFT 차이 (ms) [95% CI] | TTFT 비율 A/B [95% CI] |
|---|---|---|---|
| Ours − HyperInfer | -1.97 [-2.65, -1.30] | -151.8 [-152.4, -151.2] | 0.229 [0.227, 0.230] |
| Ours − FullLoad | -2.51 [-3.26, -1.74] | -101.8 [-103.5, -99.9] | 0.307 [0.303, 0.310] |
| Ours − ReComp | -2.44 [-3.17, -1.69] | -1417.2 [-1421.0, -1413.4] | 0.031 [0.031, 0.031] |
| HyperInfer − FullLoad | -0.54 [-1.06, -0.03] | +50.0 [+48.1, +52.1] | 1.341 [1.324, 1.359] |

HyperInfer (followup 요청 평균):

- fallback 비율(layer·요청 평균) **11.4%**, fallback layer가 하나라도 있는 요청 100.0%, 평균 Jaccard **0.388**, prefetch로 채운 비율(layer 1 이후 사용 집합 중) **17.7%**, hook 시간 **155.0 ms**/followup.
- K·V chunk 읽기 비율 57.4%. prefetch로 읽은 양 19.50 MB, 읽고 쓰지 않은 양 0.01 MB, 주 thread가 동기로 읽은 양 152.24 MB / followup. probe 읽기 56.16 MB.
- hook 안: 선택 계산 20.2 ms, 빠진 KV 동기 읽기 75.7 ms, GPU 적재 17.3 ms, GPU 동기화 대기 18.9 ms. prefill 196.0 ms. 멈춤 뒤에 시작된 읽기 0건 / 작업 284,270건.

- Ours: 읽기 36회 / 73.91 MB, hook 3.4 ms, prefill 44.2 ms. FullLoad: 읽기 72회 / 294.93 MB, hook 110.0 ms, prefill 145.9 ms.
- T1 생성 토큰이 네 방법에서 같은 이미지: 398 / 398장.
- GPU 메모리 최대 할당 19.12 GiB, 최대 예약 23.12 GiB.

DEV 40장 (gate용 실행; IMPRESS는 여기서만):

| 방법 | followup EM | T1 EM | T2 EM | T3 EM | TTFT 평균 (ms) | p50 | p95 | SSD MB/followup | 읽기 호출/followup | T1 TTFT 평균 (ms) |
|---|---|---|---|---|---|---|---|---|---|---|
| ReComp | 65.74 | 65.61 | 68.78 | 62.70 | 1459.7 | 1460.0 | 1526.5 | 0.00 | 0.0 | 1417.7 |
| FullLoad | 65.87 | 65.61 | 69.31 | 62.43 | 136.6 | 134.3 | 161.6 | 294.57 | 72.0 | 1417.9 |
| IMPRESS | 64.68 | 65.61 | 67.99 | 61.38 | 199.2 | 198.8 | 210.0 | 226.80 | 144.9 | 1417.7 |
| HyperInfer | 64.68 | 65.61 | 67.99 | 61.38 | 196.8 | 195.9 | 205.1 | 226.80 | 302.2 | 1417.9 |
| Ours | 65.08 | 65.61 | 66.14 | 64.02 | 44.0 | 43.4 | 46.5 | 73.82 | 36.0 | 1417.4 |

gate:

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

실행 기록:

- gate 4장: 2026-12-10 05:51 – 06:15 UTC, 장치 쓰기 3.8 GB, 요청당 0.688 s.
- DEV 40장: 2026-12-10 06:16 – 09:17 UTC, 장치 쓰기 32.7 GB, 요청당 0.680 s.
- 본실험: 2026-12-10 09:18 – 20:51 UTC, 장치 쓰기 310.4 GB, 요청당 0.845 s.
- 프로세스가 도중에 끝나 이어서 실행한 횟수: DEV 40장 1회(CUDA out of memory 1회), 본실험 8회(CUDA out of memory 8회). 모두 T1 forward의 vision tower eager attention(softmax)에서 났다. 그때 진행 중이던 이미지의 요청은 commit 전이라 버려지고, 새 프로세스가 warm-up 뒤 그 이미지를 처음부터 다시 쟀다(표의 값은 commit된 이미지의 것만이다). 코드와 실행 조건은 바꾸지 않았다. 위 요청당 시간은 마지막 프로세스의 값이고, 장치 쓰기에는 다시 쓴 store와 warm-up store가 들어 있다.
- 이 설정 전체 장치 쓰기(첫 표본부터): 347.0 GB. 실행 전 예상 15.8시간 / 326 GB; DEV 기준 본실험 예상 11.3시간 / 291 GB.

## 5. 기존 테스트

- transformers 4.57.6: 테스트 1172개, 실패·오류 5건 — 이 작업 전부터 있던 것 5건, 새 실패 **0건** → PASS
- transformers 5.13.1: 테스트 1190개, 실패·오류 5건 — 이 작업 전부터 있던 것 5건, 새 실패 **0건** → PASS

