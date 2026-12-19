# Qwen3-VL-8B × MT-GQA 본실험: 1,280 토큰 해상도 설정(S-1280), 최종 구성 (20261219T031005Z)

계약 `docs/qwen3_mtgqa_res1280_contract.md` (SHA-256 `9852eaf3e2954cf3853a1ebcc5755574067f6cd08ee46e2ac0f30871eef6ffa4`). 모델 `Qwen/Qwen3-VL-8B-Instruct` revision `0c351dd0…`, NF4 / eager attention, transformers 4.57.6, RTX 4090. greedy, 생성 상한 16, seed 1234, 요청 전 page cache drop, T1은 모든 방법이 픽셀부터, T2–T3는 자기 방법의 생성 이력. 방법은 모두 최종 구성(`gpu_copy="worker_stream"`): FullLoad는 layer 순서 비동기 읽기 + worker 복사, HyperInfer는 논문 GQA 규칙(KV head 0·1·2) + prefetch분 worker 복사, Ours는 균등 25%·원래 순서·layer 순서 비동기 읽기 + worker 복사. **측정 보고이며 판정은 두지 않는다.**

## 1. 설정

| 설정 | min_pixels / max_pixels | 이미지당 visual token (398장: 최소 / p25 / 중앙 / 평균 / p75 / 최대) | 이미지당 Visual KV (평균) | 상태 |
|---|---|---|---|---|
| S-1280 | 1,310,720 / 1,310,720 | 1,280 / 1,302 / 1,305 / 1,311.1 / 1,320 / 1,350 | 193.3 MB | 본실험 완료 |

- S-1280의 픽셀 값은 탐색하지 않고 정해진 값이다: `min_pixels = max_pixels = 1,280 × 32 × 32 = 1,310,720`. Qwen3-VL 공식 README가 권하는 이미지당 visual token 범위(256–1,280)의 상한이고, Qwen2.5-VL을 1,280 토큰으로 고정해 비교한 선례와 같은 예산이다. 0단계(`scripts/297`, `results/qwen3_res1280_stage0_20261219T025447Z/stage0.json`)에서 398장의 토큰 수와 GPU 메모리를 확인했다. MT-GQA 이미지는 모두 그보다 작아 확대되고, 가로·세로가 32의 배수로 올림되어 토큰 수가 1,280보다 조금 많다.

## 2. 세 설정 요약 (S-low · S-1280 · S-high)

S-low와 S-high 열은 64절 실행(2026-12-10, `results/qwen3_mtgqa_res_20261210T033151Z`)의 값이고 S-1280 열만 이번 실행이다. **날짜가 다른 실행을 나란히 놓은 것이다.**

본실험(398장 / 4,061대화, followup 8,122요청):

| 항목 | Qwen3-VL-8B S-low (64절) | **Qwen3-VL-8B S-1280 (이번 실행)** | Qwen3-VL-8B S-high (64절) |
|---|---|---|---|
| 측정 단위 | 본실험 398장, 12-10 | 본실험 398장 | 본실험 398장, 12-10 |
| 이미지당 visual token 수 (평균, 최소–최대) | 282.7 (260–400) | 1,311.1 (1,280–1,350) | 1,999.3 (1,952–2,035) |
| 이미지당 Visual KV 크기 (MB) | 41.7 | 193.3 | 294.8 |
| ReComp followup EM | 64.00 | 64.85 | 64.52 |
| FullLoad followup EM | 64.01 | 64.82 | 64.59 |
| HyperInfer followup EM | 62.74 | 64.01 | 64.05 |
| Ours followup EM | 59.36 | 61.51 | 62.08 |
| ReComp TTFT 평균 (ms) | 111.6 | 724.9 | 1462.2 |
| FullLoad TTFT 평균 (ms) | 44.8 | 100.5 | 146.8 |
| HyperInfer TTFT 평균 (ms) | 103.7 | 158.9 | 196.8 |
| Ours TTFT 평균 (ms) | 42.3 | 43.7 | 45.0 |
| TTFT 비율 Ours / FullLoad | 0.944 | 0.435 | 0.307 |
| TTFT 비율 Ours / HyperInfer | 0.408 | 0.275 | 0.229 |
| TTFT 비율 HyperInfer / FullLoad | 2.312 | 1.580 | 1.341 |
| TTFT 비율 Ours / ReComp | 0.379 | 0.060 | 0.031 |

같은 DEV 40장(378대화, followup 756요청)에서, 참고로 LLaVA 두 모델의 62절 값(worker_stream arm; 62절에는 ReComp arm이 없다)과 함께:

| 항목 | Qwen3-VL-8B S-low (64절) | **Qwen3-VL-8B S-1280 (이번 실행)** | Qwen3-VL-8B S-high (64절) | LLaVA-1.5-7B (62절) | LLaVA-NeXT-7B (62절) |
|---|---|---|---|---|---|
| 측정 단위 | DEV 40장, 12-10 | DEV 40장 | DEV 40장, 12-10 | DEV 40장 | DEV 40장 |
| 이미지당 visual token 수 (평균, 최소–최대) | 280.1 (260–361) | 1,312.1 (1,290–1,350) | 1,996.7 (1,961–2,035) | 576.0 (576–576) | 2,184.0 (1,440–2,880) |
| 이미지당 Visual KV 크기 (MB) | 41.3 | 193.5 | 294.4 | 302.0 | 1166.9 |
| ReComp followup EM | 64.95 | 66.01 | 65.74 | — | — |
| FullLoad followup EM | 64.68 | 66.01 | 65.87 | 67.33 | 69.18 |
| HyperInfer followup EM | 65.21 | 64.81 | 64.68 | 66.27 | 61.38 |
| Ours followup EM | 62.70 | 64.42 | 65.08 | 64.95 | 68.12 |
| ReComp TTFT 평균 (ms) | 110.4 | 726.6 | 1459.7 | — | — |
| FullLoad TTFT 평균 (ms) | 44.0 | 100.5 | 136.6 | 111.5 | 412.6 |
| HyperInfer TTFT 평균 (ms) | 103.8 | 159.1 | 196.8 | 233.9 | 720.4 |
| Ours TTFT 평균 (ms) | 42.3 | 43.5 | 44.0 | 54.8 | 95.7 |
| TTFT 비율 Ours / FullLoad | 0.962 | 0.433 | 0.322 | 0.492 | 0.232 |
| TTFT 비율 Ours / HyperInfer | 0.408 | 0.273 | 0.223 | 0.234 | 0.133 |
| TTFT 비율 HyperInfer / FullLoad | 2.360 | 1.584 | 1.440 | 2.099 | 1.746 |
| TTFT 비율 Ours / ReComp | 0.383 | 0.060 | 0.030 | — | — |

- LLaVA의 Visual KV 크기는 FullLoad가 followup 한 번에 읽은 바이트(FP16 store), Qwen3의 값은 토큰당 147,456 B(36 layer, BF16) × 평균 토큰 수다.
- LLaVA-NeXT의 토큰 수는 62절 DEV 40장 실행 기록의 이미지별 content token 수다(anyres라 이미지마다 다르다).

## 3. S-1280 (min_pixels 1,310,720 / max_pixels 1,310,720)

실행 `runs/qwen3_mtgqa_res_s1280_20261219T031005Z` — 상태: **본실험 완료**.

이미지당 visual token 수 N: 최소 1,280 / p25 1,302 / 중앙 1,305 / 평균 1,311.1 / p75 1,320 / 최대 1,350. 이미지당 Visual KV 평균 193.3 MB(최대 199.1 MB). Ours가 남기는 토큰 평균 328.0개.

본실험 398장 / 4,061대화 × 3턴 × 4 arm = 48,732요청 (2026-12-19 05:10 – 11:26 UTC, 프로세스 시작 1회):

| 방법 | followup EM | T1 EM | T2 EM | T3 EM | TTFT 평균 (ms) | p50 | p95 | SSD MB/followup | 읽기 호출/followup | T1 TTFT 평균 (ms) |
|---|---|---|---|---|---|---|---|---|---|---|
| ReComp | 64.85 | 62.77 | 65.35 | 64.34 | 724.9 | 723.3 | 742.4 | 0.00 | 0.0 | 719.2 |
| FullLoad | 64.82 | 62.77 | 65.35 | 64.29 | 100.5 | 99.7 | 107.9 | 193.42 | 72.0 | 719.1 |
| HyperInfer | 64.01 | 62.77 | 64.12 | 63.90 | 158.9 | 156.2 | 170.3 | 150.21 | 403.2 | 719.0 |
| Ours | 61.51 | 62.77 | 61.27 | 61.76 | 43.7 | 43.0 | 46.7 | 48.50 | 36.0 | 719.1 |

짝지은 차이 (같은 (대화, 턴)의 두 요청, 이미지 단위 bootstrap 10,000회, seed 1234, 95% CI):

| 비교 (A − B) | followup EM 차이 (pp) [95% CI] | TTFT 차이 (ms) [95% CI] | TTFT 비율 A/B [95% CI] |
|---|---|---|---|
| Ours − HyperInfer | -2.50 [-3.18, -1.81] | -115.2 [-115.7, -114.6] | 0.275 [0.274, 0.276] |
| Ours − FullLoad | -3.31 [-4.11, -2.52] | -56.8 [-57.2, -56.5] | 0.435 [0.433, 0.436] |
| Ours − ReComp | -3.34 [-4.13, -2.56] | -681.2 [-682.2, -680.2] | 0.060 [0.060, 0.060] |
| HyperInfer − FullLoad | -0.81 [-1.34, -0.31] | +58.3 [+57.8, +58.9] | 1.580 [1.574, 1.587] |

HyperInfer (followup 요청 평균):

- fallback 비율(layer·요청 평균) **11.8%**, fallback layer가 하나라도 있는 요청 100.0%, 평균 Jaccard **0.388**, prefetch로 채운 비율(layer 1 이후 사용 집합 중) **49.6%**, hook 시간 **114.0 ms**/followup.
- K·V chunk 읽기 비율 57.4%. prefetch로 읽은 양 36.40 MB, 읽고 쓰지 않은 양 0.03 MB, 주 thread가 동기로 읽은 양 76.98 MB / followup. probe 읽기 36.83 MB.
- hook 안: 선택 계산 19.0 ms, 빠진 KV 동기 읽기 41.8 ms, GPU 적재 12.2 ms, GPU 동기화 대기 17.6 ms. prefill 158.0 ms. 멈춤 뒤에 시작된 읽기 0건 / 작업 284,270건.

- Ours: 읽기 36회 / 48.50 MB, hook 1.9 ms, prefill 42.9 ms. FullLoad: 읽기 72회 / 193.42 MB, hook 63.4 ms, prefill 99.6 ms.
- T1 생성 토큰이 네 방법에서 같은 이미지: 398 / 398장.
- GPU 메모리 최대 할당 12.48 GiB, 최대 예약 22.29 GiB.

DEV 40장 (gate용 실행; IMPRESS는 여기서만):

| 방법 | followup EM | T1 EM | T2 EM | T3 EM | TTFT 평균 (ms) | p50 | p95 | SSD MB/followup | 읽기 호출/followup | T1 TTFT 평균 (ms) |
|---|---|---|---|---|---|---|---|---|---|---|
| ReComp | 66.01 | 65.87 | 68.25 | 63.76 | 726.6 | 725.0 | 744.7 | 0.00 | 0.0 | 721.5 |
| FullLoad | 66.01 | 65.87 | 68.25 | 63.76 | 100.5 | 100.3 | 106.3 | 193.58 | 72.0 | 721.5 |
| IMPRESS | 64.81 | 65.87 | 67.20 | 62.43 | 165.2 | 163.8 | 170.6 | 150.19 | 126.4 | 721.8 |
| HyperInfer | 64.81 | 65.87 | 67.20 | 62.43 | 159.1 | 156.5 | 171.3 | 150.21 | 394.6 | 721.5 |
| Ours | 64.42 | 65.87 | 66.67 | 62.17 | 43.5 | 42.8 | 44.4 | 48.54 | 36.0 | 721.7 |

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

- gate 4장: 2026-12-19 03:11 – 03:25 UTC, 장치 쓰기 2.6 GB, 요청당 0.393 s.
- DEV 40장: 2026-12-19 03:25 – 05:10 UTC, 장치 쓰기 21.1 GB, 요청당 0.395 s.
- 본실험: 2026-12-19 05:10 – 11:26 UTC, 장치 쓰기 199.5 GB, 요청당 0.463 s.
- 이 설정 전체 장치 쓰기(첫 표본부터): 223.2 GB. 실행 전 예상 8.7시간 / 217 GB; DEV 기준 본실험 예상 6.3시간 / 196 GB.

## 4. 기존 테스트

- transformers 4.57.6: 테스트 1172개, 실패·오류 5건 — 이 작업 전부터 있던 것 5건, 새 실패 **0건** → PASS
- transformers 5.13.1: 테스트 1172개, 실패·오류 7건 — 이 작업 전부터 있던 것 6건, 새 실패 **0건**, 타이밍에 달린 기존 테스트 1건(62절 규칙대로 기록만) → PASS

