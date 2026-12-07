# MT-VQA 25k: Ours를 균등 25%로 바꾼 본실험 (mtvqa_uniform_20261130T040305Z)

작성 2026-12-07 09:58 UTC. 계약: `docs/mtvqa_uniform_contract.md` (SHA256 `a2ab5c9f2bbb7a84…`). 측정 보고이며 GO/NO-GO 판정은 없다.

Ours에서 PyramidKV식 layer 배분을 뺐다. 새 Ours는 모든 layer에서 k_l = ceil(0.25·N)개를 남긴다. 중요도(image-only VisionZip), 원래 토큰 순서 저장, packed store, 비동기 읽기는 그대로다. LLaVA-1.5는 HyperInfer와 Ours를 새로 쟀고 ReComp·FullLoad·IMPRESS는 2026-11-18 기록과 짝지었다. LLaVA-NeXT는 원본 LLaVA 토큰열로 ReComp, FullLoad, HyperInfer, Ours를 한 실행에서 쟀다(IMPRESS는 dev 40장에서만).

## 진행 상태

- 드라이버 단계: `next:main_phase`, 완료 요청 452,508 / 452,508, 누적 장치 쓰기량 121047.81 GB(드라이버 시작 이후, 장치 전체 커널 카운터).
- 실행 전 예상: 요청 452,508개, 쓰기량 120.54 TB (LLaVA-1.5 17.91 TB, LLaVA-NeXT 102.63 TB), 소요 149시간(6.2일).
- gate 테스트: **PASS** (transformers 4.57.6: 1056개 실행, 새 실패 0개; transformers 5.13.1: 1074개 실행, 새 실패 0개)
- gate tokens (LLaVA-NeXT T1 프롬프트 = 원본 LLaVA 토큰 ID): **PASS** (25,000 / 25,000; T2–T3 대리 이력 50,000 / 50,000)

## LLaVA-1.5-7B

### 결과 표

| 방법 | 실행일 (UTC) | followup VQA score | (소문자 보조) | TTFT 평균 (ms) | p50 | p95 | SSD MB/followup | 읽기 호출 수/followup |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| ReComp | 2026-11-18 – 11-19 | 48.61 | 74.93 | 122.6 | 133.0 | 135.9 | 0.0 | 0.0 |
| FullLoad | 2026-11-18 – 11-19 | 48.59 | 74.92 | 118.4 | 117.8 | 129.0 | 302.0 | 64.0 |
| IMPRESS | 2026-11-18 – 11-19 | 48.11 | 74.23 | 240.6 | 237.8 | 268.4 | 263.4 | 99.3 |
| HyperInfer | 2026-11-30 – 12-01 (이번 실행) | 48.11 | 74.23 | 242.1 | 242.6 | 254.7 | 263.4 | 183.8 |
| Ours | 2026-11-30 – 12-01 (이번 실행) | 47.23 | 72.95 | 74.0 | 73.7 | 76.1 | 75.5 | 32.0 |

25,000 images, followup(T2–T3) 50,000요청 기준. Ours의 턴별 점수는 T1 48.66 / T2 47.20 / T3 47.27, T1 TTFT 평균 112.3 ms. main 요청 구간 21.8시간. ReComp·FullLoad·IMPRESS는 2026-11-18 실행의 같은 이미지·대화·턴 기록이다(**날짜가 다른 실행끼리의 비교**).

### 짝지은 비교 (이미지 단위 bootstrap 10,000회, seed 1234, 95% CI)

| 비교 | VQA score 차이 (pp) | (소문자 보조) | TTFT 차이 (ms) | TTFT 비율 | 생성 토큰이 같은 followup |
|---|---|---|---|---|---:|
| Ours − HyperInfer | -0.88 [-1.06, -0.70] | -1.28 [-1.50, -1.07] | -168.1 [-168.2, -168.0] | 0.306 [0.305, 0.306] | 43,005 / 50,000 |
| Ours − IMPRESS | -0.88 [-1.06, -0.70] | -1.28 [-1.50, -1.07] | -166.6 [-166.8, -166.5] | 0.307 [0.307, 0.308] | 43,005 / 50,000 |
| Ours − FullLoad | -1.35 [-1.52, -1.18] | -1.97 [-2.17, -1.77] | -44.4 [-44.5, -44.4] | 0.625 [0.624, 0.625] | 43,694 / 50,000 |
| Ours − ReComp | -1.37 [-1.54, -1.21] | -1.98 [-2.18, -1.78] | -48.6 [-48.7, -48.6] | 0.603 [0.603, 0.604] | 43,763 / 50,000 |

차이는 Ours − 상대, 비율은 Ours / 상대(평균의 비)다. HyperInfer는 같은 실행, ReComp·FullLoad·IMPRESS는 2026-11-18 기록이다. 날짜 간 변동은 아래 파일럿의 재측정 값을 본다.

### gate

| gate | 4장 | 40장 |
|---|---|---|
| U1. 모든 layer k_l = ceil(0.25·N), 읽기 바이트 = 기존 Ours | PASS (이미지 4 / 4) | PASS (이미지 40 / 40) |
| U2. Ours store의 K·V 행 = FullLoad store의 같은 토큰 행 | PASS (이미지 4 / 4) | PASS (이미지 40 / 40) |
| U3. 질문 무관 | PASS (이미지 4 / 4) | PASS (이미지 40 / 40) |
| U4a. Ours 동기 = 비동기 | PASS (12 / 12) | PASS (120 / 120) |
| U4b. Ours 두 번 실행 동일 | PASS (12 / 12) | PASS (120 / 120) |
| U5. T1 생성 토큰 | PASS (대화 4 / 4) | PASS (대화 40 / 40) |
| H1. HyperInfer 출력 = IMPRESS | PASS (12 / 12) | PASS (120 / 120) |
| H2. prefetch 끔 ≡ IMPRESS | PASS (12 / 12) | PASS (120 / 120) |
| H3. 읽지 않은 KV를 쓰지 않음 | PASS | PASS |
| H4. HyperInfer 두 번 실행 | PASS (12 / 12) | PASS (120 / 120) |
| H5. 멈춤 확인 | PASS | PASS |
| H6. HyperInfer 토큰 = 11/18 IMPRESS 기록 | PASS (12 / 12) | PASS (120 / 120) |

admission: **PASS**

### 파일럿 (dev 40장, 같은 세션)

| 방법 | followup VQA score | (소문자 보조) | TTFT 평균 (ms) | p50 | p95 | SSD MB/followup |
|---|---:|---:|---:|---:|---:|---:|
| FullLoad | 45.75 | 70.75 | 115.6 | 114.8 | 121.0 | 302.0 |
| IMPRESS | 48.88 | 73.88 | 245.9 | 246.3 | 257.8 | 262.3 |
| HyperInfer | 48.88 | 73.88 | 235.8 | 236.8 | 249.1 | 262.3 |
| Ours | 44.88 | 69.87 | 73.5 | 73.4 | 75.5 | 75.5 |

같은 세션의 TTFT 비율: Ours / HyperInfer 0.312 [0.308, 0.315], Ours / FullLoad 0.636 [0.631, 0.640], HyperInfer / IMPRESS 0.959 [0.953, 0.966]. 이 단계는 9 arm을 번갈아 돌렸다.
- 날짜 간 변동, FullLoad: 이번 세션 / 2026-11-18 기록의 followup TTFT 비율 0.984 [0.970, 0.997], T1 0.997 [0.989, 1.005]; 생성 토큰이 같은 요청 120 / 120.
- 날짜 간 변동, IMPRESS: 이번 세션 / 2026-11-18 기록의 followup TTFT 비율 1.018 [1.004, 1.031], T1 0.973 [0.964, 0.984]; 생성 토큰이 같은 요청 120 / 120.

### 부록. 참고 행: 기존 Ours (PyramidKV식 배분)

2026-11-18 실행의 Ours(`PYR-b20`, 재배열 저장): followup VQA score 47.21, TTFT 평균 74.7 ms, SSD 75.5 MB/followup (2026-11-18 – 11-19). Ours(균등) − 기존 Ours: 점수 +0.03 [-0.10, +0.15] pp, TTFT 비율 0.990 [0.990, 0.990]. 비교표에는 넣지 않는다. 날짜·실행 조건이 다른 기록과의 비교다.

## LLaVA-NeXT-7B

### 결과 표

| 방법 | 실행일 (UTC) | followup VQA score | (소문자 보조) | TTFT 평균 (ms) | p50 | p95 | SSD MB/followup | 읽기 호출 수/followup |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| ReComp | 2026-12-01 – 12-07 (이번 실행) | 51.83 | 79.03 | 529.9 | 532.5 | 672.7 | 0.0 | 0.0 |
| FullLoad | 2026-12-01 – 12-07 (이번 실행) | 51.85 | 79.03 | 529.4 | 517.3 | 685.9 | 1172.4 | 64.0 |
| HyperInfer | 2026-12-01 – 12-07 (이번 실행) | 48.55 | 74.42 | 744.1 | 735.9 | 928.8 | 1043.5 | 168.2 |
| Ours | 2026-12-01 – 12-07 (이번 실행) | 50.21 | 76.78 | 161.8 | 161.1 | 194.4 | 307.8 | 33.0 |

25,000 images, followup(T2–T3) 50,000요청 기준. Ours의 턴별 점수는 T1 51.75 / T2 50.01 / T3 50.41, T1 TTFT 평균 528.7 ms. main 요청 구간 138.8시간. 네 방법 모두 이번 실행에서 대화마다 번갈아 쟀다. IMPRESS는 main에 없다(아래 파일럿 표).

### 짝지은 비교 (이미지 단위 bootstrap 10,000회, seed 1234, 95% CI)

| 비교 | VQA score 차이 (pp) | (소문자 보조) | TTFT 차이 (ms) | TTFT 비율 | 생성 토큰이 같은 followup |
|---|---|---|---|---|---:|
| Ours − HyperInfer | +1.66 [+1.43, +1.88] | +2.36 [+2.11, +2.63] | -582.2 [-583.5, -581.1] | 0.218 [0.217, 0.218] | 39,293 / 50,000 |
| Ours − FullLoad | -1.64 [-1.82, -1.46] | -2.25 [-2.46, -2.04] | -367.6 [-368.9, -366.3] | 0.306 [0.305, 0.306] | 43,152 / 50,000 |
| Ours − ReComp | -1.62 [-1.80, -1.44] | -2.25 [-2.45, -2.04] | -368.1 [-368.9, -367.3] | 0.305 [0.305, 0.306] | 43,172 / 50,000 |

차이는 Ours − 상대, 비율은 Ours / 상대(평균의 비)다. 모두 같은 실행 안의 비교다. Ours − IMPRESS는 dev 40장 값만 있다(아래).

### gate

| gate | 4장 | 40장 |
|---|---|---|
| U1. 모든 layer k_l = ceil(0.25·N), 읽기 바이트 = 기존 Ours | PASS (이미지 4 / 4) | PASS (이미지 40 / 40) |
| U2. Ours store의 K·V 행 = FullLoad store의 같은 토큰 행 | PASS (이미지 4 / 4) | PASS (이미지 40 / 40) |
| U3. 질문 무관 | PASS (이미지 4 / 4) | PASS (이미지 40 / 40) |
| U4a. Ours 동기 = 비동기 | PASS (12 / 12) | PASS (120 / 120) |
| U4b. Ours 두 번 실행 동일 | PASS (12 / 12) | PASS (120 / 120) |
| U5. T1 생성 토큰 | PASS (대화 4 / 4) | PASS (대화 40 / 40) |
| H1. HyperInfer 출력 = IMPRESS | PASS (12 / 12) | PASS (120 / 120) |
| H2. prefetch 끔 ≡ IMPRESS | PASS (12 / 12) | PASS (120 / 120) |
| H3. 읽지 않은 KV를 쓰지 않음 | PASS | PASS |
| H4. HyperInfer 두 번 실행 | PASS (12 / 12) | PASS (120 / 120) |
| H5. 멈춤 확인 | PASS | PASS |

admission: **PASS**

### 파일럿 (dev 40장, 같은 세션)

| 방법 | followup VQA score | (소문자 보조) | TTFT 평균 (ms) | p50 | p95 | SSD MB/followup |
|---|---:|---:|---:|---:|---:|---:|
| ReComp | 49.00 | 74.00 | 528.0 | 560.3 | 703.1 | 0.0 |
| FullLoad | 49.00 | 74.00 | 499.6 | 527.5 | 628.0 | 1164.2 |
| IMPRESS | 45.25 | 69.00 | 749.6 | 780.9 | 956.0 | 1029.0 |
| HyperInfer | 45.25 | 69.00 | 736.8 | 753.6 | 942.0 | 1029.0 |
| Ours | 42.62 | 68.88 | 146.1 | 147.5 | 177.4 | 305.9 |

같은 세션의 TTFT 비율: Ours / HyperInfer 0.198 [0.192, 0.205], Ours / FullLoad 0.292 [0.282, 0.305], HyperInfer / IMPRESS 0.983 [0.970, 0.999]. 이 단계는 10 arm을 번갈아 돌렸다.
- 참고: ReComp T1 토큰이 v3 기록(legacy 토큰열)과 같은 대화 40 / 40 (판정 아님).

### 부록. 참고 행: 기존 Ours (PyramidKV식 배분)

2026-11-14 실행의 Ours(`PYR-beta-raw`, legacy 토큰열): followup VQA score 50.85, TTFT 평균 228.3 ms, SSD 307.8 MB/followup (2026-11-14 – 11-15). Ours(균등) − 기존 Ours: 점수 -0.64 [-0.79, -0.50] pp, TTFT 비율 0.709 [0.708, 0.710]. 비교표에는 넣지 않는다. 날짜·실행 조건이 다른 기록과의 비교다.

## 실행 뒤 확인 (판정 아님)

- main 이미지의 layer 배분: {"l15": {"main_images": 25000, "images_with_uniform_counts": 25000}, "next": {"main_images": 25000, "images_with_uniform_counts": 25000}}
- 이 실행 밖의 기존 파일: 목록이 달라짐(추가된 파일은 다른 작업; gates/posthoc.json 참고)

## 재현

- 실행: `scripts/run_mtvqa_uniform.sh runs/mtvqa_uniform_20261130T040305Z`.
- 코드: `scripts/mtvqa_uniform_common.py`, `scripts/ours_uniform_common.py`, `scripts/255`(실행; `249`를 불러 씀), `256`(gate), `257`(보고서), 테스트 `tests/test_mtvqa_uniform.py`.
