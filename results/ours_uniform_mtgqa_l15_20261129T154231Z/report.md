# LLaVA-1.5-7B × MT-GQA: Ours를 균등 25%로 바꿔 다시 측정 (ours_uniform_mtgqa_l15_20261129T154231Z)

작성 2026-11-29 18:29 UTC. 계약: `docs/ours_uniform_mtgqa_l15_contract.md` (SHA256 `6e363f72ea03b5d3…`). 측정 보고이며 GO/NO-GO 판정은 없다.

Ours에서 PyramidKV식 layer 배분(`PYR-b20`)을 뺐다. 새 Ours는 모든 layer에서 k_l = ceil(0.25·N)개를 남긴다(균등 문서 `results/llava15_mt_gqa_20261112T062708Z/layer_budget_llava15_U25.json`). 중요도(image-only VisionZip), 원래 토큰 순서 저장, packed store, 비동기 읽기는 그대로다. 이번에 새로 잰 것은 Ours뿐이고, 나머지 방법은 기존 실행의 같은 이미지·대화·턴 기록이다.

## 요약

- Ours(균등 25%): followup EM 63.28%, TTFT 평균 73.6 ms (p50 73.6, p95 75.2), SSD 75.5 MB/followup, 읽기 호출 32.0회/followup. 398 images, 4,061 dialogues, 12,183요청.
- Ours − HyperInfer: EM -1.23 [-1.99, -0.51] pp, TTFT 비율 Ours / HyperInfer 0.313 [0.312, 0.313].
- Ours − IMPRESS: EM -1.23 [-1.99, -0.51] pp, TTFT 비율 Ours / IMPRESS 0.301 [0.300, 0.301].
- Ours − FullLoad: EM -2.08 [-2.82, -1.35] pp, TTFT 비율 Ours / FullLoad 0.634 [0.633, 0.636].
- Ours − ReComp: EM -1.99 [-2.73, -1.29] pp, TTFT 비율 Ours / ReComp 0.584 [0.583, 0.585].
- 참고(기존 Ours `PYR-b20` 대비): EM -0.17 [-0.66, +0.32] pp, TTFT 비율 0.996 [0.994, 0.997], 읽기 바이트는 모든 요청에서 같다(gate 1).
- 상대 방법의 값은 다른 날짜에 잰 기록이다(아래 표의 실행일). 날짜 간 변동은 4절의 FullLoad 재측정 값을 본다.

## 1. 결과 표

| 방법 | 실행일 (UTC) | followup EM (%) | TTFT 평균 (ms) | p50 | p95 | SSD MB/followup | 읽기 호출 수/followup |
|---|---|---:|---:|---:|---:|---:|---:|
| ReComp | 2026-11-20 | 65.28 | 126.1 | 134.5 | 136.7 | 0.0 | 0.0 |
| FullLoad | 2026-11-20 | 65.37 | 116.1 | 115.4 | 123.2 | 302.0 | 64.0 |
| IMPRESS | 2026-11-20 | 64.52 | 244.8 | 243.8 | 260.9 | 267.6 | 99.0 |
| HyperInfer | 2026-11-25 | 64.52 | 235.4 | 235.5 | 244.2 | 267.6 | 192.6 |
| Ours | 2026-11-29 (이번 실행) | 63.28 | 73.6 | 73.6 | 75.2 | 75.5 | 32.0 |

EM, TTFT, 읽기량은 재사용 턴(T2–T3, 8,122요청) 기준이다. Ours만 이번 실행의 값이고 나머지는 기존 실행의 같은 이미지·대화·턴 기록이다 (ReComp·FullLoad·IMPRESS: `runs/llava15_mt_gqa_main_20261120T165001Z`, HyperInfer: `runs/mt_gqa_hyperinfer_v2_20261125T034057Z`). Ours의 턴별 EM은 T1 59.39 / T2 62.89 / T3 63.68, T1(픽셀부터 계산) TTFT 평균은 108.7 ms다. 이미지의 N은 576–576, layer당 저장 행 수 k는 144–144다.

## 2. 짝지은 비교 (이미지 단위 bootstrap 10,000회, seed 1234, 95% CI)

| 비교 | EM 차이 (pp) [95% CI] | TTFT 차이 (ms) [95% CI] | TTFT 비율 [95% CI] | Ours만 정답 / 상대만 정답 | 생성 토큰이 같은 followup |
|---|---|---|---|---:|---:|
| Ours − HyperInfer | -1.23 [-1.99, -0.51] | -161.8 [-162.2, -161.3] | 0.313 [0.312, 0.313] | 363 / 463 | 6,989 / 8,122 |
| Ours − IMPRESS | -1.23 [-1.99, -0.51] | -171.2 [-171.8, -170.6] | 0.301 [0.300, 0.301] | 363 / 463 | 6,989 / 8,122 |
| Ours − FullLoad | -2.08 [-2.82, -1.35] | -42.4 [-42.7, -42.1] | 0.634 [0.633, 0.636] | 280 / 449 | 7,113 / 8,122 |
| Ours − ReComp | -1.99 [-2.73, -1.29] | -52.4 [-52.7, -52.2] | 0.584 [0.583, 0.585] | 280 / 442 | 7,123 / 8,122 |

차이는 Ours − 상대, 비율은 Ours / 상대(평균의 비)다. 같은 이미지·대화·턴끼리 짝지었다. **날짜가 다른 실행끼리의 비교다**: Ours는 이번 실행, 상대는 위 표의 실행일에 잰 기록이다. 또 이번 본실험은 Ours 한 arm만 돌았고, 기존 본실험은 대화마다 4 arm을 번갈아 돌렸다(HyperInfer 실행은 한 arm).

## 3. gate

| gate | 4장 | DEV 40장 |
|---|---|---|
| 1. 모든 layer k_l = ceil(0.25·N), 읽기 바이트 = 기존 Ours | PASS (이미지 4 / 4, 요청 98 / 98) | PASS (이미지 40 / 40, 요청 756 / 756) |
| 2. Ours store의 K·V 행 = FullLoad store의 같은 토큰 행 (비트 단위) | PASS (이미지 4 / 4, K·V 행 36,864개 중 다른 행 0) | PASS (이미지 40 / 40, K·V 행 368,640개 중 다른 행 0) |
| 3. 질문 무관 (인덱스 표·행 수·배치) | PASS (이미지 4 / 4) | PASS (이미지 40 / 40) |
| 4a. Ours 동기 = 비동기 | PASS (147 / 147) | PASS (1,134 / 1,134) |
| 4b. Ours 두 번 실행 동일 | PASS (147 / 147) | PASS (1,134 / 1,134) |
| 5. T1 생성 토큰 = 기존 다섯 기록 | PASS (대화 49 / 49) | PASS (대화 378 / 378) |
| 6. 기존 테스트에 새 실패 없음 | PASS | (공통) |

admission: **PASS**

- 테스트, transformers 4.57.6: 1048개 실행, 새 실패 0개, 이전부터 실패하던 테스트 5개.
- 테스트, transformers 5.13.1: 1066개 실행, 새 실패 0개, 이전부터 실패하던 테스트 5개.
- 새 테스트 `tests/test_ours_uniform.py`: 23개, 통과.
- 4장, gate 3 참고(판정 아님): 질문 쌍 12개 중 프롬프트 토큰 길이가 같은 쌍 2개는 payload까지 같은 쌍이 2개, 길이가 다른 쌍 10개는 0개다.
- DEV 40장, gate 3 참고(판정 아님): 질문 쌍 120개 중 프롬프트 토큰 길이가 같은 쌍 11개는 payload까지 같은 쌍이 11개, 길이가 다른 쌍 109개는 0개다.

## 4. 파일럿(DEV 40장): FullLoad를 같은 세션에서 다시 잼

| 방법 | followup EM (%) | TTFT 평균 (ms) | p50 | p95 | SSD MB/followup |
|---|---:|---:|---:|---:|---:|
| FullLoad (이번 세션) | 67.33 | 113.3 | 112.8 | 117.9 | 302.0 |
| Ours | 64.95 | 73.1 | 73.0 | 74.8 | 75.5 |
| ReComp (기존 기록) | 66.53 | 126.1 | 134.4 | 136.6 | 0.0 |
| FullLoad (기존 기록) | 67.33 | 115.4 | 115.0 | 122.7 | 302.0 |
| IMPRESS (기존 기록) | 66.27 | 245.4 | 244.3 | 264.9 | 267.1 |
| HyperInfer (기존 기록) | 66.27 | 234.9 | 235.0 | 243.5 | 267.1 |

날짜 간 변동: 같은 DEV 요청에서 FullLoad의 followup TTFT는 이번 세션 / 기존 기록 = 0.982 [0.973, 0.991], T1 TTFT는 0.997 [0.996, 0.998]다. 생성 토큰은 1,134 / 1,134요청에서 기존 기록과 같다. 같은 세션 안에서 Ours / FullLoad TTFT 비율은 0.645 [0.643, 0.647]다. 이 단계는 4 arm(FullLoad, Ours 동기, Ours, Ours 두 번째)을 번갈아 돌렸다.

## 5. 본실험 전체 확인 (posthoc, 판정 아님)

- layer 배분: 398 / 398 이미지에서 모든 layer k_l = ceil(0.25·N). 읽기 바이트가 기존 Ours 기록과 같은 followup 8,122 / 8,122.
- T1 생성 토큰이 기존 다섯 기록(ReComp, FullLoad, IMPRESS, 기존 Ours, HyperInfer)과 모두 같은 대화 4,061 / 4,061.
- 이 실행 밖의 `results/`, `runs/`, `kvstore*` 기존 파일: 목록이 달라짐(추가된 파일은 다른 작업; gates/posthoc.json 참고).
- 본실험 요청 구간 0.48시간. 누적 장치 쓰기량(드라이버 시작 이후, 장치 전체 커널 카운터): 65.64 GB.

## 부록. 참고 행: 기존 Ours (PyramidKV식 배분)

| 방법 | 실행일 (UTC) | followup EM (%) | TTFT 평균 (ms) | p50 | p95 | SSD MB/followup | 읽기 호출 수/followup |
|---|---|---:|---:|---:|---:|---:|---:|
| 기존 Ours (`PYR-b20`) | 2026-11-20 | 63.46 | 74.0 | 73.5 | 79.7 | 75.5 | 32.0 |

Ours(균등) − 기존 Ours: EM -0.17 [-0.66, +0.32] pp, TTFT 차이 -0.3 [-0.4, -0.2] ms, TTFT 비율 0.996 [0.994, 0.997]. Ours만 정답 190 / 기존 Ours만 정답 204, 생성 토큰이 같은 followup 7,547 / 8,122. 이 행은 비교표에 넣지 않는다. 날짜가 다른 실행끼리의 비교다.

## 재현

- 실행: `scripts/run_ours_uniform_mtgqa.sh runs/ours_uniform_mtgqa_l15_20261129T154231Z` (freeze → 테스트 → gate → dev → admission → main → posthoc → 보고서).
- 코드: `scripts/ours_uniform_common.py`(벡터 교체, store 검사, 통계), `scripts/252`(실행), `253`(gate), `254`(보고서), 테스트 `tests/test_ours_uniform.py`.
- 요청별 기록: `runs/ours_uniform_mtgqa_l15_20261129T154231Z/llava15/<phase>/images/<image>/<attempt>/raw.jsonl.gz`, gate: `runs/ours_uniform_mtgqa_l15_20261129T154231Z/gates/`.
