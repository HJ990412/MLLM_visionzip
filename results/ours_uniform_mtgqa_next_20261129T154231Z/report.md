# LLaVA-NeXT-7B × MT-GQA: Ours를 균등 25%로 바꿔 다시 측정 (ours_uniform_mtgqa_next_20261129T154231Z)

작성 2026-11-29 17:42 UTC. 계약: `docs/ours_uniform_mtgqa_next_contract.md` (SHA256 `7f2c8a223b9bb131…`). 측정 보고이며 GO/NO-GO 판정은 없다.

Ours에서 PyramidKV식 layer 배분(`PYR-beta-raw`)을 뺐다. 새 Ours는 모든 layer에서 k_l = ceil(0.25·N)개를 남긴다(균등 문서 `results/layer_budget_kv25_20261105T125754Z/layer_budget_llava_U.json`). 중요도(image-only VisionZip), 원래 토큰 순서 저장, packed store, 비동기 읽기는 그대로다. 이번에 새로 잰 것은 Ours뿐이고, 나머지 방법은 기존 실행의 같은 이미지·대화·턴 기록이다.

## 요약

- Ours(균등 25%): followup EM 66.46%, TTFT 평균 142.9 ms (p50 143.3, p95 160.7), SSD 308.0 MB/followup, 읽기 호출 33.0회/followup. 398 images, 4,061 dialogues, 12,183요청.
- Ours − HyperInfer: EM +5.37 [+4.40, +6.34] pp, TTFT 비율 Ours / HyperInfer 0.196 [0.195, 0.198].
- Ours − IMPRESS: EM +5.37 [+4.40, +6.34] pp, TTFT 비율 Ours / IMPRESS 0.197 [0.196, 0.198].
- Ours − FullLoad: EM -1.99 [-2.71, -1.27] pp, TTFT 비율 Ours / FullLoad 0.299 [0.297, 0.301].
- Ours − ReComp: EM -2.27 [-2.99, -1.53] pp, TTFT 비율 Ours / ReComp 0.270 [0.268, 0.272].
- 참고(기존 Ours `PYR-beta-raw` 대비): EM -1.00 [-1.57, -0.41] pp, TTFT 비율 0.956 [0.953, 0.959], 읽기 바이트는 모든 요청에서 같다(gate 1).
- 상대 방법의 값은 다른 날짜에 잰 기록이다(아래 표의 실행일). 날짜 간 변동은 4절의 FullLoad 재측정 값을 본다.

## 1. 결과 표

| 방법 | 실행일 (UTC) | followup EM (%) | TTFT 평균 (ms) | p50 | p95 | SSD MB/followup | 읽기 호출 수/followup |
|---|---|---:|---:|---:|---:|---:|---:|
| ReComp | 2026-11-24 | 68.73 | 529.2 | 532.0 | 595.3 | 0.0 | 0.0 |
| FullLoad | 2026-11-24 | 68.46 | 478.1 | 481.1 | 588.5 | 1173.9 | 64.0 |
| IMPRESS | 2026-11-24 | 61.09 | 725.3 | 729.1 | 854.4 | 1052.5 | 123.9 |
| HyperInfer | 2026-11-25 | 61.09 | 727.6 | 733.1 | 866.3 | 1052.5 | 165.9 |
| Ours | 2026-11-29 (이번 실행) | 66.46 | 142.9 | 143.3 | 160.7 | 308.0 | 33.0 |

EM, TTFT, 읽기량은 재사용 턴(T2–T3, 8,122요청) 기준이다. Ours만 이번 실행의 값이고 나머지는 기존 실행의 같은 이미지·대화·턴 기록이다 (ReComp·FullLoad·IMPRESS: `runs/mt_gqa_main_v2_20261124T051939Z`, HyperInfer: `runs/mt_gqa_hyperinfer_v2_20261125T034057Z`). Ours의 턴별 EM은 T1 63.24 / T2 65.92 / T3 67.00, T1(픽셀부터 계산) TTFT 평균은 522.9 ms다. 이미지의 N은 1,344–2,880, layer당 저장 행 수 k는 336–720다.

## 2. 짝지은 비교 (이미지 단위 bootstrap 10,000회, seed 1234, 95% CI)

| 비교 | EM 차이 (pp) [95% CI] | TTFT 차이 (ms) [95% CI] | TTFT 비율 [95% CI] | Ours만 정답 / 상대만 정답 | 생성 토큰이 같은 followup |
|---|---|---|---|---:|---:|
| Ours − HyperInfer | +5.37 [+4.40, +6.34] | -584.7 [-592.9, -576.6] | 0.196 [0.195, 0.198] | 882 / 446 | 6,279 / 8,122 |
| Ours − IMPRESS | +5.37 [+4.40, +6.34] | -582.4 [-590.3, -574.5] | 0.197 [0.196, 0.198] | 882 / 446 | 6,279 / 8,122 |
| Ours − FullLoad | -1.99 [-2.71, -1.27] | -335.2 [-341.0, -329.3] | 0.299 [0.297, 0.301] | 300 / 462 | 7,062 / 8,122 |
| Ours − ReComp | -2.27 [-2.99, -1.53] | -386.3 [-392.9, -379.7] | 0.270 [0.268, 0.272] | 285 / 469 | 7,077 / 8,122 |

차이는 Ours − 상대, 비율은 Ours / 상대(평균의 비)다. 같은 이미지·대화·턴끼리 짝지었다. **날짜가 다른 실행끼리의 비교다**: Ours는 이번 실행, 상대는 위 표의 실행일에 잰 기록이다. 또 이번 본실험은 Ours 한 arm만 돌았고, 기존 본실험은 대화마다 4 arm을 번갈아 돌렸다(HyperInfer 실행은 한 arm).

## 3. gate

| gate | 4장 | DEV 40장 |
|---|---|---|
| 1. 모든 layer k_l = ceil(0.25·N), 읽기 바이트 = 기존 Ours | PASS (이미지 4 / 4, 요청 98 / 98) | PASS (이미지 40 / 40, 요청 756 / 756) |
| 2. Ours store의 K·V 행 = FullLoad store의 같은 토큰 행 (비트 단위) | PASS (이미지 4 / 4, K·V 행 144,384개 중 다른 행 0, separator 행 11,520개 중 0) | PASS (이미지 40 / 40, K·V 행 1,397,760개 중 다른 행 0, separator 행 97,792개 중 0) |
| 3. 질문 무관 (인덱스 표·행 수·배치) | PASS (이미지 4 / 4) | PASS (이미지 40 / 40) |
| 4a. Ours 동기 = 비동기 | PASS (147 / 147) | PASS (1,134 / 1,134) |
| 4b. Ours 두 번 실행 동일 | PASS (147 / 147) | PASS (1,134 / 1,134) |
| 5. T1 생성 토큰 = 기존 다섯 기록 | PASS (대화 49 / 49) | PASS (대화 378 / 378) |
| 6. 기존 테스트에 새 실패 없음 | PASS | (공통) |

admission: **PASS**

- 테스트, transformers 4.57.6: 1001개 실행, 새 실패 0개, 이전부터 실패하던 테스트 5개.
- 테스트, transformers 5.13.1: 1019개 실행, 새 실패 0개, 이전부터 실패하던 테스트 5개.
- 새 테스트 `tests/test_ours_uniform.py`: 23개, 통과.
- 4장, gate 3 참고(판정 아님): 질문 쌍 12개 중 프롬프트 토큰 길이가 같은 쌍 2개는 payload까지 같은 쌍이 2개, 길이가 다른 쌍 10개는 0개다.
- DEV 40장, gate 3 참고(판정 아님): 질문 쌍 120개 중 프롬프트 토큰 길이가 같은 쌍 11개는 payload까지 같은 쌍이 11개, 길이가 다른 쌍 109개는 2개다.

## 4. 파일럿(DEV 40장): FullLoad를 같은 세션에서 다시 잼

| 방법 | followup EM (%) | TTFT 평균 (ms) | p50 | p95 | SSD MB/followup |
|---|---:|---:|---:|---:|---:|
| FullLoad (이번 세션) | 69.18 | 476.4 | 502.2 | 567.3 | 1166.9 |
| Ours | 68.12 | 142.0 | 142.6 | 156.7 | 306.8 |
| ReComp (기존 기록) | 69.44 | 525.3 | 529.1 | 573.7 | 0.0 |
| FullLoad (기존 기록) | 69.18 | 468.8 | 472.3 | 544.5 | 1166.9 |
| IMPRESS (기존 기록) | 61.38 | 722.8 | 726.7 | 823.0 | 1041.1 |
| HyperInfer (기존 기록) | 61.38 | 720.3 | 716.7 | 826.1 | 1041.1 |

날짜 간 변동: 같은 DEV 요청에서 FullLoad의 followup TTFT는 이번 세션 / 기존 기록 = 1.016 [0.990, 1.041], T1 TTFT는 1.000 [0.999, 1.000]다. 생성 토큰은 1,134 / 1,134요청에서 기존 기록과 같다. 같은 세션 안에서 Ours / FullLoad TTFT 비율은 0.298 [0.290, 0.307]다. 이 단계는 4 arm(FullLoad, Ours 동기, Ours, Ours 두 번째)을 번갈아 돌렸다.

## 5. 본실험 전체 확인 (posthoc, 판정 아님)

- layer 배분: 398 / 398 이미지에서 모든 layer k_l = ceil(0.25·N). 읽기 바이트가 기존 Ours 기록과 같은 followup 8,122 / 8,122.
- T1 생성 토큰이 기존 다섯 기록(ReComp, FullLoad, IMPRESS, 기존 Ours, HyperInfer)과 모두 같은 대화 4,061 / 4,061.
- 이 실행 밖의 `results/`, `runs/`, `kvstore*` 기존 파일: 목록이 달라짐(추가된 파일은 다른 작업; gates/posthoc.json 참고).
- 본실험 요청 구간 1.23시간. 누적 장치 쓰기량(드라이버 시작 이후, 장치 전체 커널 카운터): 241.15 GB.

## 부록. 참고 행: 기존 Ours (PyramidKV식 배분)

| 방법 | 실행일 (UTC) | followup EM (%) | TTFT 평균 (ms) | p50 | p95 | SSD MB/followup | 읽기 호출 수/followup |
|---|---|---:|---:|---:|---:|---:|---:|
| 기존 Ours (`PYR-beta-raw`) | 2026-11-24 | 67.46 | 149.5 | 149.5 | 173.5 | 308.0 | 33.0 |

Ours(균등) − 기존 Ours: EM -1.00 [-1.57, -0.41] pp, TTFT 차이 -6.6 [-7.0, -6.1] ms, TTFT 비율 0.956 [0.953, 0.959]. Ours만 정답 201 / 기존 Ours만 정답 282, 생성 토큰이 같은 followup 7,440 / 8,122. 이 행은 비교표에 넣지 않는다. 날짜가 다른 실행끼리의 비교다.

## 재현

- 실행: `scripts/run_ours_uniform_mtgqa.sh runs/ours_uniform_mtgqa_next_20261129T154231Z` (freeze → 테스트 → gate → dev → admission → main → posthoc → 보고서).
- 코드: `scripts/ours_uniform_common.py`(벡터 교체, store 검사, 통계), `scripts/252`(실행), `253`(gate), `254`(보고서), 테스트 `tests/test_ours_uniform.py`.
- 요청별 기록: `runs/ours_uniform_mtgqa_next_20261129T154231Z/llava_next/<phase>/images/<image>/<attempt>/raw.jsonl.gz`, gate: `runs/ours_uniform_mtgqa_next_20261129T154231Z/gates/`.
