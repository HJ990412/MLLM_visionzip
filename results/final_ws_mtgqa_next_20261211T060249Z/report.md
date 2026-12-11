# LLaVA-NeXT-7B × MT-GQA: 최종 구성(`gpu_copy="worker_stream"`, 변환은 전부 GPU)으로 다시 잰 FullLoad · HyperInfer · Ours

실행 `final_ws_mtgqa_next_20261211T060249Z`, 계약 `docs/final_ws_mtgqa_next_contract.md` (SHA-256 `a8c6011c8520…`, 실행 전 동결). 측정 보고이며 판정은 두지 않는다.

- **최종 구성(모든 방법 공통).** store 형식(float16)은 그대로 두고, 미리 읽은 K·V는 worker가 별도 CUDA stream에서 GPU로 복사하며, float16 → bfloat16 변환은 전부 GPU에서 한다. FullLoad `fullload_async_ws`, HyperInfer `hyperinfer_async_ws_gpuconv`(prefetch한 K·V는 worker가 복사, 빠진 K·V와 probe key는 주 thread가 복사하고 기다림), Ours `ours_origorder_kv25_U_packed_async_ws`(균등 25%, 원래 순서, packed). 62절의 arm 그대로이고 방법 코드는 더하지 않았다.
- **그 밖의 조건**은 README 52절(이 조합의 최신 본실험)과 같다. IMPRESS는 재지 않았다. ReComp는 SSD를 읽지 않으므로 기존 기록을 쓴다.
- **기존 기록**: ReComp `runs/mt_gqa_main_v2_20261124T051939Z` (2026-11-24); FullLoad `runs/mt_gqa_main_v2_20261124T051939Z` (2026-11-24); HyperInfer `runs/mt_gqa_hyperinfer_v2_20261125T034057Z` (2026-11-25); Ours `runs/ours_uniform_mtgqa_next_20261129T154231Z` (2026-11-29).

## 결과

### 본실험 (이미지 398개, 대화 4,061개, 요청 36,549건)

2026-12-11T12:50:16Z – 2026-12-11T19:26:24Z (6.60시간), 프로세스 시작 1회.

| 방법 | followup EM (이번 실행) | EM (기존 기록) | T2 | T3 | TTFT 평균 (ms) | p50 | p95 | 기존 TTFT 평균 (ms) | SSD MB/followup | 읽기 호출 수 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ReComp (기존 기록, 2026-11-24) | — | 68.73 | 68.19 | 69.27 | — | — | — | 529.2 (p50 532.0, p95 595.3) | 0.00 | 0.0 |
| FullLoad | 68.46 | 68.46 | 68.01 | 68.90 | 459.7 | 453.2 | 602.4 | 478.1 (2026-11-24) | 1,173.92 | 64.0 |
| HyperInfer | 61.09 | 61.09 | 57.72 | 64.47 | 577.1 | 571.4 | 720.5 | 727.6 (2026-11-25) | 1,052.45 | 158.2 |
| **Ours** | 66.46 | 66.46 | 65.92 | 67.00 | 118.5 | 115.9 | 154.3 | 142.9 (2026-11-29) | 308.05 | 33.0 |

ReComp는 SSD를 읽지 않아 다시 재지 않았다. ReComp 행의 T2·T3와 '기존 TTFT' 칸은 기존 기록의 값이다. T1은 모든 방법이 픽셀부터 계산한다(이번 실행 T1 EM 63.24, TTFT 평균 524.5 ms).

| 비교 (이미지 단위 bootstrap 95% CI) | followup EM 차이 (pp) | TTFT 차이 (ms) | TTFT 비율 |
|---|---:|---:|---:|
| Ours − HyperInfer | +5.37 [+4.40, +6.34] | -458.5 [-465.5, -452.1] | Ours/HyperInfer 0.205 [0.203, 0.208] |
| Ours − FullLoad | -1.99 [-2.71, -1.27] | -341.1 [-348.0, -334.4] | Ours/FullLoad 0.258 [0.255, 0.261] |
| Ours − ReComp (ReComp는 기존 기록) | -2.27 [-2.99, -1.53] | -410.7 [-417.5, -403.9] | Ours/ReComp 0.224 [0.222, 0.226] |
| HyperInfer − FullLoad | -7.36 [-8.40, -6.32] | +117.4 [+113.4, +121.4] | HyperInfer/FullLoad 1.255 [1.245, 1.267] |

이번 실행과 같은 방법의 기존 기록(같은 이미지·대화·턴):

| 방법 | TTFT 평균: 기존 → 이번 (ms) | 차이 (ms) [95% CI] | 비율 | EM: 기존 → 이번 | 생성 토큰이 다른 요청 (T1–T3) | 그중 점수가 달라진 요청 |
|---|---:|---:|---:|---:|---:|---:|
| FullLoad | 478.1 → 459.7 | -18.4 [-22.9, -13.7] | 0.961 | 68.46 → 68.46 | 0 / 12,183 | 0 |
| HyperInfer | 727.6 → 577.1 | -150.5 [-156.2, -145.2] | 0.793 | 61.09 → 61.09 | 0 / 12,183 | 0 |
| Ours | 142.9 → 118.5 | -24.4 [-25.4, -23.4] | 0.829 | 66.46 → 66.46 | 0 / 12,183 | 0 |

| HyperInfer | fallback 비율 | 평균 Jaccard | prefetch로 채운 비율 | hook 시간 (ms/followup) | prefetch한 양 (MB) | 읽고 쓰지 않은 양 (MB) | 주 thread가 읽은 빠진 K·V (MB) | probe 읽기 (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 이번 실행 (최종 구성) | 53.9% | 0.338 | 0.6% | 526.0 | 17.96 | 0.00 | 978.61 | 55.89 |
| 기존 기록 | 53.9% | 0.338 | 1.6% | 672.0 | 21.98 | 0.00 | 974.58 | 55.89 |

HyperInfer hook 안(이번 실행, ms/followup): 선택 계산 31.5, 빠진 K·V 동기 읽기 381.9, GPU 적재 74.3, GPU 동기화 대기 12.1. hook 시간: FullLoad 413.4, Ours 80.6 ms. GPU 메모리 최대 할당: FullLoad 6.93 GiB, HyperInfer 6.92 GiB, Ours 6.95 GiB.

- **실패한 요청·재시작·불일치.** commit된 행 가운데 실패한 요청 0건, 본실험 프로세스 시작 1회(재시작 0회, 기록된 중단 0건, 이미지 안에서 이어 돈 횟수 0회, 그때 버린 행 0개, 버린 시도 0개). 기존 기록과 생성 토큰이 다른 요청(T1–T3): FullLoad 0 / 12,183, HyperInfer 0 / 12,183, Ours 0 / 12,183. followup 읽기 바이트가 기존 기록과 다른 요청(HyperInfer는 선택에 필요한 K·V 바이트·probe 읽기): FullLoad 0 / 8,122; HyperInfer 0 / 8,122; Ours 0 / 8,122. T1 생성 토큰이 세 arm에서 다른 대화 0 / 4,061.

## 파일럿 (DEV 40장, arm 16개를 대화마다 번갈아 실행)

이미지 40개, 대화 378개, 요청 18,144건, 2026-12-11T10:08:08Z – 12:49:48Z (2.69시간).

| arm | 구분 | followup EM | TTFT 평균 (ms) | p50 | p95 | SSD MB/followup | 읽기 호출 수 |
|---|---|---:|---:|---:|---:|---:|---:|
| FullLoad (`fullload_async_ws`) | 최종 구성 | 69.18 | 430.0 | 428.8 | 505.7 | 1,166.92 | 64.0 |
| HyperInfer (`hyperinfer_async_ws_gpuconv`) | 최종 구성 | 61.38 | 556.0 | 553.9 | 658.6 | 1,041.12 | 160.8 |
| Ours (`ours_origorder_kv25_U_packed_async_ws`) | 최종 구성 | 68.12 | 104.2 | 102.0 | 134.7 | 306.79 | 33.0 |
| ReComp (참고, 같은 세션) (`recompute`) | 참고 | 69.44 | 526.5 | 529.4 | 573.3 | 0.00 | 0.0 |
| FullLoad, 기존 방식 (main_thread, host 변환) (`fullload_async`) | 참고 | 69.18 | 481.9 | 480.9 | 559.0 | 1,166.92 | 64.0 |
| HyperInfer, 기존 방식 (main_thread, host 변환) (`hyperinfer_async`) | 참고 | 61.38 | 728.9 | 728.7 | 865.7 | 1,041.12 | 166.8 |
| Ours, 기존 방식 (main_thread, host 변환) (`ours_origorder_kv25_U_packed_async`) | 참고 | 68.12 | 146.7 | 144.9 | 174.1 | 306.79 | 33.0 |
| FullLoad, 주 thread 복사 + GPU 변환 (`fullload_async_gpuconv`) | 참고 | 69.18 | 451.8 | 451.8 | 516.5 | 1,166.92 | 64.0 |
| HyperInfer, 주 thread 복사 + GPU 변환 (`hyperinfer_async_gpuconv`) | 참고 | 61.38 | 546.6 | 545.5 | 638.2 | 1,041.12 | 166.0 |
| Ours, 주 thread 복사 + GPU 변환 (`ours_origorder_kv25_U_packed_async_gpuconv`) | 참고 | 68.12 | 103.0 | 100.5 | 132.3 | 306.79 | 33.0 |
| FullLoad, 두 번째 실행 (`fullload_async_ws_repeat`) | gate용 | 69.18 | 430.0 | 428.6 | 500.6 | 1,166.92 | 64.0 |
| HyperInfer, 두 번째 실행 (`hyperinfer_async_ws_gpuconv_repeat`) | gate용 | 61.38 | 554.8 | 553.0 | 651.5 | 1,041.12 | 160.1 |
| Ours, 두 번째 실행 (`ours_origorder_kv25_U_packed_async_ws_repeat`) | gate용 | 68.12 | 103.6 | 101.1 | 133.7 | 306.79 | 33.0 |
| FullLoad, 복사 전 NaN (`fullload_async_ws_nan`) | gate용 | 69.18 | 461.6 | 461.4 | 557.0 | 1,166.92 | 64.0 |
| HyperInfer, 복사 전 NaN (`hyperinfer_async_ws_gpuconv_nan`) | gate용 | 61.38 | 564.2 | 556.6 | 675.2 | 1,041.12 | 187.2 |
| Ours, 복사 전 NaN (`ours_origorder_kv25_U_packed_async_ws_nan`) | gate용 | 68.12 | 103.0 | 101.6 | 128.4 | 306.79 | 33.0 |

참고 arm과의 차이(같은 세션, followup TTFT 평균, ms; 차이는 이미지 단위 bootstrap 95% CI). 본실험 구성에는 쓰지 않는다.

| 방법 | 기존 방식 (main_thread, host 변환) | 주 thread 복사 + GPU 변환 | 최종 구성 | 최종 − 기존 방식 | 변환 위치의 몫 (GPU 변환 − 기존) | 복사 주체의 몫 (최종 − GPU 변환) | 같은 구성 두 번째 실행 − 첫 실행 |
|---|---:|---:|---:|---:|---:|---:|---:|
| FullLoad | 481.9 | 451.8 | 430.0 | -51.9 [-54.9, -49.0] | -30.0 [-32.1, -27.9] | -21.8 [-24.5, -19.4] | +0.0 [-1.5, +1.5] |
| HyperInfer | 728.9 | 546.6 | 556.0 | -172.9 [-180.2, -165.4] | -182.3 [-189.1, -175.0] | +9.4 [+6.3, +12.6] | -1.2 [-4.7, +2.0] |
| Ours | 146.7 | 103.0 | 104.2 | -42.5 [-45.1, -39.9] | -43.8 [-46.3, -41.1] | +1.3 [+0.1, +2.4] | -0.6 [-1.6, +0.3] |

ReComp(같은 세션): followup EM 69.44, TTFT 평균 526.5 ms (p50 529.4, p95 573.3). 같은 이미지의 기존 ReComp 기록은 525.3 ms(2026-11-24), 차이 +1.3 [+1.0, +1.6] ms.

| TTFT 비율 | 기존 방식 | 최종 구성 |
|---|---:|---:|
| Ours/FullLoad | 0.304 [0.298, 0.311] | 0.242 [0.238, 0.247] |
| Ours/HyperInfer | 0.201 [0.198, 0.205] | 0.187 [0.183, 0.192] |
| Ours/ReComp | 0.279 [0.274, 0.285] | 0.198 [0.194, 0.202] |
| HyperInfer/FullLoad | 1.513 [1.484, 1.542] | 1.293 [1.267, 1.321] |

비율의 ReComp는 같은 세션의 ReComp arm이다(두 열에서 같은 arm).

같은 이미지에서 기존 본실험 기록과 이번 세션의 기존 방식 arm(같은 코드, 날짜만 다름)의 TTFT 평균: FullLoad 468.8 → 481.9 ms (+13.1 [+2.8, +22.9]); HyperInfer 720.3 → 728.9 ms (+8.6 [-2.9, +18.0]); Ours 142.3 → 146.7 ms (+4.4 [+3.2, +5.5]).

| HyperInfer arm | fallback 비율 | 평균 Jaccard | prefetch로 채운 비율 | hook 시간 (ms) | prefetch한 양 (MB) | 주 thread가 읽은 빠진 K·V (MB) |
|---|---:|---:|---:|---:|---:|---:|
| `hyperinfer_async_ws_gpuconv` | 52.1% | 0.340 | 0.8% | 504.0 | 18.92 | 966.64 |
| `hyperinfer_async` | 52.1% | 0.340 | 1.6% | 672.4 | 22.07 | 963.50 |
| `hyperinfer_async_gpuconv` | 52.1% | 0.340 | 1.5% | 495.0 | 21.66 | 963.90 |

## gate

| gate | 4장 | DEV 40장 |
|---|---|---|
| 0. 모든 arm이 자기 구성으로 실행됨 | PASS (요청 1,568 / 1,568) | PASS (요청 12,096 / 12,096) |
| 1. 생성 토큰 = 기존 본실험 기록 (모든 arm, T1–T3) | PASS (요청 2,352 / 2,352) | PASS (요청 18,144 / 18,144) |
| 2. 읽기 바이트 = 기존 기록 (HyperInfer: 선택에 필요한 K·V 바이트, probe 읽기) | PASS (요청 2,205 / 2,205) | PASS (요청 17,010 / 17,010) |
| 3. NaN 주입: FullLoad | PASS (요청 147 / 147) | PASS (요청 1,134 / 1,134) |
| 3. NaN 주입: HyperInfer | PASS (요청 147 / 147) | PASS (요청 1,134 / 1,134) |
| 3. NaN 주입: Ours | PASS (요청 147 / 147) | PASS (요청 1,134 / 1,134) |
| 4. 두 번 실행 동일: FullLoad | PASS (요청 147 / 147) | PASS (요청 1,134 / 1,134) |
| 4. 두 번 실행 동일: HyperInfer | PASS (요청 147 / 147) | PASS (요청 1,134 / 1,134) |
| 4. 두 번 실행 동일: Ours | PASS (요청 147 / 147) | PASS (요청 1,134 / 1,134) |
| 5. 기존 테스트에 새 실패 없음 | PASS (transformers 4.57.6: 1,172개 중 새 실패 0, transformers 5.13.1: 1,172개 중 새 실패 0) | (같은 결과) |

admission: **PASS**

### 소요 시간과 장치 쓰기

- 실행 전 예상(2026-12-11T09:43:47Z): 요청 57,045건, 10.3시간, 장치 쓰기 1.815 TB (gate 17.0 GB, 파일럿 163.7 GB, 본실험 1634.4 GB).
- 실제: gate 0.38시간 / 17.2 GB, 파일럿 2.69시간 / 165.5 GB, 본실험 6.60시간 / 1636.3 GB, 기존 테스트 4.7 GB; 실행 전체 장치 쓰기 1.824 TB (커널의 장치 전체 카운터라 다른 프로세스의 쓰기를 포함한다). 쓰기를 줄이는 설계나 쓰기량 기반 중단은 두지 않았다.

코드: `scripts/287_eval_final_ws_mtgqa.py`, `scripts/288_validate_final_ws_mtgqa.py`, `scripts/289_report_final_ws_mtgqa.py`, `scripts/final_ws_common.py`, `scripts/run_final_ws_mtgqa.sh` (`mmimpress/gpu_copy.py`는 62절의 파일 그대로). 드라이버 `scripts/run_final_ws_mtgqa.sh runs/final_ws_mtgqa_next_20261211T060249Z`.

