# LLaVA-1.5-7B × MT-GQA: 최종 구성(`gpu_copy="worker_stream"`, 변환은 전부 GPU)으로 다시 잰 FullLoad · HyperInfer · Ours

실행 `final_ws_mtgqa_l15_20261211T060249Z`, 계약 `docs/final_ws_mtgqa_l15_contract.md` (SHA-256 `3179111c1f9d…`, 실행 전 동결). 측정 보고이며 판정은 두지 않는다.

- **최종 구성(모든 방법 공통).** store 형식(float16)은 그대로 두고, 미리 읽은 K·V는 worker가 별도 CUDA stream에서 GPU로 복사하며, float16 → bfloat16 변환은 전부 GPU에서 한다. FullLoad `fullload_async_ws`, HyperInfer `hyperinfer_async_ws_gpuconv`(prefetch한 K·V는 worker가 복사, 빠진 K·V와 probe key는 주 thread가 복사하고 기다림), Ours `llava15_kv_U25_origorder_packed_async_ws`(균등 25%, 원래 순서, packed). 62절의 arm 그대로이고 방법 코드는 더하지 않았다.
- **그 밖의 조건**은 README 53절(이 조합의 최신 본실험)과 같다. IMPRESS는 재지 않았다. ReComp는 SSD를 읽지 않으므로 기존 기록을 쓴다.
- **기존 기록**: ReComp `runs/llava15_mt_gqa_main_20261120T165001Z` (2026-11-20); FullLoad `runs/llava15_mt_gqa_main_20261120T165001Z` (2026-11-20); HyperInfer `runs/mt_gqa_hyperinfer_v2_20261125T034057Z` (2026-11-25); Ours `runs/ours_uniform_mtgqa_l15_20261129T154231Z` (2026-11-29).

## 결과

### 본실험 (이미지 398개, 대화 4,061개, 요청 36,549건)

2026-12-11T07:03:14Z – 2026-12-11T08:59:12Z (1.93시간), 프로세스 시작 1회.

| 방법 | followup EM (이번 실행) | EM (기존 기록) | T2 | T3 | TTFT 평균 (ms) | p50 | p95 | 기존 TTFT 평균 (ms) | SSD MB/followup | 읽기 호출 수 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ReComp (기존 기록, 2026-11-20) | — | 65.28 | 64.86 | 65.70 | — | — | — | 126.1 (p50 134.5, p95 136.7) | 0.00 | 0.0 |
| FullLoad | 65.37 | 65.37 | 64.84 | 65.90 | 106.7 | 106.0 | 112.6 | 116.1 (2026-11-20) | 301.99 | 64.0 |
| HyperInfer | 64.52 | 64.52 | 63.61 | 65.43 | 201.1 | 199.4 | 218.8 | 235.4 (2026-11-25) | 267.62 | 166.7 |
| **Ours** | 63.28 | 63.28 | 62.89 | 63.68 | 55.6 | 54.9 | 62.4 | 73.6 (2026-11-29) | 75.50 | 32.0 |

ReComp는 SSD를 읽지 않아 다시 재지 않았다. ReComp 행의 T2·T3와 '기존 TTFT' 칸은 기존 기록의 값이다. T1은 모든 방법이 픽셀부터 계산한다(이번 실행 T1 EM 59.39, TTFT 평균 108.7 ms).

| 비교 (이미지 단위 bootstrap 95% CI) | followup EM 차이 (pp) | TTFT 차이 (ms) | TTFT 비율 |
|---|---:|---:|---:|
| Ours − HyperInfer | -1.23 [-1.99, -0.51] | -145.4 [-145.9, -145.0] | Ours/HyperInfer 0.277 [0.276, 0.278] |
| Ours − FullLoad | -2.08 [-2.82, -1.35] | -51.1 [-51.4, -50.8] | Ours/FullLoad 0.521 [0.519, 0.523] |
| Ours − ReComp (ReComp는 기존 기록) | -1.99 [-2.73, -1.29] | -70.4 [-70.8, -70.1] | Ours/ReComp 0.441 [0.440, 0.443] |
| HyperInfer − FullLoad | -0.85 [-1.44, -0.24] | +94.3 [+93.8, +94.9] | HyperInfer/FullLoad 1.884 [1.877, 1.891] |

이번 실행과 같은 방법의 기존 기록(같은 이미지·대화·턴):

| 방법 | TTFT 평균: 기존 → 이번 (ms) | 차이 (ms) [95% CI] | 비율 | EM: 기존 → 이번 | 생성 토큰이 다른 요청 (T1–T3) | 그중 점수가 달라진 요청 |
|---|---:|---:|---:|---:|---:|---:|
| FullLoad | 116.1 → 106.7 | -9.3 [-9.8, -8.9] | 0.919 | 65.37 → 65.37 | 0 / 12,183 | 0 |
| HyperInfer | 235.4 → 201.1 | -34.3 [-34.8, -33.8] | 0.854 | 64.52 → 64.52 | 0 / 12,183 | 0 |
| Ours | 73.6 → 55.6 | -18.0 [-18.2, -17.8] | 0.755 | 63.28 → 63.28 | 0 / 12,183 | 0 |

| HyperInfer | fallback 비율 | 평균 Jaccard | prefetch로 채운 비율 | hook 시간 (ms/followup) | prefetch한 양 (MB) | 읽고 쓰지 않은 양 (MB) | 주 thread가 읽은 빠진 K·V (MB) | probe 읽기 (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 이번 실행 (최종 구성) | 51.5% | 0.337 | 17.0% | 158.2 | 35.49 | 0.00 | 217.74 | 14.38 |
| 기존 기록 | 51.5% | 0.337 | 19.4% | 191.7 | 49.10 | 0.00 | 204.14 | 14.38 |

HyperInfer hook 안(이번 실행, ms/followup): 선택 계산 16.7, 빠진 K·V 동기 읽기 87.3, GPU 적재 23.3, GPU 동기화 대기 11.8. hook 시간: FullLoad 72.3, Ours 20.3 ms. GPU 메모리 최대 할당: FullLoad 4.50 GiB, HyperInfer 4.51 GiB, Ours 4.51 GiB.

- **실패한 요청·재시작·불일치.** commit된 행 가운데 실패한 요청 0건, 본실험 프로세스 시작 1회(재시작 0회, 기록된 중단 0건, 이미지 안에서 이어 돈 횟수 0회, 그때 버린 행 0개, 버린 시도 0개). 기존 기록과 생성 토큰이 다른 요청(T1–T3): FullLoad 0 / 12,183, HyperInfer 0 / 12,183, Ours 0 / 12,183. followup 읽기 바이트가 기존 기록과 다른 요청(HyperInfer는 선택에 필요한 K·V 바이트·probe 읽기): FullLoad 0 / 8,122; HyperInfer 0 / 8,122; Ours 0 / 8,122. T1 생성 토큰이 세 arm에서 다른 대화 0 / 4,061.

## 파일럿 (DEV 40장, arm 16개를 대화마다 번갈아 실행)

이미지 40개, 대화 378개, 요청 18,144건, 2026-12-11T06:12:30Z – 07:02:48Z (0.84시간).

| arm | 구분 | followup EM | TTFT 평균 (ms) | p50 | p95 | SSD MB/followup | 읽기 호출 수 |
|---|---|---:|---:|---:|---:|---:|---:|
| FullLoad (`fullload_async_ws`) | 최종 구성 | 67.33 | 106.2 | 105.6 | 111.2 | 301.99 | 64.0 |
| HyperInfer (`hyperinfer_async_ws_gpuconv`) | 최종 구성 | 66.27 | 198.8 | 197.7 | 209.2 | 267.13 | 165.1 |
| Ours (`llava15_kv_U25_origorder_packed_async_ws`) | 최종 구성 | 64.95 | 54.5 | 54.3 | 57.8 | 75.50 | 32.0 |
| ReComp (참고, 같은 세션) (`recompute`) | 참고 | 66.53 | 126.2 | 134.5 | 136.8 | 0.00 | 0.0 |
| FullLoad, 기존 방식 (main_thread, host 변환) (`fullload_async`) | 참고 | 67.33 | 113.7 | 112.3 | 122.6 | 301.99 | 64.0 |
| HyperInfer, 기존 방식 (main_thread, host 변환) (`hyperinfer_async`) | 참고 | 66.27 | 236.6 | 235.6 | 249.6 | 267.13 | 188.3 |
| Ours, 기존 방식 (main_thread, host 변환) (`llava15_kv_U25_origorder_packed_async`) | 참고 | 64.95 | 73.3 | 73.2 | 75.7 | 75.50 | 32.0 |
| FullLoad, 주 thread 복사 + GPU 변환 (`fullload_async_gpuconv`) | 참고 | 67.33 | 109.4 | 107.7 | 116.8 | 301.99 | 64.0 |
| HyperInfer, 주 thread 복사 + GPU 변환 (`hyperinfer_async_gpuconv`) | 참고 | 66.27 | 192.2 | 191.1 | 202.4 | 267.13 | 185.0 |
| Ours, 주 thread 복사 + GPU 변환 (`llava15_kv_U25_origorder_packed_async_gpuconv`) | 참고 | 64.95 | 56.7 | 56.5 | 59.4 | 75.50 | 32.0 |
| FullLoad, 두 번째 실행 (`fullload_async_ws_repeat`) | gate용 | 67.33 | 106.3 | 105.6 | 112.3 | 301.99 | 64.0 |
| HyperInfer, 두 번째 실행 (`hyperinfer_async_ws_gpuconv_repeat`) | gate용 | 66.27 | 200.0 | 198.0 | 210.8 | 267.13 | 165.4 |
| Ours, 두 번째 실행 (`llava15_kv_U25_origorder_packed_async_ws_repeat`) | gate용 | 64.95 | 55.1 | 54.4 | 60.5 | 75.50 | 32.0 |
| FullLoad, 복사 전 NaN (`fullload_async_ws_nan`) | gate용 | 67.33 | 107.4 | 107.2 | 112.5 | 301.99 | 64.0 |
| HyperInfer, 복사 전 NaN (`hyperinfer_async_ws_gpuconv_nan`) | gate용 | 66.27 | 203.7 | 202.2 | 215.9 | 267.13 | 187.6 |
| Ours, 복사 전 NaN (`llava15_kv_U25_origorder_packed_async_ws_nan`) | gate용 | 64.95 | 55.4 | 54.8 | 59.5 | 75.50 | 32.0 |

참고 arm과의 차이(같은 세션, followup TTFT 평균, ms; 차이는 이미지 단위 bootstrap 95% CI). 본실험 구성에는 쓰지 않는다.

| 방법 | 기존 방식 (main_thread, host 변환) | 주 thread 복사 + GPU 변환 | 최종 구성 | 최종 − 기존 방식 | 변환 위치의 몫 (GPU 변환 − 기존) | 복사 주체의 몫 (최종 − GPU 변환) | 같은 구성 두 번째 실행 − 첫 실행 |
|---|---:|---:|---:|---:|---:|---:|---:|
| FullLoad | 113.7 | 109.4 | 106.2 | -7.6 [-8.3, -6.9] | -4.4 [-5.1, -3.6] | -3.2 [-4.2, -2.2] | +0.1 [-0.4, +0.6] |
| HyperInfer | 236.6 | 192.2 | 198.8 | -37.7 [-38.6, -36.8] | -44.4 [-45.2, -43.6] | +6.6 [+5.9, +7.3] | +1.1 [+0.2, +2.2] |
| Ours | 73.3 | 56.7 | 54.5 | -18.7 [-18.9, -18.5] | -16.5 [-16.8, -16.2] | -2.2 [-2.4, -2.0] | +0.5 [+0.1, +1.1] |

ReComp(같은 세션): followup EM 66.53, TTFT 평균 126.2 ms (p50 134.5, p95 136.8). 같은 이미지의 기존 ReComp 기록은 126.1 ms(2026-11-20), 차이 +0.1 [+0.1, +0.2] ms.

| TTFT 비율 | 기존 방식 | 최종 구성 |
|---|---:|---:|
| Ours/FullLoad | 0.644 [0.641, 0.647] | 0.514 [0.511, 0.517] |
| Ours/HyperInfer | 0.310 [0.308, 0.312] | 0.274 [0.272, 0.276] |
| Ours/ReComp | 0.580 [0.576, 0.585] | 0.432 [0.429, 0.436] |
| HyperInfer/FullLoad | 2.080 [2.061, 2.098] | 1.873 [1.856, 1.888] |

비율의 ReComp는 같은 세션의 ReComp arm이다(두 열에서 같은 arm).

같은 이미지에서 기존 본실험 기록과 이번 세션의 기존 방식 arm(같은 코드, 날짜만 다름)의 TTFT 평균: FullLoad 115.4 → 113.7 ms (-1.7 [-2.9, -0.4]); HyperInfer 234.9 → 236.6 ms (+1.7 [+0.3, +3.1]); Ours 73.7 → 73.3 ms (-0.4 [-0.7, -0.2]).

| HyperInfer arm | fallback 비율 | 평균 Jaccard | prefetch로 채운 비율 | hook 시간 (ms) | prefetch한 양 (MB) | 주 thread가 읽은 빠진 K·V (MB) |
|---|---:|---:|---:|---:|---:|---:|
| `hyperinfer_async_ws_gpuconv` | 51.6% | 0.336 | 16.8% | 157.0 | 34.93 | 217.83 |
| `hyperinfer_async` | 51.6% | 0.336 | 18.2% | 193.0 | 47.08 | 205.68 |
| `hyperinfer_async_gpuconv` | 51.6% | 0.336 | 17.9% | 150.3 | 45.34 | 207.41 |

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

- 실행 전 예상(2026-12-11T06:04:00Z): 요청 57,045건, 3.5시간, 장치 쓰기 0.458 TB (gate 4.1 GB, 파일럿 41.4 GB, 본실험 412.0 GB).
- 실제: gate 0.11시간 / 4.4 GB, 파일럿 0.84시간 / 43.5 GB, 본실험 1.93시간 / 418.2 GB, 기존 테스트 4.7 GB; 실행 전체 장치 쓰기 0.471 TB (커널의 장치 전체 카운터라 다른 프로세스의 쓰기를 포함한다). 쓰기를 줄이는 설계나 쓰기량 기반 중단은 두지 않았다.

코드: `scripts/287_eval_final_ws_mtgqa.py`, `scripts/288_validate_final_ws_mtgqa.py`, `scripts/289_report_final_ws_mtgqa.py`, `scripts/final_ws_common.py`, `scripts/run_final_ws_mtgqa.sh` (`mmimpress/gpu_copy.py`는 62절의 파일 그대로). 드라이버 `scripts/run_final_ws_mtgqa.sh runs/final_ws_mtgqa_l15_20261211T060249Z`.

