# LLaVA-NeXT-7B × MT-GQA: 최종 구성(`gpu_copy="worker_stream"`, 변환은 전부 GPU)으로 다시 잰 FullLoad · HyperInfer · Ours

실행 `final_ws_mtgqa_next_20261211T060249Z`, 계약 `docs/final_ws_mtgqa_next_contract.md` (SHA-256 `a8c6011c8520…`, 실행 전 동결). 측정 보고이며 판정은 두지 않는다.

- **최종 구성(모든 방법 공통).** store 형식(float16)은 그대로 두고, 미리 읽은 K·V는 worker가 별도 CUDA stream에서 GPU로 복사하며, float16 → bfloat16 변환은 전부 GPU에서 한다. FullLoad `fullload_async_ws`, HyperInfer `hyperinfer_async_ws_gpuconv`(prefetch한 K·V는 worker가 복사, 빠진 K·V와 probe key는 주 thread가 복사하고 기다림), Ours `ours_origorder_kv25_U_packed_async_ws`(균등 25%, 원래 순서, packed). 62절의 arm 그대로이고 방법 코드는 더하지 않았다.
- **그 밖의 조건**은 README 52절(이 조합의 최신 본실험)과 같다. IMPRESS는 재지 않았다. ReComp는 SSD를 읽지 않으므로 기존 기록을 쓴다.
- **기존 기록**: ReComp `runs/mt_gqa_main_v2_20261124T051939Z` (2026-11-24); FullLoad `runs/mt_gqa_main_v2_20261124T051939Z` (2026-11-24); HyperInfer `runs/mt_gqa_hyperinfer_v2_20261125T034057Z` (2026-11-25); Ours `runs/ours_uniform_mtgqa_next_20261129T154231Z` (2026-11-29).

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

admission: **PASS** — 본실험을 시작한다.

### 소요 시간과 장치 쓰기

- 실행 전 예상(2026-12-11T09:43:47Z): 요청 57,045건, 10.3시간, 장치 쓰기 1.815 TB (gate 17.0 GB, 파일럿 163.7 GB, 본실험 1634.4 GB).
- 실제: gate 0.38시간 / 17.2 GB, 파일럿 2.69시간 / 165.5 GB, 기존 테스트 4.7 GB; 실행 전체 장치 쓰기 0.187 TB (커널의 장치 전체 카운터라 다른 프로세스의 쓰기를 포함한다). 쓰기를 줄이는 설계나 쓰기량 기반 중단은 두지 않았다.

