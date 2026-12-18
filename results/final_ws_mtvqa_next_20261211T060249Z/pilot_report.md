# LLaVA-NeXT-7B × MT-VQA: 최종 구성(`gpu_copy="worker_stream"`, 변환은 전부 GPU)으로 다시 잰 FullLoad · HyperInfer · Ours

실행 `final_ws_mtvqa_next_20261211T060249Z`, 계약 `docs/final_ws_mtvqa_contract.md` (SHA-256 `f2d76e217e03…`, 실행 전 동결). 측정 보고이며 판정은 두지 않는다.

- **최종 구성(모든 방법 공통).** store 형식(float16)은 그대로 두고, 미리 읽은 K·V는 worker가 별도 CUDA stream에서 GPU로 복사하며, float16 → bfloat16 변환은 전부 GPU에서 한다. FullLoad `fullload_async_ws`, HyperInfer `hyperinfer_async_ws_gpuconv`(prefetch한 K·V는 worker가 복사, 빠진 K·V와 probe key는 주 thread가 복사하고 기다림), Ours `ours_origorder_kv25_U_packed_async_ws`(균등 25%, 원래 순서, packed). 62절의 arm 그대로이고 방법 코드는 더하지 않았다.
- **그 밖의 조건**은 README 56절(이 조합의 최신 본실험)과 같다. IMPRESS는 재지 않았다. ReComp는 SSD를 읽지 않으므로 기존 기록을 쓴다.
- **기존 기록**: ReComp `runs/mtvqa_uniform_20261130T040305Z` (2026-12-01); FullLoad `runs/mtvqa_uniform_20261130T040305Z` (2026-12-01); HyperInfer `runs/mtvqa_uniform_20261130T040305Z` (2026-12-01); Ours `runs/mtvqa_uniform_20261130T040305Z` (2026-12-01).

## 파일럿 (파일럿 40장, arm 16개를 대화마다 번갈아 실행)

이미지 40개, 대화 40개, 요청 1,920건, 2026-12-13T22:55:32Z – 23:19:30Z (0.40시간).

| arm | 구분 | followup VQA score | TTFT 평균 (ms) | p50 | p95 | SSD MB/followup | 읽기 호출 수 |
|---|---|---:|---:|---:|---:|---:|---:|
| FullLoad (`fullload_async_ws`) | 최종 구성 | 49.00 | 419.9 | 432.5 | 588.2 | 1,164.21 | 64.0 |
| HyperInfer (`hyperinfer_async_ws_gpuconv`) | 최종 구성 | 45.25 | 526.0 | 541.9 | 656.6 | 1,029.03 | 162.7 |
| Ours (`ours_origorder_kv25_U_packed_async_ws`) | 최종 구성 | 42.62 | 95.5 | 96.9 | 118.0 | 305.90 | 33.0 |
| ReComp (참고, 같은 세션) (`recompute`) | 참고 | 49.00 | 523.9 | 555.9 | 699.4 | 0.00 | 0.0 |
| FullLoad, 기존 방식 (main_thread, host 변환) (`fullload_async`) | 참고 | 49.00 | 471.5 | 488.4 | 597.4 | 1,164.21 | 64.0 |
| HyperInfer, 기존 방식 (main_thread, host 변환) (`hyperinfer_async`) | 참고 | 45.25 | 715.6 | 728.7 | 892.6 | 1,029.03 | 169.0 |
| Ours, 기존 방식 (main_thread, host 변환) (`ours_origorder_kv25_U_packed_async`) | 참고 | 42.62 | 142.0 | 144.4 | 164.2 | 305.90 | 33.0 |
| FullLoad, 주 thread 복사 + GPU 변환 (`fullload_async_gpuconv`) | 참고 | 49.00 | 442.0 | 456.4 | 555.6 | 1,164.21 | 64.0 |
| HyperInfer, 주 thread 복사 + GPU 변환 (`hyperinfer_async_gpuconv`) | 참고 | 45.25 | 527.0 | 536.3 | 654.1 | 1,029.03 | 167.7 |
| Ours, 주 thread 복사 + GPU 변환 (`ours_origorder_kv25_U_packed_async_gpuconv`) | 참고 | 42.62 | 94.6 | 97.0 | 114.3 | 305.90 | 33.0 |
| FullLoad, 두 번째 실행 (`fullload_async_ws_repeat`) | gate용 | 49.00 | 413.2 | 436.8 | 519.8 | 1,164.21 | 64.0 |
| HyperInfer, 두 번째 실행 (`hyperinfer_async_ws_gpuconv_repeat`) | gate용 | 45.25 | 530.9 | 543.9 | 651.9 | 1,029.03 | 162.8 |
| Ours, 두 번째 실행 (`ours_origorder_kv25_U_packed_async_ws_repeat`) | gate용 | 42.62 | 95.5 | 95.8 | 119.3 | 305.90 | 33.0 |
| FullLoad, 복사 전 NaN (`fullload_async_ws_nan`) | gate용 | 49.00 | 456.5 | 473.7 | 572.7 | 1,164.21 | 64.0 |
| HyperInfer, 복사 전 NaN (`hyperinfer_async_ws_gpuconv_nan`) | gate용 | 45.25 | 543.6 | 552.3 | 671.9 | 1,029.03 | 189.5 |
| Ours, 복사 전 NaN (`ours_origorder_kv25_U_packed_async_ws_nan`) | gate용 | 42.62 | 94.8 | 96.2 | 117.6 | 305.90 | 33.0 |

참고 arm과의 차이(같은 세션, followup TTFT 평균, ms; 차이는 이미지 단위 bootstrap 95% CI). 본실험 구성에는 쓰지 않는다.

| 방법 | 기존 방식 (main_thread, host 변환) | 주 thread 복사 + GPU 변환 | 최종 구성 | 최종 − 기존 방식 | 변환 위치의 몫 (GPU 변환 − 기존) | 복사 주체의 몫 (최종 − GPU 변환) | 같은 구성 두 번째 실행 − 첫 실행 |
|---|---:|---:|---:|---:|---:|---:|---:|
| FullLoad | 471.5 | 442.0 | 419.9 | -51.6 [-60.3, -42.8] | -29.5 [-35.6, -23.3] | -22.1 [-31.0, -12.9] | -6.7 [-17.6, +2.9] |
| HyperInfer | 715.6 | 527.0 | 526.0 | -189.6 [-203.5, -174.9] | -188.7 [-203.0, -174.0] | -0.9 [-8.7, +5.9] | +4.9 [+0.3, +9.5] |
| Ours | 142.0 | 94.6 | 95.5 | -46.5 [-48.8, -44.2] | -47.5 [-49.8, -45.1] | +1.0 [-0.3, +2.2] | -0.1 [-1.2, +1.1] |

ReComp(같은 세션): followup VQA score 49.00, TTFT 평균 523.9 ms (p50 555.9, p95 699.4). 같은 이미지의 기존 ReComp 기록은 527.1 ms(2026-12-01 – 12-07), 차이 -3.2 [-3.9, -2.3] ms.

| TTFT 비율 | 기존 방식 | 최종 구성 |
|---|---:|---:|
| Ours/FullLoad | 0.301 [0.291, 0.313] | 0.228 [0.218, 0.238] |
| Ours/HyperInfer | 0.198 [0.194, 0.205] | 0.182 [0.177, 0.187] |
| Ours/ReComp | 0.271 [0.262, 0.282] | 0.182 [0.176, 0.189] |
| HyperInfer/FullLoad | 1.518 [1.485, 1.554] | 1.253 [1.212, 1.296] |

비율의 ReComp는 같은 세션의 ReComp arm이다(두 열에서 같은 arm).

같은 이미지에서 기존 본실험 기록과 이번 세션의 기존 방식 arm(같은 코드, 날짜만 다름)의 TTFT 평균: FullLoad 513.5 → 471.5 ms (-42.0 [-64.7, -24.9]); HyperInfer 737.2 → 715.6 ms (-21.6 [-48.2, -0.1]); Ours 161.5 → 142.0 ms (-19.5 [-22.7, -16.1]).

| HyperInfer arm | fallback 비율 | 평균 Jaccard | prefetch로 채운 비율 | hook 시간 (ms) | prefetch한 양 (MB) | 주 thread가 읽은 빠진 K·V (MB) |
|---|---:|---:|---:|---:|---:|---:|
| `hyperinfer_async_ws_gpuconv` | 50.3% | 0.344 | 1.0% | 475.8 | 19.64 | 953.96 |
| `hyperinfer_async` | 50.3% | 0.344 | 1.8% | 659.9 | 22.95 | 950.65 |
| `hyperinfer_async_gpuconv` | 50.3% | 0.344 | 1.7% | 476.1 | 22.28 | 951.33 |

## gate

| gate | 4장 | 파일럿 40장 |
|---|---|---|
| 0. 모든 arm이 자기 구성으로 실행됨 | PASS (요청 128 / 128) | PASS (요청 1,280 / 1,280) |
| 1. 생성 토큰 = 기존 본실험 기록 (모든 arm, T1–T3) | PASS (요청 192 / 192) | PASS (요청 1,920 / 1,920) |
| 2. 읽기 바이트 = 기존 기록 (HyperInfer: 선택에 필요한 K·V 바이트, probe 읽기) | PASS (요청 180 / 180) | PASS (요청 1,800 / 1,800) |
| 3. NaN 주입: FullLoad | PASS (요청 12 / 12) | PASS (요청 120 / 120) |
| 3. NaN 주입: HyperInfer | PASS (요청 12 / 12) | PASS (요청 120 / 120) |
| 3. NaN 주입: Ours | PASS (요청 12 / 12) | PASS (요청 120 / 120) |
| 4. 두 번 실행 동일: FullLoad | PASS (요청 12 / 12) | PASS (요청 120 / 120) |
| 4. 두 번 실행 동일: HyperInfer | PASS (요청 12 / 12) | PASS (요청 120 / 120) |
| 4. 두 번 실행 동일: Ours | PASS (요청 12 / 12) | PASS (요청 120 / 120) |
| 5. 기존 테스트에 새 실패 없음 | PASS (transformers 4.57.6: 1,172개 중 새 실패 0, transformers 5.13.1: 1,172개 중 새 실패 0) | (같은 결과) |

admission: **PASS** — 본실험을 시작한다.

### 소요 시간과 장치 쓰기

- 실행 전 예상(2026-12-13T22:51:32Z): 요청 227,112건, 106.9시간, 장치 쓰기 102.630 TB (gate 13.3 GB, 파일럿 162.8 GB, 본실험 102454.2 GB).
- 실제: gate 0.04시간 / 13.4 GB, 파일럿 0.40시간 / 163.4 GB, 기존 테스트 4.7 GB; 실행 전체 장치 쓰기 0.182 TB (커널의 장치 전체 카운터라 다른 프로세스의 쓰기를 포함한다). 쓰기를 줄이는 설계나 쓰기량 기반 중단은 두지 않았다.

