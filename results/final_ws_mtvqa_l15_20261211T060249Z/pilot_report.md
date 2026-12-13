# LLaVA-1.5-7B × MT-VQA: 최종 구성(`gpu_copy="worker_stream"`, 변환은 전부 GPU)으로 다시 잰 FullLoad · HyperInfer · Ours

실행 `final_ws_mtvqa_l15_20261211T060249Z`, 계약 `docs/final_ws_mtvqa_contract.md` (SHA-256 `f2d76e217e03…`, 실행 전 동결). 측정 보고이며 판정은 두지 않는다.

- **최종 구성(모든 방법 공통).** store 형식(float16)은 그대로 두고, 미리 읽은 K·V는 worker가 별도 CUDA stream에서 GPU로 복사하며, float16 → bfloat16 변환은 전부 GPU에서 한다. FullLoad `fullload_async_ws`, HyperInfer `hyperinfer_async_ws_gpuconv`(prefetch한 K·V는 worker가 복사, 빠진 K·V와 probe key는 주 thread가 복사하고 기다림), Ours `llava15_kv_U25_origorder_packed_async_ws`(균등 25%, 원래 순서, packed). 62절의 arm 그대로이고 방법 코드는 더하지 않았다.
- **그 밖의 조건**은 README 55절(이 조합의 최신 본실험)과 같다. IMPRESS는 재지 않았다. ReComp는 SSD를 읽지 않으므로 기존 기록을 쓴다.
- **기존 기록**: ReComp `runs/llava15_mtvqa_impress_code_20261118T053221Z` (2026-11-18); FullLoad `runs/llava15_mtvqa_impress_code_20261118T053221Z` (2026-11-18); HyperInfer `runs/mtvqa_uniform_20261130T040305Z` (2026-11-30); Ours `runs/mtvqa_uniform_20261130T040305Z` (2026-11-30).

## 파일럿 (파일럿 40장, arm 16개를 대화마다 번갈아 실행)

이미지 40개, 대화 40개, 요청 1,920건, 2026-12-12T13:52:51Z – 14:00:46Z (0.13시간).

| arm | 구분 | followup VQA score | TTFT 평균 (ms) | p50 | p95 | SSD MB/followup | 읽기 호출 수 |
|---|---|---:|---:|---:|---:|---:|---:|
| FullLoad (`fullload_async_ws`) | 최종 구성 | 45.75 | 110.4 | 106.1 | 136.9 | 301.99 | 64.0 |
| HyperInfer (`hyperinfer_async_ws_gpuconv`) | 최종 구성 | 48.88 | 201.1 | 196.7 | 245.0 | 262.34 | 168.2 |
| Ours (`llava15_kv_U25_origorder_packed_async_ws`) | 최종 구성 | 44.88 | 56.6 | 54.8 | 67.1 | 75.50 | 32.0 |
| ReComp (참고, 같은 세션) (`recompute`) | 참고 | 47.50 | 122.6 | 132.2 | 136.9 | 0.00 | 0.0 |
| FullLoad, 기존 방식 (main_thread, host 변환) (`fullload_async`) | 참고 | 45.75 | 118.7 | 113.6 | 139.4 | 301.99 | 64.0 |
| HyperInfer, 기존 방식 (main_thread, host 변환) (`hyperinfer_async`) | 참고 | 48.88 | 242.2 | 235.1 | 286.9 | 262.34 | 189.7 |
| Ours, 기존 방식 (main_thread, host 변환) (`llava15_kv_U25_origorder_packed_async`) | 참고 | 44.88 | 74.5 | 73.9 | 79.8 | 75.50 | 32.0 |
| FullLoad, 주 thread 복사 + GPU 변환 (`fullload_async_gpuconv`) | 참고 | 45.75 | 116.1 | 109.5 | 149.1 | 301.99 | 64.0 |
| HyperInfer, 주 thread 복사 + GPU 변환 (`hyperinfer_async_gpuconv`) | 참고 | 48.88 | 192.9 | 190.4 | 215.5 | 262.34 | 186.4 |
| Ours, 주 thread 복사 + GPU 변환 (`llava15_kv_U25_origorder_packed_async_gpuconv`) | 참고 | 44.88 | 58.1 | 56.9 | 67.1 | 75.50 | 32.0 |
| FullLoad, 두 번째 실행 (`fullload_async_ws_repeat`) | gate용 | 45.75 | 109.3 | 106.7 | 121.7 | 301.99 | 64.0 |
| HyperInfer, 두 번째 실행 (`hyperinfer_async_ws_gpuconv_repeat`) | gate용 | 48.88 | 200.9 | 196.8 | 233.4 | 262.34 | 168.1 |
| Ours, 두 번째 실행 (`llava15_kv_U25_origorder_packed_async_ws_repeat`) | gate용 | 44.88 | 56.6 | 54.7 | 67.1 | 75.50 | 32.0 |
| FullLoad, 복사 전 NaN (`fullload_async_ws_nan`) | gate용 | 45.75 | 112.3 | 107.7 | 131.6 | 301.99 | 64.0 |
| HyperInfer, 복사 전 NaN (`hyperinfer_async_ws_gpuconv_nan`) | gate용 | 48.88 | 206.0 | 200.7 | 249.3 | 262.35 | 191.8 |
| Ours, 복사 전 NaN (`llava15_kv_U25_origorder_packed_async_ws_nan`) | gate용 | 44.88 | 57.2 | 55.5 | 68.7 | 75.50 | 32.0 |

참고 arm과의 차이(같은 세션, followup TTFT 평균, ms; 차이는 이미지 단위 bootstrap 95% CI). 본실험 구성에는 쓰지 않는다.

| 방법 | 기존 방식 (main_thread, host 변환) | 주 thread 복사 + GPU 변환 | 최종 구성 | 최종 − 기존 방식 | 변환 위치의 몫 (GPU 변환 − 기존) | 복사 주체의 몫 (최종 − GPU 변환) | 같은 구성 두 번째 실행 − 첫 실행 |
|---|---:|---:|---:|---:|---:|---:|---:|
| FullLoad | 118.7 | 116.1 | 110.4 | -8.3 [-11.1, -5.6] | -2.6 [-6.3, +1.4] | -5.6 [-9.7, -2.5] | -1.1 [-3.5, +1.4] |
| HyperInfer | 242.2 | 192.9 | 201.1 | -41.1 [-44.9, -37.4] | -49.3 [-53.4, -45.6] | +8.2 [+5.7, +11.0] | -0.1 [-2.5, +2.1] |
| Ours | 74.5 | 58.1 | 56.6 | -17.9 [-19.1, -16.6] | -16.4 [-17.3, -15.5] | -1.5 [-2.7, -0.3] | -0.0 [-1.2, +1.1] |

ReComp(같은 세션): followup VQA score 47.50, TTFT 평균 122.6 ms (p50 132.2, p95 136.9). 같은 이미지의 기존 ReComp 기록은 122.7 ms(2026-11-18 – 11-19), 차이 -0.1 [-0.4, +0.2] ms.

| TTFT 비율 | 기존 방식 | 최종 구성 |
|---|---:|---:|
| Ours/FullLoad | 0.628 [0.612, 0.643] | 0.513 [0.498, 0.528] |
| Ours/HyperInfer | 0.308 [0.300, 0.316] | 0.282 [0.273, 0.290] |
| Ours/ReComp | 0.608 [0.600, 0.616] | 0.462 [0.451, 0.473] |
| HyperInfer/FullLoad | 2.040 [1.980, 2.101] | 1.821 [1.788, 1.856] |

비율의 ReComp는 같은 세션의 ReComp arm이다(두 열에서 같은 arm).

같은 이미지에서 기존 본실험 기록과 이번 세션의 기존 방식 arm(같은 코드, 날짜만 다름)의 TTFT 평균: FullLoad 117.5 → 118.7 ms (+1.2 [-2.0, +4.6]); HyperInfer 241.4 → 242.2 ms (+0.7 [-3.9, +5.8]); Ours 74.0 → 74.5 ms (+0.5 [-0.1, +1.3]).

| HyperInfer arm | fallback 비율 | 평균 Jaccard | prefetch로 채운 비율 | hook 시간 (ms) | prefetch한 양 (MB) | 주 thread가 읽은 빠진 K·V (MB) |
|---|---:|---:|---:|---:|---:|---:|
| `hyperinfer_async_ws_gpuconv` | 46.9% | 0.343 | 17.6% | 159.4 | 35.79 | 212.17 |
| `hyperinfer_async` | 46.9% | 0.343 | 19.9% | 198.7 | 47.02 | 200.95 |
| `hyperinfer_async_gpuconv` | 46.9% | 0.343 | 19.9% | 150.9 | 45.34 | 202.62 |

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

- 실행 전 예상(2026-12-12T13:50:09Z): 요청 227,112건, 31.6시간, 장치 쓰기 25.870 TB (gate 4.1 GB, 파일럿 41.3 GB, 본실험 25824.7 GB).
- 실제: gate 0.01시간 / 4.2 GB, 파일럿 0.13시간 / 41.8 GB, 기존 테스트 4.7 GB; 실행 전체 장치 쓰기 0.051 TB (커널의 장치 전체 카운터라 다른 프로세스의 쓰기를 포함한다). 쓰기를 줄이는 설계나 쓰기량 기반 중단은 두지 않았다.

