# prefetch한 KV의 GPU 복사를 worker가 하는 방식과 방법 간 비교 (MT-GQA DEV 40장)

작성 2026-12-08T15:09:11Z. 계약 `docs/gpu_copy_contract.md`. 본실험은 다시 돌리지 않았다. 세 모델 모두 dev 단계까지 끝났다.

## 0. 공개 코드 줄 번호 대조 결과 (`91df7a2`)

F = `h2o_flexgen/flexgen/flex_opt_fast_pcache.py`, P = `h2o_flexgen/flexgen/my_pcache_fast.py`.

**동작은 지시문의 서술과 일치한다.** 인용 줄 범위 세 곳이 checkout과 어긋난다(동작 차이는 아니다).

| 지시문의 서술 | 지시문의 줄 | checkout | 결과 |
|---|---|---|---|
| 앞 layer prefetch 대기 | F 1040, F 1636–1657 | 같음 | 일치 |
| handle의 대기 | P 27–31 | `AsyncPrefetchHandle.result()`는 P 23–35. `future.result()`는 P 24, `event.synchronize()`는 P 30–31 | **줄 범위 불일치** (P 27–31은 event 대기만 포함) |
| probe key 읽기 + synchronize | F 1041–1059 | 같음 (synchronize는 F 1059) | 일치 |
| 선택 + synchronize | F 1070–1111 | 같음 | 일치 |
| 빠진 KV 읽기 + synchronize | F 1141–1144 | 같음 (synchronize는 F 1144) | 일치 |
| 계산을 c_stream에 올림 | F 1184–1219 | 같음 | 일치 |
| 다음 layer prefetch 제출 | F 1223–1233 | 같음 | 일치 |
| c_stream.synchronize | F 1247 | 같음 | 일치 |
| worker의 pinned buffer → GPU `non_blocking=True` 복사 | P 1466–1478 | `_copy_readonly_source_to_gpu`는 P 1469–1479 (복사 호출은 P 1473, P 1478) | **줄 범위 불일치** (함수 경계가 3줄 / 1줄 다름) |
| 같은 복사 | P 1568–1571 | 이 줄은 `_prefetch_by_chunk_pinned`(P 1533–1573) 안이고 **이 함수는 호출되지 않는다.** 실제 경로는 `_prefetch_chunks_direct_pinned`(P 1481–1531, 호출 P 1705)가 `_copy_readonly_source_to_gpu`를 부르는 것이다 | **불일치** (인용한 줄은 쓰이지 않는 함수) |
| `torch.cuda.stream(self._prefetch_stream)`, event 기록 | P 2104–2118 | 같음 (`prefetch_async`의 `_run_prefetch`, event 기록 P 2117–2118) | 일치 |
| probe key·빠진 K·V의 `non_blocking=True` 복사 | P 569–592, 656–679 | 같음. 바로 뒤 F 1059, F 1144에서 `torch.cuda.synchronize()` | 일치 |
| `non_blocking=False` 경로 | P 1626–1629, P 1632–1650 | P 1626–1629는 `_gather_cpu_chunks_to_gpu`, 호출하는 곳은 `_get_by_chunk_fast_cpu`(P 1632–1663)뿐 | 일치 (함수 끝 줄만 1663) |

세 불일치 모두 "prefetch한 K·V를 worker가 자기 CUDA stream에서 pinned buffer → GPU로 `non_blocking=True` 복사하고 event를 기록한다, 주 thread는 다음 layer 시작 때 future와 event를 기다린다"는 서술을 바꾸지 않는다. 그래서 "다르면 멈춤"에 해당하지 않는다고 보고 구현했다(내가 정한 것). 보고서 맨 앞에 이 표를 그대로 싣는다.

## 1. 한눈에

`gpu_copy="main_thread"`(기존 동작: worker는 디스크 읽기만, GPU 복사는 요청 thread) 대 `"worker_stream"`(worker가 읽기에 이어 pinned buffer → GPU 복사를 별도 CUDA stream에서 `non_blocking=True`로 하고 event를 기록, 요청 thread는 쓰기 직전에 그 event를 기다림). 같은 세션에서 대화마다 arm 순서를 돌려 가며 쟀다. 수치는 followup TTFT 평균(ms).

| 모델 | FullLoad | HyperInfer | Ours | Ours/FullLoad | Ours/HyperInfer | HyperInfer/FullLoad | 순서 | 표시 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-VL-8B | 59.4 → 43.3 | 98.9 → 103.8 | 53.8 → 41.8 | 0.907 → 0.966 (+6.5%) | 0.544 → 0.403 (-26.0%) | 1.666 → 2.399 (+44.0%) | 같음 | 변함 |
| LLaVA-1.5-7B | 118.4 → 111.5 | 237.7 → 233.9 | 74.2 → 54.8 | 0.627 → 0.492 (-21.6%) | 0.312 → 0.234 (-25.0%) | 2.007 → 2.099 (+4.6%) | 같음 | 변함 |
| LLaVA-NeXT-7B | 465.5 → 412.6 | 719.4 → 720.4 | 143.3 → 95.7 | 0.308 → 0.232 (-24.7%) | 0.199 → 0.133 (-33.3%) | 1.545 → 1.746 (+13.0%) | 같음 | 변함 |

화살표는 main_thread → worker_stream. 표시는 미리 정한 기준(세 비율의 변화율이 모두 ±5% 이내이고 순서가 같으면 "유지", 아니면 "변함")을 그대로 붙인 것이고 판정이 아니다.

## Qwen3-VL-8B × MT-GQA

실행 `gpu_copy_mtgqa_qwen3_20261208T081352Z`, dev 단계: 이미지 40장, 대화 378개, arm 18개, 요청 20,412건 (2026-12-08T08:21:52Z – 2026-12-08T09:03:36Z). 조건은 README 60절의 본실험과 같다. 수치는 followup(T2–T3) 요청의 TTFT(ms)이다.

### 방법 × 복사 방식

| 방법 | main 평균 | p50 | p95 | worker 평균 | p50 | p95 | 차이 (ms) | 95% CI | 차이 (%) | EM main / worker |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FullLoad | 59.4 | 58.9 | 60.4 | 43.3 | 42.8 | 44.8 | -16.1 | [-16.7, -15.5] | -27.1% | 64.68 / 64.68 |
| HyperInfer | 98.9 | 98.2 | 100.6 | 103.8 | 102.4 | 105.1 | +4.8 | [+3.8, +6.0] | +4.9% | 65.21 / 65.21 |
| Ours | 53.8 | 53.5 | 54.6 | 41.8 | 41.5 | 42.9 | -12.1 | [-12.6, -11.6] | -22.4% | 62.70 / 62.70 |

차이 = worker_stream − main_thread (followup 요청 평균). CI는 이미지 단위 bootstrap(10,000회, seed 1234).

같은 코드를 두 번 잰 arm 사이의 차이(잡음의 크기):

| 같은 코드 두 번 | 첫 번째 | 두 번째 | 차이 (ms) | 95% CI | 차이 (%) |
|---|---:|---:|---:|---:|---:|
| FullLoad, worker_stream | 43.3 | 43.6 | +0.3 | [-0.3, +1.0] | +0.7% |
| HyperInfer, worker_stream | 103.8 | 104.2 | +0.4 | [-1.0, +1.7] | +0.4% |
| Ours, worker_stream | 41.8 | 41.8 | +0.0 | [-0.3, +0.2] | +0.0% |
| HyperInfer, main_thread | 98.9 | 98.4 | -0.5 | [-1.2, +0.3] | -0.5% |
| IMPRESS (두 arm이 같은 코드) | 113.5 | 112.5 | -0.9 | [-1.6, -0.3] | -0.8% |

### 방법 간 TTFT 비율

| 비율 | main_thread | worker_stream | 변화율 | 95% CI | ±5% |
|---|---:|---:|---:|---:|---:|
| Ours/FullLoad | 0.907 | 0.966 | +6.5% | [+4.9, +8.2]% | **벗어남** |
| Ours/HyperInfer | 0.544 | 0.403 | -26.0% | [-27.1, -24.9]% | **벗어남** |
| HyperInfer/FullLoad | 1.666 | 2.399 | +44.0% | [+41.5, +46.3]% | **벗어남** |

- 평균 순서(작은 것부터): main_thread Ours < FullLoad < HyperInfer / worker_stream Ours < FullLoad < HyperInfer → 같음.
- **표시(미리 정한 기준): 변함** — 세 비율의 변화율이 모두 ±5% 이내이고 순서가 같으면 "유지", 아니면 "변함". 판정이 아니다.

### FullLoad · Ours: 요청 thread가 본 시간

| arm | TTFT | hook 시간 | worker 대기(읽기) | worker의 upload 호출 | event 대기 | 도착 때 끝난 event |
|---|---:|---:|---:|---:|---:|---:|
| FullLoad, main_thread | 59.4 | 24.6 | 0.9 | — | — | — |
| FullLoad, worker_stream | 43.3 | 4.5 | 2.5 | 2.94 | 0.19 | 54,432 / 54,432 |
| Ours, main_thread | 53.8 | 21.3 | 0.2 | — | — | — |
| Ours, worker_stream | 41.8 | 1.5 | 0.2 | 1.39 | 0.12 | 27,216 / 27,216 |

hook 시간 = layer 앞 hook 안에서 보낸 시간의 합(대기 + cache 쓰기). worker 대기 = 요청 thread가 worker의 결과를 기다린 시간. upload 호출 = worker가 복사를 stream에 올리는 호출에 쓴 시간(요청당 합). event 대기 = 요청 thread가 복사 완료 event를 기다린 시간.

### HyperInfer: prefetch 대기, hook 시간, prefetch로 채운 비율

| 항목 (요청당 평균) | main_thread | worker_stream | main_thread 두 번째 | worker_stream 두 번째 |
|---|---:|---:|---:|---:|
| followup TTFT (ms) | 98.9 | 103.8 | 98.4 | 104.2 |
| hook 시간 (ms) | 57.4 | 55.9 | 57.2 | 55.8 |
| prefetch 대기 (ms) = probe key 대기 + 진행 중 읽기 마무리 대기 | 0.17 | 0.30 | 0.17 | 0.21 |
| 　probe key 대기 | 0.07 | 0.13 | 0.07 | 0.07 |
| 　진행 중 읽기 마무리 대기 | 0.11 | 0.17 | 0.10 | 0.14 |
| upload event 대기 (ms) | 0.00 | 0.34 | 0.00 | 0.34 |
| prefetch 대기 + event 대기 (ms) | 0.17 | 0.63 | 0.17 | 0.55 |
| prefetch로 채운 비율 (layer 1 이후 사용 토큰) | 91.7% | 91.5% | 91.7% | 91.5% |
| prefetch한 바이트 (MB/요청) | 31.83 | 31.72 | 31.85 | 31.74 |
| 그중 쓰지 않은 바이트 (MB/요청) | 7.59 | 7.52 | 7.60 | 7.52 |
| 주 thread가 읽은 빠진 K·V (MB/요청) | 2.21 | 2.26 | 2.21 | 2.24 |
| 빠진 K·V 읽기 시간 (ms) | 1.63 | 2.02 | 1.59 | 2.00 |
| cache에 올리는 시간 (ms) | 4.10 | 3.34 | 4.09 | 3.34 |
| fallback layer 수 / layer 수 | 5.26 / 36 | 5.26 / 36 | 5.26 / 36 | 5.26 / 36 |
| 읽기 바이트 (MB/요청), 읽기 호출 수 | 41.94, 300.6 | 41.87, 299.8 | 41.94, 300.7 | 41.87, 299.8 |

### GPU 메모리 최대 사용량

| 방법 | allocated 최대 main (GiB) | worker (GiB) | 차이 (MiB) | allocated 요청 평균 main | worker | reserved 최대 main (GiB) | worker (GiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| FullLoad | 6.378 | 6.378 | +0.0 | 6.256 | 6.255 | 7.889 | 7.889 |
| HyperInfer | 6.378 | 6.371 | -7.8 | 6.254 | 6.253 | 7.889 | 7.889 |
| Ours | 6.355 | 6.367 | +12.4 | 6.235 | 6.246 | 7.889 | 7.889 |

요청마다 `reset_peak_memory_stats` 뒤 `max_memory_allocated` / `max_memory_reserved`를 기록했다(followup 요청). reserved는 allocator가 잡아 둔 양이라 앞선 요청의 영향이 남는다.

### 참고 arm: 60절의 Ours (hook의 non_blocking 복사)

| arm | 평균 | p50 | p95 | main_thread와의 차이 (ms) | 95% CI | hook 시간 | EM |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ours, main_thread (blocking 복사) | 53.8 | 53.5 | 54.6 | — | — | 21.3 | 62.70 |
| Ours, 60절 방식 (hook의 non_blocking 복사) | 41.5 | 41.5 | 42.6 | -12.4 | [-12.8, -12.0] | 1.3 | 62.70 |
| Ours, worker_stream | 41.8 | 41.5 | 42.9 | -12.1 | [-12.6, -11.6] | 1.5 | 62.70 |

worker_stream − 60절 방식 = +0.3 ms, 95% CI [+0.1, +0.6]. 60절 방식의 비율(참고): Ours/FullLoad 0.699, Ours/HyperInfer 0.419.

### 읽은 바이트와 호출 수 (followup 요청 평균)

| 방법 | 바이트 main (MB) | worker (MB) | 호출 수 main | worker |
|---|---:|---:|---:|---:|
| FullLoad | 41.42 | 41.42 | 72.0 | 72.0 |
| HyperInfer | 41.94 | 41.87 | 300.6 | 299.8 |
| Ours | 10.48 | 10.48 | 36.0 | 36.0 |

FullLoad와 Ours는 요청마다 바이트·호출 수가 같다(gate a). HyperInfer는 선택에 필요한 K·V 바이트와 probe 읽기가 요청마다 같고(gate a), 미리 읽다가 멈추는 양은 각 layer 계산이 끝난 시점에 달려 있어 합계가 달라진다. 멈춤을 worker 끝까지 미룬 arm에서는 합계도 같다(gate a).

### gate

**gate 단계 (4장, 요청 2,646건): PASS**

| gate | 결과 | 내용 |
|---|---|---|
| `0_every_arm_ran_with_its_rule` | PASS | 요청 1764, 불일치 0 |
| `a_fullload_main_thread_vs_worker_stream` | PASS | 요청 147, 불일치 0 |
| `a_ours_main_thread_vs_worker_stream` | PASS | 요청 147, 불일치 0 |
| `a_hyperinfer_main_thread_vs_worker_stream` | PASS | 요청 147, 불일치 0 |
| `a_hyperinfer_held_stop_main_thread_vs_worker_stream` | PASS | 요청 147, 불일치 0; 끝까지 읽지 않은 job 0 |
| `b_fullload_nan_before_copy` | PASS | 요청 147, 불일치 0; 검사 실패 0 |
| `b_ours_nan_before_copy` | PASS | 요청 147, 불일치 0; 검사 실패 0 |
| `b_hyperinfer_nan_before_copy` | PASS | 요청 147, 불일치 0; 검사 실패 0 |
| `c_impress_same_under_both_rules` | PASS | 요청 147, 불일치 0; TTFT 차이 mean -1.51% (한도 ±4.5%), p50 -1.19% (한도 ±4.5%), p95 -2.99% (한도 ±10.0%) |
| `d_fullload_worker_stream_repeat` | PASS | 요청 147, 불일치 0 |
| `d_ours_worker_stream_repeat` | PASS | 요청 147, 불일치 0 |
| `d_hyperinfer_worker_stream_repeat` | PASS | 요청 147, 불일치 0 |
| `d_hyperinfer_main_thread_repeat` | PASS | 요청 147, 불일치 0 |

기록(기준 없음): T1 생성 토큰이 모든 arm에서 같은 대화 49 / 49. 참고 arm의 생성 토큰·읽기가 main_thread arm과 다른 요청: ours_hook_nonblocking 0.

**dev 단계 (40장, 요청 20,412건): PASS**

| gate | 결과 | 내용 |
|---|---|---|
| `0_every_arm_ran_with_its_rule` | PASS | 요청 13608, 불일치 0 |
| `a_fullload_main_thread_vs_worker_stream` | PASS | 요청 1134, 불일치 0 |
| `a_ours_main_thread_vs_worker_stream` | PASS | 요청 1134, 불일치 0 |
| `a_hyperinfer_main_thread_vs_worker_stream` | PASS | 요청 1134, 불일치 0 |
| `a_hyperinfer_held_stop_main_thread_vs_worker_stream` | PASS | 요청 1134, 불일치 0; 끝까지 읽지 않은 job 0 |
| `b_fullload_nan_before_copy` | PASS | 요청 1134, 불일치 0; 검사 실패 0 |
| `b_ours_nan_before_copy` | PASS | 요청 1134, 불일치 0; 검사 실패 0 |
| `b_hyperinfer_nan_before_copy` | PASS | 요청 1134, 불일치 0; 검사 실패 0 |
| `c_impress_same_under_both_rules` | PASS | 요청 1134, 불일치 0; TTFT 차이 mean -0.81% (한도 ±2.5%), p50 -0.77% (한도 ±2.5%), p95 -1.11% (한도 ±9.0%) |
| `d_fullload_worker_stream_repeat` | PASS | 요청 1134, 불일치 0 |
| `d_ours_worker_stream_repeat` | PASS | 요청 1134, 불일치 0 |
| `d_hyperinfer_worker_stream_repeat` | PASS | 요청 1134, 불일치 0 |
| `d_hyperinfer_main_thread_repeat` | PASS | 요청 1134, 불일치 0 |

기록(기준 없음): T1 생성 토큰이 모든 arm에서 같은 대화 378 / 378. 참고 arm의 생성 토큰·읽기가 main_thread arm과 다른 요청: ours_hook_nonblocking 0.

## LLaVA-1.5-7B × MT-GQA

실행 `gpu_copy_mtgqa_l15_20261208T081352Z`, dev 단계: 이미지 40장, 대화 378개, arm 21개, 요청 23,814건 (2026-12-08T09:15:14Z – 2026-12-08T10:32:12Z). 조건은 README 53절의 본실험과 같다. 수치는 followup(T2–T3) 요청의 TTFT(ms)이다.

### 방법 × 복사 방식

| 방법 | main 평균 | p50 | p95 | worker 평균 | p50 | p95 | 차이 (ms) | 95% CI | 차이 (%) | EM main / worker |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FullLoad | 118.4 | 116.5 | 133.3 | 111.5 | 110.2 | 116.9 | -7.0 | [-7.9, -6.1] | -5.9% | 67.33 / 67.33 |
| HyperInfer | 237.7 | 236.0 | 253.2 | 233.9 | 232.9 | 248.2 | -3.8 | [-5.0, -2.6] | -1.6% | 66.27 / 66.27 |
| Ours | 74.2 | 73.5 | 76.4 | 54.8 | 54.5 | 56.8 | -19.4 | [-20.0, -19.0] | -26.2% | 64.95 / 64.95 |

차이 = worker_stream − main_thread (followup 요청 평균). CI는 이미지 단위 bootstrap(10,000회, seed 1234).

같은 코드를 두 번 잰 arm 사이의 차이(잡음의 크기):

| 같은 코드 두 번 | 첫 번째 | 두 번째 | 차이 (ms) | 95% CI | 차이 (%) |
|---|---:|---:|---:|---:|---:|
| FullLoad, worker_stream | 111.5 | 111.8 | +0.4 | [-0.5, +1.2] | +0.3% |
| HyperInfer, worker_stream | 233.9 | 235.1 | +1.2 | [+0.4, +2.0] | +0.5% |
| Ours, worker_stream | 54.8 | 54.8 | +0.0 | [-0.3, +0.5] | +0.0% |
| HyperInfer, main_thread | 237.7 | 238.1 | +0.4 | [-1.1, +1.7] | +0.1% |
| IMPRESS (두 arm이 같은 코드) | 242.2 | 243.0 | +0.8 | [+0.2, +1.5] | +0.3% |

### 방법 간 TTFT 비율

| 비율 | main_thread | worker_stream | 변화율 | 95% CI | ±5% |
|---|---:|---:|---:|---:|---:|
| Ours/FullLoad | 0.627 | 0.492 | -21.6% | [-22.4, -20.7]% | **벗어남** |
| Ours/HyperInfer | 0.312 | 0.234 | -25.0% | [-25.6, -24.4]% | **벗어남** |
| HyperInfer/FullLoad | 2.007 | 2.099 | +4.6% | [+3.6, +5.6]% | 이내 |

- 평균 순서(작은 것부터): main_thread Ours < FullLoad < HyperInfer / worker_stream Ours < FullLoad < HyperInfer → 같음.
- **표시(미리 정한 기준): 변함** — 세 비율의 변화율이 모두 ±5% 이내이고 순서가 같으면 "유지", 아니면 "변함". 판정이 아니다.

### FullLoad · Ours: 요청 thread가 본 시간

| arm | TTFT | hook 시간 | worker 대기(읽기) | worker의 upload 호출 | event 대기 | 도착 때 끝난 event |
|---|---:|---:|---:|---:|---:|---:|
| FullLoad, main_thread | 118.4 | 83.1 | 6.6 | — | — | — |
| FullLoad, worker_stream | 111.5 | 76.6 | 70.2 | 2.13 | 2.69 | 25,538 / 48,384 |
| Ours, main_thread | 74.2 | 39.7 | 0.3 | — | — | — |
| Ours, worker_stream | 54.8 | 19.8 | 0.4 | 1.50 | 0.16 | 23,984 / 24,192 |

hook 시간 = layer 앞 hook 안에서 보낸 시간의 합(대기 + cache 쓰기). worker 대기 = 요청 thread가 worker의 결과를 기다린 시간. upload 호출 = worker가 복사를 stream에 올리는 호출에 쓴 시간(요청당 합). event 대기 = 요청 thread가 복사 완료 event를 기다린 시간.

### HyperInfer: prefetch 대기, hook 시간, prefetch로 채운 비율

| 항목 (요청당 평균) | main_thread | worker_stream | main_thread 두 번째 | worker_stream 두 번째 |
|---|---:|---:|---:|---:|
| followup TTFT (ms) | 237.7 | 233.9 | 238.1 | 235.1 |
| hook 시간 (ms) | 192.9 | 191.7 | 193.2 | 192.0 |
| prefetch 대기 (ms) = probe key 대기 + 진행 중 읽기 마무리 대기 | 0.22 | 0.26 | 0.25 | 0.25 |
| 　probe key 대기 | 0.09 | 0.10 | 0.10 | 0.11 |
| 　진행 중 읽기 마무리 대기 | 0.13 | 0.17 | 0.14 | 0.14 |
| upload event 대기 (ms) | 0.00 | 0.37 | 0.00 | 0.37 |
| prefetch 대기 + event 대기 (ms) | 0.22 | 0.64 | 0.25 | 0.62 |
| prefetch로 채운 비율 (layer 1 이후 사용 토큰) | 19.5% | 17.2% | 19.5% | 17.2% |
| prefetch한 바이트 (MB/요청) | 48.12 | 36.90 | 48.07 | 37.04 |
| 그중 쓰지 않은 바이트 (MB/요청) | 0.00 | 0.00 | 0.00 | 0.01 |
| 주 thread가 읽은 빠진 K·V (MB/요청) | 204.63 | 215.85 | 204.68 | 215.72 |
| 빠진 K·V 읽기 시간 (ms) | 79.98 | 86.02 | 80.55 | 86.07 |
| cache에 올리는 시간 (ms) | 64.53 | 58.45 | 64.32 | 58.58 |
| fallback layer 수 / layer 수 | 16.52 / 32 | 16.52 / 32 | 16.52 / 32 | 16.52 / 32 |
| 읽기 바이트 (MB/요청), 읽기 호출 수 | 267.13, 190.3 | 267.13, 168.9 | 267.13, 190.2 | 267.14, 169.1 |

### GPU 메모리 최대 사용량

| 방법 | allocated 최대 main (GiB) | worker (GiB) | 차이 (MiB) | allocated 요청 평균 main | worker | reserved 최대 main (GiB) | worker (GiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| FullLoad | 4.501 | 4.501 | +0.0 | 4.482 | 4.482 | 6.701 | 6.701 |
| HyperInfer | 4.502 | 4.502 | +0.3 | 4.482 | 4.482 | 6.701 | 6.701 |
| Ours | 4.502 | 4.502 | -0.7 | 4.482 | 4.482 | 6.701 | 6.701 |

요청마다 `reset_peak_memory_stats` 뒤 `max_memory_allocated` / `max_memory_reserved`를 기록했다(followup 요청). reserved는 allocator가 잡아 둔 양이라 앞선 요청의 영향이 남는다.

### 참고 arm: dtype 변환 위치 (LLaVA)

LLaVA store는 float16, cache는 bfloat16이다. main_thread(기존 코드)는 blocking 복사라 변환을 host에서 하고, worker_stream은 저장된 바이트를 올린 뒤 GPU에서 변환한다. 그래서 위 차이에는 "누가 복사하는가"와 "변환을 어디서 하는가"가 함께 들어 있다. 참고 arm `…_gpuconv`는 복사는 주 thread 그대로 두고 변환만 GPU에서 한 것이고, `hyperinfer_async_ws_gpuconv`는 worker_stream에서 주 thread가 복사하는 빠진 K·V까지 GPU에서 변환한 것이다.

| 방법 | main_thread | main_thread + GPU 변환 | worker_stream | worker_stream + 전부 GPU 변환 | 변환 위치의 몫 (ms, 95% CI) | 복사 주체의 몫 (ms, 95% CI) |
|---|---:|---:|---:|---:|---:|---:|
| FullLoad | 118.4 | 113.3 | 111.5 | (= worker_stream) | -5.1 [-6.4, -3.5] | -1.8 [-3.4, -0.4] |
| HyperInfer | 237.7 | 193.0 | 233.9 | 198.2 | -44.7 [-45.9, -43.5] | +5.2 [+4.3, +6.1] |
| Ours | 74.2 | 56.7 | 54.8 | (= worker_stream) | -17.5 [-18.1, -17.1] | -1.9 [-2.0, -1.7] |

변환 위치의 몫 = (main_thread + GPU 변환) − main_thread. 복사 주체의 몫 = (변환을 전부 GPU에서 하는 worker 복사 arm) − (main_thread + GPU 변환).

변환 위치를 전부 GPU로 맞춘 비교(주 thread 복사 = `…_gpuconv` 대 worker 복사)의 비율:

| 비율 | 주 thread 복사 | worker 복사 | 변화율 | 95% CI | ±5% |
|---|---:|---:|---:|---:|---:|
| Ours/FullLoad | 0.500 | 0.492 | -1.7% | [-3.0, -0.2]% | 이내 |
| Ours/HyperInfer | 0.294 | 0.276 | -5.9% | [-6.4, -5.3]% | **벗어남** |
| HyperInfer/FullLoad | 1.703 | 1.778 | +4.4% | [+3.1, +5.8]% | 이내 |

- 순서: 주 thread 복사 Ours < FullLoad < HyperInfer / worker 복사 Ours < FullLoad < HyperInfer → 같음. 같은 기준을 여기에 적용하면 "변함"이다(참고. 표시는 위의 main_thread 대 worker_stream에 붙인다).

### 읽은 바이트와 호출 수 (followup 요청 평균)

| 방법 | 바이트 main (MB) | worker (MB) | 호출 수 main | worker |
|---|---:|---:|---:|---:|
| FullLoad | 301.99 | 301.99 | 64.0 | 64.0 |
| HyperInfer | 267.13 | 267.13 | 190.3 | 168.9 |
| Ours | 75.50 | 75.50 | 32.0 | 32.0 |

FullLoad와 Ours는 요청마다 바이트·호출 수가 같다(gate a). HyperInfer는 선택에 필요한 K·V 바이트와 probe 읽기가 요청마다 같고(gate a), 미리 읽다가 멈추는 양은 각 layer 계산이 끝난 시점에 달려 있어 합계가 달라진다. 멈춤을 worker 끝까지 미룬 arm에서는 합계도 같다(gate a).

### gate

**gate 단계 (4장, 요청 3,087건): PASS**

| gate | 결과 | 내용 |
|---|---|---|
| `0_every_arm_ran_with_its_rule` | PASS | 요청 2058, 불일치 0 |
| `a_fullload_main_thread_vs_worker_stream` | PASS | 요청 147, 불일치 0 |
| `a_ours_main_thread_vs_worker_stream` | PASS | 요청 147, 불일치 0 |
| `a_hyperinfer_main_thread_vs_worker_stream` | PASS | 요청 147, 불일치 0 |
| `a_hyperinfer_held_stop_main_thread_vs_worker_stream` | PASS | 요청 147, 불일치 0; 끝까지 읽지 않은 job 0 |
| `b_fullload_nan_before_copy` | PASS | 요청 147, 불일치 0; 검사 실패 0 |
| `b_ours_nan_before_copy` | PASS | 요청 147, 불일치 0; 검사 실패 0 |
| `b_hyperinfer_nan_before_copy` | PASS | 요청 147, 불일치 0; 검사 실패 0 |
| `c_impress_same_under_both_rules` | PASS | 요청 147, 불일치 0; TTFT 차이 mean -0.65% (한도 ±4.5%), p50 -0.27% (한도 ±4.5%), p95 -0.00% (한도 ±10.0%) |
| `d_fullload_worker_stream_repeat` | PASS | 요청 147, 불일치 0 |
| `d_ours_worker_stream_repeat` | PASS | 요청 147, 불일치 0 |
| `d_hyperinfer_worker_stream_repeat` | PASS | 요청 147, 불일치 0 |
| `d_hyperinfer_main_thread_repeat` | PASS | 요청 147, 불일치 0 |

기록(기준 없음): T1 생성 토큰이 모든 arm에서 같은 대화 49 / 49. 참고 arm의 생성 토큰·읽기가 main_thread arm과 다른 요청: fullload_gpuconv 0, hyperinfer_gpuconv 0, hyperinfer_ws_gpuconv 0, ours_gpuconv 0.

**dev 단계 (40장, 요청 23,814건): PASS**

| gate | 결과 | 내용 |
|---|---|---|
| `0_every_arm_ran_with_its_rule` | PASS | 요청 15876, 불일치 0 |
| `a_fullload_main_thread_vs_worker_stream` | PASS | 요청 1134, 불일치 0 |
| `a_ours_main_thread_vs_worker_stream` | PASS | 요청 1134, 불일치 0 |
| `a_hyperinfer_main_thread_vs_worker_stream` | PASS | 요청 1134, 불일치 0 |
| `a_hyperinfer_held_stop_main_thread_vs_worker_stream` | PASS | 요청 1134, 불일치 0; 끝까지 읽지 않은 job 0 |
| `b_fullload_nan_before_copy` | PASS | 요청 1134, 불일치 0; 검사 실패 0 |
| `b_ours_nan_before_copy` | PASS | 요청 1134, 불일치 0; 검사 실패 0 |
| `b_hyperinfer_nan_before_copy` | PASS | 요청 1134, 불일치 0; 검사 실패 0 |
| `c_impress_same_under_both_rules` | PASS | 요청 1134, 불일치 0; TTFT 차이 mean +0.33% (한도 ±2.5%), p50 +0.32% (한도 ±2.5%), p95 +0.47% (한도 ±9.0%) |
| `d_fullload_worker_stream_repeat` | PASS | 요청 1134, 불일치 0 |
| `d_ours_worker_stream_repeat` | PASS | 요청 1134, 불일치 0 |
| `d_hyperinfer_worker_stream_repeat` | PASS | 요청 1134, 불일치 0 |
| `d_hyperinfer_main_thread_repeat` | PASS | 요청 1134, 불일치 0 |

기록(기준 없음): T1 생성 토큰이 모든 arm에서 같은 대화 378 / 378. 참고 arm의 생성 토큰·읽기가 main_thread arm과 다른 요청: fullload_gpuconv 0, hyperinfer_gpuconv 0, hyperinfer_ws_gpuconv 0, ours_gpuconv 0.

## LLaVA-NeXT-7B × MT-GQA

실행 `gpu_copy_mtgqa_next_20261208T081352Z`, dev 단계: 이미지 40장, 대화 378개, arm 21개, 요청 23,814건 (2026-12-08T11:06:59Z – 2026-12-08T15:07:16Z). 조건은 README 52절의 본실험과 같다. 수치는 followup(T2–T3) 요청의 TTFT(ms)이다.

### 방법 × 복사 방식

| 방법 | main 평균 | p50 | p95 | worker 평균 | p50 | p95 | 차이 (ms) | 95% CI | 차이 (%) | EM main / worker |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FullLoad | 465.5 | 475.2 | 541.7 | 412.6 | 420.3 | 486.7 | -52.9 | [-55.3, -50.5] | -11.4% | 69.18 / 69.18 |
| HyperInfer | 719.4 | 717.3 | 824.1 | 720.4 | 720.9 | 811.2 | +1.1 | [-1.2, +3.3] | +0.1% | 61.38 / 61.38 |
| Ours | 143.3 | 142.9 | 162.9 | 95.7 | 94.0 | 113.5 | -47.7 | [-49.6, -45.6] | -33.2% | 68.12 / 68.12 |

차이 = worker_stream − main_thread (followup 요청 평균). CI는 이미지 단위 bootstrap(10,000회, seed 1234).

같은 코드를 두 번 잰 arm 사이의 차이(잡음의 크기):

| 같은 코드 두 번 | 첫 번째 | 두 번째 | 차이 (ms) | 95% CI | 차이 (%) |
|---|---:|---:|---:|---:|---:|
| FullLoad, worker_stream | 412.6 | 416.0 | +3.4 | [+1.6, +5.3] | +0.8% |
| HyperInfer, worker_stream | 720.4 | 721.6 | +1.1 | [-1.9, +4.5] | +0.2% |
| Ours, worker_stream | 95.7 | 94.9 | -0.8 | [-1.5, -0.1] | -0.8% |
| HyperInfer, main_thread | 719.4 | 720.1 | +0.7 | [-3.2, +5.5] | +0.1% |
| IMPRESS (두 arm이 같은 코드) | 718.4 | 719.1 | +0.7 | [-1.5, +2.8] | +0.1% |

### 방법 간 TTFT 비율

| 비율 | main_thread | worker_stream | 변화율 | 95% CI | ±5% |
|---|---:|---:|---:|---:|---:|
| Ours/FullLoad | 0.308 | 0.232 | -24.7% | [-26.2, -23.1]% | **벗어남** |
| Ours/HyperInfer | 0.199 | 0.133 | -33.3% | [-34.7, -32.0]% | **벗어남** |
| HyperInfer/FullLoad | 1.545 | 1.746 | +13.0% | [+12.0, +14.0]% | **벗어남** |

- 평균 순서(작은 것부터): main_thread Ours < FullLoad < HyperInfer / worker_stream Ours < FullLoad < HyperInfer → 같음.
- **표시(미리 정한 기준): 변함** — 세 비율의 변화율이 모두 ±5% 이내이고 순서가 같으면 "유지", 아니면 "변함". 판정이 아니다.

### FullLoad · Ours: 요청 thread가 본 시간

| arm | TTFT | hook 시간 | worker 대기(읽기) | worker의 upload 호출 | event 대기 | 도착 때 끝난 event |
|---|---:|---:|---:|---:|---:|---:|
| FullLoad, main_thread | 465.5 | 413.5 | 98.0 | — | — | — |
| FullLoad, worker_stream | 412.6 | 366.7 | 343.8 | 5.28 | 17.00 | 24,194 / 48,384 |
| Ours, main_thread | 143.3 | 105.4 | 5.3 | — | — | — |
| Ours, worker_stream | 95.7 | 57.8 | 37.2 | 1.31 | 11.21 | 133 / 24,948 |

hook 시간 = layer 앞 hook 안에서 보낸 시간의 합(대기 + cache 쓰기). worker 대기 = 요청 thread가 worker의 결과를 기다린 시간. upload 호출 = worker가 복사를 stream에 올리는 호출에 쓴 시간(요청당 합). event 대기 = 요청 thread가 복사 완료 event를 기다린 시간.

### HyperInfer: prefetch 대기, hook 시간, prefetch로 채운 비율

| 항목 (요청당 평균) | main_thread | worker_stream | main_thread 두 번째 | worker_stream 두 번째 |
|---|---:|---:|---:|---:|
| followup TTFT (ms) | 719.4 | 720.4 | 720.1 | 721.6 |
| hook 시간 (ms) | 662.5 | 664.5 | 662.2 | 665.6 |
| prefetch 대기 (ms) = probe key 대기 + 진행 중 읽기 마무리 대기 | 0.36 | 0.37 | 0.44 | 0.33 |
| 　probe key 대기 | 0.18 | 0.22 | 0.25 | 0.17 |
| 　진행 중 읽기 마무리 대기 | 0.18 | 0.15 | 0.19 | 0.16 |
| upload event 대기 (ms) | 0.00 | 0.37 | 0.00 | 0.36 |
| prefetch 대기 + event 대기 (ms) | 0.36 | 0.74 | 0.44 | 0.69 |
| prefetch로 채운 비율 (layer 1 이후 사용 토큰) | 1.3% | 0.8% | 1.4% | 0.8% |
| prefetch한 바이트 (MB/요청) | 20.93 | 19.34 | 21.35 | 18.92 |
| 그중 쓰지 않은 바이트 (MB/요청) | 0.00 | 0.00 | 0.00 | 0.00 |
| 주 thread가 읽은 빠진 K·V (MB/요청) | 964.64 | 966.22 | 964.21 | 966.64 |
| 빠진 K·V 읽기 시간 (ms) | 350.66 | 356.41 | 350.27 | 356.58 |
| cache에 올리는 시간 (ms) | 246.01 | 242.33 | 246.50 | 243.03 |
| fallback layer 수 / layer 수 | 16.68 / 32 | 16.68 / 32 | 16.68 / 32 | 16.68 / 32 |
| 읽기 바이트 (MB/요청), 읽기 호출 수 | 1041.12, 164.6 | 1041.12, 161.6 | 1041.12, 165.4 | 1041.12, 160.8 |

### GPU 메모리 최대 사용량

| 방법 | allocated 최대 main (GiB) | worker (GiB) | 차이 (MiB) | allocated 요청 평균 main | worker | reserved 최대 main (GiB) | worker (GiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| FullLoad | 6.861 | 6.842 | -18.7 | 6.116 | 6.115 | 9.748 | 9.748 |
| HyperInfer | 6.854 | 6.854 | +0.0 | 6.116 | 6.117 | 9.748 | 9.748 |
| Ours | 6.854 | 6.877 | +24.0 | 6.116 | 6.135 | 9.748 | 9.748 |

요청마다 `reset_peak_memory_stats` 뒤 `max_memory_allocated` / `max_memory_reserved`를 기록했다(followup 요청). reserved는 allocator가 잡아 둔 양이라 앞선 요청의 영향이 남는다.

### 참고 arm: dtype 변환 위치 (LLaVA)

LLaVA store는 float16, cache는 bfloat16이다. main_thread(기존 코드)는 blocking 복사라 변환을 host에서 하고, worker_stream은 저장된 바이트를 올린 뒤 GPU에서 변환한다. 그래서 위 차이에는 "누가 복사하는가"와 "변환을 어디서 하는가"가 함께 들어 있다. 참고 arm `…_gpuconv`는 복사는 주 thread 그대로 두고 변환만 GPU에서 한 것이고, `hyperinfer_async_ws_gpuconv`는 worker_stream에서 주 thread가 복사하는 빠진 K·V까지 GPU에서 변환한 것이다.

| 방법 | main_thread | main_thread + GPU 변환 | worker_stream | worker_stream + 전부 GPU 변환 | 변환 위치의 몫 (ms, 95% CI) | 복사 주체의 몫 (ms, 95% CI) |
|---|---:|---:|---:|---:|---:|---:|
| FullLoad | 465.5 | 436.0 | 412.6 | (= worker_stream) | -29.6 [-32.1, -26.8] | -23.4 [-25.2, -21.5] |
| HyperInfer | 719.4 | 541.7 | 720.4 | 545.4 | -177.6 [-184.2, -171.3] | +3.6 [+1.2, +6.3] |
| Ours | 143.3 | 93.8 | 95.7 | (= worker_stream) | -49.6 [-51.3, -47.8] | +1.9 [+1.0, +2.8] |

변환 위치의 몫 = (main_thread + GPU 변환) − main_thread. 복사 주체의 몫 = (변환을 전부 GPU에서 하는 worker 복사 arm) − (main_thread + GPU 변환).

변환 위치를 전부 GPU로 맞춘 비교(주 thread 복사 = `…_gpuconv` 대 worker 복사)의 비율:

| 비율 | 주 thread 복사 | worker 복사 | 변화율 | 95% CI | ±5% |
|---|---:|---:|---:|---:|---:|
| Ours/FullLoad | 0.215 | 0.232 | +7.8% | [+6.6, +9.0]% | **벗어남** |
| Ours/HyperInfer | 0.173 | 0.175 | +1.4% | [+0.3, +2.3]% | 이내 |
| HyperInfer/FullLoad | 1.243 | 1.322 | +6.4% | [+5.6, +7.2]% | **벗어남** |

- 순서: 주 thread 복사 Ours < FullLoad < HyperInfer / worker 복사 Ours < FullLoad < HyperInfer → 같음. 같은 기준을 여기에 적용하면 "변함"이다(참고. 표시는 위의 main_thread 대 worker_stream에 붙인다).

### 읽은 바이트와 호출 수 (followup 요청 평균)

| 방법 | 바이트 main (MB) | worker (MB) | 호출 수 main | worker |
|---|---:|---:|---:|---:|
| FullLoad | 1166.92 | 1166.92 | 64.0 | 64.0 |
| HyperInfer | 1041.12 | 1041.12 | 164.6 | 161.6 |
| Ours | 306.79 | 306.79 | 33.0 | 33.0 |

FullLoad와 Ours는 요청마다 바이트·호출 수가 같다(gate a). HyperInfer는 선택에 필요한 K·V 바이트와 probe 읽기가 요청마다 같고(gate a), 미리 읽다가 멈추는 양은 각 layer 계산이 끝난 시점에 달려 있어 합계가 달라진다. 멈춤을 worker 끝까지 미룬 arm에서는 합계도 같다(gate a).

### gate

**gate 단계 (4장, 요청 3,087건): PASS**

| gate | 결과 | 내용 |
|---|---|---|
| `0_every_arm_ran_with_its_rule` | PASS | 요청 2058, 불일치 0 |
| `a_fullload_main_thread_vs_worker_stream` | PASS | 요청 147, 불일치 0 |
| `a_ours_main_thread_vs_worker_stream` | PASS | 요청 147, 불일치 0 |
| `a_hyperinfer_main_thread_vs_worker_stream` | PASS | 요청 147, 불일치 0 |
| `a_hyperinfer_held_stop_main_thread_vs_worker_stream` | PASS | 요청 147, 불일치 0; 끝까지 읽지 않은 job 0 |
| `b_fullload_nan_before_copy` | PASS | 요청 147, 불일치 0; 검사 실패 0 |
| `b_ours_nan_before_copy` | PASS | 요청 147, 불일치 0; 검사 실패 0 |
| `b_hyperinfer_nan_before_copy` | PASS | 요청 147, 불일치 0; 검사 실패 0 |
| `c_impress_same_under_both_rules` | PASS | 요청 147, 불일치 0; TTFT 차이 mean -0.44% (한도 ±4.5%), p50 +0.21% (한도 ±4.5%), p95 -3.91% (한도 ±10.0%) |
| `d_fullload_worker_stream_repeat` | PASS | 요청 147, 불일치 0 |
| `d_ours_worker_stream_repeat` | PASS | 요청 147, 불일치 0 |
| `d_hyperinfer_worker_stream_repeat` | PASS | 요청 147, 불일치 0 |
| `d_hyperinfer_main_thread_repeat` | PASS | 요청 147, 불일치 0 |

기록(기준 없음): T1 생성 토큰이 모든 arm에서 같은 대화 49 / 49. 참고 arm의 생성 토큰·읽기가 main_thread arm과 다른 요청: fullload_gpuconv 0, hyperinfer_gpuconv 0, hyperinfer_ws_gpuconv 0, ours_gpuconv 0.

**dev 단계 (40장, 요청 23,814건): PASS**

| gate | 결과 | 내용 |
|---|---|---|
| `0_every_arm_ran_with_its_rule` | PASS | 요청 15876, 불일치 0 |
| `a_fullload_main_thread_vs_worker_stream` | PASS | 요청 1134, 불일치 0 |
| `a_ours_main_thread_vs_worker_stream` | PASS | 요청 1134, 불일치 0 |
| `a_hyperinfer_main_thread_vs_worker_stream` | PASS | 요청 1134, 불일치 0 |
| `a_hyperinfer_held_stop_main_thread_vs_worker_stream` | PASS | 요청 1134, 불일치 0; 끝까지 읽지 않은 job 0 |
| `b_fullload_nan_before_copy` | PASS | 요청 1134, 불일치 0; 검사 실패 0 |
| `b_ours_nan_before_copy` | PASS | 요청 1134, 불일치 0; 검사 실패 0 |
| `b_hyperinfer_nan_before_copy` | PASS | 요청 1134, 불일치 0; 검사 실패 0 |
| `c_impress_same_under_both_rules` | PASS | 요청 1134, 불일치 0; TTFT 차이 mean +0.09% (한도 ±2.5%), p50 +0.32% (한도 ±2.5%), p95 +0.67% (한도 ±9.0%) |
| `d_fullload_worker_stream_repeat` | PASS | 요청 1134, 불일치 0 |
| `d_ours_worker_stream_repeat` | PASS | 요청 1134, 불일치 0 |
| `d_hyperinfer_worker_stream_repeat` | PASS | 요청 1134, 불일치 0 |
| `d_hyperinfer_main_thread_repeat` | PASS | 요청 1134, 불일치 0 |

기록(기준 없음): T1 생성 토큰이 모든 arm에서 같은 대화 378 / 378. 참고 arm의 생성 토큰·읽기가 main_thread arm과 다른 요청: fullload_gpuconv 0, hyperinfer_gpuconv 0, hyperinfer_ws_gpuconv 0, ours_gpuconv 0.

## 테스트와 사전 측정

- 기존 테스트 포함 전체(`python -m unittest discover -s tests`), transformers 4.57.6: 1148개 실행, 실패 5개 (이 작업 전부터 있던 실패 목록 밖의 새 실패 0개) → PASS
- 기존 테스트 포함 전체(`python -m unittest discover -s tests`), transformers 5.13.1: 1166개 실행, 실패 6개 (이 작업 전부터 있던 실패 목록 밖의 새 실패 0개; 타이밍에 달린 기존 테스트의 호출 수 비교 실패 1개는 계약 5절 gate e에 따라 세지 않고 기록: `test_selection_and_output_are_the_same (test_qwen3_v2.NoGroupingTests) (kind='hyperinfer', thr=1.1, kv_prefetch='async')`) → PASS
- `tests/test_gpu_copy.py`, `mllm_ft`: 48개 실행, skip 0개 → PASS
- `tests/test_gpu_copy.py`, `.venv-glm46v`: 48개 실행, skip 0개 → PASS

float16 → bfloat16 변환 위치별 시간(layer 하나의 K 또는 V block, pinned host memory → GPU, 300회 중 앞 10% 제외, CPU thread 2개):

| block | main_thread: host conversion + blocking copy | host conversion alone | raw blocking copy + conversion on the GPU | raw non_blocking copy + conversion on the GPU |
|---|---:|---:|---:|---:|
| LLaVA-1.5-7B, 576 visual tokens (4.7 MB) | 1.06 ms | 0.80 ms | 0.21 ms | 0.21 ms |
| LLaVA-NeXT-7B, 2144 visual tokens (17.6 MB) | 4.24 ms | 3.01 ms | 0.76 ms | 0.76 ms |

중앙값이다. Qwen3 store는 bfloat16 비트 그대로라 변환이 없다.

## 실행 조건과 파일

- 조건, arm, gate 기준, 내가 정한 것: `docs/gpu_copy_contract.md` (실행 전에 고정, 각 run의 `CONTRACT.md`가 사본).
- 코드(모두 새 파일): `mmimpress/gpu_copy.py`, `mmimpress/qwen3/serve_v3.py`, `tests/test_gpu_copy.py`, `scripts/276_eval_gpu_copy_llava.py`, `scripts/277_eval_gpu_copy_qwen3.py`, `scripts/278_validate_gpu_copy.py`, `scripts/279_report_gpu_copy.py`, `scripts/gpu_copy_common.py`, `scripts/run_gpu_copy.sh`. 고친 기존 파일은 지시받은 `docs/hyperinfer_port_contract.md`의 m행 하나다.
- 실행: `runs/gpu_copy_mtgqa_qwen3_20261208T081352Z`, `runs/gpu_copy_mtgqa_l15_20261208T081352Z`, `runs/gpu_copy_mtgqa_next_20261208T081352Z`; 체인 `results/gpu_copy_mtgqa_20261208T081352Z/` (status.json, gates/, arms.csv, report.json).
- 드라이버 상태: `done`, 종료 2026-12-08T15:08:06Z.

