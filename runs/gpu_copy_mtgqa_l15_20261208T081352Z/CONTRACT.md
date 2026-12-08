# prefetch한 KV의 GPU 복사를 worker가 하는 방식(`gpu_copy="worker_stream"`)이 방법 간 비교를 바꾸는지: 실행 계약

작성 2026-12-08. 실행 전에 동결한다. freeze 단계가 이 문서와 대조표(`docs/hyperinfer_port_contract.md`)의 SHA-256을 `config.json`에 기록하고, 모든 요청 단계가 시작할 때 이 문서·대조표·소스 파일의 SHA-256을 다시 확인한다. "내가 정한 것"이라고 적은 항목은 지시문에 없어서 실행 전에 내가 정한 것이다(9절에 모아 적는다).

## 1. 범위

- gate 4장 → DEV 40장만 잰다. **본실험(398장)은 돌리지 않는다.** 평가 스크립트에는 main 단계가 없다.
- 대상: LLaVA-NeXT-7B × MT-GQA, LLaVA-1.5-7B × MT-GQA, Qwen3-VL-8B × MT-GQA. 모델마다 별도 실행 디렉터리(`runs/gpu_copy_mtgqa_{next,l15,qwen3}_<UTC>`).
- 측정 보고다. 판정은 두지 않는다. 미리 정한 기준에 따른 표시("유지" / "변함")만 붙인다(7절).
- 기존 코드·결과는 고치거나 덮어쓰지 않는다. 새 파일만 더한다: `mmimpress/gpu_copy.py`, `mmimpress/qwen3/serve_v3.py`, `tests/test_gpu_copy.py`, `scripts/276–279`, `scripts/gpu_copy_common.py`, `scripts/run_gpu_copy.sh`, 이 문서. 고치는 기존 파일은 지시받은 대조표 m행 하나다(그 표를 SHA로 동결한 이전 실행들은 각자의 `PORT_TABLE.md` 사본을 갖고 있다).

## 2. 공개 코드 대조 결과 (구현 전 확인, commit `91df7a2fc12581c6780a6485c5b50e7fd9ef9d0e`)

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

## 3. 구현

- 옵션 `gpu_copy`: `"main_thread"`(기본, 기존 동작. 기존 요청 함수를 그대로 부른다) / `"worker_stream"`.
- `"worker_stream"`의 규칙(세 방법 공통, `mmimpress/gpu_copy.py`의 `WorkerCopy`):
  - **worker**(기존의 미리 읽는 thread 1개): 디스크 읽기 → 읽은 바이트를 page-locked host buffer에 둠 → 장치마다 하나인 별도 CUDA stream 안에서 GPU tensor를 만들고 `copy_(host, non_blocking=True)` → `torch.cuda.Event().record(stream)`.
  - **주 thread**: 그 데이터를 cache에 쓰기 직전에 `event.synchronize()`로 기다린 뒤 cache에 쓴다. 쓴 뒤 올려 둔 tensor는 `record_stream`으로 주 stream의 사용이 끝난 뒤에 재사용되게 하고 놓는다. 요청이 끝날 때 worker stream을 비운다.
- 방법별 적용:
  - **FullLoad**: worker가 layer 순서로 읽는 모든 K·V block. layer l의 hook이 그 layer의 K, V event를 기다린 뒤 cache에 쓴다.
  - **Ours**: worker가 layer 순서로 읽는 packed 파일의 모든 구간(store가 원래 갖고 있는 page-locked buffer에서 바로 올린다). layer l의 hook이 event를 기다린 뒤 쓴다.
  - **HyperInfer**: worker가 prefetch한 K·V chunk만. layer 시작에서 주 thread는 지금처럼 worker를 join하고(future), 이어서 그 job의 마지막 upload event를 기다린다(stream 하나에 순서대로 올리므로 앞의 복사도 끝난 것이다). 선택 뒤 cache에 쓸 때 prefetch된 chunk는 올라가 있는 tensor에서 쓴다. **probe key, 빠진 K·V(fallback layer 포함)는 지금처럼 주 thread가 읽고 blocking 복사한다.**
  - **IMPRESS**: K·V prefetch가 없으므로 바뀌는 class가 없다. 두 값에서 같은 코드가 돈다.
- 바꾸지 않는 것: 읽는 바이트, 읽는 순서, 읽기 호출, 선택, 멈춤 규칙(reactive truncation), 미리 읽는 한도(`max_ahead=None`, 기존 본실험 값), store 형식, 타이머 경계.
- 기존 요청 함수는 수정하지 않는다. `gpu_copy.using("worker_stream")`(Qwen3는 `serve_v3.using`) 문맥 안에서만 selector class를 worker_stream용 하위 class로 바꿔 끼우고, 문맥이 끝나면 되돌린다(요청 함수의 타이머·호출 순서는 그대로).
- **LLaVA의 dtype 변환 위치(구현 중 확인한 사실).** LLaVA store는 float16, cache는 bfloat16이다. main_thread(기존 코드)는 `vals.to(device, dtype)` blocking 복사이고, PyTorch는 blocking 복사에서 dtype 변환을 **host(CPU)에서** 먼저 한다. worker_stream은 저장된 float16 바이트를 그대로 올리고 변환은 **GPU에서** 한다(`non_blocking=True` 복사가 dtype이 다를 때 하는 것과 같은 자리다). 따라서 LLaVA에서는 두 방식의 차이에 "누가 복사하는가"와 "변환을 어디서 하는가"가 함께 들어 있다. 실행 전 측정(576토큰 block 4.7 MB, CPU thread 2개): host 변환 + blocking 복사 1.06 ms, 그중 host 변환만 0.80 ms, 바이트 그대로 복사 + GPU 변환 0.22 ms. 이 둘을 가르기 위해 LLaVA에 **참고 arm**(`…_gpuconv`: main_thread 복사 그대로, 변환만 GPU에서)을 둔다(4절, 9절 14번). 두 변환의 결과는 float16의 모든 비트 패턴(65,536개)에서 NaN payload를 빼고 비트가 같다(단위 테스트). Qwen3 store는 bfloat16 비트 그대로라 변환이 없다.

## 4. 조건과 arm

- 조건은 각 모델의 최신 본실험과 같다: LLaVA-NeXT = README 52절(`scripts/252` → `228` → `225` → `222`), LLaVA-1.5 = 53절(`scripts/252` → … → `206`), Qwen3 = `scripts/273`(61절 실행의 harness). 평가 스크립트는 이 harness들을 수정 없이 불러 arm 표만 바꾼다. 요청 전 page cache drop(타이머 밖), T1은 모든 arm이 픽셀부터, T2–T3는 arm 자신의 생성 이력, 요청 직전의 fsync된 기록 한 줄, 이미지 단위 commit은 그대로다.
- **Qwen3의 기준(내가 정한 것).** 지시문은 Qwen3의 조건을 60절로 적었다. 60절과 61절은 Ours hook의 host → GPU 복사 호출 하나만 다르다(60절 non_blocking, 61절 blocking = LLaVA와 같은 호출). `main_thread`의 Ours는 61절의 blocking 복사로 두고, 60절의 Ours는 지시대로 **참고 arm**(`ours_hook_nonblocking`)으로 넣는다. HyperInfer는 60절의 규칙(KV head 0·1·2)이다.
- arm 순서: 대화마다 arm 목록을 대화의 전역 순번만큼 회전한다(기존 harness의 규칙). 목록 순서는 아래 표의 순서다.

| 구분 | LLaVA arm (21개) | Qwen3 arm (18개) | 쓰임 |
|---|---|---|---|
| 측정 | `fullload_async`, `fullload_async_ws` | `fullload`, `fullload_ws` | FullLoad × {main_thread, worker_stream} |
| 측정 | `hyperinfer_async`, `hyperinfer_async_ws` | `hyperinfer`, `hyperinfer_ws` | HyperInfer × 두 방식 |
| 측정 | `<ours>`, `<ours>_ws` | `ours`, `ours_ws` | Ours × 두 방식 |
| 참고 | — | `ours_hook_nonblocking` | 60절의 Ours |
| 참고 | `fullload_async_gpuconv`, `hyperinfer_async_gpuconv`, `<ours>_gpuconv` | — | main_thread 복사 + GPU에서 dtype 변환 (3절). 표시 규칙에는 쓰지 않는다 |
| 참고 | `hyperinfer_async_ws_gpuconv` | — | worker_stream + 주 thread가 복사하는 빠진 K·V도 GPU에서 변환. worker_stream의 HyperInfer는 prefetch된 chunk만 GPU에서 변환되고 빠진 K·V는 host에서 변환되므로, 변환 위치를 전부 GPU로 맞춘 비교에 쓴다(FullLoad·Ours의 worker_stream은 이미 전부 GPU 변환이다) |
| gate (c) | `impress_official_async`, `…_ws` | `impress`, `impress_ws` | IMPRESS 두 방식 |
| gate (d) | `hyperinfer_async_repeat`, `hyperinfer_async_ws_repeat`, `fullload_async_ws_repeat`, `<ours>_ws_repeat` | `hyperinfer_repeat`, `hyperinfer_ws_repeat`, `fullload_ws_repeat`, `ours_ws_repeat` | 두 번째 실행 |
| gate (b) | `fullload_async_ws_nan`, `hyperinfer_async_ws_nan`, `<ours>_ws_nan` | `fullload_ws_nan`, `hyperinfer_ws_nan`, `ours_ws_nan` | 복사 전 NaN |
| gate (a) | `hyperinfer_held`, `hyperinfer_ws_held` | 같음 | 멈춤을 worker가 다 읽을 때까지 미룬 HyperInfer (시간 측정에 쓰지 않음) |

`<ours>` = `ours_origorder_kv25_U_packed_async`(NeXT), `llava15_kv_U25_origorder_packed_async`(1.5): 균등 25%, 원래 순서, packed, layer별 비동기 읽기.

- 요청 수: LLaVA 모델당 gate 49대화 × 3턴 × 21 = 3,087, DEV 378 × 3 × 21 = 23,814. Qwen3 gate 49 × 3 × 18 = 2,646, DEV 378 × 3 × 18 = 20,412.
- 타이머 밖에서 하는 것(두 방식 공통, 내가 정한 것): 프로세스 시작 때 worker stream을 만들고 page-locked 메모리의 크기 구간을 한 번씩 할당·반납해 둔다(이후 할당이 수백 ms 걸려 요청 직전 SSD가 절전에 들어가는 일을 막는다). store context의 page-locked arena는 그 context의 첫 저장 요청 때 arm의 방식과 무관하게 잡는다. 요청마다 걸린 시간을 `gpu_copy_prepare_ms`로 남긴다.
- Qwen3 harness의 예열(기록하지 않는 요청, 단계의 모든 arm 두 번씩)은 그대로다. LLaVA harness에는 arm별 예열이 없다(기존과 같음).

## 5. gate (4장 → DEV 40장)

각 모델에서 gate 단계(4장) 뒤와 DEV 단계(40장) 뒤에 아래를 판정한다. 비교는 같은 이미지·대화·턴의 요청끼리 한다.

| # | 지시문의 gate | 기준 |
|---|---|---|
| 0 | (실행 확인) | worker_stream arm의 모든 저장 요청이 worker_stream으로 돌았다(upload 수 > 0, 올린 tensor를 전부 놓음). FullLoad: upload = layer 수 × 2, upload 바이트 = 읽은 바이트. Ours: upload 바이트 = 읽은 바이트. HyperInfer: upload 수·바이트 = prefetch된 chunk 수·바이트. main_thread arm과 IMPRESS 두 arm은 upload가 없다 |
| a | 두 복사 방식의 생성 토큰, 읽기 바이트, 읽기 호출 수가 같다 | **FullLoad, Ours**: 모든 요청에서 생성 토큰, 읽은 바이트, 읽기 호출 수가 같다. LLaVA는 읽기 호출의 순서(syscall, 파일, offset, 길이, 읽은 thread)까지 같다. **HyperInfer**: 아래 "HyperInfer의 바이트·호출 수" |
| b | 복사가 끝나지 않은 KV를 쓰지 않는다 | NaN arm(올릴 GPU tensor를 NaN으로 채우고 그 채움이 끝난 것을 확인한 뒤 복사를 건다. host buffer도 요청 전에 NaN으로 채운다)의 생성 토큰이 worker_stream arm과 모든 요청에서 같다(HyperInfer는 layer별 선택도). FullLoad·Ours는 요청 뒤 cache의 시각 토큰 행에 NaN·Inf가 없다. HyperInfer는 기존 검사(읽지 않은 행 guard, cache의 시각 행 NaN 주입)도 통과한다 |
| c | IMPRESS는 두 방식에서 TTFT 분포까지 같다 | 두 arm의 생성 토큰, layer별 선택, 읽은 바이트, 읽기 호출 수가 모든 요청에서 같고, 두 arm 모두 upload가 없다. TTFT 분포: 아래 "IMPRESS의 TTFT 분포" |
| d | 두 번 실행 동일 | worker_stream의 두 번째 실행 arm이 첫 실행과 같다. FullLoad·Ours: 생성 토큰, 읽은 바이트, 읽기 호출 수. HyperInfer(두 방식 각각): 생성 토큰, layer별 선택 |
| e | 기존 테스트에 새 실패가 없다 | `python -m unittest discover -s tests`를 두 환경(transformers 4.57.6, 5.13.1)에서 돌려 `docs/qwen3_mtgqa_baseline_failures.json`에 적힌 실패 외의 실패가 없다. `tests/test_gpu_copy.py`는 두 환경에서 skip 없이 통과한다. **타이밍에 달린 기존 테스트 하나**(`test_qwen3_v2.NoGroupingTests.test_selection_and_output_are_the_same`의 `kv_prefetch='async'` 경우)는 async HyperInfer 요청 두 번의 읽기 호출 수가 같은지를 보는데, 그 수는 prefetch의 멈춤이 언제 걸리느냐에 달려 있다. 이 테스트의 실패는, 실패한 단언이 그 호출 수 비교이고 두 요청의 읽기 바이트가 같을 때에 한해 새 실패로 세지 않고 기록·보고한다(9절 15번). 그 밖의 단언(선택, 출력, cache 비트)에서 실패하면 새 실패다 |

**HyperInfer의 바이트·호출 수(내가 정한 것).** HyperInfer가 prefetch하는 양은 계산이 끝나는 시점에 달려 있어, 같은 방식으로 두 번 돌려도 읽은 바이트와 호출 수가 달라진다(`docs/mt_gqa_hyperinfer_v2_contract.md` gate 4: "prefetch된 양은 실행마다 달라질 수 있고, 얼마나 달랐는지 함께 적는다"). 그래서 이렇게 나눈다.

- 측정 arm 쌍(`hyperinfer` vs `hyperinfer_ws`): 생성 토큰, layer별 선택, probe 읽기의 바이트·호출 수, **선택이 요구한 K·V 바이트**(K·V 읽기 바이트 − prefetch했지만 쓰지 않은 바이트)가 모든 요청에서 같다. 전체 바이트·호출 수의 차이는 같은 방식 반복 arm 사이의 차이와 나란히 적는다(기준 없음).
- 멈춤을 미룬 arm 쌍(`hyperinfer_held` vs `hyperinfer_ws_held`): 매 layer의 멈춤을 worker가 예측 chunk를 다 읽을 때까지 미뤄 prefetch된 집합이 시점과 무관하다. 이 쌍에서 **생성 토큰, 종류별(probe / K / V) 읽기 바이트와 읽기 호출 수가 모든 요청에서 같다**(LLaVA는 읽기 호출의 집합도 같다). 이 두 arm은 시간 측정에 쓰지 않는다.

**IMPRESS의 TTFT 분포(내가 정한 것).** 같은 코드를 두 번 돌린 arm 쌍도 TTFT가 조금 다르다. 기존 실행에서 같은 코드 반복 arm 쌍의 followup TTFT 차이는 DEV 40장에서 평균 최대 1.2%, p50 최대 0.4%, p95 최대 4.4%, gate 4장에서 평균 최대 2.1%, p50 최대 0.5%, p95 최대 4.7%였다(`mt_gqa_hyperinfer_v2`의 HyperInfer 반복 arm 두 모델, `qwen3_mtgqa_v3`의 HyperInfer·Ours 반복 arm). 기준은 그 약 2배다.

- DEV 40장: |평균 차이| ≤ 2.5%, |p50 차이| ≤ 2.5%, |p95 차이| ≤ 9%.
- gate 4장: |평균 차이| ≤ 4.5%, |p50 차이| ≤ 4.5%, |p95 차이| ≤ 10%.
- 차이 = (worker_stream arm − main_thread arm) / main_thread arm, followup(T2–T3) 요청. 평균 차이의 이미지 단위 bootstrap 95% CI도 함께 적는다(기준 없음).

**FAIL이면 멈춘다.** 어느 모델의 어느 단계에서든 gate가 FAIL이면 그 뒤 단계와 남은 모델을 시작하지 않고 보고한다. 기준은 실행 뒤에 바꾸지 않는다. 이미지 audit(요청 집합, 프롬프트 이력, 읽기 계정, arm의 복사 방식)이 실패하면 그 단계가 중단된다.

## 6. 실행 순서

1. 기존 테스트(두 환경) + `tests/test_gpu_copy.py`(두 환경) → gate e. 이어서 float16 → bfloat16 변환 위치별 시간을 잰다(기록만, 기준 없음).
2. 모델 순서 Qwen3 → LLaVA-1.5 → LLaVA-NeXT(짧은 것부터, 내가 정한 것). 모델마다 freeze → gate 단계(4장) → gate 판정 → DEV 단계(40장) → gate 판정.
3. 세 모델이 끝나면 보고서(`scripts/279_report_gpu_copy.py`)를 만든다.
4. 드라이버 `scripts/run_gpu_copy.sh`는 스스로 분리되어 백그라운드에서 돌고, 같은 명령으로 이어서 돌릴 수 있다(이미지 단위 재시작).

## 7. 보고

- 맨 앞: 2절의 줄 번호 대조 결과.
- 모델별: 방법 × 복사 방식의 followup TTFT(평균, p50, p95), worker_stream − main_thread 차이와 이미지 단위 bootstrap 95% CI(10,000회, seed 1234). 같은 코드 반복 arm 사이의 차이를 잡음의 크기로 함께 적는다.
- 방법 간 TTFT 비율(Ours/FullLoad, Ours/HyperInfer, HyperInfer/FullLoad; followup TTFT 평균의 비)을 두 방식에서 나란히 적고, 비율의 변화율 = worker_stream의 비율 / main_thread의 비율 − 1.
- **표시 규칙(지시문의 기준).** 세 비율의 변화율이 모두 ±5% 이내이고 세 방법의 followup TTFT 평균 순서가 두 방식에서 같으면 "유지", 아니면 "변함". 모델별로 붙인다. 판정은 하지 않는다.
- HyperInfer: prefetch 대기 시간(요청 thread가 worker를 기다린 시간 = probe key 대기 + 진행 중이던 읽기의 마무리 대기, worker_stream은 여기에 upload event 대기를 더한 것도), hook 시간, prefetch로 채운 비율(layer 1 이후 사용 토큰 중 prefetch된 것)을 두 방식에서.
- GPU 메모리 최대 사용량(요청별 `max_memory_allocated`, `max_memory_reserved`)을 두 방식에서.
- Qwen3: 참고 arm(60절의 Ours). LLaVA: 참고 arm의 TTFT, 그리고 **변환 위치를 전부 GPU로 맞춘 비교**(main_thread 복사 = `…_gpuconv` 대 worker 복사 = FullLoad·Ours의 worker_stream arm과 `hyperinfer_async_ws_gpuconv`)의 차이·비율·변화율. 변환 위치의 몫과 복사 주체의 몫을 나눠 적는다. 표시 규칙은 지시문대로 main_thread 대 worker_stream에 붙이고, 변환 위치를 맞춘 비교에는 같은 규칙을 적용한 결과를 참고로만 적는다.
- gate 결과, 읽은 바이트·호출 수, 실행 조건.

## 8. 실행 중단·재개

- 드라이버는 flock으로 한 번에 하나만 돈다. 단계가 예외로 끝나면 상태를 기록하고 멈춘다. 같은 명령으로 다시 부르면 commit된 이미지는 건너뛰고 이어서 돈다.
- 측정 중에는 다른 GPU·디스크 작업과 단위 테스트를 돌리지 않는다.

## 9. 내가 정한 것 (지시문에 없던 결정)

1. 2절의 줄 범위 불일치 세 곳은 동작 차이가 아니므로 멈추지 않고 구현했다.
2. page-locked host buffer: 공개 코드는 worker가 chunk마다 새로 잡는다(P 1476, `_new_cpu_buffer`). 우리는 store context마다 arena 하나를 요청 타이머 밖에서 잡아 두고 worker가 거기에 읽은 바이트를 옮긴다(FullLoad: layer × K/V 칸, HyperInfer: 짝/홀 layer × K/V 칸). Ours는 store가 원래 갖고 있는 page-locked buffer를 쓴다. 세 방법 모두 할당 시간이 TTFT 밖이다.
3. 올릴 GPU tensor는 worker가 자기 stream에서 새로 만든다(`torch.empty`). HyperInfer의 worker는 읽은 chunk를 전부 올린다(나중에 선택되지 않는 것 포함. 공개 코드도 prefetch한 것을 전부 올린다).
4. FullLoad·Ours에서 주 thread가 event를 기다리는 곳은 그 layer의 hook 안, cache에 쓰기 직전이다. HyperInfer는 layer 시작의 join 직후 한 번(공개 코드의 `future.result()` + `event.synchronize()`와 같은 자리)이고, cache에 쓸 때 다시 확인한다(이미 끝난 event).
5. `max_ahead=None`이므로 worker_stream의 FullLoad·Ours는 GPU에 올려 둔 tensor가 계산보다 앞서 쌓일 수 있다. 한도를 따로 두지 않고(지시: 기존 값 유지) GPU 메모리 최대 사용량을 보고한다.
6. NaN 검사의 방법: 올릴 tensor를 NaN으로 채운 뒤 worker stream을 동기화해 채움이 끝났음을 보장하고 나서 복사를 건다(이 동기화는 NaN arm에만 있다). 주 thread가 event를 기다리지 않으면 NaN을 읽게 됨을 단위 테스트의 대조 시험으로 확인했다. FullLoad·Ours의 cache 전체에 NaN을 미리 넣지는 않는다(Ours는 mask된 행 × NaN이 출력에 섞이므로) — 대신 요청 뒤 쓴 행이 유한한지 본다.
7. HyperInfer의 바이트·호출 수 비교 방식과 멈춤을 미룬 arm(5절).
8. IMPRESS의 TTFT 분포 기준(5절).
9. Qwen3의 `main_thread` Ours는 61절의 blocking 복사, 60절의 Ours는 참고 arm(4절).
10. 타이머 밖 준비(page-locked 크기 구간 예열, arena를 arm의 방식과 무관하게 잡음)와 `gpu_copy_prepare_ms` 기록(4절).
11. 비율은 followup TTFT 평균의 비, 순서는 세 방법의 followup TTFT 평균 순서(7절).
12. gate FAIL 때 남은 모델도 시작하지 않는다(5절). 모델 순서(6절).
13. gate용 arm(반복, NaN, 멈춤을 미룬 arm, IMPRESS)을 같은 세션에 함께 돌린다. arm 순서는 회전만 하므로 한 arm의 직전 arm은 대부분 고정이다(목록에서 바로 앞 arm). 같은 코드 반복 arm 사이의 차이를 잡음의 크기로 보고한다.
14. LLaVA의 참고 arm 네 개(`…_gpuconv` 셋, `hyperinfer_async_ws_gpuconv`)는 지시문에 없다. 구현 중 worker_stream이 LLaVA에서 dtype 변환 위치까지 바꾼다는 것을 확인해, 두 효과를 같은 세션에서 나눠 볼 수 있게 내가 더했다. 요청 thread의 blocking 복사는 그대로 두고 `PrefixCache.write` / `write_full`의 변환만 GPU에서 하게 한 것이다(그 arm의 요청 동안만 바꾸고 되돌린다. 기존 파일은 수정하지 않는다). gate에는 쓰지 않고, 생성 토큰·읽기 바이트가 main_thread arm과 같은지는 기록만 한다.
15. gate e의 타이밍에 달린 기존 테스트. 실행 전 점검(2026-12-08, transformers 5.13.1 환경)에서 `test_qwen3_v2.NoGroupingTests.test_selection_and_output_are_the_same`의 `kind='hyperinfer', thr=1.1, kv_prefetch='async'` 경우가 전체 suite에서 가끔 실패했다(읽기 바이트는 같고 호출 수만 13 대 17). 확인한 것: (가) 이 작업의 코드를 전혀 불러오지 않은 새 프로세스에서 그 테스트만 60번 돌리면 1번 실패한다(두 번째 60번은 0번). (나) `tests/test_gpu_copy.py`를 먼저 돌린 같은 프로세스에서 120번 돌리면 0번 실패한다. (다) 전체 suite: 새 테스트 파일이 있을 때 12번 중 4번, 없을 때 8번 중 0번 실패했다. 즉 이 테스트는 이 작업과 무관하게 타이밍에 달려 있고(두 async 요청의 읽기 호출 수는 멈춤 시점에 따라 달라진다. 이 작업 4절의 "HyperInfer의 합계 바이트·호출 수는 타이밍에 달려 있다"와 같은 성질이다), 전체 suite 안에서의 실패 빈도는 새 테스트 파일이 있을 때 더 높게 관찰됐다(원인은 가리지 못했다. 새 테스트가 Python thread나 바꾼 설정을 남기지 않음은 확인했다). 기존 테스트 파일은 동결이라 고치지 않는다. 판정 규칙은 5절 gate e에 적은 대로이고, 실패가 나오면 보고서에 횟수와 함께 적는다.
