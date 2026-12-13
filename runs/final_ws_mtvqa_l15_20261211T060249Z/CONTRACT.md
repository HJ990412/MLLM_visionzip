# LLaVA-1.5-7B · LLaVA-NeXT-7B × MT-VQA, 최종 구성(`gpu_copy="worker_stream"`, 변환은 전부 GPU)으로 다시 재기: 실행 계약

작성 2026-12-11. 실행 전에 동결한다. freeze 단계가 이 문서의 SHA-256을 `config.json`에 기록하고, 모든 요청 단계가 시작할 때 이 문서·대조표(`docs/hyperinfer_port_contract.md`)·소스 파일의 SHA-256을 다시 확인한다. 두 모델은 실행 디렉터리가 따로이고(조합 4, 5) 이 문서 하나를 같이 쓴다. "내가 정한 것"은 지시문에 없어서 실행 전에 내가 정한 것이다(8절).

## 1. 범위

- 조합 4: **LLaVA-1.5-7B × MT-VQA**, 25,000장(이미지마다 대화 1개 × 3턴). 실행 디렉터리 `runs/final_ws_mtvqa_l15_<UTC>`.
- 조합 5: **LLaVA-NeXT-7B × MT-VQA**, 같은 25,000장. 실행 디렉터리 `runs/final_ws_mtvqa_next_<UTC>`.
- 데이터: MT-VQA-v2-reconstructed-25k(기존 실행과 같은 파일, workload SHA-256을 freeze가 확인한다).
- 다시 재는 방법: **FullLoad, HyperInfer, Ours**. IMPRESS는 재지 않는다. ReComp는 SSD를 읽지 않으므로 기존 기록을 쓴다.
- 측정 보고다. 판정은 두지 않는다. 기존 코드·결과는 고치거나 덮어쓰지 않는다(새 파일만 더한다).

## 2. 최종 구성 (모든 방법 공통)

README 62절에서 LLaVA의 float16 → bfloat16 변환을 host에서 하던 것이 TTFT에 크게 들어가 있음을 확인했다. store 형식(float16)은 그대로 두고 변환을 GPU에서 하는 구성으로 다시 잰다. `gpu_copy="worker_stream"` + 변환은 전부 GPU이고, HyperInfer 공개 코드(`91df7a2`)의 복사 방식과 같다. arm은 62절의 arm 그대로이고(arm 표는 이 작업의 MT-GQA 실행 `scripts/287`의 것), 저장된 KV를 읽는 모든 요청은 62절의 `scripts/276` `Backend.dispatch`를 지난다. `mmimpress/gpu_copy.py`는 62절의 파일을 수정 없이 쓴다. 방법 코드는 더하지 않는다.

| 방법 | arm (LLaVA-1.5 / LLaVA-NeXT) | 내용 |
|---|---|---|
| FullLoad | `fullload_async_ws` | 62절의 worker_stream arm. worker가 layer 순서로 읽은 모든 K·V block을 자기 CUDA stream에서 GPU로 복사, 변환은 GPU |
| HyperInfer | `hyperinfer_async_ws_gpuconv` | 62절의 같은 이름 arm. prefetch한 K·V는 worker가 별도 CUDA stream에서 복사, 빠진 K·V와 probe key는 주 thread가 복사하고 기다림, 변환은 전부 GPU |
| Ours | `llava15_kv_U25_origorder_packed_async_ws` / `ours_origorder_kv25_U_packed_async_ws` | 62절의 worker_stream arm. 균등 25%(k = ceil(0.25·N)), 원래 토큰 순서, packed store, layer별 비동기 읽기 |

## 3. 조건과 arm

- 그 밖의 실행 조건은 각 조합의 최신 본실험(LLaVA-1.5: README 55절, LLaVA-NeXT: README 56절)과 같다: `scripts/294` → `249`(+ `mtvqa_uniform_common.configure`: 균등 25% Ours arm과 그 store 검사) → `206`(LLaVA-1.5) / `222` → `209`(LLaVA-NeXT, 원본 LLaVA 토큰 id). 이 harness들을 수정 없이 불러 arm 표만 바꾼다. 요청 전 page cache drop(타이머 밖), T1은 모든 arm이 픽셀부터, T2–T3는 arm 자신의 생성 이력, greedy, 생성 상한 16, seed 1234, 요청 직전의 fsync된 기록 한 줄, 이미지 단위 commit. LLaVA-NeXT는 요청마다 프롬프트 토큰 id를 원본 LLaVA의 id와 비교한다(기존 harness).
- arm 순서: 대화마다 그 단계의 arm 목록을 대화의 전역 순번만큼 회전한다(기존 harness의 규칙).
- store: 이미지마다 FullLoad store, HyperInfer가 읽는 IMPRESS 배치 store, Ours packed store를 그 arm 자신의 T1에서 새로 만들고, 이미지가 commit되면 그 실행의 scratch에서 지운다(기존 규칙, 기존 store는 지우지 않는다).

| 단계 | 범위 | arm |
|---|---|---|
| gate | 4장 (v3 smoke 4장, 기존 MT-VQA 실행과 같음) | 아래 16개 |
| 파일럿 | 40장 (v3 pilot40, 기존 MT-VQA 실행과 같음) | 아래 16개 |
| 본실험 | 25,000장 | 최종 구성 3개를 대화마다 번갈아 한 실행으로 |

`<ours>` = `llava15_kv_U25_origorder_packed_async`(LLaVA-1.5) / `ours_origorder_kv25_U_packed_async`(LLaVA-NeXT).

| 구분 | arm | 쓰임 |
|---|---|---|
| 최종 구성 | `fullload_async_ws`, `hyperinfer_async_ws_gpuconv`, `<ours>_ws` | 본실험 구성 |
| 참고 | `recompute` | ReComp를 같은 세션에서 |
| 참고 | `fullload_async`, `hyperinfer_async`, `<ours>` | 기존 방식(main_thread 복사, host 변환) |
| 참고 | `fullload_async_gpuconv`, `hyperinfer_async_gpuconv`, `<ours>_gpuconv` | 주 thread 복사 + GPU 변환 |
| gate 4 | `fullload_async_ws_repeat`, `hyperinfer_async_ws_gpuconv_repeat`, `<ours>_ws_repeat` | 최종 구성의 두 번째 실행 |
| gate 3 | `fullload_async_ws_nan`, `hyperinfer_async_ws_gpuconv_nan`, `<ours>_ws_nan` | 올릴 GPU tensor와 host buffer를 복사 전에 NaN으로 채움 |

참고 arm은 파일럿에서 차이를 적는 데만 쓰고 본실험 구성에는 쓰지 않는다. 모델당 요청 수: gate 4 × 3 × 16 = 192, 파일럿 40 × 3 × 16 = 1,920, 본실험 25,000 × 3 × 3 = 225,000.

## 4. gate (4장 → 파일럿 40장)

두 단계 뒤에 각각 아래를 판정한다. 비교는 같은 이미지·대화·턴의 요청끼리 한다. **하나라도 FAIL이면 그 조합의 본실험을 시작하지 않고 보고한다.** 기준은 실행 뒤에 바꾸지 않는다. 검사 코드는 MT-GQA 조합의 것(`scripts/288`의 `gate_checks`)을 그대로 쓴다.

기존 본실험 기록:

| 모델 | ReComp | FullLoad | HyperInfer | Ours |
|---|---|---|---|---|
| LLaVA-1.5 | `runs/llava15_mtvqa_impress_code_20261118T053221Z` (`recompute`) | 같은 실행 (`fullload_async`) | `runs/mtvqa_uniform_20261130T040305Z/llava15` (`hyperinfer_async`) | 같은 실행 (`llava15_kv_U25_origorder_packed_async`) |
| LLaVA-NeXT | `runs/mtvqa_uniform_20261130T040305Z/llava_next` (`recompute`) | 같은 실행 (`fullload_async`) | 같은 실행 (`hyperinfer_async`) | 같은 실행 (`ours_origorder_kv25_U_packed_async`) |

| # | 지시문의 gate | 기준 |
|---|---|---|
| 0 | (실행 확인) | 모든 arm이 자기 구성으로 돌았다. worker_stream arm: upload한 tensor를 전부 놓음, FullLoad·Ours는 upload 수·바이트 = 읽기 호출 수·바이트, HyperInfer는 upload 수·바이트 = prefetch된 chunk 수·바이트이고 주 thread의 cache 쓰기가 GPU에서 변환됨. main_thread arm: upload 없음. GPU 변환 arm: 주 thread의 cache 쓰기가 GPU에서 변환됨. ReComp: store를 읽지 않음 |
| 1 | 파일럿의 모든 요청에서 생성 토큰이 기존 본실험 기록의 같은 이미지·대화·턴·방법과 같다 | 그 단계의 **모든 arm(16개), T1–T3**의 생성 토큰 id가 그 arm의 방법의 기존 본실험 기록(위 표)과 같다 |
| 2 | 읽기 바이트가 기존 기록과 같다(FullLoad, Ours). HyperInfer는 선택에 필요한 K·V 바이트와 probe 읽기가 같다 | 모든 followup 요청. FullLoad·Ours 계열 arm: 읽은 SSD 바이트 = 기존 기록. HyperInfer 계열 arm: 선택이 요구한 K·V 바이트(K·V 읽기 바이트 − prefetch했지만 쓰지 않은 바이트)와 probe 읽기(바이트, 호출 수) = 기존 기록. HyperInfer의 전체 바이트는 각 layer의 계산이 끝나는 시점에 달려 있어 비교하지 않는다 |
| 3 | 복사가 끝나지 않은 KV를 쓰지 않는다(NaN 주입) | NaN arm의 생성 토큰(HyperInfer는 layer별 선택도)이 최종 구성 arm과 모든 요청에서 같다. FullLoad·Ours: 요청 뒤 cache의 시각 토큰 행에 NaN·Inf가 없다. HyperInfer: 읽지 않은 행 guard가 깨끗하다 |
| 4 | 두 번 실행 동일 | 최종 구성의 두 번째 실행 arm이 첫 실행과 같다. FullLoad·Ours: 생성 토큰, 읽은 바이트, 읽기 호출 수(종류별). HyperInfer: 생성 토큰, layer별 선택, 선택에 필요한 K·V 바이트, probe 읽기 |
| 5 | 기존 테스트에 새 실패가 없다 | `python -m unittest discover -s tests`를 두 환경(transformers 4.57.6, 5.13.1)에서 돌려 `docs/final_ws_baseline_failures.json`에 적힌 실패 외의 실패가 없다. 타이밍에 달린 기존 테스트 하나의 처리는 `docs/gpu_copy_contract.md` 5절 gate e의 규칙 그대로다 |

이미지 audit(요청 집합, 프롬프트 이력, 읽기 계정, arm의 복사·변환 구성, Ours store가 균등 25%)이 실패하면 그 단계가 중단된다.

## 5. 본실험 단계의 처리

- **본실험은 토큰 불일치로 멈추지 않는다.** 요청마다 기존 본실험 기록과 생성 토큰을 비교해 불일치 수를 세고 보고한다(`gates/main_comparison.json`, 판정 아님).
- **정확도는 이번 실행의 답으로 직접 계산한다**: MT-VQA 공식 ten-answer score(기존 harness의 채점 그대로, 행의 `score`). 기존 값과 나란히 적는다.
- 실패한 요청, 재시작, 불일치는 모두 건수와 함께 보고한다. 요청이 예외로 끝나면 그 이미지의 시도가 중단되고, 다음 프로세스가 그 이미지를 T1부터 다시 잰다(이미지마다 대화 1개). commit된 행에는 실패한 요청이 없다.

## 6. 보고

- 표: ReComp(기존 기록, 실행일 표기), FullLoad, HyperInfer, Ours의 followup VQA score(이번 실행 값과 기존 값), TTFT 평균·p50·p95, 참고 열로 기존 TTFT, SSD MB/followup, 읽기 호출 수.
- 짝지은 차이와 비율(이미지 단위 bootstrap 95% CI, 10,000회, seed 1234): 품질 Ours − HyperInfer, Ours − FullLoad, Ours − ReComp, HyperInfer − FullLoad, TTFT 비율 Ours/FullLoad, Ours/HyperInfer, Ours/ReComp, HyperInfer/FullLoad. 비율은 followup TTFT 평균의 비다.
- HyperInfer: fallback 비율, 평균 Jaccard, prefetch로 채운 비율(layer 1 이후 사용 토큰 중 prefetch된 것), hook 시간.
- 파일럿: 참고 arm과의 차이(기존 방식, 주 thread 복사 + GPU 변환, 같은 세션의 ReComp).
- 보조 지표(보고용, 기존 MT-VQA 절과 같은 표기): 답을 소문자로 바꿔 같은 공식 채점기로 잰 점수.
- 산출물: `results/<run>/report.md`, `arms.csv`, `paired.csv`, `report.json`, `pilot_report.md`.

## 7. 실행

- 드라이버 `scripts/run_final_ws_mtvqa.sh runs/final_ws_mtvqa_<l15|next>_<UTC>`: 스스로 분리되어 백그라운드에서 돌고, 같은 명령으로 이어서 돌릴 수 있다(이미지 단위 재시작). GPU를 쓰는 다른 프로세스가 있으면 끝날 때까지 기다린 뒤 시작한다. 측정 중에는 GPU·SSD를 쓰는 다른 작업과 단위 테스트를 돌리지 않는다.
- 순서: freeze → 기존 테스트 → gate 단계 → 판정 → 파일럿 → 판정 → 파일럿 보고서 → admission → 본실험 → 기존 기록과의 비교(기록) → 보고서.
- 시작 전에 예상 소요 시간과 장치 쓰기량을 `results/<run>/prerun.json`, `status.json`, `driver.log`에 적고 바로 진행한다. 이미지마다 store 세 개를 새로 쓰기 때문에 쓰기량이 크다(freeze가 store 크기에서 계산해 적는다. 기존 실행 기준으로 LLaVA-1.5는 수십 TB, LLaVA-NeXT는 100 TB 안팎). 실행 중 `status.json`의 `ssd_written_gb`에 누적 쓰기량(커널의 장치 전체 카운터)을 적는다. **쓰기를 줄이는 설계나 쓰기량 기반 자동 중단은 넣지 않는다.**

## 8. 내가 정한 것 (지시문에 없던 결정)

1. gate 1의 범위는 파일럿의 모든 arm이다(참고 arm·gate용 arm 포함. 각 arm을 그 방법의 기존 본실험 기록과 비교하고, ReComp arm은 기존 ReComp 기록과 비교한다). "파일럿의 모든 요청"을 글자 그대로 읽었다.
2. gate 2의 "선택에 필요한 K·V 바이트" = K·V 읽기 바이트 − prefetch했지만 쓰지 않은 바이트(62절 gate a의 정의). probe 읽기는 바이트와 호출 수를 본다. FullLoad·Ours의 읽기 호출 수는 기록만 한다.
3. gate용 arm 6개(두 번째 실행, NaN)를 파일럿에 함께 돌린다. 4장 단계도 같은 16 arm이다. NaN 검사의 방법은 62절(`docs/gpu_copy_contract.md` 9절 6번)과 같다.
4. gate는 지시문의 목록(0–5)만 둔다. 기존 MT-VQA 실행에 있던 프롬프트 토큰 id gate(25,000대화의 id를 원본 LLaVA와 비교)와 Ours store의 질문 독립성 단계는 다시 돌리지 않는다. 같은 코드·같은 데이터이고, 이번 gate 1이 생성 토큰을 기존 기록과 요청 단위로 비교하며, LLaVA-NeXT harness는 요청마다 프롬프트 id를 원본 LLaVA의 id와 비교한다.
5. 기존 테스트의 기준 목록은 이 작업의 파일을 하나도 만들기 전인 2026-12-11에 두 환경에서 돌려 기록한 것이다(`docs/final_ws_baseline_failures.json`).
6. 새 단위 테스트는 두지 않는다. 방법 코드를 더하지 않았고 복사 메커니즘은 62절의 `tests/test_gpu_copy.py`(48개)가 검사한다. 새 실행기는 1장 리허설(`runs/final_ws_mtvqa_<model>_dev_*`, 측정 아님)로 확인한다.
7. 모델마다 실행 디렉터리를 따로 둔다(조합 4가 끝나면 commit·push하고 조합 5로 넘어가기 위해서다). `scripts/249`의 freeze는 두 모델의 표를 모두 적지만, 실행 디렉터리는 이름에 적힌 모델만 잰다.
8. 한 조합의 gate가 FAIL이어도 다른 조합은 진행한다. 기존 테스트(gate 5)가 FAIL이면 모든 조합에 공통이므로 뒤 조합도 시작하지 않는다.
9. Ours − ReComp, Ours/ReComp의 ReComp는 기존 기록이라 날짜가 다른 실행끼리의 비교다. 날짜 간 차이는 파일럿에서 ReComp와 기존 방식 arm을 같은 세션에 다시 재서 적는다. LLaVA-1.5의 ReComp·FullLoad 기존 기록은 2026-11-18 실행이다.
10. "기존 TTFT" 참고 열과 "기존 값"은 기존 본실험 기록의 같은 이미지·대화·턴 값이다.
11. 보조 지표(소문자화 점수)는 기존 MT-VQA 절(55–56절)에 있던 열이라 같이 적는다. 품질의 기준 값은 공식 점수다.
12. 조합이 끝나면 README 절을 쓰고 commit·push한 뒤 다음 조합으로 넘어간다(체인 `scripts/run_final_ws_chain.sh`).
