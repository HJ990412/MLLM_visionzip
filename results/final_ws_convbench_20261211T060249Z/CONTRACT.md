# ConvBench × LLaVA-NeXT-7B · LLaVA-1.5-7B, 최종 구성(`gpu_copy="worker_stream"`, 변환은 전부 GPU)으로 다시 재기: 실행 계약

작성 2026-12-11. 실행 전에 동결한다. freeze 단계가 이 문서의 SHA-256을 `config.json`에 기록하고, 모든 요청 단계가 시작할 때 이 문서와 소스 파일의 SHA-256을 다시 확인한다. "내가 정한 것"은 지시문에 없어서 실행 전에 내가 정한 것이다(8절).

## 1. 범위

- 조합: **ConvBench × LLaVA-NeXT-7B**, **ConvBench × LLaVA-1.5-7B**. 대화 577개 × 3턴. 실행 디렉터리 `results/final_ws_convbench_<UTC>`(두 모델을 차례로).
- 다시 재는 방법: **FullLoad, HyperInfer, Ours**. IMPRESS는 재지 않는다. ReComp는 SSD를 읽지 않으므로 기존 기록(`results/convbench_main_20261122T103401Z`, 2026-11-22 – 24)을 쓴다.
- 측정 보고다. 판정은 두지 않는다. 기존 코드·결과는 고치거나 덮어쓰지 않는다(새 파일만 더한다).

## 2. 최종 구성 (모든 방법 공통)

`docs/final_ws_mtgqa_l15_contract.md` 2절과 같다. store 형식(float16)은 그대로 두고, `gpu_copy="worker_stream"` + 변환은 전부 GPU다. arm 표는 MT-GQA 재측정의 표(`scripts/287`의 `arm_specs`)를 그대로 쓰고, 저장된 KV를 쓰는 모든 요청은 62절의 `Backend.dispatch`(`scripts/276`)를 그대로 거친다. `mmimpress/gpu_copy.py`는 62절의 파일을 수정 없이 쓴다. 방법 코드는 더하지 않는다.

| 방법 | 역할 이름 (이 실행) | arm (MT-GQA 재측정과 같음) |
|---|---|---|
| FullLoad | `fullload_ws` | `fullload_async_ws` |
| HyperInfer | `hyperinfer_ws_gpuconv` | `hyperinfer_async_ws_gpuconv` (prefetch한 K·V는 worker가 복사, 빠진 K·V와 probe key는 주 thread가 복사하고 기다림, 변환은 전부 GPU) |
| Ours | `ours_ws` | `<균등 25% Ours arm>_ws` (균등 25%, 원래 토큰 순서, packed store, layer별 비동기 읽기) |

## 3. 조건과 arm

- 그 밖의 실행 조건은 ConvBench의 최신 본실험(README 54절)과 같다. 요청 루프는 본실험의 `scripts/217`을 수정 없이 불러 쓴다: 공식 프롬프트와 요청 전 공식 토큰 id 확인, `max_new_tokens` 1024, greedy, T1은 모든 arm이 픽셀부터, store는 그 종류의 첫 arm이 자기 T1에서 만듦, 저장된 KV를 쓰는 요청 전 page cache drop(타이머 밖), T2–T3는 arm 자신의 생성 이력, 대화 단위 commit, 실패·재시작 규칙. harness는 균등 Ours 실행(`scripts/260`)이 쓴 균등 harness다.
- arm 순서: 대화마다 그 단계의 arm 목록을 대화의 index 순번만큼 회전한다(기존 규칙).
- 모델 순서: LLaVA-NeXT-7B, LLaVA-1.5-7B(기존 ConvBench 실행의 순서).

| 단계 | 범위 | arm |
|---|---|---|
| gate | 대화 4개 (index 72, 216, 360, 504) | 아래 16개 |
| 파일럿 | 대화 40개 (기존 파일럿 목록) | 아래 16개 |
| 본실험 | 대화 577개 | 최종 구성 3개를 대화마다 번갈아 한 실행으로 |

16개 arm은 MT-GQA 재측정과 같다: 최종 구성 3개, 참고 7개(같은 세션의 ReComp `recomp`; 기존 방식 `fullload`·`hyperinfer`·`ours`: main_thread 복사, host 변환; `fullload_gpuconv`·`hyperinfer_gpuconv`·`ours_gpuconv`: 주 thread 복사 + GPU 변환), gate용 6개(최종 구성의 두 번째 실행 `*_repeat`, 복사 전 NaN `*_nan`). 참고 arm은 파일럿에서 차이를 적는 데만 쓴다. 요청 수(모델당): gate 4 × 3 × 16 = 192, 파일럿 40 × 3 × 16 = 1,920, 본실험 577 × 3 × 3 = 5,193.

## 4. gate (대화 4개 → 파일럿 40개, 모델별)

두 단계 뒤에 각각 아래를 판정한다. 비교는 같은 대화·턴의 요청끼리 한다. **하나라도 FAIL이면 그 모델의 본실험을 시작하지 않고 보고한다.** 기준은 MT-GQA 재측정(`scripts/288`의 `gate_checks`)과 같은 코드이며 실행 뒤에 바꾸지 않는다.

| # | 기준 |
|---|---|
| (완료) | 그 단계의 모든 요청이 완료됐다(실패한 요청은 비교할 토큰이 없다) |
| 0 | 모든 arm이 자기 구성으로 돌았다(`docs/final_ws_mtgqa_l15_contract.md` 4절 gate 0) |
| 1 | 그 단계의 모든 arm(16개), T1–T3의 생성 토큰 id가 그 arm의 방법의 기존 본실험 기록과 같다. 기존 기록: ReComp·FullLoad = `results/convbench_main_20261122T103401Z`, HyperInfer = `results/convbench_hyperinfer_20261125T131424Z`, Ours = `results/convbench_uniform_20261130T040305Z` |
| 2 | 모든 followup 요청. FullLoad·Ours 계열 arm: 읽은 SSD 바이트 = 기존 기록. HyperInfer 계열 arm: 선택이 요구한 K·V 바이트(K·V 읽기 바이트 − prefetch했지만 쓰지 않은 바이트)와 probe 읽기(바이트, 호출 수) = 기존 기록 |
| 3 | NaN arm의 생성 토큰(HyperInfer는 layer별 선택도)이 최종 구성 arm과 모든 요청에서 같다. FullLoad·Ours: 요청 뒤 cache의 시각 토큰 행에 NaN·Inf가 없다. HyperInfer: 읽지 않은 행 guard가 깨끗하다 |
| 4 | 최종 구성의 두 번째 실행 arm이 첫 실행과 같다(FullLoad·Ours: 생성 토큰, 읽은 바이트, 종류별 읽기 호출 수. HyperInfer: 생성 토큰, layer별 선택, 선택에 필요한 K·V 바이트, probe 읽기) |
| 5 | 기존 테스트에 새 실패가 없다(두 환경, 기준 목록 `docs/final_ws_baseline_failures.json`). 실행당 한 번 돌린다 |

요청마다 그 요청이 arm의 복사·변환 구성으로 돌았는지 확인하고, 아니면 그 요청을 실패로 기록한다.

## 5. 본실험 단계의 처리

- **본실험은 토큰 불일치로 멈추지 않는다.** 요청마다 기존 본실험 기록과 생성 토큰을 비교해 불일치 수를 세고 보고한다(`gates/<model>/main_comparison.json`, 판정 아님).
- **품질은 이번 실행의 답으로 계산한다.** 판정(`scripts/292`): 대화·방법·단계(S1–S3)마다 이번 실행의 세 답으로 공식 프롬프트의 판정 입력을 만들고, 그 입력이 기존 판정의 입력과 같으면(= 답이 기존 기록과 같으면) 기존 판정을 쓴다. 다르면 `docs/convbench_baseline_alignment.md`의 설정(Llama-3.1-8B-Instruct, BF16, greedy, 공식 프롬프트와 pairwise 위치, 1차 상한 2048, 공식 추출, 공식 `Rating:` 보조 규칙, 미정 = 0승, 분모 577)으로 빈 cache에서 새로 판정한다. 기존 판정: ReComp·FullLoad·Ours는 각자의 기록, HyperInfer는 답이 1,731건 모두 같았던 IMPRESS의 판정(README 50절).
- 실패한 요청, 재시작, 불일치는 모두 건수와 함께 보고한다. 요청이 실패하면 `scripts/217`의 규칙대로 그 대화를 T1부터 한 번 더 돌리고, 다시 실패하면 실패를 기록한 채 commit한다.

## 6. 보고

- 모델별 표: ReComp(기존 기록, 실행일 표기), FullLoad, HyperInfer, Ours의 S1·S2·S3·Avg(이번 실행 값과 기존 값), followup TTFT 평균·p50·p95, 참고 열로 기존 TTFT, SSD MB/followup, 읽기 호출 수.
- 짝지은 차이와 비율(대화 단위 bootstrap 95% CI, 10,000회, seed 1234): 품질(Avg, S1–S3) Ours − HyperInfer, Ours − FullLoad, Ours − ReComp, HyperInfer − FullLoad, TTFT 비율 Ours/FullLoad, Ours/HyperInfer, Ours/ReComp, HyperInfer/FullLoad. 비율은 followup TTFT 평균의 비다.
- HyperInfer: fallback 비율, 평균 Jaccard, prefetch로 채운 비율, hook 시간.
- 파일럿: 참고 arm과의 차이(기존 방식, 주 thread 복사 + GPU 변환, 같은 세션의 ReComp). 파일럿의 답은 판정하지 않는다.
- 산출물: `results/<run>/report.md`, `arms.csv`, `paired.csv`, `report.json`.

## 7. 실행

- 드라이버 `scripts/run_final_ws_convbench.sh results/final_ws_convbench_<UTC>`: 스스로 분리되어 백그라운드에서 돌고, 같은 명령으로 이어서 돌릴 수 있다(대화 단위 재시작). GPU를 쓰는 다른 프로세스가 있으면 끝날 때까지 기다린 뒤 시작한다. 측정 중에는 GPU·SSD를 쓰는 다른 작업과 단위 테스트를 돌리지 않는다.
- 순서: freeze → 실행 전 예상 → 기존 테스트 → 모델마다 [gate 단계 → 판정 → 파일럿 → 판정 → admission → 본실험 → 기존 기록과의 비교(기록) → 판정 → 보고서].
- 모델을 시작하기 전에 예상 소요 시간과 장치 쓰기량을 `prerun.json`, `status.json`, `driver.log`에 적고 바로 진행한다. 실행 중 `status.json`의 `ssd_written_gb`에 누적 쓰기량(커널의 장치 전체 카운터)을 적는다. **쓰기를 줄이는 설계나 쓰기량 기반 자동 중단은 넣지 않는다.**

## 8. 내가 정한 것 (지시문에 없던 결정)

1. gate의 정의와 범위는 MT-GQA 재측정과 같다(`docs/final_ws_mtgqa_l15_contract.md` 8절 1–5번). 4대화 단계와 파일럿 모두 16 arm이다.
2. "답이 기존 기록과 같은 요청은 기존 판정을 쓴다"는 단계 판정 단위로 적용한다: 판정 입력(세 턴의 답이 들어가는 공식 프롬프트)이 기존 판정의 입력과 글자 그대로 같을 때만 기존 판정을 쓴다. 같은지는 `scripts/219`가 판정에 붙이는 key(종류·상한·메시지의 SHA-256)로 비교한다.
3. 새로 판정할 단계가 하나라도 있으면, 그 전에 판정기가 기존 판정을 재현하는지 한 번 확인해 기록한다(파일럿 앞 8개 대화의 기존 Ours 답, 두 모델; gate가 아니고 보고만 한다). 새로 판정할 단계가 없으면 판정 모델을 불러오지 않는다.
4. 한 모델의 gate가 FAIL이어도 다른 모델과 다른 조합은 진행한다. 기존 테스트(gate 5)가 FAIL이면 뒤 조합도 시작하지 않는다.
5. 파일럿의 답은 판정하지 않는다(gate 1이 PASS이면 기존 기록과 답이 같다).
6. Ours − ReComp, Ours/ReComp의 ReComp는 기존 기록이라 날짜가 다른 실행끼리의 비교다. 날짜 간 차이는 파일럿에서 ReComp와 기존 방식 arm을 같은 세션에 다시 재서 적는다.
7. 새 단위 테스트는 두지 않는다(방법 코드를 더하지 않았다). 새 실행기는 대화 1개 리허설(`results/final_ws_convbench_dev_*`, 측정 아님)로 확인한다.
