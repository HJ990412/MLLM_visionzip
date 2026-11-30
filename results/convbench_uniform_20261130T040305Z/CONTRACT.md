# ConvBench × {LLaVA-NeXT, LLaVA-1.5}: Ours를 균등 25%로 바꿔 다시 측정 — 실행 계약

작성 2026-11-30 (실행 전 동결). 이 문서의 SHA256은 `results/convbench_uniform_<UTC>/config.json`에 기록되며, 드라이버의 모든 단계가 시작할 때 다시 확인한다.

측정 보고이며 GO/NO-GO 판정은 두지 않는다. gate는 실행이 올바른지 확인하는 것이고, TTFT와 품질은 gate가 아니다. 보고서에서 방법은 ReComp, FullLoad, IMPRESS, HyperInfer, Ours로만 부른다.

## 1. 배경과 목적

Ours에서 PyramidKV식 layer 배분을 뺀다. 지금까지 Ours는 layer마다 남기는 토큰 수가 달랐다(LLaVA-NeXT `PYR-beta-raw`, LLaVA-1.5 `PYR-b20`). 새 Ours는 모든 layer에서 같은 수를 남긴다.

- 새 Ours: image-only VisionZip 중요도, **모든 layer k_l = ceil(0.25·N)**, 원래 토큰 순서로 저장(`row_order="original"`), packed store, 비동기 읽기.
- 바뀌는 것은 layer 배분 벡터 하나다. 중요도 계산, 저장 형식, 읽기 방식, 요청 함수는 기존 Ours와 같다.
- 균등 벡터는 기존 문서를 그대로 쓴다(새로 만들지 않는다).
  - LLaVA-NeXT: `results/layer_budget_kv25_20261105T125754Z/layer_budget_llava_U.json` (alloc_id `U`, 파일 SHA256 `d6ea0c408baf2a8f5b73181579e7c4b70d090c69c7c1a3e8f010104ac22196e3`)
  - LLaVA-1.5: `results/llava15_mt_gqa_20261112T062708Z/layer_budget_llava15_U25.json` (alloc_id `U25`, 파일 SHA256 `1fc2f0bedbe2f55df4339e1ed367f79babd799a52728e54579d695cf59cc5b35`)
- 새로 재는 방법은 Ours 하나다(두 모델). 새로 판정하는 것도 Ours의 답뿐이다.
- ReComp, FullLoad, IMPRESS는 기존 ConvBench 본실험(`results/convbench_main_20261122T103401Z`, 2026-11-22–24)의 요청별 기록과 판정을, HyperInfer는 `results/convbench_hyperinfer_20261125T131424Z`(2026-11-25)의 기록을 같은 대화·같은 턴끼리 짝짓는다. HyperInfer의 품질은 그 실행의 결정대로다(생성 토큰이 IMPRESS 기록과 1,731 / 1,731 같아 IMPRESS의 판정을 그대로 쓴다).
- 기존 Ours(`PYR-beta-raw`, `PYR-b20`)는 비교표에 넣지 않고 부록의 참고 행으로만 적는다.

## 2. 설정

### 2.1 ConvBench 설정 (기존 본실험과 같다)

`docs/convbench_main_contract.md` 2절과 `docs/convbench_baseline_alignment.md`의 값 그대로다: 두 모델의 checkpoint와 revision, NF4 4-bit + BF16 계산 + eager attention, SSD의 KV는 FP16, greedy, `max_new_tokens = 1024`(문맥 길이에 따른 조정 없음), `llava_v1` 템플릿, 원본 LLaVA와 같은 토큰열(요청마다 요청 전에 검사), 같은 방법이 생성한 A1·A2를 이력으로 쓰는 것, cold SSD(요청 전 page cache 비움), TTFT 구간.

실행기는 기존 본실험의 실행기 `scripts/217_eval_convbench_main.py`를 그대로 불러 쓴다(`scripts/260`). 대화 하나의 흐름, 요청 전 토큰 검사, T1을 픽셀부터 계산하는 것, 타이머 구간, store를 대화가 확정된 뒤에 지우는 것, 실패 처리, 이어서 실행하는 규칙이 모두 그 코드다. arm 표와 단계 표만 이 실행의 것으로 바꾼다(`scripts/convbench_uniform_common.py`가 `convbench_main_common`의 사본을 만들어 쓴다. 원래 모듈은 건드리지 않는다).

### 2.2 Ours의 벡터 교체

- 두 모델의 하네스(`scripts/209`, `scripts/206`)는 Ours 벡터를 모듈 상수로 갖는다. `scripts/ours_uniform_common.py`의 `apply`가 하네스 모듈의 **새 사본**에서만 그 상수를 균등 문서로 바꾸고 Ours arm 세 개(동기, 비동기, 두 번째 실행)를 등록한다. 기존 실행기가 쓰는 하네스 사본과 기존 파일은 바뀌지 않는다.
- 요청·캡처·store 쓰기·활성화 함수는 하네스의 것을 그대로 부른다. 기존 `PYR` arm은 하네스의 표에 남지만 실행하지 않는다.
- 총 예산은 같다: 두 벡터 모두 이미지당 32·ceil(0.25·N)행이다. 그래서 Ours가 SSD에서 읽는 바이트는 기존 Ours와 같아야 한다(gate 1).

### 2.3 고정 확인 (freeze)

기존 본실험과 HyperInfer 실행이 동결한 소스 파일이 모두 그대로인지, 실행 환경(`mllm_ft`: transformers 4.57.6)이 두 실행과 같은지, FullLoad arm 정의·서버 인자·읽기 방식이 기존 본실험의 `config.json`과 같은지, 새 Ours arm이 기존 Ours arm과 store 종류(벡터) 말고는 같은지 assert한다. 하나라도 다르면 측정을 시작하지 않는다. 기존 파일은 하나도 고치지 않는다.

## 3. arm과 단계

| 표의 이름 | role | 쓰임 |
|---|---|---|
| FullLoad | `fullload` | gate·파일럿에서만. gate 2의 FullLoad store, 파일럿의 같은 세션 FullLoad |
| Ours, 동기 읽기 | `ours_sync` | gate 4 |
| Ours | `ours` | 본실험 arm |
| Ours, 두 번째 실행 | `ours_repeat` | gate 4 |

단계 (모델마다, LLaVA-NeXT를 끝낸 뒤 LLaVA-1.5):

| 단계 | 대화 | arm | 요청 수 |
|---|---|---|---|
| `gate` | 4 (index 순번 72, 216, 360, 504) | 4 | 48 |
| `pilot` | 40 (순번 7 + 14i, i = 0…39) | 4 | 480 |
| `overflow` | 2 (파일럿에 4096 토큰을 넘는 Ours 입력이 없을 때만) | Ours | 6 |
| `main` | 577 전부 | Ours | 1,731 |

- 4대화와 파일럿의 대화는 기존 본실험의 gate·파일럿과 같은 대화다. 본실험은 577대화 전부를 새로 돌리며, 4대화·파일럿의 결과는 본실험 표에 쓰지 않는다.
- 대화의 arm 순서 = 단계의 arm 목록을 (index 순번 mod arm 수)만큼 회전(기존 본실험과 같은 규칙).
- 대화 하나의 흐름: 모든 arm이 T1을 픽셀부터 계산 → store를 쓰는 arm이 자기 T1의 KV로 store를 씀 → T2, T3(자기 생성 이력, 요청 전 page cache drop) → store 검사 기록(gate 1·2의 증거) → 대화 확정 → 그 대화의 store 삭제.
- 질문 무관 확인 단계(GPU): gate·파일럿의 대화마다 그 대화의 질문 3개(Q1, Q2, Q3)를 각각 첫 턴 질문으로 넣은 T1을 새로 실행해 Ours store를 3개 만들고 비교한 뒤 지운다. 이 단계의 생성 상한은 16토큰이다(store는 T1 프롬프트의 prefill에서 캡처되므로 답 길이와 무관하다).
- 실패 처리(기존 본실험과 같다): 요청이 예외로 끝나면 그 대화를 모든 arm에서 T1부터 한 번 더 실행하고, 다시 실패하면 실패를 기록한 채 확정한다. 분모는 577로 고정한다. 실패한 대화가 연속 5개 또는 누적 40개를 넘으면 그 단계를 멈춘다.

## 4. 판정

- 판정기는 기존 본실험과 같다(`docs/convbench_baseline_alignment.md`, `scripts/219`·`214`의 함수): Llama-3.1-8B-Instruct, BF16, greedy, 공식 프롬프트와 pairwise 위치, 1차 상한 2048, 공식 2차 추출, 공식 `Rating:` fallback, 미해결 = 0승, 분모 577, view `capN`.
- 본실험이 끝난 모델마다 Ours의 답 577 × 3 stage를 판정한다(`scripts/262`). 이 실행의 빈 cache만 쓰고 기존 cache는 읽지 않는다.
- 다른 방법의 판정은 기존 실행의 기록을 그대로 읽는다.

## 5. 보고

- 품질: ConvBench 승률 S1, S2, S3, Avg(%, 분모 577). TTFT 평균·p50·p95(T2–T3), SSD MB/followup, 읽기 호출 수/followup.
- 짝지은 차이(대화 단위 bootstrap 10,000회, seed 1234, 95% CI): Ours − HyperInfer, Ours − IMPRESS, Ours − FullLoad, Ours − ReComp, 참고로 Ours − 기존 Ours. 품질 차이(pp)와 TTFT 비율(평균의 비)을 같이 적는다.
- 기존 기록은 다른 날짜에 잰 것이다. 보고서에 날짜를 적고, 파일럿에서 FullLoad를 같은 세션에서 다시 재서 기존 FullLoad 기록과의 TTFT 비율(날짜 간 변동)을 적는다. 본실험은 Ours 한 arm만 돌고 기존 본실험은 4 arm을 돌렸다는 점도 적는다.
- 산출물: `results/<run>/report.md`, `arms.csv`, `paired.csv`, `summary.json`.

## 6. gate

모델마다 4대화(gate 단계) → 파일럿 40대화 순서로 판정한다. 모든 항목은 해당 단계의 모든 요청·대화에 대해 예외 없이 성립해야 한다. 하나라도 FAIL이면 그 모델의 main을 시작하지 않고, 더 측정하지 않고(다른 모델도 시작하지 않는다) 멈춰서 보고한다. 기준은 실행 중에 바꾸지 않는다. gate 결과 파일은 한 번만 쓰고 다시 판정하지 않는다.

| # | 항목 | 기준 |
|---|---|---|
| 1 | layer 배분과 총 예산 | 대화마다 store metadata의 k_l이 32개 layer 모두 ceil(0.25·N)이고 합이 32·ceil(0.25·N)이다. Ours의 모든 T2–T3 요청에서 SSD 읽기 바이트가 기존 본실험의 같은 대화·턴 Ours 기록과 같다. |
| 2 | 저장된 값 | 대화마다 Ours store의 모든 K 행·V 행(LLaVA-NeXT는 separator 행도)이 같은 대화의 FullLoad(raster) store에서 같은 토큰의 행과 비트 단위로 같다. 두 store 모두 요청이 끝난 뒤 디스크에서 다시 읽어 비교한다. |
| 3 | 질문 무관 | 대화마다 서로 다른 질문 3개로 만든 Ours store의 layer별 인덱스 표, 행 수, byte table, 파일 구성, metadata(캡처 요청 기록과 payload digest 제외)가 서로 같고, 단계가 확정한 store의 배치와도 같다. K/V payload 바이트는 판정하지 않고 기록만 한다(T1이 캡처하는 K/V는 프롬프트 토큰 길이에 따라 달라질 수 있다. 2026-11-20 결정과 같다). |
| 4 | 동기 = 비동기, 반복 | Ours 동기 arm과 비동기 arm의 생성 토큰(T1–T3)과 읽은 바이트가 모든 요청에서 같다. Ours를 두 번 실행하면 생성 토큰, 읽은 바이트, 읽기 호출 수가 모든 요청에서 같다. 실패한 요청은 불일치로 센다. |
| 5 | T1 생성 토큰 | 모든 대화에서 이 실행의 모든 arm의 T1 생성 토큰이 기존 실행의 ReComp, FullLoad, IMPRESS, Ours(기존 본실험), HyperInfer의 T1 기록과 같다. |
| 6 | 테스트 | 두 환경(transformers 4.57.6, 5.13.1)에서 전체 테스트를 돌려, 이 작업 전(2026-11-29)에 이미 실패하던 테스트 외에 새 실패가 없다. 새 테스트 `tests/test_convbench_uniform.py`가 통과한다. |
| 7 | 판정기 재현 | 파일럿 목록의 앞 8대화에 대해, 기존 본실험이 기록한 Ours 답을 빈 cache로 다시 판정한다. 모든 stage에서 승자, parse 단계, 판정 글, 추출 글이 기존 기록과 글자까지 같다(모델당 24건). |

gate·파일럿 단계에서는 실패한 요청이 하나라도 있으면 FAIL이다. 4096 토큰을 넘는 입력에 대한 확인(`overflow`)은 기록만 하고 admission 조건이 아니다.

main이 끝난 뒤(posthoc, 판정 아님): gate 1과 gate 5를 577대화 전체에 대해 다시 세고, 이 실행 밖의 `results/`, `runs/`, `kvstore*` 파일이 바뀌지 않았는지 기록한다.

## 7. 저장 공간과 쓰기량

- 대화 하나씩 처리하고 확정 뒤 store를 지운다. 지우는 범위는 `results/<run>/scratch`뿐이다.
- 사전 점검 단계가 예상 쓰기량과 소요 시간을 `results/<run>/prerun.json`에 적는다(기존 본실험이 같은 대화에서 기록한 store 쓰기량과 요청 시간으로 계산). 실행 중 누적 쓰기량(장치 전체 커널 카운터)은 `status.json`에 적는다. 쓰기량에 따른 자동 중단은 없다.
- 여유 공간이 대화 하나의 store 묶음 상한의 20배보다 작으면 시작하지 않는다(대화마다 다시 확인).

## 8. 중단과 재개

- 드라이버 `scripts/run_convbench_uniform.sh results/<run>`은 직접 실행하면 새 세션(setsid + nohup)에서 돌아 터미널이 끊겨도 계속된다. `scripts/run_ours_uniform_chain.sh`가 부르면 그 체인(이미 분리되어 있다) 안에서 돈다. 같은 명령이 중단된 실행을 이어 간다.
- 확정된 대화는 건너뛴다. 중단된 대화는 모든 arm에서 T1부터 다시 하고, 부분 기록은 `discarded/`로 옮기고 store를 지운다(기존 실행기의 규칙).
- 종료 코드: 0 = 두 모델의 모든 단계 종료, 2 = gate 실패(본실험 미시작), 1 = 실행 오류(같은 명령으로 이어서 실행).
- 진행: `cat results/<run>/status.json`. 정지: `kill -TERM $(cat results/<run>/driver.pid)`.
