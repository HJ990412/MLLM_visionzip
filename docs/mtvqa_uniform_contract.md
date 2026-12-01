# MT-VQA 25k × {LLaVA-1.5, LLaVA-NeXT}: Ours를 균등 25%로 바꾼 본실험 — 실행 계약

작성 2026-11-30. 실행 전에 동결한다. 드라이버의 freeze 단계가 이 문서의 SHA256을 `config.json`에 기록하고, 이후 모든 단계가 시작할 때 다시 확인한다.

## 1. 배경과 목적

Ours에서 PyramidKV식 layer 배분(LLaVA-NeXT `PYR-beta-raw`, LLaVA-1.5 `PYR-b20`)을 뺀다. 새 Ours는 image-only VisionZip 중요도, **모든 layer k_l = ceil(0.25·N)**, 원래 토큰 순서 저장(`row_order="original"`), packed store, 비동기 읽기다. 바뀌는 것은 layer 배분 벡터 하나다.

- 2026-11-28에 시작한 MT-VQA 실행(`runs/mtvqa_main_v2_20261128T191655Z`, Ours = PYR)은 2026-11-29에 중단했다(LLaVA-1.5 22,342 / 25,000장, LLaVA-NeXT 미시작. `STATUS_STOPPED.json`). 그 실행의 기록은 표에 쓰지 않는다. HyperInfer 행도 다시 쓰지 않고 이 실행에서 처음부터 잰다.
- 균등 벡터는 기존 문서를 그대로 쓴다: LLaVA-NeXT `results/layer_budget_kv25_20261105T125754Z/layer_budget_llava_U.json`, LLaVA-1.5 `results/llava15_mt_gqa_20261112T062708Z/layer_budget_llava15_U25.json`.
- 측정 보고다. GO/NO-GO 판정은 없다. 보고서의 방법 이름은 ReComp, FullLoad, IMPRESS, HyperInfer, Ours다.

## 2. 모델별 구성

두 모델을 한 실행 디렉터리에서 차례로 돌린다(LLaVA-1.5 먼저). 모델마다 gate → dev(파일럿) → admission → main이 따로 진행된다.

| 모델 | main에서 새로 재는 arm | 기존 기록과 짝짓는 방법 |
|---|---|---|
| LLaVA-1.5-7B | HyperInfer, Ours | ReComp, FullLoad, IMPRESS: `runs/llava15_mtvqa_impress_code_20261118T053221Z` (2026-11-18 실행, README 42절) |
| LLaVA-NeXT-7B | ReComp, FullLoad, HyperInfer, Ours | 없음. 네 방법을 이 실행에서 같이 잰다. IMPRESS는 main에서 뺀다 |

- IMPRESS는 두 모델 모두 gate·dev 단계에서만 같은 세션으로 돌린다(HyperInfer gate의 기준).
- HyperInfer는 README 49절의 구현이다(`mmimpress/hyperinfer_v2.py`, `scripts/228`의 요청 함수. 계산이 끝나면 prefetch를 멈춤).

### LLaVA-NeXT의 토큰화

- 기존 MT-VQA 실행기 `scripts/209`(2026-11-21 실행)는 프롬프트를 그대로 fast tokenizer에 넣는다. 이 경로는 `<image>` 직후 `▁` 한 토큰이 빠진다(README 46절 0단계). 2026-10 v3 기록과 11/14 PYR 실행도 이 토큰열이다. 이 경로는 고치지 않고 그대로 둔다(legacy).
- 이 실행은 `scripts/249`의 경로를 쓴다. LLaVA-NeXT 요청은 `scripts/222` 하네스(`mmimpress/mt_gqa_tokens.py`, `tokenization="official"`)를 거친다. 요청마다 실제로 쓴 토큰 ID를 원본 LLaVA 토큰 ID와 비교하고 다르면 그 이미지에서 멈춘다.
- gate(tokens 단계): 25,000개 대화의 T1 프롬프트가 모두 원본 LLaVA 토큰 ID와 같다. T2–T3는 이력이 실행 중에 생기므로, v3 ReComp 답을 이력으로 넣은 프롬프트로 미리 세어 기록하고(판정 아님) 실제 요청은 하네스가 하나씩 확인한다.
- 10월 v3 기록(ReComp, FullLoad)은 legacy 토큰열이라 짝지을 수 없다. 그래서 LLaVA-NeXT는 ReComp, FullLoad, HyperInfer, Ours를 한 실행에서 잰다.

## 3. 데이터와 실행 조건

- 데이터: MT-VQA-v2-reconstructed-25k. 이미지당 대화 1개 × 3턴, 25,000 images. 채점은 공식 ten-answer VQA score(`mmimpress.mtvqa25k`).
- T1은 모든 방법이 픽셀부터 계산한다. T2–T3는 자기 방법의 생성 이력을 쓰고 store를 cold SSD에서 읽는다(요청 전 page cache 비움). ReComp는 매 턴 픽셀부터 계산한다.
- 모델 revision, NF4, BF16, eager attention, SSD의 KV FP16, greedy, 최대 16토큰, seed 1234, TTFT 구간은 기존 실행(`scripts/249` = `scripts/222`·`206`·`228`)과 같다. 환경은 `mllm_ft`(transformers 4.57.6).
- 기존 파일은 하나도 고치지 않는다. `scripts/249`를 비공개 모듈로 불러 쓰고, `scripts/mtvqa_uniform_common.py`가 그 사본의 표(Ours arm, 단계별 arm, 벡터 문서, 실행 이름)만 바꾼다. Ours 벡터 교체는 `scripts/ours_uniform_common.py`의 `apply`다.
- arm (gate·dev):

| 표의 이름 | method id | 쓰임 |
|---|---|---|
| ReComp | `recompute` | LLaVA-NeXT만 |
| FullLoad | `fullload_async` | gate U2의 FullLoad store, 파일럿 |
| IMPRESS | `impress_official_async` | HyperInfer gate의 기준 (gate·dev에서만) |
| Ours, 동기 읽기 | `ours_origorder_kv25_U_packed` / `llava15_kv_U25_origorder_packed` | gate U4 |
| Ours | 위 이름 + `_async` | 본실험 arm |
| Ours, 두 번째 실행 | 위 이름 + `_async_repeat` | gate U4 |
| HyperInfer | `hyperinfer_async` | 본실험 arm |
| HyperInfer 검사용 | `hyperinfer_off`, `hyperinfer_async_repeat`, `hyperinfer_async_nan` | gate H2–H4 |

- 요청 수: LLaVA-1.5 gate 108, dev 1,080, main 150,000. LLaVA-NeXT gate 120, dev 1,200, main 300,000.
- gate 이미지 4장과 dev 이미지 40장은 v3 실행의 smoke / pilot40 이미지다(2026-11-18 실행의 파일럿 이미지와 같다).

## 4. 보고

- 품질(공식 VQA score, T2–T3. 소문자로 바꾼 보조 점수도 같이 적는다), TTFT 평균·p50·p95, SSD MB/followup, 읽기 호출 수.
- 짝지은 차이(이미지 단위 bootstrap 10,000회, seed 1234, 95% CI): Ours − HyperInfer, Ours − IMPRESS, Ours − FullLoad, Ours − ReComp. TTFT 비율도 같이 적는다.
  - LLaVA-1.5의 ReComp, FullLoad, IMPRESS는 2026-11-18 기록이므로 날짜가 다른 실행끼리의 비교라고 적는다. 파일럿(dev)에서 FullLoad와 IMPRESS를 같은 세션에서 다시 잰 값과 그 기록의 TTFT 비율(날짜 간 변동)을 적는다.
  - LLaVA-NeXT의 IMPRESS는 main에 없다. Ours − IMPRESS는 dev 40장의 같은 세션 값으로만 적는다.
- 참고(부록): 기존 Ours(PYR) 기록과의 차이. LLaVA-1.5는 2026-11-18 실행의 Ours(`PYR-b20`, 재배열 저장), LLaVA-NeXT는 2026-11-14 실행의 Ours(`PYR-beta-raw`, legacy 토큰열)다. 비교표에는 넣지 않는다.
- 산출물: `results/<run>/report.md`, `arms.csv`, `paired.csv`. 모델 하나의 main이 끝날 때마다 보고서를 다시 쓴다.

## 5. 소요 시간과 쓰기량

- freeze가 예상 요청 수, 예상 소요 시간, 예상 장치 쓰기량(arm별 이미지당 store 크기 × 이미지 수)을 `results/<run>/prerun.json`에 적는다. 본실험 전에 그 값을 보고한다.
- 실행 중 누적 쓰기량(장치 전체 커널 카운터, 드라이버 시작 이후)을 `status.json`에 적는다.
- SSD 쓰기를 줄이는 설계는 넣지 않는다. 쓰기량에 따른 자동 중단도 없다. 이미지 하나씩 처리하고 커밋 뒤 store를 지운다(지우는 범위는 `runs/<run>/<model>/scratch`뿐).

## 6. gate

모델마다 4장(gate 단계) → 40장(dev 단계) 순서로 판정한다. 모든 항목은 해당 단계의 모든 요청·이미지에 대해 예외 없이 성립해야 한다. 하나라도 FAIL이면 그 뒤의 측정을 시작하지 않고 멈춰서 보고한다. 기준은 실행 중에 바꾸지 않는다.

| # | 항목 | 기준 |
|---|---|---|
| 공통 | 테스트 | 두 환경에서 전체 테스트를 돌려, 이 작업 전(2026-11-29)에 이미 실패하던 테스트 외에 새 실패가 없다. 새 테스트 `tests/test_ours_uniform.py`, `tests/test_mtvqa_uniform.py`가 통과한다. |
| 공통 | tokens (LLaVA-NeXT) | 2절. T1 프롬프트 25,000개가 원본 LLaVA 토큰 ID와 모두 같다. |
| U1 | layer 배분과 총 예산 | 이미지마다 store metadata의 k_l이 32개 layer 모두 ceil(0.25·N)이고 합이 32·ceil(0.25·N)이다. Ours의 모든 T2–T3 요청에서 SSD 읽기 바이트가 같은 대화·턴의 기존 Ours(PYR) 기록과 같다(LLaVA-1.5: 2026-11-18 실행, LLaVA-NeXT: 2026-11-14 실행). |
| U2 | 저장된 값 | 이미지마다 Ours store의 모든 K 행·V 행(LLaVA-NeXT는 separator 행 포함)이 같은 이미지의 FullLoad(raster) store에서 같은 토큰의 행과 비트 단위로 같다. |
| U3 | 질문 무관 | 이미지마다 그 이미지의 세 질문으로 각각 T1을 실행해 만든 Ours store 3개의 layer별 인덱스 표, 행 수, byte table, 파일 구성, metadata(캡처 요청 기록과 payload digest 제외)가 서로 같고, 단계가 커밋한 store의 배치와도 같다. K/V payload 바이트는 판정하지 않고 기록한다(2026-11-20 결정과 같다). |
| U4 | 동기 = 비동기, 반복 | Ours 동기 arm과 비동기 arm의 생성 토큰(T1–T3)과 읽은 바이트가 같다. Ours를 두 번 실행하면 생성 토큰, 읽은 바이트, 읽기 호출 수가 같다. |
| U5 | T1 생성 토큰 | 모든 대화에서 이 단계의 모든 arm의 T1 생성 토큰이 서로 같다. LLaVA-1.5는 여기에 더해 2026-11-18 기록의 ReComp, FullLoad, IMPRESS, Ours의 T1 토큰과도 같다. LLaVA-NeXT는 같은 토큰열의 기존 기록이 없으므로 세션 안의 arm끼리만 판정하고, ReComp T1이 v3 기록(legacy 토큰열)과 같은 대화 수는 기록만 한다. |
| H1 | HyperInfer 출력 | 생성 토큰(T1–T3)과 layer별 사용 집합(T2–T3)이 같은 세션의 IMPRESS와 같다. |
| H2 | prefetch 끔 ≡ IMPRESS | prefetch를 끈 arm의 생성 토큰, 읽은 바이트(전체·probe·K·V), 읽기 호출 수가 IMPRESS와 같다. |
| H3 | 읽지 않은 KV를 쓰지 않음 | 읽지 않은 행을 NaN으로 채운 arm에서 사용 행에 NaN이 없고 출력이 같다(49절과 같은 검사). |
| H4 | HyperInfer 반복 | 두 번 실행한 생성 토큰이 같다. |
| H5 | 멈춤 확인 | layer 계산이 끝난 뒤 시작된 prefetch 읽기가 0건이다. |
| H6 | 기존 IMPRESS 기록 (LLaVA-1.5) | HyperInfer의 생성 토큰(T1–T3)이 2026-11-18 실행의 IMPRESS 기록과 같다. |

이미지별 감사(요청 집합, 프롬프트·이력, VQA score 재계산, 읽기 회계, store 출처, Ours 요청의 벡터와 layer별 행 수, LLaVA-NeXT의 공식 토큰 ID 일치)는 매 이미지 커밋 전에 한다. 감사 실패는 그 단계를 중단시킨다.

admission: 테스트, (LLaVA-NeXT는 tokens,) gate 단계와 dev 단계의 판정이 모두 PASS일 때만 그 모델의 main을 시작한다.

main이 끝난 뒤(posthoc, 판정 아님): main의 모든 이미지에서 k_l이 균등인지 다시 세고, 이 실행 밖의 `results/`, `runs/`, `kvstore*` 파일이 바뀌지 않았는지 기록한다.

## 7. 중단과 재개

- 드라이버 `scripts/run_mtvqa_uniform.sh runs/<run>`. 터미널이 끊겨도 계속된다(직접 실행하면 setsid + nohup, 체인 `scripts/run_ours_uniform_chain.sh`에서 실행하면 체인이 분리돼 있다). 같은 명령이 중단된 실행을 이어 간다.
- 커밋된 이미지는 건너뛴다. 중단된 이미지는 T1부터 다시 한다.
- 진행: `cat results/<run>/status.json`. 이미지 경계에서 정지: `touch runs/<run>/<llava15|llava_next>/STOP_REQUESTED`.
