# LLaVA-NeXT-7B × MT-GQA: Ours를 균등 25%로 바꿔 다시 측정 — 실행 계약

작성 2026-11-30. 실행 전에 동결한다. 드라이버의 freeze 단계가 이 문서의 SHA256을 `config.json`에 기록하고, 이후 모든 단계가 시작할 때 다시 확인한다.

## 1. 배경과 목적

Ours에서 PyramidKV식 layer 배분을 뺀다. 지금까지 Ours는 layer마다 남기는 토큰 수가 달랐다(LLaVA-NeXT-7B: `PYR-beta-raw`). 새 Ours는 모든 layer에서 같은 수를 남긴다.

- 새 Ours: image-only VisionZip 중요도, **모든 layer k_l = ceil(0.25·N)**, 원래 토큰 순서로 저장(`row_order="original"`), packed store, 비동기 읽기.
- 바뀌는 것은 layer 배분 벡터 하나다. 중요도 계산, 저장 형식, 읽기 방식, 요청 함수는 기존 Ours와 같다.
- 균등 벡터는 기존 문서를 그대로 쓴다(새로 만들지 않는다): `results/layer_budget_kv25_20261105T125754Z/layer_budget_llava_U.json` (alloc_id `U`, 파일 SHA256 `d6ea0c408baf2a8f5b73181579e7c4b70d090c69c7c1a3e8f010104ac22196e3`).
- 새로 재는 방법은 Ours 하나다. ReComp, FullLoad, IMPRESS, HyperInfer는 기존 실행의 요청별 기록을 같은 이미지·대화·턴끼리 짝짓는다.
  - ReComp, FullLoad, IMPRESS, 기존 Ours(`PYR-beta-raw`): `runs/mt_gqa_main_v2_20261124T051939Z`
  - HyperInfer: `runs/mt_gqa_hyperinfer_v2_20261125T034057Z/llava_next`
- 보고서의 방법 이름은 ReComp, FullLoad, IMPRESS, HyperInfer, Ours다. 기존 Ours(`PYR-beta-raw`)는 비교표에 넣지 않고 부록의 참고 행으로만 적는다.
- 측정 보고다. GO/NO-GO 판정은 없다. gate는 실행이 올바른지 확인하는 것이며, TTFT와 품질은 gate가 아니다.

## 2. 환경과 코드

- 환경: 기존 본실험과 같은 `mllm_ft` (transformers 4.57.6). freeze가 기존 두 실행의 `config.json`과 대조한다.
- 모델·설정은 기존 본실험과 같다: `llava-hf/llava-v1.6-vicuna-7b-hf`, 같은 revision, NF4 양자화, BF16, eager attention, SSD의 KV는 FP16, greedy, 최대 16토큰, seed 1234, cold SSD(요청 전 page cache 비움), 생성 이력(method-local), TTFT 구간(프롬프트 조립·토큰화부터 첫 토큰까지).
- 기존 파일은 하나도 고치지 않는다. 기존 실행들이 동결한 소스 파일이 현재 파일과 다르면 freeze가 멈춘다.
- 실행기 `scripts/252`는 기존 실행기를 불러 쓴다: `scripts/228`의 Backend(= `scripts/225`) → 하네스 ``scripts/222`(원본 LLaVA 토큰열, `tokenization="official"`) → `scripts/209``. 이미지 단위 수명주기(store 생성 → 서빙 → 감사 → 커밋 → store 삭제), 픽셀 요청, store 쓰기, 활성화, 저장 요청 함수는 하네스의 것이다.
- `scripts/ours_uniform_common.py`의 `apply`가 이 프로세스 안에서만 하네스의 Ours 벡터 상수를 균등 문서로 바꾸고 Ours arm 세 개를 등록한다. 기존 `PYR-beta-raw` arm은 표에 남지만 실행하지 않는다.
- 토큰화: `tokenization="official"`(`<image>` 뒤 공백 하나). 요청마다 실제로 쓴 토큰 ID를 원본 LLaVA 토큰 ID와 비교하고 다르면 멈춘다(하네스의 검사).

## 3. 데이터와 단계

- 데이터: MT-GQA 398 images / 4,061 dialogues × 3턴. 프롬프트, 채점(strict normalized EM), 대화 순서는 기존 본실험과 같다.
- 매 대화 T1은 모든 arm이 픽셀부터 계산한다. T2–T3는 자기 방법의 생성 이력을 쓰고 store를 cold SSD에서 읽는다.
- arm:

| 표의 이름 | method id | 쓰임 |
|---|---|---|
| FullLoad | `fullload_async` | gate·dev에서만. gate 2의 FullLoad store, 파일럿의 같은 세션 FullLoad |
| Ours, 동기 읽기 | `ours_origorder_kv25_U_packed` | gate 4 |
| Ours | `ours_origorder_kv25_U_packed_async` | 본실험 arm |
| Ours, 두 번째 실행 | `ours_origorder_kv25_U_packed_async_repeat` | gate 4 |

- 단계: gate(4장, 49 dialogues, 4 arm = 588요청) → dev(DEV 40장, 378 dialogues, 4 arm = 4,536요청, 파일럿) → main(398장, Ours 하나 = 12,183요청).
- 대화마다 arm 순서는 대화 순번에 따라 돌린다(기존과 같은 규칙).
- 질문 무관 확인 단계(GPU): gate·dev의 이미지마다 그 이미지의 서로 다른 질문 3개로 T1을 새로 실행해 Ours store를 3개 만들고 비교한 뒤 지운다.

## 4. 보고

- 품질(EM, T2–T3), TTFT 평균·p50·p95(T2–T3), SSD MB/followup, 읽기 호출 수/followup.
- 짝지은 차이(이미지 단위 bootstrap 10,000회, seed 1234, 95% CI): Ours − HyperInfer, Ours − IMPRESS, Ours − FullLoad, Ours − ReComp, 참고로 Ours − 기존 Ours(`PYR-beta-raw`). EM 차이(pp)와 TTFT 비율(평균의 비)을 같이 적는다.
- 기존 기록은 다른 날짜에 잰 것이다. 보고서에 날짜를 적고, 파일럿(dev)에서 FullLoad를 같은 세션에서 다시 재서 기존 FullLoad 기록과의 TTFT 비율(날짜 간 변동)을 적는다.
- 본실험은 Ours 한 arm만 돌고, 기존 본실험은 4 arm을 돌렸다는 점도 적는다.
- 산출물: `results/<run>/report.md`, `arms.csv`, `paired.csv`.

## 5. 저장 공간과 쓰기량

- 이미지 하나씩 처리하고 커밋 뒤 store를 지운다. 지우는 범위는 `runs/<run>/llava_next/scratch`뿐이다.
- freeze가 예상 쓰기량과 소요 시간을 `results/<run>/prerun.json`에 적는다. 실행 중 누적 쓰기량(장치 전체 커널 카운터)은 `status.json`에 적는다. 쓰기량에 따른 자동 중단은 없다.

## 6. gate

4장(gate 단계) → DEV 40장(dev 단계) 순서로 판정한다. 모든 항목은 해당 단계의 모든 요청·이미지에 대해 예외 없이 성립해야 한다. 하나라도 FAIL이면 main을 시작하지 않고 멈춰서 보고한다. 기준은 실행 중에 바꾸지 않는다.

| # | 항목 | 기준 |
|---|---|---|
| 1 | layer 배분과 총 예산 | 이미지마다 store metadata의 k_l이 32개 layer 모두 ceil(0.25·N)이고 합이 32·ceil(0.25·N)이다. Ours의 모든 T2–T3 요청에서 SSD 읽기 바이트가 같은 대화·턴의 기존 Ours(`PYR-beta-raw`) 기록과 같다. |
| 2 | 저장된 값 | 이미지마다 Ours store의 모든 K 행·V 행과 separator 행이 같은 이미지의 FullLoad(raster) store에서 같은 토큰의 행과 비트 단위로 같다. 두 store 모두 요청이 끝난 뒤 디스크에서 다시 읽어 비교한다. |
| 3 | 질문 무관 | 이미지마다 서로 다른 질문 3개로 만든 Ours store의 layer별 인덱스 표, 행 수, byte table, 파일 구성, metadata(캡처 요청 기록과 payload digest 제외)가 서로 같고, 단계가 커밋한 store의 배치와도 같다. K/V payload 바이트는 판정하지 않고 기록만 한다(T1이 캡처하는 K/V는 프롬프트 토큰 길이에 따라 달라질 수 있다. 2026-11-20 결정과 같다). |
| 4 | 동기 = 비동기, 반복 | Ours 동기 arm과 비동기 arm의 생성 토큰(T1–T3)과 읽은 바이트가 모든 요청에서 같다. Ours를 두 번 실행하면 생성 토큰, 읽은 바이트, 읽기 호출 수가 모든 요청에서 같다. |
| 5 | T1 생성 토큰 | 모든 대화에서 이 실행의 모든 arm의 T1 생성 토큰이 기존 실행의 ReComp, FullLoad, IMPRESS, Ours(`PYR-beta-raw`), HyperInfer의 T1 기록과 같다. |
| 6 | 테스트 | 두 환경(transformers 4.57.6, 5.13.1)에서 전체 테스트를 돌려, 이 작업 전(2026-11-29, 새 파일이 없던 상태)에 이미 실패하던 테스트 외에 새 실패가 없다. 새 테스트 `tests/test_ours_uniform.py`가 통과한다. |

이미지별 감사(요청 집합, 프롬프트·이력, 채점 재계산, 읽기 회계, store 출처, 공식 토큰 ID 일치)는 매 이미지 커밋 전에 한다. 감사 실패는 그 단계를 중단시킨다.

main이 끝난 뒤(posthoc, 판정 아님): gate 1과 gate 5를 398장 전체에 대해 다시 세고, 이 실행 밖의 `results/`, `runs/`, `kvstore*` 파일이 바뀌지 않았는지 기록한다.

## 7. 중단과 재개

- 드라이버 `scripts/run_ours_uniform_mtgqa.sh runs/<run>`은 새 세션(setsid + nohup)에서 돌아 터미널이 끊겨도 계속된다. 같은 명령이 중단된 실행을 이어 간다.
- 커밋된 이미지는 건너뛴다. 중단된 이미지 안에서는 끝난 대화를 유지하고 중단된 대화를 T1부터 다시 한다(하네스의 규칙).
- 진행: `cat results/<run>/status.json`. 정지: `kill -TERM -- -$(cat results/<run>/driver.pid)`.
