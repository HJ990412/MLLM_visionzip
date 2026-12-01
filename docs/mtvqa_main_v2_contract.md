# MT-VQA(25k) 본실험 v2 실행 계약: LLaVA-NeXT 4방법 + LLaVA-1.5 Ours·HyperInfer

작성 2026-11-29. 실행 전에 동결한다. freeze 단계가 이 문서의 SHA256을 `config.json`에 기록하고, 이후 모든 단계가 시작할 때 다시 확인한다(`_dev_` 리허설 run은 확인하지 않음).

## 1. 목적과 범위

MT-VQA-v2-reconstructed-25k(25,000장, 이미지당 대화 1개 × 3턴)에서 두 모델의 본실험 행을 만든다. 측정 보고이며 GO/NO-GO 판정은 없다.

| 모델 | 이번 run에서 본실험으로 재는 방법 | 재사용하는 기록 |
|---|---|---|
| LLaVA-NeXT-7B | ReComp, FullLoad, HyperInfer, Ours | 없음 (네 방법 모두 25,000장) |
| LLaVA-1.5-7B | Ours, HyperInfer | ReComp, FullLoad, IMPRESS: `runs/llava15_mtvqa_impress_code_20261118T053221Z` (2026-11-18, 아래 "11/18 run")의 본실험 행 |

- **IMPRESS는 본실험에서 재지 않는다.** gate·dev 단계에서만 HyperInfer 검증(같은 세션의 IMPRESS와 출력·읽기 비교)용으로 돌린다.
- LLaVA-1.5: 11/18 run의 Ours는 재배열(importance row order) 버전이라 쓰지 않는다. 이번 Ours는 "Ours(원래 순서)"다.
- LLaVA-NeXT: 2026-11-21에 멈춘 run(`runs/llava_next_mtvqa_main_20261121T063602Z`, 167장)은 legacy 토큰화(`<image>` 뒤 `▁` 누락)라서 이어 붙이지 않는다. 이 run은 처음부터 공식 토큰열로 돈다. 그 run의 파일은 건드리지 않는다.
- 방법 이름은 보고서에서 ReComp, FullLoad, IMPRESS, HyperInfer, Ours로만 부른다.

## 2. 참조, 환경, 동결

- 환경: `mllm_ft` (`/home/dblab/anaconda3/envs/mllm_ft/bin/python`, transformers 4.57.6, torch 2.5.1+cu121). freeze가 11/18 run, MT-GQA 본실험 v2(`runs/mt_gqa_main_v2_20261124T051939Z`), LLaVA-1.5 MT-GQA 본실험(`runs/llava15_mt_gqa_main_20261120T165001Z`), MT-GQA HyperInfer v2(`runs/mt_gqa_hyperinfer_v2_20261125T034057Z`)의 `config.json` 환경과 대조해 다르면 멈춘다.
- **기존 메서드 코드와 기존 run이 동결한 소스 파일은 수정하지 않는다.** 새 파일만 추가한다. freeze가 위 세 MT-GQA run의 `source_sha256`과 현재 파일을 대조해 하나라도 다르면 멈춘다(보고서 스크립트 `scripts/NNN_report_*.py` 제외). 11/18 run에 대해서는 그 뒤 승인된 변경 목록(`scripts/206`의 `CHANGED_SINCE_IMPL_REF`: row-order 옵션 추가와 LLaVA-1.5 이식) 밖의 변경이 없어야 한다.
- 이 run이 추가하는 파일: `docs/mtvqa_main_v2_contract.md`(이 문서), `scripts/249_eval_mtvqa_main_v2.py`, `scripts/250_validate_mtvqa_main_v2.py`, `scripts/251_report_mtvqa_main_v2.py`(보고서, 동결 안 함), `scripts/run_mtvqa_main_v2.sh`, `tests/test_mtvqa_main_v2.py`. (제안된 236–238 번호는 2026-11-26의 `hyperinfer_cause` 스크립트가 이미 쓰고 있어 249–251을 쓴다.)
- 동결 시 `docs/hyperinfer_port_contract.md`의 SHA256도 기록한다(내용 참고용; 2026-11-27에 v행이 추가된 판).

## 3. 데이터, 프롬프트, 토큰열, 채점

- 데이터: `data/mt_vqa_v2_reconstructed_25k/dialogues.json` → `mmimpress.mtvqa25k.adapter.dialogues_for_base`. freeze가 확인하는 것: 25,000 대화, ordered workload SHA256 `eb3c5e81…`, v3 MT-VQA 본실험 manifest의 대화와 같음, **11/18 run manifest의 대화와 같음**, 이미지 25,000장의 SHA256이 데이터의 기록과 같음. 데이터 파일의 SHA256을 기록하고 매 단계 시작 때 대조한다.
- 대화 lifecycle은 MT-GQA 하네스의 "이미지당 대화 여러 개" 경로를 대화 1개인 경우로 쓴다: 이미지마다 첫 대화(유일한 대화)의 T1에서 store를 만들고 → T2–T3를 cold SSD에서 서빙 → 감사 → 커밋 → store 삭제.
- 프롬프트 문자열: 기존 run과 같다(`USER: <image>\n` + 자기 생성 이력 + `Current question Qt: …` + 단답 지시 + ` ASSISTANT:`). greedy, 최대 16토큰, seed 1234, batch 1, CPU thread 2.
- **LLaVA-NeXT 토큰열: 공식(original LLaVA) 토큰열.** `mmimpress.mt_gqa_tokens.tokenizer_input(prompt, "official")`(`<image>` 뒤에 공백 하나)을 fast tokenizer에 넣는다(scripts/222의 경로). 매 요청 뒤(타이머 밖) 실제 사용한 ids를 원본 LLaVA ids(slow legacy tokenizer, `tokenizer_image_token`)와 대조하고, 다르면 그 이미지에서 멈춘다(`OFFICIAL_TOKEN_IDS_MISMATCH`, 재시작 없음). MT-VQA 질문 75,000개에는 `<image>`, `<s>`, `</s>`가 없다(작성 시 확인; `tokenizer_input`이 받는 조건).
- **LLaVA-1.5 토큰열:** fast tokenizer에 프롬프트를 그대로 넣는다(11/18 run, scripts/206과 같은 경로). 이 tokenizer는 원래 원본 LLaVA ids를 낸다(`mmimpress/mt_gqa_tokens.py` docstring: stage-0 120개 중 불일치 0). 11/18 행 재사용의 근거다.
- 채점: 공식 10-answer leave-one-out VQA score(`mmimpress.mtvqa25k`, scripts/209의 `enrich`). 하네스의 행 생성 함수(`make_row`)를 감싸 `enrich(row, turn, tokenizer, "llava")`로 score, annotation, scorer 필드를 넣는다. 주 점수는 공식 scorer 그대로다(기존 행과 일관성).
- 보조 점수(보고서에만, 판정에 쓰지 않음): 대소문자 무시 점수 = 예측을 소문자로 바꾼 뒤의 같은 VQA score. 공식 scorer는 GT 10개가 만장일치이면 예측을 정규화하지 않아, LLaVA의 대문자 답("No")이 0점이 된다. 데이터의 GT 750,000개에는 대문자가 없다.

## 4. 방법, arm, 단계

### 4.1 arm

| 표의 이름 | LLaVA-NeXT method id | LLaVA-1.5 method id | store kind |
|---|---|---|---|
| ReComp | `recompute` | (11/18 행) | 없음 (매 턴 픽셀부터) |
| FullLoad | `fullload_async` | `fullload_async` | `raster` |
| IMPRESS (gate/dev만) | `impress_official_async` | `impress_official_async` | `impress_official` |
| HyperInfer | `hyperinfer_async` | `hyperinfer_async` | `impress_official` |
| HyperInfer, prefetch 끔 | `hyperinfer_off` | `hyperinfer_off` | `impress_official` |
| HyperInfer, 두 번째 실행 | `hyperinfer_async_repeat` | `hyperinfer_async_repeat` | `impress_official` |
| HyperInfer, 읽지 않은 행 NaN | `hyperinfer_async_nan` | `hyperinfer_async_nan` | `impress_official` |
| Ours | `ours_origorder_kv25_PYR-beta-raw_packed_async` | `llava15_kv_PYR-b20_origorder_packed_async` | `packedorig_<vector>` |
| Ours, 두 번째 실행 | `…_packed_async_repeat` | `…_packed_async_repeat` | `packedorig_<vector>` |

- 각 방법의 요청 코드는 기존 그대로다. ReComp/FullLoad/IMPRESS/Ours: LLaVA-NeXT는 scripts/222 → 209 → 196(MT-GQA 본실험 v2와 같은 호출), LLaVA-1.5는 scripts/206 → 199. HyperInfer(v2, 반응형 중단): scripts/228의 `hyper_hit`, `mmimpress/hyperinfer_v2.py`.
- Ours의 layer 예산 벡터: LLaVA-NeXT는 PYR-beta-raw(`runs/layer_budget_kv25_pyrbeta_20261110T073604Z/vectors/layer_budget_llava_PYR-beta-raw.json`), LLaVA-1.5는 PYR-b20(`runs/llava15_mt_gqa_20261112T062708Z/vectors/layer_budget_llava15_PYR-b20.json`). freeze가 run의 `vectors/`에 복사하고 파일 SHA256과 비율 SHA256을 기존 run의 값과 대조한다. 매 단계 시작 때 다시 대조한다.
- store를 쓰는 arm: 이미지의 첫 대화 rotation에서 그 store kind의 첫 arm(기존 규칙). 본실험에서 `impress_official` store는 HyperInfer가 직접 쓴다(쓰기 후 재배치 재기록 포함). gate/dev에서는 IMPRESS와 HyperInfer 네 arm 중 rotation상 먼저 오는 arm이 쓰고 나머지는 같은 store를 읽는다.
- arm 순서: 대화의 데이터셋 내 순번(global ordinal 0–24,999)으로 phase의 arm 목록을 회전한다(MT-GQA 하네스의 규칙).

### 4.2 단계와 요청 수

모델 순서: LLaVA-1.5 → LLaVA-NeXT. 모델마다 gate → dev → admission → main.

| 모델 | phase | 이미지 | arm (수) | 요청 수 |
|---|---|---|---|---|
| LLaVA-1.5 | `gate` | v3 smoke 4장 | FullLoad, IMPRESS, Ours, Ours 두 번째, HyperInfer 4종 (8) | 96 |
| LLaVA-1.5 | `dev` | v3 pilot40 40장 | 같은 8 | 960 |
| LLaVA-1.5 | `main` | 25,000장 | HyperInfer, Ours (2) | 150,000 |
| LLaVA-NeXT | `gate` | v3 smoke 4장 | ReComp, FullLoad, IMPRESS, Ours, Ours 두 번째, HyperInfer 4종 (9) | 108 |
| LLaVA-NeXT | `dev` | v3 pilot40 40장 | 같은 9 | 1,080 |
| LLaVA-NeXT | `main` | 25,000장 | ReComp, FullLoad, HyperInfer, Ours (4) | 300,000 |
| 합계 | | | | 452,244 |

gate·dev 이미지는 본실험 25,000장에 포함된다. 11/18 run의 pilot도 v3 pilot40이다.

## 5. 실행 구조

- scripts/249는 scripts/228을 private module로 불러 그 `Backend`(= scripts/225의 Backend + HyperInfer v2 요청)를 상속한다. Backend는 모델의 하네스(LLaVA-NeXT: scripts/222, LLaVA-1.5: scripts/206)를 이 프로세스 안에서만 불러, arm 표·phase 표·기대 요청 수·status writer·이미지 감사·행 생성 함수(VQA score)·store metadata의 dataset/schema를 이 run의 것으로 바꾼다. 하네스 파일은 수정하지 않는다.
- 228과 달리 phase별 arm 목록과 기대 요청 수가 모델마다 다르다. manifest의 `expected_requests`는 `{모델: {phase: 요청 수}}`이고, 하네스의 `run_phase`에는 그 모델의 값만 넘긴다.
- 하네스의 이미지 수명주기(이미지 단위 commit, journal, 재개, scratch 삭제)를 그대로 쓴다. **재개:** 커밋된 이미지는 건너뛴다. 끊긴 이미지 안에서는 완료된 대화를 유지하고 끊긴 대화를 T1부터 다시 하는데, MT-VQA는 이미지당 대화가 하나이므로 끊긴 이미지는 항상 store부터 다시 만든다(이전 시도의 store는 지우고 journal은 증거로 남긴다).
- 같은 명령(`scripts/run_mtvqa_main_v2.sh runs/mtvqa_main_v2_<UTC>`)으로 이어서 돈다. setsid + nohup으로 분리되고 flock으로 중복 실행을 막는다. 컴퓨터가 꺼져도 같은 명령으로 이어진다.

## 6. 이미지 단위 감사 (커밋 조건)

scripts/228의 감사를 확장한다. 실패하면 그 이미지는 커밋되지 않고 phase가 멈춘다(`INDEPENDENT_IMAGE_AUDIT_FAIL`, 재시작 없음).

- 요청 집합 = (대화 × arm × 턴) 정확히 한 번씩. 행의 image/phase/question id/GT가 manifest와 같음. `dataset`, `schema_version`이 이 run의 값.
- **점수:** 행의 annotation이 manifest의 annotation과 같고 `scorer_answer == prediction`이며, `independent_score(prediction, annotation)`으로 다시 계산한 VQA score가 행의 score와 1e-10 안에서 같다.
- 프롬프트와 이력: 행의 prompt가 하네스의 prompt factory로 그 arm 자신의 이전 행에서 다시 만든 문자열과 같다.
- LLaVA-NeXT: `tokenization == "official"`이고 `official_token_ids_match`가 참.
- 행의 config/manifest SHA256이 동결된 값.
- 픽셀 요청(T1 전부, ReComp는 모든 턴): SSD 읽기 0, source store 없음, vision forward 1회. 저장 요청(T2–T3): vision forward 0회.
- **ReComp:** 모든 턴에서 SSD 읽기 0.
- **Ours:** 후속 턴은 packed 파일만 읽는다(`packed_read_bytes == ssd_read_bytes > 0`, probe/K/V 0, pread 0, preadv 호출 수 = 읽기 수), 읽은 바이트 = 그 이미지 packed 파일의 크기(store metadata).
- FullLoad/IMPRESS/HyperInfer: 후속 턴 읽기 > 0, probe+K+V = 전체, packed 0, 호출 수 일치. prefetch 없는 arm은 K = V. IMPRESS·HyperInfer는 layer별 사용 집합 기록이 있음. prefetch를 켠 HyperInfer arm은 228의 prefetch 회계 검사(바이트·chunk 합, K→V 순서, 첫 layer 없음, job 수 = layer − 1, `truncation == "reactive"`). NaN arm은 guard 기록이 있음.
- store: 각 store의 metadata `dataset`/`run_schema`가 이 run의 값, store를 만든 요청이 첫 대화의 T1이고 그 kind의 arm.
- 기록만 하는 것(커밋 조건 아님): 모든 arm의 T1 토큰이 같은지(gate 7이 판정).

## 7. Gate와 admission

모든 판정은 `runs/<run>/gates/<name>.json`에 한 번 쓰고 다시 판정하지 않는다. TTFT는 gate가 아니다.

- **tests**: 두 환경(transformers 4.57.6, 5.13.1)의 전체 테스트에서 새 실패 0. 이 작업 전(2026-11-29)부터 실패하던 테스트는 기준 목록으로 둔다: 4.57.6 — GLM-4.6V 3개 + `test_convbench_hyperinfer.Harness`의 2개(`docs/hyperinfer_port_contract.md`가 2026-11-27에 v행 주석 추가로 바뀌어 그 run의 동결 SHA와 다름); 5.13.1 — 기존 4개 + 같은 이유의 `test_convbench_hyperinfer` 1개. `tests/test_mtvqa_main_v2.py`는 두 묶음에 포함된다.
- **tokens** (CPU, LLaVA-NeXT admission 조건): 25,000개 T1 프롬프트 전부에서 공식 렌더링의 fast-tokenizer ids가 원본 LLaVA ids와 같다(판정). T2–T3는 실제 이력을 미리 알 수 없으므로, v3 run의 ReComp 답을 이력으로 넣은 대리 프롬프트 50,000개의 일치 수를 함께 보고한다(판정 아님). LLaVA-1.5: 11/18 run 본실험의 ReComp/FullLoad/IMPRESS 행이 실제로 보낸 프롬프트 225,000개에서 fast tokenizer ids가 원본 LLaVA ids와 같은 수를 보고한다(판정 아님, 재사용 근거).
- 모델별 `gate`(4장)와 `dev`(40장) 판정, 각각 아래 7개 모두 PASS:
  1. **HyperInfer ≡ IMPRESS**: `hyperinfer_async`의 생성 토큰(T1–T3)과 layer별 사용 집합(T2–T3)이 같은 세션의 IMPRESS와 모든 요청에서 같다.
  2. **prefetch 끔 ≡ IMPRESS**: `hyperinfer_off`의 생성 토큰, 읽기 바이트(전체, probe, K, V), 읽기 호출 수가 IMPRESS와 같다.
  3. **NaN guard**: `hyperinfer_async_nan` — 모든 layer의 attention 출력 유한, mask 안 된 이미지 열 = G_l, 사용한 행은 모두 읽은 행, 토큰과 사용 집합 = IMPRESS (scripts/226 gate 5와 같은 검사).
  4. **HyperInfer 두 번 실행**: `hyperinfer_async_repeat`의 생성 토큰 = `hyperinfer_async`. prefetch된 양의 차이를 함께 적는다.
  5. **멈춤 뒤 읽기 시작 0**: prefetch를 켠 세 arm의 모든 요청·layer에서 GPU 계산이 끝난 뒤 시작된 prefetch 읽기 0, 멈춤 뒤 끝난 읽기가 한 layer에 둘 이상인 경우 0 (scripts/229 gate 5).
  6. **Ours 두 번 실행**: Ours 두 번째 실행의 생성 토큰과 읽기 바이트(전체, packed)·읽기 호출 수가 Ours와 모든 요청에서 같다.
  7. **T1 토큰 일치**: 모든 대화에서 그 phase의 모든 arm의 T1 생성 토큰이 같다(scripts/199 계약의 gate 5).
- dev 보고 항목(판정 아님):
  - 방법별 followup VQA score(공식, 대소문자 무시)와 TTFT(T2–T3 평균, p50, p95), SSD MB. LLaVA-NeXT는 같은 세션의 HyperInfer/IMPRESS TTFT 비율(이미지 cluster bootstrap CI) — 본실험 표에는 넣지 않고 참고로만 적는다.
  - LLaVA-1.5: 이번 dev의 FullLoad·IMPRESS를 11/18 run 본실험의 같은 요청(같은 대화·턴)과 비교한 생성 토큰 일치 수, TTFT 평균 비율, 짝지은 차이. HyperInfer 토큰 vs 11/18 IMPRESS 토큰 일치 수. 재사용의 근거로 보고서에도 넣는다.
- **admission**: tests, 그 모델의 gate·dev가 PASS이고, LLaVA-NeXT는 tokens도 PASS일 때만 그 모델의 본실험을 시작한다. 한 모델이 통과하지 못하면 그 모델의 본실험만 건너뛰고 다른 모델은 계속한다. tests가 실패하면 어느 모델도 측정하지 않는다.

## 8. 저장 공간, SSD 쓰기, SMART

- 예상 SSD 쓰기량은 freeze가 계산해 `storage_plan.json`과 `results/<run>/prerun.json`에 **기록만 한다**(막지 않음).
  - LLaVA-NeXT: v3 기록(`runs/mt_vqa_v2_reconstructed_25k_v3_20261021T100500Z`)의 이미지별 geometry(시각 토큰 수, 줄바꿈 수)로 scripts/209의 `store_bytes`를 계산한다(`build_reference`가 run의 `reference/`에 색인을 만든다). store kind별 쓰기: raster = FullLoad store, `impress_official` = store + 재배치 재기록, packed = Ours store. 기존 추정(이미지당 약 4.1 GB, 25,000장 약 102.5 TB)과 같은 구성이다.
  - LLaVA-1.5: scripts/206의 store 크기 공식(576 토큰 고정). 본실험 이미지당 `impress_official` 2회 + packed 1회 ≈ 0.71 GB, 25,000장 ≈ 17.9 TB. gate/dev는 FullLoad store가 더해진다.
  - 행과 증거 파일의 디스크 사용량 추정(이미지당 LLaVA-NeXT ≈ 1.85 MB, LLaVA-1.5 ≈ 0.5 MB, 리허설 실측; 25,000장 합계 ≈ 59 GB)도 적는다. 커밋된 이미지의 증거는 지우지 않는다.
- 막는 조건은 기존과 같다: 여유 공간 < 30 GiB + (가장 큰 이미지 묶음 + 4 GiB) + 16 GiB이면 `BLOCKED_STORAGE`(freeze와 매 이미지 시작 때).
- **SMART 기반 자동 중단은 없다.** SMART 값(읽을 수 있으면)과 커널 쓰기 카운터는 드라이버의 `--smart before/after`, 이미지마다의 `ssd_sample`, status.json의 누적 쓰기량으로 기록만 한다.

## 9. 보고 항목 (`results/<run>/report.md`, 모델별)

1. 결과 표: 방법별 VQA score(T2–T3; 공식 scorer = 주 점수, 대소문자 무시 = 보조 열), TTFT(T2–T3 평균, p50, p95), SSD MB/followup, 행의 출처(run·날짜). LLaVA-1.5는 11/18 run의 ReComp/FullLoad/IMPRESS 행과 이번 run의 Ours/HyperInfer 행을 같은 대화·턴으로 합쳐 낸다.
2. TTFT 비율: Ours/HyperInfer, Ours/FullLoad (두 모델), HyperInfer/IMPRESS (LLaVA-1.5, 11/18 IMPRESS 행 기준). LLaVA-NeXT는 본실험에 IMPRESS가 없으므로 HyperInfer/IMPRESS를 본실험 표에 넣지 않고 dev 40장 값만 참고로 따로 적는다.
3. 점수 차이와 TTFT 비율의 이미지 cluster paired bootstrap 95% CI(10,000회, seed 1234). 점수 차이는 공식·대소문자 무시 둘 다.
4. dev 보고 항목(§7), gate 결과 요약, tokens 결과.
5. 실행 사실: 요청 수, 재개 횟수와 다시 실행한 이미지, SSD 쓰기 카운터와 예상치, SMART(읽을 수 있었으면), 소요 시간, 기존 파일 보호 확인(posthoc).
6. 지시와 다르게 했거나 지시에 없던 것, 한계.

## 10. 실행 방식

- 리허설: `runs/mtvqa_main_v2_dev_<UTC>` (환경변수 `MTVQA_V2_DEV_LIMIT=k`이면 gate·dev 각 k장, main k+1장). 측정이 아니며 결과로 인용하지 않는다.
- 본 run: `scripts/run_mtvqa_main_v2.sh runs/mtvqa_main_v2_<UTC>` — freeze → tests → tokens → LLaVA-1.5 [gate → 판정 → dev → 판정 → admission → main] → LLaVA-NeXT [같음] → posthoc → report.
- 진행: `cat results/<run>/status.json`; 멈춤: `kill -TERM -- -$(cat results/<run>/driver.pid)`; 이어서: 같은 명령.
- 실험이 도는 동안 같은 GPU나 SSD를 쓰는 다른 작업(테스트 포함)을 돌리지 않는다. 동결된 파일을 고치면 다음 단계가 `FROZEN_*`로 멈춘다.

## 11. 지시에 없던 것과 해석한 것

1. **스크립트 번호.** 236–238은 이미 쓰이고 있어 249–251을 썼다.
2. **tokens gate.** 지시의 "매 요청 뒤 원본 ids와 대조"는 하네스가 그대로 한다(불일치 시 멈춤). 본실험 도중 멈추는 위험을 미리 보려고 T1 25,000개 전수 검사(판정)와 대리 이력 검사(보고)를 추가했다.
3. **LLaVA-1.5 재사용 근거 보강.** 11/18 행이 실제로 보낸 프롬프트의 토큰 ids를 원본 LLaVA ids와 대조해 보고한다(판정 아님).
4. **dev 비교 기준.** LLaVA-1.5 dev의 FullLoad·IMPRESS는 11/18 run의 *본실험* 행(같은 40장)과 비교한다. 재사용하는 것이 본실험 행이기 때문이다.
5. **gate 6의 범위.** Ours 두 번째 실행의 "읽기 bytes"는 전체·packed 바이트와 읽기 호출 수(전체, preadv)로 본다.
6. **기준 실패 목록.** `test_convbench_hyperinfer`의 실패 3건(두 환경 합)은 이 작업 전부터 있던 것이다(§7). 원인은 문서 주석 추가이며 소스 코드는 바뀌지 않았다.
7. **본실험 실패 처리.** MT-GQA 하네스의 규칙을 따른다: 이미지 하나가 실패하면 phase가 멈추고, 재시작하면 그 이미지부터 다시 한다(드라이버가 한 실행 안에서 자동 재시작 최대 6회; 같은 오류가 되풀이될 오류 — 토큰 ids, 감사, 저장 공간, 동결 — 는 재시작하지 않음). scripts/209의 "두 번 실패하면 건너뛰기"는 쓰지 않는다.
8. **증거 파일.** 하네스(222/206)가 쓰는 증거를 그대로 남긴다(IMPRESS turn-1 통계 포함). scripts/209처럼 main에서 지우지 않는다. 디스크 사용 추정은 §8.
9. **IMPRESS turn-1 store를 쓰는 arm.** 본실험에서는 HyperInfer가 유일한 `impress_official` arm이라 HyperInfer의 T1 요청이 store 작성(attention 통계 수집 포함)을 맡는다. 그 T1의 TTFT는 다른 arm의 T1과 측정 구간이 같지 않을 수 있다(보고는 T2–T3 기준).
10. **arm rotation.** MT-GQA 하네스의 규칙(데이터셋 내 순번)을 쓴다. scripts/209는 phase 안 순번이었다. 본실험에서는 같은 값이다.
