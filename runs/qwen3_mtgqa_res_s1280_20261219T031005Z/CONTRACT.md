# Qwen3-VL-8B × MT-GQA 본실험 — 1,280 토큰 해상도 설정(S-1280), 최종 구성: 실행 계약

작성 2026-12-19. 실행 전에 동결한다. 드라이버의 freeze 단계가 이 문서의 SHA-256을 실행의 `config.json`에 기록하고, 모든 요청 단계가 시작할 때 이 문서·소스 파일·0단계 결과의 SHA-256을 다시 확인한다. "내가 정한 것"이라고 적은 항목은 지시에 없어서 실행 전에 내가 정한 것이다(9절).

## 1. 범위

- README 64절은 Qwen3-VL-8B × MT-GQA를 두 해상도 설정으로 쟀다: S-low(이미지당 평균 282.7 토큰)와 S-high(`min_pixels = max_pixels = 1,992,704`, 평균 1,999.3 토큰). S-high의 2,000이라는 값은 다른 논문·평가 도구에서 쓰는 값이 아니다.
- 이 실행은 **다른 곳에서 쓰는 값인 1,280 토큰**으로 같은 측정을 한 번 더 한다(S-1280). 방법은 ReComp, FullLoad, HyperInfer, Ours 네 가지, 최종 구성(`gpu_copy="worker_stream"`)이다.
- S-low와 S-high는 다시 재지 않는다. 보고서의 요약표에 64절 실행(2026-12-10)의 값을 나란히 적고, 날짜가 다른 실행임을 표시한다.
- 측정 보고다. 판정은 두지 않는다.
- 기존 코드·결과는 고치거나 덮어쓰지 않는다. 새 파일만 더한다: `scripts/297`(0단계), `298`(평가), `299`(gate), `300`(보고), `scripts/run_qwen3_mtgqa_res1280.sh`(드라이버), 이 문서. 요청 함수는 README 62절의 `mmimpress/qwen3/serve_v3.py`와 `mmimpress/gpu_copy.py`를 수정 없이 쓴다.
- ConvBench와 MT-VQA는 이 실행의 대상이 아니다.

## 2. 설정: S-1280 = `min_pixels = max_pixels = 1,310,720` (= 1,280 × 32 × 32)

값을 고른 근거(실행 전에 확인한 것):

- Qwen3-VL 공식 README가 권하는 이미지당 visual token 범위가 256–1,280이다(`size = {"longest_edge": 1280*32*32, "shortest_edge": 256*32*32}`). 1,280은 그 상한이다.
- VLMEvalKit의 Qwen2-VL-7B·Qwen2.5-VL-7B 기본 설정은 `min_pixels=1280*28*28`이다(작은 이미지를 최소 1,280 토큰으로 확대한다).
- LearnPrunerV2(arXiv 2610.36986)는 Qwen2.5-VL의 입력을 1,280 토큰으로 고정해 GQA를 포함한 벤치마크에서 방법들을 비교했다. Qwen2-VL 논문(arXiv 2409.12191)의 Table 7은 이미지를 리사이즈해 토큰 수를 고정한 설정(64 / 576 / 1,600 / 3,136)을 동적 해상도와 비교했다.
- 값은 탐색하지 않는다. 픽셀 값을 그대로 1,280 × 1,024로 둔다(9절 1번).

0단계(`scripts/297_qwen3_res1280_stage0.py`, `results/qwen3_res1280_stage0_20261219T025447Z/stage0.json`, SHA-256 `4b6a991236ad…`; SHA-256 전체는 `config.json`에 기록):

- MT-GQA 이미지는 모두 P보다 작아서(98,500–409,600픽셀) 가로·세로를 sqrt(P / (h·w))배 한 뒤 각각 32의 배수로 **올림**한다. 그래서 토큰 수는 1,280보다 조금 많다. 398장을 실제 image processor로 세어 `smart_resize` 산술과 같음을 확인했다.

| 설정 | min_pixels / max_pixels | 최소 | p25 | 중앙 | 평균 | p75 | 최대 | 이미지당 Visual KV (평균) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| S-low (64절) | 262,144 / 1,048,576 | 260 | 260 | 280 | 282.7 | 300 | 400 | 41.7 MB |
| **S-1280 (이 실행)** | **1,310,720 / 1,310,720** | **1,280** | **1,302** | **1,305** | **1,311.1** | **1,320** | **1,350** | **193.3 MB** |
| S-high (64절) | 1,992,704 / 1,992,704 | 1,952 | 1,989 | 1,989 | 1,999.3 | 2,009 | 2,035 | 294.8 MB |

- Visual KV = 토큰당 147,456 B(36 layer × K·V × KV head 8 × 128 × BF16). Ours가 남기는 토큰은 이미지당 평균 328.0개다.
- eager attention(decoder와 vision tower 모두)으로 T1이 GPU 메모리 안에서 돈다: 토큰이 가장 많은 이미지(1,350토큰)에서 store capture 세 종류와 T3 모양의 픽셀 요청까지, 최대 할당 10.48 GiB, 최대 예약 13.80 GiB / 23.65 GiB(RTX 4090). S-high는 16.11 / 19.57 GiB였다. 픽셀부터 도는 요청의 TTFT는 약 0.71–0.78초다(S-low 약 0.11초, S-high 약 1.4–1.7초).

## 3. 실행 조건 (해상도 외에는 README 59절·64절과 같음)

64절 계약(`docs/qwen3_mtgqa_res_contract.md`, SHA-256 `91bbf871f1f8…`) 3절 그대로다. 요약:

- 환경 `mllm_ft`(transformers 4.57.6, torch 2.5.1+cu121), RTX 4090 1장. 모델 `Qwen/Qwen3-VL-8B-Instruct` revision `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`, NF4 double-quant / compute BF16, eager attention.
- KV는 native BF16 비트 그대로 저장한다(읽을 때 dtype 변환 없음). greedy, 생성 상한 16토큰, batch 1, seed 1234, 같은 프롬프트.
- 저장 KV를 읽는 요청 전에 store의 모든 파일을 page cache에서 내린다(타이머 밖). TTFT = 프롬프트 조립 직전부터 첫 출력 토큰이 host에 올 때까지.
- T1은 모든 방법이 픽셀부터 계산한다. T2–T3는 각 방법 자신의 생성 이력을 쓴다. ReComp는 T2–T3도 픽셀부터 계산한다.
- 대화 안에서 T1 → T2 → T3 순으로 모든 arm을 돌리고, arm 순서는 대화의 전역 순번만큼 회전한다.
- 모든 요청 앞뒤로 기록 한 줄을 fsync한다. 프로세스 시작 때 기록하지 않는 예열 요청을 돌린다. 이미지 단위 commit, 이미지 단위 재시작.
- 이미지마다 그 이미지 첫 대화의 T1에서 store 3종(FullLoad용 raster, HyperInfer용 IMPRESS 배치(KV head 단위 probe), Ours용 packed)을 만들고 디스크에서 다시 읽어 forward의 KV와 비트 단위로 대조한 뒤, 이미지가 끝나면 지운다.
- freeze 단계가 확인한다: 모델 설정이 픽셀 범위를 빼고 59절 실행의 `config.json`과 같다. 픽셀 범위는 59절과 다르다. gate / DEV / main의 이미지·대화 구성이 59절 실행의 `manifest.json`과 같다(64절과 같은 398장·4,061대화, 같은 gate 4장·DEV 40장). 설정 값이 0단계 결과와 같다.

## 4. 방법 (최종 구성: `gpu_copy="worker_stream"`)

64절 계약 4절 그대로다.

- **ReComp**: 매 턴 픽셀부터.
- **FullLoad**: worker 1개가 layer 순서로 K·V block을 읽고(비동기), 읽은 것을 자기 CUDA stream으로 GPU에 복사한다.
- **HyperInfer**: README 60절의 논문 GQA 규칙(`probe_unit="kv_head"`, KV head 0·1·2, KV head별 상위 25%, 평균 pairwise Jaccard ≥ 0.3이면 투표·아니면 layer 전체). prefetch한 K·V chunk는 worker가 GPU로 복사하고, probe key와 빠진 K·V는 주 thread가 읽고 복사하고 기다린다.
- **Ours**: 균등 25%(모든 layer k = ceil(0.25·N)), 원래 토큰 순서, packed 파일을 layer당 한 구간씩 worker가 layer 순서로 읽고(비동기) GPU로 복사한다. 질문을 쓰지 않는다.
- 세 방법 모두 `mmimpress/qwen3/serve_v3.py`의 `request_fullload` / `request_hyperinfer` / `request_ours`에 `gpu_copy="worker_stream"`을 넘긴 것이다. 타이머 밖 준비도 64절과 같다.

## 5. gate (4장 → DEV 40장). FAIL이면 본실험을 시작하지 않고 보고한다

gate 단계와 DEV 단계는 64절과 같은 14개 arm을 같은 방식으로 돌린다: 본실험 arm 4개(`recomp`, `fullload`, `hyperinfer`, `ours`) + gate용 arm 10개(`impress`, `hyperinfer_off`, `hyperinfer_keep100`, `fullload_on_impress_store`, `hyperinfer_nan`, `hyperinfer_repeat`, `fullload_nan`, `ours_sync`, `ours_repeat`, `ours_nan`). 판정 스크립트는 `scripts/299_validate_qwen3_mt_gqa_res1280.py`이고, 기준은 64절 계약 5절의 gate 0–5·7과 같다.

| # | gate | 기준 |
|---|---|---|
| 0 | 실행 확인 | 모든 이미지의 visual token 수가 1,280 이상 1,280 × 1.08 이하다. worker 복사 arm의 모든 저장 요청이 worker_stream으로 돌았다(64절 계약 gate 0과 같은 항목) |
| 1 | SSD에서 조립한 KV = 그 store를 만든 T1 forward의 KV | store 3종 모두 비트 일치 |
| 2 | Ours | (a) 모든 layer k = ceil(0.25·N), (b) store의 K·V 행 = FullLoad store의 같은 토큰 행, (c) 질문 무관, (d) 동기 = 비동기, (e) 두 번 실행 동일 |
| 3 | HyperInfer | (a) 유지 100% = 같은 store의 FullLoad loader, (b) prefetch 끔 ≡ IMPRESS, (c) 출력 = 같은 세션의 IMPRESS, (d) 멈춤 확인, (e) 두 번 실행 동일(생성 토큰, layer별 선택) |
| 4 | 복사가 끝나지 않았거나 읽지 않은 KV를 쓰지 않는다(NaN 주입) | FullLoad, Ours, HyperInfer 각각 NaN arm의 생성 토큰 = 보통 arm, 그 밖의 항목은 64절 계약과 같음 |
| 5 | T1 생성 토큰이 네 방법에서 같다 | 모든 대화에서 ReComp·FullLoad·HyperInfer·Ours의 T1 생성 토큰이 같다(gate용 arm 10개도) |
| 7 | 기존 테스트에 새 실패가 없다 | 두 환경(transformers 4.57.6, 5.13.1)에서 `docs/final_ws_baseline_failures.json`(2026-12-11 기록)에 적힌 실패 외의 실패가 없다(타이밍에 달린 기존 테스트 하나의 규칙은 64절 계약과 같음). 9절 7번 |

- 64절의 gate 6(S-low: 생성 토큰 = 기존 기록)은 없다. 이 설정으로 잰 기존 기록이 없기 때문이다(9절 3번).
- gate 7이 FAIL이면 실행을 시작하지 않는다. gate 0–5 중 하나라도 FAIL이면(4장 단계든 DEV 단계든) 뒤 단계와 본실험을 시작하지 않고 보고한다. 기준은 실행 뒤에 바꾸지 않는다.
- 이미지 audit(요청 집합, 프롬프트 이력, 픽셀 요청의 vision forward 수, 저장 요청의 cold 읽기)이 실패하면 그 단계가 중단된다.

## 6. 본실험

- 398장 / 4,061대화 × 3턴 × 4 arm = 48,732요청. 네 arm을 한 실행(한 프로세스)에서 대화마다 순서를 돌려 가며 돌린다.
- 본실험 직전에 DEV 40장 실측으로 예상 소요 시간과 장치 쓰기량을 계산해 `results/<run>/pilot_report.md`와 `status.json`에 적고 바로 진행한다. 실행 전(측정 없이) 예상은 freeze 단계가 `results/<run>/prerun.json`에 적는다.
- 실행 전 예상(0단계의 픽셀 요청 TTFT 약 0.75초를 64절 S-high의 요청 구성에 넣어 계산, store 크기는 64절 두 설정 사이를 평균 토큰 수로 보간): gate + DEV 약 1.9시간, 본실험 약 6.4시간, 장치 쓰기 약 0.22 TB(이미지당 store 3종 약 489 MB × 442장).
- 프로세스가 도중에 끝나면(예: CUDA out of memory) 드라이버가 commit되지 않은 첫 이미지부터 이어서 돌린다. 코드와 실행 조건은 바꾸지 않고, 그 횟수를 보고한다.

## 7. 보고 (`results/qwen3_mtgqa_res_<TAG>/report.md`, `arms.csv`, `paired.csv`, `report.json`)

- 표: followup EM, 턴별 EM, TTFT 평균·p50·p95, SSD MB/followup, 읽기 호출 수.
- 짝지은 차이(같은 (대화, 턴)의 두 요청, 이미지를 복원 추출하는 bootstrap 10,000회, seed 1234, 95% CI)와 TTFT 비율: Ours − HyperInfer, Ours − FullLoad, Ours − ReComp, HyperInfer − FullLoad.
- HyperInfer: fallback 비율, 평균 Jaccard, prefetch로 채운 비율, hook 시간.
- 세 설정을 나란히 놓은 요약표(S-low · S-1280 · S-high): 이미지당 토큰 수, Visual KV 크기, 네 방법의 EM과 TTFT, 비율. S-low와 S-high는 64절 실행의 값(`results/qwen3_mtgqa_res_20261210T033151Z/report.json`)을 그대로 옮기고 실행일이 다름을 적는다. DEV 40장 표에는 64절과 같이 LLaVA 두 모델의 62절 값도 적는다.
- gate 결과, GPU 메모리 최대 사용량, 실제 소요 시간과 장치 쓰기량(커널 `/sys/block/<dev>/stat`, 장치 전체), 프로세스 재시작 횟수.
- README에는 다음 번호의 절(71절)로 더한다.

## 8. 실행

- 드라이버: `scripts/run_qwen3_mtgqa_res1280.sh <TAG>` — `setsid nohup`으로 자기 자신을 새 세션에서 다시 실행한다. flock으로 한 번에 하나만 돈다. 같은 명령으로 중단 뒤 이어서 실행한다(끝난 단계는 건너뛰고, 요청 단계는 commit되지 않은 첫 이미지부터). GPU를 쓰는 다른 프로세스가 있으면 끝날 때까지 기다린 뒤 시작한다.
- 순서: 기존 테스트 → freeze → gate 4장 → 판정 → DEV 40장 → 판정 → 진입 판정 → 파일럿 보고서(본실험 예상) → 본실험 → 보고서.
- 실행 디렉터리 `runs/qwen3_mtgqa_res_s1280_<TAG>`, 결과 `results/qwen3_mtgqa_res_<TAG>/`(체인)와 `results/qwen3_mtgqa_res_s1280_<TAG>/`(상태·파일럿 보고서).
- 진행 확인 `cat results/qwen3_mtgqa_res_<TAG>/status.json`, 중지 `kill -TERM -- -$(cat results/qwen3_mtgqa_res_<TAG>/driver.pid)`.
- 측정 중에는 다른 GPU·디스크 작업과 단위 테스트를 돌리지 않는다.

## 9. 내가 정한 것 (지시에 없던 결정)

1. **픽셀 값은 1,280 × 1,024 그대로다.** 64절의 S-high는 "398장 평균 토큰 수가 목표에 가장 가까운 P"를 골랐지만, 여기서는 다른 곳에서 쓰는 값과 같게 하는 것이 목적이라 `1280*32*32`를 그대로 쓴다. 올림 때문에 398장의 평균 토큰 수는 1,311.1이다(평균을 1,280에 맞추면 P는 약 1,250 × 1,024가 되어 인용할 수 있는 값이 아니게 된다).
2. **S-low와 S-high는 다시 재지 않는다.** 요약표는 날짜가 다른 실행을 나란히 놓은 것이고 그렇게 표시한다. 같은 세션 비교가 필요하면 따로 재야 한다.
3. **기존 기록과의 토큰 대조(64절 gate 6)는 없다.** 이 설정의 기존 기록이 없다.
4. **스크립트는 64절 스크립트의 사본에서 설정 부분만 바꾼 것이다.** `297` = `283`(탐색 대신 정해진 값), `298` = `284`(설정 표를 S-1280 하나로, 계약·0단계·드라이버·동결 소스의 이름), `299` = `285`(`298`을 읽고 gate 0의 고정 픽셀 설정 규칙을 S-1280에 적용), `300` = `286`(`298`을 읽고 요약표에 64절의 두 설정을 더함), 드라이버 = `run_qwen3_mtgqa_res.sh`(스크립트 이름, 설정 목록, 단계 시작 횟수 상한). 요청 경로·arm·이미지 lifecycle·행 형식·gate 기준은 그대로다.
5. **드라이버 한 번의 단계 시작 횟수 상한을 3에서 12로 올렸다.** 64절 S-high 본실험에서 CUDA out of memory로 프로세스가 8번 끝났고 그때마다 손으로 이어 돌렸다. 이 설정은 메모리 최대 할당이 10.48 GiB로 낮아 그럴 가능성이 작지만, 일어나면 드라이버가 스스로 이어 돌리고 횟수를 보고한다. allocator 옵션 등 실행 조건은 바꾸지 않는다.
6. **새 단위 테스트 파일은 만들지 않았다.** 요청 경로는 62절의 코드 그대로다. 새 harness는 실행 전에 이미지 1장짜리 리허설(실행 이름에 `_dev_`, 결과에 쓰지 않음)로 드라이버 전체를 한 번 돌려 확인한다.
7. **기존 테스트의 기준 실패 목록은 `docs/final_ws_baseline_failures.json`(2026-12-11 기록, 65–70절 실행이 쓴 것)이다.** 64절이 쓴 `docs/qwen3_mtgqa_baseline_failures.json`(12-07)은 그 뒤 12-11에 GLM-4.6V 실행 디렉터리를 지우기 전의 목록이라, 그 디렉터리를 읽는 테스트 하나(`test_glm46v_analysis.IndependentAnalysisTest.test_real_pinned_tokenizer_and_all_four_native_eos_ids`)가 지금은 두 환경에서 실패한다. 이 실행의 리허설에서 그 테스트 하나만 새 실패로 잡혀 확인했다. 이 실행의 코드와 무관한 실패이므로 삭제 뒤에 기록한 목록을 기준으로 쓴다.
