# 실험 계약: visual token에서 정적 식별과 동적 식별의 비교 (HyperInfer Fig. 4의 MLLM판, 정확도·recall만)

실행 전에 이 파일의 SHA256을 `config.json`에 적어 동결한다. 실행 뒤에 기준을 바꾸지 않는다. 측정 보고이며 판정은 두지 않는다.

## 1. 범위

- HyperInfer 논문 III절 Challenge 1 / Fig. 4는 텍스트 prefix에서 정적 사전 식별(SPI)이 질문별 식별(ORI)보다 품질이 떨어진다고 보고한다.
  이 실험은 같은 형식으로 visual token에서 정적 식별과 동적 식별을 비교한다: 유지 비율 50 / 25 / 10 / 5%에서 (a) recall, (b) 생성 품질(EM).
- 모델: LLaVA-1.5-7B, LLaVA-NeXT-7B. 데이터: MT-GQA 398장 / 4,061대화 × 3턴(followup 8,122요청).
- SSD store를 읽지도 쓰지도 않는다. TTFT를 재지 않는다. 이미지의 visual K·V는 GPU 메모리에 두고, 요청마다 선택한 토큰의 행만 요청 cache에 복사한다.
- 기존 코드·결과는 바꾸지 않는다. 새 파일만 더한다:
  `mmimpress/static_dynamic.py`, `scripts/static_dynamic_common.py`, `scripts/280_eval_static_vs_dynamic.py`, `scripts/281_validate_static_vs_dynamic.py`,
  `scripts/282_report_static_vs_dynamic.py`, `scripts/run_static_vs_dynamic.sh`, `tests/test_static_dynamic.py`, 이 문서.
- 본실험, gate 단계 모두 GPU를 쓰는 다른 프로세스가 없을 때만 시작한다(드라이버가 기다린다).

## 2. 공통 조건

- 모델·토큰화·생성 조건은 README 52절(LLaVA-NeXT, official 토큰화)과 53절(LLaVA-1.5)의 본실험과 같다. 기존 실행기
  (`scripts/222_eval_mt_gqa_main_v2.py`, `scripts/206_eval_llava15_mt_gqa_main.py`)를 고치지 않고 불러 모델 로딩, 프롬프트 생성, 픽셀 요청의 processor,
  `Server.recompute`(T1), `Server._decode`(T2–T3, greedy, 최대 16토큰), 채점(strict normalized EM)을 그대로 쓴다. batch 1.
- 이미지, 대화, 단계별 이미지 집합(gate 4장 / DEV 40장 / 본실험 398장)은 기존 본실험의 manifest와 같다. 실행 순서도 manifest 순서다.
- **T1**은 대화마다 한 번, 전체 토큰으로 픽셀부터 계산한다. 모든 arm이 같은 요청이므로 한 번 실행한 결과를 모든 arm이 함께 쓴다(내가 정한 것).
- **공통 이력**: T2–T3 프롬프트의 이력에는 모든 arm에 이 실행의 FullLoad 생성 답을 넣는다. 같은 요청에서 arm마다 프롬프트가 같아야 선택 집합을 비교할 수
  있기 때문이다. 기존 본실험은 방법마다 자기 답을 이력에 넣었다("자기 이력"). 이 차이를 보고서에 적는다. FullLoad arm은 공통 이력 = 자기 이력이다.
- **메모리 prefix**: 이미지의 첫 대화 T1 요청(본실험에서 store를 만든 요청과 같은 요청)의 cache에서 prefix K·V를 떼어 FullLoad store와 같은 바이트로
  GPU에 둔다(시스템 행·visual 행 모두 `.to(float16)`, visual 행은 token-major). 요청 cache에 쓸 때 `PrefixCache`가 bfloat16으로 바꾼다(SSD 경로와 같은 변환).
- **요청 cache**: `mmimpress.serve.PrefixCache`(SSD 경로의 cache). FullLoad는 모든 visual 행을 쓰고 mask를 두지 않는다(`LayerSelector`의 fullload와 같음).
  선택 arm은 layer마다 선택한 행과 separator 행만 원래 위치에 쓰고 나머지 visual 위치를 `bias_from_keep`으로 가린다
  (`PackedPrefixSelector._scatter_layer`의 `row_order="original"`과 같음). 위치는 원래 위치 그대로다.
- **유지 비율** r ∈ {50, 25, 10, 5}%. N = separator를 뺀 visual token 수(LLaVA-1.5는 576, LLaVA-NeXT는 이미지마다 다름). layer마다
  k = ceil(r·N / 100)개(정수 계산, r = 25에서 Ours의 `(N + 3) // 4`와 같음)의 visual token만 보인다. separator(LLaVA-NeXT의 행 구분 토큰)와 텍스트 토큰은 항상 보인다.

## 3. arm

| arm | 중요도 | 선택 |
|---|---|---|
| Dynamic-Q (`dynq`, 주 기준) | 현재 요청의 suffix 행(이미지 뒤 프롬프트 토큰 전체)이 각 visual token에 준 attention을 모든 head·모든 suffix 행에 대해 합친 값 | 요청마다, layer마다 상위 k |
| Dynamic-H (`dynh`, 보조) | HyperInfer 정의의 전체 head판: prefix 행(시스템 + 이미지)의 attention 열 합 + suffix 행의 attention 열 합, 모든 head | 요청마다, layer마다 상위 k |
| Static-history (`history`) | 그 대화의 T1 요청에서 Dynamic-Q와 같은 방식으로 구한 값(T1의 suffix 행) | layer마다 상위 k를 T1에서 정해 T2–T3에 그대로 재사용 |
| Static-image (`image`) | VisionZip image-only 중요도(Ours와 같은 코드: CLIP 끝에서 둘째 layer의 CLS attention, `visionzip_repack_order`) | 이미지마다 상위 k, 모든 layer 같은 집합 |
| Random (`random`) | 없음 | 이미지마다 고정된 무작위 순서의 앞 k개(seed = SHA256("1234:이미지 id")), 모든 layer 같은 집합 |
| FullLoad (`fullload`) | — | 100% |

- 중요도는 **모델이 그 요청에서 실제로 계산한 attention 확률**(eager attention 함수가 돌려준 값, 모델 dtype)을 float32로 합한 것이다
  (`AttentionColumns`: prefill의 첫 호출만 읽고 디코딩 단계는 읽지 않는다. 읽기만 하고 계산을 바꾸지 않는다).
- Dynamic 두 arm은 두 번 추론한다. 첫 추론은 전체 visual KV로 그 요청을 추론하는 것인데, 공통 이력에서는 그것이 FullLoad arm의 요청과 같은 요청이므로
  FullLoad arm의 prefill에서 attention을 읽는다(같은 요청을 한 번 더 돌리지 않는다. 내가 정한 것). 둘째 추론은 그 선택만 보이게 해서 답을 생성한다.
  fallback, head 투표, 임계값은 없다. 모든 head, 현재 요청, layer별 선택을 그대로 쓴다.
- Dynamic-H의 prefix 행 몫은 질문과 무관하므로 이미지의 첫 대화 T1 요청(전체 프롬프트를 계산하는 픽셀 요청)에서 읽어 그 이미지의 모든 요청에 쓴다
  (IMPRESS 이식본이 T1 통계를 저장해 재사용하는 것과 같은 구조). suffix 행 몫은 Dynamic-Q와 같은 값이다. 즉 Dynamic-H = prefix 행 몫 + Dynamic-Q.
  IMPRESS 이식본과 다른 점: head 0·1·2 대신 모든 head의 합, head별 top-k 투표·fallback 없음, suffix 몫을 float32 softmax 재계산이 아니라 모델이 낸
  확률에서 읽음, 앞 layer들의 선택이 반영된 상태가 아니라 전체 KV 추론의 상태에서 읽음(지시: 전체 visual KV로 먼저 추론).
- separator는 후보에서 뺀다(-inf, `impress_official`과 같음). 상위 k는 `torch.topk`. 동률은 `torch.topk`의 순서를 따른다.
- 비율이 다른 집합은 같은 순위의 앞부분이므로 포함 관계다(Random도 같은 무작위 순서의 앞부분).

gate 단계(4장, DEV 40장)에만 있는 arm:

| arm | 내용 |
|---|---|
| `{dynq,dynh,history,image,random}_r100` | 선택 경로로 모든 content 토큰을 선택(k = N) |
| `image_r25_self` | Static-image 25%, **자기 이력**(자기 답을 T3 프롬프트의 이력에 넣음) |
| `{…}_r25_nan` | 25% arm과 같은 선택. 선택되지 않은 토큰의 원본 K·V 행(메모리 prefix의 사본)을 NaN으로 바꾼 뒤 요청 |
| `dynq_r25_all` | Dynamic-Q 25%와 같은 선택. 모든 visual 행을 cache에 쓰고 mask로만 가림 |
| `t1_repeat`, `fullload_repeat`, `{…}_r25_repeat` | T1 / FullLoad / 25% arm의 두 번째 실행. 중요도와 선택도 두 번째 실행의 attention에서 다시 구한다 |

## 4. 측정

- (a) recall: followup 요청·layer마다 |정적 집합 ∩ 동적 집합| / k. 정적 = Static-history, Static-image, Random. 동적 = Dynamic-Q(주), Dynamic-H(보조).
  요청·layer 평균, layer별 값, attention 질량 기준 recall(동적 중요도를 content 토큰 전체에 대해 합한 값 중 정적 집합이 덮는 비율)을 적는다.
  참고로 동적 집합 자신이 덮는 비율(같은 k로 얻을 수 있는 최댓값)과 Dynamic-Q ∩ Dynamic-H / k도 적는다.
- 같은 이미지의 서로 다른 followup 요청 사이의 Dynamic-Q 집합 겹침 |A ∩ B| / k: 같은 대화의 T2–T3 쌍, 다른 대화의 쌍을 나눠 적는다.
  Dynamic-H와 Static-history(다른 대화의 T1 집합 사이)도 같은 방식으로 적는다.
- (b) 품질: arm × 비율의 followup EM, 턴별 EM. 짝지은 차이(이미지 단위 bootstrap 10,000회, seed 1234, 95% 백분위 구간):
  Static-image − Dynamic-Q, Static-history − Dynamic-Q, Static-image − Static-history, 각 arm − FullLoad, 각 arm − Random. 참고로 Dynamic-H − Dynamic-Q.
- recall의 구간도 이미지 단위 bootstrap이다.

## 5. gate (4장 → DEV 40장). FAIL이면 본실험을 시작하지 않고 보고한다

두 단계 모두, 두 모델 모두 아래를 통과해야 본실험을 시작한다. 한 gate라도 FAIL이면 그 뒤의 단계와 남은 모델을 시작하지 않는다(내가 정한 것).

| gate | 기준 |
|---|---|
| a. FullLoad = 기존 기록 | T1, T2, T3의 생성 토큰이 기존 본실험의 FullLoad 기록(LLaVA-NeXT: README 47절 v2 `runs/mt_gqa_main_v2_20261124T051939Z`, LLaVA-1.5: 45절 `runs/llava15_mt_gqa_main_20261120T165001Z`)과 모든 요청에서 같다 |
| b. r = 100% | `_r100` arm 다섯 개의 생성 토큰이 FullLoad와 모든 요청에서 같다 |
| c. 메모리 경로 = SSD 경로 | `image_r25_self`의 T2, T3 생성 토큰이 README 52절·53절의 Ours 기록(`runs/ours_uniform_mtgqa_{next,l15}_20261129T154231Z`)과 모든 요청에서 같다 |
| d. 가려진 KV를 쓰지 않음 | `_r25_nan` arm 다섯 개의 생성 토큰이 각 25% arm과, `dynq_r25_all`이 `dynq_r25`와 모든 요청에서 같다. 선택 경로의 모든 요청 뒤에 가려진 위치의 cache 행이 0이다 |
| e. 두 번 실행 동일 | `t1_repeat`, `fullload_repeat`, `_r25_repeat` 다섯 개의 생성 토큰이 첫 실행과 모든 요청에서 같다. 이미지의 메모리 prefix(비트), Static-image 순서, 중요도(T1의 prefix·suffix 몫, followup의 suffix 몫)가 두 실행에서 같다 |
| f. Dynamic-Q 중요도 = 모델의 attention | 두 번째 실행에서 decoder layer의 attention 모듈이 돌려준 가중치를 별도 hook으로 읽어 float64로 합한 값과, capture가 낸 값의 차이가 layer별 최댓값의 1e-4 이하(모든 요청, 모든 layer). T1의 두 몫에도 같은 기준. top-k 집합이 같은 요청 수는 기록만 한다 |
| g. 조건 | LLaVA-NeXT: 모든 요청의 토큰 id가 원본 LLaVA 토큰 id와 같다(official). 모든 대화의 T1 토큰이 기존 FullLoad 기록과 같다(gate a에 포함). 요청 수가 예상과 같다 |
| h. 테스트 | `python -m unittest discover -s tests`를 두 환경(transformers 4.57.6 / 5.13.1)에서 돌려 이 작업 전부터 있던 실패 목록(`docs/qwen3_mtgqa_baseline_failures.json`) 밖의 새 실패가 없다. `tests/test_static_dynamic.py`는 두 환경에서 모두 통과하고 skip이 없다 |

- gate h의 타이밍 의존 기존 테스트: `test_qwen3_v2.NoGroupingTests.test_selection_and_output_are_the_same`(`kv_prefetch='async'`)는 이 작업과 무관하게 가끔
  실패한다(README 62절, `docs/gpu_copy_contract.md` 9절 15항). 실패한 assertion이 읽기 호출 수 비교이고 읽기 바이트가 같을 때에 한해 새 실패로 세지 않고 기록한다
  (`scripts/278_validate_gpu_copy.py`의 판정 함수를 그대로 쓴다).
- 단위 테스트(`tests/test_static_dynamic.py`)가 보는 것: 작은 Llama decoder에서 capture = 모듈 hook = `output_attentions` = q·k로 직접 계산한 값,
  선택 경로 = 선택하지 않은 행을 cache에서 지운 것과 같은 토큰, 선택된 행에 NaN이 있으면 출력에 NaN이 나오는 대조 시험, FullLoad 경로 = 완전한 cache에서 디코딩한 것과 같은 토큰,
  k 계산, top-k·순서·무작위 선택, recall 계산, float16 → bfloat16 변환이 host와 GPU에서 같은 비트.
- 본실험 뒤의 확인(gate가 아니라 기록): 본실험 398장 전체에서 FullLoad 토큰 = 기존 기록인 요청 수, 요청 수, official 토큰 id.

## 6. 실행 순서

1. 테스트(gate h).
2. LLaVA-1.5 gate 단계(4장) → 판정 → DEV 단계(40장) → 판정. 이어서 LLaVA-NeXT 같은 순서(짧은 모델부터, 내가 정한 것).
3. 두 모델의 DEV 단계가 끝나면 본실험 예상 시간을 모델별로 적는다(`estimate.json`: DEV 단계에서 잰 T1 요청과 본실험 arm의 대화당 시간 × 4,061대화).
4. 본실험: LLaVA-1.5 → LLaVA-NeXT. 이미지 단위로 기록하고, 중단되면 같은 명령으로 그 이미지의 첫 요청부터 다시 한다.
5. 보고서(`scripts/282_report_static_vs_dynamic.py`).

드라이버 `scripts/run_static_vs_dynamic.sh <TAG>`는 스스로 분리되어 백그라운드에서 돌고, 같은 명령으로 이어서 돌릴 수 있다.
단계별 요청 수: gate 단계는 대화당 T1 2건 + followup 2턴 × 39 arm, 본실험은 대화당 T1 1건 + 2턴 × 21 arm
(gate 49대화 3,920건, DEV 378대화 30,240건, 본실험 4,061대화 174,623건, 모델마다).

## 7. 보고

- `results/static_vs_dynamic_<TAG>/report.md`, `arms.csv`(arm × 비율), `recall.csv`, `overlap.csv`(요청 사이 겹침), `paired.csv`, `report.json`.
- 그림 초안(PDF, PNG): 모델별 (a) recall 대 유지 비율, (b) EM 대 유지 비율(FullLoad는 수평선). 가로축 순서는 HyperInfer Fig. 4와 같은 50, 25, 10, 5%.
- 보고서에 적을 것: 공통 이력이 본실험의 자기 이력과 다르다는 점, gate 결과, 본실험 예상 시간과 실제 시간, 내가 정한 것.
- README에 새 절을 추가하고 commit·push한다.

## 8. 내가 정한 것 (지시문에 없던 결정)

1. T1은 대화마다 한 번 실행해 모든 arm이 함께 쓴다(모든 arm의 T1이 같은 요청이다). 기존 본실험은 방법마다 T1을 따로 실행했다.
2. Dynamic arm의 "전체 visual KV 추론"은 FullLoad arm의 요청 자체다(공통 이력에서 같은 프롬프트). 중요도는 프롬프트 prefill의 attention에서 읽고,
   생성한 토큰의 행은 넣지 않는다(선택은 생성 전에 정해진다).
3. N = separator를 뺀 visual token 수. k = ceil(r·N / 100)의 정수 계산.
4. Dynamic-H의 구체화(3절): 모든 head의 합 하나로 순위를 매기고 prefix 행 몫은 이미지의 첫 T1에서 읽는다.
5. Random은 이미지마다 한 무작위 순서의 앞 k개(비율 사이에 포함 관계).
6. attention 질량 기준 recall의 분모는 content 토큰 전체의 동적 중요도 합이다. 동적 집합 자신의 값을 함께 적는다.
7. 요청 사이 겹침은 같은 대화 쌍과 다른 대화 쌍으로 나눈다. Dynamic-H, Static-history의 겹침도 적는다.
8. "가려진 KV를 쓰지 않는다(NaN 주입)"의 방법(5절 gate d): 요청 cache의 가려진 행에 NaN을 직접 넣으면 가중치 0 × NaN = NaN이 되어 mask가 맞아도
   출력이 NaN이 된다. 그래서 (가) 원본 쪽의 선택되지 않은 행을 NaN으로 바꾸고(기존 SSD 경로의 NaN 검사와 같은 위치), (나) 가려진 cache 행이 0으로 남아 있는지 보고,
   (다) 모든 행을 쓰고 mask만 둔 arm과 출력이 같은지 본다.
9. gate f의 허용 오차 1e-4(float32 합과 float64 합의 차이)와, 별도 hook으로 읽는 방법.
10. gate 단계에만 두는 arm과 두 번째 실행의 범위(3절). 두 단계 모두 같은 arm을 돌린다.
11. gate FAIL 때 남은 모델도 시작하지 않는다. 모델 순서.
12. 본실험 예상 시간은 DEV 단계의 실측에서 계산해 본실험 전에 파일로 남긴다. 리허설에서 얻은 값은 실행 전에 따로 보고한다.
13. 생성 조건·채점·프롬프트는 기존 실행기의 함수를 그대로 부른다. 기존 본실험 기록과의 토큰 비교(gate a, c)가 그 확인이다.
14. 요청별 결과에는 생성 토큰, 답, 점수, 소요 시간만 남기고 선택 집합 자체는 저장하지 않는다. recall과 겹침은 실행 중에 계산해 요청·layer별 값으로 남긴다.
