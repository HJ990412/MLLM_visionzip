# Qwen3-VL-8B × MT-GQA 본실험 보고 (qwen3_mtgqa_20261207T114138Z)

측정 보고이며 GO/NO-GO 판정은 두지 않는다.

## 요약

- 모델 `Qwen/Qwen3-VL-8B-Instruct` (revision `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`), NF4 / eager attention, transformers 4.57.6. MT-GQA 398장 / 4,061대화 × 3턴, 네 방법을 한 실행에서 대화마다 순서를 돌려 가며 실행 (48,732요청).
- followup EM: ReComp 64.00 / FullLoad 64.01 / HyperInfer 61.86 / Ours 59.36.
- followup TTFT 평균 (ms): ReComp 111.5 / FullLoad 60.0 / HyperInfer 97.3 / Ours 44.3.
- TTFT 비율: Ours/HyperInfer 0.455, Ours/FullLoad 0.737, Ours/ReComp 0.397, HyperInfer/FullLoad 1.622.
- HyperInfer: fallback 비율 7.0% (layer·요청 평균), 평균 Jaccard 0.440, prefetch로 채운 비율 98.6%.

## 1. 결과 표

이미지당 visual token 수 N: 최소 260 / 중앙 280 / 평균 282.7 / 최대 400 (min/max pixels = 262,144 / 1,048,576: 256–1024 토큰 범위).

| 방법 | followup EM | T1 EM | T2 EM | T3 EM | TTFT 평균 (ms) | p50 | p95 | SSD MB/followup | 읽기 호출/followup | T1 TTFT 평균 (ms) |
|---|---|---|---|---|---|---|---|---|---|---|
| ReComp | 64.00 | 61.98 | 64.20 | 63.80 | 111.5 | 108.9 | 127.1 | 0.00 | 0.0 | 108.9 |
| FullLoad | 64.01 | 61.98 | 64.15 | 63.88 | 60.0 | 58.8 | 64.5 | 42.01 | 72.0 | 108.9 |
| HyperInfer | 61.86 | 61.98 | 61.31 | 62.40 | 97.3 | 96.6 | 99.5 | 40.51 | 324.5 | 108.9 |
| Ours | 59.36 | 61.98 | 59.15 | 59.57 | 44.3 | 44.2 | 45.7 | 10.62 | 1.0 | 108.9 |

- followup = T2, T3. EM은 정규화(소문자, 구두점 제거, a/an/the 제거) 후 정답과 완전 일치. T2–T3는 각 방법 자신의 생성 이력을 쓴다.
- T1 TTFT는 store를 만들기 위한 capture가 붙지 않은 T1 요청만의 평균이다(모든 방법이 픽셀부터 계산).
- SSD MB/followup, 읽기 호출/followup은 요청 안에서 실제로 한 `pread`/`preadv`의 합이다(page cache를 비운 뒤). ReComp는 store를 읽지 않는다.

## 2. 짝지은 차이 (이미지 단위 paired bootstrap 10,000회, seed 1234, 95% CI)

| 비교 (A − B) | followup EM 차이 (pp) [95% CI] | TTFT 차이 (ms) [95% CI] | TTFT 비율 A/B [95% CI] |
|---|---|---|---|
| Ours − HyperInfer | -2.50 [-3.43, -1.64] | -53.1 [-53.3, -52.9] | 0.455 [0.454, 0.455] |
| Ours − FullLoad | -4.65 [-5.64, -3.71] | -15.8 [-16.0, -15.5] | 0.737 [0.734, 0.740] |
| Ours − ReComp | -4.64 [-5.60, -3.71] | -67.3 [-68.2, -66.5] | 0.397 [0.394, 0.399] |
| HyperInfer − FullLoad | -2.15 [-2.86, -1.42] | +37.3 [+37.0, +37.6] | 1.622 [1.614, 1.629] |

- 같은 (대화, 턴)의 두 방법 요청을 짝지었고, 398장을 복원 추출해 요청 평균을 다시 계산했다.

## 3. HyperInfer 세부

| 항목 | 값 |
|---|---|
| fallback 비율 (layer·요청 평균) | 7.0% |
| 평균 Jaccard (probe head 3개의 상위 25% 집합, layer·요청 평균) | 0.440 |
| prefetch로 채운 비율 (layer 1 이후 사용 집합 중) | 98.6% |
| K·V chunk 읽기 비율 | 70.1% |
| prefetch로 읽은 양 / 읽고 쓰지 않은 양 / 동기로 읽은 양 (MB/followup) | 35.34 / 4.722 / 2.42 |
| layer당 계산 시간 (ms) | 1.60 |
| 선택 계산 / 빠진 KV 동기 읽기 / GPU 적재 / hook 합계 (ms, 요청 평균) | 12.9 / 1.4 / 4.7 / 56.7 |
| 멈춘 뒤 시작한 읽기 | 0 (작업 284,270개) |

layer별 (followup 요청 평균):

| layer | Jaccard | fallback | K·V chunk 읽기 | prefetch 채움 | 계산 시간 (ms) |
|---|---|---|---|---|---|
| 0 | 0.232 | 96% | 98.8% | — | — |
| 1 | 0.364 | 14% | 83.3% | 99.8% | 1.73 |
| 2 | 0.460 | 0% | 65.5% | 99.7% | 1.58 |
| 3 | 0.446 | 0% | 60.5% | 99.9% | 1.78 |
| 4 | 0.472 | 0% | 58.4% | 99.9% | 1.59 |
| 5 | 0.423 | 0% | 59.4% | 99.9% | 1.57 |
| 6 | 0.432 | 0% | 70.4% | 99.4% | 1.58 |
| 7 | 0.390 | 2% | 57.6% | 99.1% | 1.58 |
| 8 | 0.446 | 0% | 67.8% | 98.7% | 1.57 |
| 9 | 0.329 | 21% | 72.0% | 92.4% | 1.57 |
| 10 | 0.345 | 10% | 74.6% | 95.1% | 1.56 |
| 11 | 0.439 | 0% | 78.8% | 99.5% | 1.58 |
| 12 | 0.285 | 70% | 91.6% | 95.0% | 1.60 |
| 13 | 0.465 | 0% | 53.2% | 100.0% | 1.60 |
| 14 | 0.379 | 1% | 77.8% | 96.6% | 1.81 |
| 15 | 0.527 | 0% | 64.0% | 99.9% | 1.58 |
| 16 | 0.457 | 0% | 53.9% | 99.8% | 1.57 |
| 17 | 0.405 | 0% | 69.9% | 98.7% | 1.57 |
| 18 | 0.489 | 0% | 62.5% | 99.9% | 1.57 |
| 19 | 0.506 | 0% | 56.2% | 99.8% | 1.56 |
| 20 | 0.527 | 0% | 64.5% | 99.2% | 1.57 |
| 21 | 0.478 | 0% | 74.5% | 99.0% | 1.58 |
| 22 | 0.610 | 0% | 59.8% | 99.8% | 1.58 |
| 23 | 0.533 | 0% | 62.1% | 99.5% | 1.60 |
| 24 | 0.589 | 0% | 67.6% | 99.9% | 1.64 |
| 25 | 0.460 | 0% | 75.2% | 100.0% | 1.67 |
| 26 | 0.364 | 5% | 75.1% | 99.1% | 1.58 |
| 27 | 0.423 | 0% | 67.3% | 99.9% | 1.58 |
| 28 | 0.500 | 0% | 71.9% | 99.8% | 1.58 |
| 29 | 0.320 | 30% | 84.0% | 97.5% | 1.58 |
| 30 | 0.544 | 0% | 76.8% | 99.8% | 1.57 |
| 31 | 0.455 | 0% | 82.7% | 99.6% | 1.58 |
| 32 | 0.420 | 0% | 69.7% | 99.7% | 1.58 |
| 33 | 0.493 | 0% | 79.0% | 98.8% | 1.61 |
| 34 | 0.407 | 2% | 78.0% | 99.4% | 1.61 |
| 35 | 0.420 | 0% | 57.6% | 99.9% | 1.69 |

## 4. 확인 항목 (본실험 전체)

- T1 생성 토큰이 네 방법에서 같은 대화: 4,061 / 4,061.
- store를 디스크에서 다시 읽어 조립한 KV = 그 store를 만든 forward의 KV (비트 일치): 398 / 398장 (store 3종 모두).
- Ours store의 K·V 행 = FullLoad store의 같은 토큰 행 (비트 일치): 398 / 398장.
- followup 생성 토큰이 ReComp와 같은 비율: FullLoad 98.93%, HyperInfer 87.04%, Ours 80.68% (각 방법 자신의 이력 기준).
- store 크기 (이미지당 평균): FullLoad 44.8 MB, HyperInfer 47.6 MB (probe key 사본 포함), Ours 13.5 MB. 쓰기 시간 평균 71 / 105 / 17 ms (TTFT 밖).
- Ours의 packed 읽기(preadv 1회): 평균 3.19 ms, p95 4.01 ms, 20 ms 초과 0.06%.

## 5. gate (본실험 전)

- 기존 테스트 (transformers 4.57.6): 1081개 실행, 실패 5개 — 모두 이 작업 전부터 있던 실패(5개 목록), 새 실패 0개 → **PASS**
- 기존 테스트 (transformers 5.13.1): 1099개 실행, 실패 5개 — 모두 이 작업 전부터 있던 실패(5개 목록), 새 실패 0개 → **PASS**
- 선택 로직 대조 (`tests/test_qwen3_port.py`, 공개 코드 checkout `91df7a2`): 25개 실행, skip 0개 + 공유 함수 대조 테스트 20개 → **PASS**

| gate | 4장 (49대화) | DEV 40장 (378대화) |
|---|---|---|
| SSD에서 조립한 KV = 같은 프롬프트 forward의 KV (비트 일치, store 3종) | **PASS** (store 12, 불일치 0) | **PASS** (store 120, 불일치 0) |
| Ours: 모든 layer k = ceil(0.25·N) | **PASS** (이미지 4, 불일치 0) | **PASS** (이미지 40, 불일치 0) |
| Ours: store의 K·V 행 = FullLoad store의 같은 토큰 행 (비트 일치) | **PASS** (이미지 4, 불일치 0) | **PASS** (이미지 40, 불일치 0) |
| Ours: 선택이 질문과 무관 (다른 대화의 T1 forward에서 다시 계산) | **PASS** (이미지 4, 질문이 다른 경우 4, 중요도 비트까지 같음 4) | **PASS** (이미지 40, 질문이 다른 경우 40, 중요도 비트까지 같음 40) |
| Ours: 동기 = 비동기 (토큰, 읽기 바이트·호출) | **PASS** (요청 147, 불일치 0) | **PASS** (요청 1134, 불일치 0) |
| Ours: 두 번 실행 동일 | **PASS** (요청 147, 불일치 0) | **PASS** (요청 1134, 불일치 0) |
| HyperInfer: 유지 100% = 같은 store의 FullLoad loader | **PASS** (요청 147, 불일치 0) | **PASS** (요청 1134, 불일치 0) |
| HyperInfer: prefetch 끔 ≡ IMPRESS (토큰, 선택, 바이트, 읽기 호출) | **PASS** (요청 147, 불일치 0) | **PASS** (요청 1134, 불일치 0) |
| HyperInfer: 출력·선택 = 같은 세션의 IMPRESS | **PASS** (요청 147, 불일치 0) | **PASS** (요청 1134, 불일치 0) |
| HyperInfer: 읽지 않은 KV를 쓰지 않음 (NaN 주입) | **PASS** (요청 98, 읽지 않고 쓴 행 0, NaN이 남아 있던 요청 98) | **PASS** (요청 756, 읽지 않고 쓴 행 0, NaN이 남아 있던 요청 756) |
| HyperInfer: 계산이 끝난 뒤 새 읽기를 시작하지 않음 | **PASS** (작업 13720, 멈춘 뒤 시작한 읽기 0) | **PASS** (작업 105840, 멈춘 뒤 시작한 읽기 0) |
| HyperInfer: 두 번 실행 동일 | **PASS** (요청 147, 불일치 0) | **PASS** (요청 1134, 불일치 0) |
| T1 생성 토큰이 네 방법에서 같음 | **PASS** (대화 49, 불일치 0) | **PASS** (대화 378, 불일치 0) |
| T1 생성 토큰이 gate용 arm까지 모두 같음 | **PASS** (대화 49, 불일치 0) | **PASS** (대화 378, 불일치 0) |
- FullLoad의 생성 토큰 = ReComp (4장, followup 98요청): 95건 일치 (96.94%). 이력이 같은 97요청 안에서는 97.94%. (보고 항목)
- FullLoad의 생성 토큰 = ReComp (DEV 40장, followup 756요청): 747건 일치 (98.81%). 이력이 같은 752요청 안에서는 98.94%. (보고 항목)
- 본실험 진입 판정: **PASS** ({'tests': 'PASS', 'logic': 'PASS', 'gate': 'PASS', 'dev': 'PASS'})

## 6. 실행 기록

- 본실험 프로세스 시작 횟수: 1, 완료 2026-12-07T13:58:13Z.
- 장치 쓰기량(커널의 장치 전체 카운터, 다른 프로세스 포함): 본실험 구간 48.8 GB, 실행 전체(gate·DEV 포함) 60.5 GB. 본실험 전 예상: 46.2 GB, 1.7시간.
- 계약 `docs/qwen3_mtgqa_contract.md` SHA-256 `72b2283f6b3acc9d1bf579c9e6fda30b59d25973cf01868b979d685f405ffa79`, config SHA-256 `f9417b2244d0d2166bc8d14b1ee4169649d2819a8911bfb18d92ff76b440bea3`.

## 7. 코드, 한계, 지시와 다르게 했거나 지시에 없던 것

### 추가한 코드 (기존 파일은 원본 대조표 문서에 w행을 추가한 것 외에는 수정하지 않았다)

- `mmimpress/qwen3/runner.py` — 모델 로드(NF4 / eager), 프롬프트, 픽셀 요청(ReComp와 모든 T1), cache-hit 디코드.
- `mmimpress/qwen3/store.py` — native BF16 store 3종(raster / IMPRESS 배치 / packed)과 reader.
- `mmimpress/qwen3/serve.py` — FullLoad, Ours, IMPRESS, HyperInfer 요청. selector는 `mmimpress/impress_official.py`, `mmimpress/hyperinfer_v2.py`의 하위 클래스.
- `mmimpress/qwen3/vision.py` — image-only VisionZip 중요도(Qwen3-VL ViT).
- `scripts/266_qwen3_stage0.py`(0단계), `267_eval_qwen3_mt_gqa.py`(평가), `268_validate_qwen3_mt_gqa.py`(gate), `269_report_qwen3_mt_gqa.py`(보고), `scripts/run_qwen3_mtgqa.sh`(드라이버).
- `tests/test_qwen3_port.py` — 단위 테스트 25개.
- `docs/qwen3_mtgqa_contract.md`(계약), `docs/qwen3_mtgqa_baseline_failures.json`(이 작업 전부터 있던 테스트 실패 목록), `docs/hyperinfer_port_contract.md` w행(GQA 적응).

### 한계

- **이미지가 작다.** 이 설정에서 이미지당 visual token은 260–400개(평균 약 283개)이고 layer당 chunk는 5–7개다. LLaVA-NeXT(약 2,200 토큰, 35 chunk)와는 읽기량과 계산량의 비율이 다르다. HyperInfer의 prefetch가 layer 계산 시간 안에 예측 chunk를 거의 다 읽는 것은 이 크기에서의 결과다.
- **요청당 고정 비용의 비중이 크다.** suffix만 계산하는 prefill도 36 layer를 지나야 하므로(NF4에서 약 40 ms) 저장 KV를 읽는 방법들의 TTFT 하한이 그 근처다. 방법 간 TTFT 비율을 LLaVA 결과와 그대로 비교하면 안 된다.
- **NF4 양자화, eager attention, 단일 GPU(RTX 4090), SSD 1개.** 다른 정밀도·장치에서의 값이 아니다.
- **SSD 절전 복귀 지연.** 이 SSD는 약 80 ms 이상 쉰 뒤의 첫 읽기에 40–65 ms가 더 걸린다. 요청 직전의 fsync(LLaVA 실행과 같은 절차)로 측정 요청은 이 지연을 받지 않는다. 요청 사이가 길게 비는 서비스 환경이라면 저장 KV를 읽는 세 방법 모두 첫 읽기에 그만큼 더 걸릴 수 있다.
- **prefix KV는 다른 요청의 forward와 비트 일치하지 않는다**(BF16, suffix 길이에 따라 마지막 비트가 다름). 그래서 FullLoad의 생성 토큰이 ReComp와 100% 같지는 않고, 일치율을 보고했다.
- IMPRESS는 DEV 40장에서만 쟀다. 본실험 표에는 IMPRESS 행이 없다.
- 커널의 장치 쓰기 카운터는 장치 전체 값이라 다른 프로세스의 쓰기도 들어 있다. SMART는 root 권한이 없어 읽지 못했다.

### 지시와 다르게 했거나 지시에 없던 것

1. `<|vision_end|>`를 prefix의 "항상 읽는 구분 토큰"으로 두었다(LLaVA의 줄바꿈 토큰과 같은 취급). Ours는 k = ceil(0.25·N)개 이미지 토큰에 더해 이 토큰 1개를 저장·사용한다.
2. "SSD에서 조립한 KV = 같은 프롬프트의 일반 forward KV(비트 일치)"는 그 store를 만든 T1 forward의 KV와 비교했다(위 한계의 이유).
3. T1 TTFT 평균에서 store capture가 붙은 T1 요청(이미지당 3건)을 뺐다.
4. gate용 arm 8개를 DEV 40장에서도 돌렸다(12 arm). 본실험은 네 arm이다.
5. LLaVA 두 모델의 layer별 값은 같은 DEV 40장의 raw 기록에서 같은 식으로 다시 계산했다(기존 보고서의 본실험 값이 아님).
6. 재시작 단위를 이미지로 했다(LLaVA 실행은 대화 단위).
7. 프로세스 시작 때 기록하지 않는 예열 요청을 넣었다.
8. `tests/test_qwen3_port.py`는 transformers 5.13.1 환경에서도 통과한다(실행 환경은 4.57.6).

