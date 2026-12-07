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
