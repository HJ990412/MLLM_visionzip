## 8. 코드, 한계, 60절 실행과 다른 점

### 왜 다시 쟀나

- 60절 실행(`runs/qwen3_mtgqa_v2_20261207T155319Z`)은 Ours(layer별 읽기)의 hook에만 non-blocking GPU 복사를 썼다. 지시에 없던 선택이었다.
- LLaVA 실험에서는 FullLoad와 Ours가 모두 blocking 복사(`Tensor.to(device)`)였고, Qwen3의 FullLoad·HyperInfer도 blocking 복사다. 따라서 60절의 Ours 행은 같은 표의 다른 방법과도, LLaVA의 Ours와도 조건이 달랐다.
- 이 실행은 Ours의 복사를 LLaVA와 같은 blocking 복사로 두고 60절의 절차(gate 4장 → DEV 40장 → 본실험)를 처음부터 다시 했다. 그 밖의 것은 60절과 같다.

### 추가한 코드 (기존 파일은 수정하지 않았다)

- `scripts/273_eval_qwen3_mt_gqa_v3.py`(평가), `274_validate_qwen3_mt_gqa_v3.py`(gate), `275_report_qwen3_mt_gqa_v3.py`(보고), `scripts/run_qwen3_mtgqa_v3.sh`(드라이버). 60절의 `scripts/270–272`에서 Ours의 복사 방식(`gpu_copy="blocking"`), arm 구성(non-blocking arm 없음, 14 arm), gate 한 줄(layer별 읽기 arm이 모두 blocking 복사로 실행됨), 60절 참고 행만 바꾼 것이다.
- `mmimpress/qwen3/store_v2.py`, `mmimpress/qwen3/serve_v2.py`, `tests/test_qwen3_v2.py`는 60절 실행의 파일 그대로다(`gpu_copy="blocking"`은 이미 있던 옵션).
- `docs/qwen3_mtgqa_v3_contract.md`(계약).

### 한계

- **ReComp와 FullLoad는 이 실행에서 재지 않았다.** 59절 실행의 같은 이미지·대화·턴 기록과 짝지었다. 실행 간 변동은 DEV 40장에서 같은 구현을 다시 재어 확인했다(6절): 59절 실행과는 FullLoad +0.2 ms [−1.2, +1.6], HyperInfer(이전 규칙) +1.8 ms [+0.2, +3.4], Ours(한 번 읽기) +0.5 ms [+0.4, +0.6], 60절 실행과는 HyperInfer(새 규칙) +0.1 ms [−0.7, +0.9], Ours(layer별 읽기, blocking 복사) +0.7 ms [+0.2, +1.3]. 생성 토큰은 다섯 비교 모두 100% 같다. 59절 기록과 짝지은 TTFT 차이·비율에는 이 정도의 실행 간 변동이 섞여 있다. Ours − HyperInfer만 같은 실행 안의 짝이다.
- **Ours/FullLoad 비율은 같은 세션에서 잰 DEV 40장 값도 함께 봐야 한다.** 본실험 표의 0.906은 이 실행의 Ours와 59절 실행의 FullLoad를 짝지은 값이다. DEV 40장에서 같은 세션에 나란히 잰 값은 Ours(layer별 읽기) 54.0 ms / FullLoad 60.7 ms, 차이 −6.7 ms [−8.0, −5.5], 비율 0.890 [0.870, 0.908]이다.
- **본실험의 HyperInfer TTFT는 60절 기록보다 1.3 ms 길다**(101.0 / 99.7 ms, [+0.9, +1.7], 비율 1.013). 구현·store·생성 토큰이 같으므로(토큰 100% 일치) 실행 간 변동이다. DEV 40장에서는 같은 비교가 +0.1 ms [−0.7, +0.9]였다.
- **Qwen3에서는 layer별 읽기가 한 번 읽기(59절)보다 느리다.** DEV 40장에서 같은 세션에 나란히 잰 값은 layer별 읽기 54.0 ms, 한 번 읽기 44.4 ms, 차이 +9.6 ms [+9.2, +10.2](비율 1.217)이고, 본실험에서 59절 기록과 짝지은 차이는 +10.1 ms [+10.0, +10.3](비율 1.229)다. 생성 토큰과 읽는 바이트는 같다. hook 시간이 21.4 ms다(FullLoad의 hook은 같은 세션에서 26.1 ms). blocking 복사에서는 layer마다 hook이 앞 layer의 GPU 계산이 끝나기를 기다린다. 한 번 읽기는 계산 시작 전에 KV를 모두 올려 두므로 이 대기가 없다. Ours가 읽는 양은 요청당 약 10.6 MB(읽기 3–4 ms)라서, 읽기를 계산과 겹쳐 얻는 시간보다 layer마다 기다리는 시간이 더 크다. LLaVA-NeXT × MT-GQA에서는 Ours가 읽는 양이 요청당 약 308 MB여서 같은 방식(layer별 읽기 + blocking 복사)이 한 번 읽기보다 71 ms 빨랐다(DEV 40장: 218.9 → 147.8 ms, `results/mt_gqa_async_20261116T081635Z`).
- **probe로 쓴 KV head는 앞의 3개다.** 논문은 어느 KV head를 probe로 쓰는지 정하지 않는다. 다른 KV head 조합에서의 Jaccard·fallback 값은 재지 않았다.
- **이미지가 작다**(260–400 토큰, layer당 chunk 5–7개), NF4 양자화, eager attention, 단일 GPU(RTX 4090), SSD 1개 — 59절과 같은 한계다. 방법 간 TTFT 비율을 LLaVA 결과와 그대로 비교하면 안 된다.
- IMPRESS(새 규칙)는 DEV 40장에서만 쟀다. 본실험 표에는 IMPRESS 행이 없다.
- 커널의 장치 쓰기 카운터는 장치 전체 값이라 다른 프로세스의 쓰기도 들어 있다.

### 60절 실행과 다른 점, 지시에 없어서 정한 것

1. **Ours(layer별 읽기)의 host → GPU 복사가 blocking 복사다**(사용자 지시: LLaVA와 똑같이). 세 방법(FullLoad, HyperInfer, Ours)의 복사 방식이 같다.
2. **HyperInfer도 다시 쟀다.** 구현은 60절과 같다. "두 arm을 한 실행에서 대화마다 번갈아 돌린다"를 지키기 위해서다. 60절의 HyperInfer 기록과의 차이는 같은 구현의 실행 간 변동이며 참고 행에 적었다.
3. **gate 4장과 DEV 40장도 다시 돌렸다.** 60절의 gate는 non-blocking arm을 기준으로 판정했으므로 blocking arm을 기준으로 다시 판정했다. non-blocking arm은 넣지 않았다.
4. 60절의 "지시와 다르게 했거나 지시에 없던 것" 가운데 3–8번(새 모듈, 추가 파일럿 arm, 실행 간 변동 비교, T1 대조, 참고 행의 HyperInfer − ReComp)은 이 실행에도 그대로다.
5. 본 실행 전에 임시 실행 디렉터리로 gate 4장 단계를 한 번 돌려 새 스크립트(273–275)를 점검했다(결과에 쓰지 않았고 지웠다).
