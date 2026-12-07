## 8. 코드, 한계, 지시와 다르게 했거나 지시에 없던 것

### 추가한 코드 (기존 파일은 `docs/hyperinfer_port_contract.md`의 w행 외에는 수정하지 않았다)

- `mmimpress/qwen3/store_v2.py` — `write_official_store(probe_unit="query_head" | "kv_head")`, packed 파일의 layer별 구간(`packed_layer_ranges`, `read_packed_range`). 기본값은 59절의 함수를 그대로 부른다.
- `mmimpress/qwen3/serve_v2.py` — KV head 단위 T1 통계(`Turn1StatsKV`), selector(`Qwen3ImpressSelectorKV`, `Qwen3HyperInferSelectorKV`), `request_hyperinfer(probe_unit=…)`, Ours의 layer별 읽기(`PackedStreamSelector`, `request_ours(readahead="none" | "layer_stream", gpu_copy="non_blocking" | "blocking")`), NaN 검사(`LayerOrderGuard`).
- `scripts/270_eval_qwen3_mt_gqa_v2.py`(평가), `271_validate_qwen3_mt_gqa_v2.py`(gate), `272_report_qwen3_mt_gqa_v2.py`(보고), `scripts/run_qwen3_mtgqa_v2.sh`(드라이버). 59절의 `scripts/267–269`와 `mmimpress/qwen3/{runner,store,serve,vision}.py`는 수정 없이 불러 쓴다.
- `tests/test_qwen3_v2.py` — 단위 테스트 19개(transformers 4.57.6, 5.13.1 모두 통과).
- `docs/qwen3_mtgqa_v2_contract.md`(계약), `docs/hyperinfer_port_contract.md` w행(고침).

### 한계

- **ReComp와 FullLoad는 이 실행에서 재지 않았다.** 59절 실행(같은 날, 약 4시간 전)의 같은 이미지·대화·턴 기록과 짝지었다. 두 실행 사이의 변동은 DEV 40장에서 같은 구현을 다시 재어 확인했다(6절): FullLoad −0.7 ms [−2.0, +0.5], HyperInfer(이전 규칙) −0.3 ms [−1.4, +0.8], Ours(한 번 읽기) +0.6 ms [+0.5, +0.7], 생성 토큰은 세 방법 모두 100% 같음. 59절 기록과 짝지은 TTFT 차이·비율에는 이 정도의 실행 간 변동이 섞여 있다. Ours − HyperInfer만 같은 실행 안의 짝이다.
- **참고 행의 HyperInfer TTFT 차이(+2.4 ms, 비율 1.024)를 규칙 변경의 효과로 읽으면 안 된다.** 같은 세션에서 나란히 잰 DEV 40장에서는 새 규칙 − 이전 규칙이 +0.3 ms [−0.4, +0.9]였다. DEV 40장(본실험 398장에 포함됨)만 놓고 HyperInfer의 followup TTFT를 보면, 59절 실행의 DEV 단계 99.1 ms·본실험 단계 97.1 ms(이전 규칙), 이 실행의 DEV 단계 98.8 ms(이전 규칙)·99.1 ms(새 규칙)·본실험 단계 99.5 ms(새 규칙)다. 59절 본실험 단계의 HyperInfer만 같은 구현의 다른 측정보다 약 2 ms 낮았고, 참고 행의 차이는 대부분 이 단계 간 차이다(단계마다 함께 도는 arm 구성이 다르다: 59절 본실험 4 arm, 이 실행 본실험 2 arm, DEV 12·15 arm). 같은 40장에서 FullLoad는 60.5 / 60.0 / 59.8 ms(59절 DEV / 59절 본실험 / 이 실행 DEV), Ours(한 번 읽기)는 43.9 / 44.2 / 44.5 ms, Ours(layer별 읽기)는 이 실행 DEV 42.0 / 본실험 42.2 ms로 단계 간 차이가 1 ms 이내다. 같은 40장에서 이 실행 본실험 단계와 DEV 단계의 생성 토큰은 두 arm 모두 100% 같다.
- **GPU 복사 방식이 방법마다 다르다.** Ours(layer별 읽기)는 page-locked buffer에서 비동기 복사를 쓴다. FullLoad와 HyperInfer의 hook은 59절과 같이 blocking 복사를 쓴다(FullLoad의 hook 시간 약 25 ms의 대부분은 앞 layer의 GPU 계산이 끝나기를 기다린 시간이다). Ours에 FullLoad와 같은 blocking 복사를 쓰면 DEV 40장에서 TTFT가 42.0 → 53.3 ms였다(FullLoad 59.8 ms). 반대로 FullLoad에 비동기 복사를 넣은 경우는 재지 않았다. 따라서 Ours/FullLoad 비율에는 "읽는 양의 차이"와 "복사 방식의 차이"가 함께 들어 있다. HyperInfer는 선택 계산이 직전 layer의 출력을 필요로 하므로 layer마다 GPU 동기화가 원래 있다.
- **layer별 읽기의 이득이 작은 이유.** Ours가 읽는 양은 요청당 약 10.6 MB이고 읽기 시간은 3–4 ms다. layer별 읽기는 이 읽기를 계산과 겹치게 할 뿐이므로 줄일 수 있는 시간의 상한이 그 정도다(DEV 40장: −2.5 ms). 나머지 약 40 ms는 suffix를 36 layer에 통과시키는 계산이다.
- **probe로 쓴 KV head는 앞의 3개다.** 논문은 어느 KV head를 probe로 쓰는지 정하지 않는다. 다른 KV head 조합에서의 Jaccard·fallback 값은 재지 않았다.
- **이미지가 작다**(260–400 토큰, layer당 chunk 5–7개), NF4 양자화, eager attention, 단일 GPU(RTX 4090), SSD 1개 — 59절과 같은 한계다. 방법 간 TTFT 비율을 LLaVA 결과와 그대로 비교하면 안 된다.
- IMPRESS(새 규칙)는 DEV 40장에서만 쟀다. 본실험 표에는 IMPRESS 행이 없다.
- 커널의 장치 쓰기 카운터는 장치 전체 값이라 다른 프로세스의 쓰기도 들어 있다.

### 지시와 다르게 했거나 지시에 없던 것

1. **Ours(layer별 읽기)의 host → GPU 복사를 비동기 복사로 했다**(계약 9절 1번). LLaVA Ours의 hook과 같은 blocking 복사로 옮기면 한 번 읽기보다 느려졌기 때문이다(DEV 40장: blocking 53.3 ms, 한 번 읽기 44.5 ms, 비동기 복사 42.0 ms). blocking 방식은 옵션(`gpu_copy="blocking"`)으로 남기고 파일럿에서 나란히 쟀다. 세 방식의 생성 토큰·읽기 바이트는 같다(gate).
2. FullLoad·HyperInfer의 GPU 복사 방식은 바꾸지 않았다(위 한계).
3. 새 동작을 기존 파일의 옵션이 아니라 새 모듈(`store_v2.py`, `serve_v2.py`)의 옵션으로 넣었다. 기존 파일은 이전 실행들이 SHA-256으로 동결한 소스이기 때문이다. 새 함수는 기본값에서 기존 함수를 그대로 부른다.
4. 파일럿에 지시된 여섯 arm 외에 Ours(layer별 읽기, blocking GPU 복사)를 넣었다. gate용 arm 8개는 DEV 40장에서도 돌렸다(15 arm).
5. 날짜 간 변동은 FullLoad 외에 HyperInfer(이전 규칙)와 Ours(한 번 읽기)도 59절 실행의 DEV 40장 기록과 비교했다.
6. "T1 생성 토큰이 59절 실행의 기록과 같다"는 gate·DEV에서는 gate로 판정했고, 본실험에서는 이미지마다 대조해 5절에 적었다. Ours의 store가 59절 실행의 store와 같은 파일인지(SHA-256)도 함께 대조했다.
7. 본 실행 전에 임시 실행 디렉터리로 gate 4장 단계를 한 번 돌려 스크립트를 점검했다(결과에 쓰지 않았고 지웠다). 이때 1절 테스트 단계가 공개 함수 대조 테스트 2개를 GPU가 가려진 상태에서 skip하는 것을 발견해, 그 테스트들은 GPU가 보이는 상태로 돌리도록 고친 뒤 동결했다(skip 0).
8. 참고 행에 HyperInfer − ReComp를 더 넣었다.
