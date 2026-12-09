# 참고 확인: Dynamic-H 집합이 visual token 열의 어디에 있는가 (계약 밖, 4장)

본실험이 끝난 뒤(2026-12-09 UTC) 따로 한 읽기 전용 확인이다. 계약(`docs/static_vs_dynamic_contract.md`)과 gate의 대상이 아니고, 본실험의 수치를 바꾸지 않는다.

- 대상: gate 4장(n229548, n181355, n95369, n204894)의 첫 대화, T1 + T2 요청 하나씩. 모델마다 한 번 실행.
- 값: layer 평균. `Q` = Dynamic-Q 중요도, `H` = Dynamic-H 중요도(prefix 행 몫 + Q), `P` = prefix 행 몫만.
  - `prefix_share_of_H_mass`: content 토큰의 Dynamic-H 중요도 합 중 prefix 행 몫
  - `*_mean_pos`: 고른 토큰의 위치(0 = visual token 열의 처음, 1 = 끝) 평균. 무작위면 0.5
  - `*_frac_first_half`: 고른 토큰 중 앞쪽 절반에 있는 비율. `*_frac_first_576`(LLaVA-NeXT): 앞 576개(base image) 안에 있는 비율
  - `H_vs_prefix_only_overlap_r*`: Dynamic-H 집합과 prefix 행 몫만으로 고른 집합의 겹침 / k
- 실행: `PYTHONPATH=.:scripts python results/static_vs_dynamic_20261209T092601Z/supplement/dynh_position_check.py <l15|next>` (출력은 표준 출력)
- 파일: `dynh_position_l15.json`, `dynh_position_next.json`
