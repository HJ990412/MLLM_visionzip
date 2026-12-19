# Storage-aware Visual KV Reuse for Multi-turn MLLM Serving

LLaVA-NeXT의 image-prefix Visual KV를 첫 요청에서 한 번 만들고 SSD에 저장한 뒤,
후속 요청에서 필요한 연속 prefix만 읽어 vision recomputation과 SSD traffic을 줄이는
실험 구현이다. 현재 경로는 calibration question이나 온라인 selector 없이
Vision Encoder의 image-only saliency로 KV를 한 번 재배치하고, cache-hit 요청에서는
각 layer의 physical first-k chunk를 순차적으로 읽는다.

- 모델: `llava-hf/llava-v1.6-vicuna-7b-hf`, 4-bit NF4, eager attention
- 저장 단위: 64-token chunk, separator KV sidecar
- 주요 데이터: GQA 40 images / 240 questions, VisDial v1.0 100 dialogs × 10 turns
- 주요 지표: request 시작부터 first output token CUDA synchronization까지의 end-to-end TTFT
- 환경: `conda activate mllm_ft` (torch 2.5.1, transformers 4.57.6), RTX 4090 24GB

핵심 구현은 `mmimpress/store.py`, `mmimpress/serve.py`, `mmimpress/piggyback.py`에,
실험·분석은 `scripts/`, 검증된 표와 raw-derived artifact는 `results/`에 있다.

## SparseVLM-based QA-Select25 SSD baseline (2026-09-20)

Ours의 image-only repacked Prefix25와 같은 nominal 25%에서 비교하는 main baseline을
추가했다. QA-Select25는 Turn 1의 normal pixel inference에서 original/raster Visual-KV,
visual hidden state, first 3 probe-head K를 piggyback 저장한다. 이후 각 질문마다 현재
text raters와 layer별 rater-to-visual Q/K attention으로 spatial token의 정확히 25%를
고르고, 해당 token이 속한 64-token SSD chunk만 읽어 scatter/mask한다. SparseVLM의
`select_raters`, `rater_visual_scores_from_qk(head_reduce="mean")`, `select_topk`를
재사용하지만 adaptive budget, recycling/merging, diversity, calibration, IMPRESS
Jaccard voting/full-layer fallback은 사용하지 않는다.

격리된 GQA 40 images / 240 questions 결과다. Accuracy는 전체 질문, 나머지는
cache-hit Turns 2–6 평균이다.

| Method | Accuracy | TTFT | Nominal KV | Logical kept | Actual SSD | SSD ratio | Selector | Touched chunks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ReComp | 62.50% | 516.50 ms | — | — | 0.00 MB | 0.00% | 0.00 ms | — |
| FullLoad | 62.50% | 650.73 ms | 100% | 100% | 1165.07 MB | 100.00% | 0.00 ms | 100.00% |
| **QA-Select25** | **60.00%** | 903.46 ms | 25% | 25% | 1196.50 MB | 102.72% | 112.52 ms | 96.36% |
| **Ours25** | **57.92%** | **258.97 ms** | 25% | 26.28% | **306.08 MB** | **26.28%** | **0.20 ms** | **24.28%** |

QA는 Ours보다 accuracy가 +2.08 pp 높지만 TTFT는 +644.49 ms, 3.49×이고, probe와
분산 chunk 때문에 logical 25%임에도 FullLoad보다 2.72% 더 많은 SSD bytes를 읽었다.
200개 cache-hit request의 400개 within-image 질문쌍은 모두 다른 selected-token set을
보였고 layer-macro mean Jaccard는 0.7334였다. Ours는 질문마다 같은 first-k prefix,
query-scoring 0, layer당 contiguous run 1을 유지했다.

재현 runner는 `scripts/49_eval_query_aware_baseline.py`, artifact 보호는
`scripts/50_protect_query_aware_artifacts.py`, fail-closed 최종 보고서는
`scripts/51_report_query_aware_baseline.py`다. 27개 run-level gate, 전체 196개 CPU
test, 기존 13,120개 run/result artifact의 before/after hash가 통과했다. 정확한 1–20
분석, per-layer selection/Jaccard, raw timing과 hashes는
[`results/query_aware_baseline/gqa40_240_final/`](results/query_aware_baseline/gqa40_240_final/)에
있다. 이 단계에서는 MT-GQA-reconstructed, ConvBench, VisDial full rerun을 수행하지
않았다.

### Chunk-aligned follow-up: QA-Chunk25

같은 query-aware score를 token 단위가 아니라 SSD chunk 단위로 집계해 Ours25와
동일한 chunk 수만 읽는 QA-Chunk25도 평가했다. 동일한 GQA 40 images / 240
questions에서 QA-Chunk25는 accuracy 58.33%, cache-hit TTFT 439.31 ms,
348.06 MB/request를 기록했다. QA-Token25보다 I/O locality와 TTFT가 크게 개선됐지만,
Ours25(57.92%, 253.72 ms, 306.08 MB)보다 accuracy는 +0.41 pp, TTFT는
+185.59 ms였다. 상세 결과와 검증은
[`results/query_aware_chunk_baseline/gqa40_240_20260919T155349Z/`](results/query_aware_chunk_baseline/gqa40_240_20260919T155349Z/)에 있다.

## 1. Calibration-free ImageOnly VisionZip repack + Prefix (2026-09-11)

Vision Encoder penultimate layer의 CLS-to-patch attention을 head 방향으로 합산해
image-only saliency를 만들고, real patch만 stable descending sort한 하나의 global
permutation을 모든 LLM KV layer에 동일하게 적용했다. Separator는 normal budget에서
제외해 physical tail에 stable 배치하고 `sep_kv.bin` sidecar로 항상 읽는다. 최종
경로는 fresh raster KV를 SSD에 쓴 뒤 다시 읽어 바꾸는 방식이 아니라, prefix KV가
메모리에 있을 때 permutation한 뒤 최종 layout으로 한 번만 쓰는 direct-write다.
온라인 요청은 score/static/diversity 계산 없이 각 layer의 physical first-k chunk만
읽는다.

동일 GQA 40 images / `questions[4:10]` 240 questions, schema-v2 true TTFT, cold page
cache, 64-token chunk 조건 결과다. 서로 다른 run 사이 절대 latency 변동이 있으므로
각 arm의 raw 값과 함께 같은 VisionZip run의 FullLoad 대비 감소율을 사용한다.

| Layout / retrieval | Calib Q | Accuracy | True TTFT | SSD read | preads | Selector |
|---|---:|---:|---:|---:|---:|---:|
| Raster / FullLoad | 0 | 62.08% | 782.11 ms | 1165.073 MB | 64 | - |
| Pixel recomputation / **ReComp** (historical schema-v2) | - | **62.50%** | **503.81 ms** | **0.000 MB** | **0** | - |
| Raster / Prefix25 | 0 | 2.92% | 289.06 ms | 306.079 MB | 65 | 0.210 ms |
| Morton / Prefix25 | 0 | 2.92% | 289.24 ms | 306.079 MB | 65 | 0.226 ms |
| Calib4 importance legacy / Prefix25 | 4 | 60.42% | **262.16 ms** | 306.079 MB | 65 | 0.194 ms |
| **VisionZip image-only / Prefix25** | **0** | **57.92%** | **284.74 ms** | **306.079 MB** | **65** | **0.212 ms** |
| VisionZip image-only / Prefix50 | 0 | 60.00% | 460.86 ms | 603.875 MB | 65 | 0.331 ms |
| Calib4 separator-tail matched / Prefix25 | 4 | 60.83% | 290.44 ms | 306.079 MB | 65 | 0.208 ms |

ReComp는 보존된 calib4 run의 원시 240행을 재사용했다. 이미지·질문·gold·순서와
index/workload hash, 모델·decoding·schema-v2 TTFT 조건이 모두 일치한다. ReComp는
pixel부터 매 요청 재계산하므로 KV-store read와 pread가 모두 0이고, SSD cold-cache와
separator policy는 적용 대상이 아니다. ImageOnly Prefix25는 ReComp보다 accuracy가
4.58 pp 낮지만 TTFT는 43.48% 짧고, Prefix50은 accuracy가 2.50 pp 낮지만 TTFT는
8.53% 짧다. 다만 ReComp는 과거 run이고 `first_token_id`가 저장되기 전 artifact라서
quality는 정확히 paired 비교할 수 있지만 새 image-only run과의 절대 latency 비교는
cross-run 비교로 해석해야 한다.

ImageOnly Prefix25는 같은 physical-layout run의 FullLoad 61.25%보다 3.33 pp,
canonical Raster FullLoad보다 4.17 pp 낮고, legacy calib4 Prefix25보다 2.50 pp,
separator-tail matched calib4보다 2.92 pp 낮다. 반면 Raster/Morton Prefix25보다는
55.00 pp 회복했다. 같은 VisionZip run에서 SSD byte는 73.73%, true TTFT는 60.30%
감소했다. Prefix retrieval은 request당 65 preads이고 selector는 0.212 ms다.

First 25%의 importance-mass coverage는 다음과 같다. 괄호는 image-layer macro / 전체
mass-weighted aggregation이다.

| Layout | VisionZip saliency | 분석 전용 calib4 SparseVLM importance |
|---|---:|---:|
| Raster | 29.56% / 29.48% | 25.27% / 24.20% |
| Morton | 28.54% / 28.43% | 24.99% / 24.02% |
| **VisionZip image-only** | **73.15% / 73.27%** | **41.60% / 36.74%** |
| Calib4 legacy | 50.53% / 50.68% | 73.50% / 61.73% |
| Calib4 separator-tail matched | 51.87% / 52.01% | 74.53% / 63.10% |

즉 image-only repack은 자신이 정의한 visual saliency는 앞쪽에 잘 모으지만,
질문 기반 importance와의 정렬은 calib4보다 약하다. 이것이 25%에서 남은 quality
gap과 일치한다. SparseVLM score는 이 사후 coverage 분석에만 사용했고 layout 생성,
저장, selection, serving에는 전달하지 않았다.

질문 독립성 검증은 3 images × 3 questions에서 pixel/image size/saliency/permutation이
모두 100% 동일했고, layout scoring 중 decoder-layer forward와 `calibrate_image`,
`Server.raters`, SparseVLM Q/K 호출은 모두 0이었다. Direct-write와 fresh-raster 후
post-hoc prototype도 3 images의 Prefix25 payload 및 9개 prediction/first token이
전부 동일했다. 기존 canonical store와 과거 result tree의 hash도 모두 보존됐다.

엄격한 FullLoad output identity는 **238/240(99.17%)로 FAIL**이다. 두 Yes/No first-token
경계 사례가 바뀌어 Raster 62.08%와 repacked 61.25% 사이에 -0.83 pp가 생겼다. 이를
통과로 숨기지 않았다. 다만 해당 두 이미지의 stored-to-original mapping 후 FP16 K/V
1,175,453,696개 원소는 차이 0이고 `sys_kv`/`v_hidden` hash와 240개 I/O가 모두
동일했다. 따라서 structural integrity는 통과했고, 원인은 eager BF16 attention의
물리 순서별 reduction-order 민감성으로 분류했다.

Direct build의 image당 평균은 saliency 45.34 ms, permutation 0.66 ms, KV repack
43.78 ms, SSD write 468.88 ms, total ingestion 1305.09 ms였다. Raster build
1166.23 ms 대비 일회성 증가는 138.87 ms/image이며, 이미지당 1/5/10/20 requests에서
각각 138.87/27.77/13.89/6.94 ms/request로 상각된다. Mapping metadata는 평균
68.2 KB/image다.

사전 판정 규칙에 따른 결론은 **PARTIAL GO**다. Calibration 없이 Raster/Morton보다
압도적으로 높은 quality와 sequential SSD locality를 얻었지만, 25%에서 calib4 및
FullLoad와의 gap이 아직 의미 있어 그대로 새 main contribution으로 전환할 수준의
STRONG GO는 아니다. 50%는 quality를 회복하지만 SSD/TTFT 이점이 감소한다. ReComp
통합본은 전체 2,160-row paired 결과, 64,000-row cumulative coverage,
bootstrap/McNemar, strict validation과 재현 정보를
[`results/image_only_repack_recomp/`](results/image_only_repack_recomp/)에 저장했다.
기존 1,920-row snapshot인
[`results/image_only_repack/`](results/image_only_repack/)은 수정하지 않고 그대로
보존했다.


## 2. ImageOnly VisionZip sequential-Prefix budget sweep: 20% / 25% / 30% (2026-09-14)

ImageOnly VisionZip permutation을 고정한 뒤 budget만 바꾼 순차 Prefix sweep이다.
GQA 40 images / `questions[4:10]` 240 questions, schema-v2 true TTFT, cold page
cache 조건에서 측정했다. Calibration question, 온라인 score, diversity, budget별
layout은 사용하지 않았고, `k = round(n_chunks * budget)`만 바뀐다. 각 layer의
연속 first-k chunk는 하나의 span으로 합쳐 읽으므로 budget과 무관하게 request당
64 normal pread + 1 separator-sidecar pread를 사용한다.

| Budget | Accuracy | Δ vs same-run FullLoad | True TTFT | TTFT 감소 | SSD read | SSD 감소 |
|---:|---:|---:|---:|---:|---:|---:|
| FullLoad | 61.25% | -- | 727.37 ms | -- | 1165.07 MB | -- |
| 20% | 54.58% | −6.67 pp | **233.78 ms** | **67.86%** | **252.39 MB** | **78.34%** |
| **25%** | **57.92%** | **−3.33 pp** | **265.17 ms** | **63.54%** | **306.08 MB** | **73.73%** |
| 30% | 58.75% | −2.50 pp | 300.06 ms | 58.75% | 371.51 MB | 68.11% |
| 45% | 60.42% | −0.83 pp | 404.78 ms | 44.35% | 551.03 MB | 52.70% |
| 50% | 60.00% | −1.25 pp | 435.31 ms | 40.15% | 603.87 MB | 48.17% |

20→25%는 53.69 MB와 31.39 ms를 더 써서 accuracy를 +3.33 pp 회복한다.
25→30%의 추가 회복은 +0.83 pp이고, 추가 비용은 65.43 MB / 34.89 ms다. 따라서
aggressive operating point는 25%(FullLoad 대비 loss ≤4 pp), 관측상 balanced
operating point는 45%(loss −0.83 pp)다. 표본은 40개 image cluster이므로 1 pp
미만의 차이를 확정적으로 해석하지 않는다.

ReComp도 같은 조건에서 포함한 비교, paired CI, Pareto frontier, coverage와 raw
artifacts는 [`results/image_only_repack_budget_sweep/`](results/image_only_repack_budget_sweep/)와
[`results/image_only_repack_budget_sweep_with_recomp/`](results/image_only_repack_budget_sweep_with_recomp/)
에 있다.

## 3. VisDial cache-hit serving with Turn-1 piggyback persistence (2026-09-15)

### Experimental contract

VisDial v1.0 validation 100 dialogs × 10 turns에서 method마다 1,000 requests를
실행했다. Paper-facing main population은 Turn 1을 제외한 **Turns 2–10**, 즉
100 dialogs × 9 cache-hit turns = 900 requests/method다. History는 gold
teacher-forced이고 main metric은 `end_to_end_ttft_ms`다.

Turn 1에는 모든 arm이 동일하게 정상 pixel-based multimodal inference를 한 번 수행한다.
Prefix25/45는 이 forward에서 Visual KV와 image-only saliency를 함께 capture하며,
별도의 vision forward나 미리 준비된 SSD cache를 사용하지 않는다. Image당 한 번의
persistence 비용은 cache-hit request TTFT와 분리해서 보고한다.

### Main cache-hit table — Turns 2–10

| Method | Aux quality† | TTFT mean | p50 | p95 | Δ TTFT vs ReComp | TTFT 감소 | E2E mean | SSD MB/request | SSD ratio vs FullLoad |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ReComp | 0.439 | 539.30 ms | 548.22 | 595.30 | 0.00 | 0.00% | 571.73 ms | 0.00 | — |
| FullLoad | 0.440 | 686.29 ms | 682.80 | 833.99 | +146.99 | −27.26% | 723.88 ms | 1169.43 | 100.00% |
| **Prefix25** | 0.418 | **278.34 ms** | 277.85 | 334.32 | **−260.96** | **48.39%** | **325.26 ms** | **306.83** | **26.24%** |
| **Prefix45** | **0.440** | **417.59 ms** | 419.84 | 494.78 | **−121.71** | **22.57%** | **458.43 ms** | **554.80** | **47.44%** |

† 기존 normalized generative-match auxiliary score이며 공식 VisDial
MRR/R@K/Mean Rank/NDCG 점수가 아니다.

Prefix25는 ReComp 대비 TTFT 48.39%, request E2E 43.11%를 줄이는 대신 auxiliary
quality가 0.021 낮다. Prefix45는 ReComp와 동등한 auxiliary quality를 유지하면서
TTFT 22.57%, request E2E 19.82%를 줄였다. FullLoad가 ReComp보다 느리므로, 이
환경에서는 KV를 SSD에 저장하는 것만으로는 부족하고 read bytes를 줄여야 한다.

### Cache-hit I/O breakdown

| Method | SSD MB/request | SSD read | OS preads/request | Scatter | Raw prefill | First-k planning |
|---|---:|---:|---:|---:|---:|---:|
| ReComp | 0.00 | 0.00 ms | 0.00 | 0.00 ms | 523.91 ms | 0.00 ms |
| FullLoad | 1169.43 | 418.19 ms | 64.00 | N/A | 680.96 ms | 0.00 ms |
| Prefix25 | 306.83 | 137.34 ms | 65.00 | 51.51 ms | 56.05 ms | 0.21 ms |
| Prefix45 | 554.80 | 218.17 ms | 65.00 | 82.38 ms | 56.68 ms | 0.33 ms |

### Turn-1 sanity

| Method | TTFT mean / p50 / p95 | Prediction agreement | First-token agreement | Vision forwards | SSD read |
|---|---:|---:|---:|---:|---:|
| ReComp | 519.42 / 525.40 / 567.87 ms | 100.00% | 100.00% | 1.00 | 0 B |
| FullLoad | 519.56 / 527.03 / 563.79 ms | 100.00% | 100.00% | 1.00 | 0 B |
| Prefix25 | 519.54 / 527.15 / 565.72 ms | 100.00% | 100.00% | 1.00 | 0 B |
| Prefix45 | 520.15 / 527.62 / 563.50 ms | 100.00% | 100.00% | 1.00 | 0 B |

네 arm의 Turn-1 입력·prediction·first token이 모두 일치하며, 각각 vision forward를
정확히 한 번 실행하고 SSD는 읽지 않는다. Saliency와 KV capture는 같은 forward에
piggyback한다.

### One-time persistence overhead

| Component | Mean | p50 | p95 |
|---|---:|---:|---:|
| Saliency extra | 0.01 ms | 0.01 | 0.01 |
| Saliency postprocess | 0.08 ms | 0.08 | 0.09 |
| Permutation | 0.64 ms | 0.65 | 0.70 |
| KV repack | 148.02 ms | 141.93 | 207.72 |
| Buffered SSD write | 445.06 ms | 434.92 | 547.89 |
| fsync | 294.27 ms | 259.93 | 443.09 |
| **Total persistence** | **979.75 ms** | **961.25** | **1239.38** |

평균 one-time write는 image당 1191.74 MB다. 실제 구현에서는 source Answer 1 직후
동기적으로 실행됐으며 background overlap으로 간주하지 않는다. 이 비용을 한 번
부과하는 conservative back-to-back 누적 E2E에서 Prefix25는 Turn 5, Prefix45는
Turn 10에 ReComp보다 빨라진다.

모든 52개 fail-closed 검증이 통과했다. 상세 timing boundary, turn별 추이, raw-derived
CSV와 검증 근거는
[`results/visdial_cache_hit_analysis/`](results/visdial_cache_hit_analysis/)에 있다.


## 4. Cross-dataset ImageOnly generalization (2026-09-17)

Calibration question 없이 동일한 image-only VisionZip repack + sequential Prefix를
GQA-large(395 images / 1,185 questions), VQAv2(250 / 1,000), TextVQA(500 / 500)에
적용했다. 서버 측 end-to-end TTFT를 측정하고, quality는 각 dataset의 기존
repository scorer로 평가했다.

| Dataset | FullLoad | Prefix25 | Δ P25 | Prefix45 | Δ P45 | P25 TTFT 감소 vs ReComp | P45 TTFT 감소 vs ReComp |
|---|---:|---:|---:|---:|---:|---:|---:|
| GQA-large | 63.46% | 58.73% | −4.73 pp | 62.87% | −0.59 pp | 44.46% | 16.33% |
| VQAv2 | 81.57% | 76.33% | −5.23 pp | 80.50% | −1.07 pp | 44.50% | 15.84% |
| TextVQA | 61.93% | 57.87% | −4.07 pp | 62.20% | +0.27 pp | 46.27% | 18.77% |

Prefix25는 세 dataset에서 일관된 TTFT 이득을 보였으나 quality 손실은 4–5 pp다.
Prefix45도 세 dataset 모두 ReComp보다 빠르지만, quality-oriented 조건을 모두
충족한 것은 아니다. 종합 판정은 **PARTIALLY SUPPORTED**다. VQAv2/TextVQA
점수는 기존 구현과의 비교를 위한 repository scorer 값이며 공식 evaluator와
byte-for-byte 동일하다고 주장하지 않는다. Dataset별 CI, SSD I/O, category 분석,
검증과 재현 정보는
[`results/image_only_generalization/`](results/image_only_generalization/)에 있다.

## 5. Full MT-GQA three-turn evaluation (2026-09-17)

4,061 dialogues × 3 turns × 4 methods, 총 48,732 requests를 평가했다. 원 논문의
정확한 dialogue artifact를 확보하지 못해 GQA testdev-balanced에서 결정적으로
재구성한 workload이며, 원 benchmark와 동일하다고 주장하지 않는다. Turn 2/3에는
이전 gold answer를 history에 넣는 teacher-forced 조건을 사용한다. 아래 quality는
첫 gold answer와의 **strict normalized exact match**다.

| Method | Turn 1 | Turn 2 | Turn 3 | 평균 | Δ 평균 vs FullLoad | Cache-hit TTFT (Turns 2–3) | SSD MB/request |
|---|---:|---:|---:|---:|---:|---:|---:|
| ReComp | 63.19% | 73.65% | 75.18% | 70.67% | −0.02 pp | 528.47 ms | 0.00 |
| FullLoad | 63.19% | 73.73% | 75.15% | 70.69% | -- | 737.07 ms | 1173.92 |
| Prefix25 | 63.19% | 70.65% | 73.23% | 69.02% | −1.67 pp | **275.61 ms** | **307.82** |
| Prefix45 | 63.19% | 72.94% | 74.66% | 70.26% | −0.43 pp | 428.16 ms | 555.57 |

Cache-hit TTFT는 ReComp 대비 Prefix25 **47.85%**, Prefix45 **18.98%** 낮았다.
FullLoad는 ReComp보다 느렸다. Turn 1에는 네 방법의 prediction과 first token이
100% 일치했고, cache persistence는 Turn 1 뒤 한 번 수행해 cache-hit TTFT에서
분리했다. Quality·efficiency 판정은 모두 **SUPPORTED**다. 다만 이 판정은 위의
재구성 workload와 사전 정의된 기준에 한정된다.

실험 설정, 통계, 검증, per-turn 결과는
[`results/mt_gqa_full/`](results/mt_gqa_full/)에 있다. 337 MB raw JSONL은
GitHub 단일 파일 제한 때문에 무손실 gzip(`raw.jsonl.gz`)으로 게시하며,
로컬 원본 `raw.jsonl`은 그대로 보존한다.

## 6. ConvBench full multi-turn evaluation (2026-09-18)

577 conversations, 6,924 method-turn requests를 완주했다. Cache-hit pooled TTFT는
ReComp 597.46 ms, FullLoad 759.04 ms, Prefix25 344.39 ms, Prefix45 489.62 ms였고,
SSD read는 각각 0, 1152.65, 305.72, 545.20 MB/request였다. 따라서 Prefix25와
Prefix45는 ReComp 대비 TTFT를 각각 42.36%, 18.05% 줄였다. Judge unresolved
543건(7.84%)은 고정 denominator에서 0 win으로 처리했으며, 상세 quality와
진단 결과는 [`results/convbench_full/full_577/`](results/convbench_full/full_577/)에
있다.

## 7. MT-GQA gold/generated-history four-arm comparison (2026-09-22)

QA-Chunk25를 포함해 ReComp, FullLoad, QA-Chunk25, Ours25 네 arm을 4,061개
3-turn dialogue에서 gold-history와 method별 generated-history 조건으로 각각
평가했다. Gold-history 평균 정확도는 70.67%, 70.72%, 68.93%, 69.02%였고,
generated-history에서는 66.72%, 66.65%, 64.93%, 65.13%였다. Cache-hit TTFT는
gold-history 기준 QA-Chunk25 450.04 ms, Ours25 278.13 ms였으며, 두 방법의 평균
정확도 차이는 −0.09 pp(QA−Ours)였다. Generated-history에서도 차이는 −0.20 pp로
작았지만 QA-Chunk25의 selector 비용은 약 96.7 ms였다. 전체 per-turn 결과,
paired test, error propagation, I/O 분석은
[`results/mt_gqa_4arm_history_comparison_20260921T081420Z/`](results/mt_gqa_4arm_history_comparison_20260921T081420Z/)에 있다.

## 8. MT-VQA-v2 generated-history evaluation (2026-09-22)

ReComp, FullLoad, QA-Chunk25, Ours25를 250개 이미지의 3-turn dialogue에서
평가했다(총 3,000 requests). 평균 soft VQA score는 각각 80.58%, 80.49%,
79.20%, 78.27%였고, cache-hit T2–T3 TTFT는 529.83, 707.68, 462.61,
286.41 ms였다. QA-Chunk25와 Ours25의 평균 점수 차이는 +0.93 pp이나
이미지 단위 bootstrap 95% CI [-0.84, +2.76] pp에는 0이 포함된다.
이 데이터는 공개 MT-VQA-v2 대화 원본이 없어 구성한 250-image subset이며
공식 benchmark 재현으로 해석하지 않는다. 자세한 결과는
results/mt_vqa_v2_generated_4arm_20260922T064727Z/README.md에 있다.

## 9. MPIC-32 SSD adaptation (2026-09-22)

동일한 GQA 40 images / 240 questions의 다섯 방법 비교에서 MPIC-32의
전체 accuracy는 62.08%, cache-hit TTFT는 646.72 ms, SSD read는
1165.335 MB/request였다. Ours25는 57.92%, 255.56 ms,
306.079 MB/request였다. MPIC는 전체 image context를 유지하면서
작은 prefix를 다시 계산하므로 25% 저장 budget 방법과 조건이 다르다.
이 실험은 단일 이미지 SSD adaptation이며 논문의 multi-image overlap은
측정하지 않았다. 계약과 분석은 docs/mpic_baseline_contract.md 및
results/mpic_baseline/gqa40_240_pilot_20260922T102113Z/ANALYSIS.md에 있다.

## 10. ReKV-Chunk25 SSD adaptation (2026-09-23)

동일한 GQA slice의 여섯 방법 비교에서 ReKV-Chunk25는 전체 accuracy
57.92%, cache-hit TTFT 568.51 ms, SSD read 305.236 MB/request였다.
같은 run의 Ours25는 57.92%, 257.32 ms, 306.079 MB/request였다.
ReKV의 video-frame retrieval을 64-token SSD chunk에 적용한 것으로,
원 논문의 streaming-video 시스템 수치를 재현한 결과는 아니다.
구현 계약과 검증은 docs/rekv_baseline_contract.md 및
results/rekv_baseline/gqa40_240_pilot_20260923T035750Z/ANALYSIS.md에 있다.

## 11. MT-GQA generated-history five-arm main (2026-09-23)

ReComp, FullLoad, MPIC-32, ReKV-Chunk25, Ours25를 같은 MT-GQA-reconstructed
4,061개 3-turn dialogue에서 평가했다(398 images, 총 60,915 requests).
각 방법이 생성한 이전 답변을 다음 turn의 history에 넣었다. 정확도는
strict normalized exact match이며, TTFT와 SSD I/O는 각 방법의 cache-hit
Turns 2–3 요청 8,122개의 평균이다.

| Method | T1 | T2 | T3 | Avg | Cache-hit TTFT | SSD MB/hit |
|---|---:|---:|---:|---:|---:|---:|
| ReComp | 63.19% | 68.11% | 68.85% | 66.72% | 531.93 ms | 0.00 |
| FullLoad | 63.19% | 68.06% | 68.70% | 66.65% | 744.66 ms | 1173.92 |
| MPIC-32 (adapted) | 63.19% | 68.01% | 69.10% | 66.77% | 718.02 ms | 1174.18 |
| ReKV-Chunk25 (adapted) | 63.19% | 66.68% | 67.10% | 65.66% | 604.72 ms | 307.45 |
| Ours25 | 63.19% | 65.48% | 66.73% | 65.13% | **301.54 ms** | 307.82 |

Ours25의 cache-hit TTFT는 ReKV-Chunk25보다 50.14% 낮았고, 평균 정확도는
0.53 pp 낮았다(이미지 단위 bootstrap 95% CI: −1.14~+0.10 pp).
Persistence를 매 3-turn session에 부과한 standalone-equivalent 평균은
Ours25 2259.67 ms, ReComp 1668.10 ms였다. 결과와 검증 자료는
[five-arm generated-history results](results/mt_gqa_5arm_generated_20260923T064333Z/)에 있다.
이 실험은 재구성한 MT-GQA workload와 SSD에 맞춘 MPIC·ReKV 구현을 사용한다.

## 12. Qwen2.5-VL image-only 포팅·정합성 확인 (2026-09-28)

Qwen/Qwen2.5-VL-7B-Instruct의 native BF16 Visual KV 저장·재사용 경로를
추가했다. 최초 GPU 검증은 15개 gate 중 13개만 통과하여 초기 pilot은
진단 결과로만 남겼다. 원인 분석 후 고정된 v2 계약의 재검증에서 10쌍의
matched in-memory/SSD correctness gate가 PASS했고, GQA 40-image 및
MT 40-dialogue Chunk25 pilot을 별도로 재실행했다. 기존 ReComp와의 BF16/NF4
수치 차이는 사라졌다고 주장하지 않는다. 초기 실패와 후속 PASS를 구분한
[포팅 보고서](results/qwen25_port_20260928T054537Z/PORT_REPORT.md),
[수치 분기 조사](results/qwen25_correctness_debug_20260928T070425Z/REPORT.md),
[v2 재검증 결과](results/qwen25_correctness_v2_20260928T081111Z/REPORT.md)를 참조한다.

## 13. LLaVA Ours-Chunk25 → Ours-Visual-KV25 (2026-09-29)

기존 Chunk25는 64-token chunk 개수의 25%를 선택했고, 새 Visual-KV25는
실제 visual-content KV 행 N개 중 ceil(0.25×N)개만 attention에 남긴다.
경계 chunk의 추가 행은 읽을 수 있지만 mask로 제외한다. GQA 고정 40 images ×
6 questions의 같은 실행에서 네 arm을 비교했고 GPU correctness와 독립 감사가
통과했다. 아래 수치는 T2–T6 cache hit 평균이다.

| Method | Hit 정답률 | Hit TTFT | Normal / total read MB/hit | 실제 content retention |
|---|---:|---:|---:|---:|
| ReComp | 63.0% | 512.19 ms | 0 / 0 | — |
| FullLoad | 63.0% | 691.73 ms | 1165.073 / 1165.073 | 100% |
| Ours-Chunk25-Legacy | 57.5% | 256.59 ms | 286.052 / 306.079 | 24.99% |
| Ours-KV25-New | 56.5% | 257.51 ms | 299.473 / 319.501 | 25.00% |

KV25−legacy의 paired hit 정답률 차이는 −1.0 pp (95% CI −3.5~+1.0),
TTFT 차이는 +0.92 ms (95% CI −3.60~+5.54)였다. 별도의 MT-GQA
4-image smoke는 full 4,061-dialogue 실험이 아니다.
[예산 계약](docs/llava_kv25_budget_contract.md),
[파일럿 보고서](results/llava_kv25_migration_20260929T032642Z/REPORT.md)와
[재현·감사 자료](results/llava_kv25_migration_20260929T032642Z/REPRODUCE.md)에 상세 결과가 있다.

## 14. Qwen Ours-Chunk25 → Ours-Visual-KV25 (2026-09-29)

동일한 Qwen checkpoint·NF4/BF16/SDPA에서 64-row Chunk25와 정확한
visual-content KV 25% 선택을 별개 arm으로 실행했다. v2 기반 GPU correctness
gate와 독립 감사가 PASS했다. GQA는 40 images × 6 questions, MT는
40 dialogues × 3 generated-history turns이며 모두 4-arm 파일럿이다.

| Dataset / method | Hit 정답률 | Hit TTFT | Normal / total read MB/hit | Content retention |
|---|---:|---:|---:|---:|
| GQA / Chunk25 legacy | 60.00% | 55.92 ms | 6.423 / 7.627 | 31.73% |
| GQA / Visual-KV25 | 57.00% | 55.65 ms | 7.340 / 8.544 | 25.12% |
| MT / Chunk25 legacy | 66.25% | 59.73 ms | 7.065 / 8.269 | 33.40% |
| MT / Visual-KV25 | 67.50% | 59.02 ms | 7.524 / 8.728 | 25.14% |

GQA에서 KV25−legacy hit 정답률 차이는 −3.0 pp (95% CI −6.5~0.0),
MT에서는 +1.25 pp (−2.5~+5.0)다. 두 TTFT 차이의 CI에도 0이 포함되어
동등성이나 속도 개선을 확정할 수 없다. Qwen의 persistence·cold-start
session 비용은 이번 전환에서 재측정하지 않았고, 더 큰 main run에는
저장 공간 계획이 필요하다. [예산 계약](docs/qwen25_kv25_budget_contract.md),
[파일럿 결과](results/qwen25_kv25_migration_20260929T042949Z/REPORT.md),
[타이밍 정정](docs/qwen25_kv25_pilot_timing_erratum.md)을 참조한다.
대용량 run-local store와 원시 요청 로그는 로컬에 보존하고, 여기에는
계약·요약표·검증·감사 자료를 게시한다.

## 15. KV25 selector 보조 실험 (2026-09-29)

LLaVA의 기존 40-image GQA 개발 workload에서 25% visual KV 예산을 고정하고
Contextual Representative 및 SpatialUniform 선택을 시험했다. Contextual
D20+C5의 hit 정답률은 D25보다 +1.0 pp (image-paired 95% CI −3.5~+5.5),
SpatialUniform5는 IndexUniform5보다 −4.0 pp (−9.5~+1.0)였다.
두 차이 모두 개선 또는 동등성을 확정하지 못하며 독립 holdout도 아니다.
[Contextual 보고서](results/llava_contextual_kv25_20260929T074144Z/REPORT.md)와
[Spatial 보고서](results/llava_spatial_kv25_20260929T091132Z/REPORT.md)에
검증·선택 차이·SSD I/O와 paired 비교가 있다.

## 16. SparseVLM-SSD-KV25 AllHead baseline (2026-09-30)

원 SparseVLM의 attention 기반 선택을 SSD Visual-KV25에 맞춘 baseline이다.
Probe3와 32-head AllHead 모두 구현·검증했으며, progressive pruning
전체 시스템의 재현은 아니다. 40-image GQA 파일럿에서 AllHead의 hit
정답률/TTFT/SSD read는 62.0% / 901.50 ms / 1174.14 MB였고,
같은 실행의 Ours-KV25는 56.5% / 309.93 ms / 319.50 MB였다.
40-dialogue MT 파일럿의 AllHead는 78.75% / 868.66 ms / 1204.07 MB,
Ours-KV25는 76.25% / 301.02 ms / 327.58 MB였다.
AllHead는 선택 KV가 25%여도 score 계산에 full K를 읽으므로 SSD read가
25%가 되지 않는다. [검토 보고서](results/sparsevlm_ssd_kv25_20260930T041926Z/REPORT_REVIEWED.md)와
[계약](docs/sparsevlm_ssd_kv25_contract.md)을 참조한다.

## 17. LLaVA MT-GQA generated-history AllHead/KV25 main (2026-09-30)

재구성한 MT-GQA 4,061개 3-turn dialogue(398 images)의 5-arm 본실험을
60,915/60,915 final requests로 완료하고 독립 감사를 통과했다.
각 방법은 자신의 생성 답변을 다음 turn의 history로 사용한다.
ReKV는 이번 신규 비교에서 제외했다. 아래 hit 값은 T2–T3 평균이다.

| Method | 전체 정답률 | Hit 정답률 | Hit TTFT | SSD MB/hit |
|---|---:|---:|---:|---:|
| ReComp | 66.72% | 68.48% | 533.56 ms | 0.00 |
| FullLoad | 66.65% | 68.38% | 749.21 ms | 1173.92 |
| MPIC-32 | 66.77% | 68.55% | 766.71 ms | 1174.18 |
| SparseVLM-SSD-KV25-AllHead | 66.58% | 68.28% | 852.15 ms | 1184.12 |
| Ours-KV25 | 65.18% | 66.18% | 269.52 ms | 320.45 |

Ours−AllHead의 hit 정답률 차이는 −2.105 pp (95% CI −2.868~−1.352),
TTFT 차이는 −582.63 ms (−592.71~−572.45)였다. AllHead는 full K read를
scoring과 answer attention에 재사용해 중복 K read를 세지 않았다.
결과는 이 SSD adaptation과 재구성 workload에 한정된다.
[검토된 본실험 보고서](results/llava_mt_gqa_allhead_kv25_main_20260930T093251Z/analysis_v2/REPORT.md),
[요약표](results/llava_mt_gqa_allhead_kv25_main_20260930T093251Z/analysis_v2/summary.csv),
[실험 계약](docs/llava_mt_gqa_allhead_kv25_main_contract.md)에 상세 자료가 있다.

## 18. Qwen MT-GQA main 준비 상태 (2026-10-01)

Qwen2.5-VL generated-history main은 필수 FP32 통합 gate G7 실패로 중단됐다.
Smoke 0/36, main 0/36,549이며 Qwen 본실험 정확도·TTFT 표는 없다.
기존 KV25 core GPU 검증 PASS를 이 main의 PASS로 확대하지 않는다.
[중단 보고서](results/qwen_mt_gqa_kv25_main_20261001T031459Z/validation_blocked/REPORT.md)와
[계약](docs/qwen_mt_gqa_kv25_main_contract.md)에 재현 근거가 있다.

## 19. Prefix25 persistence ablation (2026-10-01)

FullStore-KV25 [A] 대신 실제 선택 content KV만 기록하는 PrefixStore-KV25
[B]를 LLaVA와 Qwen에 적용했다. 두 모델에서 A/B 선택 KV와 생성열이 일치했고,
각각 GQA 960요청·MT 480요청을 새로 측정했다.

| 모델 | MT write 감소 | MT persistence 감소 | MT 3-turn 세션 B−A | MT 세션 B−ReComp |
|---|---:|---:|---:|---:|
| LLaVA | 74.02% | 65.83% | −1906.8 ms | +317.9 ms |
| Qwen | 73.73% | 32.94% | −53.9 ms | −41.4 ms |

짧은 LLaVA 세션에서는 B도 ReComp보다 느렸고, cache hit-rate·eviction 이득은
측정하지 않았다. [전체 결과](results/prefix25_persistence_20261001T050113Z/REPORT.md)와
[재현 정보](results/prefix25_persistence_20261001T050113Z/REPRODUCE.md)를 참조한다.
수 GB 규모 run-local store와 원시 요청 로그는 로컬에 보존하고,
레포에는 계약·요약·검증·감사 자료만 게시한다.

## 20. LLaVA MT-GQA PrefixStore-KV25 B main (2026-10-02)

기존 FullStore Ours 대신 선택한 visual-content KV만 직렬화하는
PrefixStore-KV25 [B]를 새 5-arm 본실험에 넣었다. 재구성 MT-GQA 398 images,
4,061개 3-turn dialogue에서 60,915/60,915요청을 실행하고 독립 감사를 통과했다.
각 방법은 자신이 생성한 답변을 다음 turn의 history로 사용한다. ReKV·Probe3는
이 비교에 포함하지 않았다. Followup은 T2–T3 요청의 평균이다.

| Method | 전체 정답률 | Followup 정답률 | Followup TTFT | SSD MB/followup |
|---|---:|---:|---:|---:|
| ReComp | 66.716% | 68.481% | 533.24 ms | 0.00 |
| FullLoad | 66.650% | 68.382% | 781.71 ms | 1173.92 |
| MPIC-32 | 66.765% | 68.555% | 793.12 ms | 1174.18 |
| SparseVLM-SSD-KV25-AllHead | 66.585% | 68.284% | 877.51 ms | 1184.12 |
| PrefixStore-KV25 [B] | 65.181% | 66.178% | 262.58 ms | 308.05 |

B의 followup 정답률은 ReComp보다 2.302 pp 낮았다(이미지 단위 paired
95% CI −3.052~−1.540). B의 평균 store 크기는 이미지당 309.676 MB로
FullLoad의 1264.667 MB보다 작다. 실제 공유-store stream에 귀속한
3-turn session은 B가 ReComp보다 458.8 ms 짧았지만, 이미지별 setup을
매 dialogue에 다시 부과한 standalone-equivalent 환산에서는 300.7 ms
길었다. 후자는 독립 cold-new-image session 실측이 아니다.

같은 실험의 Qwen 3-arm은 필수 FP32 통합 gate 실패로 smoke와 main을
실행하지 않았다(0/36,549). Qwen 본실험 성능 수치는 없다.
[최종 보고서](results/mt_gqa_B_llava5_qwen3_20261001T093921Z/REPORT.md),
[품질표](results/mt_gqa_B_llava5_qwen3_20261001T093921Z/final/llava/quality.csv),
[지연·I/O 표](results/mt_gqa_B_llava5_qwen3_20261001T093921Z/final/llava/latency.csv),
[계약](docs/mt_gqa_B_main_contract.md)을 참조한다.
대용량 실행 store와 요청별 진단 CSV는 로컬에 보존한다.

## 21. Qwen MT-GQA PrefixStore-KV25 B main (2026-10-02)

앞선 Qwen 중단 실행과 별개로, Qwen2.5-VL의 새 3-arm 본실험을 완료했다.
재구성 MT-GQA 398 images, 4,061개 3-turn dialogue에서
36,549/36,549 final requests를 실행하고 독립 감사를 통과했다.
ReComp, FullLoad, PrefixStore-KV25 [B] 각각 자신의 생성 답변을 다음
turn의 history로 사용한다. Followup은 T2–T3이며 정답률은 strict
normalized exact match다. 기존 LLaVA 실험은 다시 실행하지 않았다.

| Method | T1 정답률 | T2 정답률 | T3 정답률 | 전체 정답률 | Followup 정답률 | Followup TTFT 평균/p95 | SSD MB/followup |
|---|---:|---:|---:|---:|---:|---:|---:|
| ReComp | 60.749% | 61.660% | 61.069% | 61.159% | 61.364% | 113.279 / 126.619 ms | 0.000 |
| FullLoad | 60.749% | 61.709% | 61.093% | 61.184% | 61.401% | 71.777 / 79.072 ms | 24.407 |
| PrefixStore-KV25 [B] | 60.749% | 57.892% | 57.843% | 58.828% | 57.868% | 54.010 / 56.384 ms | 6.371 |

B의 followup 평균 TTFT는 ReComp 대비 52.32%, FullLoad 대비 24.75%
짧았지만, followup 정답률은 각각 3.497 pp와 3.534 pp 낮았다.
이미지 단위 paired bootstrap 95% CI는 각각 −4.260~−2.743 pp,
−4.302~−2.784 pp다. 생성 history 차이까지 포함한 방법 수준 비교이며,
정답률이 동등하다는 결과가 아니다. ReComp의 KV read 0은 이미지 파일
I/O까지 0이라는 뜻이 아니고, DONTNEED는 cold NAND를 보장하지 않는다.

| Method | 이미지당 store MB | Persistence 평균 | Activation 평균 | 공유-stream 3-turn session | Standalone-equivalent session |
|---|---:|---:|---:|---:|---:|
| ReComp | — | — | — | 399.590 ms | 399.590 ms |
| FullLoad | 24.342 | 64.294 ms | 14.151 ms | 324.537 ms | 395.419 ms |
| PrefixStore-KV25 [B] | 6.400 | 45.969 ms | 5.115 ms | 285.942 ms | 332.083 ms |

B는 content KV를 이미지별 ceil(N/4)개 보존하며, pooled 보존율은
25.127%다. 구조 토큰은 유지하고 content padding은 기록하지 않는다.
Persistence와 session은 기록된 outer writer-return endpoint 기준이다.
기존 final/의 inner durable-publication 분석은 그대로 보존했다.
공유-stream은 실제 이미지별 setup을 한 번만 귀속한다. Standalone-equivalent는
같은 setup을 매 dialogue에 재부과한 환산값으로, 독립 cold-session 실측이
아니며 비-source capture 추가 비용은 NOT_MEASURED다.

기존 G7 FP32 dense/compact 1e-5 비교의 FAIL은 유지했다. 고정 입력에 대한
연산 shape별 FP32 반올림 차이를 진단하고, 새로운 사전 고정 검증에서
동일-shape 독립 참조와 실제 BF16 KV·위치·mask·logits·생성 ID 일치를 확인했다.
별도의 all-layer FP64 attention 참조는 1e-12 기준을 통과했다.
본실험 추론은 기존 BF16/SDPA 그대로이며 FP64는 검증에만 사용했다.
통합·추가 8-dialogue·동일 이미지·negative fixture·smoke 검증도 통과했다.

[최종 보고서](results/qwen_mt_gqa_prefixstore3_20261002T074856Z/REPORT.md),
[품질표](results/qwen_mt_gqa_prefixstore3_20261002T074856Z/final/quality.csv),
[지연·I/O 표](results/qwen_mt_gqa_prefixstore3_20261002T074856Z/final/latency.csv),
[outer-endpoint session 표](results/qwen_mt_gqa_prefixstore3_20261002T074856Z/reporting_details/session_summary.csv),
[G7 진단](results/qwen_mt_gqa_prefixstore3_20261002T074856Z/G7_REVIEW.md),
[실험 계약](results/qwen_mt_gqa_prefixstore3_20261002T074856Z/CONTRACT.md),
[재현 정보](results/qwen_mt_gqa_prefixstore3_20261002T074856Z/REPRODUCE.md)를 참조한다.
대용량 raw·tensor·store와 요청별 상세 CSV는 로컬에 보존한다.

## 22. GLM-4.6V-Flash MT-GQA PrefixStore-KV25 B main (2026-10-07)

최종 v6 실행은 재구성 MT-GQA 398 images, 4,061개 3-turn dialogue에서
3-arm 36,549/36,549요청을 완료했다. GQA 720요청·MT 360요청 파일럿도 완료했다.
모든 dialogue T1은 full pixels이며, 다음 turn에는 각 방법의 실제 생성 body를
native chat template로 전달한다. Prediction은 native answer-box span을 추출한
strict normalized EM이다. 기존 LLaVA/Qwen main은 재실행하지 않았다.

| Method | 전체 EM | Followup EM | Followup TTFT 평균/p95 | KV MB/followup | Store MB/image | 공유-stream session | Derived standalone session |
|---|---:|---:|---:|---:|---:|---:|---:|
| ReComp | 61.216% | 61.635% | 126.523 / 149.011 ms | 0.000 | — | 641.398 ms | 641.398 ms |
| FullLoad | 61.159% | 61.549% | 73.477 / 76.761 ms | 15.180 | 15.170 | 543.477 ms | 614.079 ms |
| PrefixStore-KV25 [B] | 58.852% | 58.089% | 60.578 / 63.024 ms | 4.397 | 4.420 | 513.202 ms | 569.204 ms |

Followup은 T2–T3 요청 가중 평균, store는 이미지 평균, MB=10^6 bytes다.
B의 평균 TTFT는 ReComp 대비 52.12%, FullLoad 대비 17.56% 감소했지만,
followup EM은 각각 3.546 pp와 3.460 pp 낮았다. 이미지 단위 paired bootstrap
95% CI는 −4.416~−2.692 pp와 −4.328~−2.597 pp로 정확도 동등성을 뜻하지 않는다.
Native KV는 40 layers × 2 KV heads × 128 dim의 BF16, 40 KiB/token이며
B는 ceil(original N/4) content와 구조 19행을 보존한다.

세 arm은 RTX4090, decoder NF4/BF16, SDPA, batch1, seed1234,
enable_thinking=False, cap32로 고정했다. GLM cap32는 이전 LLaVA/Qwen cap16과
다르므로 모델 간 latency를 같은 조건의 paired 비교로 해석하지 않는다.
TTFT는 첫 native token까지이며 first lexical answer latency는 NOT_MEASURED다.
Cap/malformed R3/F3/B2건도 품질 분모에 포함했고 empty/thinking은 0건이었다.

Session은 identity 준비부터 wrapper 반환까지 caller outer setup을 포함한다.
공유-stream은 실제 이미지별 setup을 한 번 귀속하고, standalone은 같은 setup을
매 dialogue에 재부과한 DERIVED 값이다. 독립 cold-session 실측이 아니며
비-source capture 증분은 NOT_MEASURED다. OS pread와 DONTNEED는 cold NAND를
보장하지 않는다. 이전 v3/v4 실패·v5 qualified setup 결과는 별도 보존했다.
Native GPU 6사례·FP64 attention 480비교와 독립 796-store 감사를 통과했다.

[최종 보고서](results/glm46v_prefixstore3_v6_20261007T104505Z/REPORT.md),
[품질표](results/glm46v_prefixstore3_v6_20261007T104505Z/final/quality.csv),
[지연표](results/glm46v_prefixstore3_v6_20261007T104505Z/final/latency.csv),
[독립 검토](results/glm46v_prefixstore3_v6_20261007T104505Z/FINAL_ANALYSIS_REVIEW.md),
[재현 정보](results/glm46v_prefixstore3_v6_20261007T104505Z/REPRODUCE.md)에 상세 자료가 있다.
[세 모델 요약표](results/mt_gqa_three_models_summary_20261012/summary.csv)와
[저장 prediction의 raw-EM 사후 재채점](results/mt_gqa_raw_em_20261013/final/RAW_EM_REPORT.md)도
별도로 보존했다. Raw EM은 정규화하지 않은 저장 문자열 비교이며 위 normalized EM을
대체하지 않는다. 대용량 raw·store·weights와 요청별 상세 CSV는 로컬에 보존한다.

## 23. MPIC 다중 이미지 검증·MMDU GPU 파일럿 (2026-10-13)

새 LLaVA 다중 이미지 경로에서 모든 text와 선두 image token만 연산하고,
나머지 full image KV를 유지하는 selective prefill을 구현·검증했다.
원래 interleaving, logical position/1-D RoPE, causal mask, attention 전 K/V 교체를
검사했다. Global k32와 per-image k32를 구분하며 두 번째 이미지는 각각 0개와
32개가 active다. 공식 multi-image k 규칙은 NOT VERIFIED이므로 두 방법은
각각 MPIC-32 (adapted, global k), MPIC-32 (adapted, per-image k)로 표기한다.

고정 MMDU 5대화의 첫 3턴을 4방법·SSD/GPU 상주 조건에서 각각 60요청,
총 120요청 실행했다. 방법마다 자기 generated history만 사용했다.
생성 실패·OOM·retry·fallback은 0건이며 두 조건의 출력·입력·history는
60/60 일치했다. 아래는 방법당 15요청 평균이고 MB=10^6 bytes다.

| Method | SSD TTFT | GPU 상주 TTFT | SSD KV MB/request | 공통 14턴 judge overall /10 |
|---|---:|---:|---:|---:|
| Prefix caching | 233.14 ms | 233.19 ms | 0.00 | 6.86 |
| Full reuse | 738.77 ms | 107.21 ms | 1027.60 | 5.93 |
| MPIC-32 (adapted, global k) | 818.75 ms | 159.94 ms | 1027.87 | 6.07 |
| MPIC-32 (adapted, per-image k) | 831.40 ms | 165.26 ms | 1028.04 | 6.43 |

Full reuse는 two-pass image-KV linking adaptation으로 기존 fixed-prefix FullLoad와
다른 계약이다. Prefix caching은 exact prompt-prefix KV를 GPU에 유지하므로
캐시 residency가 같지 않다. MPIC은 chunk64 정렬 때문에 k32도 full range를 읽는다.
모델은 LLaVA-v1.6-Vicuna-7B NF4/BF16/eager, image KV는 FP16, greedy cap256이다.
25/60응답이 cap에 도달했고 진단 assertion overhead가 TTFT에 포함됐다.
고정 method 순서의 작은 파일럿이므로 전체 MMDU 성능·통계적 우열을 확정하지 않는다.

품질은 실제 로컬 Qwen2.5-VL visual judge 평가 60건 중 59건이 유효했다.
Full reuse의 1건 N/A를 FAIL로 유지하고, 위 점수는 네 방법 공통 14턴만 비교했다.
GPU 상주 출력이 같아 같은 평가를 연결했으며 judge를 두 번 실행한 결과가 아니다.
원 논문의 judge·공식 시스템 재현은 NOT VERIFIED다. Host mixed hit-read/miss
준비는 검증했지만 hit H2D/miss compute overlap은 미구현이며 OS DONTNEED도
cold NAND를 보장하지 않는다. 전체 MMDU나 MT-GQA main을 새로 실행하지 않았다.

기존 FullLoad의 suffix1 초기 prefill을 decode로 오인하던 guard를 request-local
완료 상태로 수정하고 prefix/cache ID/suffix 일치를 I/O 전에 검사하도록 했다.
GPU suffix1/2·A/B/A/B cache isolation을 통과했고, 과거 미검증 36요청을
원본 prompt/suffix hash로 복원해 해당 suffix1 trigger가 없음을 확인했다.
이는 과거 모든 품질·position 계약을 재인증하는 결과가 아니다.

[GPU 파일럿 보고서](results/mpic_gpu_mmdu_20261013_01/REPORT.md),
[최종 상태](results/mpic_gpu_mmdu_20261013_01/FINAL_STATUS.json),
[SSD 요약표](results/mpic_gpu_mmdu_20261013_01/ssd_final_verified/summary.csv),
[GPU 상주 요약표](results/mpic_gpu_mmdu_20261013_01/gpu_resident_verified/summary.csv),
[CPU 구현·수정 기록](results/mpic_multi_fix_20261013_01/REPORT.md),
[초기 독립 감사](audits/mpic_20261013_cpu_01/AUDIT_REPORT.md),
[재현 정보](results/mpic_gpu_mmdu_20261013_01/REPRODUCE.md)에 근거가 있다.
Bounded 요청·judge 결과와 감사 자료는 게시하고, KV payload·tensor·대용량 profiler는
로컬에 보존한다. 초기 CPU-only NOT VERIFIED 기록을 GPU PASS로 덮어쓰지 않았다.

## 24. MT-VQA-v2-reconstructed-25k 본실험 (2026-10-30)

VQAv2 validation 독립 질문을 이미지별 3턴으로 묶은 새 재구성 workload에서
25,000 images/dialogues, 방법당 75,000요청을 실행했다. 최종 v3는 LLaVA 5-arm
375,000, Qwen 3-arm 225,000, GLM 3-arm 225,000으로 총 825,000/825,000요청을
완료하고 모델별 독립 분석을 통과했다. Smoke·기존250 파일럿·새40 파일럿·gate는
main 분모에 합치지 않았다. 저자 subset/순서 또는 MetaCompress 공식 재현은 아니다.

Primary는 고정 GT-Vision-Lab/VQA evaluator의 ten-answer leave-one-out
VQA score (%)이며 이전 MT-GQA normalized EM과 다르다. 해당 revision의
conditional normalization도 유지했다. 각 방법은 자기 native 생성 history를 사용하고
GLM은 scoring answer-box span과 literal history body를 구분한다.

| 모델 | Method | 전체 VQA score | Followup VQA score | Followup TTFT | KV MB/followup | Setup 포함 3-turn session |
|---|---|---:|---:|---:|---:|---:|
| LLaVA | ReComp | 51.7799% | 51.7728% | 530.147 ms | 0.000 | 1679.793 ms |
| LLaVA | FullLoad | 51.7851% | 51.7806% | 755.791 ms | 1172.376 | 4541.380 ms |
| LLaVA | MPIC-32 SSD | 51.8072% | 51.8138% | 774.574 ms | 1172.638 | 4418.585 ms |
| LLaVA | SparseVLM-SSD-KV25-AllHead | 51.6455% | 51.5712% | 844.591 ms | 1183.515 | 4770.998 ms (DERIVED) |
| LLaVA | PrefixStore-KV25 [B] | 50.6715% | 50.1102% | 262.460 ms | 307.755 | 1953.998 ms |
| Qwen | ReComp | 75.1252% | 75.1720% | 112.812 ms | 0.000 | 404.507 ms |
| Qwen | FullLoad | 75.1005% | 75.1350% | 70.760 ms | 24.330 | 398.835 ms |
| Qwen | PrefixStore-KV25 [B] | 72.0063% | 70.4936% | 53.995 ms | 6.366 | 338.656 ms |
| GLM | ReComp | 49.6445% | 48.8068% | 126.383 ms | 0.000 | 655.577 ms |
| GLM | FullLoad | 49.6307% | 48.7860% | 75.665 ms | 15.160 | 636.403 ms |
| GLM | PrefixStore-KV25 [B] | 48.1372% | 46.5458% | 60.796 ms | 4.392 | 588.169 ms |

Followup은 T2–T3의 50,000요청/방법 평균이며 MB=10^6 bytes다.
이미지당 dialogue가 하나이므로 세 요청 E2E와 첫 persistence/activation을 모두 부과한다.
AllHead는 FullLoad와 공유한 build를 독립 배포에 재부과한 DERIVED session을 표시했다.
실제 공유-stream 귀속은 3008.427 ms이며 독립 cold-session 실측으로 해석하지 않는다.

B−ReComp의 followup VQA score 차이는 LLaVA −1.6626 pp
(paired image-cluster 95% CI −1.8456~−1.4816), Qwen −4.6784 pp
(−4.9140~−4.4328), GLM −2.2610 pp (−2.4992~−2.0226)였다.
LLaVA는 TTFT가 줄어도 setup 포함 session은 ReComp보다 274.205 ms 길었다.
Qwen·GLM은 각각 65.851 ms·67.408 ms 짧았지만 점수 손실을 동반한다.
효과는 각 모델 안에서 비교하며 모델 간 결과를 합치거나 정확도 동등성을 주장하지 않는다.

Seed1234/batch1/greedy, 기존 모델별 NF4·native KV/backend/해상도를 유지했다.
LLaVA/Qwen cap16, GLM cap32이며 empty·EOS-only·cap 출력도 분모에 포함했다.
기존250 개발 데이터와 이미지 166개·질문 199개가 겹쳐 unseen holdout은 아니다.
ReComp KV read=0은 이미지 I/O=0이 아니고 OS 반환 bytes/DONTNEED는 cold NAND를
보장하지 않는다. 초기 v1/v2 실패와 legacy FP32 FAIL은 별도 보존했다.

[완료 상태](results/mt_vqa_v2_reconstructed_25k_v3_20261021T100500Z/MAIN_REPORT.md),
[LLaVA main](results/mt_vqa_v2_reconstructed_25k_v3_20261021T100500Z/llava/main/REPORT.md),
[Qwen main](results/mt_vqa_v2_reconstructed_25k_v3_20261021T100500Z/qwen/main/REPORT.md),
[GLM main](results/mt_vqa_v2_reconstructed_25k_v3_20261021T100500Z/glm/main/REPORT.md),
[scorer 검증](results/mt_vqa_v2_reconstructed_25k_v3_20261021T100500Z/SCORER_VALIDATION.md),
[실험 계약](docs/mt_vqa_v2_reconstructed_25k_contract.md),
[재현 정보](results/mt_vqa_v2_reconstructed_25k_v3_20261021T100500Z/REPRODUCE.md)를 참조한다.
코드·요약표·검증/완료 receipt·해시와 provenance를 게시하며, 원본 이미지·전체 manifest·
raw journal·KV payload와 요청별 대용량 CSV는 로컬에 보존한다.

## 25. Full-context KV25 vs reduced-token Recompute KV25 ablation (2026-11-02)

LLaVA GQA 40 images × 6턴(hit 200/arm)에서 Ours-KV25 [B]와, 같은 S·k·저장 순서·bytes로
system+S+separator만 별도 prefill해 KV를 다시 계산한 Recomp-KV25를 비교했다.
Orig는 원래 position ID, Compact는 연속 position을 쓰고, PosShift는 Ours store의
text 시작만 `v0+k+n_sep`로 옮긴 진단 arm이다. 모든 gate(G1–G7)를 통과했다.
G2는 rev. 3이며, rev.-2 run이 n51002에서 shape-rounding 때문에 중단된 뒤 품질 결과를
열람하기 전에 개정했다. 구조 행은 same-length truncation 대조와 bit-identity로 검사한다.

| Arm | Hit acc. | Ours−arm (95% CI) | Hit TTFT mean | Prefill-only Δ/image |
|---|---:|---:|---:|---:|
| FullLoad | 63.00% | — | 691.16 ms | — |
| Ours-KV25 | 56.50% | — | 265.71 ms | 0 |
| Recomp-KV25-Orig | 56.00% | +0.50 pp (−2.50~+3.50) | 262.17 ms | 87.81 ms |
| Recomp-KV25-Compact | 60.50% | −4.00 pp (−8.00~+0.00) | 266.27 ms | 87.79 ms |
| Ours-KV25-PosShift | 0.00% | +56.50 pp (+48.50~+64.00) | 265.85 ms | 0 |

사전 규칙상 Ours−Orig는 차이가 없음을 보여 주지 못했다(동등성 아님).
Ours−Compact도 CI 상한이 정확히 0이라 "차이 없음 표시"로 분류하지만 경계 사례다.
Orig−Compact는 −4.50 pp(−8.00~−0.50)로 Compact가 높았다.
PosShift 붕괴는 Ours store에 원래 text position이 필요함을 보여 준다.
BF16 shape rounding이 context가 같은 행에도 deep-layer drift를 만든다(single row 최대 0.032 rel L2, context 효과 0.21/0.40).
그래서 1 pp 미만 차이는 해석하지 않는다. 40 cluster·개발 세트·LLaVA 한정이며 Stage 2와 Qwen은 실행하지 않았다.
[전체 결과](results/recompute_kv25_ablation_20261102T061243Z/REPORT.md),
[실험 계약](docs/recompute_kv25_ablation_contract.md),
[재현 정보](results/recompute_kv25_ablation_20261102T061243Z/REPRODUCE.md)를 참조한다.

## 26. Ours-ReRoPE와 Pruned-T1 (2026-11-02)

25절의 2×2(문맥 × 위치)를 한 run에서 완성했다. Ours-ReRoPE는 전체 문맥 Ours KV의
S·sep 행 Key만 persistence 시점에 연속 위치로 한 번 재회전(FP64, FP16 저장)한 store이고,
Pruned-T1은 캐시 없이 sys + (S ∪ sep) + 질문을 연속 위치로 한 번 prefill하는 첫 턴이다.
GQA 40 images × 6턴, 7 arm, 모든 gate(G1–G7, G-a~G-d) 통과. rev.3 arm 재현율 100%.
첫 두 run은 측정 전에 중단됐고(스크립트 결함, 디스크 floor) 기록으로 보존했다.

| Context \ Position | 원래 위치 | 연속 위치 |
|---|---:|---:|
| 전체 T1 문맥 | 56.50% (Ours-KV25) | 57.00% (Ours-ReRoPE) |
| 축소 prefill 문맥 | 56.00% (Recomp-Orig) | 60.50% (Recomp-Compact) |

ReRoPE−Ours +0.50 pp (−4.50~+5.50), ReRoPE−Compact −3.50 pp (−8.00~+1.00)로 차이 미입증.
공동 bootstrap 요인 효과: 문맥 −1.50 pp (−4.25~+1.50), 위치 +2.50 pp (−1.00~+6.00),
교호작용 +4.00 pp (−1.00~+9.00). 모두 CI가 0을 포함한다.
Pruned-T1 vs full-token 단독 추론: T1 −5.00 pp (−15.00~+5.00), T2–T6 −1.50 pp (−6.50~+3.00),
전체 −2.08 pp (−6.25~+2.08). 대화 단위: [T1 full + Ours] 57.08%, [T1 full + ReRoPE] 57.50%,
[전부 Pruned] 60.42%, 차이는 모두 미입증. ReRoPE 재회전 비용은 이미지당 7.31 ms
(Recomp 축소 prefill 87.7 ms). Pruned-T1 TTFT는 compose 측정이라 효율 비교에 쓰지 않는다.
개발 세트 반복 사용으로 모든 결론은 탐색적이며 1 pp 미만 차이는 해석하지 않는다.
[전체 결과](results/rerope_kv25_20261102T093759Z/REPORT.md),
[실험 계약](docs/rerope_kv25_contract.md),
[재현 정보](results/rerope_kv25_20261102T093759Z/REPRODUCE.md)를 참조한다.

## 27. VZ-Pruned-E2E vs Ours-KV25 vs ReComp, 전체 MT-GQA (2026-11-03)

26절의 Pruned-T1을 실제 serving 경로로 올려(vision tower 1회 → image-only saliency →
[sys | keep | question] 연속 위치 1회 prefill, 그 prefix KV를 store에 저장, T2–T3는 Compact
규칙으로 hit) B main과 같은 재구성 MT-GQA 398 images / 4,061 dialogues × 3턴에서
ReComp, Ours-KV25(B 경로)와 비교했다. 36,549 요청 모두 완료, 모든 gate(G1–G8) 통과.
G2: 구조 행은 전 layer bit-identical, layer-0 K 재정렬 rel L2 최대 4.6e-3(상한 1e-2),
oracle 비 최대 1.07(상한 1.5), 음성 대조 최소 1.10(> 0.1). G6: ReComp·Ours 각각 12,183 요청이
B main과 토큰 단위로 100% 일치. G8: 20 images × T2,T3 hit과 cache-less 단일 prefill이
40/40 토큰 동일. 앞선 두 freeze run은 측정 전 중단(audit 동점 규칙, 용량 guard)이라
기록으로 보존했다.

| Arm | T1 EM | Hit EM (T2–T3) | All EM | T1 TTFT (ms) | Hit TTFT (ms) |
|---|---:|---:|---:|---:|---:|
| ReComp | 63.19 | 68.48 | 66.72 | 522.6 | 529.3 |
| Ours-KV25 | 63.19 | 66.18 | 65.18 | 522.7 | 246.4 |
| VZ-Pruned-E2E | 60.99 | 66.58 | 64.72 | 159.6 | 243.7 |

사전 지정 primary endpoint(Ours − VZ): T1 +2.19 pp [+1.10, +3.26] (차이 있음),
all +0.46 pp [−0.23, +1.15] (미입증). Secondary(탐색적): Ours − VZ hit −0.41 pp
[−1.19, +0.37] 미입증, Ours·VZ 모두 ReComp 대비 hit/all에서 −1.5~−2.3 pp 열위(CI 0 제외).
VZ T1 TTFT는 Ours 대비 −363 ms [−369, −357] (LM prefill 627 vs 2,242 토큰), hit TTFT 차이
+2.7 ms(Ours − VZ). 대화 단위 shared-stream session: ReComp 1,666 / Ours 1,172 / VZ 804 ms.
Store 용량은 두 arm 동일(309.7 MB/image), VZ persistence +10.9 ms/image. 같은 재구성
MT-GQA를 재사용했으므로 VZ 비교는 사전 등록된 탐색적 비교이며 1 pp 미만 차이는
해석하지 않는다.
[전체 결과](results/vz_pruned_e2e_mtgqa_20261102T120205Z/REPORT.md),
[실험 계약](docs/vz_pruned_e2e_mtgqa_contract.md),
[재현 정보](results/vz_pruned_e2e_mtgqa_20261102T120205Z/REPRODUCE.md)를 참조한다.

## 28. PosShift 용량-반응 진단 (2026-11-03)

25절 PosShift의 hit EM 0%(0/200)가 구현 결함인지 확인하기 위해 같은 40 GQA images × T2–T6에서
Ours store(전체 T1 문맥, 원래 위치 Key)를 다시 만들고 text 시작 위치만 `(v0+V) − δ`로 옮겼다.
δ=0은 기준 경로와 모든 step logits가 bit-identical(200/200), 기준 경로는 25절 Ours 행을 토큰 단위로
재현(200/200), δmax는 25절 PosShift 행을 재현(200/200)했다. 모든 gate 통과.

| δ | 0 | 1 | 4 | 16 | 64 | 256 | 1024 | max (1080–2160) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Hit EM % | 56.5 | 58.0 | 57.5 | 58.5 | 57.0 | 15.5 | 0.0 | 0.0 |
| 첫 토큰 = 기준 % | 100 | 95.0 | 89.0 | 89.5 | 88.5 | 14.0 | 0.0 | 0.0 |
| 16-token cap % | 0 | 0 | 0 | 0 | 0 | 32.5 | 100 | 100 |

사전 고정 판독: δ\*(EM ≤ 5%) = 1024 → **점진**. 64 position까지는 EM 차이가 CI 안에 있고(+0.5~+2.0 pp,
모두 0 포함), 256에서 −41.0 pp [−50.5, −32.0], 1024 이상에서 0%와 형식 붕괴(개행·기호·기능어 반복)가
나타난다. 25절의 0%는 구현 결함이 아니라 위치 불일치 크기의 결과로 읽으며, 25절 사전 판정은 그대로다.
진단 목적의 탐색적 곡선이고 attention 분포는 측정하지 않았다.
[전체 결과](results/posshift_dose_20261103T060151Z/REPORT.md),
[실험 계약](docs/posshift_dose_contract.md),
[재현 정보](results/posshift_dose_20261103T060151Z/REPRODUCE.md)를 참조한다.

## 29. Layer-wise KV25 budget allocation (2026-11-06)

전체 content KV 예산은 그대로 두고 layer별 보존 행 수만 다르게 배분했다.
32-layer LLaVA의 고정 ratio vector와 Hamilton 배분으로 이미지마다
Σ k_l = 32 × ceil(original N/4)를 만족한다. 기존 image-only saliency 순서,
구조 행·원래 position·full T1 capture는 유지하고 layer별 파일은 정확히 k_l행에서
끝난다. Uniform vector는 기존 PrefixStore-KV25와 payload·mask·생성 token이 같다.

CAL은 VQAv2 250 images/1,250질문, DEV는 GQA 40 images/240질문이다.
CAL sensitivity로 7개 vector를 만들고 DEV에서 A1-2를 선택한 뒤,
MT-GQA-reconstructed 398 images/4,061 dialogues의 4-arm HOLD를
48,732/48,732요청으로 완료했다. 독립 감사 PASS이며 실패·skip·resume는 0이다.
DEV의 40이미지는 모두 HOLD에 포함되므로 독립 unseen holdout이라고 주장하지 않는다.

| Method | 전체 EM | Followup EM | Followup TTFT | SSD MB/followup | Shared-stream session | Standalone-equivalent session |
|---|---:|---:|---:|---:|---:|---:|
| ReComp | 66.716% | 68.481% | 529.27 ms | 0.000 | 1665.8 ms | 1665.8 ms |
| FullLoad | 66.650% | 68.382% | 736.50 ms | 1173.919 | 2362.0 ms | 4956.6 ms |
| B-uniform | 65.181% | 66.178% | 248.94 ms | 308.050 | 1183.3 ms | 1886.8 ms |
| B-A1-2 | 66.051% | 67.483% | 279.80 ms | 308.050 | 1243.2 ms | 1933.8 ms |

Followup은 T2–T3, strict normalized EM이며 MB=10^6 bytes다. B-A1-2는
B-uniform보다 +1.305 pp(이미지 단위 paired bootstrap 95% CI +0.560~+2.046)
높았지만 ReComp보다 −0.997 pp(−1.663~−0.341) 낮았다.
SSD bytes는 동일해 ≤1.02× 조건을 통과했지만 TTFT는 +30.855 ms로
≤1.05× 조건을 충족하지 못했다. 따라서 실행은 완료됐어도 사전 판정은 **PARTIAL**이다.
파일 크기별 pread 진단도 보존했으며, 성능을 맞추려고 serving I/O 경로를 바꾸지 않았다.

Shared-stream은 실제 이미지 setup을 한 번 귀속하고 standalone은 이를 매 dialogue에
다시 부과한 DERIVED 값이다. 독립 cold-session 실측이 아니며 standalone에서
B-A1-2는 ReComp보다 268.003 ms 길었다. Dense GPU buffer는 유지하므로
GPU 메모리 75% 절감이나 cache saturation/hit-rate 이득을 주장하지 않는다.
Qwen·GLM은 실행하지 않았다. 초기 gate 실패·소스 freeze amendment·공용 코드 diff는
별도 보존하며, 이전 실험 수치를 이번 allocation의 결과로 재사용하지 않았다.
보고기의 gate/protection 표기 변경 전 frozen 사본도 보존했다.

[전체 결과](results/layer_budget_kv25_20261105T125754Z/REPORT.md),
[HOLD 품질표](results/layer_budget_kv25_20261105T125754Z/hold/quality.csv),
[HOLD 지연·I/O](results/layer_budget_kv25_20261105T125754Z/hold/latency_io.csv),
[최종 판정](results/layer_budget_kv25_20261105T125754Z/decision.json),
[실행 기록](results/layer_budget_kv25_20261105T125754Z/execution_record.json),
[실험 계약](docs/layer_budget_kv25_contract.md),
[재현 정보](results/layer_budget_kv25_20261105T125754Z/REPRODUCE.md)를 참조한다.
소스·요약표·그림·검증·재현 자료를 게시하고 대용량 raw·tensor·KV payload는 로컬에 보존한다.

## 30. Layer-wise KV25 v2: Packed PrefixStore + allocation baselines (2026-11-07)

v1의 layer별 파일 대신 K/V·separator를 이미지당 한 packed 파일에 직접 기록하고,
hit마다 pinned host buffer로 os.preadv 1회 읽도록 했다. Uniform과 layerwise 모두
같은 packed 경로를 쓰며 payload·mask·생성 결과의 unpacked 동등성을 검증했다.
기존 dense GPU buffer·scatter·원래 position·image-only saliency 순서·총 KV 예산은 유지했다.
Pinned buffer 준비는 activation에 포함하고 요청 TTFT 바깥에서 수행한다.

LLaVA MT-GQA-reconstructed 398 images/4,061 dialogues × 3턴의 7-arm HOLD를
85,281/85,281요청으로 완료했다. 독립 감사 PASS, 실패·skip·resume는 0이다.
A1-2는 v1에서 선택한 vector를 사전 고정했고, v2 결과를 보고 다시 선택하지 않았다.

| Method | 전체 EM | Followup EM | Followup TTFT | SSD MB/followup | Hit read syscalls |
|---|---:|---:|---:|---:|---|
| ReComp | 66.716% | 68.481% | 531.17 ms | 0.00 | 0 |
| FullLoad | 66.650% | 68.382% | 762.42 ms | 1173.92 | 64 pread |
| U_packed | 65.181% | 66.178% | 212.06 ms | 308.05 | 1 preadv |
| A1-2_packed | 66.051% | 67.483% | 215.62 ms | 308.05 | 1 preadv |
| VLC_offline_packed | 65.764% | 67.052% | 214.62 ms | 308.05 | 1 preadv |
| SA_offline_packed | 64.344% | 64.922% | 216.75 ms | 308.05 | 1 preadv |
| PYR_packed | 65.805% | 67.114% | 215.44 ms | 308.05 | 1 preadv |

Followup은 T2–T3 strict normalized EM이며 MB=10^6 bytes다. A1-2−U는
+1.305 pp(이미지 단위 paired bootstrap 95% CI +0.560~+2.046), bytes는 동일하고
TTFT 비율은 1.017×로 ≤1.05×를 통과했다. 따라서 v2 사전 판정은 **GO**다.
29절 v1의 PARTIAL을 바꾸는 것이 아니라 새 packed 실행의 판정이다.
v1과 공유한 48,732요청의 저장 prediction은 모두 같았으며, v1→v2 TTFT 비교는
cross-run이므로 같은 실행 안의 paired 효과나 CI로 해석하지 않는다.

VLC/SA는 VL-Cache·SqueezeAttention의 online 기준을 CAL 평균의 고정 vector로
옮긴 offline adaptation이다. PYR은 고정 PyramidKV형 schedule이며 원 시스템의
완전한 재현을 주장하지 않는다. A1-2−VLC +0.431 pp(CI −0.094~+0.965),
A1-2−PYR +0.369 pp(−0.203~+0.933)는 우월성·동등성 모두 미입증이다.
A1-2−SA는 +2.561 pp(+1.748~+3.382)지만 이 offline 조건에 한정한다.
부차 지표인 packed vector 간 TTFT ±2% 범위는 SA +2.2%로 충족하지 못했다.

Shared-stream session은 U/A1-2가 1118.4/1125.8 ms이지만, setup을 매 dialogue에
재부과한 standalone-equivalent는 1906.1/1919.3 ms로 ReComp 1670.3 ms보다 길다.
후자는 DERIVED이며 독립 cold-session 실측이 아니다. DEV 40이미지가 HOLD에
포함되므로 unseen holdout은 아니고, dense GPU buffer를 유지해 메모리 절감을
주장하지 않는다. OS read와 DONTNEED는 cold NAND를 보장하지 않는다.
SA-2g/PYR-beta/directcopy는 DEV 진단이며 HOLD arm에 포함하지 않았다.
Qwen·GLM 추가 실험은 없고, 실패 시도와 freeze amendment·보고기 frozen 사본을 보존했다.

[전체 결과](results/layer_budget_kv25_v2_20261106T073502Z/REPORT.md),
[HOLD 품질표](results/layer_budget_kv25_v2_20261106T073502Z/hold/quality.csv),
[HOLD 지연·I/O](results/layer_budget_kv25_v2_20261106T073502Z/hold/latency_io.csv),
[paired 비교](results/layer_budget_kv25_v2_20261106T073502Z/hold/paired_analysis.csv),
[최종 판정](results/layer_budget_kv25_v2_20261106T073502Z/decision.json),
[v1/v2 prediction 대조](results/layer_budget_kv25_v2_20261106T073502Z/v1_v2_prediction_equivalence.json),
[실험 계약](docs/layer_budget_kv25_v2_contract.md),
[재현 정보](results/layer_budget_kv25_v2_20261106T073502Z/REPRODUCE.md)를 참조한다.
코드·요약표·그림·검증·재현 자료를 게시하며 대용량 raw·KV payload·외부 논문 사본은 로컬에 보존한다.

## 31. LLaVA PyramidKV β=20: floor vs raw (2026-11-12 정리)

30절의 선형 PYR과 구분해, PyramidKV β=20 원식의 layer 비율을 사용한 raw와
하한 0.10을 적용한 PYR-beta를 같은 실행에서 비교했다. Image-only VisionZip 순서,
총 KV bytes와 packed 경로는 같고 layer별 자르는 지점만 다르다. 원 PyramidKV의
attention 기반 token 선택이나 전체 시스템을 재현한 것은 아니다.
MT-GQA 398 images/4,061 dialogues × 3턴, 3-arm 36,549요청을 완료하고 독립 감사를 통과했다.

| Method | 전체 EM | Followup EM | Followup TTFT | SSD MB/followup |
|---|---:|---:|---:|---:|
| U_packed | 65.181% | 66.178% | 230.34 ms | 308.05 |
| PYR-beta_packed | 66.010% | 67.422% | 226.64 ms | 308.05 |
| PYR-beta-raw_packed | 66.010% | 67.422% | 226.84 ms | 308.05 |

두 벡터 모두 uniform 대비 +1.244 pp이며 CI는 각각 +0.600~+1.896,
+0.624~+1.864 pp다. Bytes·TTFT 조건도 통과해 사전 판정은 둘 다 GO다.
Raw−floor는 0.000 pp(CI −0.314~+0.307)로 사전 분류값은 FLOOR_UNNECESSARY이고
기본안은 raw다. 이는 이 표본에서 하한 효과 미입증이라는 뜻이지 동등성 증명은 아니다.
U의 12,183요청이 부모 v2와 토큰 단위로 같음을 확인했지만, 실행 간 절대 TTFT는
비교하지 않는다. ReComp는 이번 실행에 포함하지 않았다.

[전체 결과](results/layer_budget_kv25_pyrbeta_20261110T073604Z/REPORT.md),
[최종 판정](results/layer_budget_kv25_pyrbeta_20261110T073604Z/decision.json),
[실험 계약](docs/layer_budget_kv25_pyrbeta_contract.md),
[재현 정보](results/layer_budget_kv25_pyrbeta_20261110T073604Z/REPRODUCE.md)를 참조한다.

## 32. Qwen layer-wise PyramidKV + PackedPrefixStore (2026-11-12)

Qwen2.5-VL의 28 layers/4 KV heads/BF16 native KV에 packed store와 layer별 compact
ragged cache를 적용했다. 원래 MRoPE/logical position을 유지하고 각 layer의 mask를
실제 cache 길이에 맞춘다. MT-GQA 398 images/4,061 dialogues의 6-arm 본실험을
73,098요청으로 완료했다. Gate·독립 감사·U_packed와 기존 B의 12,183요청 토큰 일치는
통과했지만 품질 개선 판정은 NO-GO다.

| Method | 전체 EM | Followup EM | Followup TTFT | SSD MB/followup |
|---|---:|---:|---:|---:|
| ReComp | 61.159% | 61.364% | 113.226 ms | 0.000 |
| FullLoad | 61.184% | 61.401% | 70.789 ms | 24.407 |
| Ours B (unpacked) | 58.828% | 57.868% | 53.875 ms | 6.371 |
| U_packed | 58.828% | 57.868% | 46.614 ms | 6.371 |
| PYR-b20_packed | 58.229% | 56.969% | 46.607 ms | 6.371 |
| PYR-b2p5_packed | 58.639% | 57.584% | 46.679 ms | 6.371 |

β=20−U는 −0.899 pp(CI −1.490~−0.302)로 같은 bytes의 uniform보다 낮았다.
β=2.5−U의 −0.283 pp(−0.738~+0.172)는 민감도 보고일 뿐 주 판정을 바꾸지 않는다.
Qwen의 N은 260–529이고 β=20의 마지막 layer는 3–7행만 남는 조건이다.
Packed hit는 preadv 1회이며 U−B TTFT −7.261 ms는 읽기 호출 감소뿐 아니라
CPU→GPU 조립 위치 변경 등을 포함한 새 hit 경로 전체의 효과다.
모든 followup은 방법별 자기 생성 history를 사용한 strict normalized EM이다.

[전체 결과](results/qwen_layer_budget_pyr_20261111T075124Z/REPORT.md),
[품질표](results/qwen_layer_budget_pyr_20261111T075124Z/quality.csv),
[최종 판정](results/qwen_layer_budget_pyr_20261111T075124Z/decision.json),
[ragged cache 설계](results/qwen_layer_budget_pyr_20261111T075124Z/design_ragged_cache.md),
[실험 계약](docs/qwen_layer_budget_pyr_contract.md),
[재현 정보](results/qwen_layer_budget_pyr_20261111T075124Z/REPRODUCE.md)를 참조한다.

## 33. Qwen 보존 비율 sweep: 25/30/40/50/100% (2026-11-12)

Layer 배분 대신 모든 layer에 같은 k=ceil(ratio×original N)를 적용하고, 같은
중요도 순서의 앞 k개와 구조 21행을 보존했다. MT-GQA 398 images/4,061 dialogues의
7-arm 본실험 85,281요청을 완료했다. 실패·skip 0, 독립 감사 PASS다.
GO/NO-GO 판정 없이 정확도·속도 곡선을 보고한다. 아래 행 수는 중간값 이미지 N=345 기준이다.

| Arm | Content rows/layer | Followup EM | Followup TTFT | SSD MB/followup |
|---|---:|---:|---:|---:|
| ReComp | — | 61.364% | 113.222 ms | 0.000 |
| FullLoad | 345 | 61.401% | 70.770 ms | 24.407 |
| U25_packed | 87 | 57.868% | 46.614 ms | 6.371 |
| U30_packed | 104 | 58.963% | 46.956 ms | 7.403 |
| U40_packed | 138 | 60.133% | 47.679 ms | 9.448 |
| U50_packed | 173 | 60.859% | 48.234 ms | 11.507 |
| U100_packed | 345 | 61.401% | 52.270 ms | 21.765 |

사전 고정한 기술 통계 기준선 (a)는 U50이다. ReComp 대비 −0.505 pp의 CI가
−1.050~+0.026으로 0을 겨우 포함한 경계선상의 차이 미입증이며, 동등성은 아니다.
같은 U50을 FullLoad와 비교하면 −0.542 pp(CI −1.079~−0.012)로 0을 포함하지 않는다.
기준선 (b), 기존 LLaVA 균등 25%의 손실 점추정 2.30 pp 이하는 U40에서 처음 만족했다
(Qwen−ReComp −1.231 pp). 두 기준선은 이 HOLD에서 관찰한 값이며 다른 데이터에서
확인되지 않았다. LLaVA 기준값도 이 sweep에서 다시 측정하지 않았다.

U100과 FullLoad는 12,183요청의 생성 token이 전부 같다. U100의 TTFT −18.500 ms는
파일 배치·57 pread→1 preadv·padding read 제거·GPU 조립을 합친 packed 경로 효과이며
토큰 선택 효과가 아니다. Shared-stream session은 U25/U100이 268.763/283.038 ms,
standalone-equivalent는 290.944/328.455 ms(ReComp 399.398 ms)다.
Standalone은 setup 재귀속 DERIVED 값이며 독립 cold-session 실측이 아니다.
실행 간 절대 TTFT나 모델 간 효과는 합치지 않는다. DONTNEED는 cold NAND를 보장하지 않는다.

[전체 결과](results/qwen_budget_sweep_20261111T152143Z/REPORT.md),
[품질표](results/qwen_budget_sweep_20261111T152143Z/quality.csv),
[지연·I/O](results/qwen_budget_sweep_20261111T152143Z/latency_io.csv),
[결과 기록](results/qwen_budget_sweep_20261111T152143Z/RESULT_RECORD.md),
[실험 계약](docs/qwen_budget_sweep_contract.md),
[재현 정보](results/qwen_budget_sweep_20261111T152143Z/REPRODUCE.md)를 참조한다.
세 실험의 그림·완료/검증 receipt·실패/개발 리허설 기록·freeze/provenance를 함께 보존한다.
대용량 raw·KV payload·전체 manifest·프롬프트 파일은 커밋에서 제외한다.

## 34. LLaVA-1.5-7B 포팅 + MT-GQA packed KV 실험 (2026-11-15 정리)

LLaVA-1.5-7B의 고정 576 visual tokens, separator 0 조건에 별도 runner/store/serving
경로를 추가했다. 모델은 HF revision b234b804, NF4/BF16/eager, FP16 SSD KV,
greedy cap16이다. HF 기본 336×336 중앙 자르기 전처리를 유지했으며 공개 GQA 수치와는
양자화·전처리·프롬프트·재구성 표본이 달라 직접 비교하지 않는다.
선택 순서는 image-only CLIP CLS→patch attention이고 질문은 사용하지 않는다.

MT-GQA 398 images/4,061 dialogues × 3턴의 5-arm main을 60,915/60,915요청으로
완료했다. 독립 감사 PASS, 실패·skip 0이며 모든 arm의 T1 생성 token이
4,061/4,061대화에서 일치했다. Followup은 T2–T3의 method-local generated history
아래 strict normalized EM이다. Packed arm은 hit당 preadv 1회, vision/score 호출 0이다.

| Arm | Content rows/layer | 전체 EM | Followup EM | Followup TTFT | SSD MB/followup |
|---|---|---:|---:|---:|---:|
| ReComp | — | 63.318% | 65.279% | 126.86 ms | 0.00 |
| U100_packed | 576 | 63.334% | 65.304% | 209.32 ms | 301.99 |
| U50_packed | 288 | 63.104% | 64.959% | 126.77 ms | 150.99 |
| U25_packed | 144 | 62.013% | 63.322% | 86.38 ms | 75.50 |
| PYR-b20_packed | 281…7 (합 4,608) | 62.045% | 63.371% | 86.36 ms | 75.50 |

사전 고정 주 운영점 U25는 ReComp 대비 −1.958 pp(이미지 단위 paired bootstrap
95% CI −2.693~−1.239)로 정확도가 낮지만, 평균 TTFT는 0.681×로 31.9% 짧았다.
U50−ReComp는 −0.320 pp(CI −0.817~+0.171)로 차이 미입증이지 동등성은 아니다.
PYR-b20−U25는 +0.049 pp(CI −0.472~+0.570)로 bytes·TTFT 조건을 만족해도
개선 기준에 못 미쳐 layer 배분 사전 판정은 **NO-GO**다.
PYR은 기존 중요도 순서의 layer별 절단만 사용하며 PyramidKV 전체 시스템 재현이 아니다.

100% visual KV는 301,989,888 bytes다. U100/ReComp TTFT 비율 R100=1.650으로
사전 예상 구간을 벗어났고, U25/U100 비율 S25=0.413이었다.
LLaVA-NeXT의 100% packed 지점은 미측정이므로 직접적인 packed 모델 간 비교가 아니다.
U100과 ReComp는 prefill shape·FP16 왕복 등의 수치 차이가 있어 token 완전 동치를
주장하지 않는다. 별도 native generate·capture·same-shape reference·I/O gate는 통과했다.

U25의 shared-stream session은 386.5 ms(ReComp 445.1 ms)이지만, setup을 매
dialogue에 다시 부과한 standalone-equivalent는 575.4 ms로 ReComp보다 130.4 ms 길다.
Standalone은 DERIVED이며 독립 cold-session 실측이 아니다. Dense GPU buffer는 유지하므로
GPU 메모리 절감을 주장하지 않는다. H2D/scatter 분해는 gate fixture 진단이며 HOLD 계측과
구분한다. DONTNEED는 cold NAND 보장이 아니고 실행 간 절대 TTFT도 비교하지 않는다.
이번에는 MT-VQA·Qwen·GLM·LLaVA-NeXT를 재실행하지 않았다.

[전체 결과](results/llava15_mt_gqa_20261112T062708Z/REPORT.md),
[품질표](results/llava15_mt_gqa_20261112T062708Z/quality.csv),
[지연·I/O](results/llava15_mt_gqa_20261112T062708Z/latency_io.csv),
[최종 판정](results/llava15_mt_gqa_20261112T062708Z/decision.json),
[결과 기록](results/llava15_mt_gqa_20261112T062708Z/RESULT_RECORD.md),
[실험 계약](docs/llava15_mt_gqa_contract.md),
[재현 정보](results/llava15_mt_gqa_20261112T062708Z/REPRODUCE.md)를 참조한다.
본실험과 개발 리허설의 검증·freeze·원래 수정 이력을 구분해 보존하며,
대용량 raw·KV·모델 가중치·전체 데이터 manifest·프롬프트 파일은 제외한다.

## 35. LLaVA-NeXT PYR-beta-raw packed: MT-VQA 25k (2026-11-16)

MT-GQA에서 사용한 image-only VisionZip 순서와 PyramidKV β=20 원식 layer 배분
(PYR-beta-raw, 하한 0)을 MT-VQA-v2-reconstructed-25k에 적용했다.
LLaVA-NeXT-7B(v1.6-vicuna, revision c916e6cd), NF4/BF16/eager, FP16 SSD KV,
greedy cap16 조건이다. 새 본실험은 PYR packed **단일 arm**이며,
25,000 images × 3턴 = 75,000/75,000요청을 23.55시간에 완료했다.
실패·skip·재시도 0, 독립 감사 PASS다. Smoke·pilot40·gate 요청은 main 분모에서 제외한다.

아래 baseline은 2026-10의 v3 실행 기록이다. 정확도는 같은 image·turn을 짝지은
**cross-run, 결정성 확인됨** 비교다. T1 생성 token은 25,000/25,000장 일치했고,
균등 U_packed의 pilot40 gate도 기존 [B]와 120/120요청의 입력·생성 token·점수·읽기
바이트가 일치했다. 채점은 ten-answer leave-one-out 공식 VQA score(%)이며,
followup(T2–T3)은 method-local generated history를 사용한다.

| Arm | 실행 | T1 | T2 | T3 | 전체 | Followup |
|---|---|---:|---:|---:|---:|---:|
| PYR-beta-raw packed | 이번 main | 51.7940 | 50.7968 | 50.8964 | 51.1624 | 50.8466 |
| ReComp | v3 기록 | 51.7940 | 51.6864 | 51.8592 | 51.7799 | 51.7728 |
| FullLoad | v3 기록 | 51.7940 | 51.6852 | 51.8760 | 51.7851 | 51.7806 |
| SparseVLM-SSD-KV25-AllHead | v3 기록 | 51.7940 | 51.4476 | 51.6948 | 51.6455 | 51.5712 |
| PrefixStore-KV25 [B] (균등 배분) | v3 기록 | 51.7940 | 49.8396 | 50.3808 | 50.6715 | 50.1102 |

사전 고정 주 판정은 **IMPROVED**다. PYR−[B] followup은 +0.7364 pp
(이미지 단위 paired bootstrap 95% CI +0.5916~+0.8824, 10,000회, seed1234)로,
ReComp 대비 [B]의 손실 중 44.3%를 회복했다. MT-GQA의 +1.0 pp 기준은 참고값이며
이번 판정 기준이 아니다. PYR−ReComp는 −0.9262 pp(CI −1.0846~−0.7638)로
원래 정확도에는 못 미친다. MT-GQA의 +1.244 pp(EM)와 개선 방향은 같지만 지표가 달라
효과 크기를 직접 비교하지 않는다. MPIC는 이번 비교표에서 제외했다.

이번 실행의 followup TTFT는 평균 228.34 ms(p50 228.67, p95 269.88),
T1 TTFT는 527.00 ms이며 같은 실행 안 비율은 0.4333이다.
SSD 읽기는 [B]와 같은 평균 307.75 MB/followup, hit당 preadv 1회·pread 0회다.
PYR은 같은 중요도 순서를 layer별로 자르며 PyramidKV의 attention 기반 선택은 쓰지 않는다.
정확도 비교와 달리 지연 차이에는 packed I/O 경로 효과도 섞이므로,
v3의 절대 TTFT·session은 cross-run 참고치로만 다룬다.

이미지당 store는 평균 310.48 MB, persistence 711.49 ms, activation 189.53 ms다.
이 비용을 포함한 3-turn session은 1,981.98 ms이며 이미지당 dialogue 1개라 분할 상각은 없다.
기존 개발 표본과 이미지 166개가 겹쳐 unseen holdout이 아니다. DONTNEED는 cold NAND를
보장하지 않으며 dense GPU buffer를 유지하므로 GPU 메모리 절감을 주장하지 않는다.
Qwen·GLM·LLaVA-1.5·MT-GQA와 baseline arm들은 이번에 재실행하지 않았다.

[전체 결과](results/llava_next_mtvqa_pyr_20261114T182331Z/REPORT.md),
[품질표](results/llava_next_mtvqa_pyr_20261114T182331Z/quality.csv),
[짝지은 비교](results/llava_next_mtvqa_pyr_20261114T182331Z/paired_analysis.csv),
[지연·I/O](results/llava_next_mtvqa_pyr_20261114T182331Z/latency.csv),
[최종 판정](results/llava_next_mtvqa_pyr_20261114T182331Z/decision.json),
[결과 기록](results/llava_next_mtvqa_pyr_20261114T182331Z/RESULT_RECORD.md),
[실험 계약](docs/llava_next_mtvqa_pyr_contract.md),
[재현 절차](results/llava_next_mtvqa_pyr_20261114T182331Z/REPRODUCE.md)를 참조한다.
실험 코드·결과표·검증 receipt·freeze와 소표본 분석 수정 이력을 함께 보존하며,
대용량 raw·KV·모델·전체 데이터 manifest·프롬프트 파일은 제외한다.

## 36. IMPRESS 중요도 지표 × fallback V 읽기 파일럿 (2026-11-16)

IMPRESS 이식 경로에 `importance_metric=h2o`(전체 suffix query 행의 attention 열 합)와
`fallback_v=selected`(head별 선택의 합집합을 덮는 V chunk만 읽기)를 추가했다.
기본값은 기존 `sparsevlm`·`full`이다. H2O는 rater 선택과 `v_hidden.pt`를 사용하지 않으며,
store 재배치와 온라인 선택의 중요도 지표 일치도 검사한다.

GQA 40장/240문항, ratio=0.25, α=0.6, probe heads=3에서 지표별 store를 사용했다.
각 지표 실행에 ReComp·FullLoad·full·selected를 함께 측정했고,
별도 SparseVLM gate는 기존 `eval_b25.json`의 240문항 답·읽기량·fallback을 재현했다.
아래 TTFT는 각 지표의 별도 실행에서 얻은 값이다.

| 중요도 | Fallback V | 정확도 | TTFT 평균 | SSD MB/요청 | 같은 실행 FullLoad 대비 읽기량 | Fallback 비율 |
|---|---|---:|---:|---:|---:|---:|
| SparseVLM | full | 60.00% | 841.5 ms | 928.1 | 79.66% | 15.8% |
| SparseVLM | selected | 60.00% | 851.5 ms | 927.5 | 79.61% | 15.8% |
| H2O | full | 61.25% | 773.3 ms | 1010.4 | 86.72% | 33.3% |
| H2O | selected | 61.25% | 784.2 ms | 1009.8 | 86.68% | 33.3% |

같은 지표의 full/selected는 각각 240/240문항의 생성 token이 일치했다.
V 읽기 절감은 요청당 SparseVLM 0.63 MB, H2O 0.54 MB에 그쳤다.
별도 30요청 진단에서 fallback의 head별 토큰 합집합이 V chunk의 약 99%를 덮었기 때문이다.
head·token 단위로 정확히 읽는 가상 하한은 실측 SSD 바이트에 포함하지 않는다.
Selected는 full 다음에 고정 측정돼 지연 차이와 순서 효과가 분리되지 않는다.
H2O와 SparseVLM의 정답 차이는 3문항이며, 이 파일럿으로 지표 간 정확도 우위를 주장하지 않는다.
실행 간 절대 TTFT도 직접 비교하지 않는다.

[전체 결과·한계](results/impress_fidelity_20261116T052410Z/report.md),
[요약·재현 gate](results/impress_fidelity_20261116T052410Z/summary.json),
[SparseVLM 결과표](results/impress_fidelity_20261116T052410Z/sparsevlm/summary.csv),
[H2O 결과표](results/impress_fidelity_20261116T052410Z/h2o/summary.csv)를 참조한다.
변경 전 기본 옵션과의 GPU 동등성 검사 로그·store 재배치 절차·요청별 결과도 함께 보존한다.

## 37. IMPRESS 다음 layer probe key 선행 로딩 (2026-11-16)

`prefetch=next_layer`는 layer i의 hook이 끝나면 단일 CPU worker로 layer i+1의
probe key를 읽어 현재 layer 연산과 겹친다. 선택된 K/V chunk와 fallback K 읽기는 동기다.
기본값 `none`과 FullLoad는 기존 동기 경로를 사용한다. Worker 시작은 요청 타이머 전이며
실제 읽기는 타이머 안에서 수행한다. 실패·조기 종료 시 진행 중인 읽기를 정리한다.

H2O 재배치 store, `importance_metric=h2o`, `fallback_v=selected`로
GQA 40장/240문항을 측정했다. 두 IMPRESS arm의 측정 순서는 요청마다 번갈아 바꿔
동기 먼저/선행 로딩 먼저가 각 120건이다. 별도 2장/12문항 smoke는 아래 분모에서 제외한다.

| Arm | 정확도 | TTFT 평균 | p50 | p95 | SSD MB/요청 |
|---|---:|---:|---:|---:|---:|
| ReComp | 62.50% | 508.3 ms | 510.2 ms | 595.5 ms | 0.0 |
| FullLoad | 62.08% | 680.9 ms | 679.5 ms | 807.1 ms | 1165.1 |
| IMPRESS 동기 | 61.25% | 781.9 ms | 796.8 ms | 895.0 ms | 1009.8 |
| IMPRESS 선행 로딩 | 61.25% | 731.4 ms | 740.0 ms | 850.0 ms | 1009.8 |

두 IMPRESS arm은 240/240문항의 생성 token·답·읽기 바이트·pread 횟수·fallback 비율이
같고, 동기 arm도 이전 H2O selected 결과를 요청 단위로 재현했다.
선행 로딩−동기의 paired TTFT는 평균 −50.45 ms(요청 단위 Student t 95% CI
−62.65~−38.26)로 약 6.5% 감소했다. 이는 40개 이미지에 속한 요청 단위 구간이며
이미지 cluster bootstrap이나 반복 실행의 변동을 추정한 구간은 아니다.
선행 읽기 31개 중 평균 30.78개가 사용 시점에 완료됐고, 대기는 요청당 0.28 ms였다.
그래도 같은 실행의 FullLoad보다 1.074×, ReComp보다 1.439× 느리다.
읽기와 연산이 겹치므로 hook 시간과 디스크 시간을 더해 TTFT로 해석하지 않는다.

[전체 결과·실행 명령](results/impress_prefetch_20261116T064612Z/report.md),
[요약·동등성·paired 분석](results/impress_prefetch_20261116T064612Z/summary.json),
[본실험 표](results/impress_prefetch_20261116T064612Z/main/summary.csv),
[요청별 기록](results/impress_prefetch_20261116T064612Z/main/results.jsonl)을 참조한다.
두 파일럿의 실행 코드·기존 구현 백업·검증 로그·결과를 포함하며 약 49.7 GB의 H2O KV store는
로컬에 보존한다. MT-GQA 재실행·다른 비율·warm cache·반복 실행은 이번에 측정하지 않았다.
Cold 설정의 page-cache drop 요청은 cold NAND를 보장하지 않는다.

## 38. MT-GQA 다중 턴: FullLoad·IMPRESS·Ours 비동기 KV 읽기 (2026-11-17)

LLaVA-NeXT-7B, NF4/BF16/eager, FP16 SSD KV에서 네 방법을 같은 실행 안에서 비교했다.
환경은 기존 HOLD와 같은 transformers 4.57.6이며, 앞선 IMPRESS 단일 턴 파일럿의
5.13.1 환경과 구분한다. MT-GQA 398 images/4,061 dialogues × 3턴 × 4 arm의
48,732/48,732요청을 완료했고, 398장 모두 독립 감사 PASS다.
모든 방법은 매 대화 T1을 픽셀부터 계산하며 T2–T3는 method-local generated history를
사용한다. 아래 정답률은 followup 8,122요청/arm의 strict normalized EM이다.

FullLoad는 layer별 K·V 전체, IMPRESS는 다음 layer의 probe key를 CPU worker로 미리 읽는다.
IMPRESS는 H2O, probe heads=3, α=0.6, 25% 유지, chunk64, selected V 설정이며,
이미지 첫 대화 T1 질문의 중요도로 한 번 재배치한다. Ours는 기존 PYR-beta-raw packed
벡터와 저장 형식을 유지하고 separator → layer별 구간을 미리 읽는다.
읽기는 요청 타이머 시작 뒤에 수행하며 GPU 적재는 요청 스레드가 맡는다.
동기 경로의 기본값은 유지한다. 이번 Ours 비동기 경로는 hit당 33회 preadv이며,
기존 동기 packed의 hit당 1회 읽기와 구분한다.

| 방법 | Followup EM | TTFT 평균 | p50 | p95 | SSD MB/followup |
|---|---:|---:|---:|---:|---:|
| ReComp | 68.48% | 530.0 ms | 532.7 ms | 596.9 ms | 0.0 |
| FullLoad | 68.38% | 488.0 ms | 504.2 ms | 581.4 ms | 1173.9 |
| IMPRESS | 68.20% | 721.3 ms | 727.3 ms | 818.6 ms | 1020.3 |
| Ours | 67.42% | 148.7 ms | 149.4 ms | 170.3 ms | 308.0 |

Ours의 TTFT는 같은 실행의 FullLoad 대비 0.305×, ReComp 대비 0.281×다.
다만 Ours−IMPRESS 정답률은 −0.78 pp(95% CI −1.43~−0.14),
Ours−FullLoad는 −0.96 pp(CI −1.60~−0.34), Ours−ReComp는 −1.06 pp
(CI −1.69~−0.44)로 손실이 있다. IMPRESS−FullLoad는 −0.18 pp
(CI −0.60~+0.24)로 차이 미입증이며 동등성의 증거는 아니다.
CI는 이미지 단위 paired bootstrap 10,000회, seed1234다.
측정 보고이며 GO/NO-GO 판정은 두지 않았다.

본실험 전 gate 4장/49대화와 DEV 40장/378대화에서 동기·비동기 생성 token과 읽기
바이트가 모두 일치했고, 기존 HOLD 요청과의 token 대조도 통과했다.
DEV의 같은 요청에 대한 비동기−동기 followup TTFT 차이는 아래와 같다.

| 방법 | 동기 평균 | 비동기 평균 | Paired 차이 [95% CI] |
|---|---:|---:|---:|
| FullLoad | 772.4 ms | 479.9 ms | −292.5 [−300.5, −284.0] ms |
| IMPRESS | 751.9 ms | 727.7 ms | −24.2 [−25.8, −22.8] ms |
| Ours | 218.9 ms | 147.8 ms | −71.2 [−74.3, −67.8] ms |

Gate 1,176요청과 DEV 7,938요청은 main 분모에서 제외한다. DEV 이미지는 main에도
포함되며, 398장 전체를 기존 HOLD와 token 단위로 다시 대조한 것은 아니다.
IMPRESS의 main fallback은 29.1%, K·V chunk 비율은 81.7%였다.
재배치하지 않았을 경우의 99.8%는 같은 선택을 raster 위치로 되돌린 계산값이며 실측이 아니다.

Ours의 3턴 shared session은 평균 996.1 ms, 매 대화에 setup을 재부과한
standalone-equivalent는 1,806.8 ms(ReComp 1,668.0 ms)다. Standalone은 DERIVED이며
독립 cold-session 실측이 아니다. IMPRESS의 별도 중요도 집계 508 ms와 재배치 796 ms는
followup TTFT 밖의 이미지당 비용이다. 이를 T1 추론에 합치는 구현은 측정하지 않았다.
읽기·연산이 겹치므로 hook과 디스크 시간을 더해 TTFT로 해석하지 않으며,
DONTNEED는 cold NAND를 보장하지 않는다. 반복 실행·다른 비율·Qwen·GLM 실험은 미실행이다.

[전체 결과](results/mt_gqa_async_20261116T081635Z/report.md),
[본실험 표](results/mt_gqa_async_20261116T081635Z/main/arms.csv),
[짝지은 비교](results/mt_gqa_async_20261116T081635Z/main/paired.csv),
[DEV 동기·비동기](results/mt_gqa_async_20261116T081635Z/dev/sync_async.csv),
[저장·T1 비용](results/mt_gqa_async_20261116T081635Z/main/storage.csv),
[세션 비용](results/mt_gqa_async_20261116T081635Z/main/sessions.csv),
[요약·검증 상태](results/mt_gqa_async_20261116T081635Z/summary.json),
[실험 계약](docs/mt_gqa_async_contract.md)을 참조한다.
실행 코드·결과표·동결 설정·검증 receipt를 보존하며 대용량 raw·KV·전체 manifest와
파일별 보호 inventory는 로컬에 둔다.

## 39. MT-GQA: 공개 IMPRESS 구현 로직 이식 (2026-11-17, 본실험 미실행)

IMPRESS(FAST'25)·HyperInfer(IEEE TC'26) 논문은 중요도를 "attention 열 합"이라고만 적으므로,
baseline 정의를 공개 구현([HyperInfer](https://github.com/ISCS-ZJU/HyperInfer) 커밋 `91df7a2`)으로 바꿔
`mmimpress/impress_official.py`로 이식했다. probe head 0·1·2, 전체 행(prefix + suffix)의 attention 열 합,
head별 상위 25% → 평균 pairwise Jaccard ≥ 0.3이면 득표 합의, 아니면 그 layer의 K·V 전체를 mask 없이 사용,
chunk 64, 첫 대화 T1 통계로 layer별 재배치, 다음 layer probe 선행 읽기다. 공개 함수와의 동등성은
같은 텐서를 넣는 CPU 테스트로 확인했다(공개 코드는 복사하지 않고 레포 밖 체크아웃을 참조).

사전 고정 검증 3번("유지 100% IMPRESS = raster store의 FullLoad, 모든 요청")이 gate 147건 중 1건의
BF16 logit 동점으로 FAIL이어서 398장 본실험은 돌리지 않았다. DEV 40장(arm당 followup 756건)은 다음과 같다.

| 방법 | Followup EM | TTFT 평균 | SSD MB/followup |
|---|---:|---:|---:|
| ReComp | 68.92% | 528.9 ms | 0.0 |
| FullLoad | 69.44% | 481.7 ms | 1166.9 |
| IMPRESS (공개 구현) | 61.38% | 738.4 ms | 1042.4 |
| IMPRESS (38절의 이전 구현) | 68.52% | 709.6 ms | 1013.9 |
| Ours | 68.52% | 149.2 ms | 306.8 |

공개 구현 − 이전 구현: 정답률 −7.14 pp(이미지 단위 95% CI −10.49~−3.97), fallback 52.4% vs 27.5%.

[보고서](results/mt_gqa_impress_official_20261117T052201Z/report.md),
[실험 계약](docs/mt_gqa_impress_official_contract.md).

## 40. LLaVA-1.5 × MT-VQA 25k: 38절 IMPRESS 구현 (2026-11-17, 중단)

LLaVA-1.5-7B(576 visual token, separator 없음)로 ReComp / FullLoad / IMPRESS(38절 구현) / Ours(34절 PYR-b20 packed)를
MT-VQA-v2-reconstructed-25k에서 재려 했다. 첫 계약은 검증 4("유지 100% IMPRESS = raster FullLoad")가
132건 중 1건의 BF16 근소차(19.375 vs 19.25)로 FAIL이라 본실험 없이 끝났다.
사용자 결정으로 검증 4를 "같은 재배치 store를 FullLoad loader로 읽은 결과와 비교"로 바꾼 새 계약으로 다시 돌려 통과했고
본실험을 시작했지만, IMPRESS baseline을 공개 구현으로 다시 정하기로 하면서 5,956 / 25,000장(71,472 / 300,000요청)에서
이미지 경계로 중단했다. 부분 결과는 표로 내지 않는다(42절이 대체한다).

두 계약의 pilot 40장(본조건 4 arm, followup 80건/arm, 공식 VQA score)은 같은 정답률을 냈다:
ReComp 47.50, FullLoad 45.75, IMPRESS 47.75, Ours 44.13; TTFT 122 / 117 / 237 / 74 ms. 표본이 작아 모든 정답률 차이의 CI가 0을 포함한다.

[첫 계약 보고서](results/llava15_mtvqa_impress_20261117T074736Z/report.md),
[새 계약 pilot](results/llava15_mtvqa_impress_20261117T085444Z/pilot/report.md),
[중단 기록](results/llava15_mtvqa_impress_20261117T085444Z/STATUS_STOPPED.json),
[계약 1](docs/llava15_mtvqa_impress_contract.md), [계약 2](docs/llava15_mtvqa_impress_v2_contract.md).

## 41. 실험 A — LLaVA-NeXT × MT-GQA, IMPRESS = 공개 구현 (2026-11-18)

39절의 공개 구현 IMPRESS를 유일한 IMPRESS arm으로 두고 38절과 같은 조건(398장 / 4,061대화 × 3턴 × 4 arm,
48,732요청, transformers 4.57.6, cold SSD, 비동기 읽기)에서 다시 쟀다. 검증 3번은 사용자 지시에 따라
"유지 100% IMPRESS = 같은 재배치 store의 FullLoad loader"로 정했고(147/147 일치), 검증 1–7이 모두 PASS였다.
ReComp·FullLoad·Ours의 생성 토큰은 38절 본실험과 12,183건씩 모두 같았다.

| 방법 | Followup EM | TTFT 평균 | p50 | p95 | SSD MB/followup |
|---|---:|---:|---:|---:|---:|
| ReComp | 68.48% | 530.1 ms | 533.0 ms | 595.5 ms | 0.0 |
| FullLoad | 68.38% | 489.5 ms | 487.6 ms | 653.9 ms | 1173.9 |
| IMPRESS | 60.63% | 727.8 ms | 730.7 ms | 868.0 ms | 1052.2 |
| Ours | 67.42% | 149.8 ms | 150.1 ms | 173.7 ms | 308.0 |

Ours − IMPRESS +6.80 pp(CI +5.79~+7.80), Ours − FullLoad −0.96 pp(CI −1.60~−0.34),
IMPRESS − FullLoad −7.76 pp(CI −8.73~−6.81). Ours TTFT는 FullLoad 대비 0.306×, ReComp 대비 0.283×다.
IMPRESS는 fallback이 layer·요청 평균 53.8%(평균 Jaccard 0.338, 임계값 0.3 근처)라 K·V chunk의 84.5%를 읽고,
읽기 호출이 124회로 FullLoad(64회)보다 많아 GPU 읽기 대기가 381.9 ms였다. 중요도 합의 98.7%가 prefix 행이다.
공개 구현과 다른 점 15개와 그 방향은 보고서에 표로 적었다. 측정 보고이며 GO/NO-GO 판정은 없다.

[보고서](results/mt_gqa_impress_code_20261117T185832Z/report.md),
[본실험 표](results/mt_gqa_impress_code_20261117T185832Z/main/arms.csv),
[짝지은 비교](results/mt_gqa_impress_code_20261117T185832Z/main/paired.csv),
[IMPRESS layer별 통계](results/mt_gqa_impress_code_20261117T185832Z/main/impress_layers.csv),
[실험 계약](docs/mt_gqa_impress_code_contract.md).

## 42. 실험 B — LLaVA-1.5 × MT-VQA 25k, IMPRESS = 공개 구현 (2026-11-19)

41절과 같은 IMPRESS 코드로 LLaVA-1.5-7B × MT-VQA-v2-reconstructed-25k를 쟀다.
25,000장 × 3턴 × 4 arm = 300,000요청, 35.3시간, 검증 1–8 모두 PASS. 공식 ten-answer VQA score다.

| 방법 | Followup score | TTFT 평균 | p50 | p95 | SSD MB/followup |
|---|---:|---:|---:|---:|---:|
| ReComp | 48.61 | 122.6 ms | 133.0 ms | 135.9 ms | 0.00 |
| FullLoad | 48.59 | 118.4 ms | 117.8 ms | 129.0 ms | 301.99 |
| IMPRESS | 48.11 | 240.6 ms | 237.8 ms | 268.4 ms | 263.35 |
| Ours | 47.21 | 74.7 ms | 73.9 ms | 81.2 ms | 75.50 |

Ours − IMPRESS −0.91 pp(CI −1.09~−0.72), Ours − FullLoad −1.38 pp(CI −1.55~−1.21),
IMPRESS − FullLoad −0.47 pp(CI −0.62~−0.33). Ours TTFT는 FullLoad 대비 0.631×, ReComp 대비 0.610×다.
IMPRESS fallback 47.96%, 평균 Jaccard 0.342.

[보고서](results/llava15_mtvqa_impress_code_20261118T053221Z/report.md),
[실험 계약](docs/llava15_mtvqa_impress_code_contract.md).

## 43. Ours: 중요도 순 재배열을 빼도 되는가 (2026-11-20)

Ours는 이미지 토큰을 VisionZip 점수 내림차순으로 재배열해 저장하고 GPU cache에도 그 순서로 올린다
(layer l은 저장 행 [0, k_l)). 지금은 25%만 저장하고 전부 읽으므로 저장 순서가 읽기량을 바꾸지 않는다.
packed store에 `row_order="original"` 옵션을 추가했다(기본값은 기존 재배열 그대로).
layer별 토큰 집합과 k_l은 같고, 그 집합을 원래 이미지 토큰 순서로 저장해 GPU cache의 원래 위치에 올리며
나머지 위치는 mask로 가린다. 파일 구성·비동기 읽기 순서·읽기 호출 수는 같고, 메타데이터에는 중요도 순열 대신
layer별 원래 인덱스를 복원하는 표만 둔다.

41절과 같은 조건(398장, ReComp / FullLoad / Ours(재배열) / Ours(원래 순서), 48,732요청)에서 쟀다.
gate(4장 → DEV 40장): 두 store의 같은 토큰 K·V 행이 비트 단위로 같음(DEV 1,397,760행 중 차이 0),
원래 순서의 동기 = 비동기, 두 번 실행 시 토큰 동일, ReComp·FullLoad·Ours(재배열)의 토큰이 41절 실행과 같음,
기존 테스트 통과가 모두 PASS였다. "질문 무관" gate는 layer별 인덱스 표·행 수·배치가 질문과 무관한지로 판정했다
(사용자 결정). T1에서 캡처되는 Visual KV 값 자체는 프롬프트의 토큰 길이에 따라 달라지며, 이는 두 방식 모두 같다.

| 방법 | Followup EM | TTFT 평균 | p50 | p95 | SSD MB/followup | 읽기 호출 수 |
|---|---:|---:|---:|---:|---:|---:|
| ReComp | 68.48% | 529.4 ms | 532.6 ms | 592.6 ms | 0.0 | 0 |
| FullLoad | 68.38% | 487.4 ms | 492.0 ms | 578.6 ms | 1173.9 | 64 |
| Ours(재배열) | 67.42% | 148.3 ms | 149.0 ms | 169.6 ms | 308.0 | 33 |
| Ours(원래 순서) | 67.54% | 148.2 ms | 148.7 ms | 170.7 ms | 308.0 | 33 |

실행 전에 고정한 판정은 **"빼도 됨"**이다. (a) 정답률 차이(원래 순서 − 재배열) +0.12 pp, 95% CI −0.07~+0.33으로
하한이 −0.5 pp보다 크다(차이 자체는 미입증). (b) TTFT 평균 비율 0.999 ≤ 1.02. (c) followup 8,122쌍 모두
읽기 바이트와 읽기 호출 수가 같다. 두 방식의 생성 토큰이 다른 요청은 T2 41건, T3 40건이다.
T1 저장에서는 행 골라내기가 60.4 → 13.4 ms, 메타데이터가 102 KB → 46 KB로 줄었다.
두 Ours의 arm 순서는 블록마다 자리를 맞바꿔 직전 arm 구성을 같게 했다.
25%보다 많이 저장하고 일부만 읽는 구성(재배열은 구간 앞부분만 읽을 수 있다)은 재지 않았다.

[보고서](results/mt_gqa_ours_order_20261120T052725Z/report.md),
[판정](results/mt_gqa_ours_order_20261120T052725Z/verdict.json),
[실험 계약](docs/mt_gqa_ours_order_contract.md).

## 44. 실험 A 표의 Ours 행 교체 (2026-11-21)

41절 표에서 Ours 행만 43절의 Ours(원래 순서)로 바꾼 표다. ReComp·FullLoad·IMPRESS는 41절 값 그대로다.
43절 실행의 ReComp·FullLoad·Ours(재배열) 토큰이 41절과 모두 같았으므로 정답률과 정답률 차이는 정확하다.
TTFT는 Ours만 11/20, 나머지는 11/17에 잰 값이다(같은 실행 비율은 FullLoad 대비 0.304×, ReComp 대비 0.280×).

| 방법 | Followup EM | TTFT 평균 | 비교 (정답률, 95% CI) |
|---|---:|---:|---|
| ReComp | 68.48% | 530.1 ms | |
| FullLoad | 68.38% | 489.5 ms | |
| IMPRESS | 60.63% | 727.8 ms | |
| Ours | 67.54% | 148.2 ms | − IMPRESS +6.92 pp [+5.95, +7.90]; − FullLoad −0.84 [−1.45, −0.23]; − ReComp −0.94 [−1.55, −0.33] |

[보고서](results/mt_gqa_impress_code_ours_original_update/report.md) (`scripts/205_report_mt_gqa_ours_swap.py`).

## 45. LLaVA-1.5 × MT-GQA 본실험: ReComp / FullLoad / IMPRESS / Ours (2026-11-21)

43절의 원래 순서 저장(`row_order="original"`)을 LLaVA-1.5 경로(`mmimpress/llava15/store.py`, `serve.py`)에 옮겼다.
기본값은 기존 재배열 그대로이고, 원래 순서는 옵션이다. 새 store 형식은 layer별 토큰 집합과 k_l(PYR-b20, 합계 4,608행)이
재배열 store와 같고, 원래 이미지 토큰 순서로 저장해 GPU cache의 원래 위치에 올린다. IMPRESS는 11/18 실행(42절)의 구현과
설정을 그대로 썼다. 398장, followup T2–T3, 48,732요청을 한 실행에서 쟀다. 측정 보고이며 판정은 두지 않는다.

gate(4장 → DEV 40장): Ours store의 K·V 행이 재배열 store의 같은 토큰 행과 비트 단위로 같음, 질문 무관,
Ours 동기 = 비동기, 반복 실행 동일, IMPRESS r100 = FullLoad, ReComp 토큰이 11/12 실행과 같음, 기존 테스트 새 실패 없음이
모두 PASS였다. 본실험은 중단 없이 2.6시간 걸렸다. T1 생성 토큰은 4,061개 대화 모두 네 방법에서 같고,
ReComp 토큰은 11/12 실행과 12,183/12,183 일치했다.

| 방법 | Followup EM | TTFT 평균 | p50 | p95 | SSD MB/followup | 읽기 호출 수 |
|---|---:|---:|---:|---:|---:|---:|
| ReComp | 65.28% | 126.1 ms | 134.5 ms | 136.7 ms | 0.0 | 0 |
| FullLoad | 65.37% | 116.1 ms | 115.4 ms | 123.2 ms | 302.0 | 64 |
| IMPRESS | 64.52% | 244.8 ms | 243.8 ms | 260.9 ms | 267.6 | 99 |
| Ours | 63.46% | 74.0 ms | 73.5 ms | 79.7 ms | 75.5 | 32 |

짝지은 정답률 차이(이미지 단위 bootstrap 95% CI): Ours − IMPRESS −1.06 pp [−1.80, −0.34],
Ours − FullLoad −1.91 [−2.65, −1.18], Ours − ReComp −1.82 [−2.55, −1.12], IMPRESS − FullLoad −0.85 [−1.45, −0.26],
FullLoad − ReComp +0.09 [−0.18, +0.36]. TTFT 비율은 Ours/FullLoad 0.637×, Ours/ReComp 0.587×, Ours/IMPRESS 0.302×,
IMPRESS/FullLoad 2.109×다. IMPRESS는 fallback 51.5%, 평균 Jaccard 0.337, K·V chunk 읽기 비율 83.9%였다.
T1 저장은 이미지당 FullLoad 318.8 MB / 290 ms, IMPRESS 319.2 MB / 533 ms(재배치 포함), Ours 78.1 MB / 117 ms다.
DEV 40장 참고값: Ours − Ours(재배열) +0.66 pp [0.00, +1.34], TTFT 비율 1.005×, 읽기 바이트·호출 수 차이 없음.

[보고서](results/llava15_mt_gqa_main_20261120T165001Z/report.md),
[실험 계약](docs/llava15_mt_gqa_main_contract.md),
코드 `scripts/206_eval_llava15_mt_gqa_main.py`(실행), `207`(gate), `208`(보고서), `scripts/run_llava15_mt_gqa_main.sh`(드라이버),
테스트 `tests/test_llava15_original_order.py`.

## 46. ConvBench 본실험: ReComp / FullLoad / IMPRESS / Ours (2026-11-24)

ConvBench 577대화 × 3턴에서 LLaVA-NeXT-7b와 LLaVA-1.5-7b의 네 방법을 쟀다(2모델 × 4방법 × 577 × 3 = 13,848요청).
설정은 11/22 점검 실행(`docs/convbench_baseline_alignment.md`: 원본 LLaVA 토큰열, 생성 상한 1024, 판정기 Llama-3.1-8B-Instruct,
판정 출력 상한 2048, 공식 2차 추출)에서 동결한 그대로다. 공통: NF4/BF16/eager, FP16 SSD KV, greedy, 모든 방법이 T1을 픽셀부터 계산,
T2–T3는 자기 방법의 생성 이력, 요청 전 page cache drop, 저장된 KV를 읽는 세 방법은 비동기 읽기.
FullLoad·IMPRESS는 LLaVA-NeXT 41절, LLaVA-1.5 45절 실행과 같은 구현이고, Ours는 재배열 없는 원래 순서 store(총 KV 25 %;
LLaVA-NeXT PYR-beta-raw(43–44절), LLaVA-1.5 PYR-b20(45절))다.
측정 보고이며 판정은 두지 않는다.

gate(4대화 → 파일럿 40대화, 모델마다): 기존 테스트 새 실패 없음, ReComp = 점검 실행, Ours 동기 = 비동기·반복 동일,
IMPRESS 유지 100% = 같은 store의 FullLoad loader, T1 토큰이 네 방법에서 같음, 판정기가 점검 실행의 판정을 글자까지 재현이
두 모델 모두 PASS였다. 분리 실행한 드라이버가 재시작 없이 38.6시간 돌았고 실패한 요청은 0건이다.
ReComp는 점검 실행과 모델마다 1,731/1,731 요청 같았고, T1 생성 토큰은 577/577 대화에서 네 방법이 같았다.

품질(승률 %, 분모 577, 판정 불가는 0승):

| 모델 | 방법 | S1 | S2 | S3 | 평균 |
|---|---|---:|---:|---:|---:|
| LLaVA-NeXT | ReComp | 9.19 | 8.49 | 7.63 | 8.43 |
| | FullLoad | 8.32 | 9.36 | 6.59 | 8.09 |
| | IMPRESS | 7.45 | 10.40 | 6.24 | 8.03 |
| | Ours | 7.28 | 9.19 | 5.72 | 7.39 |
| LLaVA-1.5 | ReComp | 4.85 | 4.16 | 4.51 | 4.51 |
| | FullLoad | 4.33 | 2.77 | 4.16 | 3.76 |
| | IMPRESS | 3.99 | 4.33 | 4.51 | 4.27 |
| | Ours | 3.99 | 3.99 | 4.85 | 4.27 |

평균 점수의 짝지은 차이(대화 단위 bootstrap 95% CI)는 두 모델 모두 모든 비교에서 0을 포함한다.
LLaVA-NeXT: Ours − ReComp −1.04 pp [−2.37, +0.23], Ours − FullLoad −0.69 [−1.96, +0.52], Ours − IMPRESS −0.64 [−1.91, +0.58],
FullLoad − ReComp −0.35 [−1.50, +0.81]. LLaVA-1.5: Ours − ReComp −0.23 [−1.21, +0.81], Ours − FullLoad +0.52 [−0.46, +1.50],
Ours − IMPRESS −0.00 [−0.98, +0.98], FullLoad − ReComp −0.75 [−1.56, +0.06].

시스템(재사용 턴 T2–T3 평균):

| 모델 | 방법 | TTFT 평균 | p50 | p95 | SSD MB/followup | 읽기 호출 수 |
|---|---|---:|---:|---:|---:|---:|
| LLaVA-NeXT | ReComp | 608.8 ms | 590.0 | 869.8 | 0.0 | 0 |
| | FullLoad | 547.1 ms | 541.9 | 762.8 | 1,152.7 | 64.0 |
| | IMPRESS | 799.2 ms | 795.7 | 1,047.5 | 1,010.2 | 131.5 |
| | Ours | 219.5 ms | 206.4 | 313.1 | 302.3 | 33.0 |
| LLaVA-1.5 | ReComp | 161.3 ms | 147.9 | 244.0 | 0.0 | 0 |
| | FullLoad | 131.9 ms | 123.9 | 166.9 | 302.0 | 64.0 |
| | IMPRESS | 265.5 ms | 258.8 | 305.0 | 259.3 | 101.0 |
| | Ours | 92.0 ms | 84.0 | 116.6 | 75.5 | 32.0 |

TTFT 비율은 LLaVA-NeXT Ours/FullLoad 0.401×, Ours/ReComp 0.361×, Ours/IMPRESS 0.275×, IMPRESS/FullLoad 1.461×,
LLaVA-1.5 0.698×, 0.570×, 0.346×, 2.014×다(CI 폭 ±0.01 이내). IMPRESS는 fallback 47.5 % / 42.5 %, 평균 Jaccard 0.346 / 0.352,
K·V chunk 읽기 비율 82.3 % / 81.1 %였다. T1 저장은 대화당 LLaVA-NeXT FullLoad 1,262 MB / 1.06 s, IMPRESS 쓰기 2,491 MB / 2.02 s
(재배치 포함), Ours 321 MB / 0.48 s, LLaVA-1.5 335 MB / 0.32 s, 652 MB / 0.57 s, 94 MB / 0.14 s다. 4096 토큰을 넘는 입력은
LLaVA-NeXT T3에서 8건(Ours 7건)이었고 모두 정상 처리됐다. 장치 쓰기량은 3.227 TB(예상 3.21 TB), SMART는 권한이 없어 재지 못했다.

0단계(보고만): 11/20–11/21 LLaVA-NeXT의 MT-GQA·MT-VQA 프롬프트는 원본 LLaVA 토큰화와 비교해 `<image>` 직후의 `▁` 한 토큰이
빠져 있다(표본 120/120). LLaVA-1.5는 불일치가 없다. 고치지 않았고 그 영향은 재지 않았다.

[보고서](results/convbench_main_20261122T103401Z/report.md),
[실험 계약](docs/convbench_main_contract.md), [점검 실행 설정](docs/convbench_baseline_alignment.md),
[점검 실행 보고서](results/convbench_alignment_20261121T083134Z/report.md),
코드 `scripts/216`(0단계), `217`(실행; LLaVA-NeXT는 `209`, LLaVA-1.5는 `206`의 방법 호출을 import), `218`(gate), `219`(판정),
`220`(보고서), `221` + `scripts/run_convbench_main.sh`(드라이버), `scripts/convbench_main_common.py`,
점검 실행 `scripts/212`–`215`, 테스트 `tests/test_convbench_main.py`.
대화별 답(`<model>/<phase>/conversations/`)과 판정문(`judge/<model>/judgments/`)을 함께 올렸고, 판정 cache와 1 MB 넘는 원시 판정 로그는 올리지 않았다.

## 47. LLaVA-NeXT × MT-GQA 본실험 v2: 원본 LLaVA 토큰열 (2026-11-24)

46절 0단계에서 찾은 토큰 차이(`<image>` 직후 `▁` 한 토큰 누락)를 LLaVA-NeXT MT-GQA 경로에서 고치고(`mmimpress/mt_gqa_tokens.py`,
`tokenization="official"`; 기존 경로는 `"legacy"` 옵션으로 남김) 네 방법을 한 실행에서 다시 쟀다. 398장, followup T2–T3,
48,732요청. 이 실행이 LLaVA-NeXT × MT-GQA의 기준 행이 된다. 측정 보고이며 판정은 두지 않는다.

gate: 기존 본실험이 보낸 프롬프트 48,732개가 고친 경로에서 원본 LLaVA 토큰 ID와 모두 같음(기존 경로 0개), LLaVA-1.5 경로 불변,
기존 경로 옵션으로 11/20 ReComp 재현(147/147), Ours 동기 = 비동기·반복 동일, IMPRESS 유지 100% = FullLoad loader,
T1 토큰이 네 방법에서 같음, 기존 테스트 새 실패 없음이 모두 PASS였다. 본실험 요청마다 확인한 토큰 ID도 48,732/48,732 일치했다.

| 방법 | Followup EM | TTFT 평균 | p50 | p95 | SSD MB/followup | 읽기 호출 수 |
|---|---:|---:|---:|---:|---:|---:|
| ReComp | 68.73% | 529.2 ms | 532.0 | 595.3 | 0.0 | 0 |
| FullLoad | 68.46% | 478.1 ms | 481.1 | 588.5 | 1,173.9 | 64.0 |
| IMPRESS | 61.09% | 725.3 ms | 729.1 | 854.4 | 1,052.5 | 123.9 |
| Ours | 67.46% | 149.5 ms | 149.5 | 173.5 | 308.0 | 33.0 |

짝지은 정답률 차이(이미지 단위 bootstrap 95% CI): Ours − IMPRESS +6.37 pp [+5.36, +7.40], Ours − FullLoad −1.00 [−1.60, −0.39],
Ours − ReComp −1.27 [−1.87, −0.68], IMPRESS − FullLoad −7.36 [−8.42, −6.32], FullLoad − ReComp −0.27 [−0.49, −0.06].
TTFT 비율은 Ours/FullLoad 0.313×, Ours/ReComp 0.282×, Ours/IMPRESS 0.206×, IMPRESS/FullLoad 1.517×다.

[보고서](results/mt_gqa_main_v2_20261124T051939Z/report.md), [실험 계약](docs/mt_gqa_main_v2_contract.md),
코드 `mmimpress/mt_gqa_tokens.py`, `scripts/222`(실행; `209`의 방법 호출을 import), `223`(gate), `224`(보고서),
`scripts/run_mt_gqa_main_v2.sh`(드라이버), 테스트 `tests/test_mt_gqa_main_v2.py`.

## 48. HyperInfer 이식과 MT-GQA 측정: 공개 코드의 시간 예산 (2026-11-25)

비교 기준을 IMPRESS에서 HyperInfer(IEEE TC 2026, 공개 코드 ISCS-ZJU/HyperInfer `91df7a2`)로 바꾸기 위해,
IMPRESS 이식 위에 HyperInfer의 다음 layer KV prefetch를 옮겼다(`mmimpress/hyperinfer.py`; 출처 대조표
`docs/hyperinfer_port_contract.md`의 v1 사본은 실행 디렉터리의 `PORT_TABLE.md`). layer l 계산 중에 worker가 layer l+1의
probe key와 예측 chunk(K → V, chunk 번호 순)를 읽고, 공개 코드의 시간 예산(chunk당 읽기 시간 상수, 첫 요청의 절반 규칙)으로
멈춘다. 선택은 IMPRESS와 같고 빠진 KV만 동기로 읽는다. HyperInfer만 두 모델에서 쟀고 나머지 네 방법은 47절·45절 기록과 짝지었다.

gate(4장 → DEV 40장): 공개 코드 로직 대조, prefetch 끔 ≡ IMPRESS, 출력 = IMPRESS, 기존 IMPRESS 기록과 일치,
읽지 않은 KV를 쓰지 않음(NaN 주입), 동기 ≡ 비동기, 반복 동일, 기존 테스트 새 실패 없음이 두 모델 모두 PASS였다.
본실험 생성 토큰은 두 모델 모두 기존 IMPRESS 기록과 12,183/12,183 같았다(EM = IMPRESS).

| 모델 | HyperInfer EM | HyperInfer TTFT | IMPRESS TTFT | HyperInfer / IMPRESS (같은 실행 DEV) | Ours / HyperInfer | prefetch 대기 / 요청 | prefetch로 채운 비율 |
|---|---:|---:|---:|---:|---:|---:|---:|
| LLaVA-NeXT | 61.09% | 777.0 ms | 725.3 ms | 1.071 (1.084) | 0.192 | 107.9 ms | 27.2% |
| LLaVA-1.5 | 64.52% | 254.9 ms | 244.8 ms | 1.041 (1.072) | 0.290 | 41.9 ms | 54.2% |

HyperInfer가 IMPRESS보다 느렸다. layer당 GPU 계산 시간(≈ 1.6–1.9 ms)보다 worker 작업(probe key 읽기 + chunk 읽기)이 길어
예산 안에서도 매 layer가 다음 선택 전에 prefetch를 기다렸다.

[보고서](results/mt_gqa_hyperinfer_20261124T171039Z/report.md), [실험 계약](docs/mt_gqa_hyperinfer_contract.md),
상수 `docs/mt_gqa_hyperinfer_chunk_times.json`, 코드 `mmimpress/hyperinfer.py`, `scripts/225`(실행), `226`(gate), `227`(보고서),
`scripts/run_mt_gqa_hyperinfer.sh`(드라이버), 테스트 `tests/test_hyperinfer.py`.

## 49. HyperInfer MT-GQA 재측정: 계산이 끝나면 prefetch를 멈춤 (2026-11-25)

48절에서 prefetch 멈춤 방식만 논문 IV-C / Fig. 10(c)대로 바꿨다(`mmimpress/hyperinfer_v2.py`). layer l의 GPU 계산이 끝나면
(다음 layer hook 첫머리의 `torch.cuda.synchronize()` 반환) worker는 새 읽기를 시작하지 않고 진행 중이던 읽기 하나만 끝낸다.
시간 예산·chunk 시간 상수·절반 규칙은 쓰지 않는다. 출처 대조표 `docs/hyperinfer_port_contract.md`는 이 구현에 맞게 고쳤다.
HyperInfer만 다시 쟀고 나머지는 48절과 같이 짝지었다.

gate(4장 → DEV 40장): 출력 = IMPRESS, prefetch 끔 ≡ IMPRESS, 읽지 않은 KV를 쓰지 않음, 반복 동일, 멈춤 확인(계산 종료 뒤 시작된
prefetch 읽기 0건), 기존 테스트 새 실패 없음이 두 모델 모두 PASS였다. 본실험 생성 토큰은 두 모델 모두 기존 IMPRESS 기록과 12,183/12,183 같았다.

| 모델 | HyperInfer TTFT (48절) | HyperInfer / IMPRESS [95% CI] (같은 실행 DEV) | Ours / HyperInfer | prefetch 대기 / 요청 | prefetch로 채운 비율 | layer당 계산 시간 | 창 안에 끝난 읽기 / layer |
|---|---:|---:|---:|---:|---:|---:|---:|
| LLaVA-NeXT | 727.6 ms (777.0) | 1.003 [0.998, 1.009] (0.990) | 0.205 | 0.63 ms | 1.6% | 1.90 ms | 0.39 |
| LLaVA-1.5 | 235.4 ms (254.9) | 0.961 (0.974) | 0.314 | 0.21 ms | 19.4% | 1.64 ms | 2.02 |

기다림은 사라졌지만, layer당 계산 시간 안에서 probe key 읽기(NeXT 1.25 ms, 1.5 0.50 ms)가 대부분을 차지해 미리 읽히는 KV가
적다. 그래서 HyperInfer는 IMPRESS와 거의 같다(LLaVA-1.5에서 4% 빠름).

[보고서](results/mt_gqa_hyperinfer_v2_20261125T034057Z/report.md), [실험 계약](docs/mt_gqa_hyperinfer_v2_contract.md),
[출처 대조표](docs/hyperinfer_port_contract.md), 코드 `mmimpress/hyperinfer_v2.py`, `scripts/228`(실행), `229`(gate), `230`(보고서),
`scripts/run_mt_gqa_hyperinfer_v2.sh`(드라이버), 테스트 `tests/test_hyperinfer_v2.py`.

## 50. ConvBench에서 HyperInfer 측정 (2026-11-25)

49절의 HyperInfer 구현과 설정을 그대로 46절 ConvBench 실행기에 연결해 HyperInfer만 두 모델에서 쟀다
(모델당 577대화 × 3턴 = 1,731요청). ReComp·FullLoad·IMPRESS·Ours는 46절 기록과 같은 대화·같은 턴끼리 짝지었다.
ConvBench는 이미지 뒤 텍스트가 길어 layer당 계산 시간이 MT-GQA보다 길다. 측정 보고이며 판정은 두지 않는다.

gate(4대화 → 파일럿 40대화, 모델마다): 출력 = 같은 세션의 IMPRESS(생성 토큰과 layer별 선택 집합), prefetch 끔 ≡ IMPRESS
(토큰·읽기 바이트·읽기 호출 수), 읽지 않은 KV를 쓰지 않음, 반복 동일, 멈춤 확인, 파일럿 토큰 = 기존 IMPRESS 기록, 기존 테스트
새 실패 없음이 두 모델 모두 PASS였다. 드라이버는 재시작 없이 6.0시간 돌았고 실패한 요청은 0건, 장치 쓰기량은 2.037 TB(예상 2.026 TB)다.
본실험 생성 토큰이 두 모델 모두 기존 IMPRESS 기록과 1,731/1,731 같아서, 품질 점수는 IMPRESS의 판정을 그대로 썼다
(LLaVA-NeXT 평균 8.03, LLaVA-1.5 4.27).

| 모델 | HyperInfer TTFT (T2–T3) | HyperInfer / IMPRESS [95% CI] | 같은 실행 파일럿 | Ours / HyperInfer | HyperInfer / FullLoad | layer당 계산 시간 (MT-GQA) | prefetch로 채운 비율 (MT-GQA) |
|---|---:|---:|---:|---:|---:|---:|---:|
| LLaVA-NeXT | 741.7 ms | 0.928 [0.923, 0.933] | 0.948 [0.932, 0.963] | 0.296 | 1.356 | 3.35 ms (1.90) | 12.6% (1.6%) |
| LLaVA-1.5 | 250.7 ms | 0.944 [0.940, 0.948] | 0.945 [0.927, 0.964] | 0.367 | 1.901 | 1.98 ms (1.64) | 26.4% (19.4%) |

이미지 뒤 텍스트가 길수록 prefetch로 채우는 비율이 늘었다. LLaVA-NeXT에서 텍스트 길이 사분위 Q1(평균 97토큰)은
HyperInfer/IMPRESS 0.955, Q4(평균 654토큰)는 채운 비율 31.2%, 0.886이었다. 총 읽기 바이트는 IMPRESS 대비 ×1.0006 / ×1.0018이고
읽기 호출 수는 2.5배 / 2.1배다. 4096 토큰을 넘는 입력은 LLaVA-NeXT T3에서 8건이었고 모두 정상 처리됐다.
HyperInfer는 11/25, 나머지 네 방법은 11/22–24 실행이라 날짜 간 변동이 섞인다. 파일럿에서 다시 잰 IMPRESS는 기존 대비 1.004 / 0.979였다.

[보고서](results/convbench_hyperinfer_20261125T131424Z/report.md), [실험 계약](docs/convbench_hyperinfer_contract.md),
코드 `scripts/convbench_hyperinfer_common.py`, `scripts/231`(실행; `217` 실행기에 `228`·`225`의 HyperInfer 요청 함수를 연결),
`232`(gate), `233`(보고서), `234` + `scripts/run_convbench_hyperinfer.sh`(드라이버), `235`(판정; 이번에는 쓰지 않음),
테스트 `tests/test_convbench_hyperinfer.py`. 대화별 답(`<model>/<phase>/conversations/`)을 함께 올렸다.

## 51. Ours = 균등 25%: 모든 조합의 최종 표 (2026-11-29 – 12-07)

**이 표는 65절의 표로 대체됐다(최종 구성 `gpu_copy="worker_stream"`, 변환은 전부 GPU로 다시 잰 값). IMPRESS는 최종 표에서 제외했다.**

**Ours = 균등 25%로 변경(PyramidKV 배분 제외).**

Ours에서 PyramidKV식 layer 배분(LLaVA-NeXT `PYR-beta-raw`, LLaVA-1.5 `PYR-b20`)을 뺐다. 새 Ours는 image-only VisionZip 중요도로
고른 토큰을 **모든 layer에서 똑같이 k_l = ceil(0.25·N)개** 남기고, 원래 토큰 순서로 packed store에 저장해 비동기로 읽는다.
그 밖의 것은 기존 Ours와 같다. 균등 벡터는 기존 문서를 그대로 썼다(LLaVA-NeXT
`results/layer_budget_kv25_20261105T125754Z/layer_budget_llava_U.json`, LLaVA-1.5
`results/llava15_mt_gqa_20261112T062708Z/layer_budget_llava15_U25.json`).
방법 이름은 ReComp, FullLoad, IMPRESS, HyperInfer, Ours다. 기존 PYR Ours는 이 표에 넣지 않고 각 절의 참고 행으로만 둔다.
측정 보고이며 판정은 두지 않는다.

품질과 TTFT(재사용 턴 T2–T3 평균). MT-GQA는 followup EM(%), ConvBench는 S1–S3 평균 승률(%), MT-VQA는 공식 VQA score다.

| 모델 | 데이터셋 | 지표 | ReComp | FullLoad | IMPRESS | HyperInfer | Ours |
|---|---|---|---:|---:|---:|---:|---:|
| LLaVA-NeXT | MT-GQA | EM (%) | 68.73 | 68.46 | 61.09 | 61.09 | **66.46** |
| | | TTFT (ms) | 529.2 | 478.1 | 725.3 | 727.6 | **142.9** |
| LLaVA-1.5 | MT-GQA | EM (%) | 65.28 | 65.37 | 64.52 | 64.52 | **63.28** |
| | | TTFT (ms) | 126.1 | 116.1 | 244.8 | 235.4 | **73.6** |
| LLaVA-NeXT | ConvBench | 승률 (%) | 8.43 | 8.09 | 8.03 | 8.03 | **6.99** |
| | | TTFT (ms) | 608.8 | 547.1 | 799.2 | 741.7 | **199.0** |
| LLaVA-1.5 | ConvBench | 승률 (%) | 4.51 | 3.76 | 4.27 | 4.27 | **4.27** |
| | | TTFT (ms) | 161.3 | 131.9 | 265.5 | 250.7 | **89.6** |
| LLaVA-1.5 | MT-VQA 25k | VQA score | 48.61 | 48.59 | 48.11 | **48.11** | **47.23** |
| | | TTFT (ms) | 122.6 | 118.4 | 240.6 | **242.1** | **74.0** |
| LLaVA-NeXT | MT-VQA 25k | VQA score | **51.83** | **51.85** | (본실험 없음) | **48.55** | **50.21** |
| | | TTFT (ms) | **529.9** | **529.4** | (본실험 없음) | **744.1** | **161.8** |

굵은 값만 이번 작업에서 새로 쟀고, 나머지는 기존 실행의 같은 이미지·대화·턴 기록이다(MT-GQA: 45·47·49절, ConvBench: 46·50절, LLaVA-1.5 MT-VQA: 42절). 조합별 내용은 52–56절에 있다.
굵지 않은 값과의 비교는 **날짜가 다른 실행끼리의 비교다.** 날짜 간 변동은 각 절의 파일럿에서 FullLoad를 같은 세션에 다시 재서 적었다.
LLaVA-NeXT × MT-VQA는 ReComp·FullLoad·HyperInfer·Ours를 한 실행에서 번갈아 쟀고, IMPRESS는 본실험 없이 dev 40장에서만 쟀다(56절).

이 작업을 시작하면서 진행 중이던 MT-VQA 실행(`runs/mtvqa_main_v2_20261128T191655Z`, Ours가 PYR 배분)은 이미지 경계에서 멈췄다
(2026-11-29T15:16:18Z, LLaVA-1.5 본실험 22,342 / 25,000장, 요청 135,108건, 장치 쓰기량 16.13 TB, LLaVA-NeXT는 시작 전).
그 부분 결과는 HyperInfer arm을 포함해 표에 쓰지 않는다. 기록:
[STATUS_STOPPED.json](results/mtvqa_main_v2_20261128T191655Z/STATUS_STOPPED.json).

공통 코드: `scripts/ours_uniform_common.py`(기존 실행기를 import한 뒤 Ours 벡터 상수만 균등 문서로 바꾸고 새 arm 이름을 등록;
store 행 비교, 짝지은 bootstrap), `scripts/run_ours_uniform_chain.sh`(실행을 차례로 돌리는 분리 실행기; 한 실행이 gate FAIL이나 오류로
끝나면 `results/ours_uniform_chain/STOPPED.json`을 쓰고 뒤 실행을 시작하지 않는다). 기존 코드·결과는 고치지 않았다(새 파일만 추가).

## 52. LLaVA-NeXT × MT-GQA: Ours(균등 25%) (2026-11-29)

47절 실행기(`scripts/222`, `tokenization="official"`)의 방법 호출을 그대로 import해 Ours만 균등 벡터로 바꿔 쟀다
(398장, 4,061대화 × 3턴 = 12,183요청). 실행 조건은 47절과 같다(NF4/BF16/eager, FP16 SSD KV, greedy, 요청 전 page cache drop,
비동기 읽기, T2–T3는 자기 생성 이력). ReComp·FullLoad·IMPRESS는 47절(`runs/mt_gqa_main_v2_20261124T051939Z`), HyperInfer는
49절(`runs/mt_gqa_hyperinfer_v2_20261125T034057Z`)의 같은 이미지·대화·턴 기록과 짝지었다.

gate(4장 → DEV 40장)는 모두 PASS였다: 모든 layer k_l = ceil(0.25·N)이고 읽기 바이트가 기존 Ours와 같음(요청 98/98, 756/756),
Ours store의 K·V 행이 같은 이미지 FullLoad store의 같은 토큰 행과 비트 단위로 같음(DEV K·V 1,397,760행·separator 97,792행 중 다른 행 0),
질문 무관(인덱스 표·행 수·배치; 40/40장), 동기 = 비동기와 두 번 실행 동일(1,134/1,134), T1 생성 토큰 = 기존 다섯 기록(378/378대화),
기존 테스트 새 실패 없음(4.57.6 1,001개, 5.13.1 1,019개; 새 테스트 23개 통과).

| 방법 | 실행일 (UTC) | followup EM (%) | TTFT 평균 (ms) | p50 | p95 | SSD MB/followup | 읽기 호출 수 |
|---|---|---:|---:|---:|---:|---:|---:|
| ReComp | 11-24 | 68.73 | 529.2 | 532.0 | 595.3 | 0.0 | 0.0 |
| FullLoad | 11-24 | 68.46 | 478.1 | 481.1 | 588.5 | 1,173.9 | 64.0 |
| IMPRESS | 11-24 | 61.09 | 725.3 | 729.1 | 854.4 | 1,052.5 | 123.9 |
| HyperInfer | 11-25 | 61.09 | 727.6 | 733.1 | 866.3 | 1,052.5 | 165.9 |
| **Ours** | 11-29 | **66.46** | **142.9** | 143.3 | 160.7 | 308.0 | 33.0 |

| 비교 (이미지 단위 bootstrap 95% CI) | EM 차이 (pp) | TTFT 비율 |
|---|---:|---:|
| Ours − HyperInfer | +5.37 [+4.40, +6.34] | 0.196 [0.195, 0.198] |
| Ours − IMPRESS | +5.37 [+4.40, +6.34] | 0.197 [0.196, 0.198] |
| Ours − FullLoad | −1.99 [−2.71, −1.27] | 0.299 [0.297, 0.301] |
| Ours − ReComp | −2.27 [−2.99, −1.53] | 0.270 [0.268, 0.272] |

참고 행(비교표에 넣지 않음): 기존 Ours(`PYR-beta-raw`, 11-24)는 EM 67.46 %, TTFT 149.5 ms였다. Ours(균등) − 기존 Ours는
EM −1.00 [−1.57, −0.41] pp, TTFT 비율 0.956 [0.953, 0.959]이고 읽기 바이트는 8,122/8,122 followup에서 같다.
날짜 간 변동: DEV 40장에서 같은 세션에 다시 잰 FullLoad의 followup TTFT는 기존 기록 대비 1.016 [0.990, 1.041]이고 생성 토큰은
1,134/1,134요청에서 같았다. 같은 세션 안의 Ours / FullLoad는 0.298 [0.290, 0.307]다. 본실험은 Ours 한 arm만 돌았고(기존 본실험은
대화마다 4 arm을 번갈아 돌림), 요청 구간 1.23시간, 드라이버 전체 2.0시간, 장치 쓰기량 241 GB(예상 233 GB)다.

[보고서](results/ours_uniform_mtgqa_next_20261129T154231Z/report.md), [실험 계약](docs/ours_uniform_mtgqa_next_contract.md),
[arms.csv](results/ours_uniform_mtgqa_next_20261129T154231Z/arms.csv), [paired.csv](results/ours_uniform_mtgqa_next_20261129T154231Z/paired.csv),
코드 `scripts/252`(실행), `253`(gate), `254`(보고서), `scripts/run_ours_uniform_mtgqa.sh`(드라이버), 테스트 `tests/test_ours_uniform.py`.

## 53. LLaVA-1.5 × MT-GQA: Ours(균등 25%) (2026-11-29)

45절 실행기(`scripts/206`)의 방법 호출을 import해 52절과 같은 방식으로 Ours만 쟀다(398장, 12,183요청, 모든 이미지 N = 576, k = 144).
ReComp·FullLoad·IMPRESS는 45절(`runs/llava15_mt_gqa_main_20261120T165001Z`), HyperInfer는 49절 기록과 짝지었다.
gate(4장 → DEV 40장)는 52절과 같은 항목이 모두 PASS였다(읽기 바이트 = 기존 Ours 756/756, DEV K·V 368,640행 중 다른 행 0,
질문 무관 40/40장, 동기 = 비동기·반복 동일 1,134/1,134, T1 토큰 = 기존 다섯 기록 378/378대화, 기존 테스트 새 실패 없음).

| 방법 | 실행일 (UTC) | followup EM (%) | TTFT 평균 (ms) | p50 | p95 | SSD MB/followup | 읽기 호출 수 |
|---|---|---:|---:|---:|---:|---:|---:|
| ReComp | 11-20 | 65.28 | 126.1 | 134.5 | 136.7 | 0.0 | 0.0 |
| FullLoad | 11-20 | 65.37 | 116.1 | 115.4 | 123.2 | 302.0 | 64.0 |
| IMPRESS | 11-20 | 64.52 | 244.8 | 243.8 | 260.9 | 267.6 | 99.0 |
| HyperInfer | 11-25 | 64.52 | 235.4 | 235.5 | 244.2 | 267.6 | 192.6 |
| **Ours** | 11-29 | **63.28** | **73.6** | 73.6 | 75.2 | 75.5 | 32.0 |

| 비교 (이미지 단위 bootstrap 95% CI) | EM 차이 (pp) | TTFT 비율 |
|---|---:|---:|
| Ours − HyperInfer | −1.23 [−1.99, −0.51] | 0.313 [0.312, 0.313] |
| Ours − IMPRESS | −1.23 [−1.99, −0.51] | 0.301 [0.300, 0.301] |
| Ours − FullLoad | −2.08 [−2.82, −1.35] | 0.634 [0.633, 0.636] |
| Ours − ReComp | −1.99 [−2.73, −1.29] | 0.584 [0.583, 0.585] |

참고 행(비교표에 넣지 않음): 기존 Ours(`PYR-b20`, 11-20)는 EM 63.46 %, TTFT 74.0 ms였다. Ours(균등) − 기존 Ours는
EM −0.17 [−0.66, +0.32] pp, TTFT 비율 0.996 [0.994, 0.997]이고 읽기 바이트는 8,122/8,122 followup에서 같다.
날짜 간 변동: DEV 40장에서 다시 잰 FullLoad의 followup TTFT는 기존 기록 대비 0.982 [0.973, 0.991], 생성 토큰은 1,134/1,134요청에서
같았다. 같은 세션 안의 Ours / FullLoad는 0.645 [0.643, 0.647]다. 본실험 요청 구간 0.48시간, 드라이버 전체 0.8시간,
장치 쓰기량 66 GB(예상 59 GB)다.

[보고서](results/ours_uniform_mtgqa_l15_20261129T154231Z/report.md), [실험 계약](docs/ours_uniform_mtgqa_l15_contract.md),
[arms.csv](results/ours_uniform_mtgqa_l15_20261129T154231Z/arms.csv), [paired.csv](results/ours_uniform_mtgqa_l15_20261129T154231Z/paired.csv).
코드는 52절과 같다.

## 54. ConvBench: Ours(균등 25%) (2026-11-30)

46절 실행기(`scripts/217`)와 판정기(`scripts/219`, Llama-3.1-8B-Instruct, 분모 577)를 그대로 써서 두 모델에서 Ours만 균등 벡터로 쟀다
(모델당 577대화 × 3턴 = 1,731요청, 실패한 요청 0건). ReComp·FullLoad·IMPRESS는 46절(`results/convbench_main_20261122T103401Z`),
HyperInfer는 50절(`results/convbench_hyperinfer_20261125T131424Z`)의 같은 대화·턴 기록과 판정이다. 새로 판정한 것은 Ours의 답뿐이다
(모델당 1,731건, 빈 cache에서 시작).

gate(4대화 → 파일럿 40대화)는 두 모델 모두 PASS였다: 모든 layer k_l = ceil(0.25·N)이고 읽기 바이트가 기존 Ours와 같음(파일럿 요청 80/80),
Ours store의 K·V 행이 FullLoad store의 같은 토큰 행과 비트 단위로 같음(파일럿 K·V 1,361,664행 / 368,640행 중 다른 행 0),
질문 무관(40/40대화), 동기 = 비동기와 두 번 실행 동일(120/120), T1 생성 토큰 = 기존 다섯 기록(40/40대화), 기존 테스트 새 실패 없음
(4.57.6 1,056개, 5.13.1 1,074개; 새 테스트 29개 통과). 판정기 확인: 46절이 기록한 Ours 답을 빈 cache로 다시 판정했더니 모델당
24/24건이 승자·파싱 단계·판정문·추출문까지 글자 단위로 같았다. 본실험 전체에서도 읽기 바이트는 1,154/1,154 followup, T1 토큰은 577/577대화가
기존 기록과 같았다.

| 모델 | 방법 | 실행일 (UTC) | S1 | S2 | S3 | Avg | TTFT 평균 (ms) | p50 | p95 | SSD MB/followup | 읽기 호출 수 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LLaVA-NeXT | ReComp | 11-22 | 9.19 | 8.49 | 7.63 | 8.43 | 608.8 | 590.0 | 869.8 | 0.0 | 0.0 |
| | FullLoad | 11-22 | 8.32 | 9.36 | 6.59 | 8.09 | 547.1 | 541.9 | 762.8 | 1,152.7 | 64.0 |
| | IMPRESS | 11-22 | 7.45 | 10.40 | 6.24 | 8.03 | 799.2 | 795.7 | 1,047.5 | 1,010.2 | 131.5 |
| | HyperInfer | 11-25 | 7.45 | 10.40 | 6.24 | 8.03 | 741.7 | 749.0 | 940.9 | 1,010.9 | 331.2 |
| | **Ours** | 11-30 | 7.80 | 8.49 | 4.68 | **6.99** | **199.0** | 185.9 | 301.2 | 302.3 | 33.0 |
| LLaVA-1.5 | ReComp | 11-22 – 23 | 4.85 | 4.16 | 4.51 | 4.51 | 161.3 | 147.9 | 244.0 | 0.0 | 0.0 |
| | FullLoad | 11-22 – 23 | 4.33 | 2.77 | 4.16 | 3.76 | 131.9 | 123.9 | 166.9 | 302.0 | 64.0 |
| | IMPRESS | 11-22 – 23 | 3.99 | 4.33 | 4.51 | 4.27 | 265.5 | 258.8 | 305.0 | 259.3 | 101.0 |
| | HyperInfer | 11-25 | 3.99 | 4.33 | 4.51 | 4.27 | 250.7 | 245.7 | 283.2 | 259.8 | 216.3 |
| | **Ours** | 11-30 | 3.81 | 4.51 | 4.51 | **4.27** | **89.6** | 83.0 | 116.4 | 75.5 | 32.0 |

S1–S3·Avg는 승률(%), TTFT와 읽기량은 재사용 턴(T2–T3) 기준이다.

| 비교 (대화 단위 bootstrap 95% CI) | LLaVA-NeXT: Avg 차이 (pp) | TTFT 비율 | LLaVA-1.5: Avg 차이 (pp) | TTFT 비율 |
|---|---:|---:|---:|---:|
| Ours − HyperInfer | −1.04 [−2.25, +0.17] | 0.268 [0.263, 0.274] | +0.00 [−0.98, +0.98] | 0.358 [0.352, 0.364] |
| Ours − IMPRESS | −1.04 [−2.25, +0.17] | 0.249 [0.245, 0.254] | +0.00 [−0.98, +0.98] | 0.338 [0.333, 0.343] |
| Ours − FullLoad | −1.10 [−2.31, +0.12] | 0.364 [0.355, 0.372] | +0.52 [−0.46, +1.50] | 0.680 [0.672, 0.688] |
| Ours − ReComp | −1.44 [−2.72, −0.17] | 0.327 [0.322, 0.332] | −0.23 [−1.21, +0.75] | 0.556 [0.545, 0.566] |

품질 차이의 CI가 0을 벗어난 것은 LLaVA-NeXT의 Ours − ReComp 하나다. LLaVA-NeXT에서 Ours는 S3(4.68)가 다른 방법(6.24–7.63)보다 낮다.

참고 행(비교표에 넣지 않음): 기존 Ours는 LLaVA-NeXT(`PYR-beta-raw`) Avg 7.39, TTFT 219.5 ms, LLaVA-1.5(`PYR-b20`) Avg 4.27, TTFT 92.0 ms였다.
Ours(균등) − 기존 Ours는 Avg −0.40 [−1.62, +0.81] / +0.00 [−0.92, +0.92] pp, TTFT 비율 0.906 [0.899, 0.914] / 0.974 [0.966, 0.982]다.
날짜 간 변동: 파일럿 40대화에서 같은 세션에 다시 잰 FullLoad의 followup TTFT는 기존 기록 대비 0.930 [0.907, 0.954] / 0.968 [0.939, 0.997]이고
생성 토큰은 120/120요청에서 같았다. 같은 세션 안의 Ours / FullLoad는 0.360 [0.341, 0.382] / 0.684 [0.665, 0.702]로 위 표의 비율과 비슷하다.
본실험은 Ours 한 arm만 돌았다(46절은 대화마다 4 arm을 번갈아 돌림). 4096 토큰을 넘는 입력은 LLaVA-NeXT에서 8건이고 실패 없이 처리됐다.
드라이버는 재시작 없이 12.6시간 돌았고(판정이 모델당 3.6시간) 장치 쓰기량은 388 GB(예상 382 GB)다.

실행 후 보호 점검은 이 실행 밖의 파일 6개가 바뀌었다고 기록했다. 모두 이 작업의 부산물이고 이전 실험의 결과는 아니다: MT-VQA 예행 실행
(`results/mtvqa_uniform_dev_20261130T035138Z`)의 보고서 4개를 ConvBench 사전 점검이 도는 중에 다시 생성했고(보고서 스크립트 `scripts/257`의
실행일 표기 수정), 나머지 2개는 연쇄 실행기의 lock·log다. 삭제된 파일은 없다([posthoc.json](results/convbench_uniform_20261130T040305Z/gates/posthoc.json)).

[보고서](results/convbench_uniform_20261130T040305Z/report.md), [실험 계약](docs/convbench_uniform_contract.md),
[arms.csv](results/convbench_uniform_20261130T040305Z/arms.csv), [paired.csv](results/convbench_uniform_20261130T040305Z/paired.csv),
코드 `scripts/convbench_uniform_common.py`, `scripts/260`(실행; `217` 실행기에 균등 벡터 harness 연결), `261`(gate), `262`(판정과 판정기 확인),
`263`(보고서), `264` + `scripts/run_convbench_uniform.sh`(드라이버), 테스트 `tests/test_convbench_uniform.py`.
대화별 답(`<model>/<phase>/conversations/`)과 Ours 판정(`judge/<model>/judgments/ours/`)을 함께 올렸다.

## 55. LLaVA-1.5 × MT-VQA 25k: HyperInfer와 Ours(균등 25%) (2026-12-01)

MT-VQA-v2-reconstructed-25k(25,000장 × 3턴)에서 LLaVA-1.5-7B의 HyperInfer와 Ours(균등 25%) 두 arm을 새로 쟀다(150,000요청, 실패 0건,
요청 구간 21.8시간). ReComp·FullLoad·IMPRESS는 42절(`runs/llava15_mtvqa_impress_code_20261118T053221Z`)의 같은 이미지·대화·턴 기록과 짝지었다.
점수는 공식 ten-answer VQA score이고, 답의 대소문자를 무시한 보조 점수를 함께 적는다. LLaVA-NeXT는 같은 실행에서 이어서 쟀다(56절).

gate(4장 → dev 40장)는 모두 PASS였다. Ours: 모든 layer k_l = ceil(0.25·N)이고 읽기 바이트가 기존 Ours와 같음, Ours store의 K·V 행 =
FullLoad store의 같은 토큰 행, 질문 무관, 동기 = 비동기와 두 번 실행 동일(120/120), T1 생성 토큰 동일(40/40대화). HyperInfer: 출력 = 같은 세션의
IMPRESS(120/120), prefetch 끔 ≡ IMPRESS, 읽지 않은 KV를 쓰지 않음, 두 번 실행 동일, 멈춤 확인, 토큰 = 11/18 IMPRESS 기록(120/120).
기존 테스트 새 실패 없음(4.57.6 1,056개, 5.13.1 1,074개).

| 방법 | 실행일 (UTC) | followup VQA score | (소문자 보조) | TTFT 평균 (ms) | p50 | p95 | SSD MB/followup | 읽기 호출 수 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| ReComp | 11-18 – 19 | 48.61 | 74.93 | 122.6 | 133.0 | 135.9 | 0.0 | 0.0 |
| FullLoad | 11-18 – 19 | 48.59 | 74.92 | 118.4 | 117.8 | 129.0 | 302.0 | 64.0 |
| IMPRESS | 11-18 – 19 | 48.11 | 74.23 | 240.6 | 237.8 | 268.4 | 263.4 | 99.3 |
| **HyperInfer** | 11-30 – 12-01 | **48.11** | 74.23 | **242.1** | 242.6 | 254.7 | 263.4 | 183.8 |
| **Ours** | 11-30 – 12-01 | **47.23** | 72.95 | **74.0** | 73.7 | 76.1 | 75.5 | 32.0 |

| 비교 (이미지 단위 bootstrap 95% CI) | VQA score 차이 (pp) | (소문자 보조) | TTFT 비율 |
|---|---:|---:|---:|
| Ours − HyperInfer | −0.88 [−1.06, −0.70] | −1.28 [−1.50, −1.07] | 0.306 [0.305, 0.306] |
| Ours − IMPRESS | −0.88 [−1.06, −0.70] | −1.28 [−1.50, −1.07] | 0.307 [0.307, 0.308] |
| Ours − FullLoad | −1.35 [−1.52, −1.18] | −1.97 [−2.17, −1.77] | 0.625 [0.624, 0.625] |
| Ours − ReComp | −1.37 [−1.54, −1.21] | −1.98 [−2.18, −1.78] | 0.603 [0.603, 0.604] |

HyperInfer만 같은 실행의 값이고 ReComp·FullLoad·IMPRESS는 11/18 기록이다(**날짜가 다른 실행끼리의 비교**). HyperInfer의 점수는 IMPRESS 기록과 같다.
HyperInfer / IMPRESS TTFT는 본실험 평균끼리는 1.006(날짜가 다름), dev 40장에서 같은 세션에 잰 값은 0.959 [0.953, 0.966]이다.
날짜 간 변동: dev 40장에서 다시 잰 FullLoad의 followup TTFT는 11/18 기록 대비 0.984 [0.970, 0.997], IMPRESS는 1.018 [1.004, 1.031]이고 생성 토큰은
둘 다 120/120요청에서 같았다. 같은 세션 안의 Ours / FullLoad는 0.636 [0.631, 0.640], Ours / HyperInfer는 0.312 [0.308, 0.315]다.
Ours의 턴별 점수는 T1 48.66 / T2 47.20 / T3 47.27이다.

참고 행(비교표에 넣지 않음): 기존 Ours(`PYR-b20`, 재배열 저장, 11/18)는 47.21, TTFT 74.7 ms였다. Ours(균등) − 기존 Ours는
+0.03 [−0.10, +0.15] pp, TTFT 비율 0.990이다.

LLaVA-1.5 구간이 끝난 시점의 장치 쓰기량은 18.06 TB(예상 17.91 TB)다. SMART는 root 권한이 없어 읽지 못했고 커널 쓰기 카운터만 기록했다.

[보고서](results/mtvqa_uniform_20261130T040305Z/report.md)(LLaVA-NeXT 포함), [실험 계약](docs/mtvqa_uniform_contract.md),
[arms.csv](results/mtvqa_uniform_20261130T040305Z/arms.csv), [paired.csv](results/mtvqa_uniform_20261130T040305Z/paired.csv),
코드 `scripts/mtvqa_uniform_common.py`, `scripts/255`(실행; `249`의 실행기를 불러 Ours만 균등 벡터로 바꿈), `256`(gate), `257`(보고서),
`scripts/run_mtvqa_uniform.sh`(드라이버), 테스트 `tests/test_mtvqa_uniform.py`. `255`가 불러 쓰는 `scripts/249`–`251`,
`scripts/run_mtvqa_main_v2.sh`, `docs/mtvqa_main_v2_contract.md`, `tests/test_mtvqa_main_v2.py`도 함께 올렸다(그 실행 자체는 51절대로 중단됐고 결과를 쓰지 않는다).

## 56. LLaVA-NeXT × MT-VQA 25k: ReComp·FullLoad·HyperInfer·Ours(균등 25%) (2026-12-07)

55절과 같은 실행(`mtvqa_uniform_20261130T040305Z`)의 뒤 구간이다. LLaVA-NeXT-7B로 MT-VQA-v2-reconstructed-25k(25,000장 × 3턴)에서
ReComp, FullLoad, HyperInfer, Ours(균등 25%) 네 arm을 한 실행에서 대화마다 번갈아 쟀다(300,000요청, 실패 0건, 요청 구간 138.8시간,
2026-12-01 15:06Z – 12-07 09:51Z). IMPRESS는 본실험에 넣지 않고 dev 40장에서만 쟀다. 네 방법이 모두 같은 실행이라 날짜 차이는 없다.

**토큰화.** 기존 MT-VQA 실행기 `scripts/209`(11/21 실행)는 프롬프트를 그대로 fast tokenizer에 넣어 `<image>` 직후 `▁` 한 토큰이 빠진다
(legacy, 46절 0단계). 10월 v3 기록과 11/14 PYR 실행도 이 토큰열이다. 그 코드는 고치지 않았다. 이번 실행은 `249` → `222` 경로의 official 토큰화(`tokenization="official"`)를 썼고,
요청마다 실제 토큰 ID를 원본 LLaVA 토큰 ID(`tokenizer_image_token`)와 대조했다. 그래서 legacy인 v3 기록과는 짝짓지 않고 네 방법을 새로 쟀다. 실행 전 확인: 25,000대화의 T1 프롬프트가 원본 LLaVA 토큰 ID와
25,000 / 25,000 같았고, 기존 ReComp 답을 이력으로 넣은 T2–T3 대리 프롬프트도 50,000 / 50,000 같았다(실제 요청은 실행 중에 하나씩 확인).

gate(4장 → dev 40장)는 모두 PASS였다. Ours: 모든 layer k_l = ceil(0.25·N)이고 읽기 바이트가 기존 Ours와 같음, Ours store의 K·V 행 =
FullLoad store의 같은 토큰 행, 질문 무관, 동기 = 비동기와 두 번 실행 동일(120/120), T1 생성 토큰 동일(40/40대화). HyperInfer: 출력 = 같은 세션의
IMPRESS(120/120), prefetch 끔 ≡ IMPRESS, 읽지 않은 KV를 쓰지 않음, 두 번 실행 동일, 멈춤 확인. 실행 뒤 확인에서 본실험 25,000장 모두 균등 배분이었다.

| 방법 | followup VQA score | (소문자 보조) | TTFT 평균 (ms) | p50 | p95 | SSD MB/followup | 읽기 호출 수 |
|---|---:|---:|---:|---:|---:|---:|---:|
| ReComp | 51.83 | 79.03 | 529.9 | 532.5 | 672.7 | 0.0 | 0.0 |
| FullLoad | 51.85 | 79.03 | 529.4 | 517.3 | 685.9 | 1172.4 | 64.0 |
| HyperInfer | 48.55 | 74.42 | 744.1 | 735.9 | 928.8 | 1043.5 | 168.2 |
| **Ours** | **50.21** | 76.78 | **161.8** | 161.1 | 194.4 | 307.8 | 33.0 |

| 비교 (이미지 단위 bootstrap 95% CI) | VQA score 차이 (pp) | (소문자 보조) | TTFT 비율 | 생성 토큰이 같은 followup |
|---|---:|---:|---:|---:|
| Ours − HyperInfer | +1.66 [+1.43, +1.88] | +2.36 [+2.11, +2.63] | 0.218 [0.217, 0.218] | 39,293 / 50,000 |
| Ours − FullLoad | −1.64 [−1.82, −1.46] | −2.25 [−2.46, −2.04] | 0.306 [0.305, 0.306] | 43,152 / 50,000 |
| Ours − ReComp | −1.62 [−1.80, −1.44] | −2.25 [−2.45, −2.04] | 0.305 [0.305, 0.306] | 43,172 / 50,000 |

턴별 점수: Ours T1 51.75 / T2 50.01 / T3 50.41, HyperInfer T1 51.75 / T2 46.73 / T3 50.37 (T1은 네 방법이 같다).
T1 TTFT 평균은 522–548 ms로 방법 간 차이가 작다.

dev 40장 파일럿(10 arm을 같은 세션에서 번갈아 실행, followup 80요청):

| 방법 | followup VQA score | (소문자 보조) | TTFT 평균 (ms) | SSD MB/followup |
|---|---:|---:|---:|---:|
| ReComp | 49.00 | 74.00 | 528.0 | 0.0 |
| FullLoad | 49.00 | 74.00 | 499.6 | 1164.2 |
| IMPRESS | 45.25 | 69.00 | 749.6 | 1029.0 |
| HyperInfer | 45.25 | 69.00 | 736.8 | 1029.0 |
| Ours | 42.62 | 68.88 | 146.1 | 305.9 |

같은 세션의 TTFT 비율은 Ours / HyperInfer 0.198 [0.192, 0.205], Ours / FullLoad 0.292 [0.282, 0.305], HyperInfer / IMPRESS 0.983 [0.970, 0.999]다.
IMPRESS와의 비교는 이 40장 값뿐이다(Ours − IMPRESS 점수 −2.63 pp, TTFT 비율 146.1 / 749.6 ≈ 0.195, 80요청이라 CI는 넓다).
HyperInfer와 IMPRESS의 dev 점수는 같았다.

참고 행(비교표에 넣지 않음): 기존 Ours(`PYR-beta-raw`, 11/14 실행, legacy 토큰열)는 50.85, TTFT 228.3 ms였다. Ours(균등) − 기존 Ours는
−0.64 [−0.79, −0.50] pp, TTFT 비율 0.709다. 날짜·토큰화·실행 조건이 다른 기록과의 비교다.

장치 쓰기량은 실행 전체 121.05 TB(예상 120.54 TB)이고, 그중 LLaVA-NeXT 구간이 약 102.99 TB(예상 102.63 TB)다. 쓰기를 줄이는 설계나
쓰기량 기반 자동 중단은 넣지 않았다. SMART는 root 권한이 없어 읽지 못했다(커널 쓰기 카운터만 기록). 실행 뒤 파일 확인에서 이 실행 밖의 기존 결과는
바뀌지 않았다(바뀐 파일은 실행 체인 자체의 로그 `results/ours_uniform_chain/mtvqa.log`뿐이고, 추가된 `results/figures/figure1_ex.png`는 다른 작업의 파일이다).

[보고서](results/mtvqa_uniform_20261130T040305Z/report.md), [실험 계약](docs/mtvqa_uniform_contract.md),
[arms.csv](results/mtvqa_uniform_20261130T040305Z/arms.csv), [paired.csv](results/mtvqa_uniform_20261130T040305Z/paired.csv).
코드는 55절과 같다.

## 57. Qwen3-VL-8B: 포팅 전 확인 (0단계) (2026-12-07)

세 번째 모델로 `Qwen/Qwen3-VL-8B-Instruct`(revision `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`)를 추가하기 전에, 현재 환경(`mllm_ft`,
transformers 4.57.6)을 바꾸지 않고 여섯 가지를 확인했다(`scripts/266_qwen3_stage0.py`, 결과 `results/qwen3_stage0_20261207T105653Z/stage0.json`).
막히는 항목은 없었다.

| # | 확인 | 결과 |
|---|---|---|
| 1 | NF4 / eager attention 로드와 생성 | 된다. 로드 후 GPU 6.4 GB, 생성 중 최대 8.1 GB. decoder와 ViT 모두 eager attention |
| 2 | head 구조 | decoder 36 layer, query head 32, KV head 8, head dim 128. grouped-query attention이라 query head h는 KV head h // 4의 key를 쓴다. **query head 0·1·2는 모두 KV head 0의 key를 쓴다**(모델 코드, 표식 텐서, 모델 attention 재계산으로 확인). q·k는 head별 RMSNorm 뒤에 RoPE를 받는다. 토큰당 KV는 36 layer 합 147,456 B(LLaVA는 524,288 B) |
| 3 | 이미지 전처리 | processor 기본값은 64–16,384 토큰. 본실험은 Qwen2.5-VL 포팅과 같은 256–1024 토큰이 되게 min/max pixels = 262,144 / 1,048,576으로 둔다(토큰 하나 = 32×32 px) |
| 4 | DeepStack | `pixel_values`가 있을 때만 ViT 중간 feature가 decoder layer 0·1·2 출력의 이미지 위치에 더해진다. 캐시를 쓰는 요청(입력에 이미지 토큰 없음)에서는 0번 호출되고, 그 효과는 저장된 prefix K/V에 들어 있다. cache-hit forward의 첫 토큰 = 전체 forward의 첫 토큰 |
| 5 | interleaved MRoPE | cache의 key는 회전 후 값이고 prefix의 logical position은 요청과 무관하다. suffix는 `이미지 앞 텍스트 수 + max(grid h, w) + 1`부터 텍스트 위치를 받는다. 저장한 Visual KV를 원래 logical position 그대로 다시 쓴다(Qwen2.5 경로와 같은 방식) |
| 6 | 중요도 | VisionZip 공식 레포에는 Qwen3-VL용 코드가 없다(`Qwen2_5_VL`만 있음, 최신 commit `8f86b55`). `mmimpress/qwen25/vision.py`와 같은 정의를 썼다: 마지막 ViT 블록의 받은 attention, head 평균, 2×2 merger 묶음 평균. Qwen3-VL ViT는 모든 블록이 전역 attention이다 |

MT-GQA 398장의 visual token 수 N:

| 설정 | 최소 | p25 | 중앙 | 평균 | p75 | p95 | 최대 |
|---|---:|---:|---:|---:|---:|---:|---:|
| processor 기본값 (64–16,384 토큰) | 96 | 260 | 260 | 267.5 | 300 | 320 | 400 |
| 본실험 설정 (256–1024 토큰) | 260 | 260 | 280 | 282.7 | 300 | 320 | 400 |

398장 중 324장은 두 설정에서 N이 같다. 달라지는 것은 기본값에서 256 토큰보다 작게 나오던 이미지들이다.

## 58. Qwen3-VL-8B 포팅과 HyperInfer 이식: gate와 DEV 40장 파일럿 (2026-12-07)

`mmimpress/qwen3/`에 Qwen3-VL-8B용 ReComp, FullLoad, HyperInfer(+ gate용 IMPRESS), Ours를 만들었다. 기존 코드는 고치지 않았다
(새 파일만 추가, 예외는 원본 대조표 `docs/hyperinfer_port_contract.md`의 w행 "GQA 적응"). KV는 native BF16 비트 그대로 저장한다.

| 방법 | T2–T3에서 하는 일 |
|---|---|
| ReComp | 매 턴 픽셀부터 계산(ViT + DeepStack + decoder) |
| FullLoad | Visual KV 전체를 layer 순서로 비동기 읽기(worker 1개가 계산보다 앞서 읽음), mask 없음 |
| Ours | image-only VisionZip 중요도 상위 k = ceil(0.25·N)개(모든 layer 같은 토큰)와 `<|vision_end|>`를 원래 토큰 순서로 담은 packed 파일을 `preadv` 한 번으로 읽는다. 질문을 쓰지 않는다 |
| HyperInfer | 49절 구현(`mmimpress/impress_official.py` + `mmimpress/hyperinfer_v2.py`)을 그대로 부른다. Qwen3에 맞춘 것은 두 곳: probe head = query head 0·1·2(공개 코드 `--sele-head 0 1 2`), probe key 사본에는 그 head들이 쓰는 KV head 0의 key만 저장 |

공통 조건은 LLaVA 본실험과 같다: greedy, 생성 상한 16, batch 1, seed 1234, 요청 전 page cache drop, 저장 KV를 읽는 세 방법은 worker 1개 비동기 읽기,
T1은 모든 방법이 픽셀부터 계산, T2–T3는 자기 방법의 생성 이력, TTFT는 프롬프트 조립 직전부터 첫 토큰까지.

**gate (4장 → DEV 40장)는 모두 PASS였다.**

- 기존 테스트: transformers 4.57.6에서 1,081개, 5.13.1에서 1,099개를 돌렸고 두 환경 모두 새 실패가 없다(각 5개 실패는 이 작업 전부터 있던 것,
  `docs/qwen3_mtgqa_baseline_failures.json`). 새 경로 단위 테스트는 `tests/test_qwen3_port.py` 25개다. HyperInfer의 선택 로직은 공개 코드
  (ISCS-ZJU/HyperInfer `91df7a2`)의 함수와 대조했다(skip 0개).
- 정합성: SSD에서 조립한 KV가 그 store를 만든 forward의 KV와 비트 일치한다(DEV에서 store 120개, 불일치 0).
- Ours: 모든 layer에서 k = ceil(0.25·N), store의 K·V 행 = FullLoad store의 같은 토큰 행(비트 일치), 선택이 질문과 무관, 동기 = 비동기,
  두 번 실행 동일(DEV 1,134요청, 불일치 0).
- HyperInfer: 유지 100% = 같은 store의 FullLoad loader, prefetch 끔 ≡ IMPRESS, 출력·선택 = 같은 세션의 IMPRESS, 읽지 않은 KV를 쓰지 않음
  (NaN 주입), 계산이 끝난 뒤 새 읽기를 시작하지 않음(작업 105,840개 중 0), 두 번 실행 동일.
- T1 생성 토큰은 네 방법에서 같다(DEV 378대화, 불일치 0).
- 보고 항목(판정 없음): FullLoad의 followup 생성 토큰이 ReComp와 같은 비율은 DEV에서 747 / 756(98.81%)이다. 저장된 prefix KV는 suffix 길이가 다른
  forward의 KV와 BF16 마지막 비트가 달라서 100%가 되지 않는다.

DEV 40장 파일럿(378대화 × 3턴, 12 arm을 같은 세션에서 번갈아 실행, followup 756요청). IMPRESS는 이 파일럿에서만 쟀다.

| 방법 | followup EM | TTFT 평균 (ms) | p50 | p95 | SSD MB/followup | 읽기 호출 수 |
|---|---:|---:|---:|---:|---:|---:|
| ReComp | 64.95 | 110.5 | 108.2 | 116.9 | 0.00 | 0.0 |
| FullLoad | 64.68 | 60.5 | 59.3 | 65.2 | 41.42 | 72.0 |
| IMPRESS | 64.15 | 119.3 | 118.3 | 125.8 | 35.27 | 108.8 |
| HyperInfer | 64.15 | 99.1 | 98.0 | 100.4 | 39.96 | 320.9 |
| Ours | 62.70 | 43.9 | 43.8 | 45.0 | 10.48 | 1.0 |

같은 세션의 TTFT 비율은 HyperInfer / IMPRESS 0.831 [0.821, 0.840](EM은 같음), Ours / HyperInfer 0.443 [0.439, 0.446],
HyperInfer / FullLoad 1.638 [1.608, 1.666]이다.

HyperInfer의 layer별 값을 같은 DEV 40장의 LLaVA 두 모델(49절 실행의 raw 기록에서 같은 식으로 다시 계산)과 나란히 놓으면 다음과 같다(전체 layer 평균,
layer별 표는 파일럿 보고서 3절).

| 모델 | 이미지 토큰 (평균) | layer당 chunk | 평균 Jaccard | fallback 비율 | K·V chunk 읽기 비율 | prefetch로 채운 비율 | layer당 계산 시간 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-VL-8B | 280 | 5.0 | 0.440 | 7.0% | 69.6% | 98.7% | 1.64 |
| LLaVA-NeXT-7B | 2,187 | 35.2 | 0.340 | 52.1% | 84.1% | 1.4% | 1.90 |
| LLaVA-1.5-7B | 576 | 9.0 | 0.336 | 51.6% | 83.7% | 19.1% | 1.65 |

Qwen3-VL에서는 probe head 세 개의 상위 25% 집합이 더 많이 겹쳐서(평균 Jaccard 0.440, 세 head 모두 KV head 0의 key를 쓴다) fallback이 layer 0(98%)과
layer 12(61%) 등 일부 layer에만 있다. 이미지가 작아서(layer당 5 chunk) 한 layer의 계산 시간 안에 예측 chunk를 거의 다 읽는다.
그래도 HyperInfer의 TTFT가 FullLoad보다 긴 것은 요청마다 선택 계산(평균 13.1 ms)과 layer마다의 GPU 동기화 대기(평균 19.4 ms)가 붙기 때문이다.

이 SSD(SK hynix P41)는 약 80 ms 이상 쉰 뒤의 첫 읽기에 40–65 ms의 절전 복귀 지연이 붙는다. LLaVA 실행과 같이 요청 직전에 기록 한 줄을 fsync하므로
측정 요청은 그 지연을 받지 않는다(DEV에서 Ours의 packed 읽기 평균 2.93 ms, 최대 6.26 ms).

[파일럿 보고서](results/qwen3_mtgqa_20261207T114138Z/pilot_report.md), [실험 계약](docs/qwen3_mtgqa_contract.md),
[원본 대조표의 w행](docs/hyperinfer_port_contract.md), gate 결과 `runs/qwen3_mtgqa_20261207T114138Z/gates/*.json`.
코드: `mmimpress/qwen3/`, `scripts/266_qwen3_stage0.py`, `scripts/267_eval_qwen3_mt_gqa.py`, `scripts/268_validate_qwen3_mt_gqa.py`,
`scripts/269_report_qwen3_mt_gqa.py`, `scripts/run_qwen3_mtgqa.sh`, `tests/test_qwen3_port.py`.

## 59. Qwen3-VL-8B × MT-GQA 본실험: ReComp·FullLoad·HyperInfer·Ours(균등 25%) (2026-12-07)

MT-GQA 398장 / 4,061대화 × 3턴을 네 방법으로, 한 실행에서 대화마다 방법 순서를 돌려 가며 실행했다(48,732요청, 중단 없이 1회 실행).
모델·조건·코드는 57–58절과 같다. 측정 보고이며 GO/NO-GO 판정은 없다. **51절 최종 표에는 아직 넣지 않았다.**
**(60·61절에서 추가) 이 절의 HyperInfer·Ours 행은 재측정으로 대체되었다. 현재 기준 행은 61절의 값이다. 아래 두 행은 참고로 남긴다.**

| 방법 | followup EM | TTFT 평균 (ms) | p50 | p95 | SSD MB/followup | 읽기 호출 수 |
|---|---:|---:|---:|---:|---:|---:|
| ReComp | 64.00 | 111.5 | 108.9 | 127.1 | 0.00 | 0.0 |
| FullLoad | 64.01 | 60.0 | 58.8 | 64.5 | 42.01 | 72.0 |
| HyperInfer | 61.86 | 97.3 | 96.6 | 99.5 | 40.51 | 324.5 |
| **Ours** | 59.36 | **44.3** | 44.2 | 45.7 | 10.62 | 1.0 |

| 비교 (이미지 단위 bootstrap 95% CI) | followup EM 차이 (pp) | TTFT 차이 (ms) | TTFT 비율 |
|---|---:|---:|---:|
| Ours − HyperInfer | −2.50 [−3.43, −1.64] | −53.1 [−53.3, −52.9] | 0.455 [0.454, 0.455] |
| Ours − FullLoad | −4.65 [−5.64, −3.71] | −15.8 [−16.0, −15.5] | 0.737 [0.734, 0.740] |
| Ours − ReComp | −4.64 [−5.60, −3.71] | −67.3 [−68.2, −66.5] | 0.397 [0.394, 0.399] |
| HyperInfer − FullLoad | −2.15 [−2.86, −1.42] | +37.3 [+37.0, +37.6] | 1.622 [1.614, 1.629] |

- Ours는 네 방법 중 TTFT가 가장 짧고(FullLoad의 0.74배, HyperInfer의 0.45배, ReComp의 0.40배) 읽는 양이 FullLoad의 약 1/4이다.
  EM은 네 방법 중 가장 낮다: FullLoad보다 4.65 pp, HyperInfer보다 2.50 pp 낮고, 두 차이 모두 CI가 0을 포함하지 않는다.
  LLaVA 두 모델의 MT-GQA(52·53절, Ours − FullLoad −1.99 / −2.08 pp)에서보다 EM 손실이 크다.
- HyperInfer는 FullLoad보다 EM이 2.15 pp 낮고 TTFT가 1.62배다. ReComp(111.5 ms)보다는 짧다.
- FullLoad의 EM은 ReComp와 같고(64.01 / 64.00) TTFT는 0.54배다.
- followup 생성 토큰이 ReComp와 같은 비율(각 방법 자신의 이력 기준): FullLoad 98.93%, HyperInfer 87.04%, Ours 80.68%.
- 턴별 EM: T1은 네 방법이 61.98로 같다(T1 생성 토큰 4,061 / 4,061대화 동일). T2 / T3는 ReComp 64.20 / 63.80, FullLoad 64.15 / 63.88,
  HyperInfer 61.31 / 62.40, Ours 59.15 / 59.57. T1 TTFT 평균은 네 방법 모두 108.9 ms다.
- HyperInfer 세부(followup 8,122요청): fallback 비율 7.0%(layer·요청 평균. layer 0에서 96%, layer 12에서 70%), 평균 Jaccard 0.440,
  prefetch로 채운 비율 98.6%, K·V chunk 읽기 비율 70.1%. 요청 평균으로 선택 계산 12.9 ms, 빠진 KV의 동기 읽기 1.4 ms, GPU 적재 4.7 ms.
  계산이 끝난 뒤 시작한 읽기는 0건이다(작업 284,270개).
- 이미지당 visual token 수 N은 260–400(평균 282.7)이고 Ours가 쓰는 이미지 토큰은 그 25%(65–100개)다. 이미지가 작아 suffix 계산의 고정 비용
  (36 layer, 약 40 ms)이 TTFT의 큰 부분이므로, 방법 간 TTFT 비율을 LLaVA 결과와 그대로 비교하면 안 된다.
- 본실험 전체에서 store 재조립 KV = 그 store를 만든 forward의 KV(398 / 398장, store 3종), Ours store의 행 = FullLoad store의 같은 토큰 행
  (398 / 398장)을 확인했다. store 크기는 이미지당 평균 FullLoad 44.8 MB, HyperInfer 47.6 MB(probe key 사본 포함), Ours 13.5 MB다.

실행 전 예상은 1.7시간 / 장치 쓰기 46.2 GB였고, 실제는 1.69시간 / 48.8 GB(실행 전체는 gate·DEV 포함 60.5 GB, 커널의 장치 전체 카운터라 다른
프로세스의 쓰기 포함)였다. SMART는 root 권한이 없어 읽지 못했다. 실행 뒤 확인에서 이 작업 밖의 기존 코드·결과 파일은 바뀌지 않았다
(바뀐 기존 파일은 `docs/hyperinfer_port_contract.md`의 w행 추가뿐). ConvBench와 MT-VQA는 아직 실행하지 않았다.

[보고서](results/qwen3_mtgqa_20261207T114138Z/report.md), [실험 계약](docs/qwen3_mtgqa_contract.md),
[arms.csv](results/qwen3_mtgqa_20261207T114138Z/arms.csv), [paired.csv](results/qwen3_mtgqa_20261207T114138Z/paired.csv).
코드는 58절과 같다.

## 60. Qwen3-VL-8B × MT-GQA 재측정: HyperInfer(논문의 GQA 규칙)와 Ours(layer별 비동기 읽기) (2026-12-07 UTC, 한국 시각 12-08)

59절 실행에서 HyperInfer와 Ours 두 방법의 구현을 바꿔 MT-GQA 398장 / 4,061대화 × 3턴을 다시 쟀다(두 arm을 대화마다 번갈아, 24,366요청,
중단 없이 1회 실행, 16:35–17:24 UTC). ReComp와 FullLoad는 다시 재지 않고 59절 실행(12:16–13:58 UTC)의 같은 이미지·대화·턴 기록과 짝지었다.
모델·revision·전처리(256–1024 토큰)·NF4·BF16 KV·greedy·cold SSD·TTFT 구간은 59절과 같다. 측정 보고이며 판정은 두지 않는다.

**Qwen3-VL-8B × MT-GQA의 HyperInfer·Ours 기준 행은 이 절의 값으로 바뀐다. 59절의 두 행은 참고로 남긴다.**

**(61절에서 추가) 이 절의 Ours는 hook에만 non-blocking GPU 복사를 쓴 값이다(LLaVA의 Ours·FullLoad, Qwen3의 FullLoad·HyperInfer는 blocking 복사).
조건을 LLaVA와 같게 맞춰 61절에서 다시 쟀고, Qwen3-VL-8B × MT-GQA의 HyperInfer·Ours 기준 행은 61절의 값이다. 이 절의 두 행은 참고로 남긴다.**

바꾼 것:

- **HyperInfer — 논문의 GQA 규칙.** HyperInfer 논문(IEEE TC 게재본) IV-A "Importance metric" 문단의 마지막 문장 "For GQA models, token scores from
  query heads sharing the same KV head are summed before selecting that KV head's top-ranked KVs."를 따른다(`papers/HyperInfer.md`에 이 문장이 있다.
  공개 코드 `91df7a2`에는 GQA 코드가 없다). probe head = KV head 0·1·2, KV head g의 점수 = 그 head를 쓰는 query head 4개(4g…4g+3)의 attention 열 합을
  더한 값, probe key 사본 = KV head 0·1·2의 key(토큰·layer당 768 B), T1의 prefix 행 중요도도 KV head 단위. KV head별 상위 k = ceil(0.25·N),
  세 집합의 평균 pairwise Jaccard ≥ 0.3이면 투표 선택, 아니면 그 layer 전체를 mask 없이 사용. 선택은 KV head 8개 전체에 적용한다.
  저장 순서·64토큰 chunk·K/V 분리·prefetch·멈춤은 그대로다. 59절의 방식(query head 0·1·2, 셋 다 KV head 0의 key, 사본 256 B)은 이전 방식이다.
  논문 서술만으로 정해지지 않아 우리가 정한 것은 "probe로 쓸 KV head = 앞의 3개"와 "선택을 KV head 8개 전체에 적용"이다
  ([원본 대조표](docs/hyperinfer_port_contract.md) w행을 고쳤다. 59절 때 그 칸에 "논문 서술 없음"이라고 적은 것은 틀렸다).
- **Ours — layer별 비동기 읽기.** LLaVA의 Ours(`readahead="layer_stream"`)와 같은 방식. worker 1개가 packed 파일을 layer 0…35의 구간 순서로 읽고
  (`preadv` 36회), 각 layer는 자기 구간이 도착하면 GPU에 올려 계산한다. store 형식·저장 토큰·k = ceil(0.25·N)·원래 토큰 순서·읽는 바이트는 59절과 같다
  (398 / 398장에서 packed 파일의 SHA-256이 59절 실행의 것과 같음). `<|vision_end|>`의 K/V는 각 layer 구간의 마지막 행이라 그 layer의 선택 토큰과
  같은 읽기 호출로 들어온다. 이미지 앞 텍스트의 K/V는 59절과 같이 store를 열 때 올려 두며 요청 때 읽지 않는다.

| 방법 | 실행 | followup EM | T2 EM | T3 EM | TTFT 평균 (ms) | p50 | p95 | SSD MB/followup | 읽기 호출 수 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ReComp | 59절 기록 | 64.00 | 64.20 | 63.80 | 111.5 | 108.9 | 127.1 | 0.00 | 0.0 |
| FullLoad | 59절 기록 | 64.01 | 64.15 | 63.88 | 60.0 | 58.8 | 64.5 | 42.01 | 72.0 |
| HyperInfer | 이 실행 | 62.74 | 62.62 | 62.87 | 99.7 | 98.3 | 107.4 | 42.36 | 302.0 |
| **Ours** | 이 실행 | 59.36 | 59.15 | 59.57 | **42.2** | 41.8 | 43.0 | 10.62 | 36.0 |
| *참고: HyperInfer (59절, query head 0·1·2)* | 59절 기록 | 61.86 | 61.31 | 62.40 | 97.3 | 96.6 | 99.5 | 40.51 | 324.5 |
| *참고: Ours (59절, 한 번 읽기)* | 59절 기록 | 59.36 | 59.15 | 59.57 | 44.3 | 44.2 | 45.7 | 10.62 | 1.0 |

T1은 모든 방법이 픽셀부터 계산하고 EM 61.98, 생성 토큰이 59절 기록과 4,061 / 4,061대화에서 같다.

| 비교 (이미지 단위 bootstrap 95% CI) | followup EM 차이 (pp) | TTFT 차이 (ms) | TTFT 비율 |
|---|---:|---:|---:|
| Ours − HyperInfer (같은 실행) | −3.39 [−4.34, −2.46] | −57.5 [−57.8, −57.2] | 0.423 [0.421, 0.425] |
| Ours − FullLoad (59절 기록) | −4.65 [−5.64, −3.71] | −17.8 [−18.1, −17.5] | 0.703 [0.699, 0.707] |
| Ours − ReComp (59절 기록) | −4.64 [−5.60, −3.71] | −69.3 [−70.3, −68.5] | 0.378 [0.375, 0.381] |
| HyperInfer − FullLoad (59절 기록) | −1.27 [−1.82, −0.70] | +39.7 [+39.3, +40.0] | 1.661 [1.653, 1.669] |
| *참고: HyperInfer − HyperInfer (59절)* | +0.89 [+0.32, +1.44] | +2.4 [+2.1, +2.7] | 1.024 [1.021, 1.027] |
| *참고: Ours − Ours (59절)* | 0.00 [0.00, 0.00] | −2.1 [−2.2, −1.9] | 0.954 [0.950, 0.957] |

- **Ours**: layer별 읽기로 생성 토큰은 그대로이고(59절 Ours와 followup 토큰 100% 일치) TTFT가 44.3 → 42.2 ms가 되었다. 읽기 대기(요청 thread)는
  3.28 → 0.18 ms, 읽기의 95.5%가 계산과 겹쳤고, hook이 왔을 때 36개 layer 중 평균 35.7개가 이미 읽혀 있었다. 이득이 약 2 ms인 것은 읽는 양이
  10.6 MB(읽기 3–4 ms)뿐이기 때문이다. 나머지 약 40 ms는 suffix의 36 layer 계산이다.
- **HyperInfer**: 새 규칙에서 EM이 59절보다 0.89 pp 높다(62.74 / 61.86, CI가 0을 포함하지 않음). FullLoad와의 차이는 −2.15 → −1.27 pp다.
  평균 Jaccard는 0.440 → 0.388로 낮아지고 fallback 비율은 7.0% → 14.4%로 늘었다(fallback이 많은 layer가 0·12에서 25(100%)·7(87%)·33(81%)·31(70%)·27(60%)로
  바뀜). K·V chunk 읽기 비율은 70.1% → 57.6%, prefetch로 채운 비율은 98.6% → 91.8%, probe 읽기는 2.75 → 8.00 MB/followup(토큰·layer당 268 → 780 B),
  요청당 읽는 양은 40.5 → 42.4 MB다. 선택 계산 13.8 ms, hook 합계 58.4 ms. 계산이 끝난 뒤 시작한 읽기 0건(작업 284,270개).
- **HyperInfer의 TTFT는 규칙을 바꿔도 거의 같다.** 같은 세션에서 나란히 잰 DEV 40장: 새 규칙 99.1 ms, 이전 규칙 98.8 ms, 차이 +0.3 ms [−0.4, +0.9].
  위 참고 행의 +2.4 ms는 대부분 실행 단계 간 차이다 — 같은 40장에서 59절 본실험 단계의 HyperInfer만 97.1 ms로, 59절 DEV 단계(99.1),
  이 실행의 DEV 단계(98.8)·본실험 단계(새 규칙 99.5)보다 약 2 ms 낮았다. FullLoad와 Ours는 단계 간 차이가 1 ms 이내다.
- Ours는 네 방법 중 TTFT가 가장 짧고(HyperInfer의 0.42배, FullLoad의 0.70배, ReComp의 0.38배) EM이 가장 낮다(HyperInfer보다 3.39 pp,
  FullLoad보다 4.65 pp 낮음, 두 CI 모두 0을 포함하지 않음).

DEV 40장 파일럿(같은 세션에서 일곱 arm, followup 평균):

| arm | followup EM | TTFT 평균 (ms) | SSD MB/followup | 읽기 호출 수 |
|---|---:|---:|---:|---:|
| HyperInfer (새 규칙: KV head 0·1·2) | 65.21 | 99.1 | 41.71 | 297.5 |
| HyperInfer (이전 규칙: query head 0·1·2) | 64.15 | 98.8 | 39.85 | 318.6 |
| IMPRESS (새 규칙) | 65.21 | 112.4 | 34.35 | 108.5 |
| Ours (layer별 읽기) | 62.70 | 42.0 | 10.48 | 36.0 |
| Ours (한 번 읽기) | 62.70 | 44.5 | 10.48 | 1.0 |
| Ours (layer별 읽기, blocking GPU 복사) | 62.70 | 53.3 | 10.48 | 36.0 |
| FullLoad | 64.68 | 59.8 | 41.42 | 72.0 |

- 날짜 간 변동(같은 구현, 이 세션 − 59절 실행의 DEV 40장): FullLoad −0.7 ms [−2.0, +0.5], HyperInfer(이전 규칙) −0.3 ms [−1.4, +0.8],
  Ours(한 번 읽기) +0.6 ms [+0.5, +0.7]. 생성 토큰은 세 방법 모두 100% 같다.
- **Ours의 GPU 복사 방식(지시에 없어서 정한 것).** layer별 읽기를 LLaVA Ours의 hook과 같은 blocking 복사(`Tensor.to(device)`)로 옮기면 layer마다 앞 layer의
  GPU 계산을 기다리게 되어 한 번 읽기보다 느리다(53.3 ms). 본실험 arm은 page-locked buffer에서 비동기 복사(`non_blocking=True`)를 쓴다(42.0 ms).
  두 방식의 생성 토큰·읽기 바이트는 같다. FullLoad와 HyperInfer의 hook은 59절 그대로 blocking 복사다(FullLoad hook 약 25 ms의 대부분이 GPU 대기).
  FullLoad에 비동기 복사를 넣은 경우는 재지 않았으므로, Ours/FullLoad 비율에는 읽는 양의 차이와 복사 방식의 차이가 함께 들어 있다.
- gate(4장 → DEV 40장)는 모두 PASS: Ours — layer별 읽기 = 한 번 읽기(토큰, 읽기 바이트), 동기 = 비동기, 두 번 실행 동일, store 행 = FullLoad store의
  같은 토큰 행, 질문 무관, 아직 읽지 않은 layer의 KV를 쓰지 않음(NaN 주입: 각 layer 계산 때 뒤 layer는 모두 NaN). HyperInfer — KV head별로 합친
  모델 attention과 점수·선택 일치, query head 수 = KV head 수이면 새 규칙 = 기존 규칙, 공개 함수 대조 테스트 통과, 유지 100% = FullLoad loader,
  prefetch 끔 ≡ IMPRESS(새 규칙), 출력 = 같은 세션의 IMPRESS, 읽지 않은 KV를 쓰지 않음, 멈춤, 두 번 실행 동일. T1 생성 토큰 = 59절 기록.
  기존 테스트에 새 실패 없음(transformers 4.57.6 / 5.13.1).

실행 전 예상은 0.83시간 / 장치 쓰기 28.6 GB였고, 실제는 0.83시간 / 30.2 GB(gate·DEV 포함 실행 전체 43.3 GB, 커널의 장치 전체 카운터라 다른 프로세스의
쓰기 포함)였다. 기존 코드·결과는 고치지 않았다(새 동작은 새 모듈의 옵션이고 기본값은 기존 동작; 바뀐 기존 파일은 지시된
`docs/hyperinfer_port_contract.md`의 w행과 이 README뿐). ConvBench, MT-VQA, 보존 비율 sweep은 실행하지 않았다.

[보고서](results/qwen3_mtgqa_v2_20261207T155319Z/report.md), [파일럿 보고서](results/qwen3_mtgqa_v2_20261207T155319Z/pilot_report.md),
[실험 계약](docs/qwen3_mtgqa_v2_contract.md), [arms.csv](results/qwen3_mtgqa_v2_20261207T155319Z/arms.csv),
[paired.csv](results/qwen3_mtgqa_v2_20261207T155319Z/paired.csv).
코드: `mmimpress/qwen3/store_v2.py`, `mmimpress/qwen3/serve_v2.py`, `scripts/270_eval_qwen3_mt_gqa_v2.py`, `scripts/271_validate_qwen3_mt_gqa_v2.py`,
`scripts/272_report_qwen3_mt_gqa_v2.py`, `scripts/run_qwen3_mtgqa_v2.sh`, `tests/test_qwen3_v2.py`.

## 61. Qwen3-VL-8B × MT-GQA 재측정: Ours(layer별 비동기 읽기)의 GPU 복사를 LLaVA와 같은 blocking 복사로 (2026-12-08)

60절의 Ours(layer별 읽기)는 hook의 host → GPU 복사에만 non-blocking 복사(`non_blocking=True`)를 썼다. 지시에 없던 선택이었고, LLaVA 실험의
Ours·FullLoad와 Qwen3의 FullLoad·HyperInfer는 모두 blocking 복사(`Tensor.to(device)`)다. Ours의 복사를 LLaVA와 같은 blocking 복사로 두고
60절의 절차(gate 4장 → DEV 40장 → 본실험 398장 / 4,061대화 × 3턴, HyperInfer와 Ours를 대화마다 번갈아 24,366요청)를 처음부터 다시 했다
(중단 없이 1회 실행, 본실험 05:13–06:05 UTC). 60절과 다른 것은 이 복사 방식 하나다. HyperInfer는 60절과 같은 구현(논문의 GQA 규칙, KV head 0·1·2)을
다시 잰 것이고, ReComp와 FullLoad는 59절 실행(2026-12-07 12:16–13:58 UTC)의 같은 이미지·대화·턴 기록과 짝지었다. 측정 보고이며 판정은 두지 않는다.

**Qwen3-VL-8B × MT-GQA의 HyperInfer·Ours 기준 행은 이 절의 값으로 바뀐다. 59절·60절의 행은 참고로 남긴다.**

| 방법 | 실행 | followup EM | T2 EM | T3 EM | TTFT 평균 (ms) | p50 | p95 | SSD MB/followup | 읽기 호출 수 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ReComp | 59절 기록 | 64.00 | 64.20 | 63.80 | 111.5 | 108.9 | 127.1 | 0.00 | 0.0 |
| FullLoad | 59절 기록 | 64.01 | 64.15 | 63.88 | 60.0 | 58.8 | 64.5 | 42.01 | 72.0 |
| HyperInfer | 이 실행 | 62.74 | 62.62 | 62.87 | 101.0 | 99.5 | 109.1 | 42.34 | 301.6 |
| **Ours** | 이 실행 | 59.36 | 59.15 | 59.57 | **54.4** | 54.1 | 55.3 | 10.62 | 36.0 |
| *참고: HyperInfer (60절, 같은 구현)* | 60절 기록 | 62.74 | 62.62 | 62.87 | 99.7 | 98.3 | 107.4 | 42.36 | 302.0 |
| *참고: Ours (60절, layer별 읽기 + non-blocking GPU 복사)* | 60절 기록 | 59.36 | 59.15 | 59.57 | 42.2 | 41.8 | 43.0 | 10.62 | 36.0 |
| *참고: HyperInfer (59절, query head 0·1·2)* | 59절 기록 | 61.86 | 61.31 | 62.40 | 97.3 | 96.6 | 99.5 | 40.51 | 324.5 |
| *참고: Ours (59절, 한 번 읽기)* | 59절 기록 | 59.36 | 59.15 | 59.57 | 44.3 | 44.2 | 45.7 | 10.62 | 1.0 |

T1은 모든 방법이 픽셀부터 계산하고 EM 61.98, 생성 토큰이 59절 기록과 4,061 / 4,061대화에서 같다.

| 비교 (이미지 단위 bootstrap 95% CI) | followup EM 차이 (pp) | TTFT 차이 (ms) | TTFT 비율 |
|---|---:|---:|---:|
| Ours − HyperInfer (같은 실행) | −3.39 [−4.34, −2.46] | −46.6 [−46.9, −46.3] | 0.538 [0.537, 0.540] |
| Ours − FullLoad (59절 기록) | −4.65 [−5.64, −3.71] | −5.6 [−5.9, −5.4] | 0.906 [0.901, 0.910] |
| Ours − ReComp (59절 기록) | −4.64 [−5.60, −3.71] | −57.2 [−58.1, −56.3] | 0.487 [0.483, 0.491] |
| HyperInfer − FullLoad (59절 기록) | −1.27 [−1.82, −0.70] | +41.0 [+40.6, +41.4] | 1.682 [1.673, 1.691] |
| *참고: Ours − Ours (60절, non-blocking GPU 복사)* | 0.00 [0.00, 0.00] | +12.2 [+12.0, +12.4] | 1.289 [1.283, 1.293] |
| *참고: Ours − Ours (59절, 한 번 읽기)* | 0.00 [0.00, 0.00] | +10.1 [+10.0, +10.3] | 1.229 [1.226, 1.232] |
| *참고: HyperInfer − HyperInfer (60절, 같은 구현)* | 0.00 [0.00, 0.00] | +1.3 [+0.9, +1.7] | 1.013 [1.009, 1.017] |
| *참고: HyperInfer − HyperInfer (59절)* | +0.89 [+0.32, +1.44] | +3.6 [+3.3, +4.0] | 1.037 [1.034, 1.041] |

- **Ours는 54.4 ms다.** 60절의 non-blocking 복사 arm(42.2 ms)보다 12.2 ms, 59절의 한 번 읽기(44.3 ms)보다 10.1 ms 길다. 생성 토큰과 읽는 바이트는
  세 방식이 같다(followup 토큰 100% 일치, 10.62 MB). hook 시간이 1.32 → 21.42 ms로 늘었다: blocking 복사는 layer마다 앞 layer의 GPU 계산이 끝나기를
  기다린다(FullLoad의 hook과 같은 성질). 읽기 대기(요청 thread)는 0.18 ms, 읽기의 95.4%가 계산과 겹쳤고 hook이 왔을 때 36개 layer 중 평균 35.8개가
  이미 읽혀 있었다 — 읽기는 60절과 같게 겹치고, 늘어난 시간은 복사 호출의 GPU 대기다.
- **Qwen3에서는 LLaVA와 같은 방식(layer별 읽기 + blocking 복사)이 한 번 읽기보다 느리다.** 같은 세션에서 나란히 잰 DEV 40장: layer별 읽기 54.0 ms,
  한 번 읽기 44.4 ms, 차이 +9.6 ms [+9.2, +10.2]. Ours가 읽는 양이 요청당 10.6 MB(읽기 3–4 ms)라서 읽기를 계산과 겹쳐 얻는 시간보다 layer마다 기다리는
  시간이 크다. LLaVA-NeXT × MT-GQA에서는 읽는 양이 요청당 약 308 MB여서 같은 방식이 한 번 읽기보다 71 ms 빨랐다(DEV 40장 218.9 → 147.8 ms, 38절,
  `results/mt_gqa_async_20261116T081635Z`).
- **Ours/FullLoad는 0.906**(59절 기록과 짝지음; 60절의 0.703은 Ours에만 non-blocking 복사를 쓴 값). 같은 세션에서 나란히 잰 DEV 40장에서는 Ours 54.0 ms /
  FullLoad 60.7 ms, 차이 −6.7 ms [−8.0, −5.5], 비율 0.890 [0.870, 0.908]. 한 번 읽기 Ours / FullLoad는 같은 세션에서 0.731 [0.716, 0.744]다.
- **HyperInfer**는 60절과 생성 토큰이 100% 같고(EM 62.74) TTFT는 101.0 ms로 60절 기록보다 1.3 ms 길다(같은 구현의 실행 간 변동; DEV 40장에서는
  +0.1 ms [−0.7, +0.9]). fallback 14.4%, 평균 Jaccard 0.388, K·V chunk 읽기 57.6%, prefetch로 채운 비율 91.7% — 60절과 같은 수준이다.
- Ours는 네 방법 중 TTFT가 가장 짧고(HyperInfer의 0.54배, FullLoad의 0.91배, ReComp의 0.49배) EM이 가장 낮다(HyperInfer보다 3.39 pp, FullLoad보다 4.65 pp
  낮음, 두 CI 모두 0을 포함하지 않음).

DEV 40장 파일럿(같은 세션에서 여섯 arm, followup 평균):

| arm | followup EM | TTFT 평균 (ms) | SSD MB/followup | 읽기 호출 수 |
|---|---:|---:|---:|---:|
| HyperInfer (새 규칙: KV head 0·1·2) | 65.21 | 99.2 | 41.73 | 297.8 |
| HyperInfer (이전 규칙: query head 0·1·2) | 64.15 | 100.9 | 39.90 | 319.0 |
| IMPRESS (새 규칙) | 65.21 | 113.4 | 34.35 | 108.5 |
| Ours (layer별 읽기, blocking GPU 복사) | 62.70 | 54.0 | 10.48 | 36.0 |
| Ours (한 번 읽기) | 62.70 | 44.4 | 10.48 | 1.0 |
| FullLoad | 64.68 | 60.7 | 41.42 | 72.0 |

- 실행 간 변동(같은 구현, 이 세션 − 이전 실행의 DEV 40장): 59절 실행과는 FullLoad +0.2 ms [−1.2, +1.6], HyperInfer(이전 규칙) +1.8 ms [+0.2, +3.4],
  Ours(한 번 읽기) +0.5 ms [+0.4, +0.6]; 60절 실행과는 HyperInfer(새 규칙) +0.1 ms [−0.7, +0.9], Ours(layer별 읽기, blocking 복사) +0.7 ms [+0.2, +1.3].
  생성 토큰은 다섯 비교 모두 100% 같다.
- gate(4장 → DEV 40장) 19개는 모두 PASS다. 60절의 gate와 같고, "blocking 복사 = non-blocking 복사" 한 줄만 "layer별 읽기 arm 넷(본실험 arm·동기·반복·NaN 주입)이
  모두 blocking GPU 복사로 실행됨"으로 바꿨다. 기존 테스트에 새 실패 없음(transformers 4.57.6 / 5.13.1).

실행 전 예상은 0.86시간 / 장치 쓰기 28.7 GB였고, 실제는 0.86시간 / 30.3 GB(gate·DEV 포함 실행 전체 43.4 GB, 커널의 장치 전체 카운터라 다른 프로세스의
쓰기 포함)였다. 기존 코드·결과는 고치지 않았다(`mmimpress/qwen3/serve_v2.py`의 `gpu_copy="blocking"`은 60절 때부터 있던 옵션이고, 새 스크립트가 그 값을
넘긴다). ConvBench, MT-VQA, 보존 비율 sweep은 실행하지 않았다.

[보고서](results/qwen3_mtgqa_v3_20261208T043338Z/report.md), [파일럿 보고서](results/qwen3_mtgqa_v3_20261208T043338Z/pilot_report.md),
[실험 계약](docs/qwen3_mtgqa_v3_contract.md), [arms.csv](results/qwen3_mtgqa_v3_20261208T043338Z/arms.csv),
[paired.csv](results/qwen3_mtgqa_v3_20261208T043338Z/paired.csv).
코드: `scripts/273_eval_qwen3_mt_gqa_v3.py`, `scripts/274_validate_qwen3_mt_gqa_v3.py`, `scripts/275_report_qwen3_mt_gqa_v3.py`,
`scripts/run_qwen3_mtgqa_v3.sh` (`mmimpress/qwen3/store_v2.py`, `mmimpress/qwen3/serve_v2.py`, `tests/test_qwen3_v2.py`는 60절의 파일 그대로).

## 62. prefetch한 KV의 GPU 복사를 worker가 하는 방식(`gpu_copy="worker_stream"`)이 방법 간 비교를 바꾸는가: MT-GQA DEV 40장, 세 모델 (2026-12-08)

지금까지의 이식본은 worker가 디스크 읽기만 하고 GPU 복사는 요청 thread가 한다(대조표 m행). HyperInfer 공개 코드(`91df7a2`)는 prefetch한 K·V를 worker가
자기 CUDA stream에서 GPU까지 올린다. 옵션 `gpu_copy`를 새로 두고(`"main_thread"` = 기존 동작, 기본값 / `"worker_stream"` = worker가 읽기에 이어 pinned buffer → GPU
복사를 별도 CUDA stream에서 `non_blocking=True`로 하고 event를 기록, 요청 thread는 그 데이터를 쓰기 직전에 event를 기다림) FullLoad·HyperInfer·Ours를 두 방식으로
같은 세션에서 대화마다 번갈아 쟀다. LLaVA-NeXT-7B, LLaVA-1.5-7B, Qwen3-VL-8B × MT-GQA DEV 40장(대화 378개)이고 **본실험은 다시 돌리지 않았다.** 나머지 조건은
각 모델의 최신 본실험(52절, 53절, 60절; Qwen3의 `main_thread` Ours는 61절의 blocking 복사)과 같다. 읽는 바이트·순서·선택·멈춤 규칙은 바꾸지 않았다.
측정 보고이며 판정은 두지 않는다. "유지/변함"은 실행 전에 정한 기준을 그대로 붙인 표시다.

**공개 코드 줄 번호 대조(구현 전 확인).** 동작은 지시문의 서술과 일치한다. 인용 줄 범위 세 곳이 checkout과 어긋난다: `result()`는 P 23–35(인용 P 27–31),
`_copy_readonly_source_to_gpu`는 P 1469–1479(인용 P 1466–1478), 인용한 P 1568–1571은 호출되지 않는 `_prefetch_by_chunk_pinned` 안이고 실제 경로는
`_prefetch_chunks_direct_pinned`(P 1481–1531, 호출 P 1705)다. 동작 차이가 아니어서 멈추지 않고 구현했다. 전체 표는 보고서 0절에 있다.

**한눈에** (followup TTFT 평균 ms, main_thread → worker_stream):

| 모델 | FullLoad | HyperInfer | Ours | Ours/FullLoad | Ours/HyperInfer | HyperInfer/FullLoad | 순서 | 표시 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-VL-8B | 59.4 → 43.3 | 98.9 → 103.8 | 53.8 → 41.8 | 0.907 → 0.966 (+6.5%) | 0.544 → 0.403 (−26.0%) | 1.666 → 2.399 (+44.0%) | 같음 | 변함 |
| LLaVA-1.5-7B | 118.4 → 111.5 | 237.7 → 233.9 | 74.2 → 54.8 | 0.627 → 0.492 (−21.6%) | 0.312 → 0.234 (−25.0%) | 2.007 → 2.099 (+4.6%) | 같음 | 변함 |
| LLaVA-NeXT-7B | 465.5 → 412.6 | 719.4 → 720.4 | 143.3 → 95.7 | 0.308 → 0.232 (−24.7%) | 0.199 → 0.133 (−33.3%) | 1.545 → 1.746 (+13.0%) | 같음 | 변함 |

표시 기준: 세 비율의 변화율이 모두 ±5% 이내이고 평균 순서가 같으면 "유지", 아니면 "변함". 순서는 세 모델·두 방식 모두 Ours < FullLoad < HyperInfer다.

| 모델 | 방법 | main_thread 평균 (ms) | p50 | p95 | worker_stream 평균 (ms) | p50 | p95 | 차이 (ms) [95% CI] | 차이 (%) | followup EM (두 방식 같음) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-VL-8B | FullLoad | 59.4 | 58.9 | 60.4 | 43.3 | 42.8 | 44.8 | −16.1 [−16.7, −15.5] | −27.1% | 64.68 |
| | HyperInfer | 98.9 | 98.2 | 100.6 | 103.8 | 102.4 | 105.1 | +4.8 [+3.8, +6.0] | +4.9% | 65.21 |
| | Ours | 53.8 | 53.5 | 54.6 | 41.8 | 41.5 | 42.9 | −12.1 [−12.6, −11.6] | −22.4% | 62.70 |
| LLaVA-1.5-7B | FullLoad | 118.4 | 116.5 | 133.3 | 111.5 | 110.2 | 116.9 | −7.0 [−7.9, −6.1] | −5.9% | 67.33 |
| | HyperInfer | 237.7 | 236.0 | 253.2 | 233.9 | 232.9 | 248.2 | −3.8 [−5.0, −2.6] | −1.6% | 66.27 |
| | Ours | 74.2 | 73.5 | 76.4 | 54.8 | 54.5 | 56.8 | −19.4 [−20.0, −19.0] | −26.2% | 64.95 |
| LLaVA-NeXT-7B | FullLoad | 465.5 | 475.2 | 541.7 | 412.6 | 420.3 | 486.7 | −52.9 [−55.3, −50.5] | −11.4% | 69.18 |
| | HyperInfer | 719.4 | 717.3 | 824.1 | 720.4 | 720.9 | 811.2 | +1.1 [−1.2, +3.3] | +0.1% | 61.38 |
| | Ours | 143.3 | 142.9 | 162.9 | 95.7 | 94.0 | 113.5 | −47.7 [−49.6, −45.6] | −33.2% | 68.12 |

차이 = worker_stream − main_thread, CI는 이미지 단위 bootstrap(10,000회). 같은 코드를 두 번 잰 arm 사이의 차이(잡음)는 평균의 0.8% 이내다
(가장 큰 것: LLaVA-NeXT FullLoad worker_stream +3.4 ms [+1.6, +5.3], Qwen3 IMPRESS −0.9 ms [−1.6, −0.3]).

| 모델 | 비율 | main_thread | worker_stream | 변화율 [95% CI] | ±5% |
|---|---|---:|---:|---:|---:|
| Qwen3-VL-8B | Ours/FullLoad | 0.907 | 0.966 | +6.5% [+4.9, +8.2] | 벗어남 |
| | Ours/HyperInfer | 0.544 | 0.403 | −26.0% [−27.1, −24.9] | 벗어남 |
| | HyperInfer/FullLoad | 1.666 | 2.399 | +44.0% [+41.5, +46.3] | 벗어남 |
| LLaVA-1.5-7B | Ours/FullLoad | 0.627 | 0.492 | −21.6% [−22.4, −20.7] | 벗어남 |
| | Ours/HyperInfer | 0.312 | 0.234 | −25.0% [−25.6, −24.4] | 벗어남 |
| | HyperInfer/FullLoad | 2.007 | 2.099 | +4.6% [+3.6, +5.6] | 이내 |
| LLaVA-NeXT-7B | Ours/FullLoad | 0.308 | 0.232 | −24.7% [−26.2, −23.1] | 벗어남 |
| | Ours/HyperInfer | 0.199 | 0.133 | −33.3% [−34.7, −32.0] | 벗어남 |
| | HyperInfer/FullLoad | 1.545 | 1.746 | +13.0% [+12.0, +14.0] | 벗어남 |

- **세 모델 모두 표시는 "변함"이고 순서는 그대로다.** worker_stream에서 FullLoad와 Ours는 짧아지고 HyperInfer는 거의 그대로여서(Qwen3 +4.8 ms, LLaVA-1.5 −3.8 ms,
  LLaVA-NeXT +1.1 ms) HyperInfer에 대한 두 방법의 비율이 움직인다.
- **Qwen3(dtype 변환 없음)**: FullLoad −16.1 ms, Ours −12.1 ms. 요청 thread의 hook 시간이 FullLoad 24.6 → 4.5 ms, Ours 21.3 → 1.5 ms로 줄었다(61절에서 본 blocking
  복사의 GPU 대기가 없어진 것). worker_stream의 Ours(41.8 ms)는 60절의 Ours(hook의 non_blocking 복사, 참고 arm 41.5 ms)와 +0.3 ms [+0.1, +0.6] 차이다.
  세 방법을 같은 복사 방식에 두면 Ours/FullLoad는 0.907(main_thread) 또는 0.966(worker_stream)이고, 60절처럼 Ours에만 non_blocking 복사를 쓰면 0.699다.
- **Qwen3의 HyperInfer는 4.8 ms 길어졌다**(같은 코드 반복의 차이는 +0.4 ms, −0.5 ms). hook 시간은 57.4 → 55.9 ms로 1.5 ms 줄었고(그중 cache에 올리는 시간
  4.10 → 3.34 ms) hook 밖 시간(TTFT − hook 시간)이 41.5 → 47.9 ms로 6.4 ms 늘었다. 원인은 가리지 않았다.
- **LLaVA에서는 차이의 대부분이 "누가 복사하는가"가 아니라 "float16 → bfloat16 변환을 어디서 하는가"다.** LLaVA store는 float16, cache는 bfloat16이라 기존의
  blocking 복사(`.to(device, dtype)`)는 변환을 host에서 하고, worker_stream은 저장된 바이트를 올린 뒤 GPU에서 변환한다(block 하나: host 변환 + 복사 1.06 ms /
  4.24 ms, 그대로 복사 + GPU 변환 0.21 ms / 0.76 ms, 576 / 2144 토큰). 복사는 요청 thread에 두고 변환만 GPU로 옮긴 참고 arm으로 나눠 보면:

| 모델 | 방법 | main_thread | main_thread + GPU 변환 | worker 복사 + 전부 GPU 변환 | 변환 위치의 몫 (ms) [95% CI] | 복사 주체의 몫 (ms) [95% CI] |
|---|---|---:|---:|---:|---:|---:|
| LLaVA-1.5-7B | FullLoad | 118.4 | 113.3 | 111.5 | −5.1 [−6.4, −3.5] | −1.8 [−3.4, −0.4] |
| | HyperInfer | 237.7 | 193.0 | 198.2 | −44.7 [−45.9, −43.5] | +5.2 [+4.3, +6.1] |
| | Ours | 74.2 | 56.7 | 54.8 | −17.5 [−18.1, −17.1] | −1.9 [−2.0, −1.7] |
| LLaVA-NeXT-7B | FullLoad | 465.5 | 436.0 | 412.6 | −29.6 [−32.1, −26.8] | −23.4 [−25.2, −21.5] |
| | HyperInfer | 719.4 | 541.7 | 545.4 | −177.6 [−184.2, −171.3] | +3.6 [+1.2, +6.3] |
| | Ours | 143.3 | 93.8 | 95.7 | −49.6 [−51.3, −47.8] | +1.9 [+1.0, +2.8] |

  HyperInfer의 "worker 복사 + 전부 GPU 변환"은 요청 thread가 복사하는 빠진 K·V까지 GPU에서 변환한 참고 arm이다(FullLoad·Ours는 worker_stream arm 그대로).
  지시한 worker_stream 규칙에서는 HyperInfer의 빠진 K·V(layer 1 이후 사용 토큰 중 LLaVA-1.5에서 약 80–83%, LLaVA-NeXT에서 약 99%)가 지금처럼 요청 thread의 host 변환 +
  blocking 복사로 남으므로 HyperInfer만 변환 위치가 거의 바뀌지 않는다. 변환 위치를 전부 GPU로 맞춘 비교(요청 thread 복사 → worker 복사)의 비율 변화는
  LLaVA-1.5 Ours/FullLoad 0.500 → 0.492 (−1.7%), Ours/HyperInfer 0.294 → 0.276 (−5.9%), HyperInfer/FullLoad 1.703 → 1.778 (+4.4%),
  LLaVA-NeXT 0.215 → 0.232 (+7.8%), 0.173 → 0.175 (+1.4%), 1.243 → 1.322 (+6.4%)이다(참고. 같은 기준을 여기에 적용해도 둘 다 "변함"이고 순서는 같다).
- **worker_stream의 FullLoad는 읽기가 TTFT를 정한다.** 요청 thread가 worker의 읽기를 기다린 시간이 LLaVA-1.5 6.6 → 70.2 ms(hook 76.6 ms 중),
  LLaVA-NeXT 98.0 → 343.8 ms(hook 366.7 ms 중)다. LLaVA-NeXT의 Ours도 5.3 → 37.2 ms로 늘고, hook이 왔을 때 복사가 끝나 있던 event는 133 / 24,948개였다
  (Qwen3는 FullLoad 54,432 / 54,432, Ours 27,216 / 27,216).

**HyperInfer** (요청당 평균, main_thread → worker_stream):

| 모델 | followup TTFT (ms) | hook 시간 (ms) | prefetch 대기 (ms) | upload event 대기 (ms) | prefetch로 채운 비율 | prefetch한 바이트 (MB) | 요청 thread가 읽은 빠진 K·V (MB) | fallback layer |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-VL-8B | 98.9 → 103.8 | 57.4 → 55.9 | 0.17 → 0.30 | 0.00 → 0.34 | 91.7% → 91.5% | 31.83 → 31.72 | 2.21 → 2.26 | 5.26 / 36 |
| LLaVA-1.5-7B | 237.7 → 233.9 | 192.9 → 191.7 | 0.22 → 0.26 | 0.00 → 0.37 | 19.5% → 17.2% | 48.12 → 36.90 | 204.63 → 215.85 | 16.52 / 32 |
| LLaVA-NeXT-7B | 719.4 → 720.4 | 662.5 → 664.5 | 0.36 → 0.37 | 0.00 → 0.37 | 1.3% → 0.8% | 20.93 → 19.34 | 964.64 → 966.22 | 16.68 / 32 |

prefetch 대기 = probe key 대기 + 진행 중 읽기 마무리 대기. 채운 비율은 layer 1 이후 사용 토큰 중 prefetch로 채운 몫이다. worker_stream에서는 멈출 때까지 prefetch한 양이
줄었고(LLaVA-1.5 48.1 → 36.9 MB) 채운 비율이 LLaVA-1.5에서 2.3 pp 낮아졌다. 선택·생성 토큰은 두 방식이 같다. IMPRESS는 두 방식에서 같은 코드이고 TTFT 평균 차이가 Qwen3 −0.81%,
LLaVA-1.5 +0.33%, LLaVA-NeXT +0.09%다(gate c).

**GPU 메모리 최대 사용량** (`max_memory_allocated`, followup 요청 중 최대, GiB, main_thread → worker_stream):

| 모델 | FullLoad | HyperInfer | Ours | reserved 최대 (두 방식 같음) |
|---|---:|---:|---:|---:|
| Qwen3-VL-8B | 6.378 → 6.378 | 6.378 → 6.371 | 6.355 → 6.367 | 7.889 |
| LLaVA-1.5-7B | 4.501 → 4.501 | 4.502 → 4.502 | 4.502 → 4.502 | 6.701 |
| LLaVA-NeXT-7B | 6.861 → 6.842 | 6.854 → 6.854 | 6.854 → 6.877 | 9.748 |

가장 큰 증가는 LLaVA-NeXT Ours의 +24.0 MiB다.

**gate**(4장 → DEV 40장, 모델마다 13개)는 세 모델 모두 PASS다: (a) 두 복사 방식의 생성 토큰·읽기 바이트·읽기 호출 수가 같음(FullLoad, Ours는 요청마다;
HyperInfer는 선택에 필요한 K·V와 probe 읽기가 요청마다 같고, 멈춤을 worker 끝까지 미룬 arm에서는 합계도 같음), (b) 복사 전 GPU buffer를 NaN으로 채운 arm의 결과가
같음, (c) IMPRESS가 두 방식에서 토큰이 같고 TTFT 평균·p50 차이 ±2.5%, p95 ±9.0% 이내(DEV 단계의 한도; 4장 단계는 ±4.5%, ±10.0%), (d) 두 번 실행 동일. 기존 테스트에 새 실패 없음(transformers 4.57.6:
1,148개, 5.13.1: 1,166개; `tests/test_gpu_copy.py` 48개는 두 환경 모두 통과). 5.13.1 환경에서 기존 테스트
`test_qwen3_v2.NoGroupingTests.test_selection_and_output_are_the_same`(`kv_prefetch='async'`)이 읽기 호출 수 비교에서 1번 실패했다. 이 테스트는 이 작업의 코드를
불러오지 않아도 60번 중 1번 실패하는 타이밍 의존 테스트이고, 실행 전에 계약에 적은 규칙(읽기 바이트가 같고 호출 수만 다른 실패는 세지 않고 기록)에 따라 기록했다.
전체 suite 안에서는 새 테스트 파일이 있을 때 더 자주 실패했고(12번 중 4번 대 8번 중 0번) 그 원인은 가리지 못했다.

지시문에 없던 결정(계약 9절): LLaVA의 변환 위치 참고 arm 네 개, 타이밍 의존 기존 테스트의 처리, HyperInfer의 바이트·호출 수 비교 방식(합계는 멈춤 시점에 달려 있어
멈춤을 미룬 arm으로 비교), IMPRESS의 TTFT 분포 한도, pinned buffer를 요청 타이머 밖에서 미리 잡는 것, gate FAIL 때 남은 모델도 시작하지 않는 것.

요청 수는 Qwen3 2,646 + 20,412, LLaVA 모델마다 3,087 + 23,814(gate + DEV; arm 18개 / 21개)이고, 08:13–15:08 UTC에 중단 없이 한 번 실행했다(예상 약 10시간,
실제 6.9시간). 장치 쓰기는 Qwen3 6.8 GB, LLaVA-1.5 48.7 GB, LLaVA-NeXT 184.3 GB(커널의 장치 전체 카운터, 예상 0.23 TB)다. 기존 코드·결과는 고치지 않았고
새 파일만 더했다. 고친 기존 파일은 지시받은 `docs/hyperinfer_port_contract.md`의 m행 하나다. 본실험, Qwen3의 ConvBench·MT-VQA·보존 비율 sweep은 실행하지 않았다.

[보고서](results/gpu_copy_mtgqa_20261208T081352Z/report.md), [실험 계약](docs/gpu_copy_contract.md), [대조표](docs/hyperinfer_port_contract.md),
[arms.csv](results/gpu_copy_mtgqa_20261208T081352Z/arms.csv), [report.json](results/gpu_copy_mtgqa_20261208T081352Z/report.json).
코드: `mmimpress/gpu_copy.py`, `mmimpress/qwen3/serve_v3.py`, `tests/test_gpu_copy.py`, `scripts/276_eval_gpu_copy_llava.py`, `scripts/277_eval_gpu_copy_qwen3.py`,
`scripts/278_validate_gpu_copy.py`, `scripts/279_report_gpu_copy.py`, `scripts/gpu_copy_common.py`, `scripts/run_gpu_copy.sh`.

## 63. visual token에서 정적 식별과 동적 식별의 비교: HyperInfer Fig. 4의 형식, MT-GQA, LLaVA-1.5·LLaVA-NeXT (2026-12-09)

HyperInfer 논문 III절 Challenge 1 / Fig. 4는 텍스트 prefix에서 정적 사전 식별(SPI)이 질문별 식별(ORI)보다 품질이 떨어진다고 보고한다. 같은 형식을 visual token에
옮겨, 유지 비율 50 / 25 / 10 / 5%에서 (a) 정적으로 고른 집합이 동적으로 고른 집합을 얼마나 덮는지(recall), (b) 그 집합만 보이게 했을 때의 followup EM을 쟀다.
LLaVA-1.5-7B, LLaVA-NeXT-7B × MT-GQA 398장 / 4,061대화 × 3턴(followup 8,122요청)이고, 모델·토큰화·생성 조건은 52절(LLaVA-NeXT, official 토큰화)·53절(LLaVA-1.5)과 같다.
**측정 보고이며 판정은 두지 않는다.**

- **SSD를 쓰지 않았고 TTFT를 재지 않았다.** 이미지의 visual K·V를 GPU 메모리에 두고, layer마다 k = ceil(r·N/100)개의 visual token 행만 요청 cache에 넣고 나머지는
  가렸다(N = separator를 뺀 visual token 수; separator와 텍스트는 항상 보임; 위치는 원래 위치).
- **이력이 기존 본실험과 다르다.** T2–T3 프롬프트의 이력에는 모든 arm에 FullLoad의 답을 넣었다(공통 이력). 기존 본실험은 방법마다 자기 답을 넣으므로(자기 이력)
  여기의 EM은 기존 표의 EM과 정의가 다르다. FullLoad만 두 정의가 같다. T1은 모든 arm이 전체 토큰으로 픽셀부터 계산한 같은 요청이다.

| arm | 중요도 | 선택 |
|---|---|---|
| Dynamic-Q (주) | 현재 요청의 suffix 행이 visual token에 준 attention, 모든 head의 합 | 요청마다, layer마다 상위 k |
| Dynamic-H (보조) | HyperInfer 정의: prefix 행 + suffix 행의 attention 열 합, 모든 head | 요청마다, layer마다 상위 k |
| Static-history | 그 대화의 T1 요청에서 Dynamic-Q와 같은 방식 | T1에서 정해 T2–T3에 재사용 |
| Static-image | VisionZip image-only 중요도(Ours와 같음) | 이미지마다 상위 k, 모든 layer 같은 집합 |
| Random | 없음 | 이미지마다 고정된 무작위 k개, 모든 layer 같은 집합 |
| FullLoad | — | 100% |

Dynamic arm은 전체 visual KV로 한 번 추론해 attention을 읽고, 그 선택만 보이게 다시 추론했다(head 투표·fallback 없음).

**(a) recall** — |정적 ∩ Dynamic-Q| / k, followup 요청·layer 평균. 괄호 안은 attention 질량 기준 recall(Dynamic-Q 중요도 합 중 정적 집합이 덮는 몫).

| 모델 | 정적 arm | 50% | 25% | 10% | 5% |
|---|---|---:|---:|---:|---:|
| LLaVA-1.5-7B | Static-history | 0.925 (0.878) | 0.886 (0.735) | 0.848 (0.573) | 0.841 (0.480) |
| | Static-image | 0.675 (0.781) | 0.476 (0.526) | 0.323 (0.277) | 0.280 (0.172) |
| | Random | 0.502 (0.502) | 0.250 (0.250) | 0.101 (0.101) | 0.051 (0.050) |
| | (Dynamic-Q 집합 자신의 질량) | (0.885) | (0.747) | (0.586) | (0.489) |
| LLaVA-NeXT-7B | Static-history | 0.920 (0.821) | 0.881 (0.641) | 0.851 (0.451) | 0.837 (0.342) |
| | Static-image | 0.652 (0.642) | 0.455 (0.379) | 0.300 (0.195) | 0.235 (0.125) |
| | Random | 0.501 (0.504) | 0.251 (0.253) | 0.101 (0.102) | 0.051 (0.051) |
| | (Dynamic-Q 집합 자신의 질량) | (0.829) | (0.656) | (0.466) | (0.355) |

이미지 단위 bootstrap 95% 구간은 모든 칸에서 ±0.007 이내다(보고서). Dynamic-H를 기준으로 한 recall은 Static-history 0.67 / 0.53 / 0.44 / 0.44(LLaVA-1.5),
0.70 / 0.55 / 0.40 / 0.32(LLaVA-NeXT), Static-image 0.65 / 0.45 / 0.31 / 0.27, 0.64 / 0.44 / 0.29 / 0.24다.

**(b) 품질** — followup EM(%), 공통 이력. FullLoad(100%)는 LLaVA-1.5 65.37 [63.94, 66.73], LLaVA-NeXT 68.46 [66.92, 69.91].

| 모델 | arm | 50% | 25% | 10% | 5% |
|---|---|---:|---:|---:|---:|
| LLaVA-1.5-7B | Dynamic-Q | 65.07 | 64.85 | 64.23 | 63.20 |
| | Dynamic-H | 64.69 | 63.84 | 62.92 | 60.81 |
| | Static-history | 64.71 | 63.21 | 60.44 | 58.22 |
| | Static-image | 64.90 | 63.41 | 60.44 | 57.81 |
| | Random | 64.53 | 62.78 | 60.58 | 57.35 |
| LLaVA-NeXT-7B | Dynamic-Q | 68.36 | 68.39 | 67.66 | 63.78 |
| | Dynamic-H | 62.37 | 60.99 | 60.35 | 56.78 |
| | Static-history | 68.31 | 66.95 | 63.73 | 58.10 |
| | Static-image | 68.19 | 66.66 | 63.54 | 58.63 |
| | Random | 68.32 | 66.12 | 60.60 | 51.08 |

각 칸의 95% 구간은 ±1.3–1.9 pp다(arm 사이의 비교는 아래의 짝지은 차이로 본다).

**짝지은 차이** (pp, a − b) [이미지 단위 bootstrap 10,000회, 95% 구간]:

| 모델 | a − b | 50% | 25% | 10% | 5% |
|---|---|---:|---:|---:|---:|
| LLaVA-1.5-7B | Static-image − Dynamic-Q | −0.17 [−0.64, +0.28] | −1.44 [−2.08, −0.79] | −3.79 [−4.64, −2.95] | −5.39 [−6.37, −4.46] |
| | Static-history − Dynamic-Q | −0.36 [−0.79, +0.06] | −1.64 [−2.26, −1.02] | −3.79 [−4.58, −3.03] | −4.97 [−5.84, −4.11] |
| | Static-image − Static-history | +0.18 [−0.31, +0.68] | +0.20 [−0.50, +0.92] | +0.00 [−0.83, +0.82] | −0.42 [−1.30, +0.44] |
| | Dynamic-Q − FullLoad | −0.30 [−0.64, +0.05] | −0.52 [−0.96, −0.07] | −1.13 [−1.69, −0.56] | −2.17 [−2.89, −1.43] |
| | Static-image − FullLoad | −0.47 [−0.93, +0.00] | −1.96 [−2.63, −1.28] | −4.92 [−5.80, −4.03] | −7.56 [−8.59, −6.51] |
| | Static-history − FullLoad | −0.65 [−1.10, −0.20] | −2.15 [−2.81, −1.50] | −4.92 [−5.77, −4.09] | −7.14 [−8.13, −6.16] |
| | Random − FullLoad | −0.84 [−1.40, −0.28] | −2.59 [−3.30, −1.86] | −4.79 [−5.68, −3.90] | −8.02 [−9.01, −7.02] |
| | Static-image − Random | +0.37 [−0.22, +0.95] | +0.63 [−0.13, +1.38] | −0.14 [−0.97, +0.68] | +0.46 [−0.41, +1.32] |
| | Static-history − Random | +0.18 [−0.43, +0.81] | +0.43 [−0.31, +1.16] | −0.14 [−0.98, +0.71] | +0.87 [+0.02, +1.73] |
| | Dynamic-Q − Random | +0.54 [+0.00, +1.10] | +2.07 [+1.33, +2.80] | +3.66 [+2.82, +4.48] | +5.85 [+4.92, +6.80] |
| | Dynamic-H − Dynamic-Q | −0.38 [−0.91, +0.15] | −1.01 [−1.63, −0.38] | −1.32 [−2.02, −0.61] | −2.39 [−3.22, −1.57] |
| LLaVA-NeXT-7B | Static-image − Dynamic-Q | −0.17 [−0.61, +0.26] | −1.74 [−2.42, −1.05] | −4.11 [−4.90, −3.32] | −5.15 [−6.34, −3.96] |
| | Static-history − Dynamic-Q | −0.05 [−0.40, +0.30] | −1.44 [−1.98, −0.91] | −3.93 [−4.67, −3.18] | −5.68 [−6.55, −4.80] |
| | Static-image − Static-history | −0.12 [−0.60, +0.36] | −0.30 [−0.99, +0.40] | −0.18 [−1.01, +0.65] | +0.53 [−0.55, +1.61] |
| | Dynamic-Q − FullLoad | −0.10 [−0.35, +0.16] | −0.06 [−0.43, +0.31] | −0.80 [−1.32, −0.29] | −4.68 [−5.77, −3.64] |
| | Static-image − FullLoad | −0.27 [−0.72, +0.18] | −1.80 [−2.47, −1.13] | −4.91 [−5.74, −4.07] | −9.83 [−11.00, −8.67] |
| | Static-history − FullLoad | −0.15 [−0.50, +0.20] | −1.50 [−2.05, −0.95] | −4.73 [−5.50, −3.96] | −10.35 [−11.54, −9.19] |
| | Random − FullLoad | −0.14 [−0.59, +0.33] | −2.34 [−3.06, −1.62] | −7.86 [−8.80, −6.95] | −17.37 [−19.31, −15.50] |
| | Static-image − Random | −0.14 [−0.65, +0.38] | +0.54 [−0.18, +1.25] | +2.94 [+1.98, +3.91] | +7.55 [+6.09, +9.09] |
| | Static-history − Random | −0.01 [−0.52, +0.48] | +0.84 [+0.11, +1.55] | +3.13 [+2.21, +4.03] | +7.02 [+5.51, +8.59] |
| | Dynamic-Q − Random | +0.04 [−0.44, +0.52] | +2.28 [+1.56, +3.00] | +7.05 [+6.19, +7.93] | +12.69 [+11.05, +14.38] |
| | Dynamic-H − Dynamic-Q | −5.98 [−6.89, −5.07] | −7.40 [−8.37, −6.43] | −7.30 [−8.29, −6.34] | −6.99 [−8.23, −5.76] |

![LLaVA-1.5-7B](results/static_vs_dynamic_20261209T092601Z/fig_l15.png)
![LLaVA-NeXT-7B](results/static_vs_dynamic_20261209T092601Z/fig_next.png)

숫자가 말하는 것(판정 아님):

- **정적 − Dynamic-Q의 EM 차이는 유지 비율이 낮을수록 커진다.** 50%에서는 두 모델 모두 구간이 0을 포함하고, 25%에서 −1.4 ~ −1.7 pp, 10%에서 −3.8 ~ −4.1 pp,
  5%에서 −5.0 ~ −5.7 pp다(Static-image와 Static-history 모두, 25% 이하에서는 구간이 0을 포함하지 않음).
- **Static-image와 Static-history는 recall이 크게 다른데 EM은 구별되지 않는다.** Dynamic-Q에 대한 recall은 Static-history 0.84–0.93, Static-image 0.24–0.68인데,
  두 arm의 EM 차이는 두 모델·네 비율 모두 구간이 0을 포함한다(가장 큰 값 +0.53 [−0.55, +1.61]).
- **Static-history의 recall은 비율에 따라 조금만 줄고**(0.92 → 0.84), Static-image는 0.65–0.68 → 0.24–0.28로 줄며, Random은 유지 비율과 같다. 질량 기준으로는
  Static-history가 Dynamic-Q 집합 자신의 값에 가깝다(25%: 0.735 대 0.747, 0.641 대 0.656).
- **정적 arm과 Random의 차이는 모델에 따라 다르다.** LLaVA-1.5에서는 Static-image − Random의 구간이 네 비율 모두 0을 포함하고, Static-history − Random은
  5%에서만 0을 벗어난다(+0.87 [+0.02, +1.73]). LLaVA-NeXT에서는 10%에서 +2.9 ~ +3.1 pp, 5%에서 +7.0 ~ +7.6 pp다(Random의 5% EM 51.08).
- **Dynamic-Q − FullLoad**는 LLaVA-1.5 −0.30 / −0.52 / −1.13 / −2.17 pp, LLaVA-NeXT −0.10 / −0.06 / −0.80 / −4.68 pp다(LLaVA-NeXT는 25%까지 구간이 0을 포함).
- **같은 이미지의 다른 요청 사이에서 Dynamic-Q 집합은 많이 겹친다.** 같은 대화의 T2–T3 쌍 0.96 / 0.93 / 0.91 / 0.91(두 모델 거의 같음), 다른 대화의 followup 쌍(96,404쌍)
  LLaVA-1.5 0.92 / 0.87 / 0.82 / 0.82, LLaVA-NeXT 0.93 / 0.88 / 0.83 / 0.80. 다른 대화의 T1에서 정한 Static-history 집합 사이는 0.92–0.94 / 0.86–0.89 / 0.80–0.83 / 0.80이다.
- **layer별**: Static-history의 recall은 앞쪽 layer(L0–L2)에서 0.92–0.97로 높고 L14에서 가장 낮다(5%에서 0.70 / 0.69; LLaVA-NeXT의 25%만 L4에서 가장 낮음). Static-image는 L0에서 가장 낮다
  (5%에서 0.03–0.06, Random 수준). 전체 layer는 `recall.csv`와 `fig_*_layers`에 있다.
- **Dynamic-H(보조)는 LLaVA-NeXT에서 Dynamic-Q보다 6.0–7.4 pp 낮고, 50%·25%에서는 Random보다도 낮다**(−5.95 [−6.89, −5.03], −5.12 [−6.06, −4.21]; 10%에서 −0.25,
  5%에서 +5.70). 턴별로는 T2가 더 낮다(50%: T2 58.83, T3 65.92). LLaVA-1.5에서는 Dynamic-Q보다 0.4–2.4 pp 낮고 Random보다 높다. Dynamic-H 집합은 요청에 거의
  의존하지 않는다: 같은 이미지의 다른 대화 요청 사이 겹침이 LLaVA-1.5 0.98–0.99, LLaVA-NeXT 0.995–0.997이고, 같은 요청의 Dynamic-Q 집합과의 겹침은 0.68 → 0.46,
  0.70 → 0.31이다. r = 100%에서 Dynamic-H arm의 토큰은 FullLoad와 같았다(gate b).
  - 참고 확인(계약 밖, gate 4장의 요청 하나씩, [supplement](results/static_vs_dynamic_20261209T092601Z/supplement/README.md)): Dynamic-H 중요도 합의 96%(LLaVA-1.5) /
    99%(LLaVA-NeXT)가 prefix 행 몫이고, Dynamic-H 집합은 prefix 행 몫만으로 고른 집합과 0.97–0.99 / 0.99 겹친다. 고른 토큰은 visual token 열의 앞쪽에 몰린다
    (앞쪽 절반에 있는 비율: 50%에서 0.61 / 0.62, 5%에서 0.78 / 0.87; Dynamic-Q는 0.38 → 0.37 / 0.50 → 0.30). LLaVA-NeXT에서 앞 576개(base image)에 있는 비율은
    Dynamic-H 0.37 / 0.52 / 0.69 / 0.78, Dynamic-Q 0.34 / 0.34 / 0.29 / 0.24다. 이것이 EM 차이의 원인인지는 가리지 않았다.
- **참고(자기 이력과 공통 이력)**: 같은 요청에서 Static-image 25%의 EM은 공통 이력 63.41 / 66.66(LLaVA-1.5 / LLaVA-NeXT), 53절·52절의 Ours 기록(자기 이력) 63.28 / 66.46이다.
  자기 이력으로 돌린 Static-image 25%의 토큰은 Ours 기록과 같았다(gate c, DEV 40장 756/756).

**gate**(4장 → DEV 40장)는 두 모델 모두 PASS이고 그 뒤에 본실험을 시작했다: (a) FullLoad 토큰 = 기존 본실험 기록(47절 v2, 45절; DEV T1 378/378, followup 756/756),
(b) r = 100%에서 모든 arm의 토큰 = FullLoad, (c) Static-image 25% 자기 이력의 토큰 = 52·53절 Ours 기록, (d) 선택되지 않은 원본 행에 NaN을 넣어도 결과가 같고 가려진 cache
행이 0(DEV 27,216/27,216 요청), (e) 두 번 실행 동일(토큰, KV 비트, 중요도), (f) Dynamic-Q 중요도 = 별도 hook으로 모델 attention에서 직접 합한 값(최대 상대 차이
1.7e-07, 허용 1e-4), (g) 조건(official 토큰 id, 요청 수, k = ceil), (h) 기존 테스트에 새 실패 없음(transformers 4.57.6: 1,172개, 5.13.1: 1,190개, 이 작업 전부터 있던 실패
5개씩) + 새 테스트 `tests/test_static_dynamic.py` 24개가 두 환경에서 skip 없이 통과. gate f에서 hook으로 읽은 값의 top-k 집합이 기록과 같은 요청은 LLaVA-NeXT DEV
followup에서 754/756이고 나머지는 모두 같았다(집합 일치는 기준이 아니고 기록이다). 본실험 뒤의 기록: FullLoad 토큰 = 기존 기록 T1 4,061/4,061, followup 8,122/8,122(두 모델),
요청 174,623건씩(예상과 같음), LLaVA-NeXT official 토큰 id 12,183/12,183.

**소요 시간**: 본실험 전에 DEV 40장 실측으로 기록한 예상은 LLaVA-1.5 3.83 h, LLaVA-NeXT 4.95 h였고 실제는 3.41 h, 4.38 h다. gate 4장 + DEV 40장은 0.69 h, 0.91 h.
전체는 09:26–18:52 UTC(9.4시간)에 중단 없이 한 번 실행했다. 요청 수는 모델마다 gate 3,920 + DEV 30,240 + 본실험 174,623이다.

지시문에 없던 결정(계약 8절): T1은 대화마다 한 번 실행해 모든 arm이 공유; Dynamic arm의 첫 추론은 FullLoad arm의 요청 자체이고 중요도는 프롬프트 prefill의 attention에서
읽음; N은 separator를 뺀 수; Dynamic-H는 모든 head의 합 하나로 순위를 매기고 prefix 행 몫은 이미지의 첫 T1 요청에서 읽음(IMPRESS 이식본과의 차이는 계약 3절);
Random은 이미지마다 한 무작위 순서의 앞 k개; 질량 기준 recall의 분모는 content 토큰 전체; 요청 사이 겹침을 같은 대화·다른 대화로 나누고 Dynamic-H·Static-history도 기록;
NaN은 원본 쪽의 선택되지 않은 행에 주입(요청 cache의 가려진 행에 넣으면 가중치 0 × NaN으로 mask가 맞아도 NaN이 됨); gate f의 허용 오차 1e-4; gate 단계에만 두는 arm;
gate FAIL 때 남은 모델도 시작하지 않는 것; 선택 집합 자체는 저장하지 않음(recall·겹침은 실행 중 계산).

기존 코드·결과는 고치지 않았고 새 파일만 더했다. 그림은 초안이다.

[보고서](results/static_vs_dynamic_20261209T092601Z/report.md), [실험 계약](docs/static_vs_dynamic_contract.md),
[arms.csv](results/static_vs_dynamic_20261209T092601Z/arms.csv), [recall.csv](results/static_vs_dynamic_20261209T092601Z/recall.csv),
[overlap.csv](results/static_vs_dynamic_20261209T092601Z/overlap.csv), [paired.csv](results/static_vs_dynamic_20261209T092601Z/paired.csv),
그림 [LLaVA-1.5](results/static_vs_dynamic_20261209T092601Z/fig_l15.pdf) · [LLaVA-NeXT](results/static_vs_dynamic_20261209T092601Z/fig_next.pdf) ·
layer별 [LLaVA-1.5](results/static_vs_dynamic_20261209T092601Z/fig_l15_layers.pdf) · [LLaVA-NeXT](results/static_vs_dynamic_20261209T092601Z/fig_next_layers.pdf).
코드: `mmimpress/static_dynamic.py`, `tests/test_static_dynamic.py`, `scripts/280_eval_static_vs_dynamic.py`, `scripts/281_validate_static_vs_dynamic.py`,
`scripts/282_report_static_vs_dynamic.py`, `scripts/static_dynamic_common.py`, `scripts/run_static_vs_dynamic.sh`.

## 64. Qwen3-VL-8B × MT-GQA 본실험: 두 해상도 설정(S-low, S-high), 최종 구성(`gpu_copy="worker_stream"`) (2026-12-10)

Qwen3-VL-8B를 세 번째 모델로 싣기 위해 MT-GQA 본실험(398장 / 4,061대화 × 3턴)을 최종 구성으로 다시 쟀다. 방법은 ReComp, FullLoad, HyperInfer, Ours이고
네 arm을 한 실행에서 대화마다 번갈아 돌렸다(설정마다 48,732요청). 최종 구성은 62절의 `gpu_copy="worker_stream"`(`mmimpress/qwen3/serve_v3.py`)이다:
FullLoad는 layer 순서 비동기 읽기 + worker 복사, HyperInfer는 60절의 논문 GQA 규칙(`probe_unit="kv_head"`, KV head 0·1·2)에 prefetch한 K·V를 worker가 복사하고
probe key와 빠진 K·V는 주 thread가 복사하고 기다림, Ours는 균등 25%(k = ceil(0.25·N))·원래 토큰 순서·layer 순서 비동기 읽기(60절) + worker 복사다.
store는 bfloat16 비트 그대로라 읽을 때 변환이 없다. 해상도는 두 설정을 모두 쟀고 한쪽을 고르지 않는다.

| 설정 | min_pixels / max_pixels | 이미지당 visual token (398장: 최소 / 중앙 / 평균 / 최대) | 이미지당 Visual KV (평균) |
|---|---:|---:|---:|
| **S-low** (59절 설정) | 262,144 / 1,048,576 | 260 / 280 / 282.7 / 400 | 41.7 MB |
| **S-high** | 1,992,704 / 1,992,704 | 1,952 / 1,989 / 1,999.3 / 2,035 | 294.8 MB |

그 밖의 조건은 59절과 같다(revision `0c351dd0…`, NF4, eager attention, greedy, 생성 상한 16, seed 1234, 요청 전 page cache drop, T1은 모든 방법이 픽셀부터,
T2–T3는 자기 방법의 생성 이력, TTFT 구간). 측정 보고이며 판정은 두지 않는다. 기존 코드·결과는 고치지 않았다.

**0단계(S-high의 픽셀 값).** min_pixels = max_pixels = P로 고정하고 P = n × 1,024(n = 1,600 … 2,200)를 processor만으로 398장에 적용해, 평균 토큰 수가 2,000에
가장 가까운 **P = 1,992,704 (n = 1,946)**를 실행 전에 계약에 고정했다. MT-GQA 이미지는 모두 그보다 작아 확대되고, 가로·세로가 32의 배수로 올림되어 토큰 수가
n보다 조금 많다.

| n (P = n × 1,024) | 1,800 | 1,900 | 1,945 | **1,946** | 1,950 | 2,000 | 2,048 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 398장 평균 토큰 수 | 1,826.1 | 1,940.9 | 1,991.9 | **1,999.3** | 2,002.1 | 2,034.0 | 2,099.2 |

### 두 설정 요약 (본실험 398장, followup 8,122요청)

| 항목 | S-low | S-high |
|---|---:|---:|
| 이미지당 visual token 수 (평균, 최소–최대) | 282.7 (260–400) | 1,999.3 (1,952–2,035) |
| 이미지당 Visual KV 크기 (MB) | 41.7 | 294.8 |
| T1 EM (네 방법 공통) | 61.98 | 62.60 |
| ReComp followup EM | 64.00 | 64.52 |
| FullLoad followup EM | 64.01 | 64.59 |
| HyperInfer followup EM | 62.74 | 64.05 |
| Ours followup EM | 59.36 | 62.08 |
| ReComp TTFT 평균 (ms) | 111.6 | 1,462.2 |
| FullLoad TTFT 평균 (ms) | 44.8 | 146.8 |
| HyperInfer TTFT 평균 (ms) | 103.7 | 196.8 |
| Ours TTFT 평균 (ms) | 42.3 | 45.0 |
| TTFT 비율 Ours / FullLoad | 0.944 | 0.307 |
| TTFT 비율 Ours / HyperInfer | 0.408 | 0.229 |
| TTFT 비율 HyperInfer / FullLoad | 2.312 | 1.341 |
| TTFT 비율 Ours / ReComp | 0.379 | 0.031 |

같은 DEV 40장(378대화, followup 756요청)에서, 참고로 LLaVA 두 모델의 62절 값(worker_stream arm; 62절에는 ReComp arm이 없다)과 함께:

| 항목 | Qwen3-VL-8B S-low | Qwen3-VL-8B S-high | LLaVA-1.5-7B (62절) | LLaVA-NeXT-7B (62절) |
|---|---:|---:|---:|---:|
| 이미지당 visual token 수 (평균, 최소–최대) | 280.1 (260–361) | 1,996.7 (1,961–2,035) | 576 | 2,184.0 (1,440–2,880) |
| 이미지당 Visual KV 크기 (MB) | 41.3 | 294.4 | 302.0 | 1,166.9 |
| ReComp followup EM | 64.95 | 65.74 | — | — |
| FullLoad followup EM | 64.68 | 65.87 | 67.33 | 69.18 |
| HyperInfer followup EM | 65.21 | 64.68 | 66.27 | 61.38 |
| Ours followup EM | 62.70 | 65.08 | 64.95 | 68.12 |
| ReComp TTFT 평균 (ms) | 110.4 | 1,459.7 | — | — |
| FullLoad TTFT 평균 (ms) | 44.0 | 136.6 | 111.5 | 412.6 |
| HyperInfer TTFT 평균 (ms) | 103.8 | 196.8 | 233.9 | 720.4 |
| Ours TTFT 평균 (ms) | 42.3 | 44.0 | 54.8 | 95.7 |
| TTFT 비율 Ours / FullLoad | 0.962 | 0.322 | 0.492 | 0.232 |
| TTFT 비율 Ours / HyperInfer | 0.408 | 0.223 | 0.234 | 0.133 |
| TTFT 비율 HyperInfer / FullLoad | 2.360 | 1.440 | 2.099 | 1.746 |
| TTFT 비율 Ours / ReComp | 0.383 | 0.030 | — | — |

LLaVA의 Visual KV 크기는 FullLoad가 followup 한 번에 읽은 바이트(FP16 store), Qwen3의 값은 토큰당 147,456 B(36 layer, BF16) × 평균 토큰 수다.
LLaVA-NeXT의 토큰 수는 62절 DEV 40장 실행 기록의 이미지별 content token 수다(anyres라 이미지마다 다르다).

- **S-low → S-high로 토큰 수와 Visual KV가 7.07배가 될 때 followup TTFT는 ReComp 13.1배(111.6 → 1,462.2 ms), FullLoad 3.28배(44.8 → 146.8), HyperInfer 1.90배
  (103.7 → 196.8), Ours 1.06배(42.3 → 45.0)다.** Ours가 읽는 양은 10.62 → 73.91 MB/followup으로 늘었고 읽기 호출은 두 설정 모두 36회다.
- **TTFT 순서는 두 설정 모두 Ours < FullLoad < HyperInfer < ReComp다.** Ours/FullLoad는 0.944 → 0.307, Ours/HyperInfer는 0.408 → 0.229, HyperInfer/FullLoad는
  2.312 → 1.341이다.
- **followup EM은 네 방법 모두 S-high가 높다**: ReComp +0.52, FullLoad +0.58, HyperInfer +1.31, Ours +2.72 pp(설정 간 차이에는 CI를 계산하지 않았다).
  Ours − FullLoad는 −4.65 pp [−5.64, −3.71] → −2.51 pp [−3.26, −1.74], Ours − HyperInfer는 −3.39 pp [−4.34, −2.46] → −1.97 pp [−2.65, −1.30]로, 두 설정 모두
  CI가 0을 포함하지 않는다. Ours가 남기는 토큰은 이미지당 평균 70.8개(S-low) / 500.3개(S-high)다.

### S-low (min_pixels 262,144 / max_pixels 1,048,576)

본실험 2026-12-10 04:11–05:51 UTC, 프로세스 시작 1회.

| 방법 | followup EM | T2 EM | T3 EM | TTFT 평균 (ms) | p50 | p95 | SSD MB/followup | 읽기 호출 수 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ReComp | 64.00 | 64.20 | 63.80 | 111.6 | 109.1 | 126.8 | 0.00 | 0.0 |
| FullLoad | 64.01 | 64.15 | 63.88 | 44.8 | 43.3 | 53.7 | 42.01 | 72.0 |
| HyperInfer | 62.74 | 62.62 | 62.87 | 103.7 | 102.4 | 106.1 | 42.37 | 302.4 |
| **Ours** | 59.36 | 59.15 | 59.57 | **42.3** | 41.9 | 43.3 | 10.62 | 36.0 |

| 비교 (이미지 단위 bootstrap 95% CI) | followup EM 차이 (pp) | TTFT 차이 (ms) | TTFT 비율 |
|---|---:|---:|---:|
| Ours − HyperInfer | −3.39 [−4.34, −2.46] | −61.4 [−61.6, −61.1] | 0.408 [0.407, 0.410] |
| Ours − FullLoad | −4.65 [−5.64, −3.71] | −2.5 [−2.9, −2.2] | 0.944 [0.936, 0.951] |
| Ours − ReComp | −4.64 [−5.60, −3.71] | −69.3 [−70.3, −68.5] | 0.379 [0.376, 0.382] |
| HyperInfer − FullLoad | −1.27 [−1.82, −0.70] | +58.8 [+58.5, +59.2] | 2.312 [2.296, 2.328] |

- **생성 토큰이 기존 기록과 모두 같다.** T1–T3의 48,732요청에서 불일치는 ReComp 0, FullLoad 0(59절 기록), HyperInfer 0, Ours 0(60절 기록)건이다. 그래서 EM은
  59절·60절·61절과 같고, 달라진 것은 TTFT다: 61절(주 thread 복사)의 FullLoad 60.0 / HyperInfer 101.0 / Ours 54.4 ms가 44.8 / 103.7 / 42.3 ms가 됐다
  (62절 DEV 40장의 worker_stream 값 43.3 / 103.8 / 41.8 ms와 같은 수준). packed store도 59절 실행의 store와 398 / 398장에서 같다(파일 SHA-256, 선택 토큰).
- HyperInfer: fallback 비율 14.4%, 평균 Jaccard 0.388, prefetch로 채운 비율 92.1%, hook 시간 55.8 ms/followup. prefetch로 읽은 양 32.16 MB, 읽고 쓰지 않은 양
  7.61 MB, 주 thread가 동기로 읽은 양 2.21 MB, probe 읽기 8.00 MB. hook 안: 선택 계산 13.8 ms, 빠진 KV 동기 읽기 2.0 ms, GPU 적재 3.3 ms, GPU 동기화 대기 17.2 ms.
- Ours: hook 1.5 ms, prefill 41.6 ms. FullLoad: hook 6.4 ms, prefill 44.0 ms. GPU 메모리 최대 할당 6.83 GiB.
- DEV 40장(gate용, IMPRESS는 여기서만): HyperInfer / IMPRESS TTFT 0.908 [0.900, 0.917](103.8 / 114.3 ms), 생성 토큰 100% 일치.

### S-high (min_pixels = max_pixels = 1,992,704)

본실험 2026-12-10 09:18–20:51 UTC, 프로세스 시작 9회(아래 "실행 중 중단" 참고).

| 방법 | followup EM | T2 EM | T3 EM | TTFT 평균 (ms) | p50 | p95 | SSD MB/followup | 읽기 호출 수 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ReComp | 64.52 | 64.93 | 64.10 | 1,462.2 | 1,466.3 | 1,525.5 | 0.00 | 0.0 |
| FullLoad | 64.59 | 65.01 | 64.17 | 146.8 | 149.2 | 171.0 | 294.93 | 72.0 |
| HyperInfer | 64.05 | 64.57 | 63.53 | 196.8 | 195.5 | 207.4 | 227.91 | 291.8 |
| **Ours** | 62.08 | 62.10 | 62.05 | **45.0** | 43.6 | 54.3 | 73.91 | 36.0 |

| 비교 (이미지 단위 bootstrap 95% CI) | followup EM 차이 (pp) | TTFT 차이 (ms) | TTFT 비율 |
|---|---:|---:|---:|
| Ours − HyperInfer | −1.97 [−2.65, −1.30] | −151.8 [−152.4, −151.2] | 0.229 [0.227, 0.230] |
| Ours − FullLoad | −2.51 [−3.26, −1.74] | −101.8 [−103.5, −99.9] | 0.307 [0.303, 0.310] |
| Ours − ReComp | −2.44 [−3.17, −1.69] | −1,417.2 [−1,421.0, −1,413.4] | 0.031 [0.031, 0.031] |
| HyperInfer − FullLoad | −0.54 [−1.06, −0.03] | +50.0 [+48.1, +52.1] | 1.341 [1.324, 1.359] |

- T1은 EM 62.60, TTFT 평균 1,422 ms이고 생성 토큰이 네 방법에서 398 / 398장 모두 같다.
- **HyperInfer의 prefetch가 채운 비율이 92.1%(S-low) → 17.7%로 내려갔다.** prefetch로 읽은 양 19.50 MB, 읽고 쓰지 않은 양 0.01 MB, 주 thread가 동기로 읽은 양
  152.24 MB, probe 읽기 56.16 MB / followup. hook 시간은 155.0 ms/followup(선택 계산 20.2 ms, 빠진 KV 동기 읽기 75.7 ms, GPU 적재 17.3 ms, GPU 동기화 대기 18.9 ms).
  fallback 비율 11.4%, 평균 Jaccard 0.388, K·V chunk 읽기 비율 57.4%. HyperInfer가 읽는 양은 227.91 MB로 FullLoad(294.93 MB)의 77%다(S-low에서는 42.37 / 42.01 MB).
- Ours: hook 3.4 ms, prefill 44.2 ms. FullLoad: hook 110.0 ms, prefill 145.9 ms.
- DEV 40장(gate용, IMPRESS는 여기서만): HyperInfer / IMPRESS TTFT 0.988 [0.982, 0.993](196.8 / 199.2 ms), 생성 토큰 100% 일치. DEV에서 EM 차이의 CI는 모두 0을 포함한다
  (Ours − FullLoad −0.79 pp [−3.06, +1.76], Ours − HyperInfer +0.40 pp [−1.74, +2.60]).
- FullLoad의 TTFT는 DEV 40장에서 136.6 ms, 본실험에서 146.8 ms다(본실험을 실행 순서대로 40장씩 나눈 구간 평균은 144.2–151.1 ms로 시간에 따른 추세는 없다).
  DEV는 14 arm, 본실험은 4 arm을 번갈아 돈다. 차이의 원인은 재지 않았다. 다른 세 방법은 DEV와 본실험의 차이가 3 ms 이내다.

**실행 중 중단(S-high).** T1 forward의 vision tower eager attention(softmax)이 약 3.7–4.0 GiB의 연속 블록을 요구하는데, 프로세스가 오래 돌면 PyTorch가 잡아 둔
메모리 가운데 6–7 GiB가 조각나 할당에 실패했다(CUDA out of memory; GPU 23.65 GiB, 최대 할당 19.12 GiB, 최대 예약 23.12 GiB). DEV 40장에서 1번, 본실험에서 8번
났고 특정 이미지에서 반복되지는 않았다. 그때 진행 중이던 이미지의 요청은 commit 전이라 버려지고, 새 프로세스가 warm-up 뒤 그 이미지를 처음부터 다시 쟀다
(표의 값은 commit된 이미지의 것만이다). 드라이버는 한 번 실행에서 phase를 3번까지 시작하게 돼 있어 본실험 3번째 중단(11:22 UTC, 67장) 뒤 멈췄고, 원래 있던
환경 변수(`QWEN3_RES_MAX_PHASE_STARTS=40`)만 주고 같은 명령으로 이어서 실행했다. 코드와 실행 조건(allocator 설정 포함)은 바꾸지 않았다.

### gate, 소요 시간

- **gate**(설정마다 4장 → DEV 40장, 14 arm; 2,058 + 15,876요청)는 두 설정 모두 전부 PASS이고 그 뒤에 본실험을 시작했다: (0) 모든 arm이 자기 구성과 그 설정의
  해상도로 실행됨, (1) SSD에서 조립한 KV = 그 store를 만든 T1 forward의 KV(비트 일치, store 3종), (2) Ours: 모든 layer k = ceil(0.25·N), store 행 = FullLoad store의
  같은 토큰 행, 질문 무관, 동기 = 비동기, 두 번 실행 동일, (3) HyperInfer: 유지 100% = 같은 store의 FullLoad loader, prefetch 끔 ≡ IMPRESS, 출력 = 같은 세션의 IMPRESS,
  멈춤 뒤에 시작된 읽기 없음, 두 번 실행 동일, (4) NaN 주입(FullLoad·Ours·HyperInfer), (5) T1 생성 토큰이 네 방법에서 같음, (6) S-low: 파일럿 생성 토큰 = 기존 기록
  (ReComp·FullLoad 59절, HyperInfer·Ours 60절; DEV 4,536요청 중 불일치 0), (7) 기존 테스트에 새 실패 없음(transformers 4.57.6: 1,172개, 5.13.1: 1,190개, 이 작업
  전부터 있던 실패 5개씩).
- **소요 시간과 장치 쓰기.** S-low: gate + DEV 03:33–04:11 UTC, 본실험 1.67시간 / 50.8 GB(DEV 실측 기준 예상 1.7시간 / 47.7 GB), 설정 전체 57.2 GB(실행 전 예상 55 GB).
  S-high: gate + DEV 05:51–09:17 UTC, 본실험 11.56시간 / 310.4 GB(DEV 실측 기준 예상 11.3시간 / 290.7 GB; 중단 8번의 다시 쓴 store와 warm-up store 포함), 설정 전체
  347.0 GB(실행 전 예상 15.8시간 / 326 GB). 체인 전체는 03:31–20:52 UTC, 요청 수는 설정마다 gate 2,058 + DEV 15,876 + 본실험 48,732다. 장치 쓰기는 커널의 장치 전체
  카운터라 다른 프로세스의 쓰기를 포함한다.
- 지시문에 없던 결정(계약 9절): S-high 후보 범위와 동률일 때 작은 P; 한 설정의 gate가 FAIL이어도 다른 설정은 진행하고 기존 테스트가 FAIL이면 둘 다 시작하지 않음;
  gate 0(구성 확인) 추가; gate용 arm도 worker_stream; 반복 실행은 Ours·HyperInfer, NaN 주입은 세 방법; S-low gate 6의 기준은 59절·60절 본실험 기록의 T1–T3 전체;
  gate·DEV에서도 모든 arm의 T1은 픽셀부터; 요청별 GPU 메모리 peak 기록; 새 단위 테스트는 두지 않고 1장 리허설로 확인; LLaVA 참고 값은 62절 `report.json`의 DEV
  worker_stream arm.

기존 코드·결과는 고치지 않았고 새 파일만 더했다. ConvBench와 MT-VQA는 실행하지 않았다.

[보고서](results/qwen3_mtgqa_res_20261210T033151Z/report.md), [실험 계약](docs/qwen3_mtgqa_res_contract.md),
[arms.csv](results/qwen3_mtgqa_res_20261210T033151Z/arms.csv), [paired.csv](results/qwen3_mtgqa_res_20261210T033151Z/paired.csv),
파일럿 보고서 [S-low](results/qwen3_mtgqa_res_slow_20261210T033151Z/pilot_report.md) · [S-high](results/qwen3_mtgqa_res_shigh_20261210T033151Z/pilot_report.md),
[0단계 결과](results/qwen3_res_stage0_20261210T030503Z/stage0.json).
코드: `scripts/283_qwen3_res_stage0.py`, `scripts/284_eval_qwen3_mt_gqa_res.py`, `scripts/285_validate_qwen3_mt_gqa_res.py`,
`scripts/286_report_qwen3_mt_gqa_res.py`, `scripts/run_qwen3_mtgqa_res.sh` (`mmimpress/qwen3/serve_v3.py`, `mmimpress/gpu_copy.py`는 62절의 파일 그대로).

## 65. 최종 구성(`gpu_copy="worker_stream"`, 변환은 전부 GPU): 모든 조합의 최종 표 (2026-12-11 – 12-18)

**51절의 표를 대체한다.** 62절에서 LLaVA의 float16 → bfloat16 변환을 host에서 하던 것이 TTFT에 크게 들어가 있음을 확인해, store 형식(float16)은 그대로 두고 미리 읽은 K·V는 worker가 별도 CUDA stream에서 복사하고 변환은 전부 GPU에서 하는 구성으로 FullLoad·HyperInfer·Ours를 다시 쟀다(HyperInfer 공개 코드 `91df7a2`의 복사 방식과 같다). FullLoad·Ours는 62절의 worker_stream arm, HyperInfer는 62절의 `hyperinfer_async_ws_gpuconv` arm이다. **IMPRESS는 재지 않았고 최종 표에서 뺐다.** ReComp는 SSD를 읽지 않으므로 기존 기록을 쓴다. Ours는 균등 25%다(51절). 측정 보고이며 판정은 두지 않는다.

품질과 TTFT(재사용 턴 T2–T3 평균). MT-GQA는 followup EM(%), ConvBench는 S1–S3 평균 승률(%), MT-VQA는 공식 VQA score다. 품질은 이번 실행의 답으로 계산했다.

| 모델 | 데이터셋 | 지표 | ReComp (기존 기록) | FullLoad | HyperInfer | Ours | 절 |
|---|---|---|---:|---:|---:|---:|---|
| LLaVA-NeXT | MT-GQA | EM (%) | 68.73 (11-24) | 68.46 | 61.09 | **66.46** | 67 |
| | | TTFT (ms) | 529.2 | 459.7 | 577.1 | **118.5** | |
| LLaVA-1.5 | MT-GQA | EM (%) | 65.28 (11-20) | 65.37 | 64.52 | **63.28** | 66 |
| | | TTFT (ms) | 126.1 | 106.7 | 201.1 | **55.6** | |
| LLaVA-NeXT | ConvBench | 승률 (%) | 8.43 (11-22) | 8.09 | 8.03 | **6.99** | 68 |
| | | TTFT (ms) | 608.8 | 481.2 | 613.7 | **168.0** | |
| LLaVA-1.5 | ConvBench | 승률 (%) | 4.51 (11-22 – 11-23) | 3.76 | 4.27 | **4.27** | 68 |
| | | TTFT (ms) | 161.3 | 145.5 | 237.5 | **85.1** | |
| LLaVA-1.5 | MT-VQA 25k | VQA score | 48.61 (11-18 – 11-19) | 48.59 | 48.11 | **47.23** | 69 |
| | | TTFT (ms) | 122.6 | 113.7 | 200.0 | **55.9** | |
| LLaVA-NeXT | MT-VQA 25k | VQA score | 51.83 (12-01 – 12-07) | 51.85 | 48.55 | **50.21** | 70 |
| | | TTFT (ms) | 529.9 | 443.4 | 571.0 | **100.8** | |

FullLoad·HyperInfer·Ours는 조합마다 세 arm을 대화마다 번갈아 한 실행으로 잰 값이다. ReComp 열은 기존 본실험 기록의 같은 이미지·대화·턴 값이라 **날짜가 다른 실행과의 비교다**(괄호는 기록의 실행일). 날짜 간 변동은 각 절의 파일럿에서 ReComp와 기존 방식 arm을 같은 세션에 다시 재서 적었다. 조합별 내용(gate, 짝지은 차이와 비율, HyperInfer 통계, 기존 기록과의 비교)은 표의 절 번호에 있다.

공통 코드: `scripts/final_ws_common.py`(기록 형식, 짝지은 bootstrap), `scripts/run_final_ws_chain.sh`(조합을 차례로 돌리는 분리 실행기; 한 조합의 gate가 FAIL이면 그 조합의 본실험만 건너뛰고 다음 조합으로 간다). 기존 코드·결과는 고치지 않았다(새 파일만 추가).

## 66. LLaVA-1.5 × MT-GQA: 최종 구성(`gpu_copy="worker_stream"`, 변환은 전부 GPU)으로 다시 잰 FullLoad·HyperInfer·Ours (2026-12-11)

62절에서 LLaVA의 float16 → bfloat16 변환을 host에서 하던 것이 TTFT에 크게 들어가 있음을 확인했다. store 형식(float16)은 그대로 두고, 미리 읽은 K·V는 worker가 별도 CUDA stream에서 복사하며 변환은 전부 GPU에서 하는 구성(62절의 arm `fullload_async_ws`, `hyperinfer_async_ws_gpuconv`, `llava15_kv_U25_origorder_packed_async_ws`)으로 FullLoad·HyperInfer·Ours를 다시 쟀다. 세 arm을 대화마다 번갈아 한 실행으로 돌렸다. IMPRESS는 재지 않았고, ReComp는 SSD를 읽지 않으므로 기존 기록을 쓴다. 그 밖의 조건은 이 조합의 최신 본실험과 같다. 측정 보고이며 판정은 두지 않는다.

gate(4장 → DEV 40장, arm 16개)는 모두 PASS였다(일치한 요청 수, 4장 · 파일럿): 생성 토큰 = 기존 본실험 기록(arm 16개, T1–T3) 2,352/2,352 · 18,144/18,144; 읽기 바이트 = 기존 기록(HyperInfer는 선택에 필요한 K·V 바이트와 probe 읽기) 2,205/2,205 · 17,010/17,010; NaN 주입 FullLoad 147/147 · 1,134/1,134, HyperInfer 147/147 · 1,134/1,134, Ours 147/147 · 1,134/1,134; 두 번 실행 동일 FullLoad 147/147 · 1,134/1,134, HyperInfer 147/147 · 1,134/1,134, Ours 147/147 · 1,134/1,134; 기존 테스트 transformers 4.57.6 1,172개 중 새 실패 0, transformers 5.13.1 1,172개 중 새 실패 0.

본실험: 이미지 398개, 대화 4,061개, 요청 36,549건.

| 방법 | 실행일 (UTC) | followup EM (이번 실행) | EM (기존 기록) | TTFT 평균 (ms) | p50 | p95 | 기존 TTFT 평균 (ms) | SSD MB/followup | 읽기 호출 수 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ReComp (기존 기록) | 11-20 | — | 65.28 | — | — | — | 126.1 (p50 134.5, p95 136.7) | 0.0 | 0.0 |
| FullLoad | 12-11 | 65.37 | 65.37 | 106.7 | 106.0 | 112.6 | 116.1 (11-20) | 302.0 | 64.0 |
| HyperInfer | 12-11 | 64.52 | 64.52 | 201.1 | 199.4 | 218.8 | 235.4 (11-25) | 267.6 | 166.7 |
| **Ours** | 12-11 | **63.28** | 63.28 | **55.6** | 54.9 | 62.4 | 73.6 (11-29) | 75.5 | 32.0 |

| 비교 (이미지 단위 bootstrap 95% CI) | EM 차이 (pp) | TTFT 차이 (ms) | TTFT 비율 |
|---|---:|---:|---:|
| Ours − HyperInfer | −1.23 [−1.99, −0.51] | −145.4 [−145.9, −145.0] | Ours/HyperInfer 0.277 [0.276, 0.278] |
| Ours − FullLoad | −2.08 [−2.82, −1.35] | −51.1 [−51.4, −50.8] | Ours/FullLoad 0.521 [0.519, 0.523] |
| Ours − ReComp (ReComp는 기존 기록) | −1.99 [−2.73, −1.29] | −70.4 [−70.8, −70.1] | Ours/ReComp 0.441 [0.440, 0.443] |
| HyperInfer − FullLoad | −0.85 [−1.44, −0.24] | +94.3 [+93.8, +94.9] | HyperInfer/FullLoad 1.884 [1.877, 1.891] |

같은 방법의 기존 기록(같은 이미지·대화·턴)과의 비교:

| 방법 | TTFT 평균: 기존 → 이번 (ms) | 비율 [95% CI] | EM: 기존 → 이번 | 생성 토큰이 다른 요청 (T1–T3) | 그중 점수가 달라진 요청 |
|---|---:|---:|---:|---:|---:|
| FullLoad | 116.1 → 106.7 | 0.919 [0.916, 0.923] | 65.37 → 65.37 | 0 / 12,183 | 0 |
| HyperInfer | 235.4 → 201.1 | 0.854 [0.852, 0.856] | 64.52 → 64.52 | 0 / 12,183 | 0 |
| Ours | 73.6 → 55.6 | 0.755 [0.753, 0.758] | 63.28 → 63.28 | 0 / 12,183 | 0 |

HyperInfer(이번 실행 / 기존 기록): fallback 비율 51.5% / 51.5%, 평균 Jaccard 0.337 / 0.337, prefetch로 채운 비율 17.0% / 19.4%, hook 시간 158.2 / 191.7 ms/followup (이번 실행의 hook 안: 선택 계산 16.7, 빠진 K·V 동기 읽기 87.3, GPU 적재 23.3, GPU 동기화 대기 11.8 ms). hook 시간은 FullLoad 72.3, Ours 20.3 ms다.

실패한 요청·재시작·불일치: commit된 행 가운데 실패한 요청 0건, 본실험 프로세스 시작 1회(재시작 0회, 기록된 중단 0건, 이미지 안에서 이어 돈 횟수 0회, 버린 시도 0개). 기존 기록과 생성 토큰이 다른 요청(T1–T3): FullLoad 0 / 12,183, HyperInfer 0 / 12,183, Ours 0 / 12,183. followup 읽기 바이트가 기존 기록과 다른 요청(HyperInfer는 선택에 필요한 K·V 바이트·probe 읽기): FullLoad 0 / 8,122, HyperInfer 0 / 8,122, Ours 0 / 8,122.

파일럿(DEV 40장, 같은 세션의 참고 arm, followup TTFT 평균 ms; 본실험 구성에는 쓰지 않는다):

| 방법 | 기존 방식 (main_thread, host 변환) | 주 thread 복사 + GPU 변환 | 최종 구성 | 최종 − 기존 방식 [95% CI] | 변환 위치의 몫 | 복사 주체의 몫 |
|---|---:|---:|---:|---:|---:|---:|
| FullLoad | 113.7 | 109.4 | 106.2 | −7.6 [−8.3, −6.9] | −4.4 [−5.1, −3.6] | −3.2 [−4.2, −2.2] |
| HyperInfer | 236.6 | 192.2 | 198.8 | −37.7 [−38.6, −36.8] | −44.4 [−45.2, −43.6] | +6.6 [+5.9, +7.3] |
| Ours | 73.3 | 56.7 | 54.5 | −18.7 [−18.9, −18.5] | −16.5 [−16.8, −16.2] | −2.2 [−2.4, −2.0] |

같은 세션의 ReComp는 followup TTFT 평균 126.2 ms(EM 66.53)이고, 같은 이미지의 기존 ReComp 기록은 126.1 ms다(차이 +0.1 [+0.1, +0.2] ms). 파일럿의 TTFT 비율(기존 방식 → 최종 구성): Ours/FullLoad 0.644 → 0.514; Ours/HyperInfer 0.310 → 0.274; Ours/ReComp 0.580 → 0.432; HyperInfer/FullLoad 2.080 → 1.873.

실행 전 예상은 3.5시간, 장치 쓰기 0.458 TB였다. 본실험 요청 구간 1.93시간, 실행 전체 장치 쓰기 0.471 TB(커널의 장치 전체 카운터).

[보고서](results/final_ws_mtgqa_l15_20261211T060249Z/report.md), [파일럿 보고서](results/final_ws_mtgqa_l15_20261211T060249Z/pilot_report.md), [실험 계약](docs/final_ws_mtgqa_l15_contract.md), [arms.csv](results/final_ws_mtgqa_l15_20261211T060249Z/arms.csv), [paired.csv](results/final_ws_mtgqa_l15_20261211T060249Z/paired.csv). 코드: `scripts/287_eval_final_ws_mtgqa.py`, `scripts/288_validate_final_ws_mtgqa.py`, `scripts/289_report_final_ws_mtgqa.py`, `scripts/final_ws_common.py`, `scripts/run_final_ws_mtgqa.sh`.

## 67. LLaVA-NeXT × MT-GQA: 최종 구성(`gpu_copy="worker_stream"`, 변환은 전부 GPU)으로 다시 잰 FullLoad·HyperInfer·Ours (2026-12-11)

62절에서 LLaVA의 float16 → bfloat16 변환을 host에서 하던 것이 TTFT에 크게 들어가 있음을 확인했다. store 형식(float16)은 그대로 두고, 미리 읽은 K·V는 worker가 별도 CUDA stream에서 복사하며 변환은 전부 GPU에서 하는 구성(62절의 arm `fullload_async_ws`, `hyperinfer_async_ws_gpuconv`, `ours_origorder_kv25_U_packed_async_ws`)으로 FullLoad·HyperInfer·Ours를 다시 쟀다. 세 arm을 대화마다 번갈아 한 실행으로 돌렸다. IMPRESS는 재지 않았고, ReComp는 SSD를 읽지 않으므로 기존 기록을 쓴다. 그 밖의 조건은 이 조합의 최신 본실험과 같다. 측정 보고이며 판정은 두지 않는다.

gate(4장 → DEV 40장, arm 16개)는 모두 PASS였다(일치한 요청 수, 4장 · 파일럿): 생성 토큰 = 기존 본실험 기록(arm 16개, T1–T3) 2,352/2,352 · 18,144/18,144; 읽기 바이트 = 기존 기록(HyperInfer는 선택에 필요한 K·V 바이트와 probe 읽기) 2,205/2,205 · 17,010/17,010; NaN 주입 FullLoad 147/147 · 1,134/1,134, HyperInfer 147/147 · 1,134/1,134, Ours 147/147 · 1,134/1,134; 두 번 실행 동일 FullLoad 147/147 · 1,134/1,134, HyperInfer 147/147 · 1,134/1,134, Ours 147/147 · 1,134/1,134; 기존 테스트 transformers 4.57.6 1,172개 중 새 실패 0, transformers 5.13.1 1,172개 중 새 실패 0.

본실험: 이미지 398개, 대화 4,061개, 요청 36,549건.

| 방법 | 실행일 (UTC) | followup EM (이번 실행) | EM (기존 기록) | TTFT 평균 (ms) | p50 | p95 | 기존 TTFT 평균 (ms) | SSD MB/followup | 읽기 호출 수 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ReComp (기존 기록) | 11-24 | — | 68.73 | — | — | — | 529.2 (p50 532.0, p95 595.3) | 0.0 | 0.0 |
| FullLoad | 12-11 | 68.46 | 68.46 | 459.7 | 453.2 | 602.4 | 478.1 (11-24) | 1,173.9 | 64.0 |
| HyperInfer | 12-11 | 61.09 | 61.09 | 577.1 | 571.4 | 720.5 | 727.6 (11-25) | 1,052.5 | 158.2 |
| **Ours** | 12-11 | **66.46** | 66.46 | **118.5** | 115.9 | 154.3 | 142.9 (11-29) | 308.0 | 33.0 |

| 비교 (이미지 단위 bootstrap 95% CI) | EM 차이 (pp) | TTFT 차이 (ms) | TTFT 비율 |
|---|---:|---:|---:|
| Ours − HyperInfer | +5.37 [+4.40, +6.34] | −458.5 [−465.5, −452.1] | Ours/HyperInfer 0.205 [0.203, 0.208] |
| Ours − FullLoad | −1.99 [−2.71, −1.27] | −341.1 [−348.0, −334.4] | Ours/FullLoad 0.258 [0.255, 0.261] |
| Ours − ReComp (ReComp는 기존 기록) | −2.27 [−2.99, −1.53] | −410.7 [−417.5, −403.9] | Ours/ReComp 0.224 [0.222, 0.226] |
| HyperInfer − FullLoad | −7.36 [−8.40, −6.32] | +117.4 [+113.4, +121.4] | HyperInfer/FullLoad 1.255 [1.245, 1.267] |

같은 방법의 기존 기록(같은 이미지·대화·턴)과의 비교:

| 방법 | TTFT 평균: 기존 → 이번 (ms) | 비율 [95% CI] | EM: 기존 → 이번 | 생성 토큰이 다른 요청 (T1–T3) | 그중 점수가 달라진 요청 |
|---|---:|---:|---:|---:|---:|
| FullLoad | 478.1 → 459.7 | 0.961 [0.952, 0.971] | 68.46 → 68.46 | 0 / 12,183 | 0 |
| HyperInfer | 727.6 → 577.1 | 0.793 [0.787, 0.799] | 61.09 → 61.09 | 0 / 12,183 | 0 |
| Ours | 142.9 → 118.5 | 0.829 [0.823, 0.836] | 66.46 → 66.46 | 0 / 12,183 | 0 |

HyperInfer(이번 실행 / 기존 기록): fallback 비율 53.9% / 53.9%, 평균 Jaccard 0.338 / 0.338, prefetch로 채운 비율 0.6% / 1.6%, hook 시간 526.0 / 672.0 ms/followup (이번 실행의 hook 안: 선택 계산 31.5, 빠진 K·V 동기 읽기 381.9, GPU 적재 74.3, GPU 동기화 대기 12.1 ms). hook 시간은 FullLoad 413.4, Ours 80.6 ms다.

실패한 요청·재시작·불일치: commit된 행 가운데 실패한 요청 0건, 본실험 프로세스 시작 1회(재시작 0회, 기록된 중단 0건, 이미지 안에서 이어 돈 횟수 0회, 버린 시도 0개). 기존 기록과 생성 토큰이 다른 요청(T1–T3): FullLoad 0 / 12,183, HyperInfer 0 / 12,183, Ours 0 / 12,183. followup 읽기 바이트가 기존 기록과 다른 요청(HyperInfer는 선택에 필요한 K·V 바이트·probe 읽기): FullLoad 0 / 8,122, HyperInfer 0 / 8,122, Ours 0 / 8,122.

파일럿(DEV 40장, 같은 세션의 참고 arm, followup TTFT 평균 ms; 본실험 구성에는 쓰지 않는다):

| 방법 | 기존 방식 (main_thread, host 변환) | 주 thread 복사 + GPU 변환 | 최종 구성 | 최종 − 기존 방식 [95% CI] | 변환 위치의 몫 | 복사 주체의 몫 |
|---|---:|---:|---:|---:|---:|---:|
| FullLoad | 481.9 | 451.8 | 430.0 | −51.9 [−54.9, −49.0] | −30.0 [−32.1, −27.9] | −21.8 [−24.5, −19.4] |
| HyperInfer | 728.9 | 546.6 | 556.0 | −172.9 [−180.2, −165.4] | −182.3 [−189.1, −175.0] | +9.4 [+6.3, +12.6] |
| Ours | 146.7 | 103.0 | 104.2 | −42.5 [−45.1, −39.9] | −43.8 [−46.3, −41.1] | +1.3 [+0.1, +2.4] |

같은 세션의 ReComp는 followup TTFT 평균 526.5 ms(EM 69.44)이고, 같은 이미지의 기존 ReComp 기록은 525.3 ms다(차이 +1.3 [+1.0, +1.6] ms). 파일럿의 TTFT 비율(기존 방식 → 최종 구성): Ours/FullLoad 0.304 → 0.242; Ours/HyperInfer 0.201 → 0.187; Ours/ReComp 0.279 → 0.198; HyperInfer/FullLoad 1.513 → 1.293.

실행 전 예상은 10.3시간, 장치 쓰기 1.815 TB였다. 본실험 요청 구간 6.60시간, 실행 전체 장치 쓰기 1.824 TB(커널의 장치 전체 카운터).

[보고서](results/final_ws_mtgqa_next_20261211T060249Z/report.md), [파일럿 보고서](results/final_ws_mtgqa_next_20261211T060249Z/pilot_report.md), [실험 계약](docs/final_ws_mtgqa_next_contract.md), [arms.csv](results/final_ws_mtgqa_next_20261211T060249Z/arms.csv), [paired.csv](results/final_ws_mtgqa_next_20261211T060249Z/paired.csv). 코드: `scripts/287_eval_final_ws_mtgqa.py`, `scripts/288_validate_final_ws_mtgqa.py`, `scripts/289_report_final_ws_mtgqa.py`, `scripts/final_ws_common.py`, `scripts/run_final_ws_mtgqa.sh`.

## 68. ConvBench: 최종 구성(`gpu_copy="worker_stream"`, 변환은 전부 GPU)으로 다시 잰 FullLoad·HyperInfer·Ours (2026-12-11 – 12-12)

두 모델에서 FullLoad·HyperInfer·Ours를 최종 구성(store 형식 float16은 그대로, 미리 읽은 K·V는 worker가 별도 CUDA stream에서 복사, 변환은 전부 GPU; arm은 66–67절과 같다)으로 다시 쟀다. 세 arm을 대화마다 번갈아 한 실행으로 돌렸다(모델당 577대화 × 3턴 × 3 arm). IMPRESS는 재지 않았고, ReComp는 SSD를 읽지 않으므로 기존 기록을 쓴다. 그 밖의 조건은 54절(ConvBench 최신 본실험)과 같다: `max_new_tokens` 1024, 공식 토큰 id, 판정기 Llama-3.1-8B-Instruct, 분모 577. 판정은 이번 실행의 답으로 만든 판정 입력이 기존 판정의 입력과 같으면 기존 판정을 쓰고, 다른 단계만 `docs/convbench_baseline_alignment.md` 설정으로 새로 판정했다. 측정 보고이며 판정은 두지 않는다.

LLaVA-NeXT의 gate(4대화 → 파일럿 40대화, arm 16개)는 모두 PASS였다(일치한 요청 수, 4대화 · 파일럿): 생성 토큰 = 기존 본실험 기록(arm 16개, T1–T3) 192/192 · 1,920/1,920; 읽기 바이트 = 기존 기록(HyperInfer는 선택에 필요한 K·V 바이트와 probe 읽기) 180/180 · 1,800/1,800; NaN 주입 FullLoad 12/12 · 120/120, HyperInfer 12/12 · 120/120, Ours 12/12 · 120/120; 두 번 실행 동일 FullLoad 12/12 · 120/120, HyperInfer 12/12 · 120/120, Ours 12/12 · 120/120; 기존 테스트 transformers 4.57.6 1,172개 중 새 실패 0, transformers 5.13.1 1,172개 중 새 실패 0.

LLaVA-1.5의 gate(4대화 → 파일럿 40대화, arm 16개)는 모두 PASS였다(일치한 요청 수, 4대화 · 파일럿): 생성 토큰 = 기존 본실험 기록(arm 16개, T1–T3) 192/192 · 1,920/1,920; 읽기 바이트 = 기존 기록(HyperInfer는 선택에 필요한 K·V 바이트와 probe 읽기) 180/180 · 1,800/1,800; NaN 주입 FullLoad 12/12 · 120/120, HyperInfer 12/12 · 120/120, Ours 12/12 · 120/120; 두 번 실행 동일 FullLoad 12/12 · 120/120, HyperInfer 12/12 · 120/120, Ours 12/12 · 120/120; 기존 테스트 transformers 4.57.6 1,172개 중 새 실패 0, transformers 5.13.1 1,172개 중 새 실패 0.

| 모델 | 방법 | 실행일 (UTC) | S1 | S2 | S3 | Avg (이번 실행) | Avg (기존 기록) | TTFT 평균 (ms) | p50 | p95 | 기존 TTFT 평균 (ms) | SSD MB/followup | 읽기 호출 수 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LLaVA-NeXT | ReComp (기존 기록) | 11-22 | 9.19 | 8.49 | 7.63 | — | 8.43 | — | — | — | 608.8 (p50 590.0, p95 869.8) | 0.0 | 0.0 |
|  | FullLoad | 12-11 – 12-12 | 8.32 | 9.36 | 6.59 | 8.09 | 8.09 | 481.2 | 474.4 | 642.5 | 547.1 (11-22) | 1,152.7 | 64.0 |
|  | HyperInfer | 12-11 – 12-12 | 7.45 | 10.40 | 6.24 | 8.03 | 8.03 | 613.7 | 607.6 | 784.6 | 741.7 (11-25) | 1,010.5 | 283.0 |
|  | **Ours** | 12-11 – 12-12 | 7.80 | 8.49 | 4.68 | **6.99** | 6.99 | **168.0** | 159.2 | 247.0 | 199.0 (11-30) | 302.3 | 33.0 |
| LLaVA-1.5 | ReComp (기존 기록) | 11-22 – 11-23 | 4.85 | 4.16 | 4.51 | — | 4.51 | — | — | — | 161.3 (p50 147.9, p95 244.0) | 0.0 | 0.0 |
|  | FullLoad | 12-12 | 4.33 | 2.77 | 4.16 | 3.76 | 3.76 | 145.5 | 147.2 | 189.9 | 131.9 (11-22 – 11-23) | 302.0 | 64.0 |
|  | HyperInfer | 12-12 | 3.99 | 4.33 | 4.51 | 4.27 | 4.27 | 237.5 | 238.4 | 279.3 | 250.7 (11-25) | 259.7 | 194.5 |
|  | **Ours** | 12-12 | 3.81 | 4.51 | 4.51 | **4.27** | 4.27 | **85.1** | 85.6 | 107.1 | 89.6 (11-30) | 75.5 | 32.0 |

S1–S3·Avg는 승률(%, 분모 577), TTFT와 읽기량은 재사용 턴(T2–T3) 기준이다. ReComp 행은 기존 기록의 값이다.

| 모델 | 비교 (대화 단위 bootstrap 95% CI) | Avg 차이 (pp) | TTFT 차이 (ms) | TTFT 비율 |
|---|---|---:|---:|---:|
| LLaVA-NeXT | Ours − HyperInfer | −1.04 [−2.25, +0.17] | −445.7 [−453.4, −438.0] | Ours/HyperInfer 0.274 [0.268, 0.280] |
|  | Ours − FullLoad | −1.10 [−2.31, +0.12] | −313.2 [−320.8, −305.4] | Ours/FullLoad 0.349 [0.341, 0.358] |
|  | Ours − ReComp (ReComp는 기존 기록) | −1.44 [−2.72, −0.17] | −440.7 [−450.3, −431.4] | Ours/ReComp 0.276 [0.271, 0.281] |
|  | HyperInfer − FullLoad | −0.06 [−1.33, +1.27] | +132.5 [+128.3, +136.7] | HyperInfer/FullLoad 1.275 [1.265, 1.285] |
| LLaVA-1.5 | Ours − HyperInfer | +0.00 [−0.98, +0.98] | −152.5 [−153.7, −151.3] | Ours/HyperInfer 0.358 [0.352, 0.365] |
|  | Ours − FullLoad | +0.52 [−0.46, +1.50] | −60.4 [−61.7, −59.1] | Ours/FullLoad 0.585 [0.576, 0.594] |
|  | Ours − ReComp (ReComp는 기존 기록) | −0.23 [−1.21, +0.75] | −76.2 [−79.1, −73.5] | Ours/ReComp 0.527 [0.517, 0.538] |
|  | HyperInfer − FullLoad | +0.52 [−0.46, +1.50] | +92.0 [+90.9, +93.2] | HyperInfer/FullLoad 1.633 [1.621, 1.644] |

단계별(S1–S3) 차이는 보고서에 있다. 같은 방법의 기존 기록(같은 대화·턴)과의 비교:

| 모델 | 방법 | TTFT 평균: 기존 → 이번 (ms) | 비율 [95% CI] | Avg: 기존 → 이번 | 생성 토큰이 다른 요청 (T1–T3) | 기존 판정을 쓴 단계 | 새로 판정한 단계 | 그중 승패가 기존과 달라진 단계 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| LLaVA-NeXT | FullLoad | 547.1 → 481.2 | 0.880 [0.870, 0.889] | 8.09 → 8.09 | 0 / 1,731 | 1,731 | 0 | 0 |
|  | HyperInfer | 741.7 → 613.7 | 0.827 [0.823, 0.833] | 8.03 → 8.03 | 0 / 1,731 | 1,731 | 0 | 0 |
|  | Ours | 199.0 → 168.0 | 0.845 [0.837, 0.852] | 6.99 → 6.99 | 0 / 1,731 | 1,731 | 0 | 0 |
| LLaVA-1.5 | FullLoad | 131.9 → 145.5 | 1.103 [1.092, 1.115] | 3.76 → 3.76 | 0 / 1,731 | 1,731 | 0 | 0 |
|  | HyperInfer | 250.7 → 237.5 | 0.948 [0.943, 0.952] | 4.27 → 4.27 | 0 / 1,731 | 1,731 | 0 | 0 |
|  | Ours | 89.6 → 85.1 | 0.949 [0.944, 0.954] | 4.27 → 4.27 | 0 / 1,731 | 1,731 | 0 | 0 |

판정: LLaVA-NeXT: 단계 판정 5,193건 가운데 기존 판정 5,193건, 새 판정 0건, 승자가 정해지지 않은 판정 142건; 새 판정이 없어 판정 모델은 불러오지 않았다. LLaVA-1.5: 단계 판정 5,193건 가운데 기존 판정 5,193건, 새 판정 0건, 승자가 정해지지 않은 판정 148건; 새 판정이 없어 판정 모델은 불러오지 않았다.

HyperInfer(이번 실행 / 기존 기록): LLaVA-NeXT fallback 비율 47.5% / 47.5%, 평균 Jaccard 0.346 / 0.346, prefetch로 채운 비율 9.5% / 12.6%, hook 시간 557.5 / 678.6 ms/followup (이번 실행의 hook 안: 선택 계산 32.2, 빠진 K·V 동기 읽기 351.3, GPU 적재 68.5, GPU 동기화 대기 57.9 ms; FullLoad의 hook 426.6, Ours 123.1 ms). LLaVA-1.5 fallback 비율 42.5% / 42.5%, 평균 Jaccard 0.352 / 0.352, prefetch로 채운 비율 22.6% / 26.4%, hook 시간 189.2 / 201.3 ms/followup (이번 실행의 hook 안: 선택 계산 17.5, 빠진 K·V 동기 읽기 89.1, GPU 적재 21.5, GPU 동기화 대기 21.7 ms; FullLoad의 hook 103.0, Ours 44.3 ms).

실패한 요청·재시작·불일치. LLaVA-NeXT: commit된 행 가운데 실패한 요청 0건, 본실험 프로세스 시작 1회(재시작 0회), 처음부터 다시 돈 대화 시도 0건; 기존 기록과 생성 토큰이 다른 요청(T1–T3) FullLoad 0 / 1,731, HyperInfer 0 / 1,731, Ours 0 / 1,731; followup 읽기 바이트가 기존 기록과 다른 요청(HyperInfer는 선택에 필요한 K·V 바이트·probe 읽기) FullLoad 0 / 1,154, HyperInfer 0 / 1,154, Ours 0 / 1,154; T1 생성 토큰이 세 arm에서 다른 대화 0 / 577. LLaVA-1.5: commit된 행 가운데 실패한 요청 0건, 본실험 프로세스 시작 1회(재시작 0회), 처음부터 다시 돈 대화 시도 0건; 기존 기록과 생성 토큰이 다른 요청(T1–T3) FullLoad 0 / 1,731, HyperInfer 0 / 1,731, Ours 0 / 1,731; followup 읽기 바이트가 기존 기록과 다른 요청(HyperInfer는 선택에 필요한 K·V 바이트·probe 읽기) FullLoad 0 / 1,154, HyperInfer 0 / 1,154, Ours 0 / 1,154; T1 생성 토큰이 세 arm에서 다른 대화 0 / 577.

파일럿(40대화, 같은 세션의 참고 arm, followup TTFT 평균 ms; 본실험 구성에는 쓰지 않는다. 파일럿의 답은 판정하지 않았다):

| 모델 | 방법 | 기존 방식 (main_thread, host 변환) | 주 thread 복사 + GPU 변환 | 최종 구성 | 최종 − 기존 방식 [95% CI] | 변환 위치의 몫 | 복사 주체의 몫 |
|---|---|---:|---:|---:|---:|---:|---:|
| LLaVA-NeXT | FullLoad | 489.1 | 462.7 | 442.6 | −46.4 [−54.3, −37.9] | −26.4 [−34.7, −17.6] | −20.1 [−26.6, −13.6] |
|  | HyperInfer | 746.1 | 580.9 | 584.7 | −161.4 [−173.2, −149.7] | −165.2 [−177.2, −152.8] | +3.8 [−4.8, +11.8] |
|  | Ours | 193.1 | 141.1 | 133.1 | −60.0 [−65.4, −54.8] | −52.0 [−57.8, −45.7] | −8.1 [−14.4, −2.0] |
| LLaVA-1.5 | FullLoad | 134.1 | 128.6 | 122.7 | −11.4 [−16.1, −6.7] | −5.5 [−11.6, +0.4] | −5.9 [−10.4, −1.5] |
|  | HyperInfer | 253.5 | 211.5 | 213.9 | −39.6 [−44.3, −34.9] | −42.0 [−47.1, −37.0] | +2.4 [−2.6, +7.2] |
|  | Ours | 89.8 | 73.9 | 70.0 | −19.8 [−21.9, −17.7] | −15.9 [−18.6, −13.0] | −3.9 [−6.3, −1.6] |

LLaVA-NeXT: 같은 세션의 ReComp는 followup TTFT 평균 598.7 ms, 같은 대화의 기존 ReComp 기록은 598.8 ms(차이 −0.1 [−0.7, +0.7] ms); TTFT 비율(기존 방식 → 최종 구성) Ours/FullLoad 0.395 → 0.301, Ours/HyperInfer 0.259 → 0.228, Ours/ReComp 0.323 → 0.222, HyperInfer/FullLoad 1.526 → 1.321. LLaVA-1.5: 같은 세션의 ReComp는 followup TTFT 평균 168.1 ms, 같은 대화의 기존 ReComp 기록은 168.1 ms(차이 +0.0 [−0.3, +0.4] ms); TTFT 비율(기존 방식 → 최종 구성) Ours/FullLoad 0.669 → 0.570, Ours/HyperInfer 0.354 → 0.327, Ours/ReComp 0.534 → 0.416, HyperInfer/FullLoad 1.890 → 1.743.

LLaVA-NeXT: 실행 전 예상 판정 제외 11.5시간, 장치 쓰기 2.527 TB, 본실험 요청 구간 8.61시간, gate·파일럿·본실험의 장치 쓰기 2.536 TB. LLaVA-1.5: 실행 전 예상 판정 제외 6.8시간, 장치 쓰기 0.671 TB, 본실험 요청 구간 4.81시간, gate·파일럿·본실험의 장치 쓰기 0.675 TB. 실행 전체 장치 쓰기 3.216 TB(커널의 장치 전체 카운터).

[보고서](results/final_ws_convbench_20261211T060249Z/report.md), [실험 계약](docs/final_ws_convbench_contract.md), [arms.csv](results/final_ws_convbench_20261211T060249Z/arms.csv), [paired.csv](results/final_ws_convbench_20261211T060249Z/paired.csv). 코드: `scripts/290_eval_final_ws_convbench.py`(실행), `scripts/291_validate_final_ws_convbench.py`(gate), `scripts/292_final_ws_convbench_judge.py`(판정), `scripts/293_report_final_ws_convbench.py`(보고서), `scripts/final_ws_convbench_common.py`, `scripts/run_final_ws_convbench.sh`(드라이버). 대화별 답(`<model>/<phase>/conversations/`)과 판정(`judge/<model>/judgments/`)을 함께 올렸다.

## 69. LLaVA-1.5 × MT-VQA: 최종 구성(`gpu_copy="worker_stream"`, 변환은 전부 GPU)으로 다시 잰 FullLoad·HyperInfer·Ours (2026-12-12)

62절에서 LLaVA의 float16 → bfloat16 변환을 host에서 하던 것이 TTFT에 크게 들어가 있음을 확인했다. store 형식(float16)은 그대로 두고, 미리 읽은 K·V는 worker가 별도 CUDA stream에서 복사하며 변환은 전부 GPU에서 하는 구성(62절의 arm `fullload_async_ws`, `hyperinfer_async_ws_gpuconv`, `llava15_kv_U25_origorder_packed_async_ws`)으로 FullLoad·HyperInfer·Ours를 다시 쟀다. 세 arm을 대화마다 번갈아 한 실행으로 돌렸다. IMPRESS는 재지 않았고, ReComp는 SSD를 읽지 않으므로 기존 기록을 쓴다. 그 밖의 조건은 이 조합의 최신 본실험과 같다. 측정 보고이며 판정은 두지 않는다.

gate(4장 → 파일럿 40장, arm 16개)는 모두 PASS였다(일치한 요청 수, 4장 · 파일럿): 생성 토큰 = 기존 본실험 기록(arm 16개, T1–T3) 192/192 · 1,920/1,920; 읽기 바이트 = 기존 기록(HyperInfer는 선택에 필요한 K·V 바이트와 probe 읽기) 180/180 · 1,800/1,800; NaN 주입 FullLoad 12/12 · 120/120, HyperInfer 12/12 · 120/120, Ours 12/12 · 120/120; 두 번 실행 동일 FullLoad 12/12 · 120/120, HyperInfer 12/12 · 120/120, Ours 12/12 · 120/120; 기존 테스트 transformers 4.57.6 1,172개 중 새 실패 0, transformers 5.13.1 1,172개 중 새 실패 0.

본실험: 이미지 25,000개, 대화 25,000개, 요청 225,000건.

| 방법 | 실행일 (UTC) | followup VQA score (이번 실행) | VQA score (기존 기록) | TTFT 평균 (ms) | p50 | p95 | 기존 TTFT 평균 (ms) | SSD MB/followup | 읽기 호출 수 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ReComp (기존 기록) | 11-18 – 11-19 | — | 48.61 | — | — | — | 122.6 (p50 133.0, p95 135.9) | 0.0 | 0.0 |
| FullLoad | 12-12 – 12-13 | 48.59 | 48.59 | 113.7 | 111.8 | 128.2 | 118.4 (11-18 – 11-19) | 302.0 | 64.0 |
| HyperInfer | 12-12 – 12-13 | 48.11 | 48.11 | 200.0 | 197.7 | 218.5 | 242.1 (11-30 – 12-01) | 263.4 | 170.5 |
| **Ours** | 12-12 – 12-13 | **47.23** | 47.23 | **55.9** | 54.8 | 64.1 | 74.0 (11-30 – 12-01) | 75.5 | 32.0 |

| 비교 (이미지 단위 bootstrap 95% CI) | VQA score 차이 (pp) | TTFT 차이 (ms) | TTFT 비율 |
|---|---:|---:|---:|
| Ours − HyperInfer | −0.88 [−1.06, −0.70] | −144.1 [−144.2, −144.0] | Ours/HyperInfer 0.279 [0.279, 0.280] |
| Ours − FullLoad | −1.35 [−1.52, −1.18] | −57.8 [−57.9, −57.7] | Ours/FullLoad 0.492 [0.491, 0.492] |
| Ours − ReComp (ReComp는 기존 기록) | −1.37 [−1.54, −1.21] | −66.7 [−66.8, −66.7] | Ours/ReComp 0.456 [0.455, 0.456] |
| HyperInfer − FullLoad | −0.47 [−0.62, −0.33] | +86.3 [+86.2, +86.4] | HyperInfer/FullLoad 1.759 [1.758, 1.761] |

같은 방법의 기존 기록(같은 이미지·대화·턴)과의 비교:

| 방법 | TTFT 평균: 기존 → 이번 (ms) | 비율 [95% CI] | VQA score: 기존 → 이번 | 생성 토큰이 다른 요청 (T1–T3) | 그중 점수가 달라진 요청 |
|---|---:|---:|---:|---:|---:|
| FullLoad | 118.4 → 113.7 | 0.960 [0.959, 0.961] | 48.59 → 48.59 | 0 / 75,000 | 0 |
| HyperInfer | 242.1 → 200.0 | 0.826 [0.825, 0.826] | 48.11 → 48.11 | 0 / 75,000 | 0 |
| Ours | 74.0 → 55.9 | 0.755 [0.755, 0.756] | 47.23 → 47.23 | 0 / 75,000 | 0 |

보조 지표(소문자화한 답의 같은 공식 점수, followup): ReComp 74.93 (기존 기록), FullLoad 74.92, HyperInfer 74.23, Ours 72.95. 차이: Ours − HyperInfer −1.28 [−1.50, −1.07] pp; Ours − FullLoad −1.97 [−2.17, −1.77] pp; Ours − ReComp −1.98 [−2.18, −1.78] pp; HyperInfer − FullLoad −0.69 [−0.86, −0.52] pp.

HyperInfer(이번 실행 / 기존 기록): fallback 비율 48.0% / 48.0%, 평균 Jaccard 0.342 / 0.342, prefetch로 채운 비율 18.0% / 18.6%, hook 시간 156.3 / 197.6 ms/followup (이번 실행의 hook 안: 선택 계산 16.9, 빠진 K·V 동기 읽기 86.0, GPU 적재 22.8, GPU 동기화 대기 11.8 ms). hook 시간은 FullLoad 78.5, Ours 20.2 ms다.

실패한 요청·재시작·불일치: commit된 행 가운데 실패한 요청 0건, 본실험 프로세스 시작 1회(재시작 0회, 기록된 중단 0건, 이미지 안에서 이어 돈 횟수 0회, 버린 시도 0개). 기존 기록과 생성 토큰이 다른 요청(T1–T3): FullLoad 0 / 75,000, HyperInfer 0 / 75,000, Ours 0 / 75,000. followup 읽기 바이트가 기존 기록과 다른 요청(HyperInfer는 선택에 필요한 K·V 바이트·probe 읽기): FullLoad 0 / 50,000, HyperInfer 0 / 50,000, Ours 0 / 50,000.

파일럿(파일럿 40장, 같은 세션의 참고 arm, followup TTFT 평균 ms; 본실험 구성에는 쓰지 않는다):

| 방법 | 기존 방식 (main_thread, host 변환) | 주 thread 복사 + GPU 변환 | 최종 구성 | 최종 − 기존 방식 [95% CI] | 변환 위치의 몫 | 복사 주체의 몫 |
|---|---:|---:|---:|---:|---:|---:|
| FullLoad | 118.7 | 116.1 | 110.4 | −8.3 [−11.1, −5.6] | −2.6 [−6.3, +1.4] | −5.6 [−9.7, −2.5] |
| HyperInfer | 242.2 | 192.9 | 201.1 | −41.1 [−44.9, −37.4] | −49.3 [−53.4, −45.6] | +8.2 [+5.7, +11.0] |
| Ours | 74.5 | 58.1 | 56.6 | −17.9 [−19.1, −16.6] | −16.4 [−17.3, −15.5] | −1.5 [−2.7, −0.3] |

같은 세션의 ReComp는 followup TTFT 평균 122.6 ms(VQA score 47.50)이고, 같은 이미지의 기존 ReComp 기록은 122.7 ms다(차이 −0.1 [−0.4, +0.2] ms). 파일럿의 TTFT 비율(기존 방식 → 최종 구성): Ours/FullLoad 0.628 → 0.513; Ours/HyperInfer 0.308 → 0.282; Ours/ReComp 0.608 → 0.462; HyperInfer/FullLoad 2.040 → 1.821.

실행 전 예상은 31.6시간, 장치 쓰기 25.870 TB였다. 본실험 요청 구간 32.56시간, 실행 전체 장치 쓰기 26.101 TB(커널의 장치 전체 카운터).

[보고서](results/final_ws_mtvqa_l15_20261211T060249Z/report.md), [파일럿 보고서](results/final_ws_mtvqa_l15_20261211T060249Z/pilot_report.md), [실험 계약](docs/final_ws_mtvqa_contract.md), [arms.csv](results/final_ws_mtvqa_l15_20261211T060249Z/arms.csv), [paired.csv](results/final_ws_mtvqa_l15_20261211T060249Z/paired.csv). 코드: `scripts/294_eval_final_ws_mtvqa.py`, `scripts/295_validate_final_ws_mtvqa.py`, `scripts/296_report_final_ws_mtvqa.py`, `scripts/final_ws_common.py`, `scripts/run_final_ws_mtvqa.sh` (표와 검사는 `scripts/288`, `scripts/289`의 함수).

## 70. LLaVA-NeXT × MT-VQA: 최종 구성(`gpu_copy="worker_stream"`, 변환은 전부 GPU)으로 다시 잰 FullLoad·HyperInfer·Ours (2026-12-13)

62절에서 LLaVA의 float16 → bfloat16 변환을 host에서 하던 것이 TTFT에 크게 들어가 있음을 확인했다. store 형식(float16)은 그대로 두고, 미리 읽은 K·V는 worker가 별도 CUDA stream에서 복사하며 변환은 전부 GPU에서 하는 구성(62절의 arm `fullload_async_ws`, `hyperinfer_async_ws_gpuconv`, `ours_origorder_kv25_U_packed_async_ws`)으로 FullLoad·HyperInfer·Ours를 다시 쟀다. 세 arm을 대화마다 번갈아 한 실행으로 돌렸다. IMPRESS는 재지 않았고, ReComp는 SSD를 읽지 않으므로 기존 기록을 쓴다. 그 밖의 조건은 이 조합의 최신 본실험과 같다. 측정 보고이며 판정은 두지 않는다.

gate(4장 → 파일럿 40장, arm 16개)는 모두 PASS였다(일치한 요청 수, 4장 · 파일럿): 생성 토큰 = 기존 본실험 기록(arm 16개, T1–T3) 192/192 · 1,920/1,920; 읽기 바이트 = 기존 기록(HyperInfer는 선택에 필요한 K·V 바이트와 probe 읽기) 180/180 · 1,800/1,800; NaN 주입 FullLoad 12/12 · 120/120, HyperInfer 12/12 · 120/120, Ours 12/12 · 120/120; 두 번 실행 동일 FullLoad 12/12 · 120/120, HyperInfer 12/12 · 120/120, Ours 12/12 · 120/120; 기존 테스트 transformers 4.57.6 1,172개 중 새 실패 0, transformers 5.13.1 1,172개 중 새 실패 0.

본실험: 이미지 25,000개, 대화 25,000개, 요청 225,000건.

| 방법 | 실행일 (UTC) | followup VQA score (이번 실행) | VQA score (기존 기록) | TTFT 평균 (ms) | p50 | p95 | 기존 TTFT 평균 (ms) | SSD MB/followup | 읽기 호출 수 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ReComp (기존 기록) | 12-01 – 12-07 | — | 51.83 | — | — | — | 529.9 (p50 532.5, p95 672.7) | 0.0 | 0.0 |
| FullLoad | 12-13 – 12-18 | 51.85 | 51.85 | 443.4 | 438.8 | 560.6 | 529.4 (12-01 – 12-07) | 1,172.4 | 64.0 |
| HyperInfer | 12-13 – 12-18 | 48.55 | 48.55 | 571.0 | 559.1 | 728.5 | 744.1 (12-01 – 12-07) | 1,043.5 | 162.4 |
| **Ours** | 12-13 – 12-18 | **50.21** | 50.21 | **100.8** | 100.2 | 123.2 | 161.8 (12-01 – 12-07) | 307.8 | 33.0 |

| 비교 (이미지 단위 bootstrap 95% CI) | VQA score 차이 (pp) | TTFT 차이 (ms) | TTFT 비율 |
|---|---:|---:|---:|
| Ours − HyperInfer | +1.66 [+1.43, +1.88] | −470.2 [−471.2, −469.2] | Ours/HyperInfer 0.177 [0.176, 0.177] |
| Ours − FullLoad | −1.64 [−1.82, −1.46] | −342.5 [−343.4, −341.6] | Ours/FullLoad 0.227 [0.227, 0.228] |
| Ours − ReComp (ReComp는 기존 기록) | −1.62 [−1.80, −1.44] | −429.1 [−429.9, −428.3] | Ours/ReComp 0.190 [0.190, 0.190] |
| HyperInfer − FullLoad | −3.30 [−3.52, −3.08] | +127.7 [+127.0, +128.4] | HyperInfer/FullLoad 1.288 [1.286, 1.290] |

같은 방법의 기존 기록(같은 이미지·대화·턴)과의 비교:

| 방법 | TTFT 평균: 기존 → 이번 (ms) | 비율 [95% CI] | VQA score: 기존 → 이번 | 생성 토큰이 다른 요청 (T1–T3) | 그중 점수가 달라진 요청 |
|---|---:|---:|---:|---:|---:|
| FullLoad | 529.4 → 443.4 | 0.837 [0.835, 0.840] | 51.85 → 51.85 | 0 / 75,000 | 0 |
| HyperInfer | 744.1 → 571.0 | 0.767 [0.766, 0.769] | 48.55 → 48.55 | 0 / 75,000 | 0 |
| Ours | 161.8 → 100.8 | 0.623 [0.622, 0.624] | 50.21 → 50.21 | 0 / 75,000 | 0 |

보조 지표(소문자화한 답의 같은 공식 점수, followup): ReComp 79.03 (기존 기록), FullLoad 79.03, HyperInfer 74.42, Ours 76.78. 차이: Ours − HyperInfer +2.36 [+2.11, +2.63] pp; Ours − FullLoad −2.25 [−2.46, −2.04] pp; Ours − ReComp −2.25 [−2.45, −2.04] pp; HyperInfer − FullLoad −4.61 [−4.87, −4.35] pp.

HyperInfer(이번 실행 / 기존 기록): fallback 비율 51.7% / 51.7%, 평균 Jaccard 0.341 / 0.341, prefetch로 채운 비율 1.0% / 1.9%, hook 시간 517.8 / 686.8 ms/followup (이번 실행의 hook 안: 선택 계산 31.7, 빠진 K·V 동기 읽기 358.6, GPU 적재 73.6, GPU 동기화 대기 11.8 ms). hook 시간은 FullLoad 397.0, Ours 62.0 ms다.

실패한 요청·재시작·불일치: commit된 행 가운데 실패한 요청 0건, 본실험 프로세스 시작 1회(재시작 0회, 기록된 중단 0건, 이미지 안에서 이어 돈 횟수 0회, 버린 시도 0개). 기존 기록과 생성 토큰이 다른 요청(T1–T3): FullLoad 0 / 75,000, HyperInfer 0 / 75,000, Ours 0 / 75,000. followup 읽기 바이트가 기존 기록과 다른 요청(HyperInfer는 선택에 필요한 K·V 바이트·probe 읽기): FullLoad 0 / 50,000, HyperInfer 0 / 50,000, Ours 0 / 50,000.

파일럿(파일럿 40장, 같은 세션의 참고 arm, followup TTFT 평균 ms; 본실험 구성에는 쓰지 않는다):

| 방법 | 기존 방식 (main_thread, host 변환) | 주 thread 복사 + GPU 변환 | 최종 구성 | 최종 − 기존 방식 [95% CI] | 변환 위치의 몫 | 복사 주체의 몫 |
|---|---:|---:|---:|---:|---:|---:|
| FullLoad | 471.5 | 442.0 | 419.9 | −51.6 [−60.3, −42.8] | −29.5 [−35.6, −23.3] | −22.1 [−31.0, −12.9] |
| HyperInfer | 715.6 | 527.0 | 526.0 | −189.6 [−203.5, −174.9] | −188.7 [−203.0, −174.0] | −0.9 [−8.7, +5.9] |
| Ours | 142.0 | 94.6 | 95.5 | −46.5 [−48.8, −44.2] | −47.5 [−49.8, −45.1] | +1.0 [−0.3, +2.2] |

같은 세션의 ReComp는 followup TTFT 평균 523.9 ms(VQA score 49.00)이고, 같은 이미지의 기존 ReComp 기록은 527.1 ms다(차이 −3.2 [−3.9, −2.3] ms). 파일럿의 TTFT 비율(기존 방식 → 최종 구성): Ours/FullLoad 0.301 → 0.228; Ours/HyperInfer 0.198 → 0.182; Ours/ReComp 0.271 → 0.182; HyperInfer/FullLoad 1.518 → 1.253.

실행 전 예상은 106.9시간, 장치 쓰기 102.630 TB였다. 본실험 요청 구간 113.19시간, 실행 전체 장치 쓰기 102.919 TB(커널의 장치 전체 카운터).

[보고서](results/final_ws_mtvqa_next_20261211T060249Z/report.md), [파일럿 보고서](results/final_ws_mtvqa_next_20261211T060249Z/pilot_report.md), [실험 계약](docs/final_ws_mtvqa_contract.md), [arms.csv](results/final_ws_mtvqa_next_20261211T060249Z/arms.csv), [paired.csv](results/final_ws_mtvqa_next_20261211T060249Z/paired.csv). 코드: `scripts/294_eval_final_ws_mtvqa.py`, `scripts/295_validate_final_ws_mtvqa.py`, `scripts/296_report_final_ws_mtvqa.py`, `scripts/final_ws_common.py`, `scripts/run_final_ws_mtvqa.sh` (표와 검사는 `scripts/288`, `scripts/289`의 함수).

## 71. Qwen3-VL-8B × MT-GQA 본실험: 1,280 토큰 해상도 설정(S-1280), 최종 구성(`gpu_copy="worker_stream"`) (2026-12-19)

64절의 두 해상도 설정(S-low 평균 283토큰, S-high 평균 1,999토큰) 사이에, 다른 곳에서도 쓰는 예산인 **이미지당 1,280 토큰**(`min_pixels = max_pixels = 1,310,720
= 1,280 × 32 × 32`) 설정을 하나 더 쟀다. 해상도 외의 조건·방법·gate는 64절과 같다: MT-GQA 본실험 398장 / 4,061대화 × 3턴, ReComp·FullLoad·HyperInfer·Ours 네 arm을
한 실행에서 대화마다 번갈아 돌림(48,732요청), 최종 구성 `gpu_copy="worker_stream"`(`mmimpress/qwen3/serve_v3.py`), HyperInfer는 논문 GQA 규칙(KV head 0·1·2),
Ours는 균등 25%(k = ceil(0.25·N))·원래 토큰 순서·layer 순서 비동기 읽기, revision `0c351dd0…`, NF4, eager attention, greedy, 생성 상한 16, seed 1234, 요청 전
page cache drop, T1은 모든 방법이 픽셀부터, T2–T3는 자기 방법의 생성 이력. 측정 보고이며 판정은 두지 않는다. 기존 코드·결과는 고치지 않았다.

**픽셀 값.** 탐색하지 않고 `1280*32*32`를 그대로 썼다. Qwen3-VL 공식 README가 권하는 이미지당 visual token 범위(256–1,280)의 상한이고, VLMEvalKit의
Qwen2-VL-7B·Qwen2.5-VL-7B 기본 설정(`min_pixels=1280*28*28`)과 Qwen2.5-VL의 입력을 1,280 토큰으로 고정해 GQA 등에서 방법들을 비교한 LearnPrunerV2
(arXiv 2610.36986)와 같은 예산이다. MT-GQA 이미지는 모두 그보다 작아(98,500–409,600픽셀) 확대되고, 가로·세로가 32의 배수로 올림되어 토큰 수가 1,280보다 조금
많다(0단계에서 398장을 실제 image processor로 세어 확인).

| 설정 | min_pixels / max_pixels | 이미지당 visual token (398장: 최소 / 중앙 / 평균 / 최대) | 이미지당 Visual KV (평균) |
|---|---:|---:|---:|
| S-low (64절) | 262,144 / 1,048,576 | 260 / 280 / 282.7 / 400 | 41.7 MB |
| **S-1280** (이 절) | 1,310,720 / 1,310,720 | 1,280 / 1,305 / 1,311.1 / 1,350 | 193.3 MB |
| S-high (64절) | 1,992,704 / 1,992,704 | 1,952 / 1,989 / 1,999.3 / 2,035 | 294.8 MB |

### 세 설정 요약 (본실험 398장, followup 8,122요청)

S-low와 S-high 열은 64절 실행(2026-12-10)의 값이고 S-1280 열만 이번 실행이다. **날짜가 다른 실행을 나란히 놓은 것이다**(S-low·S-high는 다시 재지 않았다).

| 항목 | S-low (64절, 12-10) | **S-1280 (12-19)** | S-high (64절, 12-10) |
|---|---:|---:|---:|
| 이미지당 visual token 수 (평균, 최소–최대) | 282.7 (260–400) | 1,311.1 (1,280–1,350) | 1,999.3 (1,952–2,035) |
| 이미지당 Visual KV 크기 (MB) | 41.7 | 193.3 | 294.8 |
| T1 EM (네 방법 공통) | 61.98 | 62.77 | 62.60 |
| ReComp followup EM | 64.00 | 64.85 | 64.52 |
| FullLoad followup EM | 64.01 | 64.82 | 64.59 |
| HyperInfer followup EM | 62.74 | 64.01 | 64.05 |
| Ours followup EM | 59.36 | 61.51 | 62.08 |
| ReComp TTFT 평균 (ms) | 111.6 | 724.9 | 1,462.2 |
| FullLoad TTFT 평균 (ms) | 44.8 | 100.5 | 146.8 |
| HyperInfer TTFT 평균 (ms) | 103.7 | 158.9 | 196.8 |
| Ours TTFT 평균 (ms) | 42.3 | 43.7 | 45.0 |
| TTFT 비율 Ours / FullLoad | 0.944 | 0.435 | 0.307 |
| TTFT 비율 Ours / HyperInfer | 0.408 | 0.275 | 0.229 |
| TTFT 비율 HyperInfer / FullLoad | 2.312 | 1.580 | 1.341 |
| TTFT 비율 Ours / ReComp | 0.379 | 0.060 | 0.031 |
| Ours − FullLoad followup EM (pp) | −4.65 [−5.64, −3.71] | −3.31 [−4.11, −2.52] | −2.51 [−3.26, −1.74] |
| Ours − HyperInfer followup EM (pp) | −3.39 [−4.34, −2.46] | −2.50 [−3.18, −1.81] | −1.97 [−2.65, −1.30] |
| HyperInfer − FullLoad followup EM (pp) | −1.27 [−1.82, −0.70] | −0.81 [−1.34, −0.31] | −0.54 [−1.06, −0.03] |
| Ours가 남기는 토큰 (이미지당 평균) | 70.8 | 328.0 | 500.3 |
| Ours가 읽는 양 (MB/followup) | 10.62 | 48.50 | 73.91 |
| HyperInfer: prefetch로 채운 비율 | 92.1% | 49.6% | 17.7% |
| HyperInfer: hook 시간 (ms/followup) | 55.8 | 114.0 | 155.0 |

- **TTFT 순서는 세 설정 모두 Ours < FullLoad < HyperInfer < ReComp다.** 토큰 수가 S-low의 4.64배인 S-1280에서 followup TTFT는 ReComp 6.50배(111.6 → 724.9 ms),
  FullLoad 2.24배(44.8 → 100.5), HyperInfer 1.53배(103.7 → 158.9), Ours 1.03배(42.3 → 43.7)다. Ours/FullLoad는 0.944 → 0.435 → 0.307, Ours/HyperInfer는
  0.408 → 0.275 → 0.229, HyperInfer/FullLoad는 2.312 → 1.580 → 1.341로, S-1280의 값은 모두 두 설정 사이에 있다.
- **Ours의 followup EM은 S-1280에서도 FullLoad·HyperInfer보다 낮고 CI가 0을 포함하지 않는다**: Ours − FullLoad −3.31 pp [−4.11, −2.52], Ours − HyperInfer
  −2.50 pp [−3.18, −1.81]. 차이의 크기는 S-low(−4.65 / −3.39)와 S-high(−2.51 / −1.97) 사이다.
- **followup EM은 S-low보다 네 방법 모두 높다**: ReComp +0.85, FullLoad +0.81, HyperInfer +1.27, Ours +2.15 pp. S-high와 비교하면 ReComp +0.33, FullLoad +0.23,
  HyperInfer −0.04, Ours −0.57 pp다(설정 간 차이에는 CI를 계산하지 않았고, 날짜가 다른 실행이다).

### S-1280 (min_pixels = max_pixels = 1,310,720)

본실험 2026-12-19 05:10–11:26 UTC, 프로세스 시작 1회(중단 없음).

| 방법 | followup EM | T2 EM | T3 EM | TTFT 평균 (ms) | p50 | p95 | SSD MB/followup | 읽기 호출 수 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ReComp | 64.85 | 65.35 | 64.34 | 724.9 | 723.3 | 742.4 | 0.00 | 0.0 |
| FullLoad | 64.82 | 65.35 | 64.29 | 100.5 | 99.7 | 107.9 | 193.42 | 72.0 |
| HyperInfer | 64.01 | 64.12 | 63.90 | 158.9 | 156.2 | 170.3 | 150.21 | 403.2 |
| **Ours** | 61.51 | 61.27 | 61.76 | **43.7** | 43.0 | 46.7 | 48.50 | 36.0 |

| 비교 (이미지 단위 bootstrap 95% CI) | followup EM 차이 (pp) | TTFT 차이 (ms) | TTFT 비율 |
|---|---:|---:|---:|
| Ours − HyperInfer | −2.50 [−3.18, −1.81] | −115.2 [−115.7, −114.6] | 0.275 [0.274, 0.276] |
| Ours − FullLoad | −3.31 [−4.11, −2.52] | −56.8 [−57.2, −56.5] | 0.435 [0.433, 0.436] |
| Ours − ReComp | −3.34 [−4.13, −2.56] | −681.2 [−682.2, −680.2] | 0.060 [0.060, 0.060] |
| HyperInfer − FullLoad | −0.81 [−1.34, −0.31] | +58.3 [+57.8, +58.9] | 1.580 [1.574, 1.587] |

- T1은 EM 62.77, TTFT 평균 719 ms이고 생성 토큰이 네 방법에서 398 / 398장 모두 같다.
- HyperInfer: fallback 비율 11.8%, 평균 Jaccard 0.388, prefetch로 채운 비율 49.6%, hook 시간 114.0 ms/followup(선택 계산 19.0 ms, 빠진 KV 동기 읽기 41.8 ms,
  GPU 적재 12.2 ms, GPU 동기화 대기 17.6 ms). prefetch로 읽은 양 36.40 MB, 읽고 쓰지 않은 양 0.03 MB, 주 thread가 동기로 읽은 양 76.98 MB, probe 읽기 36.83 MB /
  followup. K·V chunk 읽기 비율 57.4%. HyperInfer가 읽는 양은 150.21 MB로 FullLoad(193.42 MB)의 78%다. 멈춤 뒤에 시작된 읽기 0건 / 작업 284,270건.
- Ours: 읽기 36회 / 48.50 MB, hook 1.9 ms, prefill 42.9 ms. FullLoad: 읽기 72회 / 193.42 MB, hook 63.4 ms, prefill 99.6 ms.
- GPU 메모리 최대 할당 12.48 GiB, 최대 예약 22.29 GiB(RTX 4090 23.65 GiB). S-high에서 있었던 CUDA out of memory 중단은 이 설정에서는 한 번도 없었다.
- DEV 40장(gate용, IMPRESS는 여기서만; 378대화, followup 756요청): followup EM ReComp 66.01 / FullLoad 66.01 / IMPRESS 64.81 / HyperInfer 64.81 / Ours 64.42,
  TTFT 726.6 / 100.5 / 165.2 / 159.1 / 43.5 ms. HyperInfer / IMPRESS TTFT 0.963 [0.956, 0.970], 생성 토큰 100% 일치. DEV에서 EM 차이의 CI는 모두 0을 포함한다
  (Ours − FullLoad −1.59 pp [−3.39, +0.39], Ours − HyperInfer −0.40 pp [−2.47, +1.86]). 네 방법의 TTFT는 DEV와 본실험의 차이가 2 ms 이내다.

### gate, 소요 시간

- **gate**(4장 → DEV 40장, 14 arm; 2,058 + 15,876요청)는 전부 PASS이고 그 뒤에 본실험을 시작했다. 항목은 64절의 (0)–(5)와 (7)이다. (6) 기존 기록과의 토큰 대조는
  이 설정의 기존 기록이 없어 두지 않았다. (7) 기존 테스트: transformers 4.57.6 1,172개 / 5.13.1 1,172개, 새 실패 0건(이 작업 전부터 있던 실패 5 / 6건, 5.13.1에서
  타이밍에 달린 기존 테스트 1건은 62절 규칙대로 기록만).
- **소요 시간과 장치 쓰기.** gate 4장 03:11–03:25 UTC(2.6 GB), DEV 40장 03:25–05:10 UTC(21.1 GB), 본실험 6.27시간 / 199.5 GB(DEV 실측 기준 예상 6.3시간 / 196 GB),
  설정 전체 223.2 GB(실행 전 예상 8.7시간 / 217 GB). 체인 전체는 03:10–11:27 UTC다. 장치 쓰기는 커널의 장치 전체 카운터라 다른 프로세스의 쓰기를 포함한다.
- 지시문에 없던 결정(계약 9절): 픽셀 값은 평균 토큰 수를 1,280에 맞추지 않고 `1280*32*32` 그대로(398장 평균 1,311.1); S-low·S-high는 다시 재지 않고 날짜가 다른
  실행임을 표시; gate 6 없음; 스크립트는 64절 스크립트의 사본에서 설정 부분만 바꾼 것(요청 경로·arm·이미지 lifecycle·행 형식·gate 기준은 그대로); 드라이버 한 번의
  단계 시작 횟수 상한 3 → 12(실제로는 단계마다 1회); 새 단위 테스트 대신 1장 리허설; 기존 테스트의 기준 실패 목록은 `docs/final_ws_baseline_failures.json`
  (12-11 기록, 65–70절이 쓴 것 — 64절이 쓴 12-07 목록은 12-11에 GLM-4.6V 실행 디렉터리를 지우기 전의 것이라 그 디렉터리를 읽는 테스트 하나가 새 실패로 잡힌다).

기존 코드·결과는 고치지 않았고 새 파일만 더했다. ConvBench와 MT-VQA는 실행하지 않았다.

[보고서](results/qwen3_mtgqa_res_20261219T031005Z/report.md), [실험 계약](docs/qwen3_mtgqa_res1280_contract.md),
[arms.csv](results/qwen3_mtgqa_res_20261219T031005Z/arms.csv), [paired.csv](results/qwen3_mtgqa_res_20261219T031005Z/paired.csv),
[파일럿 보고서](results/qwen3_mtgqa_res_s1280_20261219T031005Z/pilot_report.md),
[0단계 결과](results/qwen3_res1280_stage0_20261219T025447Z/stage0.json).
코드: `scripts/297_qwen3_res1280_stage0.py`, `scripts/298_eval_qwen3_mt_gqa_res1280.py`, `scripts/299_validate_qwen3_mt_gqa_res1280.py`,
`scripts/300_report_qwen3_mt_gqa_res1280.py`, `scripts/run_qwen3_mtgqa_res1280.sh` (`mmimpress/qwen3/serve_v3.py`, `mmimpress/gpu_copy.py`는 62절의 파일 그대로).
