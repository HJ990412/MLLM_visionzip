#!/usr/bin/env python3
"""Stage 0 of the Qwen3-VL-8B x MT-GQA run at 1,280 tokens' worth of pixels (S-1280).

S-1280: ``min_pixels = max_pixels = P`` with P = 1,280 x 32 x 32 = 1,310,720 -- the upper end of the range the
Qwen3-VL README recommends (256-1280 tokens) and the fixed budget other papers use for Qwen2.5-VL.  The value
is given, not searched.  Writes ``<out>/stage0.json`` and ``<out>/n_tokens.json``.
This file is scripts/283_qwen3_res_stage0.py with the value fixed instead of chosen by a sweep.

  1  sweep     P = n x 1,024 (n = 1,200 .. 1,360, for the table only): the visual-token count of the 398
               MT-GQA images under the processor's own ``smart_resize`` (arithmetic on the image sizes);
               the chosen P is n = 1,280
  2  verify    the chosen P and the listed candidates through the real image processor, all 398 images
  3  memory    the model (NF4, eager attention in the decoder and in the vision tower) with the chosen P:
               turn 1 from pixels, plain and with each store capture (raster / official KV-head / packed),
               and a turn-3-shaped request from pixels, on the images with the most, the median and the
               fewest visual tokens: peak GPU memory and TTFT

Nothing here writes a store or reads one.  ``mmimpress.qwen3`` is used as it is.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

TOKEN_PIXELS = 32 * 32
FIXED_N = 1280                                   # P = 1,280 x 1,024: given, not searched
TARGET_MEAN = 1280                               # only for the table's distance column
SWEEP = range(1200, 1361)
LISTED = (1216, 1248, 1312, 1344)                # in the table, next to the fixed value and its neighbours
S_LOW = (262144, 1048576)


def quantiles(values):
    a = np.asarray(values)
    return {"min": int(a.min()), "p25": float(np.percentile(a, 25)), "p50": float(np.median(a)), "mean": float(a.mean()),
            "p75": float(np.percentile(a, 75)), "max": int(a.max()), "distinct": int(len(set(a.tolist())))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--skip-memory", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    from transformers import AutoProcessor
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize
    from mmimpress.qwen3 import runner as R

    dialogs = json.loads((ROOT / "data/mt_gqa/dialogues.json").read_text())["dialogues"]
    images, first_dialog = {}, {}
    for d in dialogs:
        images.setdefault(d["image_id"], d["image_path"])
        first_dialog.setdefault(d["image_id"], d)
    ids = list(images)
    sizes = []
    for iid in ids:
        with Image.open(ROOT / images[iid]) as im:
            sizes.append(im.size)                                   # (width, height)

    def tokens(pixels_min, pixels_max):
        out = []
        for w, h in sizes:
            hb, wb = smart_resize(h, w, factor=32, min_pixels=pixels_min, max_pixels=pixels_max)
            out.append(hb * wb // TOKEN_PIXELS)
        return out

    # ------------------------------------------------------------ 1 sweep
    sweep = {n: tokens(n * TOKEN_PIXELS, n * TOKEN_PIXELS) for n in SWEEP}
    means = {n: float(np.mean(v)) for n, v in sweep.items()}
    chosen = FIXED_N
    pixels = chosen * TOKEN_PIXELS
    listed = sorted(set(LISTED) | {chosen - 16, chosen - 4, chosen - 1, chosen, chosen + 1, chosen + 4, chosen + 16})
    listed = [n for n in listed if n in sweep]

    # ----------------------------------------------------------- 2 verify
    def real(pixels_min, pixels_max):
        proc = AutoProcessor.from_pretrained(R.MODEL_ID, revision=R.CHECKPOINT_REVISION, local_files_only=True,
                                             min_pixels=pixels_min, max_pixels=pixels_max)
        ip = proc.image_processor
        out = []
        for iid in ids:
            with Image.open(ROOT / images[iid]) as im:
                g = ip(images=[im.convert("RGB")], return_tensors="pt")["image_grid_thw"][0]
            out.append(int(g.prod()) // int(ip.merge_size) ** 2)
        return out

    row_bytes = 8 * 128 * 2 * 2 * 36                                 # K and V, 8 KV heads x 128, bfloat16, 36 layers
    table = []
    for n in listed:
        q = quantiles(sweep[n])
        table.append({"pixels": n * TOKEN_PIXELS, "pixels_over_1024": n, "N": q,
                      "visual_kv_bytes_mean": q["mean"] * row_bytes, "visual_kv_bytes_max": q["max"] * row_bytes,
                      "abs_mean_minus_target": abs(q["mean"] - TARGET_MEAN), "chosen": n == chosen})
    real_high = real(pixels, pixels)
    real_low = real(*S_LOW)
    low_q, high_q = quantiles(real_low), quantiles(real_high)
    out = {"schema": "qwen3-res1280-stage0-v1", "model_id": R.MODEL_ID, "revision": R.CHECKPOINT_REVISION, "images": len(ids),
           "rule": "S-1280: min_pixels = max_pixels = P = 1,280 x 1,024 (given; the upper end of the Qwen3-VL README's recommended 256-1280 tokens)",
           "resize": "transformers smart_resize(height, width, factor=32, min_pixels=P, max_pixels=P): every MT-GQA image has fewer "
                     "pixels than P, so each side is scaled by sqrt(P / (h w)) and rounded UP to a multiple of 32",
           "image_pixels": quantiles([w * h for w, h in sizes]),
           "sweep": {"range_pixels_over_1024": [SWEEP.start, SWEEP.stop - 1], "mean_by_pixels_over_1024": {str(n): means[n] for n in SWEEP}},
           "candidates": table, "kv_bytes_per_token_all_layers": row_bytes,
           "chosen": {"min_pixels": pixels, "max_pixels": pixels, "pixels_over_1024": chosen,
                      "arithmetic_equals_processor": real_high == sweep[chosen], "N": high_q,
                      "visual_kv_bytes": {"mean": high_q["mean"] * row_bytes, "p50": high_q["p50"] * row_bytes,
                                          "min": high_q["min"] * row_bytes, "max": high_q["max"] * row_bytes},
                      "kept_tokens_ours_mean": float(np.mean([int(np.ceil(0.25 * n)) for n in real_high]))},
           "s_low": {"min_pixels": S_LOW[0], "max_pixels": S_LOW[1], "N": low_q,
                     "arithmetic_equals_processor": real_low == tokens(*S_LOW),
                     "visual_kv_bytes": {"mean": low_q["mean"] * row_bytes, "p50": low_q["p50"] * row_bytes,
                                         "min": low_q["min"] * row_bytes, "max": low_q["max"] * row_bytes}}}
    (args.out / "n_tokens.json").write_text(json.dumps({"image_ids": ids, "sizes_wh": sizes, "s_low": real_low, "s_1280": real_high}))

    # ----------------------------------------------------------- 3 memory
    if not args.skip_memory:
        from mmimpress.qwen3 import serve_v2 as V2
        from mmimpress.qwen3.runner import Qwen3Runner
        order = np.argsort(np.asarray(real_high), kind="stable")
        picks = {"most_tokens": int(order[-1]), "median_tokens": int(order[len(order) // 2]), "fewest_tokens": int(order[0])}
        runner = Qwen3Runner(min_pixels=pixels, max_pixels=pixels).load()
        dev = runner.device
        total = torch.cuda.get_device_properties(dev).total_memory
        after_load = torch.cuda.memory_allocated(dev)
        rows, failed = [], None
        try:
            for label, idx in picks.items():
                iid = ids[idx]
                d = first_dialog[iid]
                path = ROOT / images[iid]
                q1, q2, q3 = (t["question"] for t in d["turns"][:3])
                plans = [("turn1", lambda: (q1, []), None, None), ("turn1", lambda: (q1, []), None, None),
                         ("turn1+raster capture", lambda: (q1, []), "raster", None),
                         ("turn1+official KV-head capture", lambda: (q1, []), "official", V2.KV_HEAD),
                         ("turn1+packed capture", lambda: (q1, []), "packed", None),
                         ("turn3 from pixels (ReComp)", lambda: (q3, [(q1, "yes"), (q2, "no")]), None, None)]
                for name, factory, capture, unit in plans:
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats(dev)
                    if unit is not None:
                        res = V2.pixel_request(runner, path, factory, capture=capture, probe_unit=unit)
                    else:
                        res = runner.pixel_request(path, factory, capture=capture)
                    rows.append({"image": label, "image_id": iid, "N_image": res["N_image"], "request": name,
                                 "input_tokens": res["input_token_count"], "ttft_ms": res["ttft_ms"], "e2e_ms": res["request_e2e_ms"],
                                 "timing_ms": res["timing_ms"], "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(dev)),
                                 "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(dev)), "answer": res["answer"]})
                    del res
        except torch.cuda.OutOfMemoryError as exc:                      # recorded; the run is not started
            failed = repr(exc)[:400]
        peak = max((r["peak_allocated_bytes"] for r in rows), default=None)
        out["memory"] = {"status": "PASS" if failed is None else "FAIL", "error": failed, "gpu": torch.cuda.get_device_name(dev),
                         "gpu_total_bytes": int(total), "allocated_after_load_bytes": int(after_load),
                         "peak_allocated_bytes": peak, "peak_reserved_bytes": max((r["peak_reserved_bytes"] for r in rows), default=None),
                         "attention": {"decoder": "eager", "vision_tower": "eager"}, "fingerprint": runner.fingerprint(),
                         "note": "the first turn1 row of the first image is the process's first request (warm-up)", "requests": rows}
    out["status"] = "PASS" if out.get("memory", {"status": "PASS"})["status"] == "PASS" and out["chosen"]["arithmetic_equals_processor"] else "FAIL"
    path = args.out / "stage0.json"
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({"status": out["status"], "chosen": out["chosen"], "memory_peak": out.get("memory", {}).get("peak_allocated_bytes")}, indent=1))
    print(hashlib.sha256(path.read_bytes()).hexdigest(), path)


if __name__ == "__main__":
    main()
