#!/usr/bin/env python3
"""Stage 0 of the Qwen3-VL-8B port: what has to be known before any method code is written.

Uses stock transformers only (no ``mmimpress.qwen3`` code).  Writes ``<out>/stage0.json``.

  1  load      NF4 / eager attention load + greedy generate, checkpoint revision
  2  heads     layers, query heads, KV heads, head dim; which KV head query heads 0,1,2 read
               (model code + a labelled tensor through ``repeat_kv`` + the model's own attention
               weights recomputed from the captured Q and K); bytes per token
  3  pixels    processor default min/max pixels and the visual-token count of the 398 MT-GQA
               images under the default and under the 256-1024-token setting
  4  deepstack what a cache-hit forward (no image tokens in the input) does with DeepStack
  5  mrope     the stored prefix KV re-used at its original logical positions
  6  score     VisionZip importance on the Qwen3-VL ViT (last block, received attention)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"
REVISION = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
SYSTEM_PROMPT = "You are a helpful assistant. Give concise factual answers."
ANSWER_INSTRUCTION = "Answer using a single word or short phrase."
TOKEN_PIXELS = 32 * 32                       # patch 16 x merge 2
MIN_PIXELS, MAX_PIXELS = 256 * TOKEN_PIXELS, 1024 * TOKEN_PIXELS
SEED = 1234


def messages(question, history=()):
    out = [{"role": "system", "content": SYSTEM_PROMPT}]
    first = history[0][0] if history else question
    out.append({"role": "user", "content": [{"type": "image"}, {"type": "text", "text": f"{first}\n{ANSWER_INSTRUCTION}"}]})
    for i, (q, a) in enumerate(history):
        out.append({"role": "assistant", "content": str(a)})
        nxt = history[i + 1][0] if i + 1 < len(history) else question
        out.append({"role": "user", "content": f"{nxt}\n{ANSWER_INSTRUCTION}"})
    return out


def quantiles(values):
    a = np.asarray(values)
    return {"min": int(a.min()), "p5": float(np.percentile(a, 5)), "p25": float(np.percentile(a, 25)), "p50": float(np.median(a)),
            "mean": float(a.mean()), "p75": float(np.percentile(a, 75)), "p95": float(np.percentile(a, 95)), "max": int(a.max()),
            "distinct": int(len(set(a.tolist())))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    import bitsandbytes as bnb
    import transformers
    import transformers.models.qwen3_vl.modeling_qwen3_vl as mq
    from transformers import AutoProcessor, BitsAndBytesConfig, DynamicCache, Qwen3VLForConditionalGeneration

    out = {"model_id": MODEL_ID, "revision": REVISION,
           "environment": {"transformers": transformers.__version__, "torch": torch.__version__, "bitsandbytes": bnb.__version__,
                           "python": sys.version.split()[0], "gpu": torch.cuda.get_device_name(0)}}
    torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)

    # ------------------------------------------------------------ 1 load
    t0 = time.perf_counter()
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
                               bnb_4bit_use_double_quant=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        MODEL_ID, revision=REVISION, local_files_only=True, quantization_config=quant, dtype=torch.bfloat16,
        device_map="cuda:0", attn_implementation="eager").eval()
    load_s = time.perf_counter() - t0
    dev = next(model.parameters()).device
    default_proc = AutoProcessor.from_pretrained(MODEL_ID, revision=REVISION, local_files_only=True)
    proc = AutoProcessor.from_pretrained(MODEL_ID, revision=REVISION, local_files_only=True, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)
    tc, vc = model.config.text_config, model.config.vision_config
    quantized = [n for n, m in model.named_modules() if isinstance(m, bnb.nn.Linear4bit)]

    dialogs = json.loads((ROOT / "data/mt_gqa/dialogues.json").read_text())["dialogues"]
    d0 = dialogs[0]
    image = Image.open(ROOT / d0["image_path"]).convert("RGB")
    q1, q2 = d0["turns"][0]["question"], d0["turns"][1]["question"]

    def encode(question, history=()):
        text = proc.apply_chat_template(messages(question, history), tokenize=False, add_generation_prompt=True)
        return text, proc(text=[text], images=[image], return_tensors="pt")

    text1, enc1 = encode(q1)
    with torch.inference_mode():
        g = model.generate(**{k: v.to(dev) for k, v in enc1.items()}, do_sample=False, max_new_tokens=16,
                           temperature=None, top_p=None, top_k=None)
    answer1 = proc.tokenizer.decode(g[0, enc1["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    model.model.rope_deltas = None
    out["load"] = {"status": "PASS", "load_seconds": load_s, "quantization": "bitsandbytes NF4, double quant, compute bfloat16",
                   "text_attention": tc._attn_implementation, "vision_attention": vc._attn_implementation,
                   "quantized_linear_modules": len(quantized),
                   "quantized_scope": {"vision": sum(".visual." in f".{n}." for n in quantized),
                                       "language_model": sum(".language_model." in f".{n}." for n in quantized)},
                   "all_weights_on_cuda": all(p.device.type == "cuda" for p in model.parameters()),
                   "gpu_allocated_after_load_bytes": torch.cuda.memory_allocated(dev),
                   "generate": {"question": q1, "gold": d0["turns"][0]["answers"], "answer": answer1,
                                "generated_token_ids": g[0, enc1["input_ids"].shape[1]:].tolist(), "prompt": text1},
                   "eos_token_ids": model.generation_config.eos_token_id}

    # ----------------------------------------------------------- 2 heads
    L, Hq, Hkv = tc.num_hidden_layers, tc.num_attention_heads, tc.num_key_value_heads
    hd = getattr(tc, "head_dim", tc.hidden_size // Hq)
    groups = Hq // Hkv
    lab = torch.arange(Hkv, dtype=torch.float32).view(1, Hkv, 1, 1).expand(1, Hkv, 2, 3)
    rep = mq.repeat_kv(lab, groups)
    kv_of_query = [int(rep[0, h, 0, 0]) for h in range(Hq)]
    captured = {}
    orig = mq.eager_attention_forward

    def spy(module, query, key, value, attention_mask, **kw):
        res = orig(module, query, key, value, attention_mask, **kw)
        li = getattr(module, "layer_idx", None)
        if li is not None and li not in captured and query.shape[-2] > 1:
            captured[li] = (query.detach(), key.detach(), None if attention_mask is None else attention_mask.detach(),
                            res[1].detach(), float(kw["scaling"]))
        return res

    mq.eager_attention_forward = spy
    try:
        with torch.inference_mode():
            full1 = model(**{k: v.to(dev) for k, v in enc1.items()}, use_cache=True, return_dict=True)
    finally:
        mq.eager_attention_forward = orig
    model.model.rope_deltas = None
    weight_test = []
    for li in (0, L // 2, L - 1):
        query, key, mask, weights, scaling = captured[li]
        row = {"layer": li, "query_shape": list(query.shape), "key_shape": list(key.shape)}
        for h in (0, 1, 2):
            diffs = {}
            for kvh in (h // groups, (h // groups + 1) % Hkv, h % Hkv if h % Hkv != h // groups else (h // groups + 2) % Hkv):
                logits = torch.matmul(query[0, h].float(), key[0, kvh].float().T) * scaling
                if mask is not None:
                    logits = logits + mask[0, 0, :, :logits.shape[-1]].float()
                # the model: bf16 matmul -> float32 softmax -> bf16; compare against the model's own arithmetic
                ref = torch.matmul(query[0, h], key[0, kvh].T) * scaling
                if mask is not None:
                    ref = ref + mask[0, 0, :, :ref.shape[-1]]
                ref = torch.softmax(ref, dim=-1, dtype=torch.float32).to(query.dtype)
                diffs[str(kvh)] = {"max_abs_diff": float((ref.float() - weights[0, h].float()).abs().max()),
                                   "bit_equal": bool(torch.equal(ref, weights[0, h]))}
            row[f"query_head_{h}"] = diffs
        weight_test.append(row)
    row_bytes = Hkv * hd * 2
    out["heads"] = {"decoder_layers": L, "query_heads": Hq, "kv_heads": Hkv, "head_dim": hd, "query_heads_per_kv_head": groups,
                    "q_norm_k_norm": "RMSNorm on every head's q and k (head dim) before RoPE",
                    "model_code": "eager_attention_forward: key_states = repeat_kv(key, module.num_key_value_groups); "
                                  "repeat_kv expands (b, kv, s, d) -> (b, kv, n_rep, s, d) -> reshape(b, kv * n_rep, s, d): "
                                  "query head h reads KV head h // n_rep",
                    "kv_head_of_query_head": kv_of_query, "kv_head_of_probe_heads_0_1_2": kv_of_query[:3],
                    "labelled_tensor_test": "PASS" if kv_of_query == [h // groups for h in range(Hq)] else "FAIL",
                    "model_attention_weights_test": weight_test,
                    "bytes_per_token_layer_k_or_v": row_bytes, "bytes_per_token_layer_kv": 2 * row_bytes,
                    "bytes_per_token_all_layers_kv": 2 * row_bytes * L,
                    "probe_key_copy_bytes_per_token_layer": hd * 2,
                    "reference_llava_bytes_per_token_all_layers_kv": 2 * 32 * 128 * 2 * 32}

    # ---------------------------------------------------------- 3 pixels
    ip_default, ip = default_proc.image_processor, proc.image_processor
    merge, patch = ip.merge_size, ip.patch_size
    images = {}
    for d in dialogs:
        images.setdefault(d["image_id"], d["image_path"])
    n_default, n_set, sizes = [], [], []
    for iid, rel in images.items():
        with Image.open(ROOT / rel) as im:
            im = im.convert("RGB")
            sizes.append(im.size)
            a = ip_default(images=[im], return_tensors="pt")["image_grid_thw"][0]
            b = ip(images=[im], return_tensors="pt")["image_grid_thw"][0]
        n_default.append(int(a.prod()) // merge ** 2)
        n_set.append(int(b.prod()) // merge ** 2)
    out["pixels"] = {"images": len(images), "patch_size": patch, "merge_size": merge, "pixels_per_token": (patch * merge) ** 2,
                     "processor_default": {"size": dict(ip_default.size), "min_pixels": int(ip_default.size["shortest_edge"]),
                                           "max_pixels": int(ip_default.size["longest_edge"]),
                                           "min_tokens": int(ip_default.size["shortest_edge"]) // (patch * merge) ** 2,
                                           "max_tokens": int(ip_default.size["longest_edge"]) // (patch * merge) ** 2,
                                           "N": quantiles(n_default)},
                     "run_setting": {"min_pixels": MIN_PIXELS, "max_pixels": MAX_PIXELS, "min_tokens": 256, "max_tokens": 1024,
                                     "size": dict(ip.size), "N": quantiles(n_set)},
                     "image_width": quantiles([s[0] for s in sizes]), "image_height": quantiles([s[1] for s in sizes]),
                     "N_default_equals_N_run_setting_images": int(sum(a == b for a, b in zip(n_default, n_set))),
                     "qwen25_port_reference": {"min_pixels": 256 * 28 * 28, "max_pixels": 1024 * 28 * 28, "pixels_per_token": 28 * 28}}
    (args.out / "n_tokens.json").write_text(json.dumps({"image_ids": list(images), "default": n_default, "run_setting": n_set}))

    # -------------------------------------------- 4 deepstack / 5 mrope
    ids1 = enc1["input_ids"]
    img_pos = (ids1[0] == model.config.image_token_id).nonzero(as_tuple=True)[0]
    v0, n_vis = int(img_pos[0]), int(img_pos.numel())
    prefix_len = v0 + n_vis + 1
    assert int(ids1[0, prefix_len - 1]) == model.config.vision_end_token_id and int(ids1[0, v0 - 1]) == model.config.vision_start_token_id
    deep_calls = []
    orig_deep = model.model.language_model._deepstack_process

    def deep_spy(hidden, mask, embeds):
        deep_calls.append({"visual_positions": int(mask.sum()), "embeds": list(embeds.shape),
                           "mask_is_image_span": bool(torch.equal(mask[0].nonzero(as_tuple=True)[0].cpu(), img_pos))})
        return orig_deep(hidden, mask, embeds)

    model.model.language_model._deepstack_process = deep_spy
    history = ((q1, answer1),)
    text2, enc2 = encode(q2, history)
    ids2 = enc2["input_ids"]
    with torch.inference_mode():
        pos1, _ = model.model.get_rope_index(ids1, enc1["image_grid_thw"], attention_mask=torch.ones_like(ids1))
        pos2, _ = model.model.get_rope_index(ids2, enc2["image_grid_thw"], attention_mask=torch.ones_like(ids2))
        deep_calls.clear()
        full2 = model(**{k: v.to(dev) for k, v in enc2.items()}, use_cache=True, return_dict=True)
        calls_full = list(deep_calls)
        model.model.rope_deltas = None
        kv1 = [(l.keys[:, :, :prefix_len].clone(), l.values[:, :, :prefix_len].clone()) for l in full1.past_key_values.layers]
        kv2 = [(l.keys[:, :, :prefix_len], l.values[:, :, :prefix_len]) for l in full2.past_key_values.layers]
        prefix_bits = [bool(torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])) for a, b in zip(kv1, kv2)]
        prefix_diff = max(float((a[0].float() - b[0].float()).abs().max()) for a, b in zip(kv1, kv2))
        # cache hit: turn-1 prefix KV + the turn-2 suffix, no pixels, original logical positions
        suffix = ids2[:, prefix_len:].to(dev)
        n_suf = suffix.shape[1]

        def hit(layers, mask_len=None):
            cache = DynamicCache(config=model.config)
            for li, (k, v) in enumerate(layers):
                cache.update(k.clone(), v.clone(), li)
            plen = layers[0][0].shape[2]
            deep_calls.clear()
            o = model(input_ids=suffix, attention_mask=torch.ones((1, plen + n_suf), dtype=torch.long, device=dev),
                      position_ids=pos2[:, :, prefix_len:].to(dev),
                      cache_position=torch.arange(plen, plen + n_suf, device=dev),
                      past_key_values=cache, use_cache=True, return_dict=True)
            model.model.rope_deltas = None
            return o, list(deep_calls)

        o_hit, calls_hit = hit(kv1)
        # the same rows in another physical order (keys are post-RoPE): visual rows reversed
        perm = torch.cat([torch.arange(v0), torch.arange(v0 + n_vis - 1, v0 - 1, -1), torch.tensor([prefix_len - 1])]).to(dev)
        o_perm, _ = hit([(k[:, :, perm], v[:, :, perm]) for k, v in kv1])
        # wrong positions on purpose: sequential cache positions instead of the logical MRoPE positions
        cache = DynamicCache(config=model.config)
        for li, (k, v) in enumerate(kv1):
            cache.update(k.clone(), v.clone(), li)
        o_seq = model(input_ids=suffix, attention_mask=torch.ones((1, prefix_len + n_suf), dtype=torch.long, device=dev),
                      position_ids=torch.arange(prefix_len, prefix_len + n_suf, device=dev).view(1, 1, -1).expand(3, 1, -1),
                      cache_position=torch.arange(prefix_len, prefix_len + n_suf, device=dev),
                      past_key_values=cache, use_cache=True, return_dict=True)
        model.model.rope_deltas = None
    model.model.language_model._deepstack_process = orig_deep
    lf, lh, lp, ls = (x.logits[0, -1].float() for x in (full2, o_hit, o_perm, o_seq))
    out["deepstack"] = {
        "config_deepstack_visual_indexes": list(vc.deepstack_visual_indexes),
        "code": ["Qwen3VLModel.forward builds visual_pos_masks / deepstack_visual_embeds only when pixel_values (or videos) are given; "
                 "otherwise both stay None",
                 "Qwen3VLTextModel.forward adds deepstack_visual_embeds[l] to the hidden states at visual_pos_masks after decoder layers "
                 "l = 0..len-1 only when deepstack_visual_embeds is not None",
                 "a cache-hit forward passes input_ids of the suffix only (no image token, no pixel_values): no DeepStack term is added, "
                 "and none is owed -- DeepStack changes hidden states at image positions only, i.e. rows whose K/V are in the store"],
        "full_forward_deepstack_calls": calls_full, "cache_hit_forward_deepstack_calls": calls_hit,
        "deepstack_changes_stored_layers": "hidden states entering decoder layers 1..3 at the image positions -> K/V of layers >= 1",
        "prefix_kv_turn1_vs_turn2_forward": {"layers_bit_equal": int(sum(prefix_bits)), "layers": L, "max_abs_diff": prefix_diff},
        "cache_hit_vs_full_forward": {"first_token_full": int(lf.argmax()), "first_token_hit": int(lh.argmax()),
                                      "same_first_token": bool(lf.argmax() == lh.argmax()),
                                      "max_abs_logit_diff": float((lf - lh).abs().max()),
                                      "suffix_tokens": n_suf, "prefix_len": prefix_len}}
    grid = enc1["image_grid_thw"][0].tolist()
    gh, gw = grid[1] // merge, grid[2] // merge
    vis_pos = pos1[:, 0, v0:v0 + n_vis]
    out["mrope"] = {
        "rope": dict(tc.rope_scaling), "image_grid_thw": grid, "llm_grid_hw": [gh, gw], "visual_start": v0, "visual_tokens": n_vis,
        "prefix_len": prefix_len,
        "text_before_image_positions_are_sequential": bool(torch.equal(pos1[:, 0, :v0], torch.arange(v0).expand(3, -1))),
        "image_positions": {"t_constant": bool((vis_pos[0] == v0).all()),
                            "h": bool(torch.equal(vis_pos[1], v0 + torch.arange(gh).repeat_interleave(gw))),
                            "w": bool(torch.equal(vis_pos[2], v0 + torch.arange(gw).repeat(gh)))},
        "first_position_after_image": pos1[:, 0, v0 + n_vis].tolist(), "expected_first_position_after_image": v0 + max(gh, gw),
        "prefix_positions_turn1_equal_turn2": bool(torch.equal(pos1[:, :, :prefix_len], pos2[:, :, :prefix_len])),
        "suffix_positions_are_text_1d": bool((pos2[0, 0, prefix_len:] == pos2[1, 0, prefix_len:]).all()
                                             and (pos2[0, 0, prefix_len:] == pos2[2, 0, prefix_len:]).all()),
        "method": "keys are stored after RoPE (the cache holds post-rotation keys); a request passes the suffix with the "
                  "position_ids of get_rope_index(full prompt)[prefix_len:] -- the Qwen2.5-VL path of mmimpress/qwen25/runner.py",
        "stored_rows_in_another_order": {"same_first_token": bool(lh.argmax() == lp.argmax()),
                                         "max_abs_logit_diff_vs_original_order": float((lh - lp).abs().max())},
        "negative_control_sequential_positions": {"same_first_token": bool(lf.argmax() == ls.argmax()),
                                                  "max_abs_logit_diff_vs_full": float((lf - ls).abs().max())}}

    # ------------------------------------------------------------ 6 score
    last = len(model.visual.blocks) - 1
    vcap = {}

    def vspy(module, query, key, value, attention_mask, **kw):
        res = orig(module, query, key, value, attention_mask, **kw)
        if module is model.visual.blocks[last].attn:
            vcap["weights"] = res[1].detach()
        return res

    mq.eager_attention_forward = vspy
    try:
        with torch.inference_mode():
            feats, deep = model.visual(enc1["pixel_values"].to(dev, model.visual.dtype), grid_thw=enc1["image_grid_thw"].to(dev))
    finally:
        mq.eager_attention_forward = orig
    w = vcap["weights"]                                   # (1, heads, P, P)
    patch_scores = w[0].float().mean(dim=0).sum(dim=0)     # received attention, head mean
    scores = patch_scores.view(-1, merge ** 2).mean(dim=1)
    k_keep = math.ceil(0.25 * n_vis)
    out["score"] = {
        "visionzip_official_repo": "https://github.com/JIA-Lab-research/VisionZip",
        "visionzip_official_latest_commit": "8f86b55c6f000eb033e6912538af2dd7dcb30502 (2025-07-21)",
        "visionzip_official_qwen3_code": False,
        "visionzip_official_qwen_dirs": ["Qwen2_5_VL"],
        "definition": "the definition of mmimpress/qwen25/vision.py (VisionZip Qwen2_5_VL): last ViT block, post-softmax attention, "
                      "head mean, sum over query rows (received attention), mean inside each 2x2 merger group",
        "vision_blocks": len(model.visual.blocks), "vision_heads": vc.num_heads, "last_block": last,
        "window_attention": "none: every Qwen3-VL ViT block attends over the whole image (cu_seqlens = one span per image); "
                            "patches arrive in merger-group order, so no window index has to be undone",
        "last_block_attention_shape": list(w.shape), "patches": int(w.shape[-1]), "merger_outputs": int(feats.shape[0]),
        "scores": int(scores.numel()), "scores_equal_visual_tokens": bool(scores.numel() == n_vis),
        "scores_finite": bool(torch.isfinite(scores).all()), "score_sum": float(scores.sum()),
        "expected_score_sum": float(w.shape[-1] / merge ** 2), "k_keep_25pct": k_keep,
        "deepstack_feature_levels": len(deep)}
    out["status"] = "PASS" if (out["load"]["status"] == "PASS" and out["heads"]["labelled_tensor_test"] == "PASS"
                               and out["deepstack"]["cache_hit_vs_full_forward"]["same_first_token"]
                               and not calls_hit and len(calls_full) == len(vc.deepstack_visual_indexes)
                               and out["mrope"]["prefix_positions_turn1_equal_turn2"] and out["score"]["scores_equal_visual_tokens"]) else "CHECK"
    out["peak_gpu_allocated_bytes"] = torch.cuda.max_memory_allocated(dev)
    path = args.out / "stage0.json"
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({k: out[k] for k in ("status", "peak_gpu_allocated_bytes")}))
    print(hashlib.sha256(path.read_bytes()).hexdigest(), path)


if __name__ == "__main__":
    main()
