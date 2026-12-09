#!/usr/bin/env python
"""Static against dynamic identification of important visual tokens: request phases (accuracy / recall only).

Contract: docs/static_vs_dynamic_contract.md.  No SSD store is read or written and no TTFT is measured:
the visual K/V of an image stay in GPU memory and a request sees a token only if its row was copied
into the request's GPU cache (mmimpress/static_dynamic.py).

  280 freeze   --run runs/static_vs_dynamic_<TAG>
  280 phase    --run runs/static_vs_dynamic_<TAG> --model l15|next --phase gate|dev|main [--resume]
  280 estimate --run runs/static_vs_dynamic_<TAG>          (main-phase time from the DEV phase; written before main)

Per image (manifest order of the earlier main runs), per dialogue:
  T1          the pixel request of the main runs (every token), once -- every arm shares it.
              first dialogue: its cache becomes the image's memory prefix; CLIP saliency -> Static-image order;
              prefix rows' attention column sums (every head) -> the prefix share of Dynamic-H.
              every dialogue: suffix rows' attention column sums (every head) -> Static-history.
  T2, T3      prompt with the FullLoad answers in the history (common history):
              FullLoad (every row, no mask) with the attention capture -> Dynamic-Q / Dynamic-H importance,
              then every arm x ratio served with its per-layer selection.
gate and dev phases add: r = 100 % of every arm, Static-image 25 % with its own history, NaN-poisoned sources,
write-everything-and-mask, a second execution of T1 / FullLoad / the 25 % arms, and the direct attention read.
"""
from __future__ import annotations

import argparse
import gc
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import static_dynamic_common as C  # noqa: E402
from mmimpress import static_dynamic as SD  # noqa: E402

SCHEMA = "static-vs-dynamic-v1"
RUN_PREFIX = "static_vs_dynamic_"
CONTRACT = ROOT / "docs/static_vs_dynamic_contract.md"
RATIOS = SD.RATIOS                                   # (50, 25, 10, 5)
BASES = ("dynq", "dynh", "history", "image", "random")
DISPLAY = {"fullload": "FullLoad", "dynq": "Dynamic-Q", "dynh": "Dynamic-H", "history": "Static-history", "image": "Static-image", "random": "Random"}
FULL = "fullload"
MAIN_ARMS = [FULL] + [f"{b}_r{r}" for r in RATIOS for b in BASES]
GATE_EXTRA = ([f"{b}_r100" for b in BASES] + ["image_r25_self"] + [f"{b}_r25_nan" for b in BASES] + ["dynq_r25_all"]
              + ["fullload_repeat"] + [f"{b}_r25_repeat" for b in BASES])
PHASE_ARMS = {"gate": MAIN_ARMS + GATE_EXTRA, "dev": MAIN_ARMS + GATE_EXTRA, "main": list(MAIN_ARMS)}
SOURCES = ("mmimpress/static_dynamic.py", "scripts/static_dynamic_common.py", "scripts/280_eval_static_vs_dynamic.py",
           "scripts/281_validate_static_vs_dynamic.py", "tests/test_static_dynamic.py", "scripts/run_static_vs_dynamic.sh",
           "mmimpress/serve.py", "mmimpress/store.py", "mmimpress/packed_serve.py", "mmimpress/packed_store.py", "mmimpress/piggyback.py",
           "mmimpress/cvpr25.py", "mmimpress/impress_official.py", "mmimpress/mt_gqa_tokens.py", "mmimpress/llava15/serve.py",
           "mmimpress/llava15/store.py", "mmimpress/llava15/runner.py", "scripts/222_eval_mt_gqa_main_v2.py",
           "scripts/206_eval_llava15_mt_gqa_main.py", "scripts/209_eval_llava_next_mtvqa_main.py", "scripts/196_eval_mt_gqa_impress_code.py",
           "scripts/199_eval_llava15_mtvqa_impress_code.py", "scripts/156_eval_layer_budget_hold.py", "scripts/llava15_support.py")
DIRECT_RTOL = 1e-4                                   # direct attention read against the capture (contract, gate f)


def is_rehearsal(run):
    return "_dev_" in Path(run).name


def limit_of(run):
    n = int(os.environ.get("STATIC_DYNAMIC_LIMIT", "0"))
    assert not n or is_rehearsal(run), "STATIC_DYNAMIC_LIMIT is for rehearsal runs (name containing _dev_) only"
    return n


def parse_arm(arm):
    """arm id -> (base, ratio, variant); FullLoad arms: ratio 100, base 'fullload'."""
    if arm in (FULL, "fullload_repeat"):
        return FULL, 100, "repeat" if arm.endswith("_repeat") else ""
    parts = arm.split("_")
    base, ratio = parts[0], int(parts[1][1:])
    assert base in BASES and parts[1][0] == "r"
    return base, ratio, parts[2] if len(parts) > 2 else ""


def expected_requests(dialogs, phase):
    """T1 (+ its repetition in the gate phases) + two follow-up turns of every arm."""
    return dialogs * ((2 if phase != "main" else 1) + 2 * len(PHASE_ARMS[phase]))


# =================================================================== freeze
def phase_plan(manifest, limit=0):
    images = {ph: list(manifest["phase_images"][ph]) for ph in C.PHASES}
    if limit:
        images = {"gate": images["gate"][:limit], "dev": images["dev"][:limit], "main": images["main"][:limit + 1]}
    by_image = {}
    for d in manifest["dialogues"]:
        by_image.setdefault(d["image_id"], []).append(d["dialog_id"])
    return {ph: {"images": images[ph], "dialogues": sum(len(by_image[i]) for i in images[ph])} for ph in C.PHASES}


def freeze(run):
    run = Path(run).resolve()
    assert run.parent == ROOT / "runs" and run.name.startswith(RUN_PREFIX), run
    assert not (run / "config.json").exists(), "already frozen"
    run.mkdir(parents=True, exist_ok=True)
    limit = limit_of(run)
    import transformers
    manifests = {m: json.loads((C.FULL_REF[m] / "manifest.json").read_text()) for m in C.MODELS}
    assert manifests["l15"]["dialogues"] == manifests["next"]["dialogues"], "the two reference runs use different dialogues"
    for ph in C.PHASES:
        assert manifests["l15"]["phase_images"][ph] == manifests["next"]["phase_images"][ph], ph
    plan = phase_plan(manifests["l15"], limit)
    refs = {}
    for m in C.MODELS:
        done = json.loads((C.FULL_REF[m] / "main_execution_complete.json").read_text())
        ours_done = json.loads((C.OURS_REF[m] / "main_execution_complete.json").read_text())
        assert done["status"] == "PASS" and ours_done["status"] == "PASS"
        refs[m] = {"fullload_run": str(C.FULL_REF[m].relative_to(ROOT)), "fullload_method": C.FULL,
                   "fullload_readme_section": C.README_SECTION[m]["full"], "fullload_manifest_sha256": C.sha(C.FULL_REF[m] / "manifest.json"),
                   "ours_run": str(C.OURS_REF[m].relative_to(ROOT)), "ours_method": C.OURS_ARM[m], "ours_readme_section": C.README_SECTION[m]["ours"]}
    shutil.copyfile(CONTRACT, run / "CONTRACT.md")
    config = {"schema": SCHEMA, "run": run.name, "frozen_utc": C.utc(), "rehearsal": is_rehearsal(run), "rehearsal_image_limit": limit,
              "contract_sha256": C.sha(CONTRACT), "source_sha256": {s: C.sha(ROOT / s) for s in SOURCES},
              "models": list(C.MODELS), "model_label": C.LABEL, "ratios_percent": list(RATIOS), "bases": list(BASES), "display": DISPLAY,
              "phase_arms": PHASE_ARMS, "phases": plan, "references": refs, "seed": C.SEED, "direct_rtol": DIRECT_RTOL,
              "expected_requests": {ph: expected_requests(plan[ph]["dialogues"], ph) for ph in C.PHASES},
              "history": "common: the FullLoad answers of this run in every arm's T2 / T3 prompt (image_r25_self: its own answers)",
              "ssd_store": "none (visual K/V in GPU memory)", "ttft": "not measured",
              "environment": {"python": sys.executable, "torch": torch.__version__, "transformers": transformers.__version__,
                              "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}}
    C.atomic_json(run / "config.json", config)
    print(json.dumps({"frozen": str(run), "contract_sha256": config["contract_sha256"], "expected_requests": config["expected_requests"],
                      "phases": {ph: (len(plan[ph]["images"]), plan[ph]["dialogues"]) for ph in C.PHASES}}))


def verify_freeze(run):
    config = json.loads((run / "config.json").read_text())
    assert config["schema"] == SCHEMA and config["run"] == run.name
    assert C.sha(CONTRACT) == config["contract_sha256"] == C.sha(run / "CONTRACT.md"), "the contract changed after the freeze"
    changed = [s for s, h in config["source_sha256"].items() if C.sha(ROOT / s) != h]
    if changed and not (config["rehearsal"] and os.environ.get("STATIC_DYNAMIC_ALLOW_SOURCE_DRIFT") == "1"):
        raise RuntimeError("SOURCE_CHANGED_AFTER_FREEZE: " + ", ".join(changed))
    return config


# ============================================================ direct read
class DirectAttention:
    """An independent read of the model's attention: forward hooks on every decoder layer's attention module
    (its returned weights), summed in float64.  First call per layer = the prefill."""

    def __init__(self, runner, v_start, v_num):
        self.layers = runner.layers
        self.v0, self.p0 = int(v_start), int(v_start) + int(v_num)
        self.prefix, self.suffix, self.handles = {}, {}, []

    def __enter__(self):
        for li, layer in enumerate(self.layers):
            self.handles.append(layer.self_attn.register_forward_hook(self._hook(li)))
        return self

    def __exit__(self, *exc):
        for h in self.handles:
            h.remove()
        self.handles = []

    def _hook(self, li):
        def hook(module, args, output):
            if li in self.suffix:
                return
            w = output[1]
            assert w is not None and w.dim() == 4 and w.shape[0] == 1
            rows, cols = int(w.shape[-2]), int(w.shape[-1])
            v0, p0 = self.v0, self.p0
            if rows == cols:
                self.prefix[li] = w[0, :, :p0, v0:p0].double().sum(dim=(0, 1))
                self.suffix[li] = w[0, :, p0:, v0:p0].double().sum(dim=(0, 1))
            else:
                assert cols == p0 + rows
                self.suffix[li] = w[0, :, :, v0:p0].double().sum(dim=(0, 1))
        return hook

    def stack(self, which):
        d = getattr(self, which)
        return torch.stack([d[li] for li in range(len(self.layers))])


def compare_direct(captured, direct, mem, n_content):
    """Capture (float32 sums) against the direct read (float64 sums of the same weights): per-layer relative gap and set equality."""
    a, b = captured.double(), direct
    gap = ((a - b).abs().amax(dim=1) / b.amax(dim=1).clamp_min(1e-30)).max().item()
    same_sets = True
    for r in RATIOS:
        k = SD.keep_count(n_content, r)
        ra, rb = SD.topk_rows(captured, mem, k), SD.topk_rows(direct.float(), mem, k)
        same_sets &= all(torch.equal(x, y) for x, y in zip(ra, rb))
    return {"max_relative_gap": float(gap), "topk_sets_equal": bool(same_sets)}


# ================================================================ one image
def run_image(be, runner, server, image_id, dialogs, phase, model, refs_full):
    """Every request of one image.  Returns (rows, request records, arrays, checks)."""
    gate_phase = phase != "main"
    arms = PHASE_ARMS[phase]
    dev = runner.model.device
    rows, requests = [], []
    checks = {"t1_tokens_eq_record": 0, "t1_count": 0, "official_ids_ok": 0, "official_ids_checked": 0, "request_ids_ok": 0,
              "followups": 0, "suffix_ids_eq_fullload_record": 0, "geometry_same_for_every_dialogue": True}
    rep = {"t1_tokens": 0, "t1_history_importance": 0, "t1_count": 0, "kv_bits": None, "image_order": None, "prefix_importance": None,
           "followup_importance": 0, "followup_sets": 0, "followups": 0}
    direct = {"t1_suffix": [], "t1_prefix": [], "followup": []}
    untouched = {"requests": 0, "ok": 0}
    mem = order_img = order_rand = prefix_imp = None
    q_masks = {r: [] for r in RATIOS}; h_masks = {r: [] for r in RATIOS}; hist_masks = {r: [] for r in RATIOS}
    q_groups, hist_groups = [], []
    arr = {"recall": [], "mass": [], "dyn_mass": [], "qh_overlap": []}
    image_path = ROOT / dialogs[0]["image_path"]

    def add_row(d, turn, arm, tokens, answer, seconds, **extra):
        q = d["turns"][turn - 1]
        base, ratio, variant = parse_arm(arm) if arm not in ("t1", "t1_repeat") else ("t1", 100, "repeat" if arm.endswith("repeat") else "")
        rows.append(dict({"image_id": image_id, "dialog_id": d["dialog_id"], "turn": turn, "arm": arm, "base": base, "ratio": ratio,
                          "variant": variant, "tokens": [int(t) for t in tokens], "prediction": answer,
                          "score": be.score(answer, q["answers"][0]), "seconds": round(seconds, 4)}, **extra))

    try:
        for di, d in enumerate(dialogs):
            # ------------------------------------------------------------ T1
            prompt, text, _ = be.prompt(d, 1, {})
            t0 = time.perf_counter()
            res, diag = be.pixel(runner, server, image_path, text, keep_cache=di == 0, saliency=di == 0)
            sec = time.perf_counter() - t0
            if di == 0:
                mem = be.memory_prefix(runner, res, diag)
                res.pop("captured_past_key_values")
                order_img = be.image_order(runner, diag["vision"], diag["enc"], diag["v_num"], mem.meta["newline_idx"])
                order_rand = SD.random_order(mem.content.tolist(), C.SEED, image_id)
                prefix_imp = diag["attention"].prefix()
                assert len(order_img) == mem.n_content == len(order_rand)
            else:
                checks["geometry_same_for_every_dialogue"] &= (
                    diag["v_start"] == mem.meta["v_token_start"] and diag["v_num"] == mem.meta["v_token_num"]
                    and diag["enc"]["input_ids"][0][:mem.meta["prefix_len"]].tolist() == mem.prefix_input_ids)
            m = mem.meta
            n, vn, L = mem.n_content, m["v_token_num"], m["num_layers"]
            ks = {r: SD.keep_count(n, r) for r in RATIOS}
            hist_imp = diag["attention"].suffix()
            assert diag["attention"].kind == "pixel" and hist_imp.shape == (L, vn)
            ref1 = refs_full.get((d["dialog_id"], 1))
            checks["t1_count"] += 1
            checks["t1_tokens_eq_record"] += int(ref1 is not None and res["generated_token_ids"] == ref1["generated_token_ids"])
            ids1 = diag["enc"]["input_ids"][0].tolist()
            ok = be.official_ids_ok(runner, prompt, ids1)
            if ok is not None:
                checks["official_ids_checked"] += 1; checks["official_ids_ok"] += int(ok)
            add_row(d, 1, "t1", res["generated_token_ids"], res["answer"], sec, n_suffix=int(diag["attention"].rows))
            t1row = {"dialog_id": d["dialog_id"], "prediction": res["answer"], "logical_request_id": "", "physical_execution_id": ""}
            hist_rows = {r: SD.topk_rows(hist_imp, mem, ks[r]) for r in RATIOS}
            for r in RATIOS:
                hist_masks[r].append(SD.rows_to_mask(hist_rows[r], vn))
            hist_groups.append(d["dialog_id"])
            hist_rows_rep = None
            if gate_phase:      # a second execution of the same pixel request, with the direct attention read attached
                t0 = time.perf_counter()
                with DirectAttention(runner, m["v_token_start"], vn) as da:
                    res2, diag2 = be.pixel(runner, server, image_path, text, keep_cache=di == 0, saliency=di == 0)
                sec2 = time.perf_counter() - t0
                hist2 = diag2["attention"].suffix()
                rep["t1_count"] += 1
                rep["t1_tokens"] += int(res2["generated_token_ids"] == res["generated_token_ids"])
                rep["t1_history_importance"] += int(torch.equal(hist2, hist_imp))
                direct["t1_suffix"].append(compare_direct(hist2, da.stack("suffix"), mem, n))
                direct["t1_prefix"].append(compare_direct(diag2["attention"].prefix(), da.stack("prefix"), mem, n))
                if di == 0:
                    mem2 = be.memory_prefix(runner, res2, diag2)
                    res2.pop("captured_past_key_values")
                    rep["kv_bits"] = bool(all(torch.equal(a, b) for a, b in zip(mem.k + mem.v, mem2.k + mem2.v))
                                          and torch.equal(mem.cache.sys_kv["k"], mem2.cache.sys_kv["k"])
                                          and torch.equal(mem.cache.sys_kv["v"], mem2.cache.sys_kv["v"]))
                    rep["image_order"] = be.image_order(runner, diag2["vision"], diag2["enc"], diag2["v_num"], m["newline_idx"]) == order_img
                    rep["prefix_importance"] = bool(torch.equal(diag2["attention"].prefix(), prefix_imp))
                    mem2.close(); del mem2
                add_row(d, 1, "t1_repeat", res2["generated_token_ids"], res2["answer"], sec2)
                hist_rows_rep = SD.topk_rows(hist2, mem, ks[25])
                del res2, diag2, da
            del res, diag
            gen_full, gen_self = {1: t1row}, {1: t1row}
            # ------------------------------------------------------- T2, T3
            for turn in (2, 3):
                prompt, text, _ = be.prompt(d, turn, gen_full)
                suffix, path_ids = be.suffix_ids(runner, text)
                checks["followups"] += 1
                ok = be.official_ids_ok(runner, prompt, path_ids)
                if ok is not None:
                    checks["official_ids_checked"] += 1; checks["official_ids_ok"] += int(ok)
                if model == "next":
                    TOK = be.TOK
                    checks["request_ids_ok"] += int(TOK.collapse_image(mem.prefix_input_ids + suffix.tolist(), runner.image_token_id)
                                                    == TOK.collapse_image(path_ids, runner.image_token_id))
                ref = refs_full.get((d["dialog_id"], turn))
                checks["suffix_ids_eq_fullload_record"] += int(ref is not None and ref.get("suffix_input_ids") == suffix.tolist())
                # FullLoad: every row, no mask; its attention gives the dynamic importance
                cap = SD.AttentionColumns(m["v_token_start"], vn)
                t0 = time.perf_counter()
                ans, timing, _ = SD.serve(server, mem, suffix, None, capture=cap)
                sec = time.perf_counter() - t0
                assert cap.kind == "stored" and cap.rows == int(suffix.numel())
                q_imp = cap.suffix()
                h_imp = prefix_imp + q_imp
                full_tokens = timing["generated_token_ids"]
                add_row(d, turn, FULL, full_tokens, ans, sec, n_suffix=int(suffix.numel()),
                        prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest())
                gen_full[turn] = dict(t1row, prediction=ans)
                sel = {}
                for r in RATIOS:
                    sel[("dynq", r)] = SD.topk_rows(q_imp, mem, ks[r])
                    sel[("dynh", r)] = SD.topk_rows(h_imp, mem, ks[r])
                    sel[("history", r)] = hist_rows[r]
                    sel[("image", r)] = SD.order_rows(order_img, mem, ks[r])
                    sel[("random", r)] = SD.order_rows(order_rand, mem, ks[r])
                all_rows = [mem.content] * L
                # ---- recall of the static sets against the two dynamic definitions
                rec = np.zeros((len(RATIOS), len(SD.DYNAMIC), len(SD.STATIC), L)); mass = np.zeros_like(rec)
                dmass = np.zeros((len(RATIOS), len(SD.DYNAMIC), L)); qh = np.zeros((len(RATIOS), L))
                for ri, r in enumerate(RATIOS):
                    masks = {b: SD.rows_to_mask(sel[(b, r)], vn) for b in BASES}
                    static = {"history": masks["history"], "image": masks["image"], "random": masks["random"]}
                    for dj, (name, imp) in enumerate((("dynq", q_imp), ("dynh", h_imp))):
                        t = SD.recall_table(static, masks[name], imp, mem.content_mask, ks[r])
                        for sj, s in enumerate(SD.STATIC):
                            rec[ri, dj, sj] = t["recall"][s]; mass[ri, dj, sj] = t["mass"][s]
                        dmass[ri, dj] = t["dynamic_mass"]
                    qh[ri] = ((masks["dynq"] & masks["dynh"]).sum(dim=1).double() / ks[r]).cpu().numpy()
                    q_masks[r].append(masks["dynq"]); h_masks[r].append(masks["dynh"])
                q_groups.append(d["dialog_id"])
                arr["recall"].append(rec); arr["mass"].append(mass); arr["dyn_mass"].append(dmass); arr["qh_overlap"].append(qh)
                requests.append({"dialog_id": d["dialog_id"], "turn": turn, "n_content": n, "n_separators": len(m["newline_idx"]),
                                 "n_suffix": int(suffix.numel()), "k": {str(r): ks[r] for r in RATIOS}})
                # ---- second execution of FullLoad (gate phases), with the direct attention read
                rep_sel = {}
                if gate_phase:
                    cap2 = SD.AttentionColumns(m["v_token_start"], vn)
                    t0 = time.perf_counter()
                    with DirectAttention(runner, m["v_token_start"], vn) as da:
                        ans2, timing2, _ = SD.serve(server, mem, suffix, None, capture=cap2)
                    sec2 = time.perf_counter() - t0
                    q2 = cap2.suffix(); h2 = prefix_imp + q2
                    rep["followups"] += 1
                    rep["followup_importance"] += int(torch.equal(q2, q_imp))
                    direct["followup"].append(compare_direct(q2, da.stack("suffix"), mem, n))
                    rep_sel = {"dynq": SD.topk_rows(q2, mem, ks[25]), "dynh": SD.topk_rows(h2, mem, ks[25]), "history": hist_rows_rep,
                               "image": sel[("image", 25)], "random": sel[("random", 25)]}
                    rep["followup_sets"] += int(all(torch.equal(a, b) for bb in ("dynq", "dynh", "history")
                                                    for a, b in zip(rep_sel[bb], sel[(bb, 25)])))
                    add_row(d, turn, "fullload_repeat", timing2["generated_token_ids"], ans2, sec2)
                    del cap2, da
                # ---- every arm
                for arm in arms:
                    if arm in (FULL, "fullload_repeat"):
                        continue
                    base, ratio, variant = parse_arm(arm)
                    if variant == "self":      # Static-image 25 % with its own answers in the history (gate phases)
                        p2, text2, _ = be.prompt(d, turn, gen_self, "self")
                        suffix2, _ids = be.suffix_ids(runner, text2)
                        t0 = time.perf_counter()
                        a, t, info = SD.serve(server, mem, suffix2, sel[(base, ratio)], check_untouched=True)
                        gen_self[turn] = dict(t1row, prediction=a)
                        add_row(d, turn, arm, t["generated_token_ids"], a, time.perf_counter() - t0, history="self",
                                prompt_equals_common=bool(p2 == prompt))
                        untouched["requests"] += 1; untouched["ok"] += int(info["masked_cache_rows_zero"])
                        continue
                    if ratio == 100:
                        rws = all_rows
                    elif variant == "repeat":
                        rws = rep_sel[base]
                    else:
                        rws = sel[(base, ratio)]
                    t0 = time.perf_counter()
                    a, t, info = SD.serve(server, mem, suffix, rws, poison=variant == "nan", write_all=variant == "all",
                                          check_untouched=gate_phase and variant != "all")
                    add_row(d, turn, arm, t["generated_token_ids"], a, time.perf_counter() - t0)
                    if "masked_cache_rows_zero" in info:
                        untouched["requests"] += 1; untouched["ok"] += int(info["masked_cache_rows_zero"])
                del cap, q_imp, h_imp, sel
        # ---- how much the sets of different requests of this image overlap
        nq = len(q_groups)
        pair = {}
        for name, store, groups in (("dynq", q_masks, q_groups), ("dynh", h_masks, q_groups), ("history", hist_masks, hist_groups)):
            for kind in ("same", "different"):
                pair[f"{name}_{kind}_sum"] = np.zeros((len(RATIOS), L)); pair[f"{name}_{kind}_pairs"] = np.zeros(len(RATIOS), dtype=np.int64)
            for ri, r in enumerate(RATIOS):
                o = SD.pairwise_overlap(torch.stack(store[r]), groups, ks[r])
                for kind in ("same", "different"):
                    pair[f"{name}_{kind}_sum"][ri] = o[kind][0]; pair[f"{name}_{kind}_pairs"][ri] = o[kind][1]
        arrays = {k: np.stack(v).astype(np.float32) for k, v in arr.items()}
        arrays.update(pair)
        geometry = {"v_token_start": m["v_token_start"], "v_token_num": vn, "n_content": n, "n_separators": len(m["newline_idx"]),
                    "num_layers": L, "k": {str(r): ks[r] for r in RATIOS}, "followup_requests": nq, "memory_prefix_bytes": mem.nbytes()}
        return rows, requests, arrays, {"checks": checks, "repeat": rep, "direct": direct, "untouched": untouched, "geometry": geometry}
    finally:
        if mem is not None:
            mem.close()
        del mem
        gc.collect(); torch.cuda.empty_cache()


# ==================================================================== phase
def other_gpu_processes():
    p = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], capture_output=True, text=True)
    return [int(x) for x in p.stdout.split() if x.strip().isdigit() and int(x) != os.getpid()]


def run_phase(run, model, phase, resume):
    run = Path(run).resolve()
    config = verify_freeze(run)
    sub = run / C.MODEL_DIR[model]
    out = sub / phase
    done_file = sub / f"{phase}_complete.json"
    if done_file.exists():
        print(json.dumps({"phase": phase, "model": model, "status": "already complete"})); return 0
    if out.exists() and not resume:
        raise SystemExit(f"{out} exists; continue it with --resume")
    (out / "images").mkdir(parents=True, exist_ok=True)
    others = other_gpu_processes()
    if others:
        raise RuntimeError(f"GPU_IN_USE_BY_OTHER_PROCESS: {others}")
    import llava_next_main_status as STATUS
    be = C.Backend(model)
    manifest = be.manifest()
    plan = config["phases"][phase]
    by_image = {}
    for d in manifest["dialogues"]:
        by_image.setdefault(d["image_id"], []).append(d)
    runner, servers = be.load()
    server = servers["base"]
    started = time.time()
    C.atomic_json(sub / f"{phase}_start_{time.strftime('%Y%m%dT%H%M%S')}.json",
                  {"pid": os.getpid(), "started_utc": C.utc(started), "resume": bool(resume), "torch": torch.__version__,
                   "gpu_allocated_after_load_bytes": torch.cuda.memory_allocated()})
    n_req = n_done_dialogs = 0
    total_dialogs = plan["dialogues"]
    todo = mine_dialogs = 0
    mine_seconds = 0.0
    try:
        for ii, image_id in enumerate(plan["images"]):
            folder = out / "images" / image_id
            dialogs = by_image[image_id]
            if (folder / "COMMITTED.json").exists():
                n_done_dialogs += len(dialogs); n_req += json.loads((folder / "COMMITTED.json").read_text())["requests"]
                continue
            if folder.exists():      # an interrupted image is executed again from its first request
                shutil.rmtree(folder)
            tmp = out / "images" / f".{image_id}.tmp"
            if tmp.exists():
                shutil.rmtree(tmp)
            tmp.mkdir()
            t0 = time.time()
            refs_full = C.recorded_rows(C.FULL_REF[model], image_id, C.FULL)
            rows, requests, arrays, info = run_image(be, runner, server, image_id, dialogs, phase, model, refs_full)
            assert len(rows) == expected_requests(len(dialogs), phase), (len(rows), len(dialogs))
            with gzip.open(tmp / "rows.jsonl.gz", "wt") as f:
                for r in rows:
                    f.write(json.dumps(r, allow_nan=False) + "\n")
            np.savez_compressed(tmp / "metrics.npz", **arrays)
            C.atomic_json(tmp / "image.json", dict(info, image_id=image_id, dialogues=[d["dialog_id"] for d in dialogs], requests_index=requests,
                                                   ratios=list(RATIOS), static=list(SD.STATIC), dynamic=list(SD.DYNAMIC),
                                                   peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated()))
            seconds = time.time() - t0
            C.atomic_json(tmp / "COMMITTED.json", {"status": "COMMITTED", "image_id": image_id, "requests": len(rows), "dialogues": len(dialogs),
                                                   "seconds": seconds, "committed_utc": C.utc(), "pid": os.getpid(),
                                                   "rows_sha256": C.sha(tmp / "rows.jsonl.gz"), "config_sha256": C.sha(run / "config.json")})
            os.replace(tmp, folder)
            n_done_dialogs += len(dialogs); n_req += len(rows); todo += 1
            mine_dialogs += len(dialogs); mine_seconds += time.time() - t0
            rate = mine_seconds / mine_dialogs
            eta = time.time() + rate * (total_dialogs - n_done_dialogs)
            prog = {"model": model, "phase": phase, "images_committed": ii + 1, "images": len(plan["images"]), "dialogues_done": n_done_dialogs,
                    "dialogues": total_dialogs, "requests_done": n_req, "requests_expected": config["expected_requests"][phase],
                    "seconds_per_dialogue_this_process": rate, "eta_utc": C.utc(eta), "current_image": image_id, "pid": os.getpid()}
            C.atomic_json(sub / f"{phase}_progress.json", prog)
            STATUS.update(run.name, **{f"{model}_{phase}": prog})
            print(C.utc(), model, phase, f"{ii + 1}/{len(plan['images'])}", image_id, f"{len(dialogs)} dialogues", f"{seconds:.1f}s",
                  "eta", C.utc(eta), flush=True)
        assert n_req == config["expected_requests"][phase], (n_req, config["expected_requests"][phase])
        C.atomic_json(done_file, {"status": "PASS", "model": model, "phase": phase, "requests": n_req, "images": len(plan["images"]),
                                  "dialogues": total_dialogs, "finished_utc": C.utc(), "images_executed_by_this_process": todo})
    except BaseException:
        C.atomic_json(sub / f"{phase}_failure_{time.strftime('%Y%m%dT%H%M%S')}.json", {"traceback": traceback.format_exc(), "at_utc": C.utc()})
        raise
    finally:
        for s in servers.values():
            s.close()
    return 0


# ================================================================= estimate
def estimate(run):
    """Main-phase time per model from the DEV phase of this run: the T1 requests and the main arms only."""
    run = Path(run).resolve()
    config = verify_freeze(run)
    main_arms = set(MAIN_ARMS) | {"t1"}
    out = {"written_utc": C.utc(), "basis": "DEV phase of this run: seconds of the T1 request and of the main arms, per dialogue, "
                                            "times the 4,061 dialogues of the main phase; the model load is added once", "models": {}}
    for model in config["models"]:
        sub = run / C.MODEL_DIR[model]
        secs, dialogs, wall = 0.0, 0, 0.0
        for image_id in config["phases"]["dev"]["images"]:
            folder = sub / "dev" / "images" / image_id
            commit = json.loads((folder / "COMMITTED.json").read_text())
            wall += commit["seconds"]; dialogs += commit["dialogues"]
            with gzip.open(folder / "rows.jsonl.gz", "rt") as f:
                for line in f:
                    r = json.loads(line)
                    if r["arm"] in main_arms:
                        secs += r["seconds"]
        per_dialog = secs / dialogs
        # what the request timers do not cover (recall arithmetic, row files) -- measured as the DEV wall time minus its request seconds
        with_overhead = per_dialog * 1.10
        n_main = config["phases"]["main"]["dialogues"]
        out["models"][model] = {"dev_dialogues": dialogs, "dev_wall_seconds": wall, "main_arm_seconds_per_dialogue": per_dialog,
                                "main_dialogues": n_main, "expected_main_hours": (with_overhead * n_main + 120) / 3600,
                                "overhead_factor": 1.10}
    out["expected_main_hours_total"] = sum(m["expected_main_hours"] for m in out["models"].values())
    res = ROOT / "results" / run.name
    res.mkdir(parents=True, exist_ok=True)
    C.atomic_json(res / "estimate.json", out)
    C.atomic_json(run / "estimate.json", out)
    print(json.dumps({m: round(v["expected_main_hours"], 2) for m, v in out["models"].items()}))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("freeze", "phase", "estimate"))
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--model", choices=C.MODELS)
    p.add_argument("--phase", choices=C.PHASES)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    if a.stage == "freeze":
        return freeze(a.run)
    if a.stage == "estimate":
        return estimate(a.run)
    assert a.model and a.phase
    return run_phase(a.run, a.model, a.phase, a.resume)


if __name__ == "__main__":
    sys.exit(main() or 0)
