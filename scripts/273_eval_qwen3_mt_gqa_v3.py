#!/usr/bin/env python3
"""Qwen3-VL-8B x MT-GQA, third measurement: the second one (README 60, scripts/270) with the Ours
hook's host -> GPU copy made the blocking call that LLaVA's Ours and every FullLoad use
(docs/qwen3_mtgqa_v3_contract.md).  Nothing else differs from scripts/270_eval_qwen3_mt_gqa_v2.py.

  freeze --run runs/qwen3_mtgqa_v3_<UTC>
  phase  --run <run> --phase gate|dev|main [--resume]

Everything that is not named here is the first run's (README 59, scripts/267_eval_qwen3_mt_gqa.py,
whose functions are used as they are): model, revision, preprocessing, prompts, greedy decoding,
the lifecycle of an image (turn 1 of every arm from pixels, the first arm of a store kind captures
and writes that store, page cache dropped before every stored request, one fsync'ed journal line
before and after every request, image-atomic commit, stores deleted after the commit), scoring.

Arms
  main        hyperinfer (probe_unit="kv_head"), ours (readahead="layer_stream", gpu_copy="blocking")
  pilot only  hyperinfer_query_head (README 59's HyperInfer), impress (kv_head), ours_once
              (README 59's Ours), fullload (same-session reference for the date-to-date drift)
  gate only   hyperinfer_off / _nan / _repeat / _keep100, fullload_on_impress_store, ours_sync,
              ours_repeat, ours_nan
ReComp and FullLoad are not measured again in the main phase; the report pairs the two new arms
with the first run's records of the same image, dialogue and turn.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.util
import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch  # noqa: E402


def load_script(name, filename):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


E = load_script("_qwen3_eval", "267_eval_qwen3_mt_gqa.py")
STATUS = E.STATUS

SCHEMA = "qwen3-mtgqa-v3"
RUN_PREFIX = "qwen3_mtgqa_v3_"
CONTRACT = ROOT / "docs/qwen3_mtgqa_v3_contract.md"
REF_RUN = ROOT / "runs/qwen3_mtgqa_20261207T114138Z"            # README 59: ReComp / FullLoad rows, turn-1 tokens, packed stores
REF2_RUN = ROOT / "runs/qwen3_mtgqa_v2_20261207T155319Z"       # README 60: reference rows of the report (HyperInfer, Ours with the non-blocking copy)
DRIVER = "scripts/run_qwen3_mtgqa_v3.sh"
PHASES = E.PHASES

HYPER, OURS = "hyperinfer", "ours"
HYPER_QH, IMPRESS, OURS_ONCE, FULL = "hyperinfer_query_head", "impress", "ours_once", "fullload"
HYPER_OFF, HYPER_NAN, HYPER_REPEAT, HYPER_KEEP100 = "hyperinfer_off", "hyperinfer_nan", "hyperinfer_repeat", "hyperinfer_keep100"
FULL_OFFICIAL, OURS_SYNC, OURS_REPEAT, OURS_NAN = "fullload_on_impress_store", "ours_sync", "ours_repeat", "ours_nan"
MAIN_METHODS = [HYPER, OURS]
PILOT_ONLY = [HYPER_QH, IMPRESS, OURS_ONCE, FULL]
GATE_ONLY = [HYPER_OFF, HYPER_NAN, HYPER_REPEAT, HYPER_KEEP100, FULL_OFFICIAL, OURS_SYNC, OURS_REPEAT, OURS_NAN]
PHASE_METHODS = {"gate": MAIN_METHODS + PILOT_ONLY + GATE_ONLY, "dev": MAIN_METHODS + PILOT_ONLY + GATE_ONLY, "main": MAIN_METHODS}
RASTER, OFFICIAL, PACKED, OFFICIAL_KV = "raster", "official", "packed", "official_kv"
STORE_OF = {FULL: RASTER, HYPER_QH: OFFICIAL, OURS: PACKED, OURS_ONCE: PACKED, OURS_SYNC: PACKED, OURS_REPEAT: PACKED, OURS_NAN: PACKED,
            HYPER: OFFICIAL_KV, IMPRESS: OFFICIAL_KV, HYPER_OFF: OFFICIAL_KV, HYPER_NAN: OFFICIAL_KV, HYPER_REPEAT: OFFICIAL_KV,
            HYPER_KEEP100: OFFICIAL_KV, FULL_OFFICIAL: OFFICIAL_KV}
LABEL = {HYPER: "HyperInfer", OURS: "Ours", HYPER_QH: "HyperInfer (query head 0·1·2, 59절 방식)", IMPRESS: "IMPRESS",
         OURS_ONCE: "Ours (한 번 읽기, 59절 방식)", FULL: "FullLoad"}
SOURCES = ["mmimpress/qwen3/__init__.py", "mmimpress/qwen3/runner.py", "mmimpress/qwen3/store.py", "mmimpress/qwen3/serve.py",
           "mmimpress/qwen3/store_v2.py", "mmimpress/qwen3/serve_v2.py", "mmimpress/qwen3/vision.py", "mmimpress/impress_official.py",
           "mmimpress/hyperinfer.py", "mmimpress/hyperinfer_v2.py", "mmimpress/store.py", "mmimpress/readahead.py",
           "scripts/267_eval_qwen3_mt_gqa.py", "scripts/268_validate_qwen3_mt_gqa.py", "scripts/269_report_qwen3_mt_gqa.py",
           "scripts/273_eval_qwen3_mt_gqa_v3.py", "scripts/274_validate_qwen3_mt_gqa_v3.py", "scripts/275_report_qwen3_mt_gqa_v3.py",
           "scripts/llava_next_main_status.py", DRIVER, "tests/test_qwen3_port.py", "tests/test_qwen3_v2.py",
           "docs/qwen3_mtgqa_baseline_failures.json", "docs/hyperinfer_port_contract.md"]
EXTRA_FIELDS = ("probe_unit", "readahead", "gpu_copy", "gpu_copy_ms", "read_overlap_ratio", "layers_ready_on_arrival", "read_wait",
                "probe_pread_ms", "probe_hook_blocked_ms", "prefetched_probe_reads", "prefetch_ready_on_arrival")

sha, atomic_json, append, read_jsonl, utc, safe = E.sha, E.atomic_json, E.append, E.read_jsonl, E.utc, E.safe


# ------------------------------------------------------------------- freeze
def build_manifest():
    manifest = E.build_manifest()
    ref = json.loads((REF_RUN / "manifest.json").read_text())
    for key in ("index_sha256", "workload_sha256", "phase_images", "phase_dialogue_ids", "dialogue_ordinal", "image_identity"):
        if manifest[key] != ref[key]:
            raise RuntimeError(f"manifest field {key} differs from the first run's")
    manifest["schema_version"] = SCHEMA
    manifest["expected_requests"] = {p: len(manifest["phase_dialogue_ids"][p]) * 3 * len(PHASE_METHODS[p]) for p in PHASES}
    manifest["reference_run"] = str(REF_RUN.relative_to(ROOT))
    return manifest


def freeze(run):
    from mmimpress import impress_official as io_
    from mmimpress.qwen3 import runner as R
    from mmimpress.qwen3 import store as S
    from mmimpress.qwen3 import store_v2 as S2
    run = Path(run)
    if not run.name.startswith(RUN_PREFIX):
        raise SystemExit(f"run directory must be runs/{RUN_PREFIX}<UTC>")
    if run.exists() and any(run.iterdir()):
        raise SystemExit("run directory already exists")
    if not (REF_RUN / "main_complete.json").exists() or not (REF2_RUN / "main_complete.json").exists():
        raise SystemExit("a reference run is not complete")
    run.mkdir(parents=True, exist_ok=True)
    manifest = build_manifest()
    atomic_json(run / "manifest.json", manifest)
    shutil.copyfile(CONTRACT, run / "CONTRACT.md")
    ref_config = json.loads((REF_RUN / "config.json").read_text())
    config = {"schema_version": SCHEMA, "run": run.name, "frozen_at_utc": utc(), "contract": str(CONTRACT.relative_to(ROOT)),
              "contract_sha256": sha(CONTRACT), "manifest_sha256": sha(run / "manifest.json"),
              "source_sha256": {p: sha(ROOT / p) for p in SOURCES},
              "model": {"model_id": R.MODEL_ID, "checkpoint_revision": R.CHECKPOINT_REVISION, "quantization": "NF4 double-quant, compute bfloat16",
                        "attention": "eager", "min_pixels": R.MIN_PIXELS, "max_pixels": R.MAX_PIXELS, "seed": R.SEED,
                        "max_new_tokens": R.MAX_NEW_TOKENS, "decoding": "greedy", "batch": 1,
                        "system_prompt": R.SYSTEM_PROMPT, "answer_instruction": R.ANSWER_INSTRUCTION},
              "model_equals_reference_run": None,
              "methods": {"main": MAIN_METHODS, "pilot_only": PILOT_ONLY, "gate_only": GATE_ONLY, "store_of": STORE_OF, "labels": LABEL},
              "phases": {p: {"methods": PHASE_METHODS[p], "images": len(manifest["phase_images"][p]),
                             "dialogues": len(manifest["phase_dialogue_ids"][p]), "expected_requests": manifest["expected_requests"][p]}
                         for p in PHASES},
              "selection": {"ours": {"keep_ratio": S.KEEP_RATIO, "k": "ceil(0.25 * N), every layer", "row_order": "original",
                                     "importance": "image-only VisionZip on the Qwen3-VL ViT", "readahead": "layer_stream",
                                     "gpu_copy": "blocking (Tensor.to(device) from the page-locked host buffer: the call of the LLaVA Ours hook)",
                                     "read_unit": "one byte range per layer ([K | V], <|vision_end|> inside)"},
                            "hyperinfer": {"probe_unit": S2.KV_HEAD, "probe_kv_heads": list(S2.PROBE_KV_HEADS),
                                           "score": "sum over the query heads of a KV head of the attention column sums",
                                           "keep_ratio": io_.KEEP_RATIO, "sim_threshold": io_.SIM_THRESHOLD,
                                           "chunk_tokens": S.CHUNK_TOKENS, "public_commit": io_.OFFICIAL_COMMIT,
                                           "paper": "papers/HyperInfer.md, IV-A 'Importance metric', last sentence"}},
              "conditions": ref_config["conditions"],
              "reference_run": {"run": str(REF_RUN.relative_to(ROOT)), "config_sha256": sha(REF_RUN / "config.json"),
                                "contract_sha256": ref_config["contract_sha256"], "main_complete_sha256": sha(REF_RUN / "main_complete.json"),
                                "use": "ReComp and FullLoad rows of the report; turn-1 tokens and packed-store hashes for the gates"},
              "reference_rows_run": {"run": str(REF2_RUN.relative_to(ROOT)), "config_sha256": sha(REF2_RUN / "config.json"),
                                     "main_complete_sha256": sha(REF2_RUN / "main_complete.json"),
                                     "use": "reference rows of the report only: README 60's HyperInfer and Ours (non-blocking GPU copy)"}}
    config["model_equals_reference_run"] = config["model"] == ref_config["model"]
    if not config["model_equals_reference_run"]:
        raise SystemExit("model settings differ from the reference run")
    atomic_json(run / "config.json", config)
    print(json.dumps({"run": str(run), "contract_sha256": config["contract_sha256"], "config_sha256": sha(run / "config.json"),
                      "expected_requests": manifest["expected_requests"]}, indent=1))


def verify_freeze(run):
    config = json.loads((run / "config.json").read_text())
    config["_file_sha256"] = sha(run / "config.json")
    bad = [p for p, h in config["source_sha256"].items() if sha(ROOT / p) != h]
    if sha(CONTRACT) != config["contract_sha256"] or sha(run / "CONTRACT.md") != config["contract_sha256"]:
        bad.append(str(CONTRACT))
    if sha(run / "manifest.json") != config["manifest_sha256"]:
        bad.append("manifest.json")
    ref = config["reference_run"]
    if sha(REF_RUN / "config.json") != ref["config_sha256"] or sha(REF_RUN / "main_complete.json") != ref["main_complete_sha256"]:
        bad.append("reference run")
    ref2 = config["reference_rows_run"]
    if sha(REF2_RUN / "config.json") != ref2["config_sha256"] or sha(REF2_RUN / "main_complete.json") != ref2["main_complete_sha256"]:
        bad.append("reference rows run")
    if bad:
        raise RuntimeError("FROZEN_FILES_CHANGED: " + repr(bad))
    return config, json.loads((run / "manifest.json").read_text())


# ---------------------------------------------------------------- reference
def reference_image(image_id):
    """The first run's main-phase record of one image: turn-1 tokens per dialogue, packed-store hashes."""
    art = REF_RUN / "main" / "images" / image_id
    commit = json.loads((art / "COMMITTED.json").read_text())
    t1 = {}
    for r in read_jsonl(art / "raw.jsonl.gz"):
        if r["turn"] == 1:
            t1.setdefault(r["dialog_id"], set()).add(tuple(r["generated_token_ids"]))
    if any(len(v) != 1 for v in t1.values()):
        raise RuntimeError("the reference run has more than one turn-1 token sequence for a dialogue")
    return {"t1": {d: list(next(iter(v))) for d, v in t1.items()}, "packed": commit["stores"]["packed"], "N_image": commit["N_image"]}


# ------------------------------------------------------------------ runtime
def persist_store(rt, kind, cap, store_dir, image_id):
    """``E.persist_store`` for the first run's kinds; the KV-head official store is written and read back here."""
    if kind != OFFICIAL_KV:
        return E.persist_store(rt, kind, cap, store_dir, image_id)
    from mmimpress.qwen3 import store as S
    from mmimpress.qwen3 import store_v2 as S2
    runner = rt.runner
    g = cap["geometry"]
    if cap.get("probe_unit") != S2.KV_HEAD:
        raise AssertionError("the capture does not hold KV-head statistics")
    extra = {"suffix_position_start": g["suffix_position_start"], "image_grid_thw": g["image_grid_thw"],
             "llm_grid_hw": g["llm_grid_hw"], "image_id": image_id, "captured_rows": cap["rows"],
             "captured_suffix_ids_sha256": cap["suffix_ids_sha256"]}
    timing = {}
    t0 = time.perf_counter()
    meta = S2.write_official_store(store_dir, cap["layers"], cap["v_start"], cap["n_image"], cap["prefix_ids"], cap["prefix_rows"],
                                   cap["order_scores"], query_heads=runner.query_heads, probe_unit=S2.KV_HEAD, extra=extra,
                                   timing_out=timing)
    build_ms = (time.perf_counter() - t0) * 1e3
    files = sorted(p for p in Path(store_dir).rglob("*") if p.is_file())
    info = {"kind": kind, "build_ms": build_ms, "write_ms": timing.get("write_ms"), "bytes": sum(p.stat().st_size for p in files),
            "files": len(files), "bytes_visual_kv": meta["bytes_visual_kv"], "bytes_probe_sidecar": meta["bytes_probe_sidecar"],
            "N_image": cap["n_image"], "capture_clone_ms": cap["clone_ms"], "capture_extra_ms": cap.get("stats_ms"),
            "probe_unit": meta["probe_unit"], "probe_kv_heads": meta["probe_kv_heads"],
            "order_sha256": E.canonical_hash(meta["order"])}
    v0, p = cap["v_start"], cap["v_start"] + cap["n_image"] + 1
    ok = True
    ctx = S.KVContext(store_dir, runner.device, runner.model.config)
    ctx.cache.new_request()
    for li in range(meta["num_layers"]):
        for name in ("k", "v"):
            ctx.cache.write_full(li, name, ctx.reader.read_full(li, name))
    for li in range(meta["num_layers"]):
        ref_k, ref_v = cap["layers"][li]
        order = torch.tensor(meta["order"][li], device=runner.device)
        inv = torch.empty_like(order)
        inv[order] = torch.arange(order.numel(), device=runner.device)
        got_k = torch.cat([ctx.cache.k[li][:, :, :v0], ctx.cache.k[li][:, :, v0:].index_select(2, inv)], dim=2)
        got_v = torch.cat([ctx.cache.v[li][:, :, :v0], ctx.cache.v[li][:, :, v0:].index_select(2, inv)], dim=2)
        keys, rows_ = S.read_probe_block(ctx.reader, li)
        stored = S.bits_to_bf16(keys).to(runner.device)
        for col, head in enumerate(meta["probe_key_kv_heads"]):
            ok &= E.bits_equal(stored[:, col], ref_k[0, head, v0:p].index_select(0, order))
        ok &= bool(torch.equal(rows_, cap["prefix_rows"][li][:, order.cpu()]))
        ok &= E.bits_equal(got_k, ref_k) and E.bits_equal(got_v, ref_v)
    ctx.close()
    info["readback_bit_equal_to_forward"] = bool(ok)
    return meta, info


def pixel_request(rt, image_path, factory, capture):
    """capture: None | a store kind.  The KV-head official store needs the KV-head turn-1 statistics."""
    from mmimpress.qwen3 import serve_v2 as V2
    if capture == OFFICIAL_KV:
        return V2.pixel_request(rt.runner, image_path, factory, capture="official", probe_unit=V2.KV_HEAD)
    return rt.runner.pixel_request(image_path, factory, capture=capture)


def stored_request(rt, method, ctx, factory):
    from mmimpress.qwen3 import serve as S1
    from mmimpress.qwen3 import serve_v2 as V2
    runner, worker = rt.runner, rt.worker
    kv = {"worker": worker, "probe_unit": V2.KV_HEAD}
    if method in (FULL, FULL_OFFICIAL):
        return S1.request_fullload(runner, ctx, factory, worker=worker)
    stream = {"readahead": "layer_stream", "gpu_copy": "blocking"}
    if method in (OURS, OURS_REPEAT):
        return V2.request_ours(runner, ctx, factory, worker=worker, **stream)
    if method == OURS_SYNC:
        return V2.request_ours(runner, ctx, factory, worker=None, **stream)
    if method == OURS_NAN:
        return V2.request_ours(runner, ctx, factory, worker=worker, debug_unread_nan=True, **stream)
    if method == OURS_ONCE:
        return V2.request_ours(runner, ctx, factory, worker=worker, readahead="none")
    if method == HYPER_QH:
        return V2.request_hyperinfer(runner, ctx, factory, worker=worker, probe_unit=V2.QUERY_HEAD, kv_prefetch="async")
    if method == IMPRESS:
        return V2.request_hyperinfer(runner, ctx, factory, kv_prefetch="off", impl="impress", **kv)
    if method == HYPER_OFF:
        return V2.request_hyperinfer(runner, ctx, factory, kv_prefetch="off", **kv)
    if method in (HYPER, HYPER_REPEAT):
        return V2.request_hyperinfer(runner, ctx, factory, kv_prefetch="async", **kv)
    if method == HYPER_NAN:
        return V2.request_hyperinfer(runner, ctx, factory, kv_prefetch="async", debug_unread_nan=True, **kv)
    if method == HYPER_KEEP100:
        return V2.request_hyperinfer(runner, ctx, factory, kv_prefetch="async", ratio=1.0, **kv)
    raise ValueError(method)


def make_row(rt, phase, dialog, turn, method, ordinal, order, res, history, capture, index):
    row = E.make_row(rt, phase, dialog, turn, method, ordinal, order, res, history, capture, index)
    row["schema"] = SCHEMA
    for k in EXTRA_FIELDS:
        if k in res:
            row[k] = res[k]
    return row


def warmup(rt, image_path, scratch, methods):
    """Unrecorded: every code path of the phase once (twice for the stored arms) on a throw-away store."""
    from mmimpress.qwen3 import store as S
    if scratch.exists():
        shutil.rmtree(scratch)
    scratch.mkdir(parents=True)
    first = lambda: ("What is in the image?", [])                                             # noqa: E731
    for _ in range(2):
        rt.runner.pixel_request(image_path, first)
    kinds = sorted({STORE_OF[m] for m in methods})
    try:
        for kind in kinds:
            res = pixel_request(rt, image_path, first, kind)
            persist_store(rt, kind, res["capture"], scratch / kind, "warmup")
            del res
        ctxs = {k: S.open_context(scratch / k, rt.runner.device, rt.runner.model.config) for k in kinds}
        factory = lambda: ("What color is it?", [("What is in the image?", "object")])      # noqa: E731
        for _ in range(2):
            for method in methods:
                stored_request(rt, method, ctxs[STORE_OF[method]], factory)
        for c in ctxs.values():
            c.close()
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    torch.cuda.synchronize()


def run_image(rt, phase, image_id, tick):
    from mmimpress.qwen3 import store as S
    run, manifest = rt.run, rt.manifest
    methods = PHASE_METHODS[phase]
    dialogs = rt.by_image[image_id]
    art = run / phase / "images" / image_id
    scratch = run / "scratch" / phase / image_id
    if (art / "COMMITTED.json").exists():
        raise FileExistsError("image already committed")
    if art.exists():                                    # an interrupted attempt: kept as evidence, not part of any result
        n = len(list(art.parent.glob(image_id + ".interrupted_*"))) + 1
        os.replace(art, art.parent / f"{image_id}.interrupted_{n:02d}")
    if scratch.exists():
        shutil.rmtree(scratch)
    art.mkdir(parents=True)
    scratch.mkdir(parents=True)
    if shutil.disk_usage(run).free < E.MIN_FREE_BYTES:
        raise RuntimeError("BLOCKED_STORAGE: less than 20 GiB free")
    image_path = ROOT / manifest["image_identity"][image_id]["image_path"]
    if sha(image_path) != manifest["image_identity"][image_id]["sha256"]:
        raise RuntimeError(f"image {image_id} changed on disk")
    E.assert_gpu_exclusive()
    reference = reference_image(image_id)
    kinds = sorted({STORE_OF[m] for m in methods})
    metas, store_info, contexts = {}, {}, {}
    rows, index, started = [], 0, time.time()
    facts = {"ours_rows_equal_fullload_store": None, "ours_question_independent": None}
    recheck = None
    try:
        for di, dialog in enumerate(dialogs):
            ordinal = manifest["dialogue_ordinal"][dialog["dialog_id"]]
            order = E.method_order(methods, ordinal)
            history = {m: [] for m in methods}
            for turn in (1, 2, 3):
                question = dialog["turns"][turn - 1]["question"]
                for method in order:
                    kind = STORE_OF[method]
                    hist = list(history[method])
                    factory = lambda q=question, h=hist: (q, list(h))      # noqa: E731
                    append(art / "journal.jsonl", {"event": "STARTED", "dialog_id": dialog["dialog_id"], "turn": turn, "method": method,
                                                   "request_index": index, "at_unix": time.time()})
                    capture = None
                    if turn == 1:
                        if di == 0 and kind not in metas:
                            capture = kind
                        again = phase != "main" and method == OURS and di == 1
                        res = pixel_request(rt, image_path, factory, capture or (PACKED if again else None))
                        cap = res.pop("capture")
                        if capture is not None:
                            metas[kind], store_info[kind] = persist_store(rt, kind, cap, scratch / kind, image_id)
                            store_info[kind]["captured_by"] = {"dialog_id": dialog["dialog_id"], "method": method, "request_index": index}
                        elif again:                              # gate / DEV: the selection of another dialogue's turn 1
                            sel = S.select_original_order(cap["scores"])
                            recheck = {"dialog_id": dialog["dialog_id"],
                                       "same_selection": sel == metas[PACKED]["selected_original_indices"],
                                       "same_importance_bits": hashlib.sha256(cap["scores"].numpy().astype("<f4").tobytes()).hexdigest()
                                       == metas[PACKED]["importance_sha256"],
                                       "question_differs": question != dialogs[0]["turns"][0]["question"]}
                            capture = "recheck"
                        del cap
                    else:
                        if kind not in contexts:
                            contexts[kind] = S.open_context(scratch / kind, rt.runner.device, rt.runner.model.config)
                        res = stored_request(rt, method, contexts[kind], factory)
                    row = make_row(rt, phase, dialog, turn, method, ordinal, order, res, hist, capture, index)
                    append(art / "raw.jsonl", row)
                    rows.append(row)
                    history[method].append((question, res["answer"]))
                    index += 1
                    del res
                if di == 0 and turn == 1:
                    if set(metas) != set(kinds):
                        raise AssertionError("a store kind was not captured in the first dialogue")
                    for kind in kinds:
                        if metas[kind]["prefix_input_ids"] != metas[kinds[0]]["prefix_input_ids"]:
                            raise AssertionError("stores of one image have different prefixes")
                    if PACKED in metas and RASTER in metas:
                        facts["ours_rows_equal_fullload_store"] = E.packed_rows_equal_raster(scratch / PACKED, scratch / RASTER,
                                                                                           metas[PACKED], metas[RASTER])
                    if OFFICIAL in metas and OFFICIAL_KV in metas:      # the two probe units share order and K/V bytes
                        facts["official_stores_share_order"] = metas[OFFICIAL]["order"] == metas[OFFICIAL_KV]["order"]
            tick(len(rows))
        E.assert_gpu_exclusive()
        for ctx in contexts.values():
            ctx.close()
        contexts.clear()
        facts["ours_question_independent"] = recheck
        fail, audit = E.audit_image(rows, dialogs, methods)
        if fail:
            raise RuntimeError("IMAGE_AUDIT_FAIL: " + repr(fail[:10]))
        if read_jsonl(art / "raw.jsonl") != [json.loads(json.dumps(safe(r), allow_nan=False)) for r in rows]:
            raise RuntimeError("IMAGE_AUDIT_FAIL: journal differs from the rows in memory")
        # ---- against the first run (README 59): turn-1 tokens of every arm, the packed store
        bad_t1 = sorted({r["dialog_id"] for r in rows if r["turn"] == 1 and r["generated_token_ids"] != reference["t1"].get(r["dialog_id"])})
        ps, rp = store_info[PACKED], reference["packed"]
        facts["reference"] = {"run": REF_RUN.name, "t1_dialogues": len(dialogs), "t1_dialogues_with_other_tokens": len(bad_t1),
                              "t1_mismatches": bad_t1[:10], "N_image_same": int(metas[kinds[0]]["n_spatial"]) == int(reference["N_image"]),
                              "packed_sha256_same": ps["packed_sha256"] == rp["packed_sha256"],
                              "packed_selection_same": ps["selected_sha256"] == rp["selected_sha256"],
                              "packed_importance_bits_same": ps["importance_sha256"] == rp["importance_sha256"]}
        raw_sha = sha(art / "raw.jsonl")
        with open(art / "raw.jsonl", "rb") as src, gzip.open(art / "raw.jsonl.gz.tmp", "wb", compresslevel=6) as dst:
            shutil.copyfileobj(src, dst)
        with gzip.open(art / "raw.jsonl.gz.tmp", "rb") as f:
            h = hashlib.sha256()
            for block in iter(lambda: f.read(8 << 20), b""):
                h.update(block)
        if h.hexdigest() != raw_sha:
            raise RuntimeError("archive check failed")
        with open(art / "raw.jsonl.gz.tmp", "rb") as f:
            os.fsync(f.fileno())
        os.replace(art / "raw.jsonl.gz.tmp", art / "raw.jsonl.gz")
        commit = {"status": "COMMITTED", "image_id": image_id, "phase": phase, "requests": len(rows), "dialogues": len(dialogs),
                  "raw_sha256": raw_sha, "raw_gz_sha256": sha(art / "raw.jsonl.gz"), "config_sha256": rt.config["_file_sha256"],
                  "N_image": int(metas[kinds[0]]["n_spatial"]), "stores": store_info, **audit, **facts,
                  "image_seconds": time.time() - started, "committed_at_unix": time.time(), "process_id": os.getpid()}
        atomic_json(art / "COMMITTED.json", commit)
        (art / "raw.jsonl").unlink()
        (art / "journal.jsonl").unlink()
    except BaseException as exc:
        atomic_json(art / "failure.json", {"error": repr(exc), "traceback": traceback.format_exc(), "rows": len(rows), "at_utc": utc()},
                    replace=True)
        raise
    finally:
        for ctx in contexts.values():
            ctx.close()
        shutil.rmtree(scratch, ignore_errors=True)
    return len(rows)


def run_phase(run, phase, resume):
    run = Path(run).resolve()
    config, manifest = verify_freeze(run)
    done_marker = run / f"{phase}_complete.json"
    if done_marker.exists():
        print(f"{phase}: already complete")
        return
    images = manifest["phase_images"][phase]
    have = E.committed(run, phase)
    if (run / phase).exists() and any((run / phase).iterdir()) and not resume:
        raise SystemExit(f"{phase} has data; pass --resume")
    expected = manifest["expected_requests"][phase]
    done_requests = sum(c["requests"] for c in have.values())
    E.assert_gpu_exclusive()
    rt = E.Runtime(run, config, manifest)
    rt.config = config
    atomic_json(run / phase / f"start_{utc().replace(':', '').replace('-', '')}.json",
                {"phase": phase, "resume": bool(resume), "committed_images": len(have), "fingerprint": rt.fingerprint,
                 "process_id": os.getpid(), "boot_id": STATUS.boot_id(), "at_utc": utc()})
    STATUS.ssd_sample(run, f"{phase}_start")
    todo = [i for i in images if i not in have]
    if todo:
        warmup(rt, ROOT / manifest["image_identity"][todo[0]]["image_path"], run / "scratch" / "_warmup", PHASE_METHODS[phase])
    t_start, n_start = time.time(), done_requests
    state = {"image": None, "base": done_requests}

    def tick(n_image_rows):
        now = time.time()
        n = state["base"] + n_image_rows
        rate = (now - t_start) / max(1, n - n_start)
        counter = STATUS.ssd_counter(run, phase)
        temp = STATUS.ssd_temperature()
        STATUS.update(run, stage=f"{phase}_phase", phase=phase, phase_completed_requests=n, phase_expected_requests=expected,
                      phase_images_committed=len(have), phase_images=len(images), current_image=state["image"],
                      seconds_per_request_this_process=rate, phase_eta_utc=utc(now + rate * (expected - n)),
                      ssd_written_bytes=counter.get("written_bytes"), ssd_written_gb=round(counter.get("written_bytes", 0) / 1e9, 3),
                      ssd_written_note="device-wide kernel counter since the run's first sample (all processes); not NAND writes",
                      ssd_temperature_c=temp["composite_c"], free_gib=round(shutil.disk_usage(run).free / 2 ** 30, 1),
                      process_id=os.getpid(), last_error=None)

    for image_id in todo:
        state["image"] = image_id
        n = run_image(rt, phase, image_id, tick)
        state["base"] += n
        have[image_id] = json.loads((run / phase / "images" / image_id / "COMMITTED.json").read_text())
        tick(0)
        STATUS.ssd_sample(run, f"{phase}_image", image_id=image_id, requests=state["base"])
    total = sum(c["requests"] for c in have.values())
    if len(have) != len(images) or total != expected:
        raise RuntimeError(f"{phase}: {len(have)}/{len(images)} images, {total}/{expected} requests")
    rt.worker.close()
    atomic_json(done_marker, {"phase": phase, "images": len(have), "requests": total, "config_sha256": config["_file_sha256"],
                              "finished_at_utc": utc(), "seconds_per_request_this_process": (time.time() - t_start) / max(1, total - n_start),
                              "requests_this_process": total - n_start})
    STATUS.ssd_sample(run, f"{phase}_end")
    tick(0)
    print(f"{phase}: complete, {total} requests")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("--run", required=True)
    p = sub.add_parser("phase")
    p.add_argument("--run", required=True)
    p.add_argument("--phase", required=True, choices=PHASES)
    p.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    run = ROOT / a.run if not Path(a.run).is_absolute() else Path(a.run)
    if a.cmd == "freeze":
        freeze(run)
    else:
        run_phase(run, a.phase, a.resume)


if __name__ == "__main__":
    main()
