#!/usr/bin/env python3
"""MT-VQA-v2-reconstructed-25k x one LLaVA model in the final configuration (contract docs/final_ws_mtvqa_contract.md):
FullLoad, HyperInfer and Ours measured again with ``gpu_copy="worker_stream"`` and every float16 -> bfloat16
conversion on the GPU; the three arms alternate per dialogue (one dialogue per image, 25,000 images).  IMPRESS is
not measured.  ReComp does not read the SSD: its recorded rows are used (the pilot runs a same-session ReComp arm
as a reference only).

  runs/final_ws_mtvqa_l15_<UTC>     LLaVA-1.5-7B
  runs/final_ws_mtvqa_next_<UTC>    LLaVA-NeXT-7B (original-LLaVA token ids)

No method code is changed or added.  Where the code comes from:

* scripts/249 (the MT-VQA main v2 runner: scripts/222 / scripts/206 harnesses, the official ten-answer VQA score,
  freeze, stages) in the configuration of the latest MT-VQA runs (``mtvqa_uniform_common.configure``: the uniform
  25 % Ours arms and the audit of the uniform store), loaded as private modules and used as they are.
* Every stored request passes ``Backend.dispatch`` of scripts/276 (README 62) -- the copy rule and the conversion
  location of the arm around the unchanged request of its family -- through an object that only carries the harness
  module and the arm table.  The arm table is the one of scripts/287 (the MT-GQA runs of this work): the same
  sixteen arms, ``mmimpress/gpu_copy.py`` as it is.

What this script adds: this run's tables in the private copy of scripts/249, the per-image audit of the copy rule
of every stored request, the record of the arm table and of the earlier runs (final_ws.json).  scripts/249 freezes
the tables of both models in every run directory; a run directory measures the model its name carries.

Stages
  --stage freeze
  --stage gate|dev|main [--resume]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import llava_next_main_status as RAW_STATUS  # noqa: E402
import mtvqa_uniform_common as MC  # noqa: E402
from mmimpress import gpu_copy as GC  # noqa: E402


def load_script(name, filename):
    import importlib.util
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


F = load_script("_final_ws_mtvqa_mtgqa_arms", "287_eval_final_ws_mtgqa.py")       # the arm table of the MT-GQA runs
G, UC = F.G, F.UC                                                                # scripts/276 (README 62), ours_uniform_common
X = load_script("_final_ws_mtvqa_eval249", "249_eval_mtvqa_main_v2.py")
UniformBackend = MC.configure(X)                                                 # the configuration of the latest MT-VQA runs (scripts/255)
E1 = X.E1
sha, atomic_json, results_dir = X.sha, X.atomic_json, X.results_dir

SCHEMA = "final-ws-mtvqa-v1"
DATASET = X.DATASET
MODELS, PHASES = X.MODELS, X.PHASES                                              # ("l15", "next"), ("gate", "dev", "main")
RUN_PREFIX = "final_ws_mtvqa_"
MODEL_PREFIX = {"l15": "final_ws_mtvqa_l15_", "next": "final_ws_mtvqa_next_"}
CONTRACT = ROOT / "docs/final_ws_mtvqa_contract.md"
DRIVER = "scripts/run_final_ws_mtvqa.sh"
WS, MAIN = GC.WORKER_STREAM, GC.MAIN_THREAD
ARMS = {m: F.ARMS[m] for m in MODELS}
FINAL, ROLES = {m: dict(F.FINAL[m]) for m in MODELS}, {m: F.ROLES[m] for m in MODELS}
PHASE_METHODS = {m: {"gate": list(ARMS[m]), "dev": list(ARMS[m]), "main": [FINAL[m][k] for k in ("FullLoad", "HyperInfer", "Ours")]} for m in MODELS}
PHASE_IMAGES = dict(X.PHASE_IMAGES)
EXPECTED_REQUESTS = {m: {ph: PHASE_IMAGES[ph] * 3 * len(PHASE_METHODS[m][ph]) for ph in PHASES} for m in MODELS}
# seconds per request before a phase has measured its own rate (status.json / prerun.json estimate only): the rates of the MT-VQA
# runs of 2026-11-30 .. 12-07 (LLaVA-1.5 main 0.531 s per request with two arms; LLaVA-NeXT main 1.51 s per request with four arms)
SECONDS_PER_REQUEST_PRIOR = {"l15": {"gate": 0.25, "dev": 0.25, "main": 0.50}, "next": {"gate": 0.70, "dev": 0.70, "main": 1.70}}
# the earlier main runs whose rows this run is compared with (same image, dialogue, turn, method); never written
EARLIER = {
    "l15": {"ReComp": ("runs/llava15_mtvqa_impress_code_20261118T053221Z", ".", "recompute"),
            "FullLoad": ("runs/llava15_mtvqa_impress_code_20261118T053221Z", ".", "fullload_async"),
            "HyperInfer": ("runs/mtvqa_uniform_20261130T040305Z", "llava15", "hyperinfer_async"),
            "Ours": ("runs/mtvqa_uniform_20261130T040305Z", "llava15", UC.OURS["l15"])},
    "next": {"ReComp": ("runs/mtvqa_uniform_20261130T040305Z", "llava_next", "recompute"),
             "FullLoad": ("runs/mtvqa_uniform_20261130T040305Z", "llava_next", "fullload_async"),
             "HyperInfer": ("runs/mtvqa_uniform_20261130T040305Z", "llava_next", "hyperinfer_async"),
             "Ours": ("runs/mtvqa_uniform_20261130T040305Z", "llava_next", UC.OURS["next"])},
}
README_SECTION = {"l15": 55, "next": 56}

# ---- this run's tables in the private copies (this process only)
for _m in MODELS:
    for _name, _s in ARMS[_m].items():      # the HyperInfer arms: scripts/225's Backend registers every entry of this table
        if _s["family"] == "hyperinfer" and _name not in X.HYPER_ARMS:
            X.HYPER_ARMS[_name] = {"kv_prefetch": "async", "nan": _s["nan"], "display": _s["display"]}
        if _s["family"] == "hyperinfer":
            assert all(G.H228.HYPER_ARMS[_name][_k] == X.HYPER_ARMS[_name][_k] for _k in ("kv_prefetch", "nan")), _name   # display text may differ
assert X.HYPER_ARMS is X.H228.HYPER_ARMS is E1.HYPER_ARMS
X.SCHEMA, X.RUN_PREFIX, X.CONTRACT, X.DRIVER = SCHEMA, RUN_PREFIX, CONTRACT, DRIVER
X._GATE = {m: list(ARMS[m]) for m in MODELS}
X.PHASE_METHODS = {m: {ph: list(v) for ph, v in pm.items()} for m, pm in PHASE_METHODS.items()}
X.EXPECTED_REQUESTS = {m: dict(v) for m, v in EXPECTED_REQUESTS.items()}
X.MAIN_DISPLAY = dict(X.MAIN_DISPLAY, **{a: k for m in MODELS for k, a in FINAL[m].items()})
X.SECONDS_PER_REQUEST_PRIOR = SECONDS_PER_REQUEST_PRIOR
E1.SCHEMA, E1.DRIVER, E1.SECONDS_PER_REQUEST_PRIOR = SCHEMA, DRIVER, SECONDS_PER_REQUEST_PRIOR


def model_of(top):
    name = Path(top).name
    for m, prefix in MODEL_PREFIX.items():
        if name.startswith(prefix):
            return m
    raise SystemExit(f"not a final_ws_mtvqa run: {name}")


def register_arms(model, src):
    """As scripts/276: an arm of this run uses the arm-table entry of the existing arm it is based on."""
    arms = src.ARMS
    for name, s in ARMS[model].items():
        base = arms[s["base"]]
        assert base["family"] == s["family"], name
        if s["family"] != "recompute":
            assert base["async"] is True, name
        if name not in arms:
            arms[name] = dict(base, display=s["display"])
        assert {k: v for k, v in arms[name].items() if k != "display"} == {k: v for k, v in base.items() if k != "display"}, name
        if s["base"] in src.READAHEAD:
            src.READAHEAD[name] = src.READAHEAD[s["base"]]


# right after the harness of a model is loaded and the uniform Ours arms are in its table (scripts/mtvqa_uniform_common.py),
# before scripts/249's backend checks that every arm of this run's tables exists
_init_with_uniform_swap = E1.Backend.__init__


def _init_with_arms(self, model, top, constants=None, expected=None):
    _init_with_uniform_swap(self, model, top, constants=constants, expected=expected)
    register_arms(model, self.SRC)


E1.Backend.__init__ = _init_with_arms


class Requests(G.Backend):
    """``dispatch`` of scripts/276 (and, below it, ``dispatch`` / ``hyper_request`` of scripts/225 and ``hyper_hit`` of
    scripts/228), bound to one model's harness module.  The parents' ``__init__`` is not run: those methods read only
    ``SRC``, ``_stored_request``, ``spec`` and ``_cache_write``."""

    def __init__(self, src, stored_request, spec):      # noqa: D401  (deliberately does not call the parents)
        from mmimpress.serve import PrefixCache
        self.SRC = src
        self._stored_request = stored_request
        self.spec = spec
        self._cache_write = PrefixCache.write


class Backend(UniformBackend):
    """The backend of the latest MT-VQA runs with the arms of this run: every stored request passes scripts/276's dispatcher."""

    def __init__(self, model, top, expected=None):
        super().__init__(model, top, expected=expected)
        self.spec = ARMS[model]
        src = self.SRC
        assert self.names["ours"] == ROLES[model]["ours"]["main_thread"] == UC.OURS[model]
        assert all(name in src.ARMS for name in self.spec) and src.READAHEAD["max_ahead"] is None
        self.requests = Requests(src, self._stored_request, self.spec)
        # a run directory measures one model: the status totals and the ETA count this model only
        own = self.status.expected
        self.status.expected = {m: (dict(own[m]) if m == model else {ph: 0 for ph in PHASES}) for m in MODELS}

    def load(self, config):
        runner, servers = super().load(config)
        GC.copier_for(runner.model.device)
        self.host_classes = GC.warm_host_allocator()
        return runner, servers

    def dispatch(self, runner, servers, ctx, factory, method, image_id, store_path, *args, **kwargs):
        return self.requests.dispatch(runner, servers, ctx, factory, method, image_id, store_path, *args, **kwargs)

    def audit(self, rows, manifest, config, phase, image_id, artifact=None):
        """The audit of the latest MT-VQA runs, plus: every stored request ran with the copy rule and the conversion location
        of its arm, and every Ours-family request used the uniform store."""
        out = super().audit(rows, manifest, config, phase, image_id, artifact)
        arms = self.SRC.ARMS
        for r in rows:
            m, t = r["method_id"], r["turn_id"]
            spec, family = self.spec.get(m), arms[m]["family"]
            where = {"dialog_id": r["dialog_id"], "method_id": m, "turn_id": t}
            if spec is None:
                out["failures"].append(dict(where, check="arm_of_this_run"))
                continue
            if t == 1 or family == "recompute":
                continue
            res = r["result"]
            g = res.get("gpu_copy_stats") or {}
            rec = dict(res.get("gpu_copy_arm") or {})
            converted = rec.pop("gpu_converted_writes", None)
            moves = spec["gpu_copy"] == WS
            if res.get("gpu_copy") != spec["gpu_copy"] or rec != {"held_stop": spec["held"], "debug_nan": spec["nan"], "base": spec["base"],
                                                                 "convert_on_gpu": spec["convert_on_gpu"]}:
                out["failures"].append(dict(where, check="gpu_copy_of_the_arm"))
            if bool(converted) != spec["convert_on_gpu"]:
                out["failures"].append(dict(where, check="gpu_side_conversion_of_the_arm"))
            if g.get("mode") != (WS if moves else MAIN):
                out["failures"].append(dict(where, check="gpu_copy_mode_of_the_request"))
            if moves and (g.get("retired") != g.get("uploads") or bool(g.get("debug_nan")) != spec["nan"]):
                out["failures"].append(dict(where, check="gpu_copy_uploads_released"))
            if family == "ours":
                k = UC.uniform_count(r["N_content"])
                if (r.get("store_kind") != self.kind or res.get("layer_budget_id") != self.names["vector"] or res.get("layer_budget_sha256") != UC.RATIO_SHA
                        or (res.get("k_per_layer") is not None and [int(x) for x in res["k_per_layer"]] != [k] * UC.NUM_LAYERS)):
                    out["failures"].append(dict(where, check="ours_uniform_request"))
                if moves and g.get("upload_bytes") != r["ssd_read_bytes"]:
                    out["failures"].append(dict(where, check="ours_uploads_cover_the_packed_file"))
            elif family == "fullload":
                if moves and (g.get("upload_bytes") != r["ssd_read_bytes"] or g.get("uploads") != r["ssd_preads"]):
                    out["failures"].append(dict(where, check="fullload_uploads_cover_every_read"))
            elif family == "hyperinfer":
                h = res["hyperinfer"]
                cols = h["layers"]
                if moves and (g.get("upload_bytes") != h["prefetched_bytes"] or g.get("uploads") != sum(cols["k_done"]) + sum(cols["v_done"])):
                    out["failures"].append(dict(where, check="hyperinfer_uploads_are_the_prefetched_chunks"))
        out["status"] = "PASS" if not out["failures"] else "FAIL"
        out["audit"] = "scripts/249 Backend.audit + scripts/mtvqa_uniform_common + scripts/294"
        return out


X.Backend = Backend      # scripts/249's freeze and run_stage build the backend by this name


# ------------------------------------------------------------------- freeze
def earlier_state(model):
    """The earlier main runs this run is compared with: complete, with the arm this run names."""
    out = {}
    for method, (run, sub, arm) in EARLIER[model].items():
        base = ROOT / run / sub
        done = json.loads((base / "main_execution_complete.json").read_text())
        assert done["status"] == "PASS", (method, run)
        started = sorted(base.glob("main_start_*.json"))
        out[method] = {"run": run, "directory": sub, "arm": arm, "requests": done["requests"], "config_sha256": sha(ROOT / run / "config.json"),
                       "main_started_utc": RAW_STATUS.utc(json.loads(started[0].read_text())["started_unix"]),
                       "main_finished_utc": RAW_STATUS.utc(done["finished_unix"])}
    return out


def sidecar(model):
    """What this run adds to scripts/249's config.json (written to final_ws.json at freeze and compared before every stage)."""
    return {"schema": SCHEMA, "model_key": model, "run_prefix": MODEL_PREFIX[model],
            "final_configuration": {"gpu_copy": WS, "dtype_conversion": "on the GPU (the store stays float16; the cache is bfloat16)",
                                    "module": "mmimpress/gpu_copy.py", "module_sha256": sha(ROOT / "mmimpress/gpu_copy.py"),
                                    "public_commit": G.PUBLIC_COMMIT, "dispatch": "scripts/276_eval_gpu_copy_llava.py Backend.dispatch (README 62)",
                                    "arm_table": "scripts/287_eval_final_ws_mtgqa.py arm_specs (the MT-GQA runs of this work)"},
            "gpu_copy_arms": {a: dict(s) for a, s in ARMS[model].items()}, "roles": ROLES[model], "final": FINAL[model],
            "conditions_of": f"README {README_SECTION[model]}절(이 조합의 최신 본실험)", "earlier_records": earlier_state(model),
            "seconds_per_request_prior": SECONDS_PER_REQUEST_PRIOR[model]}


def freeze(top):
    top = Path(top)
    model = model_of(top)
    X.freeze(top)
    atomic_json(top / "final_ws.json", sidecar(model), replace=False)
    # the estimate of the model this run directory measures (scripts/249 wrote the totals of both models)
    pre = json.loads((results_dir(top) / "prerun.json").read_text())
    hours = sum(pre["expected_duration"]["phase_hours"][model].values()) + 0.25
    RAW_STATUS.update(top, expected_requests=sum(pre["expected_requests"][model].values()), completed_requests=0,
                      expected_ssd_write_tb=round(pre["expected_ssd_write"]["per_model_tb"][model], 3), expected_total_hours=round(hours, 1),
                      eta_utc=RAW_STATUS.utc(__import__("time").time() + hours * 3600), eta_note="pre-run estimate of this model (see prerun.json)")
    print(json.dumps({"freeze": "PASS", "model": model, "expected_requests": pre["expected_requests"][model],
                      "expected_ssd_write_tb": pre["expected_ssd_write"]["per_model_tb"][model], "expected_hours": hours}), flush=True)


def verify_freeze(top):
    config, manifest = X.verify_freeze(top)
    model = model_of(top)
    if config["schema_version"] != SCHEMA:
        raise RuntimeError("FROZEN_SCHEMA_MISMATCH")
    recorded = json.loads((Path(top) / "final_ws.json").read_text())
    now = sidecar(model)
    if {k: v for k, v in recorded.items() if k != "earlier_records"} != json.loads(json.dumps({k: v for k, v in now.items() if k != "earlier_records"})):
        raise RuntimeError("FROZEN_ARMS_MISMATCH: final_ws.json")
    return config, manifest


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True, help="runs/final_ws_mtvqa_<l15|next>_<UTC>")
    p.add_argument("--stage", choices=("freeze",) + PHASES, required=True)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    top = args.run.resolve()
    assert top.parent == ROOT / "runs"
    model = model_of(top)
    if args.stage == "freeze":
        return freeze(top)
    verify_freeze(top)
    return X.run_stage(top, model, args.stage, args.resume)


if __name__ == "__main__":
    main()
