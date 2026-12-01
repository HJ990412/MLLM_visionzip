"""MT-VQA(25k) with the uniform Ours: this run's tables on top of scripts/249 (contract docs/mtvqa_uniform_contract.md).

scripts/249 (the MT-VQA main v2 runner: LLaVA-NeXT through scripts/222 with the original-LLaVA token ids,
LLaVA-1.5 through scripts/206, HyperInfer = scripts/228's request, the official VQA score, freeze, stages)
is used as it is.  ``configure`` takes a PRIVATE copy of that module and replaces, in the calling process
only: the Ours arms (the uniform 25 % vector instead of PYR-beta-raw / PYR-b20, plus the synchronous Ours
arm in the gate and dev phases), the phase tables and request counts that follow from them, the copy of
the vector documents, the run identity (prefix, schema, contract, driver) and the backend class
(``ours_uniform_common.apply`` right after the harness is loaded; the store checks of the uniform gates
recorded by the per-image audit).  Nothing of scripts/249 is edited.

  LLaVA-1.5   main: HyperInfer, Ours                      ReComp / FullLoad / IMPRESS: rows of the 2026-11-18 run
  LLaVA-NeXT  main: ReComp, FullLoad, HyperInfer, Ours    (official token ids; IMPRESS only in gate / dev)
"""
from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import ours_uniform_common as UC  # noqa: E402

SCHEMA = "mtvqa-uniform-v1"
RUN_PREFIX = "mtvqa_uniform_"
CONTRACT = ROOT / "docs/mtvqa_uniform_contract.md"
DRIVER = "scripts/run_mtvqa_uniform.sh"
MODELS = ("l15", "next")           # execution order
PHASES = ("gate", "dev", "main")
QINDEP_PHASES = ("gate", "dev")
RECOMP, FULL, IMPRESS = "recompute", "fullload_async", "impress_official_async"
HYPER, HYPER_OFF, HYPER_REPEAT, HYPER_NAN = "hyperinfer_async", "hyperinfer_off", "hyperinfer_async_repeat", "hyperinfer_async_nan"
HYPER_CHECK = [HYPER_OFF, HYPER, HYPER_REPEAT, HYPER_NAN]
OURS, OURS_SYNC, OURS_REPEAT = dict(UC.OURS), dict(UC.OURS_SYNC), dict(UC.OURS_REPEAT)
_GATE = {"next": [RECOMP, FULL, IMPRESS, OURS_SYNC["next"], OURS["next"], OURS_REPEAT["next"]] + HYPER_CHECK,
         "l15": [FULL, IMPRESS, OURS_SYNC["l15"], OURS["l15"], OURS_REPEAT["l15"]] + HYPER_CHECK}
PHASE_METHODS = {"next": {"gate": list(_GATE["next"]), "dev": list(_GATE["next"]), "main": [RECOMP, FULL, HYPER, OURS["next"]]},
                 "l15": {"gate": list(_GATE["l15"]), "dev": list(_GATE["l15"]), "main": [HYPER, OURS["l15"]]}}
PHASE_IMAGES = {"gate": 4, "dev": 40, "main": 25000}
EXPECTED_REQUESTS = {m: {ph: PHASE_IMAGES[ph] * 3 * len(PHASE_METHODS[m][ph]) for ph in PHASES} for m in MODELS}
MAIN_DISPLAY = {RECOMP: "ReComp", FULL: "FullLoad", IMPRESS: "IMPRESS", HYPER: "HyperInfer", OURS["next"]: "Ours", OURS["l15"]: "Ours"}
VECTOR_FILE = {m: UC.VECTOR_SOURCE[m].name for m in MODELS}
# seconds per request before a phase has measured its own rate (status.json / prerun.json estimate only).
# LLaVA-1.5 main: the rate the run of 2026-11-28 measured over 22,342 images with the same two arms (0.531 s per request);
# LLaVA-NeXT main: that run's development rehearsal (18.1 s per image of 12 requests); gate / dev: the rehearsal's rates.
SECONDS_PER_REQUEST_PRIOR = {"next": {"gate": 1.07, "dev": 1.07, "main": 1.51}, "l15": {"gate": 0.32, "dev": 0.32, "main": 0.531}}
# earlier Ours records with the PyramidKV-style allocation (gate 1: bytes read; reference rows of the report)
L15_PYR_OURS = "llava15_kv_PYR-b20_packed_async"                                   # the Ours arm of the 2026-11-18 run (same token sets, reordered rows)
NEXT_PYR_RUN = ROOT / "runs/llava_next_mtvqa_pyr_20261114T182331Z"                  # LLaVA-NeXT PYR-beta-raw packed, 25,000 images (2026-11-14)
NEXT_PYR_OURS = "ours_prefixstore_kv25_PYR-beta-raw_packed"
STOPPED_RUN = ROOT / "runs/mtvqa_main_v2_20261128T191655Z"                          # stopped 2026-11-29 (Ours allocation changed); its rows are not used


def configure(X):
    """Put this run's tables into a private copy ``X`` of scripts/249 and return its backend class."""
    E1 = X.E1
    X.SCHEMA, X.RUN_PREFIX, X.CONTRACT, X.DRIVER = SCHEMA, RUN_PREFIX, CONTRACT, DRIVER
    assert X.MODELS == MODELS and X.PHASES == PHASES and (X.RECOMP, X.FULL, X.IMPRESS, X.HYPER) == (RECOMP, FULL, IMPRESS, HYPER)
    assert X.HYPER_CHECK == HYPER_CHECK
    X.OURS, X.OURS_REPEAT, X.OURS_SYNC = dict(OURS), dict(OURS_REPEAT), dict(OURS_SYNC)
    X._GATE = {m: list(v) for m, v in _GATE.items()}
    X.PHASE_METHODS = {m: {ph: list(v) for ph, v in pm.items()} for m, pm in PHASE_METHODS.items()}
    X.EXPECTED_REQUESTS = {m: dict(v) for m, v in EXPECTED_REQUESTS.items()}
    X.MAIN_DISPLAY = dict(MAIN_DISPLAY)
    X.VECTOR_FILE = dict(VECTOR_FILE)
    X.SECONDS_PER_REQUEST_PRIOR = SECONDS_PER_REQUEST_PRIOR
    E1.SCHEMA, E1.DRIVER, E1.SECONDS_PER_REQUEST_PRIOR = SCHEMA, DRIVER, SECONDS_PER_REQUEST_PRIOR

    # ---- the swap: right after the harness of a model is loaded, before scripts/249's backend checks its arms
    if not getattr(E1.Backend, "_uniform_swap", False):
        base_init = E1.Backend.__init__

        def init_with_swap(self, model, top, constants=None, expected=None):
            base_init(self, model, top, constants=constants, expected=expected)
            self.names = UC.apply(model, self.M)
            self.kind = self.names["kind"]

        E1.Backend.__init__ = init_with_swap
        E1.Backend._uniform_swap = True

    Base = X.Backend
    atomic_json = X.atomic_json

    class Backend(Base):
        """scripts/249's backend with the uniform Ours arms; its per-image audit, plus the store checks of the uniform gates."""

        def __init__(self, model, top, expected=None):
            super().__init__(model, top, expected=expected)
            arms = self.SRC.ARMS
            a = arms[OURS_SYNC[model]]
            assert a["family"] == "ours" and a["kind"] == self.kind and a["async"] is False
            used = {x for ph in PHASES for x in X.PHASE_METHODS[model][ph]}
            assert not any(UC.PYR_VECTOR[model] in x for x in used), "a PyramidKV-style arm is in this run's tables"

        # helpers of the question-independence stage (scripts/252 stage_qindep)
        def pixel(self, runner, servers, image_path, factory, capture):
            M = self.M
            if self.model == "next":
                return M.pixel_request(runner, servers, image_path, factory, capture)
            return M.normal_request(runner, servers["base"], image_path, factory,
                                    "raster" if capture in M.FULL_KINDS else ("packed" if capture != "none" else "none"),
                                    with_stats=capture == self.NEW_KIND)

        def persist_with(self, runner, servers, result, diag, path, image_id, kind, source, docs):
            M = self.M
            if self.model == "next":
                return M.N.persist(runner, result, diag, path, image_id, kind, source, docs, None)
            return M.persist(runner, servers["base"], result, diag, path, image_id, kind, source, docs, None)

        def audit(self, rows, manifest, config, phase, image_id, artifact=None):
            out = super().audit(rows, manifest, config, phase, image_id, artifact)
            evidence = {}
            if artifact is not None:
                artifact = Path(artifact)
                meta_path = artifact / f"{self.kind}_meta.json"
                if meta_path.exists():
                    meta = json.loads(meta_path.read_text())
                    if meta.get("layer_budget_id") != self.names["vector"] or meta.get("row_order") != "original":
                        out["failures"].append({"check": "ours_store_vector_and_row_order", "kind": self.kind})
                    evidence["counts"] = UC.counts_check(meta)
                    scratch = artifact.parents[3] / "scratch" / phase / image_id / artifact.name
                    if phase in QINDEP_PHASES and (scratch / self.kind).is_dir() and (scratch / "raster").is_dir():
                        t0 = time.perf_counter()
                        evidence["rows_vs_fullload_store"] = UC.packed_rows_equal_raster(scratch / self.kind, scratch / "raster")
                        evidence["rows_vs_fullload_store"]["compare_ms"] = (time.perf_counter() - t0) * 1e3
                    atomic_json(artifact / "uniform_store_check.json", dict(evidence, image_id=image_id, kind=self.kind, vector=self.names["vector"]))
            ours = {OURS[self.model], OURS_SYNC[self.model], OURS_REPEAT[self.model]}
            for r in rows:
                if r["method_id"] in ours and r["turn_id"] > 1:
                    res = r["result"]
                    k = UC.uniform_count(r["N_content"])
                    if (r.get("store_kind") != self.kind or res.get("layer_budget_id") != self.names["vector"] or res.get("layer_budget_sha256") != UC.RATIO_SHA
                            or (res.get("k_per_layer") is not None and [int(x) for x in res["k_per_layer"]] != [k] * UC.NUM_LAYERS)):
                        out["failures"].append({"check": "ours_uniform_request", "dialog_id": r["dialog_id"], "method_id": r["method_id"], "turn_id": r["turn_id"]})
            out["status"] = "PASS" if not out["failures"] else "FAIL"
            out["uniform_store"] = evidence
            out["audit"] = "scripts/249 Backend.audit + scripts/mtvqa_uniform_common"
            return out

    X.Backend = Backend

    def copy_vectors(top, backends):
        """The uniform documents, copied into the run and checked against the existing files."""
        (top / "vectors").mkdir()
        out = {}
        for m in MODELS:
            M = backends[m].M
            target = top / "vectors" / VECTOR_FILE[m]
            shutil.copyfile(UC.VECTOR_SOURCE[m], target)
            budget = UC.budget_entry(m, target)
            assert M.VECTOR == UC.VECTOR[m] == budget["alloc_id"]
            out[m] = {"vector": UC.VECTOR[m], "file": target.name, "file_sha256": UC.VECTOR_FILE_SHA[m], "ratio_sha256": UC.RATIO_SHA,
                      "source": str(UC.VECTOR_SOURCE[m].relative_to(ROOT)), "replaces": UC.PYR_VECTOR[m], "layer_budgets": {UC.VECTOR[m]: budget}}
            if m == "l15":
                counts = M.keep_counts(budget, M.N_VISUAL)
                assert counts == [UC.uniform_count(M.N_VISUAL)] * UC.NUM_LAYERS and sum(2 * k * M.S.ROW_BYTES for k in counts) == M.PACKED_BYTES
                out[m]["rows_per_layer_N576"] = counts
        return out

    X.copy_vectors = copy_vectors
    return Backend


def qindep_path(top, model, phase):
    return Path(top) / "gates" / f"{model}_qindep_{phase}_evidence.json"
