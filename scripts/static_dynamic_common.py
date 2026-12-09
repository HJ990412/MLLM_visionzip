"""Shared pieces of the static-vs-dynamic identification experiment (scripts/280-282).

Contract: docs/static_vs_dynamic_contract.md.

``Backend`` wraps the two existing MT-GQA harnesses, loaded unmodified:
  LLaVA-NeXT-7B  scripts/222_eval_mt_gqa_main_v2.py   (official tokenisation; README 47 / 52)
  LLaVA-1.5-7B   scripts/206_eval_llava15_mt_gqa_main.py (README 45 / 53)
and gives one interface for: model loading, the prompt of a request, the turn-1 pixel request
(with the captures this experiment adds), the suffix ids of a stored request, the visual-token
layout, the VisionZip image-only order, scoring, and the recorded rows of the earlier main runs.
"""
from __future__ import annotations

import gzip
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mmimpress import static_dynamic as SD  # noqa: E402

MODELS = ("l15", "next")
LABEL = {"next": "LLaVA-NeXT-7B", "l15": "LLaVA-1.5-7B"}
MODEL_DIR = {"next": "llava_next", "l15": "llava15"}
BACKEND_SCRIPT = {"next": "222_eval_mt_gqa_main_v2.py", "l15": "206_eval_llava15_mt_gqa_main.py"}
# recorded main runs: FullLoad rows (README 47 v2 / 45) and Ours = uniform 25 % rows (README 52 / 53)
FULL_REF = {"next": ROOT / "runs/mt_gqa_main_v2_20261124T051939Z", "l15": ROOT / "runs/llava15_mt_gqa_main_20261120T165001Z"}
OURS_REF = {"next": ROOT / "runs/ours_uniform_mtgqa_next_20261129T154231Z/llava_next",
            "l15": ROOT / "runs/ours_uniform_mtgqa_l15_20261129T154231Z/llava15"}
FULL = "fullload_async"
OURS_ARM = {"next": "ours_origorder_kv25_U_packed_async", "l15": "llava15_kv_U25_origorder_packed_async"}
README_SECTION = {"next": {"full": 47, "ours": 52}, "l15": {"full": 45, "ours": 53}}
PHASES = ("gate", "dev", "main")
SEED = 1234


def load_script(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(value, indent=1, allow_nan=False))
    os.replace(tmp, path)


def utc(t=None):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t))


# ------------------------------------------------------------ recorded rows
def recorded_rows(folder, image_id, method):
    """{(dialog_id, turn): row} of one method from a committed image of an earlier main run."""
    base = Path(folder) / "main" / "images" / image_id
    commit = json.loads((base / "COMMITTED.json").read_text())
    out = {}
    with gzip.open(base / commit["attempt_id"] / "raw.jsonl.gz", "rt") as f:
        for line in f:
            r = json.loads(line)
            if r["method_id"] == method:
                out[(r["dialog_id"], int(r["turn_id"]))] = {"generated_token_ids": list(r["generated_token_ids"]), "prediction": r["prediction"],
                                                            "score": float(r["score"]), "suffix_input_ids": r.get("suffix_input_ids")}
    return out


# ================================================================== backend
class Backend:
    def __init__(self, model):
        assert model in MODELS
        self.model = model
        M = self.M = load_script(f"_static_dynamic_backend_{model}", BACKEND_SCRIPT[model])
        self.QA = M.QA
        self.config = json.loads((FULL_REF[model] / "config.json").read_text())
        assert self.config["cpu_threads"] == 2 and self.config.get("max_new_tokens", 16) == 16
        if model == "next":
            self.TOK = M.TOK
            assert self.config["phases"]["main"]["tokenization"] == M.TOK.TOKENIZATION_OFFICIAL
        assert M.ARMS[FULL]["family"] == "fullload" and M.ARMS[FULL]["kind"] == "raster"

    # ---------------------------------------------------------------- model
    def load(self):
        """The loading sequence of the reference main run (seed, threads, warm-up)."""
        M = self.M
        if self.model == "next":
            runner, servers = M.load_model({"cpu_threads": self.config["cpu_threads"]})
        else:
            torch.set_num_threads(self.config["cpu_threads"]); torch.manual_seed(SEED); np.random.seed(SEED)
            torch.set_grad_enabled(False)
            runner, servers, _ = M.load_servers()
        assert servers["base"].max_new_tokens == 16
        return runner, servers

    def manifest(self):
        m = json.loads((FULL_REF[self.model] / "manifest.json").read_text())
        assert len(m["dialogues"]) == 4061 and len(m["phase_images"]["main"]) == 398
        assert len(m["phase_images"]["gate"]) == 4 and len(m["phase_images"]["dev"]) == 40
        return m

    # --------------------------------------------------------------- prompt
    def prompt(self, dialog, turn, history_rows, label=FULL):
        """(prompt, tokenizer input, history).  ``history_rows``: {turn: row} of the answers placed in the history
        (``label`` = their ``method_id``).  The prompt builders are those of the main runs."""
        M = self.M
        rows = {t: dict(r, method_id=label) for t, r in history_rows.items()}
        if self.model == "next":
            prompt, history, _ = M.H1.prompt_factory([label], dialog, turn, label, rows)
            return prompt, M.TOK.tokenizer_input(prompt, M.TOK.TOKENIZATION_OFFICIAL), history
        prompt, history, _ = M.S.prompt_factory([label], dialog, turn, label, rows)
        return prompt, prompt, history

    def suffix_ids(self, runner, text):
        tokenized = runner.processor.tokenizer(text, return_tensors="pt")
        return self.QA._suffix_from_tokenized(runner, tokenized).to(runner.model.device), tokenized["input_ids"][0].tolist()

    def official_ids_ok(self, runner, prompt, path_ids):
        """LLaVA-NeXT: the ids of the request equal the original-LLaVA token ids (the check of scripts/222)."""
        if self.model != "next":
            return None
        TOK = self.TOK
        collapsed = TOK.collapse_image(list(path_ids), runner.image_token_id)
        return collapsed == TOK.official_token_ids(self.M.tokenizers()[1], prompt)

    # -------------------------------------------------------- pixel request
    def load_image(self, path):
        from PIL import Image
        with Image.open(path) as im:
            image = im.convert("RGB"); image.load()
        return image

    def pixel(self, runner, server, image_path, text, *, keep_cache=False, saliency=False, attention=True):
        """The turn-1 pixel request of the main runs (``normal_request``: processor, ``Server.recompute``), with
        read-only captures: the CLIP saliency (``saliency``), the generated cache (``keep_cache``) and the
        attention column sums (``attention``)."""
        from contextlib import ExitStack
        from mmimpress.piggyback import VisionForwardCapture
        vision = VisionForwardCapture(runner, capture_saliency=bool(saliency))
        image = self.load_image(image_path)
        enc, _ = self.QA._combined_processor(runner, image, text)
        v0, vn = runner.visual_span(enc["input_ids"])
        cap = SD.AttentionColumns(v0, vn) if attention else None
        with vision, ExitStack() as stack:
            if cap is not None:
                stack.enter_context(cap)
            result = server.recompute(runner.to_device(enc), return_past_key_values=bool(keep_cache))
        assert vision.call_count == 1
        return result, {"enc": enc, "v_start": int(v0), "v_num": int(vn), "vision": vision, "attention": cap}

    # ------------------------------------------------------------- geometry
    def separators(self, runner, enc, v_num):
        if self.model == "next":
            size = [int(x) for x in torch.as_tensor(enc["image_sizes"][0]).reshape(-1)]
            _base, _h, _w, newline = runner.anyres_layout(size, v_num)
            return [int(i) for i in newline]
        _base, sep = runner.flat_layout(v_num)
        assert sep == []
        return []

    def image_order(self, runner, vision, enc, v_num, separators):
        """The VisionZip image-only order of Ours (stored -> original; content tokens first)."""
        from mmimpress.cvpr25 import anyres_token_scores, visionzip_repack_order
        scores = vision.result_cpu()
        if self.model == "next":
            size = [int(x) for x in torch.as_tensor(enc["image_sizes"][0]).reshape(-1)]
            base = runner.anyres_layout(size, v_num)[0]
            token_scores = anyres_token_scores(runner, torch.as_tensor(scores).float().cpu(), size, v_num, base_side=base)
        else:
            from mmimpress.llava15.store import token_scores_from_capture
            token_scores = token_scores_from_capture(scores)
        order = visionzip_repack_order(token_scores, separators)
        n_content = v_num - len(separators)
        assert len(order) == v_num and sorted(order) == list(range(v_num)) and order[n_content:] == sorted(separators)
        return [int(i) for i in order[:n_content]]

    def memory_prefix(self, runner, result, diag):
        from mmimpress.piggyback import cache_layers
        layers = cache_layers(result["captured_past_key_values"])
        sep = self.separators(runner, diag["enc"], diag["v_num"])
        mem = SD.MemoryPrefix(layers, diag["v_start"], diag["v_num"], sep, runner.model.device)
        mem.prefix_input_ids = diag["enc"]["input_ids"][0][:mem.meta["prefix_len"]].tolist()
        return mem

    def score(self, prediction, gold):
        return float(self.M.strict_score(prediction, gold))
