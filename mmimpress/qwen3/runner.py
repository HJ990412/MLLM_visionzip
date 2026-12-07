"""Qwen3-VL-8B-Instruct: model load, prompt, the pixel request and the cache-hit decode.

Every method's turn 1 and every ReComp turn go through ``pixel_request`` (pixels -> ViT ->
DeepStack -> decoder).  A stored-KV request goes through ``mmimpress.qwen3.serve``, which calls
``suffix_inputs`` and ``decode_cached`` here: the suffix is fed with the logical MRoPE positions
it has in the full prompt, the stored keys are post-rotation, and no image token is in the input,
so neither the vision tower nor DeepStack runs (their effect is in the stored K/V).

Timer: a request's clock starts right before the prompt is assembled (``factory()``) and TTFT
ends after the first output token is on the host (``int(argmax)`` + ``cuda.synchronize``).
"""
from __future__ import annotations

import hashlib
import time
from pathlib import Path

import torch

MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"
CHECKPOINT_REVISION = "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
TOKEN_PIXELS = 32 * 32                               # ViT patch 16 x merger 2
MIN_PIXELS = 256 * TOKEN_PIXELS                      # 256-1024 image tokens, the range of the Qwen2.5-VL port
MAX_PIXELS = 1024 * TOKEN_PIXELS
SYSTEM_PROMPT = "You are a helpful assistant. Give concise factual answers."
ANSWER_INSTRUCTION = "Answer using a single word or short phrase."
POSITION_POLICY = "full-prompt-get_rope_index/post-MRoPE-prefix/qwen3-v1"
MAX_NEW_TOKENS = 16
SEED = 1234
CAPTURES = (None, "raster", "packed", "official")


def _ms(t0):
    return (time.perf_counter() - t0) * 1e3


class Qwen3Runner:
    def __init__(self, *, revision=CHECKPOINT_REVISION, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS,
                 max_new_tokens=MAX_NEW_TOKENS):
        self.model_id, self.revision = MODEL_ID, revision
        self.min_pixels, self.max_pixels = int(min_pixels), int(max_pixels)
        self.max_new_tokens = int(max_new_tokens)
        self.model = self.processor = self.device = None
        self.vision_calls = 0

    # ------------------------------------------------------------------ load
    def load(self):
        from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration
        torch.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
                                   bnb_4bit_use_double_quant=True)
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            self.model_id, revision=self.revision, local_files_only=True, quantization_config=quant, dtype=torch.bfloat16,
            device_map="cuda:0", attn_implementation="eager").eval()
        self.processor = AutoProcessor.from_pretrained(self.model_id, revision=self.revision, local_files_only=True,
                                                       min_pixels=self.min_pixels, max_pixels=self.max_pixels)
        self.device = next(self.model.parameters()).device
        if any(p.device.type != "cuda" for p in self.model.parameters()):
            raise RuntimeError("CPU/disk weight offload is forbidden")
        cfg, tc, vc = self.model.config, self.model.config.text_config, self.model.config.vision_config
        if tc._attn_implementation != "eager" or vc._attn_implementation != "eager":
            raise RuntimeError("eager attention is required in the decoder and in the vision tower")
        ip = self.processor.image_processor
        if (ip.min_pixels, ip.max_pixels) != (self.min_pixels, self.max_pixels):
            raise RuntimeError("processor pixel settings were not applied")
        self.image_token_id, self.vision_start_id, self.vision_end_id = cfg.image_token_id, cfg.vision_start_token_id, cfg.vision_end_token_id
        self.merge = int(vc.spatial_merge_size)
        self.num_layers, self.query_heads, self.kv_heads = tc.num_hidden_layers, tc.num_attention_heads, tc.num_key_value_heads
        self.head_dim = getattr(tc, "head_dim", tc.hidden_size // tc.num_attention_heads)
        eos = self.model.generation_config.eos_token_id
        self.eos_ids = {int(x) for x in (eos if isinstance(eos, (list, tuple)) else [eos])}
        self.model.visual.register_forward_pre_hook(lambda *_: setattr(self, "vision_calls", self.vision_calls + 1))
        return self

    @property
    def layers(self):
        return self.model.model.language_model.layers

    def fingerprint(self) -> dict:
        import bitsandbytes as bnb
        import transformers
        tc, vc = self.model.config.text_config, self.model.config.vision_config
        quantized = [n for n, m in self.model.named_modules() if isinstance(m, bnb.nn.Linear4bit)]
        return {"model_id": self.model_id, "checkpoint_revision": self.revision, "transformers": transformers.__version__,
                "torch": torch.__version__, "bitsandbytes": bnb.__version__, "quantization": "NF4 double-quant, compute bfloat16",
                "text_attention": tc._attn_implementation, "vision_attention": vc._attn_implementation,
                "quantized_linear_modules": len(quantized), "decoder_layers": self.num_layers, "query_heads": self.query_heads,
                "kv_heads": self.kv_heads, "head_dim": self.head_dim, "vision_blocks": vc.depth, "vision_heads": vc.num_heads,
                "deepstack_visual_indexes": list(vc.deepstack_visual_indexes), "spatial_merge_size": self.merge,
                "min_pixels": self.min_pixels, "max_pixels": self.max_pixels, "seed": SEED, "decoding": "greedy",
                "max_new_tokens": self.max_new_tokens, "eos_token_ids": sorted(self.eos_ids),
                "gpu": torch.cuda.get_device_name(self.device), "position_policy": POSITION_POLICY}

    # ---------------------------------------------------------------- prompt
    @staticmethod
    def question_text(question):
        return f"{question}\n{ANSWER_INSTRUCTION}"

    def messages(self, question, history=()):
        """System prompt, the image with the first question, then the method's own earlier answers."""
        out = [{"role": "system", "content": SYSTEM_PROMPT}]
        first = history[0][0] if history else question
        out.append({"role": "user", "content": [{"type": "image"}, {"type": "text", "text": self.question_text(first)}]})
        for i, (_, answer) in enumerate(history):
            out.append({"role": "assistant", "content": str(answer)})
            nxt = history[i + 1][0] if i + 1 < len(history) else question
            out.append({"role": "user", "content": self.question_text(nxt)})
        return out

    def chat_text(self, question, history=()):
        return self.processor.apply_chat_template(self.messages(question, history), tokenize=False, add_generation_prompt=True)

    def geometry(self, ids, grid):
        """ids: (1, n) expanded prompt ids; grid: (1, 3)."""
        row = ids[0]
        pos = (row == self.image_token_id).nonzero(as_tuple=True)[0]
        if not pos.numel():
            raise AssertionError("no image token in the prompt")
        v0, n = int(pos[0]), int(pos.numel())
        if not torch.equal(pos, torch.arange(v0, v0 + n)) or tuple(grid.shape) != (1, 3):
            raise AssertionError("this port serves one contiguous image")
        t, h, w = (int(x) for x in grid[0])
        gh, gw = h // self.merge, w // self.merge
        if t != 1 or gh * gw != n or int(row[v0 - 1]) != self.vision_start_id or int(row[v0 + n]) != self.vision_end_id:
            raise AssertionError("unexpected image block")
        return {"v_start": v0, "n_image": n, "prefix_len": v0 + n + 1, "image_grid_thw": [t, h, w], "llm_grid_hw": [gh, gw],
                # MRoPE: the image occupies max(gh, gw) positions; <|vision_end|> is the first text position after it
                "vision_end_position": v0 + max(gh, gw), "suffix_position_start": v0 + max(gh, gw) + 1}

    def positions(self, ids, grid):
        """(3, 1, n) logical MRoPE positions of the full prompt (the model's own function)."""
        pos, _ = self.model.model.get_rope_index(ids, grid, attention_mask=torch.ones_like(ids))
        return pos

    # ---------------------------------------------------------------- decode
    def _rest(self, first, cache, position_start, cache_len):
        """Greedy tokens 2..N after the first one; (ids, finished_at)."""
        dev, toks = self.device, [int(first)]
        while toks[-1] not in self.eos_ids and len(toks) < self.max_new_tokens:
            i = len(toks) - 1
            out = self.model(input_ids=torch.tensor([[toks[-1]]], device=dev),
                             attention_mask=torch.ones((1, cache_len + i + 1), dtype=torch.long, device=dev),
                             position_ids=torch.full((3, 1, 1), position_start + i, dtype=torch.long, device=dev),
                             cache_position=torch.tensor([cache_len + i], device=dev),
                             past_key_values=cache, use_cache=True, return_dict=True, logits_to_keep=1)
            toks.append(int(out.logits[0, -1].argmax()))
        torch.cuda.synchronize(dev)
        return toks, time.perf_counter()

    def answer(self, toks):
        return self.processor.tokenizer.decode(toks, skip_special_tokens=True, clean_up_tokenization_spaces=False).strip()

    @torch.inference_mode()
    def decode_cached(self, cache, suffix_ids, position_start, cache_len):
        """Prefill the suffix on top of ``cache`` (``cache_len`` rows), then finish greedy decoding.

        suffix token j sits at logical position ``position_start + j`` (all three MRoPE axes: text)
        and at cache slot ``cache_len + j``.
        """
        dev = self.device
        n = int(suffix_ids.shape[0])
        pos = torch.arange(position_start, position_start + n, device=dev).view(1, 1, n).expand(3, 1, n)
        t0 = time.perf_counter()
        out = self.model(input_ids=suffix_ids.view(1, n), attention_mask=torch.ones((1, cache_len + n), dtype=torch.long, device=dev),
                         position_ids=pos, cache_position=torch.arange(cache_len, cache_len + n, device=dev),
                         past_key_values=cache, use_cache=True, return_dict=True, logits_to_keep=1)
        first = int(out.logits[0, -1].argmax())
        torch.cuda.synchronize(dev)
        first_at = time.perf_counter()
        toks, finished = self._rest(first, cache, position_start + n, cache_len + n)
        return toks, {"first_token_at": first_at, "finished_at": finished, "prefill_ms": (first_at - t0) * 1e3,
                      "decode_ms": (finished - first_at) * 1e3}

    def suffix_inputs(self, meta, question, history=()):
        """Chat text -> the token ids after ``<|vision_end|>`` (no pixels, no vision tower).

        Returns (suffix ids on the device, prompt text, collapsed prompt ids).  The ids up to and
        including ``<|vision_end|>`` must be the stored prefix with the image block collapsed.
        """
        text = self.chat_text(question, history)
        ids = self.processor.tokenizer(text, return_tensors="pt")["input_ids"][0]
        ends = (ids == self.vision_end_id).nonzero(as_tuple=True)[0]
        if ends.numel() != 1:
            raise AssertionError("expected one <|vision_end|> in the chat text")
        e = int(ends[0])
        v0 = int(meta["v_token_start"])
        prefix = meta["prefix_input_ids"]
        if ids[:e + 1].tolist() != list(prefix[:v0]) + [self.image_token_id, prefix[-1]]:
            raise ValueError("chat-template prefix ids differ from the stored prefix")
        suffix = ids[e + 1:]
        if not suffix.numel():
            raise AssertionError("empty suffix")
        return suffix.to(self.device), text, ids.tolist()

    # ----------------------------------------------------------------- pixel
    @torch.inference_mode()
    def pixel_request(self, image_path, factory, capture=None):
        """One request from pixels.  ``factory() -> (question, history)``.

        capture   None | "raster" | "packed" | "official": after generation (outside TTFT and
                  E2E) the prefix K/V of this request's prefill is cloned for a store; "packed"
                  also reads the image-only importance from the vision tower, "official" the
                  turn-1 attention statistics from the decoder -- both from this forward.
        """
        from PIL import Image
        if capture not in CAPTURES:
            raise ValueError(capture)
        dev = self.device
        calls0 = self.vision_calls
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        question, history = factory()
        text = self.chat_text(question, history)
        t1 = time.perf_counter()
        with Image.open(image_path) as im:
            image = im.convert("RGB")
        t2 = time.perf_counter()
        enc = self.processor(text=[text], images=[image], return_tensors="pt")
        ids_cpu, grid = enc["input_ids"], enc["image_grid_thw"]
        g = self.geometry(ids_cpu, grid)
        pos_cpu = self.positions(ids_cpu, grid)
        t3 = time.perf_counter()
        n = int(ids_cpu.shape[1])
        vcap = scap = None
        if capture == "packed":
            from .vision import VisionScoreCapture
            vcap = VisionScoreCapture(self.model).__enter__()
        elif capture == "official":
            from .serve import Turn1Stats
            scap = Turn1Stats(g["v_start"], g["n_image"] + 1).__enter__()
        try:
            out = self.model(input_ids=ids_cpu.to(dev), attention_mask=enc["attention_mask"].to(dev),
                             pixel_values=enc["pixel_values"].to(dev), image_grid_thw=grid.to(dev),
                             position_ids=pos_cpu.to(dev), cache_position=torch.arange(n, device=dev),
                             use_cache=True, return_dict=True, logits_to_keep=1)
            first = int(out.logits[0, -1].argmax())
            torch.cuda.synchronize(dev)
            first_at = time.perf_counter()
        finally:
            for cap in (vcap, scap):
                if cap is not None:
                    cap.__exit__(None, None, None)
        cache = out.past_key_values
        toks, finished = self._rest(first, cache, int(pos_cpu.max()) + 1, n)
        result = {"answer": self.answer(toks), "first_token_id": toks[0], "generated_token_ids": toks,
                  "request_started_at_s": t0, "first_token_at_s": first_at, "request_finished_at_s": finished,
                  "ttft_ms": (first_at - t0) * 1e3, "request_e2e_ms": (finished - t0) * 1e3,
                  "timing_ms": {"prompt_text": (t1 - t0) * 1e3, "image_file_decode": (t2 - t1) * 1e3,
                                "processor_and_positions": (t3 - t2) * 1e3, "prefill": (first_at - t3) * 1e3,
                                "decode": (finished - first_at) * 1e3},
                  "vision_forward_count": self.vision_calls - calls0, "prompt": text, "input_token_count": n,
                  "prompt_ids_collapsed": ids_cpu[0, :g["v_start"] + 1].tolist() + ids_cpu[0, g["v_start"] + g["n_image"]:].tolist(),
                  "geometry": g, "N_image": g["n_image"], "capture": None}
        if int(pos_cpu[0, 0, g["prefix_len"] - 1]) != g["vision_end_position"] or (
                n > g["prefix_len"] and int(pos_cpu[0, 0, g["prefix_len"]]) != g["suffix_position_start"]):
            raise AssertionError("MRoPE position formula differs from get_rope_index")
        if capture is not None:
            c0 = time.perf_counter()
            p = g["prefix_len"]
            layers = [(layer.keys[:, :, :p].clone(), layer.values[:, :, :p].clone()) for layer in cache.layers]
            torch.cuda.synchronize(dev)
            cap = {"kind": capture, "layers": layers, "v_start": g["v_start"], "n_image": g["n_image"],
                   "prefix_ids": ids_cpu[0, :p].tolist(), "geometry": g, "clone_ms": _ms(c0),
                   "prefix_positions": pos_cpu[:, 0, :p].tolist(), "rows": n,
                   "suffix_ids_sha256": hashlib.sha256(str(ids_cpu[0, p:].tolist()).encode()).hexdigest()}
            if vcap is not None:
                if vcap.calls != 1 or vcap.scores.numel() != g["n_image"]:
                    raise AssertionError("vision importance capture did not see exactly one image")
                cap.update(scores=vcap.scores, score_ms=vcap.seconds * 1e3, score_patches=vcap.patches)
            if scap is not None:
                prefix_rows, order_scores = scap.result()
                if prefix_rows.shape[0] != self.num_layers or scap.rows != n:
                    raise AssertionError("turn-1 attention capture is incomplete")
                cap.update(prefix_rows=prefix_rows, order_scores=order_scores, stats_ms=scap.seconds * 1e3, stats_calls=scap.calls)
            result["capture"] = cap
        return result

    def image_sha256(self, image_path):
        return hashlib.sha256(Path(image_path).read_bytes()).hexdigest()
