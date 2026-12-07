"""The Qwen3-VL port (``mmimpress/qwen3``): stores, GQA probe path, selectors.

Contract: docs/qwen3_mtgqa_contract.md.

Everything runs on a tiny *real* Qwen3 text decoder (``Qwen3VLTextModel``: 3 layers, 8 query
heads, 2 KV heads, per-head q/k RMSNorm, interleaved MRoPE) on the CPU in bfloat16, so the
grouped-query mapping, the q/k normalisation and the rotary step are the model's own.

  * the selector's probe path (KV head 0's key from the sidecar, query heads 0, 1, 2) against the
    attention the model's own arithmetic gives for those heads over the whole KV (``repeat_kv``);
  * with ``IMPRESS_OFFICIAL_REPO`` set (the public HyperInfer checkout, commit 91df7a2), the
    selection against the public ``_sele_important_tokens`` on the same matrix -- as
    ``tests/test_impress_official.py`` does for the LLaVA port;
  * HyperInfer: prefetch off == IMPRESS, prefetch on == IMPRESS, no read starts after the stop,
    100 % retention == the FullLoad loader on the same store, unread rows are never used;
  * the three store kinds read back bit for bit; Ours' rows == the FullLoad store's rows.

    IMPRESS_OFFICIAL_REPO=/path/to/HyperInfer python -m unittest tests.test_qwen3_port
"""
from __future__ import annotations

import math
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import transformers.models.qwen3_vl.modeling_qwen3_vl as mq  # noqa: E402
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig  # noqa: E402

from mmimpress import hyperinfer as h1  # noqa: E402
from mmimpress import hyperinfer_v2 as h2  # noqa: E402
from mmimpress import impress_official as io_  # noqa: E402
from mmimpress.qwen3 import serve  # noqa: E402
from mmimpress.qwen3 import store as S  # noqa: E402
from mmimpress.qwen3 import vision as V  # noqa: E402
from mmimpress.qwen3.runner import Qwen3Runner  # noqa: E402
from mmimpress.store import ChunkReader, IOCounter, load_meta  # noqa: E402

OFFICIAL = os.environ.get("IMPRESS_OFFICIAL_REPO")
QH, KVH, HD, LAYERS, HID = 8, 2, 8, 3, 64
V0, GH, GW = 4, 10, 15
N = GH * GW                      # 150 image tokens -> 3 chunks of 64, k = ceil(37.5) = 38
P = V0 + N + 1                   # [text | image | vision_end]


def tiny_model(seed=0):
    cfg = Qwen3VLTextConfig(vocab_size=64, hidden_size=HID, intermediate_size=96, num_hidden_layers=LAYERS,
                            num_attention_heads=QH, num_key_value_heads=KVH, head_dim=HD, max_position_embeddings=1024,
                            rope_scaling={"mrope_section": [2, 1, 1], "rope_type": "default", "type": "default"},
                            attn_implementation="eager")
    torch.manual_seed(seed)
    return cfg, mq.Qwen3VLTextModel(cfg).eval().to(torch.bfloat16)


def positions(n_suffix):
    """(3, 1, P + n_suffix) MRoPE positions: text, a GH x GW image, vision_end, then the suffix."""
    t = torch.arange(V0).view(1, V0).expand(3, V0)
    img = torch.stack([torch.full((N,), V0), V0 + torch.arange(N) // GW, V0 + torch.arange(N) % GW])
    end = V0 + max(GH, GW)
    tail = (end + torch.arange(1 + n_suffix)).view(1, -1).expand(3, -1)
    return torch.cat([t, img, tail], dim=1).view(3, 1, P + n_suffix)


class World:
    """Turn 1 on the tiny decoder -> the three stores; then requests on those stores."""

    def __init__(self, td, seed=0, n1=6, n2=7):
        self.td = Path(td)
        self.cfg, self.model = tiny_model(seed)
        g = torch.Generator().manual_seed(seed + 1)
        self.n1, self.n2 = n1, n2
        self.prefix_x = torch.randn(1, P, HID, generator=g).to(torch.bfloat16)
        self.s1 = torch.randn(1, n1, HID, generator=g).to(torch.bfloat16)
        self.s2 = torch.randn(1, n2, HID, generator=g).to(torch.bfloat16)
        self.scores = torch.rand(N, generator=g)
        n = P + n1
        with torch.inference_mode():
            with serve.Turn1Stats(V0, N + 1) as cap:
                out = self.model(inputs_embeds=torch.cat([self.prefix_x, self.s1], dim=1), position_ids=positions(n1),
                                 attention_mask=torch.ones(1, n, dtype=torch.long), cache_position=torch.arange(n),
                                 use_cache=True, output_attentions=True, return_dict=True)
        self.attn1 = [a[0].float() for a in out.attentions]                       # (QH, n, n) per layer
        self.kv = [(layer.keys[:, :, :P].clone(), layer.values[:, :, :P].clone()) for layer in out.past_key_values.layers]
        self.prefix_rows, self.order_scores = cap.result()
        self.cap = cap
        ids = list(range(P))
        extra = {"suffix_position_start": V0 + max(GH, GW) + 1, "image_grid_thw": [1, 2 * GH, 2 * GW]}
        self.raster = S.write_raster_store(self.td / "raster", self.kv, V0, N, ids, query_heads=QH, extra=extra)
        self.official = S.write_official_store(self.td / "official", self.kv, V0, N, ids, self.prefix_rows,
                                               self.order_scores, query_heads=QH, extra=extra)
        self.packed = S.write_packed_store(self.td / "packed", self.kv, V0, N, ids, self.scores, query_heads=QH, extra=extra)
        self.runner = SimpleNamespace(layers=self.model.layers)

    # ---------------------------------------------------------------- requests
    def forward(self, cache, rows, hooks=()):
        n = self.n2
        with torch.inference_mode():
            out = self.model(inputs_embeds=self.s2, position_ids=positions(n)[:, :, P:],
                             attention_mask=torch.ones(1, rows + n, dtype=torch.long),
                             cache_position=torch.arange(rows, rows + n), past_key_values=cache, use_cache=True,
                             return_dict=True)
            # one decoding step: nothing may be loaded or selected any more
            self.model(inputs_embeds=self.s2[:, :1], position_ids=torch.full((3, 1, 1), int(positions(n).max()) + 1),
                       attention_mask=torch.ones(1, rows + n + 1, dtype=torch.long),
                       cache_position=torch.arange(rows + n, rows + n + 1), past_key_values=cache, use_cache=True,
                       return_dict=True)
        return out.last_hidden_state.clone()

    def run(self, kind="impress", executor=None, guard=False, hold=None, **kw):
        """One request on the official store.  Returns selector, counter, output, layer inputs, cache."""
        serve.BIAS.clear()
        ctx = S.KVContext(self.td / "official", torch.device("cpu"), self.cfg)
        counter = IOCounter()
        seen = {}

        def grab(li):
            def hook(module, args, kwargs):
                if li not in seen:
                    h = args[0] if args else kwargs["hidden_states"]
                    seen[li] = (h.clone(), kwargs["position_embeddings"])
            return hook

        handles = [layer.register_forward_pre_hook(grab(li), with_kwargs=True) for li, layer in enumerate(self.model.layers)]
        own = executor is None
        if own:
            from concurrent.futures import ThreadPoolExecutor
            executor = ThreadPoolExecutor(max_workers=1)
        try:
            if kind == "impress":
                sel = serve.Qwen3ImpressSelector(self.runner, ctx, counter=counter, prefetch="next_layer",
                                                 prefetch_executor=executor, **kw)
            else:
                cls = serve.Qwen3HyperInferSelector
                if hold is not None:
                    cls = type("Held", (cls,), {"_before_stop": lambda self_, li, job: hold(job)})
                on = kw.get("kv_prefetch", "async") != "off"
                sel = cls(self.runner, ctx, position_maps=h2.position_maps_for(ctx) if on else None, counter=counter,
                          prefetch_executor=executor, **kw)
            cache = ctx.cache.new_request()
            g = None
            if guard:
                h1.poison_visual_rows(ctx.cache, ctx.meta)
                g = serve.UnreadRowGuard(ctx.meta).__enter__()
            try:
                with sel:
                    out = self.forward(cache, P)
            finally:
                if g is not None:
                    g.__exit__(None, None, None)
        finally:
            for h in handles:
                h.remove()
            if own:
                executor.shutdown(wait=True)
        bias = {li: serve.BIAS[li].clone() for li in sorted(serve.BIAS)}
        serve.BIAS.clear()
        k = [t.clone() for t in ctx.cache.k]
        v = [t.clone() for t in ctx.cache.v]
        ctx.close()
        return SimpleNamespace(sel=sel, counter=counter, out=out, seen=seen, bias=bias, k=k, v=v, guard=g, meta=load_meta(self.td / "official"))

    def whole_matrix(self, li, seen):
        """Probe query heads' attention of the whole sequence in ORIGINAL token order: turn-1 rows
        for the prefix, and for the suffix rows the model's own arithmetic over every KV head."""
        h, (cos, sin) = seen[li]
        layer = self.model.layers[li]
        attn = layer.self_attn
        n = h.shape[1]
        with torch.inference_mode():
            hn = layer.input_layernorm(h)
            q = attn.q_norm(attn.q_proj(hn).view(1, n, -1, HD)).transpose(1, 2)
            k = attn.k_norm(attn.k_proj(hn).view(1, n, -1, HD)).transpose(1, 2)
            q, k = mq.apply_rotary_pos_emb(q, k, cos, sin)
            keys = mq.repeat_kv(torch.cat([self.kv[li][0], k], dim=2), attn.num_key_value_groups)   # (1, QH, P + n, hd)
            logits = torch.matmul(q, keys.transpose(2, 3)) * attn.scaling
            idx = torch.arange(n)
            logits[:, :, :, P:] = logits[:, :, :, P:].masked_fill(idx.view(1, n) > idx.view(n, 1), float("-inf"))
            w = torch.softmax(logits, dim=-1, dtype=torch.float32)[0]
        whole = torch.zeros(3, P + n, P + n)
        whole[:, :P, :P] = self.attn1[li][:3, :P, :P]
        whole[:, P:] = w[:3]
        return whole


def _sets(indices):
    return [set(int(i) for i in row) for row in indices]


def _public_device():
    from test_impress_official import _device
    return _device()


# ============================================================== pure functions
class PureTests(unittest.TestCase):
    def test_keep_count_is_ceil(self):
        for n in (1, 3, 4, 5, 260, 282, 300, 320, 399, 400, 1024):
            self.assertEqual(S.keep_count(n), math.ceil(0.25 * n))
            self.assertEqual(S.keep_count(n), io_.keep_count(n))
        self.assertEqual(S.keep_count(7, 1.0), 7)

    def test_grouped_query_mapping(self):
        self.assertEqual(S.kv_head_of_query_head(32, 8), [h // 4 for h in range(32)])
        self.assertEqual(S.probe_key_heads(32, 8), ([0], [0, 0, 0]))
        self.assertEqual(S.probe_key_heads(8, 8), ([0, 1, 2], [0, 1, 2]))          # no grouping: one key per probe head
        self.assertEqual(S.probe_key_heads(8, 4), ([0, 1], [0, 0, 1]))
        with self.assertRaises(ValueError):
            S.kv_head_of_query_head(10, 4)

    def test_repeat_kv_gives_the_same_mapping(self):
        keys = torch.arange(KVH, dtype=torch.float32).view(1, KVH, 1, 1).expand(1, KVH, 3, 2)
        rep = mq.repeat_kv(keys, QH // KVH)
        self.assertEqual([int(rep[0, h, 0, 0]) for h in range(QH)], S.kv_head_of_query_head(QH, KVH))

    def test_selection_is_topk_in_original_order_with_lower_index_on_ties(self):
        scores = torch.tensor([0.1, 0.9, 0.5, 0.9, 0.5, 0.0, 0.5, 0.3])
        self.assertEqual(S.stable_order(scores)[:5], [1, 3, 2, 4, 6])
        self.assertEqual(S.select_original_order(scores), [1, 3])
        self.assertEqual(S.select_original_order(scores, 0.5), [1, 2, 3, 4])
        with self.assertRaises(ValueError):
            S.stable_order(torch.tensor([0.0, float("nan")]))

    def test_bf16_bits_survive_the_16_bit_container(self):
        g = torch.Generator().manual_seed(0)
        t = (torch.randn(5, 3, 8, generator=g) * 50).to(torch.bfloat16)
        t[0, 0, 0], t[0, 0, 1] = float("inf"), -0.0
        a = S.bf16_to_numpy(t)
        self.assertEqual(a.dtype, np.float16)
        back = S.bits_to_bf16(torch.from_numpy(a.copy()))
        self.assertEqual(back.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(back.view(torch.int16), t.view(torch.int16)))
        self.assertTrue(torch.equal(S.bits_to_bf16(a).view(torch.int16), t.view(torch.int16)))
        with self.assertRaises(TypeError):
            S.bf16_to_numpy(t.float())

    def test_vision_scores(self):
        g = torch.Generator().manual_seed(1)
        w = torch.rand(4, 12, 12, generator=g)
        got = V.merge_group_scores(V.received_attention(w), 2)
        want = torch.stack([w[:, :, 4 * i:4 * i + 4].sum(1).mean(0).mean() for i in range(3)])
        torch.testing.assert_close(got, want)
        with self.assertRaises(ValueError):
            V.merge_group_scores(torch.rand(10), 2)

    def test_vision_capture_reads_only_the_last_block(self):
        g = torch.Generator().manual_seed(2)
        blocks = [SimpleNamespace(attn=SimpleNamespace(name=i)) for i in range(3)]
        visual = SimpleNamespace(blocks=blocks, spatial_merge_size=2, config=SimpleNamespace(_attn_implementation="eager"))
        weights = {i: torch.rand(1, 4, 16, 16, generator=g) for i in range(3)}
        prev = mq.eager_attention_forward
        mq.eager_attention_forward = lambda module, *a, **kw: ("out", weights[module.name])
        try:
            cap = V.VisionScoreCapture(SimpleNamespace(visual=visual))
            with cap:
                for b in blocks:
                    self.assertEqual(mq.eager_attention_forward(b.attn, None, None, None, None)[0], "out")
            self.assertEqual((cap.calls, cap.patches), (1, 16))
            torch.testing.assert_close(cap.scores, V.merge_group_scores(V.received_attention(weights[2][0]), 2))
            with self.assertRaises(RuntimeError):
                cap.__enter__()
        finally:
            mq.eager_attention_forward = prev

    def test_runner_geometry_and_chat_turns(self):
        r = Qwen3Runner()
        r.image_token_id, r.vision_start_id, r.vision_end_id, r.merge = 9, 7, 8, 2
        ids = torch.tensor([[1, 2, 7] + [9] * 12 + [8, 3, 4]])
        g = r.geometry(ids, torch.tensor([[1, 6, 8]]))                # 3 x 4 image tokens
        self.assertEqual((g["v_start"], g["n_image"], g["prefix_len"]), (3, 12, 16))
        self.assertEqual((g["vision_end_position"], g["suffix_position_start"]), (3 + 4, 3 + 5))
        with self.assertRaises(AssertionError):
            r.geometry(ids, torch.tensor([[1, 6, 6]]))
        msgs = r.messages("q3", [("q1", "a1"), ("q2", "a2")])
        self.assertEqual([m["role"] for m in msgs], ["system", "user", "assistant", "user", "assistant", "user"])
        self.assertEqual(msgs[1]["content"][0], {"type": "image"})
        self.assertTrue(msgs[1]["content"][1]["text"].startswith("q1\n"))
        self.assertEqual((msgs[2]["content"], msgs[4]["content"]), ("a1", "a2"))
        self.assertTrue(msgs[5]["content"].startswith("q3\n"))


# ====================================================================== stores
class StoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._td = tempfile.TemporaryDirectory()
        cls.w = World(cls._td.name)

    @classmethod
    def tearDownClass(cls):
        cls._td.cleanup()

    def bits(self, t):
        return t.contiguous().view(torch.int16)

    def test_turn1_statistics_are_the_models_own_attention(self):
        w = self.w
        self.assertEqual(w.cap.calls, LAYERS)
        for li in range(LAYERS):
            a = w.attn1[li]
            torch.testing.assert_close(w.prefix_rows[li], a[:3, :P, V0:P].sum(1))          # query heads 0, 1, 2
            torch.testing.assert_close(w.order_scores[li], a[:, :, V0:P].sum((0, 1)))       # every head, every row

    def test_raster_store_reads_back_bit_for_bit(self):
        w, m = self.w, self.w.raster
        self.assertEqual((m["num_heads"], m["query_heads"], m["v_token_num"], m["newline_idx"], m["n_spatial"]), (KVH, QH, N + 1, [N], N))
        self.assertEqual(m["bytes_visual_kv"], LAYERS * 2 * (N + 1) * KVH * HD * 2)
        ctx = S.KVContext(w.td / "raster", torch.device("cpu"), w.cfg)
        cache = ctx.cache.new_request()
        for li in range(LAYERS):
            for kind in ("k", "v"):
                ctx.cache.write_full(li, kind, ctx.reader.read_full(li, kind))
        for li, layer in enumerate(cache.layers):
            self.assertTrue(torch.equal(self.bits(layer.keys), self.bits(w.kv[li][0])))
            self.assertTrue(torch.equal(self.bits(layer.values), self.bits(w.kv[li][1])))
        ctx.close()

    def test_official_store_layout(self):
        w, m = self.w, self.w.official
        io_.validate_official_store(m)
        self.assertEqual((m["probe_heads"], m["probe_query_heads"], m["probe_key_kv_heads"], m["probe_key_column_of_probe_head"]),
                         (3, [0, 1, 2], [0], [0, 0, 0]))
        vn = N + 1
        reader = ChunkReader(w.td / "official", m, drop_cache=False)
        for li in range(LAYERS):
            order = m["order"][li]
            self.assertEqual(order, io_.layer_order(w.order_scores[li], [N]))
            self.assertEqual(order[0], N)                                    # vision_end first, always loaded
            scores = w.order_scores[li][torch.tensor(order[1:])]
            self.assertTrue(bool((scores[:-1] >= scores[1:]).all()))
            idx = torch.tensor(order)
            for kind, ref in (("k", w.kv[li][0]), ("v", w.kv[li][1])):
                block = S.bits_to_bf16(reader.read_full(li, kind))           # (vn, KVH, hd), stored order
                want = ref[0, :, V0:P].permute(1, 0, 2)[idx]
                self.assertTrue(torch.equal(self.bits(block), self.bits(want)))
            counter = IOCounter()
            keys, rows = S.read_probe_block(reader, li, counter)
            self.assertEqual(tuple(keys.shape), (vn, 1, HD))                 # ONE KV head for the three probe heads
            self.assertTrue(torch.equal(self.bits(S.bits_to_bf16(keys))[:, 0], self.bits(w.kv[li][0][0, 0, V0:P][idx])))
            self.assertTrue(torch.equal(rows, w.prefix_rows[li][:, idx]))
            self.assertEqual(counter.summary()["bytes"], vn * HD * 2 + 3 * vn * 4)
            self.assertEqual(S.probe_block_bytes(m), (vn * HD * 2, 3 * vn * 4))
            self.assertEqual((w.td / "official" / f"layer_{li:02d}" / "probe_k.bin").stat().st_size, vn * HD * 2 + 3 * vn * 4)
        reader.close()

    def test_packed_store_is_k_rows_in_original_order_plus_vision_end(self):
        w, m = self.w, self.w.packed
        k = math.ceil(0.25 * N)
        sel = m["selected_original_indices"]
        self.assertEqual((m["k_keep"], m["k_per_layer"], len(sel)), (k, [k] * LAYERS, k))
        self.assertEqual(sel, sorted(sel))
        self.assertEqual(set(sel), set(torch.topk(w.scores, k).indices.tolist()))
        self.assertEqual((w.td / "packed" / S.PACKED_NAME).stat().st_size, LAYERS * 2 * KVH * (k + 1) * HD * 2)
        self.assertFalse(m["layout_uses_dataset_question"])
        ctx = S.PackedContext(w.td / "packed", torch.device("cpu"), w.cfg)
        counter = IOCounter()
        ctx.read_all(counter)
        self.assertEqual((counter.summary()["preads"], counter.summary()["bytes"]), (1, m["packed_total_bytes"]))
        cache, rows = ctx.assemble()
        self.assertEqual(rows, V0 + k + 1)
        keep = list(range(V0)) + [V0 + i for i in sel] + [V0 + N]
        raster = ChunkReader(w.td / "raster", w.raster, drop_cache=False)
        for li, layer in enumerate(cache.layers):
            self.assertTrue(torch.equal(self.bits(layer.keys), self.bits(w.kv[li][0][:, :, keep])))
            self.assertTrue(torch.equal(self.bits(layer.values), self.bits(w.kv[li][1][:, :, keep])))
            for kind, t in (("k", layer.keys), ("v", layer.values)):          # == the FullLoad store's rows of the same tokens
                block = S.bits_to_bf16(raster.read_full(li, kind))[sel + [N]].permute(1, 0, 2)
                self.assertTrue(torch.equal(self.bits(t[0, :, V0:]), self.bits(block)))
        raster.close()
        out = w.forward(cache, rows)                                          # the compact cache serves a request
        self.assertTrue(bool(torch.isfinite(out.float()).all()))
        self.assertEqual(cache.layers[0].keys.shape[2], rows + w.n2 + 1)
        ctx.close()

    def test_packed_selection_does_not_depend_on_the_request(self):
        w = self.w
        with tempfile.TemporaryDirectory() as td:
            other = [(k.flip(2), v.flip(2)) for k, v in w.kv]                 # another request's K/V, same importance
            m = S.write_packed_store(Path(td) / "p", other, V0, N, list(range(P)), w.scores, query_heads=QH)
            self.assertEqual(m["selected_original_indices"], w.packed["selected_original_indices"])
            self.assertEqual(m["importance_sha256"], w.packed["importance_sha256"])

    def test_writers_reject_wrong_inputs(self):
        w = self.w
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                S.write_raster_store(Path(td) / "a", [(k.float(), v.float()) for k, v in w.kv], V0, N, list(range(P)), query_heads=QH)
            with self.assertRaises(ValueError):
                S.write_packed_store(Path(td) / "b", w.kv, V0, N, list(range(P)), w.scores[:-1], query_heads=QH)
            with self.assertRaises(ValueError):
                S.write_official_store(Path(td) / "c", w.kv, V0, N, list(range(P)), w.prefix_rows[:, :2], w.order_scores, query_heads=QH)
            with self.assertRaises(ValueError):
                S.PackedContext(w.td / "raster", torch.device("cpu"), w.cfg)
            with self.assertRaises(ValueError):
                S.KVContext(w.td / "packed", torch.device("cpu"), w.cfg)

    def test_page_cache_helpers(self):
        path = self.w.td / "packed" / S.PACKED_NAME
        self.assertEqual(S.drop_page_cache([path]), 1)
        got, pages = S.resident_pages(path)
        self.assertEqual(pages, math.ceil(path.stat().st_size / 4096))
        self.assertLessEqual(got, pages)


# =================================================================== selectors
class SelectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._td = tempfile.TemporaryDirectory()
        cls.w = World(cls._td.name)
        cls.base = cls.w.run("impress")

    @classmethod
    def tearDownClass(cls):
        cls._td.cleanup()

    def tearDown(self):
        serve.BIAS.clear()

    def check_against_whole_matrix(self, r, threshold):
        w, m = self.w, r.meta
        k = io_.keep_count(N)
        cand = list(range(N))                                                  # vision_end (local N) is not a candidate
        modes = []
        for row in r.sel.log:
            li = row["layer"]
            order = torch.tensor(m["order"][li])
            whole = w.whole_matrix(li, r.seen)
            imp = io_.column_importance(whole, P)[:, V0:V0 + N]
            ref = io_.select_tokens(imp, k, threshold)
            self.assertEqual(row["sim"], ref["similarity"])
            self.assertEqual(row["mode"] == "fallback", ref["fallback"])
            modes.append(row["mode"])
            top = r.sel._diag[li][2]                                           # stored positions
            got = [set(int(order[p]) for p in head) for head in top]
            self.assertEqual(got, _sets(ref["head_topk"]))
            keep = r.sel.keep_masks[li]
            if ref["fallback"]:
                self.assertTrue(bool(keep.all()))
                self.assertNotIn(li, r.bias)
            else:
                chosen = {int(order[p]) for p in keep.nonzero().flatten()} - {N}
                votes = ref["votes"].tolist()
                self.assertEqual(len(chosen), k)
                self.assertGreaterEqual(min(votes[i] for i in chosen), max(votes[i] for i in range(N) if i not in chosen))
                if sum(v >= min(votes[i] for i in chosen) for v in votes) == k:
                    # no tie at the vote cut: the same set.  With a tie the order inside one vote count is
                    # "lower index first" in the selector's (stored) positions, undefined in the public code.
                    self.assertEqual(chosen, set(int(i) for i in ref["selected"]))
                self.assertEqual(int(keep.sum()), k + 1)
                self.assertTrue(bool(keep[0]))                                 # vision_end on top of the budget
            if OFFICIAL:
                dev, seen = _public_device()
                from test_impress_official import _quiet
                sub = whole[:, :, [V0 + i for i in cand] + list(range(P, whole.shape[2]))]
                sel, dele = _quiet(dev._sele_important_tokens, sub, N, -1, threshold, 25)
                self.assertEqual(_sets(seen["head_topk"]), got)
                self.assertEqual(seen["similarity"], row["sim"])
                self.assertEqual(dele.numel() == 0, row["mode"] == "fallback")
                if row["mode"] != "fallback":
                    votes = ref["votes"].tolist()
                    cut = min(votes[i] for i in ref["selected"].tolist())
                    if sum(v >= cut for v in votes) == k:                      # no tie at the cut: the same set
                        self.assertEqual(set(int(i) for i in sel), set(int(i) for i in ref["selected"]))
        return modes

    def test_probe_path_selects_like_the_models_own_attention(self):
        """Query heads 0, 1, 2 with KV head 0's key from the sidecar == the model's arithmetic with
        ``repeat_kv`` over the full KV; both branches (thresholds below and above the similarities)."""
        sims = [row["sim"] for row in self.base.sel.log]
        self.assertTrue(all(0.0 < s < 1.0 for s in sims), sims)
        modes = self.check_against_whole_matrix(self.base, io_.SIM_THRESHOLD)
        low = self.w.run("impress", sim_threshold=min(sims) - 1e-9)
        self.assertEqual(set(self.check_against_whole_matrix(low, min(sims) - 1e-9)), {"consensus"})
        high = self.w.run("impress", sim_threshold=max(sims) + 1e-9)
        self.assertEqual(set(self.check_against_whole_matrix(high, max(sims) + 1e-9)), {"fallback"})
        self.assertEqual(len(modes), LAYERS)

    def test_wrong_kv_head_would_change_the_importance(self):
        """The test above can tell the grouping apart: scoring with KV head 1's key gives other values."""
        w, r = self.w, self.base
        li = 1
        whole = w.whole_matrix(li, r.seen)
        right = io_.column_importance(whole, P)[:, V0:V0 + N]
        h, (cos, sin) = r.seen[li]
        attn = w.model.layers[li].self_attn
        n = h.shape[1]
        with torch.inference_mode():
            hn = w.model.layers[li].input_layernorm(h)
            q = attn.q_norm(attn.q_proj(hn).view(1, n, -1, HD)).transpose(1, 2)
            k = attn.k_norm(attn.k_proj(hn).view(1, n, -1, HD)).transpose(1, 2)
            q, k = mq.apply_rotary_pos_emb(q, k, cos, sin)
            for head, same in ((0, True), (1, False)):
                keys = torch.cat([w.kv[li][0][0, head, :P].unsqueeze(0).expand(3, -1, -1), k[0, head].unsqueeze(0).expand(3, -1, -1)], dim=1)
                suffix = io_.suffix_row_importance_from_qk(q[0, :3], keys, P, attn.scaling)[:, V0:V0 + N]
                got = w.prefix_rows[li][:, :N] + suffix
                self.assertEqual(bool(torch.allclose(got, right, rtol=1e-4, atol=1e-5)), same)

    def test_consensus_loads_chunks_and_masks_fallback_loads_all(self):
        w = self.w
        sims = [row["sim"] for row in self.base.sel.log]
        mid = sorted(sims)[1]
        r = w.run("impress", sim_threshold=mid)                               # layers with sim < mid fall back
        m = r.meta
        vn, nc = N + 1, m["n_chunks_per_layer"]
        kinds = set()
        for row in r.sel.log:
            li = row["layer"]
            order = torch.tensor(m["order"][li])
            keep = r.sel.keep_masks[li]
            stored_k = w.kv[li][0][0, :, V0:P][:, order]                      # (KVH, vn, hd) in stored order
            stored_v = w.kv[li][1][0, :, V0:P][:, order]
            kinds.add(row["mode"])
            if row["mode"] == "fallback":
                self.assertEqual(row["k_chunks"], nc)
                self.assertTrue(torch.equal(r.k[li][0, :, V0:P].view(torch.int16), stored_k.contiguous().view(torch.int16)))
                self.assertTrue(torch.equal(r.v[li][0, :, V0:P].view(torch.int16), stored_v.contiguous().view(torch.int16)))
                self.assertNotIn(li, r.bias)
            else:
                rows = keep.nonzero().flatten()
                self.assertTrue(torch.equal(r.k[li][0, :, V0 + rows].view(torch.int16), stored_k[:, rows].contiguous().view(torch.int16)))
                self.assertTrue(torch.equal(r.v[li][0, :, V0 + rows].view(torch.int16), stored_v[:, rows].contiguous().view(torch.int16)))
                bias = r.bias[li][0, 0, 0]
                self.assertTrue(bool((bias[:V0] == 0).all()))
                self.assertTrue(torch.equal(bias[V0:P] == 0, keep))
                self.assertLess(float(bias[V0:P][~keep].max()), -1e30)
                self.assertLessEqual(row["k_chunks"], nc)
                # rows that were not read stay zero
                chunk_rows = torch.zeros(vn, dtype=torch.bool)
                for c in serve.chunks_for_tokens(rows.tolist(), vn, m["chunk_size"]):
                    chunk_rows[c * m["chunk_size"]:(c + 1) * m["chunk_size"]] = True
                self.assertTrue(bool((r.k[li][0, :, V0:P][:, ~chunk_rows] == 0).all()))
        self.assertEqual(kinds, {"consensus", "fallback"})
        io = r.counter.summary()["per_kind"]
        self.assertEqual(io["probe"]["preads"], LAYERS)
        self.assertEqual(io["probe"]["bytes"], LAYERS * sum(S.probe_block_bytes(m)))

    def test_hyperinfer_without_prefetch_is_impress(self):
        a, b = self.base, self.w.run("hyperinfer", kv_prefetch="off")
        self.assertEqual(a.sel.log, b.sel.log)
        self.assertEqual(serve.selection_digest(a.sel), serve.selection_digest(b.sel))
        sa, sb = a.counter.summary(), b.counter.summary()
        self.assertEqual((sa["bytes"], sa["preads"]), (sb["bytes"], sb["preads"]))
        self.assertEqual({k: (v["bytes"], v["preads"]) for k, v in sa["per_kind"].items()},
                         {k: (v["bytes"], v["preads"]) for k, v in sb["per_kind"].items()})
        self.assertTrue(torch.equal(a.out.view(torch.int16), b.out.view(torch.int16)))
        self.assertEqual([r["source"] for r in b.sel.probe_log], ["hook"] + ["prefetch"] * (LAYERS - 1))

    def test_hyperinfer_prefetch_changes_neither_selection_nor_output(self):
        for hold in (None, lambda job: job.future.result()):                   # as it comes / worker finished every chunk
            for thr in (io_.SIM_THRESHOLD, 0.0, 1.1):
                a = self.w.run("impress", sim_threshold=thr)
                b = self.w.run("hyperinfer", kv_prefetch="async", sim_threshold=thr, hold=hold)
                with self.subTest(hold=hold is not None, thr=thr):
                    self.assertEqual(serve.selection_digest(a.sel), serve.selection_digest(b.sel))
                    self.assertTrue(torch.equal(a.out.view(torch.int16), b.out.view(torch.int16)))
                    for li in range(LAYERS):
                        self.assertTrue(torch.equal(a.k[li].view(torch.int16), b.k[li].view(torch.int16)))
                        self.assertTrue(torch.equal(a.v[li].view(torch.int16), b.v[li].view(torch.int16)))
                    hs = b.sel.hyperinfer_stats()
                    self.assertEqual(hs["late_starts"], 0)
                    self.assertEqual(hs["jobs"], LAYERS - 1)
                    self.assertEqual(a.counter.summary()["per_kind"]["probe"]["bytes"], b.counter.summary()["per_kind"]["probe"]["bytes"])
                    if hold is not None:
                        self.assertEqual(hs["jobs_exhausted"], LAYERS - 1)
                        self.assertGreater(hs["hit_tokens"], 0)
                        self.assertEqual(hs["reads_done_after_stop"], 0)

    def test_no_read_starts_after_the_stop(self):
        """Stop before the worker ran: it reads the probe block and no K/V chunk."""
        from concurrent.futures import ThreadPoolExecutor
        import threading
        ex = ThreadPoolExecutor(max_workers=1)
        gate = threading.Event()

        class Blocked(serve.Qwen3HyperInferSelector):
            def _submit(self_, li):
                gate.clear()
                blocker = ex.submit(gate.wait)            # the worker is busy until the stop was requested
                super()._submit(li)
                self_._blockers = getattr(self_, "_blockers", []) + [blocker]

            def _stop(self_, li, h):
                job = self_._job
                if job is not None:
                    job.request_stop()                    # the stop is set before the worker can start the job
                    gate.set()
                super()._stop(li, h)

        w = self.w
        serve.BIAS.clear()
        ctx = S.KVContext(w.td / "official", torch.device("cpu"), w.cfg)
        counter = IOCounter()
        sel = Blocked(w.runner, ctx, position_maps=h2.position_maps_for(ctx), counter=counter, prefetch_executor=ex)
        cache = ctx.cache.new_request()
        try:
            with sel:
                out = w.forward(cache, P)
        finally:
            gate.set()                                    # the blocker queued behind the last layer
            ex.shutdown(wait=True)
        ctx.close()
        hs = sel.hyperinfer_stats()
        self.assertEqual((hs["late_starts"], hs["prefetched_tokens"], hs["hit_tokens"]), (0, 0, 0))
        self.assertEqual(hs["jobs_stopped"], LAYERS - 1)
        self.assertEqual(sum(hs["layers"]["k_done"]) + sum(hs["layers"]["v_done"]), 0)
        self.assertTrue(torch.equal(out.view(torch.int16), self.base.out.view(torch.int16)))
        self.assertEqual(serve.selection_digest(sel), serve.selection_digest(self.base.sel))

    def test_full_retention_equals_the_fullload_loader_on_the_same_store(self):
        w = self.w
        r = w.run("hyperinfer", kv_prefetch="async", ratio=1.0)
        self.assertTrue(all(row["mode"] == "consensus" and row["sim"] == 1.0 for row in r.sel.log))
        self.assertTrue(all(bool(r.sel.keep_masks[li].all()) for li in range(LAYERS)))
        serve.BIAS.clear()
        ctx = S.KVContext(w.td / "official", torch.device("cpu"), w.cfg)
        counter = IOCounter()
        full = serve.FullLoadSelector(w.runner, ctx, counter)
        cache = ctx.cache.new_request()
        with full:
            out = w.forward(cache, P)
        for li in range(LAYERS):
            self.assertTrue(torch.equal(ctx.cache.k[li].view(torch.int16), r.k[li].view(torch.int16)))
            self.assertTrue(torch.equal(ctx.cache.v[li].view(torch.int16), r.v[li].view(torch.int16)))
        ctx.close()
        self.assertTrue(torch.equal(out.view(torch.int16), r.out.view(torch.int16)))
        kv = r.counter.summary()["per_kind"]
        self.assertEqual(kv["k"]["bytes"] + kv["v"]["bytes"], counter.summary()["bytes"])
        self.assertEqual(counter.summary()["bytes"], w.official["bytes_visual_kv"])

    def test_fullload_stream_reads_every_layer_once(self):
        from concurrent.futures import ThreadPoolExecutor
        w = self.w
        outs = []
        for executor in (None, ThreadPoolExecutor(max_workers=1)):
            ctx = S.KVContext(w.td / "raster", torch.device("cpu"), w.cfg)
            counter = IOCounter()
            sel = serve.FullLoadSelector(w.runner, ctx, counter, executor)
            cache = ctx.cache.new_request()
            with sel:
                outs.append(w.forward(cache, P))
            for li in range(LAYERS):
                self.assertTrue(torch.equal(ctx.cache.k[li].view(torch.int16), w.kv[li][0].view(torch.int16)))
                self.assertTrue(torch.equal(ctx.cache.v[li].view(torch.int16), w.kv[li][1].view(torch.int16)))
            s = counter.summary()
            self.assertEqual((s["preads"], s["bytes"]), (2 * LAYERS, w.raster["bytes_visual_kv"]))
            ctx.close()
            if executor is not None:
                executor.shutdown(wait=True)
        self.assertTrue(torch.equal(outs[0].view(torch.int16), outs[1].view(torch.int16)))

    def test_unread_rows_are_never_used(self):
        w = self.w
        sims = [row["sim"] for row in self.base.sel.log]
        for thr in (min(sims) - 1e-9, sorted(sims)[1], max(sims) + 1e-9):
            plain = w.run("hyperinfer", kv_prefetch="async", sim_threshold=thr)
            r = w.run("hyperinfer", kv_prefetch="async", sim_threshold=thr, guard=True)
            g = serve.guard_summary(r.guard)
            with self.subTest(thr=thr):
                self.assertEqual((g["layers_checked"], g["unread_rows_used"], g["non_finite_layers"]), (LAYERS, 0, []))
                self.assertTrue(bool(torch.isfinite(r.out.float()).all()))
                self.assertTrue(torch.equal(plain.out.view(torch.int16), r.out.view(torch.int16)))
                if any(row["mode"] == "consensus" for row in r.sel.log):
                    self.assertGreater(g["unread_rows_left_nan"], 0)           # the check had something to catch

    def test_the_guard_catches_a_row_that_was_not_read(self):
        """Negative control: a selected row left unread reaches the softmax as NaN."""
        w = self.w
        sims = [row["sim"] for row in self.base.sel.log]

        class Skips(serve.Qwen3ImpressSelector):
            def _blocking(self_, fn, *args):
                out = super()._blocking(fn, *args)
                if fn.__name__ == "read_chunks" and args[1] == "v":
                    rows, vals = out
                    return rows[1:], vals[1:]                                  # drop one row that the mask keeps
                return out

        serve.BIAS.clear()
        ctx = S.KVContext(w.td / "official", torch.device("cpu"), w.cfg)
        sel = Skips(w.runner, ctx, counter=IOCounter(), sim_threshold=min(sims) - 1e-9)
        cache = ctx.cache.new_request()
        h1.poison_visual_rows(ctx.cache, ctx.meta)
        with serve.UnreadRowGuard(ctx.meta) as guard:
            with sel:
                w.forward(cache, P)
        ctx.close()
        g = serve.guard_summary(guard)
        self.assertGreater(g["unread_rows_used"], 0)
        self.assertTrue(g["non_finite_layers"])


if __name__ == "__main__":
    unittest.main()
