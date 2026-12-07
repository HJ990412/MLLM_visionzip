"""Options added to the Qwen3-VL port after README 59 (``mmimpress/qwen3/store_v2.py``, ``serve_v2.py``).

Contract: docs/qwen3_mtgqa_v2_contract.md.

Everything runs on tiny *real* Qwen3 text decoders (``Qwen3VLTextModel``, bfloat16, CPU):
16 query heads / 4 KV heads (grouped-query, group 4) and 4 / 4 (no grouping).

  probe_unit="kv_head" (the HyperInfer paper's GQA rule)
    (a) the selector's scores and selection == those from the attention the model itself computes
        (``repeat_kv`` over the whole KV), summed over the query heads of each KV head;
    (b) with as many KV heads as query heads the new rule and the old rule give the same store
        bytes, selection and output;
    (c) HyperInfer on it: prefetch off == IMPRESS, prefetch on == IMPRESS, 100 % == the FullLoad
        loader on the same store, unread rows never used; the public-function tests of the shared
        selection code are ``tests/test_impress_official.py`` / ``tests/test_hyperinfer_v2.py``.
  readahead="layer_stream" (Ours)
    the layer ranges cover the packed file; layer-ordered reading (worker or request thread) gives
    the same cache bits and output as the one-read path with the same bytes; no layer uses rows
    that have not arrived (NaN injection, with a negative control).
  defaults
    ``probe_unit="query_head"`` writes the store of README 59 byte for byte.
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import transformers.models.qwen3_vl.modeling_qwen3_vl as mq  # noqa: E402
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig  # noqa: E402

from mmimpress import hyperinfer as h1  # noqa: E402
from mmimpress import hyperinfer_v2 as h2  # noqa: E402
from mmimpress import impress_official as io_  # noqa: E402
from mmimpress.qwen3 import serve as S1  # noqa: E402
from mmimpress.qwen3 import serve_v2 as V2  # noqa: E402
from mmimpress.qwen3 import store as S  # noqa: E402
from mmimpress.qwen3 import store_v2 as S2  # noqa: E402
from mmimpress.store import ChunkReader, IOCounter, load_meta  # noqa: E402

HD, LAYERS = 8, 3
V0, GH, GW = 4, 10, 15
N = GH * GW                      # 150 image tokens -> 3 chunks of 64, k = 38
P = V0 + N + 1
QH_KV = S2.QUERY_HEAD, S2.KV_HEAD


def positions(n_suffix):
    t = torch.arange(V0).view(1, V0).expand(3, V0)
    img = torch.stack([torch.full((N,), V0), V0 + torch.arange(N) // GW, V0 + torch.arange(N) % GW])
    end = V0 + max(GH, GW)
    tail = (end + torch.arange(1 + n_suffix)).view(1, -1).expand(3, -1)
    return torch.cat([t, img, tail], dim=1).view(3, 1, P + n_suffix)


def bits(t):
    return t.contiguous().view(torch.int16)


class World:
    """Turn 1 on a tiny decoder -> raster, official (both probe units) and packed stores; then requests."""

    def __init__(self, td, qh=16, kvh=4, seed=0, n1=6, n2=7):
        self.td, self.qh, self.kvh, self.group = Path(td), qh, kvh, qh // kvh
        self.cfg = Qwen3VLTextConfig(vocab_size=64, hidden_size=qh * HD, intermediate_size=96, num_hidden_layers=LAYERS,
                                     num_attention_heads=qh, num_key_value_heads=kvh, head_dim=HD, max_position_embeddings=1024,
                                     rope_scaling={"mrope_section": [2, 1, 1], "rope_type": "default", "type": "default"},
                                     attn_implementation="eager")
        torch.manual_seed(seed)
        self.model = mq.Qwen3VLTextModel(self.cfg).eval().to(torch.bfloat16)
        g = torch.Generator().manual_seed(seed + 1)
        hid = qh * HD
        self.n1, self.n2 = n1, n2
        self.prefix_x = torch.randn(1, P, hid, generator=g).to(torch.bfloat16)
        self.s1 = torch.randn(1, n1, hid, generator=g).to(torch.bfloat16)
        self.s2 = torch.randn(1, n2, hid, generator=g).to(torch.bfloat16)
        self.scores = torch.rand(N, generator=g)
        n = P + n1
        with torch.inference_mode():
            with S1.Turn1Stats(V0, N + 1) as cq, V2.Turn1StatsKV(V0, N + 1) as ck:      # both from the same forward
                out = self.model(inputs_embeds=torch.cat([self.prefix_x, self.s1], dim=1), position_ids=positions(n1),
                                 attention_mask=torch.ones(1, n, dtype=torch.long), cache_position=torch.arange(n),
                                 use_cache=True, output_attentions=True, return_dict=True)
        self.attn1 = [a[0].float() for a in out.attentions]                       # (query heads, n, n) per layer
        self.kv = [(layer.keys[:, :, :P].clone(), layer.values[:, :, :P].clone()) for layer in out.past_key_values.layers]
        self.rows_q, self.order_scores = cq.result()
        self.rows_kv, order_kv = ck.result()
        assert torch.equal(self.order_scores, order_kv) and ck.calls == cq.calls == LAYERS
        ids = list(range(P))
        extra = {"suffix_position_start": V0 + max(GH, GW) + 1, "image_grid_thw": [1, 2 * GH, 2 * GW]}
        self.raster = S.write_raster_store(self.td / "raster", self.kv, V0, N, ids, query_heads=qh, extra=extra)
        self.official = {
            S2.QUERY_HEAD: S.write_official_store(self.td / "official", self.kv, V0, N, ids, self.rows_q, self.order_scores,
                                                  query_heads=qh, extra=extra),
            S2.KV_HEAD: S2.write_official_store(self.td / "official_kv", self.kv, V0, N, ids, self.rows_kv, self.order_scores,
                                                query_heads=qh, probe_unit=S2.KV_HEAD, extra=extra)}
        self.dirs = {S2.QUERY_HEAD: self.td / "official", S2.KV_HEAD: self.td / "official_kv"}
        self.packed = S.write_packed_store(self.td / "packed", self.kv, V0, N, ids, self.scores, query_heads=qh, extra=extra)
        self.runner = SimpleNamespace(layers=self.model.layers)

    def forward(self, cache, rows):
        n = self.n2
        with torch.inference_mode():
            out = self.model(inputs_embeds=self.s2, position_ids=positions(n)[:, :, P:],
                             attention_mask=torch.ones(1, rows + n, dtype=torch.long),
                             cache_position=torch.arange(rows, rows + n), past_key_values=cache, use_cache=True, return_dict=True)
            # one decoding step: nothing may be loaded or selected any more
            self.model(inputs_embeds=self.s2[:, :1], position_ids=torch.full((3, 1, 1), int(positions(n).max()) + 1),
                       attention_mask=torch.ones(1, rows + n + 1, dtype=torch.long),
                       cache_position=torch.arange(rows + n, rows + n + 1), past_key_values=cache, use_cache=True, return_dict=True)
        return out.last_hidden_state.clone()

    def run(self, kind="impress", unit=S2.KV_HEAD, guard=False, hold=None, **kw):
        """One request on the official store of ``unit``."""
        S1.BIAS.clear()
        ctx = S.KVContext(self.dirs[unit], torch.device("cpu"), self.cfg)
        counter = IOCounter()
        seen = {}

        def grab(li):
            def hook(module, args, kwargs):
                if li not in seen:
                    h = args[0] if args else kwargs["hidden_states"]
                    seen[li] = (h.clone(), kwargs["position_embeddings"])
            return hook

        handles = [layer.register_forward_pre_hook(grab(li), with_kwargs=True) for li, layer in enumerate(self.model.layers)]
        executor = ThreadPoolExecutor(max_workers=1)
        impress_cls, hyper_cls = V2.SELECTORS[unit]
        try:
            if kind == "impress":
                sel = impress_cls(self.runner, ctx, counter=counter, prefetch="next_layer", prefetch_executor=executor, **kw)
            else:
                cls = hyper_cls
                if hold is not None:
                    cls = type("Held", (cls,), {"_before_stop": lambda self_, li, job: hold(job)})
                on = kw.get("kv_prefetch", "async") != "off"
                sel = cls(self.runner, ctx, position_maps=h2.position_maps_for(ctx) if on else None, counter=counter,
                          prefetch_executor=executor, **kw)
            cache = ctx.cache.new_request()
            g = None
            if guard:
                h1.poison_visual_rows(ctx.cache, ctx.meta)
                g = S1.UnreadRowGuard(ctx.meta).__enter__()
            try:
                with sel:
                    out = self.forward(cache, P)
            finally:
                if g is not None:
                    g.__exit__(None, None, None)
        finally:
            for h in handles:
                h.remove()
            executor.shutdown(wait=True)
        bias = {li: S1.BIAS[li].clone() for li in sorted(S1.BIAS)}
        S1.BIAS.clear()
        k = [t.clone() for t in ctx.cache.k]
        v = [t.clone() for t in ctx.cache.v]
        ctx.close()
        return SimpleNamespace(sel=sel, counter=counter, out=out, seen=seen, bias=bias, k=k, v=v, guard=g, meta=load_meta(self.dirs[unit]))

    def query_head_importance(self, li, seen):
        """(query heads, 2, N + 1): [prefix rows' share, suffix rows' share] of every query head's column
        sums over the visual tokens, ORIGINAL order -- prefix rows from the attention turn 1 returned,
        suffix rows from the model's own arithmetic over every KV head (``repeat_kv``)."""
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
            w = torch.softmax(logits.float(), dim=-1)[0]                                             # (QH, n, P + n)
        prefix = self.attn1[li][:, :P, V0:P].sum(dim=1)                                              # (QH, N + 1)
        suffix = w[:, :, V0:P].sum(dim=1)
        return torch.stack([prefix, suffix], dim=1)

    def kv_head_importance(self, li, seen, groups=None):
        """(3, N): KV heads 0, 1, 2 -- the query-head scores of each group added up; image tokens only."""
        per = self.query_head_importance(li, seen)
        groups = groups or [[g * self.group + j for j in range(self.group)] for g in range(3)]
        return torch.stack([per[g, 0].sum(dim=0) + per[g, 1].sum(dim=0) for g in groups])[:, :N]


def _sets(indices):
    return [set(int(i) for i in row) for row in indices]


class Base(unittest.TestCase):
    QH, KVH = 16, 4

    @classmethod
    def setUpClass(cls):
        cls._td = tempfile.TemporaryDirectory()
        cls.w = World(cls._td.name, cls.QH, cls.KVH)

    @classmethod
    def tearDownClass(cls):
        cls._td.cleanup()

    def tearDown(self):
        S1.BIAS.clear()


# ====================================================================== stores
class StoreTests(Base):
    def test_grouping(self):
        self.assertEqual(S2.probe_query_heads(32, 8), [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]])
        self.assertEqual(S2.probe_query_heads(4, 4), [[0], [1], [2]])
        rep = mq.repeat_kv(torch.arange(8, dtype=torch.float32).view(1, 8, 1, 1), 4)       # the model's own mapping
        for g, heads in enumerate(S2.probe_query_heads(32, 8)):
            self.assertEqual({int(rep[0, h, 0, 0]) for h in heads}, {g})
        with self.assertRaises(ValueError):
            S2.probe_query_heads(8, 2)                                                     # fewer than three KV heads
        with self.assertRaises(ValueError):
            S2.probe_query_heads(10, 4)

    def test_turn1_statistics_per_kv_head_are_the_models_attention_summed_over_the_group(self):
        w = self.w
        for li in range(LAYERS):
            a = w.attn1[li]
            want = torch.stack([a[4 * g:4 * g + 4, :P, V0:P].sum(dim=1).sum(dim=0) for g in range(3)])
            torch.testing.assert_close(w.rows_kv[li], want)
            torch.testing.assert_close(w.rows_q[li], a[:3, :P, V0:P].sum(1))               # the old unit is untouched
            self.assertFalse(torch.allclose(w.rows_kv[li], w.rows_q[li]))

    def test_kv_head_store_layout(self):
        w, m, old = self.w, self.w.official[S2.KV_HEAD], self.w.official[S2.QUERY_HEAD]
        io_.validate_official_store(m)
        self.assertEqual((m["probe_unit"], m["probe_heads"], m["probe_kv_heads"], m["probe_key_kv_heads"],
                          m["probe_key_column_of_probe_head"]), ("kv_head", 3, [0, 1, 2], [0, 1, 2], [0, 1, 2]))
        self.assertEqual(m["probe_query_heads_of_probe_head"], [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]])
        self.assertEqual((S2.probe_unit_of(m), S2.probe_unit_of(old)), ("kv_head", "query_head"))
        self.assertEqual(m["order"], old["order"])                               # the stored order does not depend on the unit
        vn = N + 1
        reader = ChunkReader(w.dirs[S2.KV_HEAD], m, drop_cache=False)
        for li in range(LAYERS):
            idx = torch.tensor(m["order"][li])
            for name in ("k", "v"):                                              # K/V files: the same bytes as before
                a = (w.dirs[S2.KV_HEAD] / f"layer_{li:02d}" / f"{name}.bin").read_bytes()
                self.assertEqual(a, (w.dirs[S2.QUERY_HEAD] / f"layer_{li:02d}" / f"{name}.bin").read_bytes())
            counter = IOCounter()
            keys, rows = S.read_probe_block(reader, li, counter)
            self.assertEqual(tuple(keys.shape), (vn, 3, HD))                     # the keys of KV heads 0, 1, 2
            for g in range(3):
                self.assertTrue(torch.equal(bits(S.bits_to_bf16(keys))[:, g], bits(w.kv[li][0][0, g, V0:P][idx])))
            self.assertTrue(torch.equal(rows, w.rows_kv[li][:, idx]))
            size = vn * 3 * HD * 2 + 3 * vn * 4
            self.assertEqual((counter.summary()["bytes"], counter.summary()["preads"]), (size, 1))
            self.assertEqual(S.probe_block_bytes(m), (vn * 3 * HD * 2, 3 * vn * 4))
            self.assertEqual((w.dirs[S2.KV_HEAD] / f"layer_{li:02d}" / "probe_k.bin").stat().st_size, size)
        reader.close()
        self.assertEqual(m["bytes_visual_kv"], old["bytes_visual_kv"])
        self.assertEqual(m["bytes_probe_sidecar"] - old["bytes_probe_sidecar"], LAYERS * vn * 2 * HD * 2)   # two more key heads

    def test_default_probe_unit_writes_the_old_store_byte_for_byte(self):
        w = self.w
        with tempfile.TemporaryDirectory() as td:
            m = S2.write_official_store(Path(td) / "o", w.kv, V0, N, list(range(P)), w.rows_q, w.order_scores, query_heads=w.qh,
                                        extra={"suffix_position_start": V0 + max(GH, GW) + 1, "image_grid_thw": [1, 2 * GH, 2 * GW]})
            self.assertNotIn("probe_unit", m)
            inv, ref = S.file_inventory(Path(td) / "o"), S.file_inventory(w.dirs[S2.QUERY_HEAD])
            for name in ref:
                if not name.endswith(".json") and not name.endswith(".pt"):
                    self.assertEqual(inv[name], ref[name], name)
            with self.assertRaises(ValueError):
                S2.write_official_store(Path(td) / "x", w.kv, V0, N, list(range(P)), w.rows_q, w.order_scores, query_heads=w.qh,
                                        probe_unit="head")

    def test_selector_refuses_a_store_of_the_other_unit(self):
        w = self.w
        ctx = S.KVContext(w.dirs[S2.QUERY_HEAD], torch.device("cpu"), w.cfg)
        sel = V2.Qwen3ImpressSelectorKV(w.runner, ctx, counter=IOCounter())
        cache = ctx.cache.new_request()
        with self.assertRaises(ValueError):
            with sel:
                w.forward(cache, P)
        ctx.close()


# =================================================================== selectors
class KVHeadSelectorTests(Base):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.base = cls.w.run("impress")

    def check_against_the_models_attention(self, r, threshold):
        w, m = self.w, r.meta
        k = io_.keep_count(N)
        modes = []
        for row in r.sel.log:
            li = row["layer"]
            order = torch.tensor(m["order"][li])
            imp = w.kv_head_importance(li, r.seen)
            ref = io_.select_tokens(imp, k, threshold)
            # the scores themselves: selector (stored order, vision_end = -inf) against the model's attention
            prefix, suffix, top = r.sel._diag[li]
            got = (prefix + suffix)[:, 1:]                                         # stored positions 1.. = image tokens
            torch.testing.assert_close(got, imp[:, order[1:]], rtol=2e-4, atol=2e-5)
            self.assertEqual(row["sim"], ref["similarity"])
            self.assertEqual(row["mode"] == "fallback", ref["fallback"])
            modes.append(row["mode"])
            self.assertEqual([set(int(order[p]) for p in head) for head in top], _sets(ref["head_topk"]))
            keep = r.sel.keep_masks[li]
            if ref["fallback"]:
                self.assertTrue(bool(keep.all()))
                self.assertNotIn(li, r.bias)
            else:
                chosen = {int(order[p]) for p in keep.nonzero().flatten()} - {N}
                votes = ref["votes"].tolist()
                self.assertEqual(len(chosen), k)
                self.assertGreaterEqual(min(votes[i] for i in chosen), max(votes[i] for i in range(N) if i not in chosen))
                if sum(v >= min(votes[i] for i in chosen) for v in votes) == k:        # no tie at the vote cut
                    self.assertEqual(chosen, set(int(i) for i in ref["selected"]))
                self.assertEqual(int(keep.sum()), k + 1)
                self.assertTrue(bool(keep[0]))                                     # vision_end on top of the budget
                bias = r.bias[li]
                self.assertEqual(tuple(bias.shape), (1, 1, 1, P))                  # one mask, broadcast over every head
                self.assertTrue(torch.equal(bias[0, 0, 0, V0:P] == 0, keep))
        return modes

    def test_scores_and_selection_equal_the_models_attention_summed_per_kv_head(self):
        sims = [row["sim"] for row in self.base.sel.log]
        self.assertTrue(all(0.0 < s < 1.0 for s in sims), sims)
        modes = self.check_against_the_models_attention(self.base, io_.SIM_THRESHOLD)
        low = self.w.run("impress", sim_threshold=min(sims) - 1e-9)
        self.assertEqual(set(self.check_against_the_models_attention(low, min(sims) - 1e-9)), {"consensus"})
        high = self.w.run("impress", sim_threshold=max(sims) + 1e-9)
        self.assertEqual(set(self.check_against_the_models_attention(high, max(sims) + 1e-9)), {"fallback"})
        self.assertEqual(len(modes), LAYERS)

    def test_another_grouping_or_the_old_unit_gives_other_scores(self):
        """The test above can tell the grouping apart."""
        w, r = self.w, self.base
        li = 1
        order = torch.tensor(r.meta["order"][li])
        prefix, suffix, _ = r.sel._diag[li]
        got = (prefix + suffix)[:, 1:]
        right = w.kv_head_importance(li, r.seen)[:, order[1:]]
        shifted = w.kv_head_importance(li, r.seen, groups=[[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]])[:, order[1:]]
        single = w.kv_head_importance(li, r.seen, groups=[[0], [1], [2]])[:, order[1:]]         # the old unit: query heads 0, 1, 2
        self.assertTrue(torch.allclose(got, right, rtol=2e-4, atol=2e-5))
        self.assertFalse(torch.allclose(got, shifted, rtol=2e-4, atol=2e-5))
        self.assertFalse(torch.allclose(got, single, rtol=2e-4, atol=2e-5))
        old = w.run("impress", unit=S2.QUERY_HEAD)                      # its layer inputs differ: layer 0 selected differently
        p_old, s_old, _ = old.sel._diag[li]
        torch.testing.assert_close((p_old + s_old)[:, 1:], w.kv_head_importance(li, old.seen, groups=[[0], [1], [2]])[:, order[1:]],
                                   rtol=2e-4, atol=2e-5)

    def test_selected_rows_of_every_kv_head_are_loaded(self):
        w = self.w
        sims = [row["sim"] for row in self.base.sel.log]
        r = w.run("impress", sim_threshold=min(sims) - 1e-9)
        m = r.meta
        for row in r.sel.log:
            li = row["layer"]
            order = torch.tensor(m["order"][li])
            rows = r.sel.keep_masks[li].nonzero().flatten()
            stored_k = w.kv[li][0][0, :, V0:P][:, order]                          # (KV heads, vn, hd), stored order
            stored_v = w.kv[li][1][0, :, V0:P][:, order]
            self.assertEqual(stored_k.shape[0], w.kvh)
            self.assertTrue(torch.equal(bits(r.k[li][0, :, V0 + rows]), bits(stored_k[:, rows])))
            self.assertTrue(torch.equal(bits(r.v[li][0, :, V0 + rows]), bits(stored_v[:, rows])))
        io = r.counter.summary()["per_kind"]
        self.assertEqual((io["probe"]["preads"], io["probe"]["bytes"]), (LAYERS, LAYERS * sum(S.probe_block_bytes(m))))

    def test_hyperinfer_without_prefetch_is_impress(self):
        a, b = self.base, self.w.run("hyperinfer", kv_prefetch="off")
        self.assertEqual(a.sel.log, b.sel.log)
        self.assertEqual(S1.selection_digest(a.sel), S1.selection_digest(b.sel))
        sa, sb = a.counter.summary(), b.counter.summary()
        self.assertEqual({k: (v["bytes"], v["preads"]) for k, v in sa["per_kind"].items()},
                         {k: (v["bytes"], v["preads"]) for k, v in sb["per_kind"].items()})
        self.assertTrue(torch.equal(bits(a.out), bits(b.out)))
        self.assertEqual([r["source"] for r in b.sel.probe_log], ["hook"] + ["prefetch"] * (LAYERS - 1))

    def test_hyperinfer_prefetch_changes_neither_selection_nor_output(self):
        for hold in (None, lambda job: job.future.result()):
            for thr in (io_.SIM_THRESHOLD, 0.0, 1.1):
                a = self.w.run("impress", sim_threshold=thr)
                b = self.w.run("hyperinfer", kv_prefetch="async", sim_threshold=thr, hold=hold)
                with self.subTest(hold=hold is not None, thr=thr):
                    self.assertIsInstance(b.sel, V2.Qwen3ImpressSelectorKV)
                    self.assertEqual(S1.selection_digest(a.sel), S1.selection_digest(b.sel))
                    self.assertTrue(torch.equal(bits(a.out), bits(b.out)))
                    for li in range(LAYERS):
                        self.assertTrue(torch.equal(bits(a.k[li]), bits(b.k[li])))
                        self.assertTrue(torch.equal(bits(a.v[li]), bits(b.v[li])))
                    hs = b.sel.hyperinfer_stats()
                    self.assertEqual((hs["late_starts"], hs["jobs"]), (0, LAYERS - 1))
                    self.assertEqual(a.counter.summary()["per_kind"]["probe"]["bytes"], b.counter.summary()["per_kind"]["probe"]["bytes"])
                    if hold is not None:
                        self.assertEqual(hs["jobs_exhausted"], LAYERS - 1)
                        self.assertGreater(hs["hit_tokens"], 0)
                        self.assertEqual(hs["reads_done_after_stop"], 0)

    def test_full_retention_equals_the_fullload_loader_on_the_same_store(self):
        w = self.w
        r = w.run("hyperinfer", kv_prefetch="async", ratio=1.0)
        self.assertTrue(all(row["mode"] == "consensus" and row["sim"] == 1.0 for row in r.sel.log))
        ctx = S.KVContext(w.dirs[S2.KV_HEAD], torch.device("cpu"), w.cfg)
        counter = IOCounter()
        full = S1.FullLoadSelector(w.runner, ctx, counter)
        cache = ctx.cache.new_request()
        with full:
            out = w.forward(cache, P)
        for li in range(LAYERS):
            self.assertTrue(torch.equal(bits(ctx.cache.k[li]), bits(r.k[li])))
            self.assertTrue(torch.equal(bits(ctx.cache.v[li]), bits(r.v[li])))
        ctx.close()
        self.assertTrue(torch.equal(bits(out), bits(r.out)))
        kv = r.counter.summary()["per_kind"]
        self.assertEqual(kv["k"]["bytes"] + kv["v"]["bytes"], counter.summary()["bytes"])

    def test_unread_rows_are_never_used(self):
        w = self.w
        sims = [row["sim"] for row in self.base.sel.log]
        for thr in (min(sims) - 1e-9, sorted(sims)[1], max(sims) + 1e-9):
            plain = w.run("hyperinfer", kv_prefetch="async", sim_threshold=thr)
            r = w.run("hyperinfer", kv_prefetch="async", sim_threshold=thr, guard=True)
            g = S1.guard_summary(r.guard)
            with self.subTest(thr=thr):
                self.assertEqual((g["layers_checked"], g["unread_rows_used"], g["non_finite_layers"]), (LAYERS, 0, []))
                self.assertTrue(torch.equal(bits(plain.out), bits(r.out)))
                if any(row["mode"] == "consensus" for row in r.sel.log):
                    self.assertGreater(g["unread_rows_left_nan"], 0)


class NoGroupingTests(Base):
    """As many KV heads as query heads: the paper's rule is the old rule."""
    QH, KVH = 4, 4

    def test_stores_are_the_same_bytes(self):
        w = self.w
        a, b = S.file_inventory(w.dirs[S2.QUERY_HEAD]), S.file_inventory(w.dirs[S2.KV_HEAD])
        for name in a:
            if name.endswith(".bin"):
                self.assertEqual(a[name], b[name], name)
        self.assertTrue(torch.equal(w.rows_q, w.rows_kv))

    def test_selection_and_output_are_the_same(self):
        w = self.w
        for kind, kw in (("impress", {}), ("hyperinfer", {"kv_prefetch": "async"}), ("hyperinfer", {"kv_prefetch": "off"})):
            for thr in (io_.SIM_THRESHOLD, 0.0, 1.1):
                a = w.run(kind, unit=S2.QUERY_HEAD, sim_threshold=thr, **kw)
                b = w.run(kind, unit=S2.KV_HEAD, sim_threshold=thr, **kw)
                with self.subTest(kind=kind, thr=thr, **kw):
                    self.assertNotEqual(type(a.sel), type(b.sel))
                    self.assertEqual(a.sel.log, b.sel.log)
                    self.assertEqual(S1.selection_digest(a.sel), S1.selection_digest(b.sel))
                    self.assertTrue(torch.equal(bits(a.out), bits(b.out)))
                    for li in range(LAYERS):
                        self.assertTrue(torch.equal(a.sel._diag[li][2], b.sel._diag[li][2]))       # per-head top-k
                        self.assertTrue(torch.equal(bits(a.k[li]), bits(b.k[li])))
                        self.assertTrue(torch.equal(bits(a.v[li]), bits(b.v[li])))
                    sa, sb = a.counter.summary(), b.counter.summary()
                    self.assertEqual((sa["bytes"], sa["preads"]), (sb["bytes"], sb["preads"]))


# ================================================================ Ours, stream
class PackedStreamTests(Base):
    def once(self):
        w = self.w
        ctx = S.PackedContext(w.td / "packed", torch.device("cpu"), w.cfg)
        counter = IOCounter()
        ctx.read_all(counter)
        cache, rows = ctx.assemble()
        prefix = [(layer.keys.clone(), layer.values.clone()) for layer in cache.layers]
        out = w.forward(cache, rows)
        ctx.close()
        return SimpleNamespace(out=out, prefix=prefix, rows=rows, io=counter.summary())

    def stream(self, executor=None, poison=False, cls=V2.PackedStreamSelector, max_ahead=None, guard=False, gpu_copy="non_blocking"):
        w = self.w
        ctx = S.PackedContext(w.td / "packed", torch.device("cpu"), w.cfg)
        if poison:
            ctx.buffer.fill_(V2.NAN_BYTE)
        counter = IOCounter()
        sel = cls(w.runner, ctx, counter, executor, max_ahead, poison=poison, gpu_copy=gpu_copy)
        sel.begin()
        cache, rows = sel.new_cache()
        g = V2.LayerOrderGuard(sel) if guard else None
        if g is not None:
            g.__enter__()
        try:
            with sel:
                out = w.forward(cache, rows)
        finally:
            if g is not None:
                g.__exit__(None, None, None)
        prefix = [(k[:, :, :rows].clone(), v[:, :, :rows].clone()) for k, v in zip(sel.k, sel.v)]
        stats = sel.stats() if sel.done == set(range(LAYERS)) and sel.read_bytes == ctx.total else None
        ctx.close()
        return SimpleNamespace(out=out, prefix=prefix, rows=rows, io=counter.summary(), stats=stats, guard=g.summary() if g else None, sel=sel)

    def test_layer_ranges_cover_the_file_in_order(self):
        m = self.w.packed
        ranges = S2.packed_layer_ranges(m)
        k = m["k_keep"]
        per = 2 * self.w.kvh * (k + 1) * HD * 2
        self.assertEqual(ranges, [(li, li * per, per) for li in range(LAYERS)])
        self.assertEqual(sum(n for _, _, n in ranges), m["packed_total_bytes"])

    def test_layer_stream_equals_the_one_read_path(self):
        ref = self.once()
        ex = ThreadPoolExecutor(max_workers=1)
        try:
            for name, r in (("worker", self.stream(ex)), ("request thread", self.stream(None)), ("max_ahead", self.stream(ex, max_ahead=1)),
                            ("blocking copy", self.stream(ex, gpu_copy="blocking"))):
                with self.subTest(reader=name):
                    self.assertEqual(r.rows, ref.rows)
                    self.assertTrue(torch.equal(bits(r.out), bits(ref.out)))
                    for (k, v), (rk, rv) in zip(r.prefix, ref.prefix):
                        self.assertTrue(torch.equal(bits(k), bits(rk)))
                        self.assertTrue(torch.equal(bits(v), bits(rv)))
                    self.assertEqual(r.io["bytes"], ref.io["bytes"])                 # the same bytes ...
                    self.assertEqual((r.io["preads"], ref.io["preads"]), (LAYERS, 1))   # ... in one call per layer
                    self.assertEqual((r.stats["readahead"], r.stats["gpu_copy"]),
                                     ("layer_stream", "blocking" if name == "blocking copy" else "non_blocking"))
                    self.assertEqual(r.stats["async_read"], name != "request thread")
                    self.assertEqual(r.stats["planned_packed_read"]["ranges"], LAYERS)
        finally:
            ex.shutdown(wait=True)

    def test_no_layer_uses_rows_that_have_not_arrived(self):
        ref = self.once()
        ex = ThreadPoolExecutor(max_workers=1)
        try:
            for executor in (ex, None):
                r = self.stream(executor, poison=True, guard=True)
                g = r.guard
                with self.subTest(worker=executor is not None):
                    self.assertEqual((g["layers_checked"], g["layers_used_before_read"], g["non_finite_layers"]), (LAYERS, [], []))
                    self.assertEqual(g["layers_whose_later_layers_still_held_nan"], LAYERS - 1)      # the check had something to catch
                    self.assertEqual(g["layers_with_later_layers"], LAYERS - 1)
                    self.assertTrue(torch.equal(bits(r.out), bits(ref.out)))
        finally:
            ex.shutdown(wait=True)

    def test_the_guard_catches_a_layer_that_was_used_before_its_read(self):
        """Negative control: layer 1's range is not read; its rows reach the attention as NaN."""
        class Skips(V2.PackedStreamSelector):
            def _read_item(self_, li):
                if li == 1:
                    return self_.ranges[li][2], 0.0, IOCounter()
                return super()._read_item(li)

        r = self.stream(None, poison=True, cls=Skips, guard=True)
        self.assertEqual(r.guard["layers_used_before_read"], [1])
        self.assertIn(1, r.guard["non_finite_layers"])

    def test_request_options_are_checked(self):
        with self.assertRaises(ValueError):
            V2.request_ours(None, None, None, readahead="chunk")
        with self.assertRaises(ValueError):
            V2.request_ours(None, None, None, readahead="none", debug_unread_nan=True)
        with self.assertRaises(ValueError):
            V2.PackedStreamSelector(self.w.runner, None, IOCounter(), gpu_copy="async")
        with self.assertRaises(ValueError):
            V2.request_hyperinfer(None, None, None, worker=None, probe_unit="head")
        self.assertEqual(V2.SELECTORS[S2.QUERY_HEAD], (S1.Qwen3ImpressSelector, S1.Qwen3HyperInferSelector))


if __name__ == "__main__":
    unittest.main()
