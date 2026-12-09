"""Static against dynamic identification of visual tokens: the memory path (mmimpress/static_dynamic.py).

Contract: docs/static_vs_dynamic_contract.md, gate h.

  attention   ``AttentionColumns`` = the model's own attention: equal to ``output_attentions``, to a forward
              hook on the attention modules (``DirectAttention`` of scripts/280) and to softmax(q.k) computed
              here from the layer inputs; prefill only; a stored request gives the suffix rows of the full
              request; the capture does not change the output.
  serving     FullLoad from the memory prefix = decoding from the complete cache; a selection = decoding from
              a cache from which the unselected rows were removed; NaN in unselected source rows changes
              nothing, and (control) a selected NaN row does reach the output; masked cache rows stay zero.
  bytes       the memory prefix holds the bytes ``write_image_store`` writes; float16 -> bfloat16 gives the
              same bits on the host and on the GPU.
  selection   ``keep_count``, ``topk_rows``, ``order_rows``, ``random_order``.
  recall      ``recall_table``, ``pairwise_overlap`` against plain set arithmetic.
"""
from __future__ import annotations

import importlib.util
import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import transformers.models.llama.modeling_llama as ml

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mmimpress import static_dynamic as SD  # noqa: E402
from mmimpress.serve import BIAS, Server  # noqa: E402
from mmimpress.store import write_image_store  # noqa: E402


def _load_280():
    name = "_static_dynamic_280_for_tests"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "280_eval_static_vs_dynamic.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class _Tok:
    eos_token_id = 2

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(str(i) for i in ids)


L, H, HD = 3, 4, 8
V0, VN = 3, 12                      # 3 system tokens, 12 visual tokens
SEP = [5, 11]                       # two separators among the visual tokens
P0 = V0 + VN


def _model(dtype=torch.float32, seed=0):
    from transformers import LlamaConfig, LlamaForCausalLM
    cfg = LlamaConfig(vocab_size=64, hidden_size=H * HD, intermediate_size=64, num_hidden_layers=L, num_attention_heads=H,
                      num_key_value_heads=H, max_position_embeddings=256, attn_implementation="eager")
    torch.manual_seed(seed)
    return LlamaForCausalLM(cfg).eval().to(dtype)


def _ids(n, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(3, 64, (n,), generator=g)


def _layers(cache):
    """[(k, v)] of a HF cache, in both transformers generations."""
    if hasattr(cache, "layers"):
        return [(layer.keys, layer.values) for layer in cache.layers]
    return [(k, v) for k, v in zip(cache.key_cache, cache.value_cache)]


def _manual_attention(model, ids):
    """softmax(q.k / sqrt(d) + causal mask) of every layer, from the layer inputs: (L, H, n, n) float64."""
    n = int(ids.numel())
    with torch.no_grad():
        out = model(input_ids=ids.unsqueeze(0), output_hidden_states=True)
        pos = torch.arange(n).unsqueeze(0)
        cos, sin = model.model.rotary_emb(out.hidden_states[0], pos)
        res = []
        for li, layer in enumerate(model.model.layers):
            x = layer.input_layernorm(out.hidden_states[li])
            at = layer.self_attn
            q = at.q_proj(x).view(1, n, H, HD).transpose(1, 2)
            k = at.k_proj(x).view(1, n, H, HD).transpose(1, 2)
            q, k = ml.apply_rotary_pos_emb(q, k, cos, sin)
            s = (q.double() @ k.double().transpose(-1, -2)) / math.sqrt(HD)
            s = s.masked_fill(torch.triu(torch.ones(n, n, dtype=torch.bool), diagonal=1), float("-inf"))
            res.append(torch.softmax(s, dim=-1)[0])
    return torch.stack(res)


@torch.no_grad()
def _prefix_cache(model, ids):
    """The cache of a full request (the turn-1 pixel request stands for it): layers of (1, H, n, hd)."""
    from transformers import DynamicCache
    out = model(input_ids=ids.unsqueeze(0), past_key_values=DynamicCache(), use_cache=True)
    return [(k.clone(), v.clone()) for k, v in _layers(out.past_key_values)]


class AttentionCapture(unittest.TestCase):
    def setUp(self):
        BIAS.clear()
        self.model = _model()
        self.ids = _ids(P0 + 6, 1)

    def tearDown(self):
        BIAS.clear()

    def _pixel(self):
        cap = SD.AttentionColumns(V0, VN)
        with torch.no_grad(), cap:
            out = self.model(input_ids=self.ids.unsqueeze(0), output_attentions=True)
        return cap, out

    def test_pixel_request_equals_output_attentions_and_manual_softmax(self):
        cap, out = self._pixel()
        self.assertEqual((cap.kind, cap.rows), ("pixel", 6))
        manual = _manual_attention(self.model, self.ids)
        for li in range(L):
            w = out.attentions[li][0].double()
            self.assertTrue(torch.allclose(w, manual[li], atol=1e-6, rtol=0), li)
            for got, lo, hi in ((cap.prefix()[li], 0, P0), (cap.suffix()[li], P0, P0 + 6)):
                want = w[:, lo:hi, V0:P0].sum(dim=(0, 1))
                self.assertTrue(torch.allclose(got.double(), want, atol=1e-5, rtol=1e-6))
                self.assertTrue(torch.allclose(got.double(), manual[li][:, lo:hi, V0:P0].sum(dim=(0, 1)), atol=1e-5, rtol=1e-5))
        self.assertEqual(tuple(cap.suffix().shape), (L, VN))
        self.assertEqual(cap.suffix().dtype, torch.float32)

    def test_module_hook_reads_the_same_weights(self):
        E = _load_280()
        runner = SimpleNamespace(layers=self.model.model.layers)
        cap = SD.AttentionColumns(V0, VN)
        with torch.no_grad(), E.DirectAttention(runner, V0, VN) as da, cap:
            self.model(input_ids=self.ids.unsqueeze(0))
        for which, got in (("suffix", cap.suffix()), ("prefix", cap.prefix())):
            direct = da.stack(which)
            self.assertEqual(direct.dtype, torch.float64)
            self.assertTrue(torch.allclose(got.double(), direct, atol=1e-5, rtol=1e-6))
        mem = SD.MemoryPrefix(_prefix_cache(self.model.to(torch.bfloat16), self.ids), V0, VN, SEP, "cpu")
        res = E.compare_direct(cap.suffix(), da.stack("suffix"), mem, mem.n_content)
        self.assertLess(res["max_relative_gap"], E.DIRECT_RTOL)
        self.assertTrue(res["topk_sets_equal"])
        wrong = da.stack("suffix").clone(); wrong[1, 4] *= 1.5
        self.assertGreater(E.compare_direct(cap.suffix(), wrong, mem, mem.n_content)["max_relative_gap"], E.DIRECT_RTOL)

    def test_stored_request_gives_the_suffix_rows_of_the_full_request(self):
        from transformers import DynamicCache
        full, _ = self._pixel()
        cache = DynamicCache()
        with torch.no_grad():
            self.model(input_ids=self.ids[:P0].unsqueeze(0), past_key_values=cache, use_cache=True)
            cap = SD.AttentionColumns(V0, VN)
            pos = torch.arange(P0, P0 + 6)
            with cap:
                self.model(input_ids=self.ids[P0:].unsqueeze(0), attention_mask=torch.ones(1, P0 + 6, dtype=torch.long),
                           position_ids=pos.unsqueeze(0), cache_position=pos, past_key_values=cache, use_cache=True)
        self.assertEqual((cap.kind, cap.rows), ("stored", 6))
        self.assertTrue(torch.allclose(cap.suffix(), full.suffix(), atol=1e-5, rtol=1e-5))
        with self.assertRaises(AssertionError):
            cap.prefix()                      # a stored request has no prefix rows

    def test_only_the_prefill_is_read(self):
        from transformers import DynamicCache
        cache = DynamicCache()
        cap = SD.AttentionColumns(V0, VN)
        with torch.no_grad(), cap:
            self.model(input_ids=self.ids.unsqueeze(0), past_key_values=cache, use_cache=True)
            first = cap.suffix().clone()
            n = int(self.ids.numel())
            pos = torch.tensor([n])
            self.model(input_ids=torch.tensor([[7]]), attention_mask=torch.ones(1, n + 1, dtype=torch.long),
                       position_ids=pos.unsqueeze(0), cache_position=pos, past_key_values=cache, use_cache=True)
        self.assertTrue(torch.equal(cap.suffix(), first))
        self.assertEqual(cap.rows, 6)

    def test_capture_reads_only_and_restores_the_attention_function(self):
        before = ml.eager_attention_forward
        with torch.no_grad():
            plain = self.model(input_ids=self.ids.unsqueeze(0)).logits
        cap, out = self._pixel()
        self.assertTrue(torch.equal(plain, out.logits))
        self.assertIs(ml.eager_attention_forward, before)
        with self.assertRaises(RuntimeError):
            with cap:
                pass                          # single use
        other = SD.AttentionColumns(V0, VN)
        with self.assertRaises(ZeroDivisionError):
            with other:
                1 / 0
        self.assertIs(ml.eager_attention_forward, before)

    def test_masked_columns_carry_no_attention(self):
        from mmimpress.serve import bias_from_keep
        keep = torch.ones(VN, dtype=torch.bool); keep[[2, 7]] = False
        meta = {"prefix_len": P0, "v_token_start": V0, "v_token_num": VN}
        for li in range(L):
            BIAS[li] = bias_from_keep(keep, meta, "cpu", dtype=torch.float32)
        cap, _ = self._pixel()
        for part in (cap.suffix(), cap.prefix()):
            self.assertTrue(bool((part[:, [2, 7]] == 0).all()))
            self.assertTrue(bool((part[:, [0, 1, 3]] > 0).all()))


class _World:
    """A tiny bfloat16 decoder, a prefix cache and a memory prefix on the host."""

    def __init__(self, seed=0):
        self.model = _model(torch.bfloat16, seed)
        self.ids = _ids(P0 + 5, 3)
        self.layers = _prefix_cache(self.model, self.ids)
        self.mem = SD.MemoryPrefix(self.layers, V0, VN, SEP, "cpu")
        runner = SimpleNamespace(model=self.model, processor=SimpleNamespace(tokenizer=_Tok()))
        self.server = Server(runner, max_new_tokens=6)
        self.suffix = _ids(5, 9)
        self.finite = []
        self.hook = self.model.lm_head.register_forward_hook(lambda m, a, o: self.finite.append(bool(torch.isfinite(o).all())))

    def close(self):
        self.hook.remove()
        self.server.close()

    def stored(self):
        """The prefix as a request reads it: float16 bytes -> bfloat16, (1, H, P0, hd) per layer."""
        out = []
        for li in range(L):
            pair = []
            for sys_t, vis in ((self.mem.cache.sys_kv["k"][li], self.mem.k[li]), (self.mem.cache.sys_kv["v"][li], self.mem.v[li])):
                pair.append(torch.cat([sys_t.to(torch.bfloat16), vis.to(torch.bfloat16).permute(1, 0, 2)], dim=1).unsqueeze(0))
            out.append(tuple(pair))
        return out

    @torch.no_grad()
    def decode_removed(self, keep_positions):
        """Greedy decoding from a cache that holds only ``keep_positions`` (per layer) of the prefix; the suffix
        keeps its original positions.  The unselected rows are absent, not masked."""
        from transformers import DynamicCache
        cache = DynamicCache()
        m = None
        for li, (k, v) in enumerate(self.stored()):
            idx = keep_positions[li]
            m = int(idx.numel())
            cache.update(k[:, :, idx].clone(), v[:, :, idx].clone(), li)
        toks, cur, short = [], P0, m
        ids = self.suffix
        while True:
            n = int(ids.numel())
            pos = torch.arange(cur, cur + n)
            cpos = torch.arange(short, short + n)
            out = self.model(input_ids=ids.unsqueeze(0), attention_mask=torch.ones(1, short + n, dtype=torch.long),
                             position_ids=pos.unsqueeze(0), cache_position=cpos, past_key_values=cache, use_cache=True)
            toks.append(int(out.logits[0, -1].argmax()))
            cur += n; short += n
            if toks[-1] == _Tok.eos_token_id or len(toks) >= 6:
                return toks
            ids = torch.tensor([toks[-1]])


def _rows(sets):
    return [torch.tensor(sorted(s), dtype=torch.long) for s in sets]


class Serving(unittest.TestCase):
    def setUp(self):
        BIAS.clear()
        self.w = _World()
        self.addCleanup(self.w.close)
        self.addCleanup(BIAS.clear)
        self.rows = _rows([{0, 3, 8}, {1, 2, 9}, {4, 6, 10}])        # a different set in every layer

    def _serve(self, rows=None, mem=None, **kw):
        self.w.finite.clear()
        answer, timing, info = SD.serve(self.w.server, mem or self.w.mem, self.w.suffix, rows, **kw)
        return timing["generated_token_ids"], info, all(self.w.finite)

    def test_layout(self):
        mem = self.w.mem
        self.assertEqual(mem.n_content, VN - len(SEP))
        self.assertEqual(mem.content.tolist(), [i for i in range(VN) if i not in SEP])
        self.assertEqual(mem.meta["newline_idx"], SEP)
        self.assertEqual(mem.nbytes(), 2 * L * VN * H * HD * 2)

    def test_fullload_equals_decoding_from_the_complete_cache(self):
        from transformers import DynamicCache
        tokens, info, finite = self._serve()
        cache = DynamicCache()
        for li, (k, v) in enumerate(self.w.stored()):
            cache.update(k, v, li)
        _a, _f, timing = self.w.server._decode(cache, self.w.suffix, P0)
        self.assertEqual(tokens, timing["generated_token_ids"])
        self.assertEqual(tokens, self.w.decode_removed([torch.arange(P0)] * L))
        self.assertTrue(finite)
        self.assertEqual(info, {"masked": False, "bias_layers": 0})
        self.assertEqual(len(BIAS), 0)
        self.assertIsNone(self.w.mem.cache.k)

    def test_selection_equals_a_cache_without_the_unselected_rows(self):
        tokens, info, finite = self._serve(self.rows, check_untouched=True)
        sep = torch.tensor(SEP)
        keep = [torch.cat([torch.arange(V0), torch.sort(torch.cat([r, sep])).values + V0]) for r in self.rows]
        self.assertEqual(tokens, self.w.decode_removed(keep))
        self.assertTrue(finite and info["masked_cache_rows_zero"])
        self.assertEqual(info["bias_layers"], L)
        self.assertNotEqual(tokens, self._serve()[0], "the selection must matter in this fixture")

    def test_every_content_token_selected_equals_fullload(self):
        full = self._serve()[0]
        every = [self.w.mem.content] * L
        self.assertEqual(self._serve(every, check_untouched=True)[0], full)

    def test_nan_in_unselected_source_rows_changes_nothing(self):
        base = self._serve(self.rows)[0]
        tokens, info, finite = self._serve(self.rows, poison=True, check_untouched=True)
        self.assertEqual(tokens, base)
        self.assertTrue(finite and info["masked_cache_rows_zero"])
        self.assertEqual(self._serve(self.rows, write_all=True)[0], base)
        for t in self.w.mem.k + self.w.mem.v:
            self.assertTrue(bool(torch.isfinite(t.float()).all()), "poisoning must not touch the memory prefix")

    def test_control_a_selected_nan_row_reaches_the_output(self):
        mem = self.w.mem
        for li in range(L):
            mem.k[li][7] = float("nan"); mem.v[li][7] = float("nan")       # token 7 is in no selection
        _tokens, _info, finite = self._serve(self.rows)
        self.assertTrue(finite)
        with_seven = _rows([{0, 3, 7}, {1, 2, 9}, {4, 6, 10}])
        self.assertFalse(self._serve(with_seven)[2])
        self.assertFalse(self._serve()[2])                                  # FullLoad reads every row
        self.assertFalse(self._serve(self.rows, write_all=True)[2], "a NaN row in the cache is not a valid masked row")

    def test_rows_must_be_distinct_content_tokens(self):
        with self.assertRaises(AssertionError):
            self._serve(_rows([{0, 5}, {1, 2}, {3, 4}]))                    # 5 is a separator
        self.assertEqual(len(BIAS), 0)

    def test_capture_of_a_stored_request(self):
        cap = SD.AttentionColumns(V0, VN)
        self._serve(None, capture=cap)
        self.assertEqual((cap.kind, cap.rows), ("stored", 5))
        cap2 = SD.AttentionColumns(V0, VN)
        self._serve(self.rows, capture=cap2)
        hidden = torch.ones(VN, dtype=torch.bool); hidden[self.rows[1]] = False; hidden[SEP] = False
        self.assertTrue(bool((cap2.suffix()[1][hidden] == 0).all()))
        self.assertTrue(bool((cap2.suffix()[1][~hidden] > 0).all()))


class Bytes(unittest.TestCase):
    def test_memory_prefix_holds_the_store_bytes(self):
        w = _World()
        self.addCleanup(w.close)
        with tempfile.TemporaryDirectory(dir="/dev/shm") as tmp:
            write_image_store(Path(tmp), w.layers, V0, VN, w.ids[:P0].tolist(), SEP)
            sys_kv = torch.load(Path(tmp) / "sys_kv.pt", weights_only=True)
            for kind in ("k", "v"):
                self.assertTrue(torch.equal(sys_kv[kind], w.mem.cache.sys_kv[kind]))
                self.assertEqual(sys_kv[kind].dtype, torch.float16)
                for li in range(L):
                    disk = (Path(tmp) / f"layer_{li:02d}" / f"{kind}.bin").read_bytes()
                    self.assertEqual(disk, getattr(w.mem, kind)[li].numpy().tobytes())

    def test_float16_to_bfloat16_same_bits_on_host_and_gpu(self):
        self.assertTrue(torch.cuda.is_available(), "this comparison needs the GPU")
        g = torch.Generator().manual_seed(5)
        x = torch.cat([torch.randn(4096, generator=g) * s for s in (1e-4, 1e-2, 1.0, 30.0, 6e4)]).to(torch.float16)
        x = torch.cat([x, torch.tensor([0.0, -0.0, float("inf"), 65504.0, 6e-8], dtype=torch.float16)])
        host = x.to(torch.bfloat16)
        gpu = x.cuda().to(torch.bfloat16).cpu()
        self.assertTrue(torch.equal(host.view(torch.int16), gpu.view(torch.int16)))
        both = x.to("cuda", torch.bfloat16).cpu()
        self.assertTrue(torch.equal(host.view(torch.int16), both.view(torch.int16)))


class Selection(unittest.TestCase):
    def setUp(self):
        self.mem = SimpleNamespace(sep=torch.tensor(SEP), device="cpu", meta={"num_layers": L, "v_token_num": VN},
                                   content_mask=torch.tensor([i not in SEP for i in range(VN)]))

    def test_keep_count(self):
        for n in range(1, 3001):
            self.assertEqual(SD.keep_count(n, 25), (n + 3) // 4)
            self.assertEqual(SD.keep_count(n, 100), n)
            for p in (50, 10, 5):
                k = SD.keep_count(n, p)
                self.assertEqual(k, math.ceil(n * p / 100 - 1e-9))
                self.assertTrue(1 <= k <= n)
        self.assertEqual([SD.keep_count(576, p) for p in SD.RATIOS], [288, 144, 58, 29])
        self.assertEqual(SD.RATIOS, (50, 25, 10, 5))

    def test_topk_rows(self):
        g = torch.Generator().manual_seed(2)
        imp = torch.rand(L, VN, generator=g)
        imp[:, SEP] = 100.0                                  # separators are never candidates
        for k in (1, 3, 10):
            rows = SD.topk_rows(imp, self.mem, k)
            for li in range(L):
                want = sorted(sorted((i for i in range(VN) if i not in SEP), key=lambda i: -float(imp[li, i]))[:k])
                self.assertEqual(rows[li].tolist(), want)
        self.assertEqual(float(imp[0, SEP[0]]), 100.0, "the importance passed in is not modified")
        small = SD.topk_rows(imp, self.mem, 2); large = SD.topk_rows(imp, self.mem, 5)
        for a, b in zip(small, large):
            self.assertTrue(set(a.tolist()) <= set(b.tolist()))

    def test_order_rows(self):
        order = [9, 0, 4, 7, 1, 2, 3, 6, 8, 10]
        rows = SD.order_rows(order, self.mem, 4)
        self.assertEqual(len(rows), L)
        for r in rows:
            self.assertEqual(r.tolist(), [0, 4, 7, 9])
        with self.assertRaises(AssertionError):
            SD.order_rows([5, 0, 1], self.mem, 2)            # a separator
        with self.assertRaises(AssertionError):
            SD.order_rows([0, 0, 1], self.mem, 2)            # a repeated token

    def test_random_order(self):
        content = [i for i in range(VN) if i not in SEP]
        a = SD.random_order(content, 1234, "n1")
        self.assertEqual(a, SD.random_order(content, 1234, "n1"))
        self.assertEqual(sorted(a), content)
        self.assertNotEqual(a, SD.random_order(content, 1234, "n2"))
        self.assertNotEqual(a, SD.random_order(content, 1235, "n1"))
        big = list(range(2000))
        frac = len(set(SD.random_order(big, 1234, "x")[:500]) & set(range(500))) / 500
        self.assertTrue(0.15 < frac < 0.35, frac)            # a quarter in expectation

    def test_rows_to_mask(self):
        m = SD.rows_to_mask(_rows([{0, 3}, {1}, {4, 6, 10}]), VN)
        self.assertEqual(m.sum(dim=1).tolist(), [2, 1, 3])
        self.assertTrue(bool(m[2, 10]) and not bool(m[0, 1]))


class Recall(unittest.TestCase):
    def test_recall_table(self):
        g = torch.Generator().manual_seed(4)
        content = torch.tensor([i not in SEP for i in range(VN)])
        imp = torch.rand(L, VN, generator=g)
        k = 4
        mem = SimpleNamespace(sep=torch.tensor(SEP))
        dyn_rows = SD.topk_rows(imp, mem, k)
        dyn = SD.rows_to_mask(dyn_rows, VN)
        sets = {"a": [{0, 1, 2, 3}, {4, 6, 7, 8}, {0, 4, 9, 10}], "b": [set(r.tolist()) for r in dyn_rows]}
        static = {n: SD.rows_to_mask(_rows(s), VN) for n, s in sets.items()}
        t = SD.recall_table(static, dyn, imp, content, k)
        for li in range(L):
            d = set(dyn_rows[li].tolist())
            total = sum(float(imp[li, i]) for i in range(VN) if i not in SEP)
            for name, s in sets.items():
                self.assertAlmostEqual(t["recall"][name][li], len(s[li] & d) / k, places=12)
                self.assertAlmostEqual(t["mass"][name][li], sum(float(imp[li, i]) for i in s[li]) / total, places=6)
            self.assertAlmostEqual(t["dynamic_mass"][li], sum(float(imp[li, i]) for i in d) / total, places=6)
            self.assertLessEqual(t["mass"]["a"][li], t["dynamic_mass"][li] + 1e-9)     # no k tokens cover more than the top k
        self.assertTrue(np.allclose(t["recall"]["b"], 1.0) and np.allclose(t["mass"]["b"], t["dynamic_mass"]))

    def test_pairwise_overlap(self):
        g = torch.Generator().manual_seed(6)
        n, k = 5, 3
        masks = torch.zeros(n, L, VN, dtype=torch.bool)
        sets = [[set(torch.randperm(VN, generator=g)[:k].tolist()) for _ in range(L)] for _ in range(n)]
        for i in range(n):
            for li in range(L):
                masks[i, li, list(sets[i][li])] = True
        groups = ["d1", "d1", "d2", "d2", "d3"]
        o = SD.pairwise_overlap(masks, groups, k)
        want = {"same": [np.zeros(L), 0], "different": [np.zeros(L), 0]}
        for i in range(n):
            for j in range(i + 1, n):
                slot = want["same" if groups[i] == groups[j] else "different"]
                slot[0] += np.array([len(sets[i][li] & sets[j][li]) / k for li in range(L)]); slot[1] += 1
        for kind in ("same", "different"):
            self.assertEqual(o[kind][1], want[kind][1])
            self.assertTrue(np.allclose(o[kind][0], want[kind][0]))
        self.assertEqual((o["same"][1], o["different"][1]), (2, 8))
        one = SD.pairwise_overlap(masks[:1], groups[:1], k)
        self.assertEqual((one["same"][1], one["different"][1]), (0, 0))


class Plan(unittest.TestCase):
    def test_arms_and_request_counts(self):
        E = _load_280()
        self.assertEqual(len(E.MAIN_ARMS), 21)
        self.assertEqual(len(E.PHASE_ARMS["gate"]), 39)
        self.assertEqual(E.PHASE_ARMS["gate"], E.PHASE_ARMS["dev"])
        self.assertEqual(len(set(E.PHASE_ARMS["gate"])), 39)
        self.assertEqual([E.expected_requests(n, ph) for n, ph in ((49, "gate"), (378, "dev"), (4061, "main"))], [3920, 30240, 174623])
        self.assertEqual(E.parse_arm("fullload"), ("fullload", 100, ""))
        self.assertEqual(E.parse_arm("fullload_repeat"), ("fullload", 100, "repeat"))
        self.assertEqual(E.parse_arm("dynq_r25_nan"), ("dynq", 25, "nan"))
        self.assertEqual(E.parse_arm("image_r25_self"), ("image", 25, "self"))
        self.assertEqual(E.parse_arm("random_r5"), ("random", 5, ""))
        for arm in E.PHASE_ARMS["gate"]:
            base, ratio, variant = E.parse_arm(arm)
            self.assertIn(base, E.BASES + ("fullload",))
            self.assertIn(variant, ("", "self", "nan", "all", "repeat"))


if __name__ == "__main__":
    unittest.main()
