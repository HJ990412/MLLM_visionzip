"""Static against dynamic identification of important visual tokens (accuracy / recall only).

Contract: docs/static_vs_dynamic_contract.md.  Nothing here reads or writes an SSD
store: the visual K/V of an image stay in GPU memory (``MemoryPrefix``) in the
bytes the FullLoad store would hold (float16, token-major), and a request sees a
token only if its row was copied into the request's GPU cache.

Pieces
------
``AttentionColumns``   read-only capture of the attention the model itself computed
                       (the eager attention function), prefill only: per layer the
                       column sums over the visual tokens, every head, of the suffix
                       rows and -- for a pixel request -- of the prefix rows.
``MemoryPrefix``       the image prefix in GPU memory + the request cache
                       (``mmimpress.serve.PrefixCache``, the cache of the SSD paths).
``serve``              one stored request: FullLoad (every row, no mask) or a
                       per-layer row selection (selected rows + separators copied,
                       everything else masked) -- the GPU writes and the mask of
                       ``LayerSelector`` (FullLoad) / ``PackedPrefixSelector``
                       (``row_order="original"``), then ``Server._decode``.
selection helpers      ``keep_count``, ``topk_rows``, ``order_rows``, ``random_order``.
recall helpers         ``recall_table``, ``pairwise_overlap``.
"""
from __future__ import annotations

import hashlib

import numpy as np
import torch
import transformers.models.llama.modeling_llama as ml

from mmimpress.serve import BIAS, PrefixCache, bias_from_keep

RATIOS = (50, 25, 10, 5)                 # per cent of the visual-content tokens; the axis order of HyperInfer Fig. 4
STATIC = ("history", "image", "random")
DYNAMIC = ("q", "h")


# ------------------------------------------------------------------ counts
def keep_count(n_content, percent):
    """k = ceil(percent/100 * n_content), integer arithmetic; at 25 this is ``(n + 3) // 4`` (Ours)."""
    n, p = int(n_content), int(percent)
    assert n > 0 and 0 < p <= 100
    return max(1, min(n, -(-n * p // 100)))


# ---------------------------------------------------------------- capture
class AttentionColumns:
    """Column sums of the visual tokens, taken from the attention probabilities the model computed.

    Wraps ``modeling_llama.eager_attention_forward`` while a request runs (the wrapper
    only reads the returned weights).  First call per layer = the request's prefill;
    later calls (decoding steps) are ignored.

    * pixel request (square weights, rows = the whole prompt):
        ``prefix[l]`` = rows [0, p0)  -> visual columns, summed over rows and every head
        ``suffix[l]`` = rows [p0, n)  -> visual columns, summed over rows and every head
    * stored request (rows = the suffix tokens, columns = prefix + suffix):
        ``suffix[l]`` = every row     -> visual columns, summed over rows and every head

    Sums are float32 (the weights are the model's own dtype).
    """

    def __init__(self, v_start, v_num):
        self.v_start, self.v_num = int(v_start), int(v_num)
        self._prefix, self._suffix = {}, {}
        self.rows = None
        self.kind = None
        self._prev = None

    def __enter__(self):
        if self._prev is not None:
            raise RuntimeError("AttentionColumns is single-use")
        self._prev = ml.eager_attention_forward
        ml.eager_attention_forward = self._forward
        return self

    def __exit__(self, *exc):
        assert ml.eager_attention_forward == self._forward, "eager attention was replaced while the capture was active"
        ml.eager_attention_forward = self._prev

    def _forward(self, module, query, key, value, attention_mask, **kw):
        out = self._prev(module, query, key, value, attention_mask, **kw)
        li = getattr(module, "layer_idx", None)
        if li is None or li in self._suffix:
            return out
        w = out[1]
        v0, p0 = self.v_start, self.v_start + self.v_num
        assert w.dim() == 4 and w.shape[0] == 1, tuple(w.shape)
        rows, cols = int(w.shape[-2]), int(w.shape[-1])
        if rows == cols:                               # pixel request
            assert cols > p0, (cols, p0)
            self._prefix[li] = w[0, :, :p0, v0:p0].sum(dim=(0, 1), dtype=torch.float32)
            self._suffix[li] = w[0, :, p0:, v0:p0].sum(dim=(0, 1), dtype=torch.float32)
            kind, n_suffix = "pixel", cols - p0
        else:                                          # stored request: the rows are the suffix
            assert cols == p0 + rows, (rows, cols, p0)
            self._suffix[li] = w[0, :, :, v0:p0].sum(dim=(0, 1), dtype=torch.float32)
            kind, n_suffix = "stored", rows
        assert self.kind in (None, kind) and self.rows in (None, n_suffix)
        self.kind, self.rows = kind, n_suffix
        return out

    def suffix(self):
        """(L, v_num) float32 on the capture's device."""
        layers = sorted(self._suffix)
        assert layers and layers == list(range(len(layers))), layers
        return torch.stack([self._suffix[li] for li in layers])

    def prefix(self):
        layers = sorted(self._prefix)
        assert layers and layers == list(range(len(layers))), layers
        return torch.stack([self._prefix[li] for li in layers])


# ----------------------------------------------------------- memory prefix
class MemoryPrefix:
    """One image's prefix K/V in GPU memory, in the bytes of the FullLoad (raster) store.

    ``layers``: the captured turn-1 cache, a list of (k, v), each (1, H, n, hd), n >= prefix_len.
    The conversions are those of ``mmimpress.store.write_image_store``: system rows
    ``k[0, :, :v_start].to(float16)``, visual rows ``k[0, :, v_start:prefix_len]`` token-major
    ``.to(float16)``.  Reading them back is ``.to(bfloat16)`` in ``PrefixCache`` (the SSD paths
    convert the same float16 values).
    """

    def __init__(self, layers, v_start, v_num, separators, device):
        v_start, v_num = int(v_start), int(v_num)
        prefix_len = v_start + v_num
        H, hd = int(layers[0][0].shape[1]), int(layers[0][0].shape[3])
        for k, v in layers:
            assert k.shape == v.shape and k.dim() == 4 and k.shape[0] == 1 and k.shape[2] >= prefix_len, tuple(k.shape)
        sep = sorted(int(i) for i in separators)
        assert sep == sorted(set(sep)) and all(0 <= i < v_num for i in sep)
        self.meta = {"v_token_start": v_start, "v_token_num": v_num, "prefix_len": prefix_len, "num_layers": len(layers),
                     "num_heads": H, "head_dim": hd, "newline_idx": sep, "n_spatial": v_num - len(sep), "dtype": "float16"}
        td = torch.float16
        sys_kv = {"k": torch.stack([k[0, :, :v_start].to(td).cpu() for k, _ in layers]),
                  "v": torch.stack([v[0, :, :v_start].to(td).cpu() for _, v in layers])}
        self.k = [k[0, :, v_start:prefix_len].permute(1, 0, 2).to(td).contiguous().to(device) for k, _ in layers]
        self.v = [v[0, :, v_start:prefix_len].permute(1, 0, 2).to(td).contiguous().to(device) for _, v in layers]
        assert all(t.shape == (v_num, H, hd) and t.dtype == td for t in self.k + self.v)
        self.device = device
        self.cache = PrefixCache(self.meta, sys_kv, device)
        self.sep = torch.tensor(sep, dtype=torch.long, device=device)
        content = torch.ones(v_num, dtype=torch.bool, device=device)
        content[self.sep] = False
        self.content_mask = content
        self.content = content.nonzero(as_tuple=True)[0]                 # ascending original indices of the content tokens
        self.n_content = int(self.content.numel())

    def nbytes(self):
        return sum(t.numel() * t.element_size() for t in self.k + self.v)

    def close(self):
        self.k = self.v = None
        self.cache = None


def keep_mask(mem, rows):
    """(v_num,) bool on the device: the content rows of one layer + the separators."""
    keep = torch.zeros(mem.meta["v_token_num"], dtype=torch.bool, device=mem.device)
    keep[rows] = True
    assert int(keep.sum()) == int(rows.numel()) and not bool(keep[mem.sep].any()), "rows must be distinct content tokens"
    keep[mem.sep] = True
    return keep


@torch.no_grad()
def serve(server, mem, suffix_ids, rows=None, *, poison=False, write_all=False, capture=None, check_untouched=False):
    """One stored request from the memory prefix.  Returns (answer, timing dict of ``Server._decode``, info).

    ``rows=None``: FullLoad -- every visual row of every layer is written, no mask
    (``LayerSelector`` in mode "fullload").
    ``rows``: list over layers of ascending LongTensors of content-token indices -- those rows and the
    separators are written to their original positions and every other visual position is masked
    (``PackedPrefixSelector._scatter_layer`` of an original-order store).

    ``poison``: the source rows that are not selected are NaN (a copy of the layer block) -- a request that
    takes any of them produces NaN.  ``write_all``: every visual row is written and only the mask hides the
    unselected ones.  ``capture``: an ``AttentionColumns`` to attach.  ``check_untouched``: after the
    request, the cache rows of masked positions must still be zero.
    """
    m = mem.meta
    L, vn, v0 = m["num_layers"], m["v_token_num"], m["v_token_start"]
    dev = mem.device
    BIAS.clear()
    cache = mem.cache.new_request()
    keeps = None
    try:
        if rows is None:
            assert not poison and not write_all
            for li in range(L):
                mem.cache.write_full(li, "k", mem.k[li])
                mem.cache.write_full(li, "v", mem.v[li])
        else:
            assert len(rows) == L and not (poison and write_all)
            keeps = []
            for li in range(L):
                r = rows[li]
                keep = keep_mask(mem, r)
                for kind, src in (("k", mem.k[li]), ("v", mem.v[li])):
                    if poison:
                        src = src.clone()
                        src[~keep] = float("nan")
                    if write_all:
                        mem.cache.write_full(li, kind, src)
                    else:
                        if r.numel():
                            mem.cache.write(li, kind, r, src.index_select(0, r))
                        if mem.sep.numel():
                            mem.cache.write(li, kind, mem.sep, src.index_select(0, mem.sep))
                keeps.append(keep)
                BIAS[li] = bias_from_keep(keep, m, dev)
        if capture is not None:
            with capture:
                answer, first, timing = server._decode(cache, suffix_ids, m["prefix_len"])
        else:
            answer, first, timing = server._decode(cache, suffix_ids, m["prefix_len"])
        info = {"masked": rows is not None, "bias_layers": len(BIAS)}
        if check_untouched and keeps is not None and not write_all:
            ok = True
            for li in range(L):
                hidden = (~keeps[li]).nonzero(as_tuple=True)[0] + v0
                if hidden.numel():
                    ok &= not bool(mem.cache.k[li][0, :, hidden].any()) and not bool(mem.cache.v[li][0, :, hidden].any())
            info["masked_cache_rows_zero"] = bool(ok)
    finally:
        BIAS.clear()
        mem.cache.k = None
        mem.cache.v = None
        del cache
    return answer, timing, info


# --------------------------------------------------------------- selection
def topk_rows(importance, mem, k):
    """Per layer the k content tokens with the largest importance: (L, v_num) -> list of ascending LongTensors.

    Separators are excluded (-inf), as in ``impress_official`` (``importance[:, sep] = -inf``; ``torch.topk``).
    """
    imp = importance.clone()
    if mem.sep.numel():
        imp[:, mem.sep] = float("-inf")
    top = torch.topk(imp, int(k), dim=1, largest=True).indices
    return [torch.sort(top[li]).values for li in range(top.shape[0])]


def order_rows(order, mem, k):
    """The first k tokens of one order (content tokens only), ascending; the same set in every layer."""
    head = torch.as_tensor(list(order[:int(k)]), dtype=torch.long, device=mem.device)
    assert head.numel() == int(k) and bool(mem.content_mask[head].all()) and head.unique().numel() == int(k)
    rows = torch.sort(head).values
    return [rows] * mem.meta["num_layers"]


def random_order(content, seed, image_id):
    """A fixed random order of the content tokens of one image (seed from the image id; numpy Generator)."""
    digest = hashlib.sha256(f"{int(seed)}:{image_id}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
    content = [int(i) for i in content]
    return [content[i] for i in rng.permutation(len(content))]


def rows_to_mask(rows, v_num):
    """list over layers of index tensors -> (L, v_num) bool on the rows' device."""
    out = torch.zeros(len(rows), int(v_num), dtype=torch.bool, device=rows[0].device)
    for li, r in enumerate(rows):
        out[li, r] = True
    return out


# ------------------------------------------------------------------ recall
def recall_table(static_masks, dynamic_masks, dynamic_importance, content_mask, k):
    """Per layer: set recall and attention-mass recall of the static sets against one dynamic definition.

    static_masks: {name: (L, v_num) bool}; dynamic_masks: (L, v_num) bool (the dynamic top-k);
    dynamic_importance: (L, v_num) float32; content_mask: (v_num,) bool.
    Returns {"recall": {name: (L,)}, "mass": {name: (L,)}, "dynamic_mass": (L,)} as float64 numpy:
      recall = |static ∩ dynamic| / k
      mass   = sum of the dynamic importance over the static set / sum over every content token
      dynamic_mass = the same ratio for the dynamic set itself (the largest value any k tokens can reach)
    """
    imp = dynamic_importance.double() * content_mask.double().unsqueeze(0)
    total = imp.sum(dim=1)
    assert bool((total > 0).all())
    out = {"recall": {}, "mass": {}, "dynamic_mass": ((imp * dynamic_masks).sum(dim=1) / total).cpu().numpy()}
    for name, sm in static_masks.items():
        out["recall"][name] = ((sm & dynamic_masks).sum(dim=1).double() / float(k)).cpu().numpy()
        out["mass"][name] = ((imp * sm).sum(dim=1) / total).cpu().numpy()
    return out


def pairwise_overlap(masks, groups, k):
    """Overlap |A ∩ B| / k between the sets of different requests of one image.

    masks: (n, L, v_num) bool, one set family per request; groups: length-n list (dialogue id of each request).
    Returns {"same": (sum (L,), pairs), "different": (sum (L,), pairs)}: pairs inside one dialogue / across dialogues.
    """
    n, L = int(masks.shape[0]), int(masks.shape[1])
    out = {"same": [np.zeros(L), 0], "different": [np.zeros(L), 0]}
    if n < 2:
        return out
    mf = masks.permute(1, 0, 2).float()                                  # (L, n, v)
    inter = torch.bmm(mf, mf.transpose(1, 2)).double().cpu().numpy() / float(k)      # (L, n, n)
    for i in range(n):
        for j in range(i + 1, n):
            slot = out["same" if groups[i] == groups[j] else "different"]
            slot[0] += inter[:, i, j]
            slot[1] += 1
    return out
