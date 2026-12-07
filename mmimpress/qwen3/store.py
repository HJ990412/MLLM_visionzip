"""Native-BF16 prefix-KV stores of one image for Qwen3-VL.

The stored prefix is ``[text before the image | image tokens | <|vision_end|>]``.  In the terms
of ``mmimpress.store`` (whose reader and chunk addressing are used as they are):

    v_token_start   index of the first image token
    v_token_num     N + 1: the N image tokens and ``<|vision_end|>`` (visual-local index N)
    newline_idx     [N] -- ``<|vision_end|>`` plays the role LLaVA's row separators play:
                    always loaded, never a candidate, never part of a budget
    num_heads       the KV heads that are stored (8); ``query_heads`` (32) is recorded next to it
    dtype           "float16": a 16-bit container.  The bits are the model's bfloat16 values
                    (``kv_bits``); nothing is converted on the way in or out.

Three kinds, all with ``sys_kv.pt`` (the rows before the image, loaded at activation):

  raster    ``layer_xx/{k,v}.bin``: (v_token_num, 8, 128) per layer, original token order.
            FullLoad reads it layer by layer.
  official  the IMPRESS layout of ``mmimpress.impress_official`` (K and V in separate files,
            64-token chunks, per-layer order [vision_end | image tokens by descending turn-1
            importance]) with one change for grouped-query attention: ``probe_k.bin`` holds the
            key of the KV head(s) that query heads 0, 1, 2 read (KV head 0 -> one head instead
            of three), followed by the same float32 prefix-row importance trailer (3, v_num).
  packed    ``kv_packed.bin``: (layers, 2, 8, k + 1, 128) -- the k = ceil(0.25 N) image tokens
            of highest image-only VisionZip importance in ORIGINAL token order, then
            ``<|vision_end|>``.  One ``preadv`` reads the file.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch

from mmimpress import impress_official as io_
from mmimpress.store import META_NAME, ChunkReader, IOCounter, load_meta, n_chunks

CHUNK_TOKENS = io_.CHUNK_TOKENS
PROBE_QUERY_HEADS = io_.PROBE_HEADS                 # (0, 1, 2): --sele-head 0 1 2 of the public code
PACKED_NAME = "kv_packed.bin"
RASTER, OFFICIAL, PACKED = "raster", "official", "packed"
KV_BITS = "bfloat16"
PACKED_FORMAT = "qwen3_bf16_uniform25_original_order_packed_v1"
KEEP_RATIO = 0.25


# ------------------------------------------------------------------ bits
def bf16_to_numpy(t: torch.Tensor) -> np.ndarray:
    """The bfloat16 bits of ``t`` as a C-contiguous 16-bit array (float16 container)."""
    if t.dtype != torch.bfloat16:
        raise TypeError(f"expected bfloat16, got {t.dtype}")
    return t.contiguous().view(torch.int16).cpu().numpy().view(np.float16)


def bits_to_bf16(a) -> torch.Tensor:
    """A 16-bit container (numpy array or float16/int16 tensor) read as bfloat16 -- no conversion."""
    if isinstance(a, np.ndarray):
        a = torch.from_numpy(np.ascontiguousarray(a).view(np.int16))
    if a.dtype == torch.bfloat16:
        return a
    if a.dtype not in (torch.float16, torch.int16):
        raise TypeError(f"expected a 16-bit container, got {a.dtype}")
    return a.contiguous().view(torch.bfloat16)


def keep_count(n_image_tokens: int, ratio: float = KEEP_RATIO) -> int:
    """k = ceil(ratio * N), the same in every layer."""
    return max(1, min(int(n_image_tokens), math.ceil(ratio * int(n_image_tokens))))


def kv_head_of_query_head(query_heads: int, kv_heads: int) -> list[int]:
    """``repeat_kv``: query head h reads KV head h // (query_heads // kv_heads)."""
    if query_heads % kv_heads:
        raise ValueError("query heads must be a multiple of KV heads")
    group = query_heads // kv_heads
    return [h // group for h in range(query_heads)]


def probe_key_heads(query_heads: int, kv_heads: int, probe=PROBE_QUERY_HEADS):
    """(KV heads stored in the probe sidecar, column of the sidecar each probe query head reads)."""
    kv = [kv_head_of_query_head(query_heads, kv_heads)[h] for h in probe]
    stored = sorted(set(kv))
    return stored, [stored.index(h) for h in kv]


def stable_order(scores) -> list[int]:
    """Descending importance, lower index first on ties."""
    s = torch.as_tensor(scores, dtype=torch.float32)
    if s.dim() != 1 or not bool(torch.isfinite(s).all()):
        raise ValueError("importance must be a finite vector")
    return torch.argsort(s, descending=True, stable=True).tolist()


def select_original_order(scores, ratio: float = KEEP_RATIO) -> list[int]:
    """The k most important image tokens, returned in original token order."""
    order = stable_order(scores)
    return sorted(order[:keep_count(len(order), ratio)])


def _sha(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _write(path: Path, payload, timing: dict):
    t0 = time.perf_counter()
    with open(path, "wb") as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())                     # dirty pages cannot be evicted: cold reads need this
    timing["write_ms"] = timing.get("write_ms", 0.0) + (time.perf_counter() - t0) * 1e3
    timing["bytes"] = timing.get("bytes", 0) + len(payload)


def _base_meta(layers, v_start, n_image, prefix_ids, query_heads, extra):
    L = len(layers)
    H, hd = int(layers[0][0].shape[1]), int(layers[0][0].shape[3])
    vn = n_image + 1
    prefix_len = v_start + vn
    if len(prefix_ids) != prefix_len:
        raise ValueError("prefix ids do not cover [text | image | vision_end]")
    for k, v in layers:
        if k.shape != (1, H, prefix_len, hd) or v.shape != k.shape or k.dtype != torch.bfloat16 or v.dtype != torch.bfloat16:
            raise ValueError("expected native BF16 (1, kv_heads, prefix_len, head_dim) K and V")
    meta = {"v_token_start": int(v_start), "v_token_num": int(vn), "prefix_len": int(prefix_len), "num_layers": L,
            "num_heads": H, "query_heads": int(query_heads), "head_dim": hd, "dtype": "float16", "kv_bits": KV_BITS,
            "chunk_size": CHUNK_TOKENS, "n_chunks_per_layer": n_chunks(vn, CHUNK_TOKENS), "newline_idx": [int(n_image)],
            "n_spatial": int(n_image), "prefix_input_ids": [int(x) for x in prefix_ids],
            "kv_head_of_query_head": kv_head_of_query_head(query_heads, H),
            "row_bytes": H * hd * 2, "structural": "rows before the image in sys_kv.pt; <|vision_end|> is visual-local row N"}
    meta.update(extra or {})
    return meta


def _write_sys(out_dir, layers, v_start, timing):
    sys_k = torch.stack([k[0, :, :v_start] for k, _ in layers]).cpu()
    sys_v = torch.stack([v[0, :, :v_start] for _, v in layers]).cpu()
    t0 = time.perf_counter()
    path = Path(out_dir) / "sys_kv.pt"
    torch.save({"k": sys_k, "v": sys_v}, path)
    with open(path, "rb") as f:
        os.fsync(f.fileno())
    timing["write_ms"] = timing.get("write_ms", 0.0) + (time.perf_counter() - t0) * 1e3
    timing["bytes"] = timing.get("bytes", 0) + path.stat().st_size


def _finish(out_dir, meta, timing):
    out_dir = Path(out_dir)
    t0 = time.perf_counter()
    with open(out_dir / META_NAME, "w") as f:
        json.dump(meta, f, indent=1)
        f.flush()
        os.fsync(f.fileno())
    timing["write_ms"] += (time.perf_counter() - t0) * 1e3
    timing["bytes"] += (out_dir / META_NAME).stat().st_size
    return meta


def _visual_block(t, v_start, prefix_len):
    """(1, H, prefix_len, hd) -> (v_num, H, hd): token-major visual rows."""
    return t[0, :, v_start:prefix_len].permute(1, 0, 2)


# ---------------------------------------------------------------- writers
def write_raster_store(out_dir, layers, v_start, n_image, prefix_ids, *, query_heads, extra=None, timing_out=None):
    """FullLoad's store: every visual row of every layer, original token order."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    timing = {}
    meta = _base_meta(layers, v_start, n_image, prefix_ids, query_heads, extra)
    meta.update(store_kind=RASTER, probe_heads=0, reordered=False)
    _write_sys(out_dir, layers, v_start, timing)
    total = 0
    for li, (k, v) in enumerate(layers):
        ldir = out_dir / f"layer_{li:02d}"
        ldir.mkdir()
        for name, t in (("k", k), ("v", v)):
            payload = bf16_to_numpy(_visual_block(t, v_start, meta["prefix_len"])).tobytes()
            _write(ldir / f"{name}.bin", payload, timing)
            total += len(payload)
    meta["bytes_visual_kv"] = total
    _finish(out_dir, meta, timing)
    if timing_out is not None:
        timing_out.update(timing)
    return meta


def probe_block_bytes(meta):
    """(probe-key bytes, prefix-row trailer bytes) of one layer's probe sidecar."""
    vn, hd = int(meta["v_token_num"]), int(meta["head_dim"])
    return vn * len(meta["probe_key_kv_heads"]) * hd * 2, int(meta["probe_heads"]) * vn * 4


def write_official_store(out_dir, layers, v_start, n_image, prefix_ids, prefix_rows, order_scores, *, query_heads,
                         extra=None, timing_out=None):
    """The IMPRESS layout, written directly in its per-layer stored order.

    prefix_rows   (L, 3, v_num) float32: probe query heads' prefix-row column sums (turn 1)
    order_scores  (L, v_num) float32: every head, every row column sums (turn 1)
    Per layer the order is ``impress_official.layer_order``: [vision_end | image tokens by
    descending ``order_scores``].  K, V, the probe key and the trailer use the same order.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    timing = {}
    meta = _base_meta(layers, v_start, n_image, prefix_ids, query_heads, extra)
    L, vn, H = meta["num_layers"], meta["v_token_num"], meta["num_heads"]
    probe = len(PROBE_QUERY_HEADS)
    prefix_rows = torch.as_tensor(prefix_rows, dtype=torch.float32).cpu()
    order_scores = torch.as_tensor(order_scores, dtype=torch.float32).cpu()
    if tuple(prefix_rows.shape) != (L, probe, vn) or tuple(order_scores.shape) != (L, vn):
        raise ValueError(f"expected ({L}, {probe}, {vn}) and ({L}, {vn}), got {tuple(prefix_rows.shape)} and {tuple(order_scores.shape)}")
    if not (torch.isfinite(prefix_rows).all() and torch.isfinite(order_scores).all()):
        raise ValueError("turn-1 attention statistics are not finite")
    stored_heads, column = probe_key_heads(query_heads, H)
    separators = meta["newline_idx"]
    _write_sys(out_dir, layers, v_start, timing)
    orders, total, probe_bytes = [], 0, 0
    order_ms = 0.0
    for li, (k, v) in enumerate(layers):
        t0 = time.perf_counter()
        perm = io_.layer_order(order_scores[li], separators)
        order_ms += (time.perf_counter() - t0) * 1e3
        if sorted(perm) != list(range(vn)):
            raise ValueError("layer order is not a permutation")
        index = torch.tensor(perm, dtype=torch.long, device=k.device)
        ldir = out_dir / f"layer_{li:02d}"
        ldir.mkdir()
        kb = _visual_block(k, v_start, meta["prefix_len"]).index_select(0, index)
        vb = _visual_block(v, v_start, meta["prefix_len"]).index_select(0, index)
        for name, block in (("k", kb), ("v", vb)):
            payload = bf16_to_numpy(block).tobytes()
            _write(ldir / f"{name}.bin", payload, timing)
            total += len(payload)
        trailer = np.ascontiguousarray(prefix_rows[li].numpy()[:, np.asarray(perm)].astype("<f4"))
        payload = bf16_to_numpy(kb[:, stored_heads]).tobytes() + trailer.tobytes()
        _write(ldir / "probe_k.bin", payload, timing)
        probe_bytes += len(payload)
        orders.append([int(x) for x in perm])
    meta.update(store_kind=OFFICIAL, probe_heads=probe, probe_query_heads=list(PROBE_QUERY_HEADS),
                probe_key_kv_heads=stored_heads, probe_key_column_of_probe_head=column,
                order=orders, order_is_per_layer=True, newline_stored=[list(range(len(separators))) for _ in range(L)],
                reordered=True, physical_layout=io_.LAYOUT, storage_policy="full",
                probe_sidecar_trailer={"content": io_.TRAILER, "dtype": "<f4", "shape": [probe, vn],
                                       "offset_bytes": vn * len(stored_heads) * meta["head_dim"] * 2, "bytes": probe * vn * 4,
                                       "order": "stored", "rows": "text before the image + image + vision_end positions"},
                bytes_visual_kv=total, bytes_probe_sidecar=probe_bytes, order_ms=order_ms)
    io_.validate_official_store(meta)
    _finish(out_dir, meta, timing)
    if timing_out is not None:
        timing_out.update(timing)
    return meta


def write_packed_store(out_dir, layers, v_start, n_image, prefix_ids, scores, *, query_heads, ratio=KEEP_RATIO,
                       extra=None, timing_out=None):
    """Ours: the k = ceil(ratio N) image tokens of highest importance, original order, one file."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    timing = {}
    meta = _base_meta(layers, v_start, n_image, prefix_ids, query_heads, extra)
    scores = torch.as_tensor(scores, dtype=torch.float32).cpu()
    if scores.numel() != n_image:
        raise ValueError("one importance score per image token is required")
    selected = select_original_order(scores, ratio)
    k_keep = len(selected)
    rows = torch.tensor([v_start + i for i in selected] + [v_start + n_image], dtype=torch.long, device=layers[0][0].device)
    _write_sys(out_dir, layers, v_start, timing)
    # (L, 2, H, k + 1, hd): each layer's K (then V) is one contiguous head-major block
    block = torch.stack([torch.stack([k[0].index_select(1, rows), v[0].index_select(1, rows)]) for k, v in layers])
    payload = bf16_to_numpy(block).tobytes()
    _write(out_dir / PACKED_NAME, payload, timing)
    L, H, hd = meta["num_layers"], meta["num_heads"], meta["head_dim"]
    assert len(payload) == L * 2 * H * (k_keep + 1) * hd * 2
    meta.update(store_kind=PACKED, store_format=PACKED_FORMAT, storage_policy="uniform25_packed", probe_heads=0, reordered=False,
                row_order="original", keep_ratio=float(ratio), k_keep=k_keep, k_per_layer=[k_keep] * L,
                selected_original_indices=selected, packed_rows=k_keep + 1, packed_shape=[L, 2, H, k_keep + 1, hd],
                packed_total_bytes=len(payload), packed_sha256=hashlib.sha256(payload).hexdigest(),
                importance="image-only VisionZip (last ViT block, received attention, head mean, merger-group mean)",
                importance_sha256=hashlib.sha256(scores.numpy().astype("<f4").tobytes()).hexdigest(),
                layout_uses_dataset_question=False, llm_used_for_layout_scoring=False, bytes_visual_kv=len(payload))
    _finish(out_dir, meta, timing)
    if timing_out is not None:
        timing_out.update(timing)
    return meta


# ---------------------------------------------------------------- reading
def read_probe_block(reader, layer, counter=None):
    """One read of a layer's probe sidecar.

    Returns (probe keys (v_num, stored KV heads, hd) as stored bits, prefix-row importance
    (3, v_num) float32).  Counted under kind ``probe``.
    """
    m = reader.meta
    vn, hd, width = int(m["v_token_num"]), int(m["head_dim"]), len(m["probe_key_kv_heads"])
    key_bytes, trailer_bytes = probe_block_bytes(m)
    blobs = reader._read(layer, "probe_k", [(0, key_bytes + trailer_bytes)], counter, "probe", m["n_chunks_per_layer"])
    buf = blobs[0][1]
    keys = np.frombuffer(buf, dtype=np.float16, count=vn * width * hd)
    rows = np.frombuffer(buf, dtype="<f4", count=int(m["probe_heads"]) * vn, offset=key_bytes)
    return torch.from_numpy(keys.copy()).view(vn, width, hd), torch.from_numpy(rows.copy()).view(int(m["probe_heads"]), vn)


def drop_page_cache(paths) -> int:
    """POSIX_FADV_DONTNEED on every file; returns the number of files."""
    n = 0
    for p in paths:
        fd = os.open(p, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
        n += 1
    return n


def resident_pages(path) -> tuple[int, int]:
    """(pages of the file in the page cache, pages of the file) via mincore; evidence only."""
    import ctypes
    import mmap
    size = os.path.getsize(path)
    if size == 0:
        return 0, 0
    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    libc.mmap.restype = ctypes.c_void_p
    libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
    libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_ubyte)]
    libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    pages = (size + mmap.PAGESIZE - 1) // mmap.PAGESIZE
    vec = (ctypes.c_ubyte * pages)()
    fd = os.open(path, os.O_RDONLY)
    try:
        ptr = libc.mmap(None, size, mmap.PROT_READ, mmap.MAP_SHARED, fd, 0)
        if ptr is None or ptr == ctypes.c_void_p(-1).value:
            raise OSError(ctypes.get_errno(), "mmap failed")
        try:
            if libc.mincore(ptr, size, vec) != 0:
                raise OSError(ctypes.get_errno(), "mincore failed")
        finally:
            libc.munmap(ptr, size)
    finally:
        os.close(fd)
    return sum(b & 1 for b in vec), pages


class PrefixCache:
    """GPU prefix K/V of a FullLoad / IMPRESS / HyperInfer request (full prefix length).

    ``new_request`` allocates zeroed rows, restores the rows before the image and binds ``k`` / ``v``
    to the tensors the model's cache object holds, so a per-layer hook's write lands where that
    layer's attention reads.  Visual rows are filled only by reads; unfilled rows are masked.
    Stored values arrive as 16-bit containers and are re-read as bfloat16 (no conversion).
    """

    def __init__(self, meta, sys_kv, device, model_config):
        self.meta, self.device, self.config = meta, device, model_config
        self.v_start = int(meta["v_token_start"])
        self.sys_k = sys_kv["k"].to(device)          # (L, H, v_start, hd) bf16
        self.sys_v = sys_kv["v"].to(device)
        if self.sys_k.dtype != torch.bfloat16:
            raise TypeError("sys_kv.pt must hold bfloat16")
        self.k = self.v = None

    def new_request(self):
        m = self.meta
        L, H, P, hd = int(m["num_layers"]), int(m["num_heads"]), int(m["prefix_len"]), int(m["head_dim"])
        K = torch.zeros((L, 1, H, P, hd), device=self.device, dtype=torch.bfloat16)
        V = torch.zeros((L, 1, H, P, hd), device=self.device, dtype=torch.bfloat16)
        K[:, 0, :, :self.v_start] = self.sys_k
        V[:, 0, :, :self.v_start] = self.sys_v
        self.k = [K[li] for li in range(L)]
        self.v = [V[li] for li in range(L)]
        return cache_from_tensors(self.config, self.k, self.v)

    def write(self, layer, kind, rows, vals):
        """rows: stored visual positions; vals: (n, kv_heads, head_dim) stored bits."""
        buf = (self.k if kind == "k" else self.v)[layer]
        idx = rows.to(self.device) + self.v_start
        buf[0, :, idx, :] = bits_to_bf16(vals).to(self.device).permute(1, 0, 2)

    def write_full(self, layer, kind, block):
        """block: (v_num, kv_heads, head_dim) stored bits, stored order."""
        buf = (self.k if kind == "k" else self.v)[layer]
        buf[0, :, self.v_start:, :] = bits_to_bf16(block).to(self.device).permute(1, 0, 2)


def cache_from_tensors(model_config, keys, values):
    """A ``DynamicCache`` whose layers ARE the given tensors (no copy)."""
    from transformers import DynamicCache
    cache = DynamicCache(config=model_config)
    if len(cache.layers) != len(keys):
        raise AssertionError("cache layer count differs from the decoder")
    for layer, k, v in zip(cache.layers, keys, values):
        layer.dtype, layer.device = k.dtype, k.device
        layer.keys, layer.values = k, v
        layer.is_initialized = True
    return cache


class KVContext:
    """A raster or official store opened for serving (activation; outside every request timer)."""

    def __init__(self, store_dir, device, model_config):
        t0 = time.perf_counter()
        self.dir = Path(store_dir)
        self.meta = load_meta(self.dir)
        self.kind = self.meta["store_kind"]
        if self.kind not in (RASTER, OFFICIAL) or self.meta.get("kv_bits") != KV_BITS:
            raise ValueError("not a Qwen3 raster / official store")
        if self.kind == OFFICIAL:
            io_.validate_official_store(self.meta)
        self.reader = ChunkReader(self.dir, self.meta, drop_cache=False)
        names = ("k", "v", "probe_k") if self.kind == OFFICIAL else ("k", "v")
        for li in range(int(self.meta["num_layers"])):      # descriptors exist before any worker thread reads
            for name in names:
                self.reader._fd(li, name)
        self.files = sorted(str(p) for p in self.dir.rglob("*.bin"))
        self.cache = PrefixCache(self.meta, torch.load(self.dir / "sys_kv.pt", weights_only=True), device, model_config)
        self.activation = {"kind": self.kind, "event_kind": "activation", "outer_wall_ms": (time.perf_counter() - t0) * 1e3,
                           "files": len(self.files)}

    def drop_all(self):
        return drop_page_cache(self.files)

    def close(self):
        self.reader.close()
        self.cache = None


class PackedContext:
    """A packed store opened for serving: descriptor and page-locked host buffer exist before any timer."""

    def __init__(self, store_dir, device, model_config, pin=True):
        t0 = time.perf_counter()
        self.dir = Path(store_dir)
        self.meta = load_meta(self.dir)
        m = self.meta
        if m.get("store_kind") != PACKED or m.get("store_format") != PACKED_FORMAT or m.get("kv_bits") != KV_BITS:
            raise ValueError("not a Qwen3 packed store")
        self.kind, self.device, self.config = PACKED, device, model_config
        self.path = self.dir / PACKED_NAME
        self.total = int(m["packed_total_bytes"])
        if self.path.stat().st_size != self.total or self.total != int(np.prod(m["packed_shape"])) * 2:
            raise ValueError("packed file length differs from its metadata")
        n = int(m["n_spatial"])
        sel = [int(i) for i in m["selected_original_indices"]]
        if (m["k_keep"] != keep_count(n, m["keep_ratio"]) or len(sel) != m["k_keep"] or sel != sorted(set(sel))
                or any(i < 0 or i >= n for i in sel) or m["packed_rows"] != m["k_keep"] + 1 or m.get("row_order") != "original"):
            raise ValueError("packed selection metadata is inconsistent")
        self.fd = os.open(self.path, os.O_RDONLY)
        self.buffer = torch.empty(self.total, dtype=torch.uint8)
        if pin and torch.cuda.is_available():
            self.buffer = self.buffer.pin_memory()
        self._view = memoryview(self.buffer.numpy())
        sys_kv = torch.load(self.dir / "sys_kv.pt", weights_only=True)
        self.sys_k, self.sys_v = sys_kv["k"].to(device), sys_kv["v"].to(device)
        self.files = [str(self.path)]
        self.activation = {"kind": PACKED, "event_kind": "activation", "outer_wall_ms": (time.perf_counter() - t0) * 1e3,
                           "files": 1, "pinned_buffer_bytes": self.total}

    def drop_all(self):
        return drop_page_cache(self.files)

    def read_all(self, counter=None):
        """Exactly one ``preadv`` of the whole file into the host buffer; returns seconds."""
        t0 = time.perf_counter()
        got = os.preadv(self.fd, [self._view], 0)
        dt = time.perf_counter() - t0
        if got != self.total:
            raise IOError(f"short packed read: {got} != {self.total}")
        if counter is not None:
            counter.record("packed", got, dt, preads=1, units=0)
        return dt

    def assemble(self):
        """Host buffer -> the compact GPU cache [rows before the image | selected image tokens | vision_end]."""
        m = self.meta
        L, _, H, R, hd = m["packed_shape"]
        v0 = int(m["v_token_start"])
        packed = self.buffer.to(self.device).view(torch.bfloat16).view(L, 2, H, R, hd)
        K = torch.empty((L, 1, H, v0 + R, hd), device=self.device, dtype=torch.bfloat16)
        V = torch.empty((L, 1, H, v0 + R, hd), device=self.device, dtype=torch.bfloat16)
        K[:, 0, :, :v0], K[:, 0, :, v0:] = self.sys_k, packed[:, 0]
        V[:, 0, :, :v0], V[:, 0, :, v0:] = self.sys_v, packed[:, 1]
        return cache_from_tensors(self.config, [K[li] for li in range(L)], [V[li] for li in range(L)]), v0 + R

    def close(self):
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None
        self._view = None
        self.buffer = None


def open_context(store_dir, device, model_config):
    kind = load_meta(store_dir)["store_kind"]
    return PackedContext(store_dir, device, model_config) if kind == PACKED else KVContext(store_dir, device, model_config)


def file_inventory(store_dir) -> dict:
    """{relative path: {"size", "sha256"}} of every file of a store."""
    store_dir = Path(store_dir)
    return {str(p.relative_to(store_dir)): {"size": p.stat().st_size, "sha256": _sha(p)}
            for p in sorted(store_dir.rglob("*")) if p.is_file()}


__all__ = ["CHUNK_TOKENS", "PROBE_QUERY_HEADS", "PACKED_NAME", "RASTER", "OFFICIAL", "PACKED", "KEEP_RATIO", "IOCounter",
           "bf16_to_numpy", "bits_to_bf16", "keep_count", "kv_head_of_query_head", "probe_key_heads", "stable_order",
           "select_original_order", "write_raster_store", "write_official_store", "write_packed_store", "probe_block_bytes",
           "read_probe_block", "drop_page_cache", "resident_pages", "PrefixCache", "cache_from_tensors", "KVContext",
           "PackedContext", "open_context", "file_inventory"]
