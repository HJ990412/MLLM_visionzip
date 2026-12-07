"""Image-only VisionZip importance on the Qwen3-VL vision tower.

The official VisionZip repository (JIA-Lab-research/VisionZip, commit
``8f86b55c6f000eb033e6912538af2dd7dcb30502``) has code for Qwen2.5-VL only
(``Qwen2_5_VL/qwen2_5vl_visionzip.py``), none for Qwen3-VL.  The definition used here is the one
``mmimpress/qwen25/vision.py`` took from that file, applied to the Qwen3-VL ViT:

    last ViT block, post-softmax attention  ->  per head, sum over query rows (received
    attention)  ->  mean over heads  ->  mean inside each 2x2 merger group

Differences that come from the model, not from the definition: every Qwen3-VL ViT block attends
over the whole image (no window blocks, so there is no window order to undo -- patches arrive in
merger-group order and group g is image token g), and the tower runs with eager attention here,
so the probabilities are the ones the block itself computed (no second pass, no extra softmax).
The vision forward, the merger, DeepStack and every visual token are left as they are.
"""
from __future__ import annotations

import time

import torch
import transformers.models.qwen3_vl.modeling_qwen3_vl as mq

VISIONZIP_COMMIT = "8f86b55c6f000eb033e6912538af2dd7dcb30502"
SCORE_SOURCE = "last_vision_block_post_softmax_received_attention"
DEFINITION_SOURCE = "mmimpress/qwen25/vision.py (VisionZip Qwen2_5_VL); no Qwen3-VL code in the official repository"


def received_attention(weights: torch.Tensor) -> torch.Tensor:
    """(heads, P, P) attention probabilities -> (P,) float32: rows summed per head, heads averaged."""
    if weights.dim() != 3 or weights.shape[-1] != weights.shape[-2]:
        raise ValueError("expected (heads, patches, patches) attention probabilities")
    return weights.float().sum(dim=1).mean(dim=0)


def merge_group_scores(patch_scores: torch.Tensor, merge_size: int) -> torch.Tensor:
    """(P,) patch scores in merger-group order -> (P / merge_size^2,) image-token scores."""
    unit = int(merge_size) ** 2
    if patch_scores.dim() != 1 or patch_scores.numel() % unit:
        raise ValueError("patch count is not a multiple of the merger group size")
    return patch_scores.view(-1, unit).mean(dim=1)


class VisionScoreCapture:
    """Reads the last ViT block's attention during one normal vision forward.

    ``scores`` (CPU float32, one per image token, image-token order) is available after the
    forward.  ``seconds`` is the synchronized time the score arithmetic added to the request.
    """

    def __init__(self, model):
        self.visual = model.visual
        self.attn = self.visual.blocks[len(self.visual.blocks) - 1].attn
        self.merge = int(self.visual.spatial_merge_size)
        self.scores = None
        self.calls = 0
        self.seconds = 0.0
        self.patches = None
        self._prev = None

    def __enter__(self):
        if self._prev is not None:
            raise RuntimeError("VisionScoreCapture is single-use")
        if self.visual.config._attn_implementation != "eager":
            raise RuntimeError("the vision tower must run eager attention")
        self._prev = mq.eager_attention_forward
        mq.eager_attention_forward = self._forward
        return self

    def __exit__(self, *exc):
        assert mq.eager_attention_forward == self._forward, "eager attention was replaced while the capture was active"
        mq.eager_attention_forward = self._prev

    def _forward(self, module, query, key, value, attention_mask, **kw):
        out = self._prev(module, query, key, value, attention_mask, **kw)
        if module is not self.attn:
            return out
        weights = out[1]
        if weights.is_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        if self.calls or weights.shape[0] != 1:
            raise RuntimeError("expected one image and one last-block attention call")
        self.patches = int(weights.shape[-1])
        self.scores = merge_group_scores(received_attention(weights[0]), self.merge).cpu()
        if weights.is_cuda:
            torch.cuda.synchronize()
        self.seconds += time.perf_counter() - t0
        self.calls += 1
        return out
