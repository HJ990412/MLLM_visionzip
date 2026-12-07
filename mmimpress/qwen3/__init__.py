"""Qwen3-VL-8B-Instruct port: ReComp, FullLoad, IMPRESS / HyperInfer and Ours.

``runner``   model load, prompt, pixel request (ReComp and every turn 1), cache-hit decode
``vision``   image-only VisionZip importance on the Qwen3-VL ViT
``store``    native-BF16 KV stores (raster / IMPRESS layout / packed) and their readers
``serve``    the three stored-KV requests and the per-layer selectors

Contract: docs/qwen3_mtgqa_contract.md.
"""
