"""Supplementary check (not part of the run): where in the visual token sequence do the Dynamic-H and Dynamic-Q sets lie?
4 gate images, first dialogue of each, T1 + T2.  Reads only; writes nothing into the project."""
import json, sys
from pathlib import Path
import torch
import static_dynamic_common as C
from mmimpress import static_dynamic as SD

ROOT = Path("/home/dblab/hj/mllm_v2")
run = ROOT / "runs/static_vs_dynamic_20261209T092601Z"
config = json.loads((run / "config.json").read_text())
model = sys.argv[1]
be = C.Backend(model)
manifest = be.manifest()
by_image = {}
for d in manifest["dialogues"]:
    by_image.setdefault(d["image_id"], []).append(d)
runner, servers = be.load()
server = servers["base"]
out = []
for image_id in config["phases"]["gate"]["images"]:
    d = by_image[image_id][0]
    prompt, text, _ = be.prompt(d, 1, {})
    res, diag = be.pixel(runner, server, ROOT / d["image_path"], text, keep_cache=True, saliency=True)
    mem = be.memory_prefix(runner, res, diag)
    res.pop("captured_past_key_values")
    prefix_imp = diag["attention"].prefix()
    t1row = {"dialog_id": d["dialog_id"], "prediction": res["answer"], "logical_request_id": "", "physical_execution_id": ""}
    prompt, text, _ = be.prompt(d, 2, {1: t1row})
    suffix, _ = be.suffix_ids(runner, text)
    cap = SD.AttentionColumns(mem.meta["v_token_start"], mem.meta["v_token_num"])
    SD.serve(server, mem, suffix, None, capture=cap)
    q_imp = cap.suffix()
    h_imp = prefix_imp + q_imp
    vn, n = mem.meta["v_token_num"], mem.n_content
    cm = mem.content_mask
    rec = {"image": image_id, "v_num": vn, "n_content": n, "n_suffix": int(suffix.numel()),
           "prefix_share_of_H_mass": float((prefix_imp[:, cm].sum(1) / h_imp[:, cm].sum(1)).mean())}
    pos = torch.arange(vn, device=q_imp.device, dtype=torch.float64) / vn
    for r in (50, 25, 10, 5):
        k = SD.keep_count(n, r)
        for name, imp in (("Q", q_imp), ("H", h_imp), ("P", prefix_imp)):
            rows = SD.topk_rows(imp, mem, k)
            rec[f"{name}_r{r}_mean_pos"] = float(torch.stack([pos[x].mean() for x in rows]).mean())
            rec[f"{name}_r{r}_frac_first_half"] = float(torch.stack([(x < vn // 2).double().mean() for x in rows]).mean())
            if vn > 576:
                rec[f"{name}_r{r}_frac_first_576"] = float(torch.stack([(x < 576).double().mean() for x in rows]).mean())
        hp = [len(set(a.tolist()) & set(b.tolist())) / k for a, b in zip(SD.topk_rows(h_imp, mem, k), SD.topk_rows(prefix_imp, mem, k))]
        rec[f"H_vs_prefix_only_overlap_r{r}"] = sum(hp) / len(hp)
    out.append(rec)
    mem.close()
print(json.dumps(out, indent=1))
