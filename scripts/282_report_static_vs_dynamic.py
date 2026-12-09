#!/usr/bin/env python3
"""Report of the static-vs-dynamic identification experiment (docs/static_vs_dynamic_contract.md, section 7).

  282 --run runs/static_vs_dynamic_<TAG> [--phase main|dev|gate]

Writes results/<run name>/{report.md, report.json, arms.csv, recall.csv, overlap.csv, paired.csv,
fig_<model>.{pdf,png}, fig_<model>_layers.{pdf,png}}.  A measurement report: no verdict.
Numbers come from the main phase; if a model's main phase is not complete, the report says so and shows the
latest complete phase of that model, labelled.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import static_dynamic_common as C  # noqa: E402

BASES = ("dynq", "dynh", "history", "image", "random")
STATIC = ("history", "image", "random")
DYNAMIC = ("q", "h")
SHOW = {"fullload": "FullLoad", "dynq": "Dynamic-Q", "dynh": "Dynamic-H", "history": "Static-history", "image": "Static-image",
        "random": "Random", "q": "Dynamic-Q", "h": "Dynamic-H"}
PHASE_KO = {"main": "본실험 398장", "dev": "DEV 40장", "gate": "gate 4장"}
PHASE_NAME = {"main": "본실험", "dev": "DEV", "gate": "gate"}
BOOT, SEED = 10000, 1234
# figure inks: categorical slots 1-4 of the dataviz reference palette in their fixed order; Random = neutral gray
INK = {"dynq": "#257de0", "dynh": "#f47230", "history": "#00b894", "image": "#f2a600", "random": "#8c8c8c", "fullload": "#191919"}
MARK = {"dynq": "o", "dynh": "D", "history": "s", "image": "^", "random": "X"}


# ------------------------------------------------------------------ loading
def phase_of(run, model, want):
    sub = run / C.MODEL_DIR[model]
    for ph in ([want] if want else ["main", "dev", "gate"]):
        if (sub / f"{ph}_complete.json").exists():
            return ph
    return None


def load(run, config, model, phase):
    sub = run / C.MODEL_DIR[model]
    images = config["phases"][phase]["images"]
    ratios = config["ratios_percent"]
    arms = ["fullload"] + [f"{b}_r{r}" for r in ratios for b in BASES]
    score = {a: [] for a in arms}
    img_of, turn_of, t1 = [], [], []
    rec = {k: [] for k in ("recall", "recall_layer", "mass", "mass_layer", "dyn_mass", "dyn_mass_layer", "qh", "qh_layer", "n")}
    pairs = {}
    seconds, geometry, full_ref, ours_ref, t1_img = [], [], [], [], []
    for ii, image_id in enumerate(images):
        folder = sub / phase / "images" / image_id
        commit = json.loads((folder / "COMMITTED.json").read_text())
        info = json.loads((folder / "image.json").read_text())
        seconds.append(commit["seconds"]); geometry.append(info["geometry"])
        rows = {}
        with gzip.open(folder / "rows.jsonl.gz", "rt") as f:
            for line in f:
                r = json.loads(line)
                rows[(r["dialog_id"], int(r["turn"]), r["arm"])] = r["score"]
        ref_full = C.recorded_rows(C.FULL_REF[model], image_id, C.FULL)
        ref_ours = C.recorded_rows(C.OURS_REF[model], image_id, C.OURS_ARM[model])
        for dialog in info["dialogues"]:
            t1.append(rows[(dialog, 1, "t1")]); t1_img.append(ii)
            for turn in (2, 3):
                img_of.append(ii); turn_of.append(turn)
                for a in arms:
                    score[a].append(rows[(dialog, turn, a)])
                full_ref.append(ref_full[(dialog, turn)]["score"]); ours_ref.append(ref_ours[(dialog, turn)]["score"])
        z = np.load(folder / "metrics.npz")
        n = z["recall"].shape[0]
        assert n == 2 * len(info["dialogues"])
        rec["n"].append(n)
        rec["recall_layer"].append(z["recall"].astype(np.float64).sum(axis=0)); rec["mass_layer"].append(z["mass"].astype(np.float64).sum(axis=0))
        rec["dyn_mass_layer"].append(z["dyn_mass"].astype(np.float64).sum(axis=0)); rec["qh_layer"].append(z["qh_overlap"].astype(np.float64).sum(axis=0))
        for name in ("dynq", "dynh", "history"):
            for kind in ("same", "different"):
                pairs.setdefault((name, kind, "sum"), []).append(z[f"{name}_{kind}_sum"].astype(np.float64))
                pairs.setdefault((name, kind, "pairs"), []).append(z[f"{name}_{kind}_pairs"].astype(np.float64))
    out = {"model": model, "phase": phase, "images": images, "ratios": ratios, "arms": arms,
           "score": {a: np.array(v, dtype=np.float64) for a, v in score.items()}, "img": np.array(img_of), "turn": np.array(turn_of),
           "t1": np.array(t1, dtype=np.float64), "t1_img": np.array(t1_img), "full_ref": np.array(full_ref), "ours_ref": np.array(ours_ref),
           "n": np.array(rec["n"], dtype=np.float64), "seconds": seconds, "geometry": geometry,
           "recall_layer": np.stack(rec["recall_layer"]), "mass_layer": np.stack(rec["mass_layer"]),          # (I, R, D, S, L) sums over requests
           "dyn_mass_layer": np.stack(rec["dyn_mass_layer"]), "qh_layer": np.stack(rec["qh_layer"]),         # (I, R, D, L), (I, R, L)
           "pairs": {k: np.stack(v) for k, v in pairs.items()}}                                              # sum: (I, R, L); pairs: (I, R)
    return out


# ---------------------------------------------------------------- bootstrap
class Boot:
    """Image-level bootstrap: the same 10,000 resamples of the images for every statistic of a model."""

    def __init__(self, n_images):
        rng = np.random.default_rng(SEED)
        self.W = rng.multinomial(n_images, np.full(n_images, 1.0 / n_images), size=BOOT).astype(np.float64)

    def ratio(self, num, den, scale=1.0):
        """sum(num) / sum(den) over images, with the 95 % percentile interval; None if the denominator is 0."""
        if den.sum() == 0:
            return None
        with np.errstate(invalid="ignore", divide="ignore"):
            b = (self.W @ num) / (self.W @ den) * scale
        lo, hi = np.nanpercentile(b, [2.5, 97.5])
        return {"value": float(num.sum() / den.sum() * scale), "lo": float(lo), "hi": float(hi)}


def per_image(d, values, mask=None):
    n = len(d["images"])
    if mask is None:
        mask = np.ones(len(values), dtype=bool)
    return (np.bincount(d["img"][mask], weights=values[mask], minlength=n), np.bincount(d["img"][mask], minlength=n).astype(np.float64))


# ----------------------------------------------------------------- analysis
def analyse(d):
    boot = Boot(len(d["images"]))
    ratios = d["ratios"]
    L = d["recall_layer"].shape[-1]
    res = {"model": d["model"], "phase": d["phase"], "images": len(d["images"]), "followup_requests": int(len(d["img"])),
           "dialogues": int(len(d["t1"])), "layers": int(L), "arms": {}, "paired": [], "recall": [], "overlap": [], "qh_overlap": {},
           "dynamic_self_mass": {}}
    n_img = len(d["images"])
    # ---- EM
    for a in d["arms"]:
        s = d["score"][a]
        e = {"followup": boot.ratio(*per_image(d, s), scale=100.0)}
        for t in (2, 3):
            e[f"t{t}"] = boot.ratio(*per_image(d, s, d["turn"] == t), scale=100.0)
        res["arms"][a] = e
    t1n = np.bincount(d["t1_img"], minlength=n_img).astype(np.float64)
    res["t1_em"] = boot.ratio(np.bincount(d["t1_img"], weights=d["t1"], minlength=n_img), t1n, scale=100.0)
    res["reference_em"] = {"fullload_record": boot.ratio(*per_image(d, d["full_ref"]), scale=100.0),
                           "ours_record_self_history": boot.ratio(*per_image(d, d["ours_ref"]), scale=100.0)}
    res["fullload_scores_equal_record"] = int((d["score"]["fullload"] == d["full_ref"]).sum())

    def paired(a, b, ratio, kind):
        sa, sb = d["score"][a], d["score"][b]
        diff = boot.ratio(*per_image(d, sa - sb), scale=100.0)
        res["paired"].append({"ratio": ratio, "kind": kind, "a": a, "b": b, "em_a": float(sa.mean() * 100), "em_b": float(sb.mean() * 100),
                              "diff_pp": diff["value"], "lo": diff["lo"], "hi": diff["hi"], "a_only_correct": int(((sa > sb)).sum()),
                              "b_only_correct": int((sb > sa).sum()), "requests": int(len(sa)), "images": n_img})

    for r in ratios:
        paired(f"image_r{r}", f"dynq_r{r}", r, "static-dynamic")
        paired(f"history_r{r}", f"dynq_r{r}", r, "static-dynamic")
        paired(f"image_r{r}", f"history_r{r}", r, "static-static")
        paired(f"dynh_r{r}", f"dynq_r{r}", r, "dynamic-dynamic")
        for b in BASES:
            paired(f"{b}_r{r}", "fullload", r, "arm-fullload")
        for b in BASES[:-1]:
            paired(f"{b}_r{r}", f"random_r{r}", r, "arm-random")
    # ---- recall
    n = d["n"]
    for ri, r in enumerate(ratios):
        for di, dyn in enumerate(DYNAMIC):
            dm = d["dyn_mass_layer"][:, ri, di]                                    # (I, L)
            self_mass = boot.ratio(dm.mean(axis=1), n)
            res["dynamic_self_mass"][f"{dyn}_r{r}"] = dict(self_mass, layer=(dm.sum(axis=0) / n.sum()).tolist())
            for si, st in enumerate(STATIC):
                rl, ml_ = d["recall_layer"][:, ri, di, si], d["mass_layer"][:, ri, di, si]
                res["recall"].append({"ratio": r, "dynamic": dyn, "static": st, "recall": boot.ratio(rl.mean(axis=1), n),
                                      "mass": boot.ratio(ml_.mean(axis=1), n), "recall_layer": (rl.sum(axis=0) / n.sum()).tolist(),
                                      "mass_layer": (ml_.sum(axis=0) / n.sum()).tolist(), "requests": int(n.sum())})
        qh = d["qh_layer"][:, ri]
        res["qh_overlap"][str(r)] = dict(boot.ratio(qh.mean(axis=1), n), layer=(qh.sum(axis=0) / n.sum()).tolist())
        for name in ("dynq", "dynh", "history"):
            for kind in ("same", "different"):
                s, p = d["pairs"][(name, kind, "sum")][:, ri], d["pairs"][(name, kind, "pairs")][:, ri]
                v = boot.ratio(s.mean(axis=1), p)
                res["overlap"].append({"ratio": r, "set": name, "pairs_kind": kind, "pairs": int(p.sum()), "overlap": v,
                                       "layer": (s.sum(axis=0) / p.sum()).tolist() if p.sum() else None})
    g = d["geometry"]
    res["geometry"] = {"n_content_min": min(x["n_content"] for x in g), "n_content_max": max(x["n_content"] for x in g),
                       "n_content_mean": float(np.mean([x["n_content"] for x in g])),
                       "k_mean": {str(r): float(np.mean([x["k"][str(r)] for x in g])) for r in ratios},
                       "memory_prefix_gib_max": max(x["memory_prefix_bytes"] for x in g) / 2 ** 30}
    res["image_seconds_total"] = float(sum(d["seconds"]))
    return res


# ------------------------------------------------------------------ figures
def figures(res, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#c8c8c8", "axes.labelcolor": "#191919", "xtick.color": "#666666",
                         "ytick.color": "#666666", "text.color": "#191919", "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "pdf.fonttype": 42,
                         "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white"})
    ratios = res["ratios"]
    x = np.arange(len(ratios))
    label = C.LABEL[res["model"]]
    phase = {"main": "", "dev": "DEV, ", "gate": "gate, "}[res["phase"]] + f"{res['images']} images"
    line = dict(linewidth=2, markersize=8, markeredgecolor="white", markeredgewidth=1.5, clip_on=False)
    rec = {(e["dynamic"], e["static"], e["ratio"]): e for e in res["recall"]}

    fig, (a, b) = plt.subplots(1, 2, figsize=(10.4, 4.3))
    for st in STATIC:
        a.plot(x, [rec[("q", st, r)]["recall"]["value"] for r in ratios], color=INK[st], marker=MARK[st], **line)
        a.plot(x, [rec[("h", st, r)]["recall"]["value"] for r in ratios], color=INK[st], marker=MARK[st], linestyle=(0, (4, 2)),
               linewidth=1.3, markersize=6, markerfacecolor="white", markeredgecolor=INK[st], markeredgewidth=1.2, clip_on=False)
    a.set_ylim(0, 1); a.set_ylabel("Recall  |static ∩ dynamic| / k")
    a.set_title("(a) Recall", loc="left", fontsize=11)
    for bname in BASES:
        b.plot(x, [res["arms"][f"{bname}_r{r}"]["followup"]["value"] for r in ratios], color=INK[bname], marker=MARK[bname], **line)
    full = res["arms"]["fullload"]["followup"]["value"]
    b.axhline(full, color=INK["fullload"], linewidth=1.2)
    b.annotate(f"FullLoad (100%) {full:.1f}", (x[-1], full), xytext=(0, 4), textcoords="offset points", ha="right", va="bottom", fontsize=9)
    b.set_ylabel("Follow-up exact match (%)"); b.set_title("(b) Generation quality", loc="left", fontsize=11)
    for ax in (a, b):
        ax.set_xticks(x); ax.set_xticklabels([f"{r}%" for r in ratios]); ax.set_xlabel("Visual tokens kept per layer")
        ax.set_xlim(-0.25, len(ratios) - 0.75); ax.tick_params(length=0)
    keys = [Line2D([], [], color=INK[k], marker=MARK[k], linewidth=2, markersize=8, markeredgecolor="white", markeredgewidth=1.5, label=SHOW[k])
            for k in BASES]
    keys.append(Line2D([], [], color=INK["fullload"], linewidth=1.2, label="FullLoad"))
    keys.append(Line2D([], [], color="#666666", linewidth=2, label="(a) solid: against Dynamic-Q"))
    keys.append(Line2D([], [], color="#666666", linewidth=1.3, linestyle=(0, (4, 2)), label="(a) dashed: against Dynamic-H"))
    fig.legend(handles=keys, loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.suptitle(f"{label}, MT-GQA follow-up turns ({phase}): static vs. dynamic identification of visual tokens", fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.13, 1, 0.95))
    files = []
    for ext in ("pdf", "png"):
        p = out / f"fig_{res['model']}.{ext}"
        fig.savefig(p, dpi=200); files.append(p.name)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(ratios), figsize=(3.1 * len(ratios), 3.5), sharey=True)
    layers = np.arange(res["layers"])
    for ax, r in zip(axes, ratios):
        for st in STATIC:
            ax.plot(layers, rec[("q", st, r)]["recall_layer"], color=INK[st], linewidth=2)
        ax.set_title(f"{r}% kept", loc="left", fontsize=10); ax.set_xlabel("Decoder layer"); ax.set_ylim(0, 1); ax.tick_params(length=0)
        ax.set_xticks([0, 8, 16, 24, res["layers"] - 1])
    axes[0].set_ylabel("Recall of the Dynamic-Q set")
    fig.legend(handles=[Line2D([], [], color=INK[k], linewidth=2, label=SHOW[k]) for k in STATIC], loc="lower center", ncol=3, frameon=False,
               fontsize=9)
    fig.suptitle(f"{label}, MT-GQA follow-up turns ({phase}): recall by layer", fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.1, 1, 0.94))
    for ext in ("pdf", "png"):
        p = out / f"fig_{res['model']}_layers.{ext}"
        fig.savefig(p, dpi=200); files.append(p.name)
    plt.close(fig)
    return files


# --------------------------------------------------------------------- CSVs
def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def f4(v):
    return "" if v is None else f"{v:.4f}"


def csvs(results, out):
    rows = []
    for res in results:
        for a, e in res["arms"].items():
            base, ratio = ("fullload", 100) if a == "fullload" else (a.split("_r")[0], int(a.split("_r")[1]))
            rows.append([res["model"], res["phase"], SHOW[base], ratio, res["followup_requests"], res["images"], f4(e["followup"]["value"]),
                         f4(e["followup"]["lo"]), f4(e["followup"]["hi"]), f4(e["t2"]["value"]), f4(e["t3"]["value"])])
    write_csv(out / "arms.csv", ["model", "phase", "arm", "ratio_percent", "followup_requests", "images", "em_followup", "em_ci95_lo", "em_ci95_hi",
                                 "em_t2", "em_t3"], rows)
    rows = []
    for res in results:
        for e in res["recall"]:
            head = [res["model"], res["phase"], SHOW[e["dynamic"]], SHOW[e["static"]], e["ratio"]]
            self_mass = res["dynamic_self_mass"][f"{e['dynamic']}_r{e['ratio']}"]
            rows.append(head + ["mean", f4(e["recall"]["value"]), f4(e["recall"]["lo"]), f4(e["recall"]["hi"]), f4(e["mass"]["value"]),
                                f4(e["mass"]["lo"]), f4(e["mass"]["hi"]), f4(self_mass["value"]), e["requests"]])
            for li in range(res["layers"]):
                rows.append(head + [li, f4(e["recall_layer"][li]), "", "", f4(e["mass_layer"][li]), "", "", f4(self_mass["layer"][li]),
                                    e["requests"]])
    write_csv(out / "recall.csv", ["model", "phase", "dynamic", "static", "ratio_percent", "layer", "recall", "recall_ci95_lo", "recall_ci95_hi",
                                   "attention_mass_recall", "mass_ci95_lo", "mass_ci95_hi", "dynamic_set_own_mass", "followup_requests"], rows)
    rows = []
    for res in results:
        for e in res["overlap"]:
            v = e["overlap"]
            head = [res["model"], res["phase"], SHOW[e["set"]], "same dialogue" if e["pairs_kind"] == "same" else "different dialogues", e["ratio"]]
            rows.append(head + ["mean", f4(v["value"]) if v else "", f4(v["lo"]) if v else "", f4(v["hi"]) if v else "", e["pairs"]])
            if e["layer"]:
                for li in range(res["layers"]):
                    rows.append(head + [li, f4(e["layer"][li]), "", "", e["pairs"]])
        for r, v in res["qh_overlap"].items():
            head = [res["model"], res["phase"], "Dynamic-Q ∩ Dynamic-H", "same request", r]
            rows.append(head + ["mean", f4(v["value"]), f4(v["lo"]), f4(v["hi"]), res["followup_requests"]])
            for li in range(res["layers"]):
                rows.append(head + [li, f4(v["layer"][li]), "", "", res["followup_requests"]])
    write_csv(out / "overlap.csv", ["model", "phase", "set", "pairs", "ratio_percent", "layer", "overlap", "ci95_lo", "ci95_hi", "n_pairs"], rows)
    rows = []
    for res in results:
        for p in res["paired"]:
            def nm(a):
                return "FullLoad" if a == "fullload" else SHOW[a.split("_r")[0]]
            rows.append([res["model"], res["phase"], p["ratio"], p["kind"], nm(p["a"]), nm(p["b"]), f4(p["em_a"]), f4(p["em_b"]), f4(p["diff_pp"]),
                         f4(p["lo"]), f4(p["hi"]), p["a_only_correct"], p["b_only_correct"], p["requests"], p["images"]])
    write_csv(out / "paired.csv", ["model", "phase", "ratio_percent", "kind", "a", "b", "em_a", "em_b", "a_minus_b_pp", "ci95_lo", "ci95_hi",
                                   "a_only_correct", "b_only_correct", "followup_requests", "images"], rows)


# ------------------------------------------------------------------- report
def ci(v, digits=2):
    return "—" if v is None else f"{v['value']:.{digits}f} [{v['lo']:.{digits}f}, {v['hi']:.{digits}f}]"


def gate_lines(run, config):
    lines = ["| gate | " + " | ".join(f"{C.LABEL[m]} {PHASE_KO[ph]}" for m in config["models"] for ph in ("gate", "dev")) + " |",
             "|---|" + "---|" * (2 * len(config["models"]))]
    names = [("a_fullload_equals_record", "a. FullLoad 토큰 = 기존 본실험 기록(T1–T3)"), ("b_r100_equals_fullload", "b. r = 100% 토큰 = FullLoad"),
             ("c_memory_path_equals_ssd_path", "c. Static-image 25% 자기 이력 = Ours 기록"), ("d_masked_kv_unused", "d. 가려진 KV를 쓰지 않음(NaN)"),
             ("e_two_executions_identical", "e. 두 번 실행 동일"), ("f_importance_equals_model_attention", "f. 중요도 = 모델의 attention"),
             ("g_conditions", "g. 조건(official 토큰 id, 요청 수)")]
    docs = {}
    for m in config["models"]:
        for ph in ("gate", "dev"):
            p = run / "gates" / f"{m}_{ph}.json"
            docs[(m, ph)] = json.loads(p.read_text()) if p.exists() else None
    for key, title in names:
        cells = []
        for m in config["models"]:
            for ph in ("gate", "dev"):
                d = docs[(m, ph)]
                cells.append("실행 안 함" if d is None else ("PASS" if d["checks"][key]["ok"] else "**FAIL**"))
        lines.append(f"| {title} | " + " | ".join(cells) + " |")
    tests = run / "gates" / "tests.json"
    t = json.loads(tests.read_text()) if tests.exists() else None
    extra = []
    if t:
        suites = "; ".join(f"transformers {s['transformers']}: {s['ran']}개 실행, 실패 {len(s['failed'])}개(이 작업 전부터 있던 실패 "
                           f"{len([f for f in s['failed'] if f in s['failures_that_existed_before_this_work']])}개, 타이밍 의존 기존 테스트 "
                           f"{len(s['timing_dependent_existing_test_failed'])}개, 새 실패 {len(s['new_failures'])}개)" for s in t["suites"])
        new = "; ".join(f"{n['ran']}개 통과, skip {n['skipped']}" if n["ok"] else f"실패(rc {n['returncode']})" for n in t["new_test"])
        extra.append(f"- gate h(테스트): **{t['status']}**. 전체 suite — {suites}. `tests/test_static_dynamic.py` — 두 환경: {new}.")
    else:
        extra.append("- gate h(테스트): 실행 안 함.")
    detail = []
    for (m, ph), d in docs.items():
        if d is None:
            continue
        c = d["checks"]
        f = c["f_importance_equals_model_attention"]
        detail.append(f"- {C.LABEL[m]} {PHASE_KO[ph]}: **{d['status']}**"
                      + (f" (FAIL: {', '.join(d['failed'])})" if d["failed"] else "")
                      + f". 요청 {c['g_conditions']['requests']:,}건. a: T1 {c['a_fullload_equals_record']['t1']['equal']}/{c['a_fullload_equals_record']['t1']['compared']}, "
                        f"followup {c['a_fullload_equals_record']['followup']['equal']}/{c['a_fullload_equals_record']['followup']['compared']}. "
                        f"c: {c['c_memory_path_equals_ssd_path']['image_r25_self']['equal']}/{c['c_memory_path_equals_ssd_path']['image_r25_self']['compared']}. "
                        f"d: 가려진 cache 행이 0인 요청 {c['d_masked_kv_unused']['masked_cache_rows_zero']['ok']:,}/{c['d_masked_kv_unused']['masked_cache_rows_zero']['expected_requests']:,}. "
                        f"f: 최대 상대 차이 followup {f['followup']['max_relative_gap']:.2e}, T1 suffix {f['t1_suffix']['max_relative_gap']:.2e}, "
                        f"T1 prefix {f['t1_prefix']['max_relative_gap']:.2e} (허용 {f['tolerance']:.0e}); top-k 집합이 같은 요청 "
                        f"{f['followup']['topk_sets_equal_recorded']}/{f['followup']['requests']}.")
    return lines + [""] + extra + detail, docs, t


def model_section(res, run, config):
    m, ratios = res["model"], res["ratios"]
    L = []
    where = f"{PHASE_NAME[res['phase']]} {res['images']}장"
    L.append(f"### {C.LABEL[m]} ({where}, {res['dialogues']:,}대화, followup {res['followup_requests']:,}요청)")
    L.append("")
    if res["phase"] != "main":
        L.append(f"> 이 모델의 본실험은 끝나지 않았다. 아래 수치는 **{where}** 단계의 것이다.")
        L.append("")
    g = res["geometry"]
    L.append(f"- visual token 수 N(separator 제외): {g['n_content_min']}–{g['n_content_max']} (평균 {g['n_content_mean']:.0f}); "
             f"layer당 k 평균: " + ", ".join(f"{r}% → {g['k_mean'][str(r)]:.0f}" for r in ratios) + ".")
    L.append(f"- T1 EM(모든 arm 공통): {ci(res['t1_em'])}.")
    L.append("")
    L.append("**(a) recall** — |정적 ∩ 동적| / k, followup 요청·layer 평균 [이미지 단위 bootstrap 95% 구간]. 괄호 안은 attention 질량 기준 recall.")
    L.append("")
    rec = {(e["dynamic"], e["static"], e["ratio"]): e for e in res["recall"]}
    L.append("| 동적 기준 | 정적 arm | " + " | ".join(f"{r}%" for r in ratios) + " |")
    L.append("|---|---|" + "---|" * len(ratios))
    for dyn in DYNAMIC:
        for st in STATIC:
            L.append(f"| {SHOW[dyn]} | {SHOW[st]} | " + " | ".join(
                f"{ci(rec[(dyn, st, r)]['recall'], 3)} ({rec[(dyn, st, r)]['mass']['value']:.3f})" for r in ratios) + " |")
        L.append(f"| {SHOW[dyn]} | (동적 집합 자신의 질량) | " + " | ".join(f"({res['dynamic_self_mass'][f'{dyn}_r{r}']['value']:.3f})" for r in ratios) + " |")
    L.append("")
    L.append("- 같은 요청에서 Dynamic-Q ∩ Dynamic-H / k: " + ", ".join(f"{r}% {res['qh_overlap'][str(r)]['value']:.3f}" for r in ratios) + ".")
    L.append("")
    picks = sorted(set([0, 1, 2, 4, 8, 12, 16, 20, 24, 28, res["layers"] - 1]) & set(range(res["layers"])))
    L.append("layer별 recall(동적 기준 Dynamic-Q; 전체 layer는 `recall.csv`):")
    L.append("")
    L.append("| 정적 arm | 비율 | " + " | ".join(f"L{li}" for li in picks) + " |")
    L.append("|---|---|" + "---|" * len(picks))
    for st in ("history", "image"):
        for r in ratios:
            L.append(f"| {SHOW[st]} | {r}% | " + " | ".join(f"{rec[('q', st, r)]['recall_layer'][li]:.2f}" for li in picks) + " |")
    L.append("")
    L.append("**같은 이미지의 서로 다른 요청 사이의 집합 겹침** — |A ∩ B| / k, 쌍·layer 평균 [95% 구간]:")
    L.append("")
    L.append("| 집합 | 쌍 | 쌍 수 | " + " | ".join(f"{r}%" for r in ratios) + " |")
    L.append("|---|---|---|" + "---|" * len(ratios))
    ov = {(e["set"], e["pairs_kind"], e["ratio"]): e for e in res["overlap"]}
    for name, kinds in (("dynq", ("same", "different")), ("dynh", ("same", "different")), ("history", ("different",))):
        for kind in kinds:
            title = "같은 대화의 T2–T3" if kind == "same" else ("다른 대화의 followup 요청" if name != "history" else "다른 대화의 T1")
            L.append(f"| {SHOW[name]} | {title} | {ov[(name, kind, ratios[0])]['pairs']:,} | "
                     + " | ".join(ci(ov[(name, kind, r)]["overlap"], 3) for r in ratios) + " |")
    L.append("")
    L.append("**(b) 품질** — followup EM(%) [이미지 단위 bootstrap 95% 구간]. 이력은 모든 arm에 FullLoad의 답(공통 이력).")
    L.append("")
    L.append("| arm | " + " | ".join(f"{r}%" for r in ratios) + " |")
    L.append("|---|" + "---|" * len(ratios))
    for b in BASES:
        L.append(f"| {SHOW[b]} | " + " | ".join(ci(res["arms"][f"{b}_r{r}"]["followup"]) for r in ratios) + " |")
    L.append(f"| FullLoad (100%) | {ci(res['arms']['fullload']['followup'])} |" + " |" * (len(ratios) - 1))
    L.append("")
    L.append("턴별 EM(%) (T2 / T3):")
    L.append("")
    L.append("| arm | " + " | ".join(f"{r}%" for r in ratios) + " |")
    L.append("|---|" + "---|" * len(ratios))
    for b in BASES:
        L.append(f"| {SHOW[b]} | " + " | ".join(
            f"{res['arms'][f'{b}_r{r}']['t2']['value']:.2f} / {res['arms'][f'{b}_r{r}']['t3']['value']:.2f}" for r in ratios) + " |")
    L.append(f"| FullLoad (100%) | {res['arms']['fullload']['t2']['value']:.2f} / {res['arms']['fullload']['t3']['value']:.2f} |" + " |" * (len(ratios) - 1))
    L.append("")
    L.append("짝지은 차이(pp, a − b) [95% 구간]; 괄호 안은 (a만 정답 / b만 정답) 요청 수:")
    L.append("")
    L.append("| a − b | " + " | ".join(f"{r}%" for r in ratios) + " |")
    L.append("|---|" + "---|" * len(ratios))
    pr = {(p["a"].split("_r")[0], p["b"].split("_r")[0], p["ratio"]): p for p in res["paired"]}
    order = [("image", "dynq"), ("history", "dynq"), ("image", "history"), ("dynh", "dynq")] + [(b, "fullload") for b in BASES] \
        + [(b, "random") for b in BASES[:-1]]
    for a, b in order:
        cells = []
        for r in ratios:
            p = pr[(a, b, r)]
            cells.append(f"{p['diff_pp']:+.2f} [{p['lo']:+.2f}, {p['hi']:+.2f}] ({p['a_only_correct']} / {p['b_only_correct']})")
        L.append(f"| {SHOW[a]} − {SHOW[b]} | " + " | ".join(cells) + " |")
    L.append("")
    ref = res["reference_em"]
    L.append("참고(같은 이미지·요청에서 기존 본실험 기록의 EM, 자기 이력): "
             f"FullLoad 기록 {ref['fullload_record']['value']:.2f}, Ours(uniform 25%, README {C.README_SECTION[m]['ours']}절) 기록 "
             f"{ref['ours_record_self_history']['value']:.2f}. 이 실험의 Static-image 25%(공통 이력) "
             f"{res['arms']['image_r25']['followup']['value']:.2f}, FullLoad {res['arms']['fullload']['followup']['value']:.2f} "
             f"(FullLoad 점수가 기록과 같은 요청 {res['fullload_scores_equal_record']:,}/{res['followup_requests']:,}).")
    L.append("")
    return L


def time_lines(run, config, results):
    L = []
    est = json.loads((run / "estimate.json").read_text()) if (run / "estimate.json").exists() else None
    L.append("| 모델 | 본실험 예상(본실험 전에 기록) | 본실험 실제(이미지 처리 시간 합) | gate 4장 | DEV 40장 |")
    L.append("|---|---|---|---|---|")
    for m in config["models"]:
        sub = run / C.MODEL_DIR[m]
        cells = []
        for ph in ("main", "gate", "dev"):
            if not (sub / f"{ph}_complete.json").exists():
                cells.append("실행 안 함" if not (sub / ph).exists() else "미완료"); continue
            secs = sum(json.loads((sub / ph / "images" / i / "COMMITTED.json").read_text())["seconds"] for i in config["phases"][ph]["images"])
            cells.append(f"{secs / 3600:.2f} h")
        e = f"{est['models'][m]['expected_main_hours']:.2f} h" if est and m in est["models"] else "—"
        L.append(f"| {C.LABEL[m]} | {e} | {cells[0]} | {cells[1]} | {cells[2]} |")
    if est:
        L.append("")
        L.append(f"- 예상은 DEV 단계에서 잰 대화당 시간(T1 요청 + 본실험 arm 21개)에 4,061대화를 곱하고 10%를 더한 값이다(`estimate.json`, {est['written_utc']} 기록).")
    return L


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--phase", choices=C.PHASES, default=None)
    a = p.parse_args()
    run = a.run.resolve()
    config = json.loads((run / "config.json").read_text())
    out = ROOT / "results" / run.name
    out.mkdir(parents=True, exist_ok=True)
    results, missing = [], []
    for m in config["models"]:
        ph = phase_of(run, m, a.phase)
        if ph is None:
            missing.append(m); continue
        res = analyse(load(run, config, m, ph))
        res["ratios"] = config["ratios_percent"]
        res["figures"] = figures(res, out)
        results.append(res)
    csvs(results, out)
    status_file = out / "status.json"
    status = json.loads(status_file.read_text()) if status_file.exists() else {}
    gates, gate_docs, tests = gate_lines(run, config)
    all_main = len(results) == len(config["models"]) and all(r["phase"] == "main" for r in results)

    L = ["# visual token에서 정적 식별과 동적 식별의 비교 (HyperInfer Fig. 4의 MLLM판, 정확도·recall만)", ""]
    L.append(f"- run: `runs/{run.name}` · 계약: `docs/static_vs_dynamic_contract.md` (SHA256 `{config['contract_sha256']}`, 실행 전 동결 {config['frozen_utc']})")
    stopped = str(status.get("stage", "")).startswith("stopped")
    L.append(f"- 보고서 작성: {C.utc()}" + (f" · 드라이버 상태: `{status.get('stage')}` (`{status.get('stopped_at_stage', '')}`에서 멈춤)" if stopped else "")
             + (" · **리허설 run(이미지 수 제한)**" if config.get("rehearsal") else ""))
    L.append("- 측정 보고이며 판정은 두지 않는다.")
    if not all_main:
        L.append("- **본실험이 모든 모델에서 끝난 상태가 아니다.** " + ("gate FAIL로 본실험을 시작하지 않았다. " if status.get("stage") == "stopped_gate_fail" else "")
                 + "아래에서 모델마다 어느 단계의 수치인지 적었다." + (f" 결과가 없는 모델: {', '.join(C.LABEL[m] for m in missing)}." if missing else ""))
    L += ["", "## 1. 무엇을 쟀나", ""]
    L.append("- HyperInfer 논문 III절 Challenge 1 / Fig. 4(텍스트 prefix: 정적 사전 식별 SPI와 질문별 식별 ORI)의 형식을 visual token에 옮겼다. "
             "유지 비율 50 / 25 / 10 / 5%에서 (a) 정적 집합이 동적 집합을 얼마나 덮는지(recall), (b) 그 집합만 보이게 했을 때의 followup EM.")
    L.append("- 모델·토큰화·생성 조건은 README 52절(LLaVA-NeXT, official 토큰화)·53절(LLaVA-1.5)과 같다. MT-GQA 398장 / 4,061대화 × 3턴. batch 1, greedy, 최대 16토큰, strict EM.")
    L.append("- SSD store를 쓰지 않았고 TTFT를 재지 않았다. 이미지의 visual K·V를 GPU 메모리에 두고, layer마다 k = ceil(r·N/100)개의 visual token 행만 요청 cache에 넣고 나머지는 가렸다"
             "(separator와 텍스트는 항상 보임, 위치는 원래 위치).")
    L.append("- **이력**: T2–T3 프롬프트의 이력에는 모든 arm에 이 실행의 FullLoad 답을 넣었다(공통 이력). 기존 본실험은 방법마다 자기 답을 넣었으므로(자기 이력), "
             "여기의 EM은 기존 본실험 표의 EM과 정의가 다르다. FullLoad arm만 두 정의가 같다.")
    L.append("- arm: Dynamic-Q(현재 요청의 suffix 행 attention, 모든 head, 요청·layer마다 상위 k), Dynamic-H(prefix 행 + suffix 행 attention 열 합, 모든 head), "
             "Static-history(그 대화의 T1 요청에서 Dynamic-Q 방식으로 정해 T2–T3에 재사용), Static-image(VisionZip image-only 중요도, Ours와 같음, 모든 layer 같은 집합), "
             "Random(이미지마다 고정된 무작위, 모든 layer 같은 집합), FullLoad(100%). Dynamic arm은 전체 visual KV로 추론한 요청(= FullLoad arm의 요청)의 attention으로 고른 뒤 그 선택만 보이게 다시 추론했다. fallback·head 투표 없음.")
    L += ["", "## 2. gate (4장 → DEV 40장)", ""]
    L += gates
    L += ["", "## 3. 소요 시간", ""]
    L += time_lines(run, config, results)
    L += ["", "## 4. 결과", ""]
    for res in results:
        L += model_section(res, run, config)
    L += ["## 5. 본실험 뒤의 확인(기록)", ""]
    any_rec = False
    for m in config["models"]:
        pth = run / "gates" / f"{m}_main_record.json"
        if pth.exists():
            d = json.loads(pth.read_text()); any_rec = True
            fe, c = d["fullload_equals_record"], d["conditions"]
            L.append(f"- {C.LABEL[m]}: FullLoad 토큰 = 기존 기록 — T1 {fe['t1']['equal']:,}/{fe['t1']['compared']:,}, followup {fe['followup']['equal']:,}/{fe['followup']['compared']:,}. "
                     f"요청 {c['requests']:,}건(예상 {c['requests_expected']:,}). "
                     + (f"official 토큰 id 일치: {c['sums']['official_ids_ok']:,}/{c['sums']['official_ids_checked']:,}. " if m == "next" else "")
                     + f"followup suffix id = FullLoad 기록: {c['recorded_only']['followup_suffix_ids_equal_fullload_record']:,}/{c['recorded_only']['followups']:,}.")
    if not any_rec:
        L.append("- 본실험이 끝나지 않아 기록이 없다.")
    L += ["", "## 6. 내가 정한 것 (지시문에 없던 결정; 계약 8절)", ""]
    L += ["1. T1은 대화마다 한 번 실행해 모든 arm이 함께 쓴다(모든 arm의 T1이 같은 요청).",
          "2. Dynamic arm의 첫 추론(전체 visual KV)은 FullLoad arm의 요청 자체이고, 중요도는 프롬프트 prefill의 attention에서 읽는다(생성 토큰의 행은 넣지 않음).",
          "3. N은 separator를 뺀 visual token 수, k = ceil(r·N/100).",
          "4. Dynamic-H: 모든 head의 합 하나로 순위를 매기고, prefix 행 몫은 이미지의 첫 T1 요청에서 읽어 그 이미지의 모든 요청에 쓴다. IMPRESS 이식본과의 차이(head 0·1·2 → 모든 head, 투표·fallback 없음, 전체 KV 상태에서 읽음)는 계약 3절.",
          "5. Random은 이미지마다 한 무작위 순서의 앞 k개(비율 사이 포함 관계).",
          "6. attention 질량 기준 recall의 분모는 content 토큰 전체의 동적 중요도 합. 동적 집합 자신의 값을 함께 적었다.",
          "7. 요청 사이 겹침은 같은 대화 쌍과 다른 대화 쌍으로 나눴고, Dynamic-H와 Static-history의 겹침도 적었다.",
          "8. NaN 주입은 원본 쪽의 선택되지 않은 행에 넣었다(요청 cache의 가려진 행에 넣으면 가중치 0 × NaN으로 mask가 맞아도 NaN이 된다). 가려진 cache 행이 0인지, 모든 행을 쓰고 mask만 둔 arm과 같은지도 봤다.",
          "9. gate f의 허용 오차 1e-4와 별도 hook으로 읽는 방법, gate 단계에만 두는 arm, gate FAIL 때 남은 모델도 시작하지 않는 것, 모델 순서(LLaVA-1.5 먼저).",
          "10. 선택 집합 자체는 저장하지 않았다. recall과 겹침은 실행 중에 계산해 이미지별 합으로 남겼다."]
    L += ["", "## 7. 파일", ""]
    L.append("- `arms.csv`(arm × 비율 EM), `recall.csv`(recall·질량 recall, layer별 포함), `overlap.csv`(요청 사이 겹침, Dynamic-Q ∩ Dynamic-H), `paired.csv`(짝지은 차이), `report.json`")
    for res in results:
        L.append(f"- 그림 초안 {C.LABEL[res['model']]}: " + ", ".join(f"`{f}`" for f in res["figures"])
                 + " — (a) recall 대 유지 비율, (b) EM 대 유지 비율(FullLoad는 수평선); 가로축 50, 25, 10, 5%. `_layers`는 layer별 recall.")
    L.append(f"- gate: `runs/{run.name}/gates/*.json` · 요청별 기록: `runs/{run.name}/<모델>/<단계>/images/<이미지>/rows.jsonl.gz`, `metrics.npz`")
    L.append(f"- 다시 만들기: `python scripts/282_report_static_vs_dynamic.py --run runs/{run.name}`")
    (out / "report.md").write_text("\n".join(L) + "\n")
    C.atomic_json(out / "report.json", {"run": run.name, "written_utc": C.utc(), "contract_sha256": config["contract_sha256"],
                                        "bootstrap": {"resamples": BOOT, "seed": SEED, "unit": "image", "interval": "95% percentile"},
                                        "tests_gate": tests["status"] if tests else None,
                                        "gates": {f"{m}_{ph}": (d["status"] if d else None) for (m, ph), d in gate_docs.items()},
                                        "results": results})
    print(json.dumps({"report": str(out / "report.md"), "models": [(r["model"], r["phase"]) for r in results]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
