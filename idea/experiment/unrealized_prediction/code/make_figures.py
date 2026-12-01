"""Figures F1–F11 from results/<model_tag>/ -> figures/*.png + figures/FIGURES.md.

usage: python make_figures.py [--results ../results] [--figures ../figures] [--n_boot 10000]
Recovered fraction R = mean(LD_target − LD_patch) / mean(LD_target − LD_source) (paired ratio of means).
"""
import argparse
import json
import os
import re
import sys

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
try:
    from analysis.stats import bootstrap_mean_ci, bootstrap_ratio_ci  # noqa: E402
    STATS_SRC = "analysis.stats"
except Exception:  # local fallback with the same semantics
    STATS_SRC = "local fallback"

    def _idx(n, n_boot, seed):
        rng = np.random.default_rng(seed)
        return rng.integers(n, size=(n_boot, n))

    def bootstrap_mean_ci(x, n_boot=10000, alpha=0.05, seed=0):
        x = np.asarray(x, float)
        x = x[np.isfinite(x)]
        if not x.size:
            return dict(mean=np.nan, lo=np.nan, hi=np.nan)
        d = x[_idx(len(x), n_boot, seed)].mean(1)
        lo, hi = np.quantile(d, [alpha / 2, 1 - alpha / 2])
        return dict(mean=x.mean(), lo=lo, hi=hi)

    def bootstrap_ratio_ci(num, den, n_boot=10000, alpha=0.05, seed=0):
        num, den = np.asarray(num, float), np.asarray(den, float)
        k = np.isfinite(num) & np.isfinite(den)
        num, den = num[k], den[k]
        if not den.size or den.mean() == 0:
            return dict(ratio=np.nan, lo=np.nan, hi=np.nan)
        j = _idx(len(den), n_boot, seed)
        dn = den[j].mean(1)
        lo, hi = np.quantile(dn, [alpha / 2, 1 - alpha / 2])
        if lo <= 0 <= hi:
            return dict(ratio=num.mean() / den.mean(), lo=np.nan, hi=np.nan)
        r = num[j].mean(1) / dn
        lo, hi = np.quantile(r, [alpha / 2, 1 - alpha / 2])
        return dict(ratio=num.mean() / den.mean(), lo=lo, hi=hi)

# ---------------------------------------------------------------- style (dataviz reference palette, light)
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
MODELS = ["llama31-8b-inst", "qwen25-7b-inst", "llama31-8b-base"]
MODEL_COLOR = dict(zip(MODELS, SERIES[:3]))
DIV = LinearSegmentedColormap.from_list("div", ["#184f95", "#2a78d6", "#f0efec", "#e34948", "#a32d2d"])
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.axisbelow": True, "axes.spines.right": False, "font.size": 9, "axes.titlesize": 10,
    "legend.frameon": False, "lines.linewidth": 2, "lines.markersize": 4,
})
DPI = 180


def load(results):
    data = {}
    for m in MODELS:
        d = os.path.join(results, m)
        if not os.path.exists(os.path.join(d, "behavior.csv")):
            continue
        r = dict(beh=pd.read_csv(os.path.join(d, "behavior.csv")))
        for k, f in [("patch", "patch.csv"), ("abl", "ablation.csv"), ("lens", "logit_lens.csv"),
                     ("attn", "attn.csv"), ("san", "sanity.csv"),
                     ("med", "mediation.csv")]:
            p = os.path.join(d, f)
            r[k] = pd.read_csv(p) if os.path.exists(p) and os.path.getsize(p) > 1 else pd.DataFrame()
        with open(os.path.join(d, "items.jsonl")) as fh:
            r["items"] = [json.loads(x) for x in fh if x.strip()]
        with open(os.path.join(d, "meta.json")) as fh:
            r["meta"] = json.load(fh)
        r["wide"] = r["beh"].pivot(index="item_id", columns="cond", values="LD")
        data[m] = r
    return data


def ci_err(c):
    return np.array([[c["mean"] - c["lo"]], [c["hi"] - c["mean"]]]) if "mean" in c else \
        np.array([[c["ratio"] - c["lo"]], [c["hi"] - c["ratio"]]])


def patch_e(r, target, source, site, layers):
    p = r["patch"]
    q = p[(p.target == target) & (p.source == source) & (p.site == site) & (p.layers == layers)]
    q = q.set_index("item_id").LD
    return (r["wide"][target].reindex(q.index) - q)


def den(r, target, source, idx):
    return (r["wide"][target] - r["wide"][source]).reindex(idx)


def ratio(r, target, source, site, layers, nb):
    e = patch_e(r, target, source, site, layers)
    if e.empty:
        return dict(ratio=np.nan, lo=np.nan, hi=np.nan)
    return bootstrap_ratio_ci(e.values, den(r, target, source, e.index).values, n_boot=nb)


def profile(r, target, source, site, prefix, nb):
    p = r["patch"]
    q = p[(p.target == target) & (p.source == source) & (p.site == site) & p.layers.str.match(rf"^{prefix}\d+$")]
    out = []
    for lay, g in q.groupby("layers"):
        l = int(lay[len(prefix):])
        e = r["wide"][target].reindex(g.item_id).values - g.LD.values
        dd = den(r, target, source, g.item_id).values
        c = bootstrap_ratio_ci(e, dd, n_boot=nb)
        out.append((l, c["ratio"], c["lo"], c["hi"]))
    return np.array(sorted(out)) if out else np.zeros((0, 4))


def band(ax, prof, color, label, ls="-", marker=None):
    if not len(prof):
        return
    ax.plot(prof[:, 0], prof[:, 1], color=color, ls=ls, label=label, marker=marker)
    ax.fill_between(prof[:, 0], prof[:, 2], prof[:, 3], color=color, alpha=0.15, lw=0)


def save(fig, figdir, name, notes, desc, n, models):
    fig.savefig(os.path.join(figdir, name), dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    notes.append(f"- `{name}`: {desc} n items = {n}; models = {', '.join(models)}.")


def nstr(data, ms):
    return "; ".join(f"{m}: {len(data[m]['wide'])}" for m in ms)


# ---------------------------------------------------------------- figures
def f1(data, figdir, notes, nb):
    ms = list(data)
    conds = ["EX", "SC", "SCfar", "RC", "WC", "WCfar", "SA", "WA"]
    fig, axes = plt.subplots(1, 1 + len(ms), figsize=(4.2 + 2.6 * len(ms), 3.4),
                             gridspec_kw=dict(width_ratios=[1.8] + [1] * len(ms)))
    ax = axes[0]
    w = 0.8 / len(ms)
    for k, m in enumerate(ms):
        wide = data[m]["wide"]
        for j, c in enumerate(conds):
            if c not in wide:
                continue
            ci = bootstrap_mean_ci(wide[c].values, n_boot=nb)
            ax.errorbar(j + (k - (len(ms) - 1) / 2) * w, ci["mean"], yerr=ci_err(ci), fmt="o", color=MODEL_COLOR[m],
                        ms=5, capsize=0, elinewidth=1.5, label=m if j == 0 else None)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(range(len(conds)))
    ax.set_xticklabels(conds)
    ax.set_ylabel("LD = log p(A) − log p(B)  [nats]")
    ax.set_title("Final-position preference by condition (mean, 95% CI)")
    ax.legend(loc="upper left", fontsize=8)
    for k, m in enumerate(ms):
        ax = axes[1 + k]
        D = (data[m]["wide"].SC - data[m]["wide"].WC).dropna()
        ci = bootstrap_mean_ci(D.values, n_boot=nb)
        ax.hist(D.values, bins=30, color=MODEL_COLOR[m], alpha=0.85, edgecolor=SURFACE, linewidth=0.5)
        ax.axvline(0, color=INK2, lw=0.8)
        ax.axvline(ci["mean"], color=INK, lw=1.2, ls="--")
        ax.set_title(f"{m}\nΔ_beh mean {ci['mean']:.2f} [{ci['lo']:.2f}, {ci['hi']:.2f}]", fontsize=8.5)
        ax.set_xlabel("Δ_beh = LD(SC) − LD(WC)  [nats]")
        ax.set_ylabel("items" if k == 0 else "")
    fig.tight_layout()
    save(fig, figdir, "F1_behavior.png", notes,
         "left: mean LD per condition (EX, SC, SCfar, RC, WC, WCfar, SA, WA) with 95% bootstrap CI; right: per-model "
         "histogram of Δ_beh = LD(SC) − LD(WC) (dashed = mean).", nstr(data, ms), ms)


def f2(data, figdir, notes, nb):
    ms = list(data)
    fig, axes = plt.subplots(2, len(ms), figsize=(3.6 * len(ms), 5.6), squeeze=False, sharey="row")
    for k, m in enumerate(ms):
        r = data[m]
        ax = axes[0, k]
        band(ax, profile(r, "SC", "WC", "pred", "L", nb), SERIES[0], "pred (i)")
        band(ax, profile(r, "SC", "WC", "rand", "L", nb), SERIES[1], "rand")
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_title(f"{m}\nsingle-layer KV patch WC→SC")
        ax.set_xlabel("layer")
        if k == 0:
            ax.set_ylabel("recovered fraction R")
            ax.legend(fontsize=8)
        ax = axes[1, k]
        for site, col in (("pred", SERIES[0]), ("rand", SERIES[1])):
            pf = profile(r, "SC", "WC", site, "from", nb)
            ra = ratio(r, "SC", "WC", site, "all", nb)
            if len(pf):
                pf = np.vstack([[0, ra["ratio"], ra["lo"], ra["hi"]], pf])
            band(ax, pf, col, f"{site}: layers l..L−1", ls="-")
            pt = profile(r, "SC", "WC", site, "to", nb)
            if len(pt):
                pt = np.vstack([pt, [r["meta"]["n_layers"] - 1, ra["ratio"], ra["lo"], ra["hi"]]])
            band(ax, pt, col, f"{site}: layers 0..l", ls="--")
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xlabel("l")
        ax.set_title("cumulative windows")
        if k == 0:
            ax.set_ylabel("recovered fraction R")
            ax.legend(fontsize=7)
    fig.tight_layout()
    save(fig, figdir, "F2_layer_profile.png", notes,
         "top: recovered fraction R of single-layer K/V patch (WC→SC) at pred (i) vs rand per layer; bottom: cumulative "
         "windows from<l> (solid, l..L−1) and to<l> (dashed, 0..l); bands = 95% paired bootstrap CI of the ratio "
         f"(n_boot={nb}).", nstr(data, ms), ms)


def f3(data, figdir, notes, nb):
    ms = list(data)
    sites = ["pred", "rand", "subj", "subj_keepi", "allpos"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw=dict(width_ratios=[5, 3]))
    w = 0.8 / len(ms)
    ax = axes[0]
    for k, m in enumerate(ms):
        for j, s in enumerate(sites):
            c = ratio(data[m], "SC", "WC", s, "all", nb)
            x = j + (k - (len(ms) - 1) / 2) * w
            ax.bar(x, c["ratio"], width=w * 0.92, color=MODEL_COLOR[m], label=m if j == 0 else None)
            if np.isfinite(c["lo"]):
                ax.errorbar(x, c["ratio"], yerr=ci_err(c), color=INK, lw=1, capsize=0)
    ax.set_xticks(range(len(sites)))
    ax.set_xticklabels(["pred (i)", "rand", "subj*", "subj, i kept SC", "allpos"])
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_ylabel("recovered fraction R")
    ax.set_title("K/V patch WC→SC, all layers, by site")
    ax.legend(fontsize=8)
    ax = axes[1]
    rs = ["pred", "rand"]
    for k, m in enumerate(ms):
        r = data[m]
        for j, s in enumerate(rs):
            p = r["patch"]
            q = p[(p.target == "WC") & (p.source == "SC") & (p.site == s) & (p.layers == "all")].set_index("item_id").LD
            if q.empty:
                continue
            num = q - r["wide"].WC.reindex(q.index)
            dd = (r["wide"].SC - r["wide"].WC).reindex(q.index)
            c = bootstrap_ratio_ci(num.values, dd.values, n_boot=nb)
            x = j + (k - (len(ms) - 1) / 2) * w
            ax.bar(x, c["ratio"], width=w * 0.92, color=MODEL_COLOR[m])
            if np.isfinite(c["lo"]):
                ax.errorbar(x, c["ratio"], yerr=ci_err(c), color=INK, lw=1, capsize=0)
    ax.set_xticks(range(len(rs)))
    ax.set_xticklabels(["pred (i)", "rand"])
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_ylabel("induced fraction (LD_patch − LD_WC) / Δ_beh")
    ax.set_title("reverse: SC K/V into WC, all layers")
    fig.tight_layout()
    save(fig, figdir, "F3_site_comparison.png", notes,
         "left: R for all-layer K/V patch WC→SC at pred, rand, subj (*equivalent to the full WC run by construction), "
         "subj with i's K/V clamped to SC, allpos; right: reverse patch SC→WC at pred/rand as fraction of Δ_beh; "
         "error bars = 95% paired bootstrap CI.", nstr(data, ms), ms)


def f4(data, figdir, notes, nb):
    ms = [m for m in data if not data[m]["abl"].empty]
    if not ms:
        return
    dirs = [("A", SERIES[0]), ("C", SERIES[1]), ("B", SERIES[2]), ("gauss", SERIES[3])]
    fig, axes = plt.subplots(2, len(ms), figsize=(3.6 * len(ms), 5.4), squeeze=False, sharey=True)
    for k, m in enumerate(ms):
        r = data[m]
        a = r["abl"][r["abl"].kind == "dir"]
        for row, mode in enumerate(("zero", "mean")):
            ax = axes[row, k]
            for d, col in dirs:
                g = a[(a.direction == d) & (a["mode"] == mode)]
                pts = []
                for l0, gg in g.groupby("l0"):
                    e = r["wide"].SC.reindex(gg.item_id).values - gg.LD.values
                    c = bootstrap_mean_ci(e, n_boot=nb)
                    pts.append((l0, c["mean"], c["lo"], c["hi"]))
                pts = np.array(pts)
                if len(pts):
                    band(ax, pts, col, f"û_{d}" if d != "gauss" else "Gaussian", marker="o")
            ax.axhline(0, color=INK2, lw=0.8)
            ax.set_title(f"{m}\nmode = {mode}" if row == 0 else f"mode = {mode}")
            ax.set_xlabel("l0 (ablate at i for all layers ≥ l0)")
            if k == 0:
                ax.set_ylabel("LD(SC) − LD(ablated)  [nats]")
                if row == 0:
                    ax.legend(fontsize=8)
    fig.tight_layout()
    save(fig, figdir, "F4_direction_ablation.png", notes,
         "reduction of LD from projecting out û_A, û_C, û_B or a Gaussian direction from the residual at i for all "
         "layers ≥ l0 (top: zero, bottom: mean = WC reference coordinate); mean with 95% bootstrap CI.",
         nstr(data, ms), ms)


def f5(data, figdir, notes, nb):
    ms = [m for m in data if not data[m]["lens"].empty]
    fig, axes = plt.subplots(2, len(ms), figsize=(3.6 * len(ms), 5.4), squeeze=False, sharex="col")
    for k, m in enumerate(ms):
        r = data[m]
        ax = axes[0, k]
        for c, col in (("SC", SERIES[0]), ("WC", SERIES[1]), ("RC", SERIES[2])):
            g = r["lens"][r["lens"].cond == c].groupby("layer").logp_A
            ax.plot(g.mean().index, g.mean().values, color=col, label=f"{c}: log p_l(A)")
        g = r["lens"][r["lens"].cond == "RC"].groupby("layer").logp_Aalt
        ax.plot(g.mean().index, g.mean().values, color=SERIES[2], ls="--", label="RC: log p_l(A_alt)")
        ax.set_title(f"{m}\nlogit lens at i (mean over items)")
        if k == 0:
            ax.set_ylabel("log-prob at i")
            ax.legend(fontsize=7)
        ax = axes[1, k]
        band(ax, profile(r, "SC", "WC", "pred", "L", nb), SERIES[0], "single-layer K/V patch at i")
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xlabel("layer")
        if k == 0:
            ax.set_ylabel("recovered fraction R")
            ax.legend(fontsize=7)
    fig.tight_layout()
    save(fig, figdir, "F5_logit_lens_vs_patch.png", notes,
         "top: logit lens at i (output of each layer, final norm + unembedding): mean log p(A) in SC/WC/RC and "
         "log p(A_alt) in RC; bottom: single-layer K/V patch profile at i (same as F2 top) on the same layer axis.",
         nstr(data, ms), ms)


def f6(data, figdir, notes, nb):
    ms = list(data)
    fig, axes = plt.subplots(2, len(ms), figsize=(3.6 * len(ms), 6), squeeze=False)
    for k, m in enumerate(ms):
        r = data[m]
        s = pd.Series({it["item_id"]: it["local"]["SC"]["logp_A"] - it["local"]["WC"]["logp_A"] for it in r["items"]})
        D = (r["wide"].SC - r["wide"].WC)
        E = patch_e(r, "SC", "WC", "pred", "all")
        for row, (y, lab) in enumerate(((D, "Δ_beh = LD(SC) − LD(WC)"), (E, "E_pred,all = LD(SC) − LD(patch)"))):
            ax = axes[row, k]
            df = pd.concat([s.rename("s"), y.rename("y")], axis=1).dropna()
            rho, p = spearmanr(df.s, df.y)
            ax.scatter(df.s, df.y, s=10, color=MODEL_COLOR[m], alpha=0.55, edgecolors="none")
            ax.axhline(0, color=INK2, lw=0.8)
            ax.set_title((f"{m}\n" if row == 0 else "") + f"Spearman ρ = {rho:.2f} (p = {p:.1g}, n = {len(df)})",
                         fontsize=8.5)
            ax.set_xlabel("s = log p_i(A|SC) − log p_i(A|WC)")
            if k == 0:
                ax.set_ylabel(lab + "  [nats]")
    fig.tight_layout()
    save(fig, figdir, "F6_dose_response.png", notes,
         "per-item local-prediction strength s vs Δ_beh (top) and vs the all-layer K/V patch effect at i (bottom), "
         "with Spearman ρ.", nstr(data, ms), ms)


def f7(data, figdir, notes, nb):
    ms = [m for m in data if data[m]["patch"].layers.str.contains("H").any()]
    if not ms:
        return
    fig, axes = plt.subplots(1, len(ms), figsize=(3.8 * len(ms), 4.8), squeeze=False)
    for k, m in enumerate(ms):
        r = data[m]
        p = r["patch"]
        q = p[(p.target == "SC") & (p.source == "WC") & (p.site == "pred") & p.layers.str.match(r"^L\d+H\d+$")].copy()
        lh = q.layers.str.extract(r"L(\d+)H(\d+)").astype(int)
        q["l"], q["h"] = lh[0].values, lh[1].values
        q["E"] = r["wide"].SC.reindex(q.item_id).values - q.LD.values
        Dm = (r["wide"].SC - r["wide"].WC).reindex(q.item_id.unique()).mean()
        M = q.groupby(["l", "h"]).E.mean().unstack("h") / Dm
        v = np.nanmax(np.abs(M.values))
        ax = axes[0, k]
        im = ax.imshow(M.values, aspect="auto", origin="lower", cmap=DIV, vmin=-v, vmax=v, interpolation="nearest")
        ax.set_xlabel("KV head")
        ax.set_ylabel("layer")
        ax.set_xticks(range(M.shape[1]))
        ax.grid(False)
        ax.set_title(f"{m}\nKV-head patch WC→SC at i: R per (layer, head)", fontsize=9)
        cb = fig.colorbar(im, ax=ax, fraction=0.05)
        cb.set_label("recovered fraction R")
    fig.tight_layout()
    save(fig, figdir, "F7_kvhead_heatmap.png", notes,
         "recovered fraction (mean effect / mean Δ_beh) when only one KV head's K/V at i in one layer is patched "
         "WC→SC; diverging scale centred at 0.", nstr(data, ms), ms)


def f8(data, figdir, notes, nb):
    ms = list(data)
    sites = ["pred", "rand", "subj", "allpos"]
    w = 0.8 / len(ms)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    ax = axes[0]
    for k, m in enumerate(ms):
        r = data[m]
        p = r["patch"]
        sc = r["beh"][r["beh"].cond == "SC"].set_index("item_id")
        for j, s in enumerate(sites):
            q = p[(p.target == "SC") & (p.source == "RC") & (p.site == s) & (p.layers == "all")].set_index("item_id")
            if q.empty:
                continue
            shift = (q.logp_Aalt - q.logp_A) - (sc.logp_Aalt - sc.logp_A).reindex(q.index)
            c = bootstrap_mean_ci(shift.values, n_boot=nb)
            x = j + (k - (len(ms) - 1) / 2) * w
            ax.bar(x, c["mean"], width=w * 0.92, color=MODEL_COLOR[m], label=m if j == 0 else None)
            ax.errorbar(x, c["mean"], yerr=ci_err(c), color=INK, lw=1)
    ax.set_xticks(range(len(sites)))
    ax.set_xticklabels(sites)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_ylabel("Δ[log p(A_alt) − log p(A)] vs SC  [nats]")
    ax.set_title("redirect: K/V patch RC→SC, all layers")
    ax.legend(fontsize=8)
    ax = axes[1]
    pairs = [("SC", "WC", "conflict WC→SC"), ("SA", "WA", "aligned WA→SA")]
    xt = []
    for j, s in enumerate(["pred", "rand", "allpos"]):
        for jj, (t, src, lab) in enumerate(pairs):
            xt.append(f"{s}\n{t}")
            for k, m in enumerate(ms):
                e = patch_e(data[m], t, src, s, "all")
                if e.empty:
                    continue
                c = bootstrap_mean_ci(e.values, n_boot=nb)
                x = 2 * j + jj + (k - (len(ms) - 1) / 2) * w
                ax.bar(x, c["mean"], width=w * 0.92, color=MODEL_COLOR[m], hatch="//" if t == "SA" else None,
                       edgecolor=SURFACE)
                ax.errorbar(x, c["mean"], yerr=ci_err(c), color=INK, lw=1)
    ax.set_xticks(range(len(xt)))
    ax.set_xticklabels(xt, fontsize=8)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_ylabel("LD(target) − LD(patched)  [nats]")
    ax.set_title("conflict (SC, plain) vs aligned (SA, hatched), all layers")
    fig.tight_layout()
    save(fig, figdir, "F8_redirect_aligned.png", notes,
         "left: change in log p(A_alt) − log p(A) after all-layer K/V patch RC→SC per site (items with an S_alt); "
         "right: raw patch effect in nats for conflict (WC→SC) vs aligned (WA→SA, hatched) per site; 95% bootstrap CI.",
         nstr(data, ms), ms)


def f9(data, figdir, notes, nb):
    ms = [m for m in data if not data[m]["abl"].empty]
    fig, axes = plt.subplots(1, len(ms), figsize=(3.6 * len(ms), 3.4), squeeze=False, sharey=True)
    for k, m in enumerate(ms):
        r = data[m]
        a = r["abl"][r["abl"].kind == "freeze"]
        ax = axes[0, k]
        for s, col in (("pred", SERIES[0]), ("rand", SERIES[1])):
            pts = []
            for l0, g in a[a.site == s].groupby("l0"):
                e = r["wide"].SC.reindex(g.item_id).values - g.LD.values
                c = bootstrap_mean_ci(e, n_boot=nb)
                pts.append((l0, c["mean"], c["lo"], c["hi"]))
            band(ax, np.array(pts), col, "pred (i)" if s == "pred" else "rand", marker="o")
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_title(f"{m}\nfreeze position from layer l0 on")
        ax.set_xlabel("l0")
        if k == 0:
            ax.set_ylabel("LD(SC) − LD(frozen)  [nats]")
            ax.legend(fontsize=8)
    fig.tight_layout()
    save(fig, figdir, "F9_freeze.png", notes,
         "POP-style freeze: the position's layer input is held at its layer-l0 residual for all layers ≥ l0; "
         "LD reduction vs SC for i vs a random suffix position; mean with 95% bootstrap CI.", nstr(data, ms), ms)


def f10(data, figdir, notes, nb):
    ms = [m for m in data if not data[m]["attn"].empty]
    fig, axes = plt.subplots(2, len(ms), figsize=(3.6 * len(ms), 5.4), squeeze=False, sharex="col")
    for k, m in enumerate(ms):
        a = data[m]["attn"]
        for row, (col_, lab) in enumerate((("attn_final_to_i", "attention final → i"),
                                           ("attn_final_to_subj", "attention final → subject span"))):
            ax = axes[row, k]
            for c, colr in (("SC", SERIES[0]), ("WC", SERIES[1])):
                g = a[a.cond == c]
                mean_h = g.groupby("layer")[col_].mean()
                max_h = g.groupby(["layer", "head"])[col_].mean().groupby("layer").max()
                ax.plot(mean_h.index, mean_h.values, color=colr, label=f"{c}: mean over heads")
                ax.plot(max_h.index, max_h.values, color=colr, ls="--", label=f"{c}: max head")
            ax.set_title((f"{m}\n" if row == 0 else "") + lab, fontsize=9)
            if row == 1:
                ax.set_xlabel("layer")
            if k == 0:
                ax.set_ylabel("attention weight")
                if row == 0:
                    ax.legend(fontsize=7)
    fig.tight_layout()
    save(fig, figdir, "F10_attention.png", notes,
         "attention weight from the final position to i (top) and to the subject span (bottom) per layer, SC vs WC: "
         "mean over heads (solid) and the head with the largest item-mean weight (dashed).", nstr(data, ms), ms)


def med_wide(r):
    """mediation.csv -> item x (ablate_dir, patch_layers) LD table."""
    return r["med"].pivot_table(index="item_id", columns=["ablate_dir", "patch_layers"], values="LD", aggfunc="first")


def f11(data, figdir, notes, nb):
    ms = [m for m in data if not data[m]["med"].empty]
    if not ms:
        return
    from scipy.stats import pearsonr
    fig, axes = plt.subplots(len(ms), 3, figsize=(12.2, 3.3 * len(ms)), squeeze=False,
                             gridspec_kw=dict(width_ratios=[1.15, 1.0, 1.15]))
    for k, m in enumerate(ms):
        w = med_wide(data[m])
        spec = data[m]["med"].drop_duplicates("patch_layers").set_index("patch_layers").patch_layers_spec
        pe = {pl: w[("none", "none")] - w[("none", pl)] for pl in ("mid", "late", "all")}
        abl = w[("C", "none")] - w[("A", "none")]  # (LD_SC - LD_A) - (LD_SC - LD_C)
        # (left) patch windows vs ablation effect
        ax = axes[k, 0]
        bars = [(f"patch mid\n({spec['mid']})", pe["mid"], SERIES[0]),
                (f"patch late\n({spec['late']})", pe["late"], SERIES[0]),
                ("patch all", pe["all"], "#8fb6e8"),
                ("ablate\nû_A − û_C", abl, SERIES[1])]
        for x, (lab, v, col) in enumerate(bars):
            c = bootstrap_mean_ci(v.values, n_boot=nb)
            ax.bar(x, c["mean"], color=col, width=0.65)
            ax.errorbar(x, c["mean"], yerr=ci_err(c), color=INK, capsize=3, lw=1)
            ax.text(x, max(c["hi"], 0) + 0.02, f"{c['mean']:.2f}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(range(len(bars)))
        ax.set_xticklabels([b[0] for b in bars], fontsize=8)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_ylabel("LD reduction at final  [nats]")
        ax.set_ylim(top=ax.get_ylim()[1] * 1.08)
        ax.set_title(f"{m}: K/V patch WC→SC at i vs direction ablation", fontsize=9)
        # (middle) per-item scatter
        ax = axes[k, 1]
        x, y = pe["late"].values, abl.values
        ok = np.isfinite(x) & np.isfinite(y)
        ax.scatter(x[ok], y[ok], s=7, alpha=0.45, color=MODEL_COLOR.get(m, SERIES[0]), lw=0)
        pr, sr = pearsonr(x[ok], y[ok])[0], spearmanr(x[ok], y[ok])[0]
        prm = pearsonr(pe["mid"].values[ok], y[ok])[0]
        lo = min(np.nanmin(x[ok]), np.nanmin(y[ok]))
        hi = max(np.nanmax(x[ok]), np.nanmax(y[ok]))
        ax.plot([lo, hi], [lo, hi], color=INK2, lw=0.8, ls="--")
        ax.axhline(0, color=GRID, lw=0.8)
        ax.axvline(0, color=GRID, lw=0.8)
        ax.text(0.03, 0.97, f"Pearson r = {pr:.2f}\nSpearman ρ = {sr:.2f}\n(vs mid window: r = {prm:.2f})\n"
                f"n = {ok.sum()}", transform=ax.transAxes, va="top", fontsize=8)
        ax.set_xlabel(f"late-window patch effect ({spec['late']})  [nats]")
        ax.set_ylabel("ablation effect û_A − û_C  [nats]")
        ax.set_title("per item (dashed: y = x)", fontsize=9)
        # (right) patch effect conditional on ablation
        ax = axes[k, 2]
        conds = [("none", "no ablation", "#9a9994"), ("A", "after ablating û_A", SERIES[1]),
                 ("C", "after ablating û_C", SERIES[2])]
        wd = 0.26
        for gi, pl in enumerate(("late", "mid")):
            for ci, (d, lab, col) in enumerate(conds):
                v = w[(d, "none")] - w[(d, pl)]
                c = bootstrap_mean_ci(v.values, n_boot=nb)
                xx = gi + (ci - 1) * wd
                ax.bar(xx, c["mean"], width=wd * 0.95, color=col, label=lab if gi == 0 else None)
                ax.errorbar(xx, c["mean"], yerr=ci_err(c), color=INK, capsize=2.5, lw=1)
        ax.set_xticks([0, 1])
        ax.set_xticklabels([f"late ({spec['late']})", f"mid ({spec['mid']})"], fontsize=8)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_ylabel("LD(abl) − LD(abl + patch)  [nats]")
        ax.set_title("patch effect with / without ablation at i (l0 = 0)", fontsize=9)
        if k == 0:
            ax.legend(fontsize=7.5, loc="upper left")
    fig.tight_layout()
    save(fig, figdir, "F11_mediation.png", notes,
         "mediation factorial (results/<model>/mediation.csv, target SC, all 12 cells in one batch per item group): "
         "left: LD reduction from WC→SC K/V patch at i restricted to the mid window to{L/2}, the late window "
         "from{L−4}, or all layers, next to the zero-ablation effect û_A − û_C at i (l0 = 0); middle: per-item "
         "ablation effect (A − C) vs late-window patch effect with Pearson r / Spearman ρ (and r vs the mid window); "
         "right: patch effect LD(abl) − LD(abl + patch) for the late and mid windows with no ablation, after "
         "ablating û_A, after ablating û_C (ablation hook applied to the residual first, then i's K/V overwritten "
         "in patched layers); mean with 95% bootstrap CI.",
         nstr(data, ms), ms)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(HERE, "..", "results"))
    ap.add_argument("--figures", default=os.path.join(HERE, "..", "figures"))
    ap.add_argument("--n_boot", type=int, default=10000)
    ap.add_argument("--n_boot_profile", type=int, default=2000)
    args = ap.parse_args()
    os.makedirs(args.figures, exist_ok=True)
    data = load(args.results)
    print("models:", list(data), "| stats:", STATS_SRC)
    notes = []
    nb, nbp = args.n_boot, args.n_boot_profile
    f1(data, args.figures, notes, nb)
    f2(data, args.figures, notes, nbp)
    f3(data, args.figures, notes, nb)
    f4(data, args.figures, notes, nbp)
    f5(data, args.figures, notes, nbp)
    f6(data, args.figures, notes, nb)
    f7(data, args.figures, notes, nb)
    f8(data, args.figures, notes, nb)
    f9(data, args.figures, notes, nbp)
    f10(data, args.figures, notes, nb)
    f11(data, args.figures, notes, nb)
    with open(os.path.join(args.figures, "FIGURES.md"), "w") as f:
        f.write("# Figures\n\nGenerated by `code/make_figures.py` from `results/<model_tag>/`. CIs: 95% percentile "
                f"item bootstrap via `{STATS_SRC}` (n_boot = {nb} for bars/points, {nbp} for layer/l0 profiles). "
                "R = mean(LD_target − LD_patch) / mean(LD_target − LD_source), paired.\n\n")
        f.write("\n".join(notes) + "\n")
    print("\n".join(notes))


if __name__ == "__main__":
    main()
