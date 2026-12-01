"""Item-paired estimates for the unrealized prediction experiment."""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

NAN = float("nan")
MODELS = ("llama31-8b-inst", "qwen25-7b-inst", "llama31-8b-base")


def _pairs(*seqs):
    arrays = [np.asarray(s, dtype=float) for s in seqs]
    if any(a.ndim != 1 or a.shape != arrays[0].shape for a in arrays):
        raise ValueError("expected equal-length one-dimensional samples")
    keep = np.logical_and.reduce([np.isfinite(a) for a in arrays])
    return [a[keep] for a in arrays]


def _indices(n, n_boot, seed):
    rng = np.random.default_rng(seed)
    if n_boot < 1:
        raise ValueError("n_boot must be positive")
    for start in range(0, n_boot, 128):
        yield rng.integers(n, size=(min(128, n_boot - start), n))


def _ci(draws, alpha):
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between zero and one")
    draws = np.asarray(draws)
    valid = np.isfinite(draws)
    if not valid.any() or valid.mean() < 0.95:
        return NAN, NAN
    return tuple(np.quantile(draws[valid], [alpha / 2, 1 - alpha / 2]))


def bootstrap_mean_ci(x, n_boot=10000, alpha=0.05, seed=0):
    (x,) = _pairs(x)
    draws = (
        np.concatenate([x[j].mean(1) for j in _indices(len(x), n_boot, seed)])
        if x.size
        else []
    )
    lo, hi = _ci(draws, alpha)
    return {"mean": x.mean() if x.size else NAN, "lo": lo, "hi": hi}


def bootstrap_ratio_ci(num, den, n_boot=10000, alpha=0.05, seed=0):
    num, den = _pairs(num, den)
    ratio = num.mean() / den.mean() if den.size and den.mean() != 0 else NAN
    lo = hi = NAN
    if np.isfinite(ratio):
        draws = np.concatenate(
            [
                np.column_stack((num[j].mean(1), den[j].mean(1)))
                for j in _indices(len(den), n_boot, seed)
            ]
        )
        left, right = _ci(draws[:, 1], alpha)
        if left > 0 or right < 0:
            with np.errstate(divide="ignore", invalid="ignore"):
                lo, hi = _ci(draws[:, 0] / draws[:, 1], alpha)
    return {"ratio": ratio, "lo": lo, "hi": hi}


def cluster_bootstrap_mean_ci(x, clusters, n_boot=10000, alpha=0.05, seed=0):
    x = np.asarray(x, dtype=float)
    groups = np.asarray(clusters)
    if x.ndim != 1 or x.shape != groups.shape:
        raise ValueError("one cluster label per item required")
    keep = np.isfinite(x) & pd.notna(groups)
    x = x[keep]
    idx, names = pd.factorize(groups[keep])
    lo = hi = NAN
    if len(names) >= 2:
        sums, ns = np.bincount(idx, weights=x), np.bincount(idx)
        draws = np.concatenate(
            [sums[j].sum(1) / ns[j].sum(1) for j in _indices(len(ns), n_boot, seed)]
        )
        lo, hi = _ci(draws, alpha)
    return {"mean": x.mean() if x.size else NAN, "lo": lo, "hi": hi}


def paired_test(x):
    (x,) = _pairs(x)
    n = x.size
    mean = x.mean() if n else NAN
    sd = x.std(ddof=1) if n >= 2 else NAN
    dz = mean / sd if sd > 0 else NAN
    nonzero = x[x != 0]
    t_p = float(2 * stats.t.sf(abs(dz) * np.sqrt(n), n - 1)) if sd > 0 else NAN
    return {
        "n": n,
        "mean": mean,
        "sd": sd,
        "dz": dz,
        "t_p": t_p,
        "wilcoxon_p": float(stats.wilcoxon(x).pvalue)
        if nonzero.size
        else (1.0 if n else NAN),
        "sign_p": stats.binomtest(sum(nonzero > 0), nonzero.size).pvalue
        if nonzero.size
        else (1.0 if n else NAN),
    }


def holm(pvals):
    p = np.asarray(pvals, dtype=float)
    missing = ~np.isfinite(p)
    ordered = np.where(missing, 1.0, p)
    if ((ordered < 0) | (ordered > 1)).any():
        raise ValueError("p values must be in [0, 1]")
    order = np.argsort(ordered)
    out = np.empty_like(p)
    out[order] = np.minimum(
        1.0, np.maximum.accumulate(ordered[order] * np.arange(len(p), 0, -1))
    )
    out[missing] = NAN
    return out.tolist()


def _pearson(a, b):
    a = a - a.mean(axis=-1, keepdims=True)
    b = b - b.mean(axis=-1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (a * b).sum(-1) / np.sqrt((a * a).sum(-1) * (b * b).sum(-1))


def _rho(x, y):
    a, b = (stats.rankdata(v, axis=-1) for v in (x, y))
    return _pearson(a, b)


def _correlation(frame, n_boot, kind="spearman"):
    calc = _rho if kind == "spearman" else _pearson
    x, y = frame[["strength", "effect"]].to_numpy().T
    ok = len(x) >= 3 and np.ptp(x) > 0 and np.ptp(y) > 0
    groups = [ix for ix in frame.groupby("rel").indices.values()]
    point = p = NAN
    draws = cluster = np.array([])
    if ok:
        point, p = (stats.spearmanr if kind == "spearman" else stats.pearsonr)(x, y)
        draws = np.concatenate([calc(x[j], y[j]) for j in _indices(len(x), n_boot, 0)])
        if len(groups) >= 2:
            # Equal-length draws can be ranked in batches, including unequal family sizes.
            counts = defaultdict(int)
            for j in _indices(len(groups), n_boot, 0):
                for ids in j:
                    times = tuple(np.bincount(ids, minlength=len(groups)))
                    counts[times] += 1
            weighted = []
            for times, repeats in counts.items():
                ids = np.concatenate([np.tile(g, t) for g, t in zip(groups, times)])
                weighted.extend([calc(x[ids], y[ids])] * repeats)
            cluster = np.asarray(weighted)
    lo, hi = _ci(draws, 0.05)
    clo, chi = _ci(cluster, 0.05)
    return {
        "n": len(x),
        "estimate": point,
        "p_raw": p,
        "lo": lo,
        "hi": hi,
        "n_clusters": len(groups),
        "cluster_lo": clo,
        "cluster_hi": chi,
        "valid_boot": int(np.isfinite(draws).sum()),
        "valid_cluster_boot": int(np.isfinite(cluster).sum()),
    }


def _finite_json(value):
    if isinstance(value, dict):
        return {k: _finite_json(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_finite_json(v) for v in value]
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return None
    if isinstance(value, np.integer):
        return int(value)
    return value


def _mean_samples(data, relations, n_boot):
    """Joint means on complete items, with item and whole-family draws."""
    data = data.replace([np.inf, -np.inf], np.nan).dropna()
    x = data.to_numpy(dtype=float)
    labels = relations.reindex(data.index)
    group = data.groupby(labels)
    sums = group.sum().to_numpy()
    counts = group.size().to_numpy()
    blank = np.empty((0, data.shape[1]))
    item = (
        np.concatenate([x[j].mean(1) for j in _indices(len(x), n_boot, 0)])
        if len(x)
        else blank
    )
    cluster = blank
    if len(counts) >= 2 and labels.notna().all():
        cluster = np.concatenate(
            [
                sums[j].sum(1) / counts[j].sum(1)[:, None]
                for j in _indices(len(counts), n_boot, 0)
            ]
        )
    return {"n": len(x), "n_clusters": len(counts)}, (
        data.mean().to_numpy()[None, :],
        item,
        cluster,
    )


def _measure(samples, statistic, denominators=()):
    counts, (point, item, cluster) = samples

    def identifiable(draws):
        for k in denominators:
            lo, hi = _ci(draws[:, k], 0.05)
            if not (lo > 0 or hi < 0):
                return False
        return True

    with np.errstate(divide="ignore", invalid="ignore"):
        estimate = statistic(point)[0] if identifiable(item) else NAN
        lo, hi = _ci(statistic(item), 0.05) if identifiable(item) else (NAN, NAN)
        clo, chi = (
            _ci(statistic(cluster), 0.05) if identifiable(cluster) else (NAN, NAN)
        )
    return dict(
        **counts, estimate=estimate, lo=lo, hi=hi, cluster_lo=clo, cluster_hi=chi
    )


def _layer_analysis(
    tag, n_layers, patches, patch_rows, ablation, relations, n_boot, tables, notes
):
    mid = n_layers // 2
    early, late = f"to{mid}", f"from{n_layers - 4}"
    for window in (early, f"from{mid}", late, "all"):
        if window not in patch_rows:
            notes.append(f"Missing pred WC→SC patch {window}")
            continue
        source = patch_rows[window]
        fields = (
            "n",
            "n_clusters",
            "estimate",
            "lo",
            "hi",
            "cluster_lo",
            "cluster_hi",
            "recovered_fraction",
            "ratio_n",
            "ratio_lo",
            "ratio_hi",
            "ratio_cluster_lo",
            "ratio_cluster_hi",
        )
        tables["layer_decomposition"].append(
            dict(
                model=tag,
                layers=window,
                metric="patch",
                **{k: source[k] for k in fields},
            )
        )
    starts = [int(k[4:]) for k in patches if re.fullmatch(r"from\d+", k)]
    if starts and {"all", early} <= patches.keys():
        start = min(starts, key=lambda k: (abs(k - mid - 1), -k))
        suffix = f"from{start}"
        if start != mid + 1:
            notes.append(
                f"Non-additivity uses {early} and {suffix}; requested from{mid + 1} absent"
            )
        residual = patches["all"] - patches[early] - patches[suffix]
        result = _measure(
            _mean_samples(residual.to_frame(), relations, n_boot), lambda a: a[:, 0]
        )
        tables["layer_decomposition"].append(
            dict(
                model=tag,
                layers=f"all-({early}+{suffix})",
                metric="nonadditivity",
                **result,
            )
        )
    else:
        notes.append("Non-additivity unavailable: missing all, prefix or suffix")
    if ablation.empty:
        notes.append("Missing A-C zero ablation at pred, l0=0")
        return
    for w in (late, early):
        if w not in patches:
            continue
        frame = pd.concat(
            [ablation.rename("strength"), patches[w].rename("effect")], axis=1
        )
        frame = frame.replace([np.inf, -np.inf], np.nan).dropna()
        frame["rel"] = relations.reindex(frame.index)
        for kind in ("pearson", "spearman"):
            row = _correlation(frame, n_boot, kind)
            tables["ablation_patch_coupling"].append(
                dict(model=tag, layers=w, metric=kind, **row)
            )
        if w == late:
            diff = frame.strength - frame.effect
            row = _measure(
                _mean_samples(diff.to_frame(), relations, n_boot), lambda a: a[:, 0]
            )

            def equivalent(lo, hi):
                return (
                    bool(-0.1 < lo and hi < 0.1)
                    if np.isfinite([lo, hi]).all()
                    else None
                )

            tables["ablation_patch_coupling"].append(
                dict(
                    model=tag,
                    layers=w,
                    metric="mean_difference",
                    **row,
                    equivalent=equivalent(row["lo"], row["hi"]),
                    cluster_equivalent=equivalent(row["cluster_lo"], row["cluster_hi"]),
                )
            )


def _mediation(data, tag, n_boot, tables, notes):
    contrasts = {}
    effects = {}
    data = data.loc[
        (data.target == "SC")
        & (data.patch_layers.eq("none") | data.patch_site.eq("pred"))
        & (data.ablate_dir.eq("none") | data.ablate_l0.eq(0))
    ].copy()
    if data.empty:
        notes.append("Mediation unavailable: no matching SC factorial rows")
    relations = data[["item_id", "rel"]].drop_duplicates()
    if relations.item_id.duplicated().any():
        raise ValueError(f"{tag}: inconsistent mediation relation")
    relations = relations.set_index("item_id").rel
    wide = data.pivot(
        index="item_id", columns=["ablate_dir", "patch_layers"], values="LD"
    )

    def record(window, metric, row, spec=""):
        tables["mediation"].append(
            dict(model=tag, window=window, patch_layers_spec=spec, metric=metric, **row)
        )

    for window in ("late", "mid", "all"):
        keys = [(d, w) for d in ("none", "A", "C") for w in ("none", window)]
        if not all(k in wide for k in keys):
            if len(data):
                notes.append(f"mediation {window}: missing intervention cell")
            continue
        specs = (
            data.loc[data.patch_layers == window, "patch_layers_spec"].dropna().unique()
        )
        if len(specs) != 1:
            notes.append(f"mediation {window}: inconsistent or absent layer spec")
            continue
        e = pd.DataFrame(
            {d: wide[d, "none"] - wide[d, window] for d in ("none", "A", "C")}
        )
        e = e.replace([np.inf, -np.inf], np.nan).dropna()
        if len(e) < len(wide):
            notes.append(
                f"mediation {window}: {len(wide) - len(e)} incomplete items excluded"
            )
        effects[window] = e
        samples = _mean_samples(e, relations, n_boot)
        for i, d in enumerate(e):
            record(
                window,
                f"E_given_{d}",
                _measure(samples, lambda x, k=i: x[:, k]),
                specs[0],
            )
        for metric, statistic in [
            ("M", lambda x: 1 - x[:, 1] / x[:, 0]),
            ("M_C", lambda x: 1 - x[:, 2] / x[:, 0]),
            ("M_minus_M_C", lambda x: (x[:, 2] - x[:, 1]) / x[:, 0]),
        ]:
            row = _measure(samples, statistic, [0])
            record(window, metric, row, specs[0])
            if metric == "M_minus_M_C":
                contrasts[window] = row
                if not np.isfinite(row["estimate"]):
                    notes.append(
                        f"mediation {window}: unidentified ratio on paired items"
                    )
        record(window, "I", _measure(samples, lambda x: x[:, 1] - x[:, 0]), specs[0])
    gap = {}
    if {"late", "mid"} <= effects.keys():
        inputs = []
        for window in ("late", "mid"):
            e = effects[window]
            inputs.extend([e.C - e.A, e["none"]])
        samples = _mean_samples(
            pd.concat(inputs, axis=1, ignore_index=True), relations, n_boot
        )
        gap = _measure(samples, lambda x: x[:, 0] / x[:, 1] - x[:, 2] / x[:, 3], [1, 3])
        record("late-minus-mid", "contrast_difference", gap)
    late, mid = (contrasts.get(w, {}) for w in ("late", "mid"))
    decision = "inconclusive"
    if np.isfinite([late.get("lo", NAN), mid.get("lo", NAN)]).all():
        if late["lo"] <= 0.5:
            decision = "criterion not met"
        elif mid["lo"] <= 0 <= mid["hi"] or gap.get("lo", NAN) > 0:
            decision = "supported"
        elif np.isfinite(gap.get("lo", NAN)):
            decision = "criterion not met"
    return {
        "decision": decision,
        "interval": "paired item bootstrap",
        "contrasts": contrasts,
        "late_minus_mid": gap,
    }


def summarize(root, out, n_boot=10000):
    root, out = Path(root), Path(out)
    tables = defaultdict(list)
    notes = defaultdict(list)
    primary = defaultdict(dict)
    records = []
    mediation = {}

    def effect(table, values, family, *, endpoint=None, **labels):
        values = values.replace([np.inf, -np.inf], np.nan).dropna()
        groups = relations.reindex(values.index)
        ci = bootstrap_mean_ci(values, n_boot)
        cluster = cluster_bootstrap_mean_ci(values, groups, n_boot)
        test = paired_test(values)
        row = dict(
            model=tag,
            **labels,
            **test,
            estimate=ci["mean"],
            lo=ci["lo"],
            hi=ci["hi"],
            n_clusters=groups.nunique(),
            cluster_lo=cluster["lo"],
            cluster_hi=cluster["hi"],
            p_raw=test["t_p"],
            family=family,
        )
        tables[table].append(row)
        records.append(row)
        if endpoint:
            primary[tag][endpoint] = row
        return row

    def read(name, keys, optional=()):
        path = directory / (name + ".csv")
        if not path.exists() or not path.stat().st_size:
            notes[tag].append(f"Missing or empty {path.name}")
            return pd.DataFrame(columns=keys)
        try:
            data = pd.read_csv(path, dtype={"item_id": str})
        except pd.errors.EmptyDataError:
            notes[tag].append(f"Empty {path.name}")
            return pd.DataFrame(columns=keys)
        absent = set(keys) - set(data)
        if absent:
            notes[tag].append(f"Skipped {name}: missing {sorted(absent)}")
            return pd.DataFrame(columns=keys)
        absent = set(optional) - set(data)
        if absent:
            notes[tag].append(f"{name}: unavailable columns {sorted(absent)}")
        return data

    alltags = []
    for directory in sorted(root.iterdir()):
        if (
            not directory.is_dir()
            or directory.resolve() == out.resolve()
            or directory.name == "summary"
        ):
            continue
        tag = directory.name
        alltags.append(tag)
        behavior = read(
            "behavior",
            ["item_id", "cond", "LD"],
            [
                "rel",
                "logp_A",
                "logp_B",
                "logp_Aalt",
                "pref_A",
                "fw_LD",
                "fw_logp_A",
                "fw_logp_B",
            ],
        )
        items = []
        itemfile = directory / "items.jsonl"
        if itemfile.exists():
            items = [
                json.loads(line)
                for line in itemfile.read_text().splitlines()
                if line.strip()
            ]
        else:
            notes[tag].append("Missing items.jsonl")
        item_rel = {str(i["item_id"]): i.get("rel") for i in items if "item_id" in i}
        if "rel" in behavior:
            relpairs = behavior[["item_id", "rel"]].dropna().drop_duplicates()
            if relpairs.item_id.duplicated().any():
                raise ValueError(f"{tag}: inconsistent relation")
            item_rel.update(relpairs.set_index("item_id").rel.to_dict())
        relations = pd.Series(item_rel, dtype=object)
        wide = behavior.pivot(index="item_id", columns="cond", values="LD")
        empty = pd.Series(dtype=float)

        def base(cond, frame=wide, missing=empty):
            return frame.get(cond, missing)

        for cond, g in behavior.groupby("cond"):
            for metric in (
                "LD",
                "pref_A",
                "logp_A",
                "logp_B",
                "logp_Aalt",
                "fw_logp_A",
                "fw_logp_B",
                "fw_LD",
            ):
                if metric in g:
                    v = g[metric].replace([np.inf, -np.inf], np.nan).dropna()
                    tables["behavior"].append(
                        dict(
                            model=tag,
                            cond=cond,
                            metric=metric,
                            n=len(v),
                            **bootstrap_mean_ci(v, n_boot),
                        )
                    )
        delta = base("SC") - base("WC")
        effect("behavior_delta", delta, "H1", endpoint="H1", contrast="SC-WC")
        if "fw_LD" in behavior:
            full = behavior.pivot(index="item_id", columns="cond", values="fw_LD")
            if {"SC", "WC"} <= set(full):
                effect(
                    "behavior_delta",
                    full.SC - full.WC,
                    "behavior.full_word",
                    contrast="SC-WC.full_word",
                )
        if "SCfar" in wide and "WCfar" in wide:
            effect(
                "behavior_delta",
                base("SCfar") - base("WCfar"),
                "behavior.far",
                contrast="SCfar-WCfar",
            )
        if "SA" in wide and "WA" in wide:
            effect(
                "aligned", base("SA") - base("WA"), "aligned.baseline", contrast="SA-WA"
            )
        patch = read(
            "patch",
            ["item_id", "target", "source", "site", "layers", "LD"],
            ["logp_Aalt", "logp_A"],
        )
        patch_effects = {}
        for (target, source, site, layers), g in patch.groupby(
            ["target", "source", "site", "layers"]
        ):
            g = g.set_index("item_id", verify_integrity=True)
            e = base(target) - g.LD
            labels = {
                "target": target,
                "source": source,
                "site": site,
                "layers": layers,
            }
            key = (target, source, site, layers)
            pred = key == ("SC", "WC", "pred", "all")
            profile = re.sub(r"\d+", "#", str(layers))
            family = "H2.pred" if pred else f"patch.{target}.{source}.{site}.{profile}"
            row = effect(
                "patch_effects",
                e,
                family,
                endpoint="H2.pred" if pred else None,
                **labels,
            )
            patch_effects[key] = e
            if source in ("WC", "WA"):
                den = (base(target) - base(source)).reindex(e.index)
                r = bootstrap_ratio_ci(e, den, n_boot)
                paired = pd.concat([e.rename("num"), den.rename("den")], axis=1)
                paired = paired.replace([np.inf, -np.inf], np.nan).dropna()
                # Family totals preserve item weighting when family sizes differ.
                totals = paired.groupby(relations.reindex(paired.index)).sum()
                cluster_ratio = (
                    bootstrap_ratio_ci(totals.num, totals.den, n_boot)
                    if len(totals) >= 2
                    else {"lo": NAN, "hi": NAN}
                )
                row.update(
                    recovered_fraction=r["ratio"],
                    ratio_lo=r["lo"],
                    ratio_hi=r["hi"],
                    ratio_n=len(paired),
                    ratio_cluster_lo=cluster_ratio["lo"],
                    ratio_cluster_hi=cluster_ratio["hi"],
                )
                if target == "SA" and source == "WA":
                    tables["aligned"].append(row)
            if (
                source == "RC"
                and target == "SC"
                and {"logp_Aalt", "logp_A"} <= set(behavior) & set(g)
            ):
                sc = behavior[behavior.cond == "SC"].set_index("item_id")
                shift = (g.logp_Aalt - g.logp_A) - (sc.logp_Aalt - sc.logp_A)
                effect("redirect", shift, f"redirect.{site}.{profile}", **labels)
        ep = patch_effects.get(("SC", "WC", "pred", "all"), empty)
        er = patch_effects.get(("SC", "WC", "rand", "all"), empty)
        effect(
            "locality",
            ep - er,
            "H2.locality",
            endpoint="H2.locality",
            contrast="pred-rand",
        )

        abl = read(
            "ablation",
            ["item_id", "target", "kind", "site", "l0", "LD"],
            ["mode", "direction"],
        )
        ablation_contrast = empty
        directions = abl[abl.kind == "dir"]
        if {"mode", "direction"} <= set(directions):
            for (target, site, l0, mode), g in directions.groupby(
                ["target", "site", "l0", "mode"]
            ):
                d = g.pivot(index="item_id", columns="direction", values="LD")
                for ctrl in ("C", "gauss", "B"):
                    if ctrl not in d or "A" not in d:
                        continue
                    endpoint = (
                        f"H3.{ctrl}"
                        if (target, site, l0, mode) == ("SC", "pred", 0, "zero")
                        and ctrl != "B"
                        else None
                    )
                    row = effect(
                        "ablation_contrasts",
                        d[ctrl] - d.A,
                        f"abl.{target}.{site}.{mode}.{ctrl}",
                        endpoint=endpoint,
                        target=target,
                        site=site,
                        l0=l0,
                        mode=mode,
                        contrast=f"A-{ctrl}",
                    )
                    if endpoint == "H3.C":
                        ablation_contrast = d.C - d.A
                    if endpoint:
                        # A separately pre-specified primary family coexists with the start profile.
                        primary[tag][endpoint] = dict(row, family=endpoint)
        for (target, l0), g in abl[abl.kind == "freeze"].groupby(["target", "l0"]):
            d = g.pivot(index="item_id", columns="site", values="LD")
            if {"rand", "pred"} <= set(d):
                effect(
                    "freeze",
                    d["rand"] - d["pred"],
                    f"freeze.{target}",
                    target=target,
                    l0=l0,
                    contrast="pred-rand",
                )

        meta = directory / "meta.json"
        n_layers = (
            json.loads(meta.read_text()).get("n_layers") if meta.exists() else None
        )
        if isinstance(n_layers, int) and n_layers >= 4:
            wanted = {
                k[3]: e
                for k, e in patch_effects.items()
                if k[:3] == ("SC", "WC", "pred")
            }
            rows = {
                r["layers"]: r
                for r in tables["patch_effects"]
                if r["model"] == tag
                and (r["target"], r["source"], r["site"]) == ("SC", "WC", "pred")
            }
            _layer_analysis(
                tag,
                n_layers,
                wanted,
                rows,
                ablation_contrast,
                relations,
                n_boot,
                tables,
                notes[tag],
            )
        else:
            notes[tag].append(
                "Layer summaries unavailable: missing or invalid meta.json n_layers"
            )
        med = read(
            "mediation",
            [
                "item_id",
                "rel",
                "target",
                "ablate_dir",
                "ablate_l0",
                "patch_site",
                "patch_layers",
                "patch_layers_spec",
                "LD",
            ],
        )
        mediation[tag] = _mediation(med, tag, n_boot, tables, notes[tag])

        strength = {}
        for item in items:
            local = item.get("local", {})
            try:
                strength[str(item["item_id"])] = float(local["SC"]["logp_A"]) - float(
                    local["WC"]["logp_A"]
                )
            except (KeyError, TypeError, ValueError):
                continue
        if len(strength) < len(items):
            notes[tag].append("Missing local SC/WC strength for some items")
        for name, y in [("behavior", delta), ("patch", ep)]:
            frame = pd.concat(
                [
                    pd.Series(strength, dtype=float).rename("strength"),
                    y.rename("effect"),
                ],
                axis=1,
            )
            frame = frame.replace([np.inf, -np.inf], np.nan).dropna()
            frame["rel"] = relations.reindex(frame.index)
            family = "H4." + name
            row = dict(
                model=tag, outcome=name, family=family, **_correlation(frame, n_boot)
            )
            records.append(row)
            tables["h4_correlations"].append(row)
            primary[tag][family] = row

    families = defaultdict(list)
    for row in records:
        families[row["family"]].append(row)

    def correct(rows):
        # Reserve a slot for each missing model at each tested grid coordinate.
        # Grid coordinates are given by the result rows, including unavailable cells.
        coordinates = ("layers", "l0", "mode", "contrast", "outcome")
        cells = len({tuple(r.get(k) for k in coordinates) for r in rows})
        slots = cells * max(len(MODELS), len(alltags))
        for raw, key in [
            ("p_raw", "p_holm"),
            ("wilcoxon_p", "wilcoxon_p_holm"),
            ("sign_p", "sign_p_holm"),
        ]:
            if not any(raw in r for r in rows):
                continue
            adjusted = holm(
                [r.get(raw, NAN) for r in rows] + [1.0] * max(0, slots - len(rows))
            )
            for r, p in zip(rows, adjusted):
                r[key] = p

    for rows in families.values():
        correct(rows)
    required = {
        "H1": ["H1"],
        "H2": ["H2.pred", "H2.locality"],
        "H3": ["H3.C", "H3.gauss"],
        "H4": ["H4.behavior", "H4.patch"],
    }
    for name in required["H3"]:
        correct([primary[t][name] for t in alltags if name in primary[t]])
    report = {
        "n_boot": n_boot,
        "seed": 0,
        "models": {},
        "secondary": {"mediation": mediation},
    }
    for tag in alltags:
        tests = {}
        for h, names in required.items():
            endpoints = {key: primary[tag].get(key, {}) for key in names}
            votes = []
            for key, r in endpoints.items():
                if not r or not np.isfinite(r.get("p_raw", NAN)):
                    notes[tag].append(f"{key}: unavailable or degenerate")
                votes.append(
                    1
                    if r.get("p_holm", 1) < 0.05 and r.get("lo", NAN) > 0
                    else -1
                    if r.get("p_holm", 1) < 0.05 and r.get("hi", NAN) < 0
                    else 0
                )
            decision = (
                "supported"
                if all(v == 1 for v in votes)
                else "not supported"
                if -1 in votes
                else "inconclusive"
            )
            tests[h] = {"decision": decision, "endpoints": endpoints}
        report["models"][tag] = {
            "hypotheses": tests,
            "notes": notes[tag],
        }
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        pd.DataFrame(rows).to_csv(out / (name + ".csv"), index=False)
    # Regenerate empty tables on rerun, so removed optional inputs cannot leave stale results.
    for name in (
        "behavior",
        "behavior_delta",
        "patch_effects",
        "ablation_contrasts",
        "freeze",
        "redirect",
        "aligned",
        "h4_correlations",
        "locality",
        "layer_decomposition",
        "ablation_patch_coupling",
        "mediation",
    ):
        if not tables[name]:
            pd.DataFrame(columns=["model", "n"]).to_csv(
                out / (name + ".csv"), index=False
            )
    (out / "hypothesis_tests.json").write_text(
        json.dumps(_finite_json(report), indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    summarize(args.results, args.out)
