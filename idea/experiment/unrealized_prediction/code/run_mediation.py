"""Mediation follow-up: direction ablation at i x WC->SC K/V patch at i, full factorial, target SC.

For every retained item (read back from results/<tag>/items.jsonl, same order and same 12-item groups as the
main run, so the baseline batch and its residual / K/V caches are recomputed in exactly the same batch shape):
  ablate_dir   in {none, A, C}            zero mode, l0 = 0, position i (existing operator + direction function)
  patch_layers in {none, late, mid, all}  late = from{L-4}, mid = to{L/2}, all = 0..L-1; WC->SC K/V at site pred
=> 12 rows per item. All 12 rows of a group start at layer 0 and run in one batch (one batching regime for the whole
factorial). Order inside a layer when both are active: the ablation hook rewrites the residual entering decoder
layer j at i, then the layer runs and the k_proj / v_proj forward hooks overwrite the K/V at i (patched layers only)
with the WC run's recorded values.

usage: python run_mediation.py --model llama31-8b-inst --results ../results
writes results/<tag>/mediation.csv, mediation_meta.json and appends mediation_* rows to sanity.csv.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from upred.model_io import load_model, code_hash  # noqa: E402
from upred.runner import Runner  # noqa: E402
from upred.experiment import GroupRunner, DEFAULT_SUITE  # noqa: E402
from upred.directions import prediction_direction  # noqa: E402

TOL = 1e-3


def load_items(path):
    items = []
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            it = {k: d[k] for k in ("item_id", "rel", "A", "B", "A_alt", "C", "pos", "pos_A")}
            it["ids"] = d["first_tok_ids"]
            it["toks"] = {c: dict(ids=ids, final=len(ids) - 1) for c, ids in d["tok_ids"].items()}
            items.append(it)
    return items


def layer_specs(L):
    late, mid = L - 4, L // 2
    return dict(none=("none", []), late=(f"from{late}", list(range(late, L))),
                mid=(f"to{mid}", list(range(0, mid + 1))), all=("all", list(range(L))))


def mediation_rows(GR, items):
    R = GR.R
    specs = layer_specs(R.L)
    rows, meta = [], []
    for g, it in enumerate(items):
        p = it["pos"]
        fA, fB = it["ids"]["A"], it["ids"]["B"]
        fAalt = it["ids"]["Aalt"] if it["ids"]["Aalt"] is not None else fA
        rd = [(p["final"], [fA, fB, fAalt])]
        T = p["final"] + 1
        hSC, src = GR.h_idx[(g, "SC")], GR.kv_idx[(g, "WC")]
        dirs = dict(none=None, A=prediction_direction(R.model, fA), C=prediction_direction(R.model, it["ids"]["C"]))
        for dname, u in dirs.items():
            for pname, (pspec, layers) in specs.items():
                row = dict(start=0, T=T, h0=hSC, reads=rd)
                if u is not None:
                    row["abl"] = (0, p["i"], u, False, -1)
                if layers:
                    row["patch"] = [(layers, [p["i"]], -1, src)]
                rows.append(row)
                meta.append(dict(item=g, ablate_dir=dname, patch_layers=pname, patch_layers_spec=pspec))
    return rows, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--results", default="../results")
    ap.add_argument("--group", type=int, default=12)
    ap.add_argument("--max_tokens", type=int, default=24000)
    args = ap.parse_args()
    out = os.path.join(args.results, args.model)
    t0 = time.time()
    torch.manual_seed(0)
    model, tok = load_model(args.model)
    R = Runner(model)
    t_load = time.time() - t0
    items = load_items(os.path.join(out, "items.jsonl"))
    print(f"[{args.model}] loaded {t_load:.1f}s L={R.L}; {len(items)} items", flush=True)
    GR = GroupRunner(R, tok, dict(DEFAULT_SUITE))
    med, beh = [], []
    t1 = time.time()
    n_rows = 0
    for g0 in range(0, len(items), args.group):
        grp = items[g0: g0 + args.group]
        beh += [b for b in GR.baseline(grp) if b["cond"] == "SC"]
        rows, meta = mediation_rows(GR, grp)
        res = R.run_many(rows, H=GR.H, SRC=GR.SRC, max_tokens=args.max_tokens)
        n_rows += len(rows)
        for m, rr in zip(meta, res):
            it = grp[m["item"]]
            lpA, lpB = float(rr[0][2][0]), float(rr[0][2][1])
            med.append(dict(item_id=it["item_id"], rel=it["rel"], target="SC", ablate_dir=m["ablate_dir"],
                            ablate_l0=0 if m["ablate_dir"] != "none" else -1,
                            patch_site="pred" if m["patch_layers"] != "none" else "none",
                            patch_layers=m["patch_layers"], patch_layers_spec=m["patch_layers_spec"],
                            logp_A=lpA, logp_B=lpB, LD=lpA - lpB))
        GR.free()
    t_exp = time.time() - t1
    dfm = pd.DataFrame(med)
    dfm.to_csv(os.path.join(out, "mediation.csv"), index=False)
    san = sanity(dfm, pd.DataFrame(beh), out, R.L)
    old = pd.read_csv(os.path.join(out, "sanity.csv"))
    old = old[~old["check"].astype(str).str.startswith("mediation_")]
    pd.concat([old, san], ignore_index=True).to_csv(os.path.join(out, "sanity.csv"), index=False)
    print(san.to_string(), flush=True)
    total = time.time() - t0
    meta = dict(model_tag=args.model, n_items=len(items), n_rows=n_rows, rows_per_item=12, group=args.group,
                start_layer_all_rows=0, layer_specs={k: v[0] for k, v in layer_specs(R.L).items()},
                order="ablation hook on residual entering layer j at i, then k_proj/v_proj outputs at i overwritten "
                      "by WC values in patched layers",
                code_hash=code_hash(os.path.dirname(os.path.abspath(__file__))),
                timings=dict(load_s=t_load, experiment_s=t_exp, total_s=total), gpu=torch.cuda.get_device_name(0))
    with open(os.path.join(out, "mediation_meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps(meta["timings"]), flush=True)


def sanity(dfm, dfb_new, out, L):
    rows = []

    def add(name, dev, tol=TOL):
        dev = np.abs(np.asarray(dev, dtype=float))
        dev = dev[~np.isnan(dev)]
        rows.append(dict(check=name, n=len(dev), max_abs_dev=float(dev.max()) if len(dev) else np.nan,
                         mean_abs_dev=float(dev.mean()) if len(dev) else np.nan, tol=tol,
                         passed=bool(len(dev) and dev.max() <= tol)))

    m = dfm.set_index(["item_id", "ablate_dir", "patch_layers"])["LD"]
    ids = dfm["item_id"].unique()
    beh = pd.read_csv(os.path.join(out, "behavior.csv"))
    bsc = beh[beh.cond == "SC"].set_index("item_id")["LD"]
    add("mediation_baseline_recompute_vs_behavior_SC", dfb_new.set_index("item_id")["LD"].reindex(ids) - bsc.reindex(ids))
    add("mediation_none_none_vs_behavior_SC", m.xs(("none", "none"), level=(1, 2)).reindex(ids) - bsc.reindex(ids))
    pt = pd.read_csv(os.path.join(out, "patch.csv"))
    pt = pt[(pt.target == "SC") & (pt.source == "WC") & (pt.site == "pred")].set_index(["item_id", "layers"])["LD"]
    for pname, (pspec, _) in layer_specs(L).items():
        if pname == "none":
            continue
        ref = pt.xs(pspec, level=1).reindex(ids)
        add(f"mediation_none_{pname}_vs_patch_pred_{pspec}", m.xs(("none", pname), level=(1, 2)).reindex(ids) - ref)
    ab = pd.read_csv(os.path.join(out, "ablation.csv"))
    ab = ab[(ab.kind == "dir") & (ab["mode"] == "zero") & (ab.site == "pred") & (ab.l0 == 0) & (ab.target == "SC")]
    ab = ab.set_index(["item_id", "direction"])["LD"]
    for d in ("A", "C"):
        add(f"mediation_{d}_none_vs_ablation_zero_l0", m.xs((d, "none"), level=(1, 2)).reindex(ids)
            - ab.xs(d, level=1).reindex(ids))
    # informational: with all layers patched, i's K/V are fully overwritten, so the residual ablation at i cannot
    # reach the final position (expected 0 up to batch-shape noise)
    for d in ("A", "C"):
        add(f"mediation_INFO_{d}_all_vs_none_all", m.xs((d, "all"), level=(1, 2)).reindex(ids)
            - m.xs(("none", "all"), level=(1, 2)).reindex(ids))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    main()
