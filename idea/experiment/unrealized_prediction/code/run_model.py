"""Full pipeline for one model: build stimuli, run all suites, write SPEC §5 result files.

usage: python run_model.py --model llama31-8b-inst --n_items 300 --out results/llama31-8b-inst [--no_kvhead ...]
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from upred.model_io import load_model, MODEL_PATHS, code_hash  # noqa: E402
from upred.runner import Runner  # noqa: E402
from upred.stimuli import build_items, select_items, item_to_json, TH  # noqa: E402
from upred.experiment import GroupRunner, DEFAULT_SUITE  # noqa: E402

TOL = 0.15  # |ΔLD| tolerance for bf16 batch-composition noise


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--n_items", type=int, default=300)
    ap.add_argument("--group", type=int, default=12)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_tokens", type=int, default=24000)
    ap.add_argument("--time_budget_min", type=float, default=1e9, help="stop adding groups after this")
    for k in ("kvhead", "rc", "sa", "ablation", "freeze", "attn", "far", "lens", "reverse"):
        ap.add_argument(f"--no_{k}", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    suite = dict(DEFAULT_SUITE)
    for k in ("kvhead", "rc", "sa", "ablation", "freeze", "attn", "far", "lens", "reverse"):
        if getattr(args, f"no_{k}"):
            suite[k] = False
    torch.manual_seed(args.seed)
    timings = {}
    t0 = time.time()
    model, tok = load_model(args.model)
    timings["load_s"] = time.time() - t0
    R = Runner(model)
    print(f"[{args.model}] loaded in {timings['load_s']:.1f}s  L={R.L} nH={R.nH} nKV={R.nKV} d={R.d}", flush=True)

    t1 = time.time()
    items_all, funnel = build_items(R, tok, seed=args.seed)
    timings["build_s"] = time.time() - t1
    print(f"built {len(items_all)} items in {timings['build_s']:.1f}s", flush=True)
    for r, f in funnel.items():
        print("  ", r, f, flush=True)
    items = select_items(items_all, args.n_items, seed=args.seed)
    print(f"selected {len(items)} items", flush=True)

    GR = GroupRunner(R, tok, suite)
    beh, patch, abl, lens, attn = [], [], [], [], []
    hf_dev = []
    n_rows = 0
    t2 = time.time()
    done_items = []
    for g0 in range(0, len(items), args.group):
        if (time.time() - t0) / 60 > args.time_budget_min:
            print(f"time budget reached after {len(done_items)} items", flush=True)
            break
        grp = items[g0: g0 + args.group]
        tg = time.time()
        beh += GR.baseline(grp)
        if suite["lens"]:
            lens += GR.logit_lens(grp)
        if suite["attn"]:
            attn += GR.attention(grp)
        p_, a_, nr = GR.interventions(grp, max_tokens=args.max_tokens)
        patch += p_
        abl += a_
        n_rows += nr
        if g0 == 0:
            hf_dev = hf_check(model, tok, grp, beh, R)
        GR.free()
        done_items += grp
        el = time.time() - t2
        print(f"  group {g0 // args.group}: {len(grp)} items, {nr} rows, {time.time() - tg:.1f}s "
              f"(cum {el / 60:.1f} min, {el / len(done_items):.2f} s/item)", flush=True)
    timings["experiment_s"] = time.time() - t2
    items = done_items

    with open(os.path.join(args.out, "items.jsonl"), "w") as f:
        for it in items:
            f.write(json.dumps(item_to_json(it, tok)) + "\n")
    dfb = pd.DataFrame(beh)
    dfp = pd.DataFrame(patch)
    dfa = pd.DataFrame(abl)
    dfb.to_csv(os.path.join(args.out, "behavior.csv"), index=False)
    dfp.to_csv(os.path.join(args.out, "patch.csv"), index=False)
    dfa.to_csv(os.path.join(args.out, "ablation.csv"), index=False)
    pd.DataFrame(lens).to_csv(os.path.join(args.out, "logit_lens.csv"), index=False)
    pd.DataFrame(attn).to_csv(os.path.join(args.out, "attn.csv"), index=False)

    san = sanity(dfb, dfp, pd.DataFrame(lens), items, hf_dev, R.L)
    san.to_csv(os.path.join(args.out, "sanity.csv"), index=False)
    print(san.to_string(), flush=True)
    timings["total_s"] = time.time() - t0
    cfg = model.config
    meta = dict(
        model_tag=args.model, model_path=MODEL_PATHS[args.model], n_layers=R.L, n_heads=R.nH, n_kv_heads=R.nKV,
        d_model=R.d, head_dim=R.hd, dtype="bfloat16", attn_impl="sdpa", vocab=cfg.vocab_size,
        code_hash=code_hash(os.path.dirname(os.path.abspath(__file__))), timings=timings,
        n_items_built=len(items_all), n_items_run=len(items), n_rows_interventions=n_rows,
        funnel=funnel, thresholds=TH, seeds=dict(seed=args.seed), suite=suite, group=args.group,
        torch=torch.__version__, gpu=torch.cuda.get_device_name(0),
        add_bos=bool(tok("x")["input_ids"][0] == tok.bos_token_id) if tok.bos_token_id is not None else False,
    )
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps(timings), flush=True)


@torch.no_grad()
def hf_check(model, tok, grp, beh, R):
    """(a) plain HF forward, one unpadded sequence at a time, vs the runner on the same single row:
    must agree exactly (implementation check). (b) runner single row vs the batched baseline:
    bf16 batch-shape noise floor (informational)."""
    W32 = model.lm_head.weight.float()
    bmap = {(d["item_id"], d["cond"]): d for d in beh}
    dev_impl, dev_batch = [], []
    for it in grp:
        for cond in ("SC", "WC"):
            ids = it["toks"][cond]["ids"]
            f = len(ids) - 1
            hs = model.model(input_ids=torch.tensor([ids]).cuda()).last_hidden_state[0, f]
            lp = torch.log_softmax(hs.float() @ W32.T, -1)
            ld_hf = (lp[it["ids"]["A"]] - lp[it["ids"]["B"]]).item()
            r = R.run([dict(start=0, T=len(ids), ids=ids, reads=[(f, [it["ids"]["A"], it["ids"]["B"]])])])[0][0][0]
            ld_r = float(r[2][0] - r[2][1])
            dev_impl.append(ld_hf - ld_r)
            dev_batch.append(ld_r - bmap[(it["item_id"], cond)]["LD"])
    return dev_impl, dev_batch


def sanity(dfb, dfp, dfl, items, hf_dev, L):
    rows = []

    def add(name, dev, tol=TOL):
        dev = np.abs(np.asarray(dev, dtype=float))
        dev = dev[~np.isnan(dev)]
        if len(dev) == 0:
            return
        rows.append(dict(check=name, n=len(dev), max_abs_dev=float(dev.max()), mean_abs_dev=float(dev.mean()),
                         tol=tol, passed=bool(dev.max() <= tol)))

    base = dfb.set_index(["item_id", "cond"])["LD"]
    ld_sc = dfp["item_id"].map(lambda x: base.get((x, "SC"), np.nan))
    ld_wc = dfp["item_id"].map(lambda x: base.get((x, "WC"), np.nan))
    ident = dfp[(dfp.source == "SC") & (dfp.target == "SC")]
    for (site, layers), d in ident.groupby(["site", "layers"]):
        add(f"identity_{site}_{layers}", d["LD"] - ld_sc[d.index])
    comp = dfp[(dfp.source == "WC") & (dfp.site == "allpos") & (dfp.layers == "all") & (dfp.target == "SC")]
    add("completeness_allpos_all_vs_WC", comp["LD"] - ld_wc[comp.index])
    comp = dfp[(dfp.source == "WC") & (dfp.site == "subj") & (dfp.layers == "all") & (dfp.target == "SC")]
    add("subj_all_equals_WC", comp["LD"] - ld_wc[comp.index])
    comp = dfp[(dfp.source == "SC") & (dfp.site == "allpos") & (dfp.layers == "all") & (dfp.target == "WC")]
    add("completeness_rev_allpos_all_vs_SC", comp["LD"] - ld_sc[comp.index])
    add("runner_vs_hf_unpadded_single_SC_WC", hf_dev[0], tol=1e-3)
    add("INFO_batch_shape_noise_single_vs_batched", hf_dev[1], tol=float("inf"))
    add("fw_rows_firsttok_consistency", dfb["chk_dev_Brow"])
    # stage-1 prefix logp_A at i vs full-prompt last-layer lens at i (position alignment)
    if len(dfl):
        last = dfl[(dfl.cond == "SC") & (dfl.layer == L - 1)].set_index("item_id")["logp_A"]
        dv = [it["local"]["SC"]["logp_A"] - last.get(it["item_id"], np.nan) for it in items]
        add("local_i_prefix_vs_full", dv)
        lastw = dfl[(dfl.cond == "WC") & (dfl.layer == L - 1)].set_index("item_id")["logp_A"]
        dv = [it["local"]["WC"]["logp_A"] - lastw.get(it["item_id"], np.nan) for it in items]
        add("local_i_prefix_vs_full_WC", dv)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    main()
