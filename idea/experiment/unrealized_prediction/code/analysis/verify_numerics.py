"""Independent, float32 CPU replay from saved token IDs (no experiment imports)."""

import argparse
import json
import re
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def first(tokenizer, word):
    return tokenizer.encode(" " + word, add_special_tokens=False)[0]


def validate(item, tokenizer):
    p, ids = item["pos"], item["tok_ids"]
    s0, s1, i, f = [p[k] for k in ("s0", "s1", "i", "final")]
    checks = {}
    required = {"SC", "WC", "SA"}
    if not required <= set(ids):
        return {"required_conditions": False}
    words = [item[k] for k in ("A", "B", "A_alt", "C") if item.get(k)]
    checks["distinct_tokens"] = len({first(tokenizer, w) for w in words}) == len(words)
    checks["indices"] = 0 <= s0 < s1 <= i < f == len(ids["SC"]) - 1
    for group in (("SC", "WC", "RC"), ("SA", "WA")):
        src = ids[group[0]]
        for cond in group:
            if cond not in ids:
                if cond in ("WC", "SA"):
                    checks[cond + "_present"] = False
                continue
            other = ids[cond]
            checks[cond + "_length"] = len(other) == len(src)
            checks[cond + "_span"] = other[:s0] == src[:s0] and other[s1:] == src[s1:]
            checks[cond + "_i"] = (
                0 <= i < min(len(src), len(other)) and src[i] == other[i]
            )
    for cond in ("SC", "WC", "RC"):
        if cond in ids:
            prompt = item["prompts"][cond]
            checks[cond + "_absent"] = not re.search(
                r"(?<!\w)" + re.escape(item["A"]) + r"(?!\w)", prompt, re.IGNORECASE
            )
    return checks


def replay(model, tokenizer, item, mean_row, single_layers, lens_style):
    p, tokens = item["pos"], item["tok_ids"]
    i, f = p["i"], p["final"]
    a, b = (first(tokenizer, item[k]) for k in ("A", "B"))
    layers = model.model.layers
    head = model.get_output_embeddings()
    norm = model.model.norm
    u = norm.weight * (head.weight[a] - mean_row)
    if not torch.isfinite(u.norm()) or u.norm() == 0:
        raise ValueError("degenerate readout")
    u = u / u.norm()
    rows = []

    def record(table, metric, value, **keys):
        rows.append(
            dict(
                table=table,
                item_id=str(item["item_id"]),
                metric=metric,
                cpu=float(value),
                **keys,
            )
        )

    def run(cond, source=None, selected=(), site=None, capture=False, ablate=False):
        bank, lens = {}, []
        positions = slice(i, i + 1) if site == "pred" else slice(p["s0"], f + 1)

        def proj_hook(key):
            def hook(_module, _args, out):
                if capture:
                    bank[key] = out.detach().clone()
                if source is not None:
                    out = out.clone()
                    out[:, positions, :] = source[key][:, positions, :]
                    return out

            return hook

        def pre(_module, args):
            h = args[0].clone()
            h[:, i] -= (h[:, i] @ u).unsqueeze(-1) * u
            return (h, *args[1:])

        def output_hook(_module, _args, out):
            h = out if isinstance(out, torch.Tensor) else out[0]
            lens.append(h[0, i].clone())

        with ExitStack() as hooks:
            for l, block in enumerate(layers):
                if capture or l in selected:
                    for name in ("k_proj", "v_proj"):
                        proj = getattr(block.self_attn, name)
                        hooks.callback(
                            proj.register_forward_hook(proj_hook((l, name))).remove
                        )
                if ablate:
                    hooks.callback(block.register_forward_pre_hook(pre).remove)
                if capture:
                    hooks.callback(block.register_forward_hook(output_hook).remove)
            ids = torch.tensor([tokens[cond]], device="cpu")
            logits = model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[
                0, -1
            ]
        if capture:
            if lens_style in ("embedding-plus-blocks", "inputs"):
                lens.insert(0, model.get_input_embeddings()(ids[0, i]))
            if lens_style == "inputs":
                lens.pop()
            q = head(norm(torch.stack(lens))).float().log_softmax(-1)
            for index, val in enumerate(
                q[:, a], start=int(lens_style == "one-based-outputs")
            ):
                record("logit_lens", "logp_A", val, cond=cond, layer=index)
        lp = logits.float().log_softmax(-1)
        return float(lp[a] - lp[b]), logits, bank

    sc, sc_logits, sc_bank = run("SC", capture=True)
    wc, wc_logits, wc_bank = run("WC", capture=True)
    sa, _, _ = run("SA")
    for name, value in [("SC", sc), ("WC", wc), ("SA", sa)]:
        record("behavior", "LD", value, cond=name)
    deviation = {}
    for name, bank, site, grid, expected in [
        ("WC", wc_bank, "pred", ["all", *single_layers], None),
        ("WC", wc_bank, "allpos", ["all"], wc_logits),
        ("SC", sc_bank, "allpos", ["all"], sc_logits),
    ]:
        for layer in grid:
            selected = range(len(layers)) if layer == "all" else [layer]
            label = "all" if layer == "all" else f"L{layer}"
            ld, z, _ = run("SC", bank, selected, site)
            record("patch", "LD", ld, target="SC", source=name, site=site, layers=label)
            if expected is not None:
                key = "identity" if name == "SC" else "completeness"
                deviation[key] = {
                    "max_abs_logit": float((z - expected).abs().max()),
                    "abs_LD": abs(ld - (sc if name == "SC" else wc)),
                }
    ld, _, _ = run("SC", ablate=True)
    record(
        "ablation",
        "LD",
        ld,
        target="SC",
        kind="dir",
        direction="A",
        mode="zero",
        site="pred",
        l0=0,
    )
    return rows, deviation


def metrics(frame):
    v = frame[["cpu", "gpu"]].replace([np.inf, -np.inf], np.nan).dropna()
    diff = (v.cpu - v.gpu).abs()
    corr = (
        v.cpu.corr(v.gpu)
        if len(v) >= 2 and v.cpu.nunique() > 1 and v.gpu.nunique() > 1
        else None
    )
    return {
        "n_expected": len(frame),
        "n_compared": len(v),
        "max_abs_diff": float(diff.max()) if len(v) else None,
        "mean_abs_diff": float(diff.mean()) if len(v) else None,
        "pearson_r": corr,
    }


def compare(rows, directory):
    report, notes = {}, []
    table_data = {}
    for name, group in pd.DataFrame(rows).groupby("table"):
        group = group.dropna(axis=1, how="all").drop(columns="table")
        keys = [k for k in group if k not in ("metric", "cpu")]
        metric = group.metric.iloc[0]
        path = directory / (name + ".csv")
        gpu = (
            pd.read_csv(path, dtype={"item_id": str})
            if path.exists() and path.stat().st_size
            else pd.DataFrame()
        )
        if not set(keys + [metric]) <= set(gpu):
            notes.append(f"{name}: missing file or required comparison columns")
            group["gpu"] = np.nan
        else:
            group = group.merge(
                gpu[keys + [metric]].rename(columns={metric: "gpu"}),
                on=keys,
                how="left",
                validate="one_to_one",
            )
            if group.gpu.isna().any():
                notes.append(
                    f"{name}: {group.gpu.isna().sum()} unavailable reference rows"
                )
        table_data[name] = group
        report[name] = metrics(group)
        for selector, block in group.groupby([k for k in keys if k != "item_id"]):
            report[name + "/" + "/".join(map(str, selector))] = metrics(block)
    beh = table_data["behavior"]
    base = beh[beh.cond == "SC"].set_index("item_id")[["cpu", "gpu"]]
    for name, table in table_data.items():
        data = table.join(base.add_suffix("_sc"), on="item_id").copy()
        if name == "logit_lens":
            sc = table[table.cond == "SC"].set_index(["item_id", "layer"])[
                ["cpu", "gpu"]
            ]
            data = (
                table[table.cond == "WC"]
                .join(sc.add_suffix("_sc"), on=["item_id", "layer"])
                .copy()
            )
        elif name == "behavior":
            data = data[data.cond == "WC"]
        for col in ("cpu", "gpu"):
            data[col] = data[col + "_sc"] - data[col]
        keys = [
            k
            for k in data
            if k not in ["cpu", "gpu", "cpu_sc", "gpu_sc", "metric", "item_id"]
        ]
        for selector, block in data.groupby(keys):
            report["effect/" + name + "/" + "/".join(map(str, selector))] = metrics(
                block
            )
    return report, notes


def main():
    parser = argparse.ArgumentParser()
    for name in ("results", "model_tag", "model_path"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--n_items", type=int, default=20)
    parser.add_argument("--threads", type=int, default=64)
    parser.add_argument(
        "--lens_style",
        choices=(
            "auto",
            "outputs",
            "one-based-outputs",
            "inputs",
            "embedding-plus-blocks",
        ),
        default="auto",
    )
    args = parser.parse_args()
    if not 1 <= args.threads <= 64 or args.n_items < 1:
        parser.error("require positive n_items and 1..64 threads")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    d = Path(args.results) / args.model_tag
    items = [
        json.loads(s) for s in (d / "items.jsonl").read_text().splitlines() if s.strip()
    ][: args.n_items]
    if not items or len({str(t["item_id"]) for t in items}) != len(items):
        raise ValueError("expected distinct, nonempty items")
    tok = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        dtype=torch.float32,
        device_map="cpu",
        attn_implementation="eager",
        local_files_only=True,
    ).eval()
    count = len(model.model.layers)
    single = [0, count // 2, count - 1]
    if (d / "patch.csv").exists():
        layers = pd.read_csv(
            d / "patch.csv",
            usecols=lambda c: c in ("target", "source", "site", "layers"),
        )
        if {"target", "source", "site", "layers"} <= set(layers):
            names = layers.query(
                "target == 'SC' and source == 'WC' and site == 'pred'"
            ).layers.astype(str)
            available = sorted(
                {
                    int(s[1:])
                    for s in names
                    if re.fullmatch(r"L\d+", s) and int(s[1:]) < count
                }
            )
            if len(available) >= 3:
                single = [available[0], available[len(available) // 2], available[-1]]
    lens_style = "outputs" if args.lens_style == "auto" else args.lens_style
    lens_path = d / "logit_lens.csv"
    if args.lens_style == "auto" and lens_path.exists():
        lens_layers = pd.read_csv(lens_path, usecols=lambda c: c == "layer")
        if "layer" in lens_layers and lens_layers.layer.max() == count:
            lens_style = (
                "embedding-plus-blocks"
                if lens_layers.layer.min() == 0
                else "one-based-outputs"
            )
    rows, details = [], {}
    with torch.inference_mode():
        mean = model.get_output_embeddings().weight.mean(0)
        for item in items:
            checks = validate(item, tok)
            info = details[str(item["item_id"])] = {"structural": checks}
            if not all(checks.values()):
                continue
            records, invariants = replay(model, tok, item, mean, single, lens_style)
            rows.extend(records)
            info["numeric"] = invariants
            print(f"Replayed {item['item_id']}", flush=True)
    comparisons, notes = (
        compare(rows, d) if rows else ({}, ["no structurally valid items"])
    )
    tolerance = 1e-4
    passed = all(
        all(v["structural"].values())
        and all(max(err.values()) <= tolerance for err in v["numeric"].values())
        for v in details.values()
    )
    report = {
        "model_tag": args.model_tag,
        "model_path": args.model_path,
        "dtype": "float32",
        "device": "cpu",
        "threads": args.threads,
        "n_items": len(items),
        "single_layers": single,
        "lens_style": lens_style,
        "tolerance": tolerance,
        "invariants_pass": passed,
        "items": details,
        "comparison": comparisons,
        "notes": notes,
    }
    path = d / "verify_numerics.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(path, flush=True)
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
