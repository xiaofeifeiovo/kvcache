import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from analysis.stats import (
    bootstrap_mean_ci,
    bootstrap_ratio_ci,
    cluster_bootstrap_mean_ci,
    holm,
    paired_test,
    summarize,
)


def test_coverage():
    rng = np.random.default_rng(1923)
    intervals = [
        bootstrap_mean_ci(rng.normal(size=80), n_boot=700, seed=k) for k in range(220)
    ]
    coverage = np.mean([c["lo"] <= 0 <= c["hi"] for c in intervals])
    assert 0.90 <= coverage <= 0.99


def test_ratio_joint_and_weak_denominator():
    den = [1, 2, 7, 0, np.nan]
    r = bootstrap_ratio_ci([2, 4, 14, 0, 100], den)
    assert r == {"ratio": 2.0, "lo": 2.0, "hi": 2.0}
    r = bootstrap_ratio_ci([2, 1, 0, 9], [-2, -1, 1, 3])
    assert r["ratio"] == 12 and np.isnan(r["lo"]) and np.isnan(r["hi"])
    assert np.isnan(bootstrap_ratio_ci([2], [0])["ratio"])
    assert bootstrap_ratio_ci([2, 1], [1, 10])["ratio"] == 3 / 11


def test_cluster_is_item_weighted():
    g = np.repeat(["a", "b", "c", "d"], [12, 20, 40, 50])
    x = np.repeat([0.0, 1.0, 2.0, 3.0], [12, 20, 40, 50])
    a = cluster_bootstrap_mean_ci(x, g)
    b = bootstrap_mean_ci(x)
    assert a["mean"] == x.mean()
    assert a["hi"] - a["lo"] > 2 * (b["hi"] - b["lo"])
    assert np.isnan(cluster_bootstrap_mean_ci([0, 1], ["a", "a"])["lo"])


def test_holm_nan_pairs():
    assert holm([0.04, 0.001, 0.03]) == [0.06, 0.003, 0.06]
    assert np.allclose(holm([0.02, np.nan, 0.01]), [0.04, np.nan, 0.03], equal_nan=True)
    assert paired_test([np.nan, np.inf, -1, 3])["n"] == 2
    assert paired_test([0, 0])["sign_p"] == 1
    assert np.isnan(paired_test([np.nan])["mean"])
    with pytest.raises(ValueError):
        bootstrap_ratio_ci([2], [1, 2])


def make_fake(root):
    tag = "llama31-8b-inst"
    d = root / tag
    d.mkdir(parents=True)
    frames = {k: [] for k in ("behavior", "patch", "ablation")}
    items = []
    for j in range(16):
        x = 1 + j / 16
        rel = "r" + str(j % 6)
        common = {"item_id": f"i{j}", "rel": rel}
        items.append(
            dict(**common, local={"SC": {"logp_A": -3 + x}, "WC": {"logp_A": -3}})
        )
        for cond, z in [("SC", x), ("WC", 0), ("SA", 2 * x), ("WA", x)]:
            frames["behavior"].append(
                dict(**common, cond=cond, LD=z, logp_A=z, logp_Aalt=-z)
            )
        for target, src, site, m in [
            ("SC", "WC", "pred", 0.2),
            ("SC", "WC", "rand", 0.9),
            ("SA", "WA", "pred", 1.4),
            ("SC", "RC", "pred", -0.2),
        ]:
            frames["patch"].append(
                dict(
                    **common,
                    target=target,
                    source=src,
                    site=site,
                    layers="all",
                    LD=m * x,
                    logp_A=m * x,
                    logp_Aalt=-m * x,
                )
            )
        for direction, m in [("A", 0.1), ("C", 0.6), ("B", 0.8), ("gauss", 0.55)]:
            frames["ablation"].append(
                dict(
                    **common,
                    target="SC",
                    kind="dir",
                    site="pred",
                    direction=direction,
                    mode="zero",
                    l0=0,
                    LD=m * x,
                )
            )
        for site, m in [("pred", 0.2), ("rand", 0.75)]:
            frames["ablation"].append(
                dict(**common, target="SC", kind="freeze", site=site, l0=0, LD=m * x)
            )
    for name, rows in frames.items():
        pd.DataFrame(rows).to_csv(d / (name + ".csv"), index=False)
    (d / "items.jsonl").write_text("".join(json.dumps(i) + "\n" for i in items))
    return tag


def test_cli(tmp_path):
    root = tmp_path / "results"
    tag = make_fake(root)
    out = root / "summary"
    code = Path(__file__).resolve().parents[2]
    subprocess.run(
        [
            sys.executable,
            "-m",
            "analysis.stats",
            "--results",
            str(root),
            "--out",
            str(out),
        ],
        cwd=code,
        env={**os.environ, "PYTHONPATH": str(code)},
        check=True,
    )
    report = json.loads((out / "hypothesis_tests.json").read_text())["models"][tag][
        "hypotheses"
    ]
    assert all(h["decision"] == "supported" for h in report.values())
    patch = pd.read_csv(out / "patch_effects.csv").query(
        "target=='SC' and source=='WC' and site=='pred'"
    )
    assert patch.recovered_fraction.iloc[0] == pytest.approx(0.8)
    for table in (
        "behavior",
        "behavior_delta",
        "ablation_contrasts",
        "aligned",
        "redirect",
        "freeze",
        "locality",
        "h4_correlations",
    ):
        assert not pd.read_csv(out / (table + ".csv")).empty


def test_missing_data(tmp_path):
    d = tmp_path / "qwen25-7b-inst"
    d.mkdir()
    (d / "behavior.csv").write_text("item_id,cond,LD\n001,SC,1\n001,WC,\n")
    (d / "ablation.csv").write_text("item_id,target\n")
    summarize(tmp_path, tmp_path / "summary", 100)
    info = json.loads((tmp_path / "summary" / "hypothesis_tests.json").read_text())[
        "models"
    ][d.name]
    assert all(h["decision"] == "inconclusive" for h in info["hypotheses"].values())
    assert any(
        "Missing patch.csv" in msg or "empty patch.csv" in msg for msg in info["notes"]
    )
    assert any("Skipped ablation" in msg for msg in info["notes"])


def test_decision_and_multiplicity(tmp_path):
    tag = make_fake(tmp_path)
    path = tmp_path / tag / "behavior.csv"
    behavior = pd.read_csv(path)
    behavior["LD"] *= -1
    behavior.to_csv(path, index=False)
    patch_path = tmp_path / tag / "patch.csv"
    patch = pd.read_csv(patch_path)
    layer = patch.query("source=='WC' and site=='pred'").copy()
    layer["layers"] = "L0"
    layer["LD"] = behavior.query("cond=='SC'").LD.to_numpy() - np.linspace(
        -1.25, 2, len(layer)
    )
    pd.concat([patch, layer, layer.assign(layers="L1")]).to_csv(patch_path, index=False)
    out = tmp_path / "summary"
    summarize(tmp_path, out, 500)
    tests = json.loads((out / "hypothesis_tests.json").read_text())["models"][tag][
        "hypotheses"
    ]
    assert tests["H1"]["decision"] == "not supported"
    assert tests["H4"]["decision"] == "not supported"
    stats = pd.read_csv(out / "patch_effects.csv").query("layers == 'L0'").iloc[0]
    assert stats.p_holm == pytest.approx(min(1, 6 * stats.p_raw))


def test_secondary_layers_and_coupling(tmp_path):
    tag = make_fake(tmp_path)
    directory = tmp_path / tag
    (directory / "meta.json").write_text('{"n_layers": 32}')
    path = directory / "patch.csv"
    patch = pd.read_csv(path)
    template = patch.query("target=='SC' and source=='WC' and site=='pred'")
    x = 1 + np.arange(len(template)) / 16
    extra = [
        template.assign(layers=w, LD=x - e)
        for w, e in [
            ("from28", 0.5 * x),
            ("to16", -0.5 * x),
            ("from16", 0.6 * x),
            ("from18", 0.7 * x),
        ]
    ]
    pd.concat([patch, *extra]).to_csv(path, index=False)
    out = tmp_path / "summary"
    summarize(tmp_path, out, 250)
    layers = pd.read_csv(out / "layer_decomposition.csv").set_index("layers")
    assert layers.loc["all-(to16+from18)", "estimate"] == pytest.approx(0.6 * x.mean())
    assert layers.loc["from28", "estimate"] == pytest.approx(0.5 * x.mean())
    for column in (
        "recovered_fraction",
        "ratio_lo",
        "ratio_hi",
        "ratio_cluster_lo",
        "ratio_cluster_hi",
    ):
        assert layers.loc["from28", column] == pytest.approx(0.5)
    coupling = pd.read_csv(out / "ablation_patch_coupling.csv").set_index(
        ["layers", "metric"]
    )
    for window, sign in [("from28", 1), ("to16", -1)]:
        for metric in ("pearson", "spearman"):
            for column in ("estimate", "lo", "hi", "cluster_lo", "cluster_hi"):
                assert coupling.loc[(window, metric), column] == pytest.approx(sign)
    diff = coupling.loc[("from28", "mean_difference")]
    assert diff.estimate == pytest.approx(0) and diff.equivalent
    # Exact complement outranks the fallback on rerun.
    pd.concat([patch, *extra, template.assign(layers="from17", LD=x - 0.8 * x)]).to_csv(
        path, index=False
    )
    summarize(tmp_path, out, 100)
    layers = pd.read_csv(out / "layer_decomposition.csv").set_index("layers")
    assert layers.loc["all-(to16+from17)", "estimate"] == pytest.approx(0.5 * x.mean())
    report = json.loads((out / "hypothesis_tests.json").read_text())
    assert report["secondary"]["mediation"][tag]["decision"] == "inconclusive"
    assert any("mediation.csv" in msg for msg in report["models"][tag]["notes"])
    assert pd.read_csv(out / "mediation.csv").empty


@pytest.mark.parametrize(
    "late,mid,weak,decision",
    [
        (1, 0, False, "supported"),
        (0, 0, False, "criterion not met"),
        (1, 0.25, False, "supported"),
        (1, 1, False, "criterion not met"),
        (1, 0, True, "inconclusive"),
    ],
)
def test_secondary_mediation(tmp_path, late, mid, weak, decision):
    tag = make_fake(tmp_path)
    rows = []
    for j in range(16):
        for d in ("none", "A", "C"):
            baseline = 5 - int(d == "A")
            for w, m in [("none", 0), ("late", late), ("mid", mid), ("all", 0.5)]:
                unablated = 0 if w == "none" else 1 + j / 16
                if weak and w == "late":
                    unablated = (-1) ** j
                effect = unablated * (1 - m if d == "A" else 1)
                rows.append(
                    {
                        "item_id": f"i{j}",
                        "rel": f"r{j % 6}",
                        "target": "SC",
                        "ablate_dir": d,
                        "ablate_l0": 0,
                        "patch_site": "pred",
                        "patch_layers": w,
                        "patch_layers_spec": {
                            "late": "from28",
                            "mid": "to16",
                            "all": "all",
                            "none": "none",
                        }[w],
                        "LD": baseline - effect,
                    }
                )
    pd.DataFrame(rows).sample(frac=1, random_state=4).to_csv(
        tmp_path / tag / "mediation.csv", index=False
    )
    out = tmp_path / "summary"
    summarize(tmp_path, out, 400)
    med = pd.read_csv(out / "mediation.csv").set_index(["window", "metric"])
    report = json.loads((out / "hypothesis_tests.json").read_text())
    assert report["secondary"]["mediation"][tag]["decision"] == decision
    assert med.loc[("mid", "M_C"), "estimate"] == pytest.approx(0)
    if weak:
        assert (
            med.loc[("late", "M"), ["estimate", "lo", "hi", "cluster_lo", "cluster_hi"]]
            .isna()
            .all()
        )
    else:
        for column in ("estimate", "lo", "hi", "cluster_lo", "cluster_hi"):
            assert med.loc[("late", "M_minus_M_C"), column] == pytest.approx(late)
            assert med.loc[
                ("late-minus-mid", "contrast_difference"), column
            ] == pytest.approx(late - mid)
        assert med.loc[("late", "I"), "estimate"] == pytest.approx(
            -late * (1 + 7.5 / 16)
        )


def test_mediation_paired_ratios_unequal_families():
    from collections import defaultdict

    from analysis.stats import _mediation

    # Family "a" has three small-denominator items, family "b" has one large item.
    # Only b is fully mediated, so mean-of-ratios would give 1/4.
    rows = []
    for j, den in enumerate([1, 1, 1, 9]):
        for d in ("none", "A", "C"):
            for w in ("none", "late", "mid"):
                scale = {"none": 0, "mid": 1, "late": 2}[w]
                e = 0 if j == 3 and d == "A" else den * scale
                rows.append(
                    {
                        "item_id": str(j),
                        "rel": "b" if j == 3 else "a",
                        "target": "SC",
                        "ablate_dir": d,
                        "ablate_l0": 0,
                        "patch_layers": w,
                        "patch_layers_spec": w,
                        "patch_site": "pred",
                        "LD": -e,
                    }
                )
    tables = defaultdict(list)
    _mediation(pd.DataFrame(rows), "model", 1000, tables, [])
    indexed = pd.DataFrame(tables["mediation"]).set_index(["window", "metric"])
    assert indexed.loc[("late", "M"), "estimate"] == 0.75
    assert indexed.loc[("late", "M"), "cluster_lo"] == 0
    assert indexed.loc[("late", "M"), "cluster_hi"] == 1
    # Identical sample-specific contrasts in both windows cancel on every paired draw.
    assert (
        indexed.loc[
            ("late-minus-mid", "contrast_difference"),
            ["estimate", "lo", "hi", "cluster_lo", "cluster_hi"],
        ]
        == 0
    ).all()
