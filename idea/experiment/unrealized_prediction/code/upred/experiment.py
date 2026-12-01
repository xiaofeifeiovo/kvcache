"""Per-group experiment: baselines + caches, interventions (SPEC §4), logit lens, attention."""
import math
import zlib

import numpy as np
import torch

from .directions import prediction_direction, gaussian_direction
from .model_io import word_ids

BEH_CONDS = ["SC", "WC", "RC", "SA", "WA", "EX", "SCfar", "WCfar"]
H_CONDS = ["SC", "WC", "SA", "RC"]       # residual caches (all layer inputs)
KV_CONDS = ["SC", "WC", "RC", "WA"]      # k_proj/v_proj output caches (patch sources)

DEFAULT_SUITE = dict(
    pred_single=True, ft_step_pr=2,      # pred / rand: single-layer profile + from/to grid step
    subj_single=True, ft_step_other=4,   # subj / allpos from/to grid step
    rc=True, sa=True, kvhead=True, ablation=True, freeze=True, l0_step=4,
    lens=True, attn=True, far=True, reverse=True,
)


def _rotate_half(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


class GroupRunner:
    def __init__(self, runner, tok, suite):
        self.R = runner
        self.tok = tok
        self.suite = suite
        self.L = runner.L

    # ------------------------------------------------------------ baseline
    def baseline(self, items):
        R, L = self.R, self.L
        rows, meta = [], []
        rec_h, rec_kv = [], []
        self.h_idx, self.kv_idx = {}, {}
        for g, it in enumerate(items):
            ida, idb = word_ids(self.tok, it["A"]), word_ids(self.tok, it["B"])
            fAalt = it["ids"]["Aalt"] if it["ids"]["Aalt"] is not None else it["ids"]["A"]
            for cond in BEH_CONDS:
                if cond not in it["toks"]:
                    continue
                if cond in ("SCfar", "WCfar") and not self.suite["far"]:
                    continue
                t = it["toks"][cond]
                fin = t["final"]
                for which, cont in (("A", ida), ("B", idb)):
                    ids = t["ids"] + cont
                    reads = [(fin, [it["ids"]["A"], it["ids"]["B"], fAalt, cont[0]])]
                    reads += [(fin + k, [cont[k]]) for k in range(1, len(cont))]
                    b = len(rows)
                    rows.append(dict(start=0, T=len(ids), ids=ids, reads=reads))
                    meta.append((g, cond, which))
                    if which == "A":
                        if cond in H_CONDS:
                            self.h_idx[(g, cond)] = len(rec_h)
                            rec_h.append(b)
                        if cond in KV_CONDS:
                            self.kv_idx[(g, cond)] = len(rec_kv)
                            rec_kv.append(b)
        reads, Hrec, KVrec = R.run(rows, rec_h=rec_h, rec_kv=rec_kv)
        self.H, self.SRC = Hrec, KVrec
        beh = {}
        for (g, cond, which), rr in zip(meta, reads):
            d = beh.setdefault((g, cond), {})
            first = rr[0]
            fw = float(first[2][3]) + sum(float(x[2][0]) for x in rr[1:])
            d["fw_" + which] = fw
            if which == "A":
                d.update(logp_A=float(first[2][0]), logp_B=float(first[2][1]), logp_Aalt=float(first[2][2]),
                         top1_id=first[0], top1_p=math.exp(first[1]))
            else:
                d["chk_logp_A_Brow"] = float(first[2][0])
        out = []
        for (g, cond), d in beh.items():
            it = items[g]
            LD = d["logp_A"] - d["logp_B"]
            out.append(dict(item_id=it["item_id"], rel=it["rel"], cond=cond, logp_A=d["logp_A"], logp_B=d["logp_B"],
                            logp_Aalt=d["logp_Aalt"] if it["ids"]["Aalt"] is not None else float("nan"),
                            LD=LD, pref_A=int(LD > 0), fw_logp_A=d["fw_A"], fw_logp_B=d["fw_B"],
                            fw_LD=d["fw_A"] - d["fw_B"], top1_id=d["top1_id"],
                            top1_str=self.tok.decode([d["top1_id"]]), top1_p=d["top1_p"],
                            chk_dev_Brow=abs(d["chk_logp_A_Brow"] - d["logp_A"])))
        return out

    # ------------------------------------------------------------ interventions
    def intervention_rows(self, items):
        s, L = self.suite, self.L
        rows, meta = [], []
        all_layers = list(range(L))

        def lay_specs(step, single=True):
            specs = [("all", all_layers, 0)]
            if single:
                specs += [(f"L{l}", [l], l) for l in range(L)]
            specs += [(f"from{l}", list(range(l, L)), l) for l in range(0, L, step) if l > 0]
            specs += [(f"to{l}", list(range(0, l + 1)), 0) for l in range(0, L - 1, step)]
            return specs

        for g, it in enumerate(items):
            p = it["pos"]
            sites = dict(pred=[p["i"]], subj=list(range(p["s0"], p["s1"])), rand=[p["rand"]],
                         allpos=list(range(p["s0"], p["final"] + 1)))
            fA, fB = it["ids"]["A"], it["ids"]["B"]
            fAalt = it["ids"]["Aalt"] if it["ids"]["Aalt"] is not None else fA
            rd = [(p["final"], [fA, fB, fAalt])]
            T = p["final"] + 1
            hSC = self.h_idx[(g, "SC")]
            base = dict(item=g, target="SC")

            def add(row, m):
                rows.append(row)
                meta.append(m)

            # --- KV patch WC -> SC
            src = self.kv_idx[(g, "WC")]
            plan = [("pred", lay_specs(s["ft_step_pr"], s["pred_single"])),
                    ("rand", lay_specs(s["ft_step_pr"], s["pred_single"])),
                    ("subj", lay_specs(s["ft_step_other"], s["subj_single"])),
                    ("allpos", lay_specs(s["ft_step_other"], False))]
            for site, specs in plan:
                for (name, layers, st) in specs:
                    add(dict(start=st, T=T, h0=hSC, reads=rd, patch=[(layers, sites[site], -1, src)]),
                        dict(base, kind="patch", source="WC", site=site, layers=name))
            # --- subject patched from WC while i's K/V stay clamped to SC (all-layer subj alone == WC run)
            for (name, layers, st) in [("all", all_layers, 0)] + [
                    (f"from{l}", list(range(l, L)), l) for l in range(s["ft_step_other"], L, s["ft_step_other"])]:
                add(dict(start=st, T=T, h0=hSC, reads=rd,
                         patch=[(layers, sites["subj"], -1, src), (layers, sites["pred"], -1, self.kv_idx[(g, "SC")])]),
                    dict(base, kind="patch", source="WC", site="subj_keepi", layers=name))
            # --- reverse (sufficiency): SC K/V inserted into the WC run
            if s.get("reverse", True):
                hWCt = self.h_idx[(g, "WC")]
                srcS = self.kv_idx[(g, "SC")]
                bW = dict(item=g, target="WC")
                for site in ("pred", "rand", "allpos"):
                    add(dict(start=0, T=T, h0=hWCt, reads=rd, patch=[(all_layers, sites[site], -1, srcS)]),
                        dict(bW, kind="patch", source="SC", site=site, layers="all"))
                for l in range(L):
                    add(dict(start=l, T=T, h0=hWCt, reads=rd, patch=[([l], sites["pred"], -1, srcS)]),
                        dict(bW, kind="patch", source="SC", site="pred", layers=f"L{l}"))
            # --- identity SC <- SC
            srcI = self.kv_idx[(g, "SC")]
            for site in ("pred", "subj", "rand", "allpos"):
                add(dict(start=0, T=T, h0=hSC, reads=rd, patch=[(all_layers, sites[site], -1, srcI)]),
                    dict(base, kind="patch", source="SC", site=site, layers="all"))
            for mid in (L // 4, L // 2, 3 * L // 4):
                add(dict(start=mid, T=T, h0=hSC, reads=rd, patch=[([mid], sites["pred"], -1, srcI)]),
                    dict(base, kind="patch", source="SC", site="pred", layers=f"L{mid}"))
            # --- redirect RC -> SC
            if s["rc"] and (g, "RC") in self.kv_idx:
                srcR = self.kv_idx[(g, "RC")]
                for site in ("pred", "subj", "rand", "allpos"):
                    add(dict(start=0, T=T, h0=hSC, reads=rd, patch=[(all_layers, sites[site], -1, srcR)]),
                        dict(base, kind="patch", source="RC", site=site, layers="all"))
                for l in range(L):
                    add(dict(start=l, T=T, h0=hSC, reads=rd, patch=[([l], sites["pred"], -1, srcR)]),
                        dict(base, kind="patch", source="RC", site="pred", layers=f"L{l}"))
            # --- aligned control WA -> SA
            if s["sa"]:
                pa = it["pos_A"]
                sitesA = dict(pred=[p["i"]], subj=sites["subj"], rand=[pa["rand"]],
                              allpos=list(range(p["s0"], pa["final"] + 1)))
                rdA = [(pa["final"], [fA, fB, fAalt])]
                TA = pa["final"] + 1
                hSA, srcW = self.h_idx[(g, "SA")], self.kv_idx[(g, "WA")]
                bA = dict(item=g, target="SA")
                for site in ("pred", "subj", "rand", "allpos"):
                    add(dict(start=0, T=TA, h0=hSA, reads=rdA, patch=[(all_layers, sitesA[site], -1, srcW)]),
                        dict(bA, kind="patch", source="WA", site=site, layers="all"))
                for l in range(L):
                    add(dict(start=l, T=TA, h0=hSA, reads=rdA, patch=[([l], sitesA["pred"], -1, srcW)]),
                        dict(bA, kind="patch", source="WA", site="pred", layers=f"L{l}"))
            # --- KV-head patch WC -> SC at pred
            if s["kvhead"]:
                for l in range(L):
                    for hh in range(self.R.nKV):
                        add(dict(start=l, T=T, h0=hSC, reads=rd, patch=[([l], sites["pred"], hh, src)]),
                            dict(base, kind="patch", source="WC", site="pred", layers=f"L{l}H{hh}"))
            l0s = list(range(0, L, s["l0_step"]))
            # --- direction ablation at i
            if s["ablation"]:
                dirs = dict(A=prediction_direction(self.R.model, fA), B=prediction_direction(self.R.model, fB),
                            C=prediction_direction(self.R.model, it["ids"]["C"]),
                            gauss=gaussian_direction(self.R.d, zlib.crc32(it["item_id"].encode()), self.R.dev))
                hWC = self.h_idx[(g, "WC")]
                for dname, u in dirs.items():
                    for mode in ("zero", "mean"):
                        for l0 in l0s:
                            add(dict(start=l0, T=T, h0=hSC, reads=rd,
                                     abl=(l0, p["i"], u, mode == "mean", hWC if mode == "mean" else -1)),
                                dict(base, kind="dir", direction=dname, mode=mode, site="pred", l0=l0))
            # --- freeze (POP-style) at i vs rand
            if s["freeze"]:
                for site in ("pred", "rand"):
                    for l0 in l0s:
                        add(dict(start=l0, T=T, h0=hSC, reads=rd, frz=(l0, sites[site][0], hSC)),
                            dict(base, kind="freeze", direction="", mode="", site=site, l0=l0))
        return rows, meta

    def interventions(self, items, max_tokens=24000):
        rows, meta = self.intervention_rows(items)
        res = self.R.run_many(rows, H=self.H, SRC=self.SRC, max_tokens=max_tokens)
        patch, abl = [], []
        for m, rr in zip(meta, res):
            it = items[m["item"]]
            lpA, lpB, lpAalt = (float(x) for x in rr[0][2])
            if it["ids"]["Aalt"] is None:
                lpAalt = float("nan")
            if m["kind"] == "patch":
                patch.append(dict(item_id=it["item_id"], rel=it["rel"], target=m["target"], source=m["source"],
                                  site=m["site"], layers=m["layers"], logp_A=lpA, logp_B=lpB, logp_Aalt=lpAalt,
                                  LD=lpA - lpB))
            else:
                abl.append(dict(item_id=it["item_id"], rel=it["rel"], target=m["target"],
                                kind="dir" if m["kind"] == "dir" else "freeze", direction=m["direction"],
                                mode=m["mode"], site=m["site"], l0=m["l0"], logp_A=lpA, logp_B=lpB, LD=lpA - lpB,
                                logp_Aalt=lpAalt))
        return patch, abl, len(rows)

    # ------------------------------------------------------------ logit lens
    @torch.no_grad()
    def logit_lens(self, items):
        out = []
        L = self.L
        for g, it in enumerate(items):
            i = it["pos"]["i"]
            fA, fB = it["ids"]["A"], it["ids"]["B"]
            fAalt = it["ids"]["Aalt"]
            for cond in ("SC", "WC", "RC"):
                if (g, cond) not in self.h_idx:
                    continue
                hs = self.H[self.h_idx[(g, cond)], 1:L + 1, i]  # outputs of layers 0..L-1
                lp = self.R.lens(hs)
                la = lp[:, fA]
                rank = (lp > la[:, None]).sum(-1)
                lb = lp[:, fB]
                lalt = lp[:, fAalt] if fAalt is not None else torch.full_like(la, float("nan"))
                la, rank, lb, lalt = la.cpu().numpy(), rank.cpu().numpy(), lb.cpu().numpy(), lalt.cpu().numpy()
                for l in range(L):
                    out.append(dict(item_id=it["item_id"], rel=it["rel"], cond=cond, layer=l, logp_A=float(la[l]),
                                    rank_A=int(rank[l]), logp_B=float(lb[l]), logp_Aalt=float(lalt[l])))
        return out

    # ------------------------------------------------------------ attention final -> i
    @torch.no_grad()
    def attention(self, items):
        R = self.R
        L, nH, nKV, hd = R.L, R.nH, R.nKV, R.hd
        grp = nH // nKV
        sel = [(g, c) for g in range(len(items)) for c in ("SC", "WC")]
        idx = torch.tensor([self.h_idx[k] for k in sel], device=R.dev)
        fins = torch.tensor([items[g]["pos"]["final"] for g, _ in sel], device=R.dev)
        T = int(fins.max().item()) + 1
        n = len(sel)
        pos_ids = torch.arange(T, device=R.dev)[None]
        dummy = torch.zeros(1, T, R.d, device=R.dev, dtype=R.dtype)
        cos, sin = R.base.rotary_emb(dummy, pos_ids)
        cos, sin = cos[0].float(), sin[0].float()  # [T, hd]
        ar = torch.arange(n, device=R.dev)
        valid = torch.arange(T, device=R.dev)[None] <= fins[:, None]  # [n, T]
        out = []
        for j in range(L):
            layer = R.layers[j]
            x = layer.input_layernorm(self.H[idx, j, :T])
            q = layer.self_attn.q_proj(x[ar, fins]).float().view(n, nH, hd)
            k = layer.self_attn.k_proj(x).float().view(n, T, nKV, hd)
            q = q * cos[fins][:, None] + _rotate_half(q) * sin[fins][:, None]
            k = k * cos[None, :, None] + _rotate_half(k) * sin[None, :, None]
            k = k.repeat_interleave(grp, dim=2)  # [n, T, nH, hd]
            sc = torch.einsum("nhd,nthd->nht", q, k) / math.sqrt(hd)
            sc = sc.masked_fill(~valid[:, None], float("-inf"))
            pa = torch.softmax(sc, dim=-1)
            for q_, (g, c) in enumerate(sel):
                p = items[g]["pos"]
                a_i = pa[q_, :, p["i"]].cpu().numpy()
                a_s = pa[q_, :, p["s0"]:p["s1"]].sum(-1).cpu().numpy()
                for hh in range(nH):
                    out.append(dict(item_id=items[g]["item_id"], cond=c, layer=j, head=hh,
                                    attn_final_to_i=float(a_i[hh]), attn_final_to_subj=float(a_s[hh])))
        return out

    def free(self):
        self.H = self.SRC = None
        torch.cuda.empty_cache()
