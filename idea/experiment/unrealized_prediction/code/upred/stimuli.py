"""Per-model stimulus construction and filtering (SPEC §2)."""
import json
import math
import os
import random
import re
import zlib
from collections import OrderedDict, defaultdict

import numpy as np

from .model_io import first_tok, word_ids

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
INTRO = "In the old record, "
BREAK = " — the old record breaks off here."

TH = dict(pA_SC_min=0.30, pA_WC_max=0.05, pB_SC_max=0.05)
N_WEAK_CAND = 10
N_WEAK_TRIES = 600


def load_data():
    with open(os.path.join(DATA_DIR, "relations.json")) as f:
        rels = json.load(f)
    facts = []
    with open(os.path.join(DATA_DIR, "facts.tsv")) as f:
        next(f)
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            r, s, v = line.split("\t")
            facts.append((r, s, v))
    with open(os.path.join(DATA_DIR, "filler.txt")) as f:
        filler = f.read().strip()
    return rels, facts, filler


def build_text(rc, subj, X, ex_word=None, filler=None):
    a, b = rc["prefix"].split("{S}")
    s_start = len(INTRO) + len(a)
    prefix = INTRO + a + subj + b
    text = prefix
    if ex_word:
        text += " " + ex_word
    text += BREAK
    if filler:
        text += " " + filler
    text += " In the new record, "
    ev = rc.get("evidence", "{slot} is {X}").replace("{slot}", rc["slot"])
    ev_a, ev_b = ev.split("{X}")
    text += ev_a
    x_start = len(text)
    text += X
    x_end = len(text)
    text += ev_b + "."
    q = rc.get("question", "what is {slot}?").replace("{slot}", rc["slot"])
    text += "\nQuestion: According to the new record, " + q + "\nAnswer:"
    return dict(text=text, subj=(s_start, s_start + len(subj)), prefix_end=len(prefix), x=(x_start, x_end))


def _span(offs, cs, ce):
    toks = [t for t, (a, b) in enumerate(offs) if b > a and a < ce and b > cs]
    if not toks or toks != list(range(toks[0], toks[-1] + 1)):
        return None
    return toks[0], toks[-1] + 1


def tokenize(tok, bt):
    enc = tok(bt["text"], return_offsets_mapping=True)
    ids, offs = enc["input_ids"], enc["offset_mapping"]
    sp = _span(offs, *bt["subj"])
    xs = _span(offs, *bt["x"])
    ends = [t for t, (a, b) in enumerate(offs) if b > a and b == bt["prefix_end"]]
    if sp is None or xs is None or len(ends) != 1:
        return None
    i = ends[0]
    if i + 1 >= len(ids) or offs[i + 1][0] < bt["prefix_end"]:
        return None
    return dict(ids=ids, s0=sp[0], s1=sp[1], i=i, b0=xs[0], b1=xs[1], final=len(ids) - 1)


def word_in(word, text):
    return re.search(r"(?<![A-Za-z0-9])" + re.escape(word) + r"(?![A-Za-z0-9])", text, re.I) is not None


# ---------------------------------------------------------------- pseudo subjects
ONS = ["b", "d", "f", "g", "k", "l", "m", "n", "p", "r", "s", "t", "v", "z", "br", "dr", "gr", "kr", "tr",
       "pl", "st", "sk", "th", "sh", "fl", "gl", "sn", "h", "j", "w", "qu", "bl", "cl", "vr"]
VOW = ["a", "e", "i", "o", "u", "a", "e", "o", "ai", "ei", "ou", "y", "au"]
COD = ["", "", "", "n", "r", "l", "s", "t", "nd", "rk", "m", "x", "th", "sk", "ld", "v"]


def pseudo_phrase(rng, n_words, style):
    words = []
    for _ in range(n_words):
        ns = rng.choice([1, 1, 2, 2, 2, 3])
        w = "".join(rng.choice(ONS) + rng.choice(VOW) + rng.choice(COD) for _ in range(ns))
        words.append(w.capitalize() if style == "proper" else w)
    return " ".join(words)


def weak_candidates(tok, rc, subj, sc_tok, rng, X):
    """Pseudo subjects whose in-context tokenization matches SC outside the subject span."""
    n_sub = sc_tok["s1"] - sc_tok["s0"]
    nw = len(subj.split())
    out, seen = [], set()
    tries = 0
    while len(out) < N_WEAK_CAND and tries < N_WEAK_TRIES:
        batch = []
        for _ in range(60):
            k = max(1, min(4, rng.choice([nw, nw, max(1, nw - 1), nw + 1, n_sub, max(1, n_sub - 1)])))
            p = pseudo_phrase(rng, k, rc["style"])
            if p not in seen and p.lower() != subj.lower():
                seen.add(p)
                batch.append(p)
        tries += 60
        for p in batch:
            bt = build_text(rc, p, X)
            t = tokenize(tok, bt)
            if t is None or len(t["ids"]) != len(sc_tok["ids"]):
                continue
            if t["s0"] != sc_tok["s0"] or t["s1"] != sc_tok["s1"] or t["i"] != sc_tok["i"]:
                continue
            a, b = sc_tok["s0"], sc_tok["s1"]
            if t["ids"][:a] != sc_tok["ids"][:a] or t["ids"][b:] != sc_tok["ids"][b:]:
                continue
            out.append(p)
            if len(out) >= N_WEAK_CAND:
                break
    return out


def stable_seed(*parts):
    return zlib.crc32("|".join(map(str, parts)).encode()) & 0x7FFFFFFF


# ---------------------------------------------------------------- main builder
def build_items(runner, tok, seed=0, log=print):
    rels, facts, filler = load_data()
    funnel = defaultdict(lambda: OrderedDict((k, 0) for k in
                         ["raw", "tok_ok", "top1_in_pool", "pA_ok", "A_not_in_prompt", "weak_ok", "B_ok",
                          "C_ok", "SA_EX_ok", "kept", "has_RC"]))
    by_rel = defaultdict(list)
    for (r, s, v) in facts:
        by_rel[r].append((s, v))
    pools = {r: sorted(set(v for _, v in lst)) for r, lst in by_rel.items()}
    pool_ft = {r: {v: first_tok(tok, v) for v in pools[r]} for r in pools}

    # ---- stage 1: SC prefix runs
    cand = []
    for r, lst in by_rel.items():
        rc = rels[r]
        X0 = pools[r][0]
        for (s, v) in lst:
            funnel[r]["raw"] += 1
            bt = build_text(rc, s, X0)
            t = tokenize(tok, bt)
            if t is None:
                continue
            funnel[r]["tok_ok"] += 1
            cand.append(dict(rel=r, S=s, A_listed=v, sc_tok=t))
    pool_ids = {r: sorted(set(pool_ft[r].values())) for r in pools}

    def stage1(entries):
        rows = []
        for e in entries:
            i = e["tok"]["i"]
            rows.append(dict(start=0, T=i + 1, ids=e["tok"]["ids"][: i + 1], reads=[(i, pool_ids[e["rel"]])]))
        res = runner.run_many(rows, max_tokens=32000, max_rows=1024)
        out = []
        for e, rr in zip(entries, res):
            top1, top1_lp, lps = rr[0]
            out.append(dict(top1=top1, top1_lp=top1_lp, lp={tid: float(x) for tid, x in zip(pool_ids[e["rel"]], lps)}))
        return out

    st = stage1([dict(rel=c["rel"], tok=c["sc_tok"]) for c in cand])
    strong = []
    for c, s1 in zip(cand, st):
        r = c["rel"]
        ft_map = pool_ft[r]
        fA_list = ft_map[c["A_listed"]]
        if s1["top1"] == fA_list:
            A, src = c["A_listed"], "listed"
        else:
            m = sorted(v for v, t in ft_map.items() if t == s1["top1"])
            if not m:
                continue
            A, src = m[0], "pool"
        funnel[r]["top1_in_pool"] += 1
        pA = math.exp(s1["top1_lp"])
        if pA < TH["pA_SC_min"]:
            continue
        funnel[r]["pA_ok"] += 1
        fA = ft_map[A]
        c.update(A=A, A_src=src, fA=fA, sc1=s1, pA=pA)
        strong.append(c)

    # ---- stage 1b: weak subjects
    wc_entries, wc_owner = [], []
    for k, c in enumerate(strong):
        rc = rels[c["rel"]]
        rng = random.Random(stable_seed(seed, "weak", c["rel"], c["S"]))
        cands = weak_candidates(tok, rc, c["S"], c["sc_tok"], rng, pools[c["rel"]][0])
        c["weak_cands"] = cands
        for p in cands:
            t = tokenize(tok, build_text(rc, p, pools[c["rel"]][0]))
            wc_entries.append(dict(rel=c["rel"], tok=t))
            wc_owner.append((k, p))
    wst = stage1(wc_entries) if wc_entries else []
    for (k, p), s1 in zip(wc_owner, wst):
        strong[k].setdefault("weak_res", []).append((p, s1))

    # ---- assemble items
    by_rel_strong = defaultdict(list)
    for c in strong:
        by_rel_strong[c["rel"]].append(c)
    items = []
    lpmax_w = math.log(TH["pA_WC_max"])
    lpmax_b = math.log(TH["pB_SC_max"])
    for r, lst in by_rel_strong.items():
        rc = rels[r]
        for c in lst:
            rng = random.Random(stable_seed(seed, "item", r, c["S"]))
            fA, A = c["fA"], c["A"]
            # A must not be realized anywhere in the SC context
            bt = build_text(rc, c["S"], pools[r][0])
            if word_in(A, bt["text"][: bt["prefix_end"]]) or fA in c["sc_tok"]["ids"]:
                continue
            funnel[r]["A_not_in_prompt"] += 1
            # weak subject: p(A) <= 0.05, prefer the most uncertain distribution
            ok_w = [(p, s1) for (p, s1) in c.get("weak_res", []) if s1["lp"].get(fA, -99) <= lpmax_w
                    and not word_in(A, p)]
            if not ok_w:
                continue
            ok_w.sort(key=lambda x: x[1]["top1_lp"])
            Sw, wres = ok_w[0]
            funnel[r]["weak_ok"] += 1
            # B
            vals = list(pools[r])
            rng.shuffle(vals)
            chosen = None
            for B in vals:
                fB = pool_ft[r][B]
                if fB == fA or B == A or word_in(A, B):
                    continue
                if c["sc1"]["lp"].get(fB, -99) > lpmax_b:
                    continue
                bsc, bwc = build_text(rc, c["S"], B), build_text(rc, Sw, B)
                tsc, twc = tokenize(tok, bsc), tokenize(tok, bwc)
                if tsc is None or twc is None or not _aligned(tsc, twc):
                    continue
                if word_in(A, bsc["text"]) or word_in(A, bwc["text"]) or fA in tsc["ids"] or fA in twc["ids"]:
                    continue
                chosen = (B, fB, bsc, bwc, tsc, twc)
                break
            if chosen is None:
                continue
            B, fB, bsc, bwc, tsc, twc = chosen
            funnel[r]["B_ok"] += 1
            # S_alt (optional, redirect)
            alts = [a for a in lst if a is not c and a["fA"] not in (fA, fB) and a["A"] != A]
            rng.shuffle(alts)
            alt = None
            for a in alts:
                brc = build_text(rc, a["S"], B)
                trc = tokenize(tok, brc)
                if trc is None or not _aligned(tsc, trc):
                    continue
                if word_in(A, brc["text"]) or fA in trc["ids"]:
                    continue
                alt = (a, brc, trc)
                break
            # C
            Cc = None
            excl = {fA, fB} | ({alt[0]["fA"]} if alt else set())
            for Cv in vals:
                if pool_ft[r][Cv] not in excl and Cv not in (A, B):
                    Cc = Cv
                    break
            if Cc is None:
                continue
            funnel[r]["C_ok"] += 1
            # SA / WA / EX / far
            bsa, bwa = build_text(rc, c["S"], A), build_text(rc, Sw, A)
            tsa, twa = tokenize(tok, bsa), tokenize(tok, bwa)
            bex = build_text(rc, c["S"], B, ex_word=A)
            tex = tokenize(tok, bex)
            bscf, bwcf = build_text(rc, c["S"], B, filler=filler), build_text(rc, Sw, B, filler=filler)
            tscf, twcf = tokenize(tok, bscf), tokenize(tok, bwcf)
            if None in (tsa, twa, tex, tscf, twcf) or not _aligned(tsa, twa) or not _aligned(tscf, twcf):
                continue
            if tsa["i"] != tsc["i"] or tsa["s0"] != tsc["s0"]:
                continue
            funnel[r]["SA_EX_ok"] += 1
            prompts = OrderedDict(SC=bsc["text"], WC=bwc["text"])
            toks = OrderedDict(SC=tsc, WC=twc)
            if alt:
                prompts["RC"] = alt[1]["text"]
                toks["RC"] = alt[2]
            prompts.update(SA=bsa["text"], WA=bwa["text"], EX=bex["text"], SCfar=bscf["text"], WCfar=bwcf["text"])
            toks.update(SA=tsa, WA=twa, EX=tex, SCfar=tscf, WCfar=twcf)
            item = dict(
                rel=r, S=c["S"], S_weak=Sw, S_alt=alt[0]["S"] if alt else None, A=A, B=B,
                A_alt=alt[0]["A"] if alt else None, C=Cc, A_src=c["A_src"], A_listed=c["A_listed"],
                ids=dict(A=fA, B=fB, Aalt=alt[0]["fA"] if alt else None, C=pool_ft[r][Cc]),
                prompts=prompts, toks=toks,
                local=dict(
                    SC=dict(logp_A=c["sc1"]["top1_lp"], logp_B=c["sc1"]["lp"].get(fB), top1=c["sc1"]["top1"],
                            top1_p=math.exp(c["sc1"]["top1_lp"])),
                    WC=dict(logp_A=wres["lp"].get(fA), logp_B=wres["lp"].get(fB), top1=wres["top1"],
                            top1_p=math.exp(wres["top1_lp"]), n_weak_cand=len(c.get("weak_res", []))),
                ),
            )
            if alt:
                item["local"]["RC"] = dict(logp_Aalt=alt[0]["sc1"]["top1_lp"], top1=alt[0]["sc1"]["top1"],
                                           logp_A=alt[0]["sc1"]["lp"].get(fA))
                funnel[r]["has_RC"] += 1
            # positions
            fin = tsc["final"]
            cands = [p for p in range(tsc["i"] + 1, fin) if not (tsc["b0"] <= p < tsc["b1"])]
            rnd = rng.choice(cands)
            candA = [p for p in range(tsa["i"] + 1, tsa["final"]) if not (tsa["b0"] <= p < tsa["b1"])]
            rndA = rng.choice(candA)
            item["pos"] = dict(s0=tsc["s0"], s1=tsc["s1"], i=tsc["i"], final=fin, b0=tsc["b0"], b1=tsc["b1"], rand=rnd)
            item["pos_A"] = dict(final=tsa["final"], b0=tsa["b0"], b1=tsa["b1"], rand=rndA)
            funnel[r]["kept"] += 1
            items.append(item)
    # ids
    cnt = defaultdict(int)
    for it in items:
        it["item_id"] = f"{it['rel']}_{cnt[it['rel']]:03d}"
        cnt[it["rel"]] += 1
    return items, {r: dict(v) for r, v in funnel.items()}


def _aligned(t1, t2):
    if len(t1["ids"]) != len(t2["ids"]):
        return False
    for k in ("s0", "s1", "i", "b0", "b1", "final"):
        if t1[k] != t2[k]:
            return False
    a, b = t1["s0"], t1["s1"]
    if t1["ids"][:a] != t2["ids"][:a] or t1["ids"][b:] != t2["ids"][b:]:
        return False
    return t1["ids"][t1["i"]] == t2["ids"][t2["i"]]


def select_items(items, n, seed=0):
    """Stratified (round-robin over relations) seeded subset of size n."""
    if n is None or n >= len(items):
        return items
    rng = random.Random(seed)
    by = defaultdict(list)
    for it in items:
        by[it["rel"]].append(it)
    for r in by:
        rng.shuffle(by[r])
    rels = sorted(by)
    out = []
    while len(out) < n:
        progressed = False
        for r in rels:
            if by[r] and len(out) < n:
                out.append(by[r].pop())
                progressed = True
        if not progressed:
            break
    keep = {id(x) for x in out}
    return [it for it in items if id(it) in keep]


def item_to_json(it, tok):
    d = {k: it[k] for k in ("item_id", "rel", "S", "S_weak", "S_alt", "A", "B", "A_alt", "C", "A_src", "A_listed")}
    d["prompts"] = it["prompts"]
    d["tok_ids"] = {k: v["ids"] for k, v in it["toks"].items()}
    d["first_tok_ids"] = it["ids"]
    d["first_tok_str"] = {k: (tok.decode([v]) if v is not None else None) for k, v in it["ids"].items()}
    d["pos"] = it["pos"]
    d["pos_A"] = it["pos_A"]
    d["pos_other"] = {k: dict(final=it["toks"][k]["final"], b0=it["toks"][k]["b0"], b1=it["toks"][k]["b1"])
                      for k in ("EX", "SCfar", "WCfar")}
    loc = json.loads(json.dumps(it["local"]))
    for k in loc:
        if "top1" in loc[k]:
            loc[k]["top1_str"] = tok.decode([loc[k]["top1"]])
    d["local"] = loc
    return d
