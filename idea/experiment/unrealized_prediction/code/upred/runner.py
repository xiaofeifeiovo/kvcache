"""Layer-loop forward runner with KV patching, residual ablation/freeze, and caching.

Why a custom loop: an intervention whose earliest touched layer is l leaves the residual
stream entering layer l unchanged, so such rows can start from a cached clean residual at
layer l (exactly what HF would compute), halving cost on average. All rows use right
padding with a pure causal mask (real tokens never see the padding), position ids 0..T-1.

Row dict fields (all optional except start/T):
  start : first layer to run (0 = from embeddings)
  T     : number of tokens of this row
  ids   : token ids (used when h0 is None; requires start == 0)
  h0    : index into H (cache [n_h, L+1, Tmax, d]); residual at layer `start` input
  reads : list of (pos, [token ids]) -> log-probs (float32 log_softmax over full vocab)
  patch : list of (layers, positions, head, src) ; head=-1 -> all KV heads; src index into SRC
          (SRC [n_src, 2(k,v), L, Tmax, kvdim] = outputs of k_proj / v_proj of the source run)
  abl   : (l0, pos, u[d] float32 unit, mean(bool), href index into H or -1)
          for every layer j >= l0: h_j[pos] <- h - (h.u)u (+ (href_j[pos].u)u if mean)
  frz   : (l0, pos, hidx) for every layer j >= l0: h_j[pos] <- H[hidx, l0, pos]
"""
import numpy as np
import torch


class Runner:
    def __init__(self, model):
        self.model = model
        self.base = model.model
        self.layers = self.base.layers
        cfg = model.config
        self.L = cfg.num_hidden_layers
        self.d = cfg.hidden_size
        self.nH = cfg.num_attention_heads
        self.nKV = cfg.num_key_value_heads
        self.hd = getattr(cfg, "head_dim", None) or self.d // self.nH
        self.kvdim = self.nKV * self.hd
        self.dev = next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype
        self.ch_head = torch.arange(self.kvdim, device=self.dev) // self.hd
        # fp32 unembedding for the readout: bf16 lm_head output quantizes logits to ~1/8 nat
        self.W32 = model.lm_head.weight.detach().float()
        self._plan = None
        self._SRC = None
        self._rec_sel = None
        self._rec_buf = None
        self.handles = []
        for j, layer in enumerate(self.layers):
            self.handles.append(layer.self_attn.k_proj.register_forward_hook(self._mk_hook(j, 0)))
            self.handles.append(layer.self_attn.v_proj.register_forward_hook(self._mk_hook(j, 1)))

    def _mk_hook(self, j, kv):
        def hook(mod, inp, out):
            if self._rec_sel is not None:
                T = out.shape[1]
                self._rec_buf[:, kv, j, :T] = out[self._rec_sel]
            if self._plan is not None:
                p = self._plan.get(j)
                if p is not None:
                    R, P, S, M = p
                    src = self._SRC[:, kv, j][S, P]
                    out = out.clone()
                    out[R, P] = torch.where(M, src.to(out.dtype), out[R, P])
                    return out
            return None
        return hook

    # ------------------------------------------------------------------
    @torch.no_grad()
    def run(self, rows, H=None, SRC=None, rec_h=None, rec_kv=None, Tbuf=None):
        """Run one batch; all rows must share `start`. Returns (reads, Hrec, KVrec)."""
        dev, L = self.dev, self.L
        B = len(rows)
        start = rows[0]["start"]
        assert all(r["start"] == start for r in rows)
        T = max(r["T"] for r in rows)
        # ---- initial residual
        if start == 0 and all(r.get("h0") is None for r in rows):
            ids = torch.zeros(B, T, dtype=torch.long)
            for b, r in enumerate(rows):
                ids[b, : r["T"]] = torch.tensor(r["ids"][: r["T"]])
            h = self.base.embed_tokens(ids.to(dev))
        else:
            idx = torch.tensor([r["h0"] for r in rows], device=dev)
            h = H[idx, start, :T].clone()
        # ---- patch plan
        self._SRC = SRC
        plan_lists = {}
        for b, r in enumerate(rows):
            for (layers, positions, head, src) in r.get("patch", ()):
                for j in layers:
                    assert j >= start, (j, start)
                    lst = plan_lists.setdefault(j, ([], [], [], []))
                    n = len(positions)
                    lst[0].extend([b] * n)
                    lst[1].extend(positions)
                    lst[2].extend([src] * n)
                    lst[3].extend([head] * n)
        plan = {}
        for j, (R, P, S, Hd) in plan_lists.items():
            R = torch.tensor(R, device=dev)
            P = torch.tensor(P, device=dev)
            S = torch.tensor(S, device=dev)
            Hd = torch.tensor(Hd, device=dev)
            M = (Hd[:, None] < 0) | (Hd[:, None] == self.ch_head[None])
            plan[j] = (R, P, S, M)
        self._plan = plan if plan else None
        # ---- ablation / freeze specs
        ab = [(b, r["abl"]) for b, r in enumerate(rows) if r.get("abl") is not None]
        if ab:
            Ra = torch.tensor([b for b, _ in ab], device=dev)
            L0a = torch.tensor([a[0] for _, a in ab], device=dev)
            Pa = torch.tensor([a[1] for _, a in ab], device=dev)
            Ua = torch.stack([a[2] for _, a in ab]).to(dev).float()
            Ma = torch.tensor([bool(a[3]) for _, a in ab], device=dev)
            Href = torch.tensor([max(a[4], 0) for _, a in ab], device=dev)
        fz = [(b, r["frz"]) for b, r in enumerate(rows) if r.get("frz") is not None]
        if fz:
            Rf = torch.tensor([b for b, _ in fz], device=dev)
            L0f = torch.tensor([f[0] for _, f in fz], device=dev)
            Pf = torch.tensor([f[1] for _, f in fz], device=dev)
            Hf = torch.tensor([f[2] for _, f in fz], device=dev)
        # ---- recording
        Hrec = KVrec = None
        if rec_h:
            assert start == 0
            Tb = Tbuf or T
            Hrec = torch.zeros(len(rec_h), L + 1, Tb, self.d, dtype=self.dtype, device=dev)
            rec_h_t = torch.tensor(rec_h, device=dev)
        if rec_kv:
            assert start == 0
            Tb = Tbuf or T
            KVrec = torch.zeros(len(rec_kv), 2, L, Tb, self.kvdim, dtype=self.dtype, device=dev)
            self._rec_sel = torch.tensor(rec_kv, device=dev)
            self._rec_buf = KVrec
        # ---- layer loop
        pos_ids = torch.arange(T, device=dev)[None]
        pe = self.base.rotary_emb(h, pos_ids)
        try:
            for j in range(start, L):
                if ab:
                    sel = L0a <= j
                    if sel.any():
                        r_, p_, u_ = Ra[sel], Pa[sel], Ua[sel]
                        x = h[r_, p_].float()
                        x = x - (x * u_).sum(-1, keepdim=True) * u_
                        m_ = Ma[sel]
                        if m_.any():
                            ref = H[Href[sel], j, p_].float()
                            x = x + m_[:, None].float() * (ref * u_).sum(-1, keepdim=True) * u_
                        h[r_, p_] = x.to(h.dtype)
                if fz:
                    sel = L0f <= j
                    if sel.any():
                        h[Rf[sel], Pf[sel]] = H[Hf[sel], L0f[sel], Pf[sel]]
                if rec_h:
                    Hrec[:, j, :T] = h[rec_h_t]
                out = self.layers[j](h, attention_mask=None, position_ids=pos_ids,
                                     position_embeddings=pe, use_cache=False)
                h = out[0] if isinstance(out, tuple) else out
            if rec_h:
                Hrec[:, L, :T] = h[rec_h_t]
        finally:
            self._plan = None
            self._SRC = None
            self._rec_sel = None
            self._rec_buf = None
        reads = self._readout(h, rows)
        return reads, Hrec, KVrec

    @torch.no_grad()
    def _readout(self, h, rows, chunk=256):
        flat = []  # (b, pos, ids)
        for b, r in enumerate(rows):
            for (pos, ids) in r.get("reads", ()):
                flat.append((b, pos, ids))
        out = [[None] * len(r.get("reads", ())) for r in rows]
        k = 0
        counters = [0] * len(rows)
        for c0 in range(0, len(flat), chunk):
            part = flat[c0: c0 + chunk]
            bb = torch.tensor([p[0] for p in part], device=self.dev)
            pp = torch.tensor([p[1] for p in part], device=self.dev)
            lp = self.lens(h[bb, pp])
            top_lp, top_id = lp.max(-1)
            kmax = max(len(p[2]) for p in part)
            ids = torch.zeros(len(part), max(kmax, 1), dtype=torch.long)
            for q, p in enumerate(part):
                if p[2]:
                    ids[q, : len(p[2])] = torch.tensor(p[2])
            g = lp.gather(1, ids.to(self.dev)).cpu().numpy()
            top_id = top_id.cpu().numpy()
            top_lp = top_lp.cpu().numpy()
            for q, p in enumerate(part):
                b = p[0]
                out[b][counters[b]] = (int(top_id[q]), float(top_lp[q]), g[q, : len(p[2])].copy())
                counters[b] += 1
        return out

    # ------------------------------------------------------------------
    def run_many(self, rows, H=None, SRC=None, max_tokens=24000, max_rows=384):
        """Bucket rows by start layer, split each bucket into equal-size chunks under the token
        budget (no tiny tail chunks: bf16 GEMM numerics differ between small and large batches)."""
        import math as _m
        buckets = {}
        for q in sorted(range(len(rows)), key=lambda q: (rows[q]["start"], rows[q]["T"])):
            buckets.setdefault(rows[q]["start"], []).append(q)
        res = [None] * len(rows)
        for st, qs in buckets.items():
            tmax = max(rows[q]["T"] for q in qs)
            per = max(1, min(max_rows, max_tokens // tmax))
            nch = _m.ceil(len(qs) / per)
            size = _m.ceil(len(qs) / nch)
            for c0 in range(0, len(qs), size):
                chunk = qs[c0: c0 + size]
                reads, _, _ = self.run([rows[q] for q in chunk], H=H, SRC=SRC)
                for q, rr in zip(chunk, reads):
                    res[q] = rr
        return res

    def lens(self, hs):
        """hs [n, d] raw residual -> log-probs [n, V]: final RMSNorm (HF module, bf16 out) then fp32
        unembedding and fp32 log_softmax. Same readout for every condition / layer."""
        return torch.log_softmax(self.base.norm(hs).float() @ self.W32.T, dim=-1)
