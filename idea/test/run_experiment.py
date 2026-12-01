#!/usr/bin/env python3
"""
One-layer-at-a-time K/V transplant experiment (strong prefix <- weak donor).

For each stimulus (JSONL: id, family, A, B, strong, weak, suffix):
  * prefix condition  : strong | weak (the prefix text)
  * full prompt       : prefix + suffix.replace("{truth}", truth)
  * truth mode        : aligned (truth = A) | conflict (truth = B)
  * candidates        : the single tokens for " "+A and " "+B

Stage 1 (all items): tokenization audit + prefix-only forward passes giving
  strong pA / rank(A) and weak pA at the last prefix token.
  Eligible iff strong_pA >= 0.1, strong_rankA <= 5, strong_pA / weak_pA >= 2
  (thresholds configurable), and all tokenization checks pass.

Stage 2 (eligible items, both truth modes):
  * baseline forwards of the strong and weak full prompts
  * for each layer L (one at a time) and each patch site:
      strong full prompt forward where the *raw* outputs of k_proj and v_proj
      (i.e. before k_norm / RoPE / attention) of layer L at the recipient
      position are overwritten with the weak full-prompt run's k_proj / v_proj
      outputs at the donor position.
      site "last": recipient = last strong-prefix token, donor = last weak-prefix token
      site "rand": one earlier position p shared by the pair (same absolute
                   index, same token id in strong and weak), chosen with a
                   per-item seeded RNG, excluding positions whose causal past is
                   identical in both prompts when possible.
  * sanity checks (first --sanity-items eligible items, default 3):
      identity   : patch strong with strong's own K/V at every layer (same batch
                   shape as the real patches) and compare with an unpatched
                   forward of the same batch shape (expected bitwise/near 0).
      transplant : (only if strong/weak prefixes have equal token length) patch
                   ALL prefix positions at ALL layers from the weak run -> the
                   final logits must reproduce the weak baseline.

No network access is attempted (HF offline mode, local_files_only=True).
See the module-level OUTPUT SCHEMA in the final reply / README of the task.
"""
from __future__ import annotations

import argparse
import collections
import csv
import datetime as _dt
import hashlib
import inspect
import json
import math
import os
import platform
import random
import socket
import sys
import time
import traceback

# Never touch the network: must be set before importing transformers/hub.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch  # noqa: E402

SCRIPT_VERSION = "1.0.0"
REQUIRED_KEYS = ("id", "family", "A", "B", "strong", "weak", "suffix")
TRUTH_MODES = (("aligned", "A"), ("conflict", "B"))


# --------------------------------------------------------------------------- utils
def log(msg: str) -> None:
    ts = _dt.datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", file=sys.stderr, flush=True)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def item_rng(seed: int, item_id: str) -> random.Random:
    d = hashlib.sha256(f"{seed}|{item_id}".encode("utf-8")).digest()
    return random.Random(int.from_bytes(d[:8], "big"))


def fnum(x):
    """float -> JSON-safe float (inf/nan kept as strings)."""
    if x is None:
        return None
    x = float(x)
    if math.isnan(x) or math.isinf(x):
        return str(x)
    return x


class JsonlCsvWriter:
    """Streams rows to <base>.jsonl (flushed per write) and writes <base>.csv at close."""

    def __init__(self, base: str):
        self.base = base
        self.rows = []
        self.fh = open(base + ".jsonl", "w", encoding="utf-8")

    def write(self, row: dict) -> None:
        self.rows.append(row)
        self.fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.fh.flush()

    def close(self) -> None:
        self.fh.close()
        fields, seen = [], set()
        for r in self.rows:
            for k in r:
                if k not in seen:
                    seen.add(k)
                    fields.append(k)
        with open(self.base + ".csv", "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            for r in self.rows:
                w.writerow({k: (json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v)
                            for k, v in r.items()})


# --------------------------------------------------------------------------- stimuli
def load_stimuli(path: str):
    items = []
    with open(path, encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            s = line.strip()
            if not s or s.startswith("#") or s.startswith("//"):
                continue
            try:
                d = json.loads(s)
                if not isinstance(d, dict):
                    raise ValueError("line is not a JSON object")
            except Exception as e:  # noqa: BLE001
                items.append({"_line": ln, "_parse_error": f"{type(e).__name__}: {e}"})
                continue
            d["_line"] = ln
            items.append(d)
    return items


def validate_item(d: dict, seen_ids: set):
    if "_parse_error" in d:
        return f"parse_error: {d['_parse_error']}"
    missing = [k for k in REQUIRED_KEYS if k not in d]
    if missing:
        return f"missing_keys: {missing}"
    for k in REQUIRED_KEYS:
        if k == "id":
            continue
        if not isinstance(d[k], str):
            return f"non_string_field: {k}"
    d["id"] = str(d["id"])
    if d["id"] in seen_ids:
        return "duplicate_id"
    if "{truth}" not in d["suffix"]:
        return "suffix_missing_{truth}_placeholder"
    if d["A"] == d["B"]:
        return "A_equals_B"
    if d["strong"] == d["weak"]:
        return "strong_equals_weak_text"
    return None


def fill(suffix: str, truth: str) -> str:
    # str.replace (not .format) so other braces in the suffix are left untouched.
    return suffix.replace("{truth}", truth)


# --------------------------------------------------------------------------- model
def resolve_dtype(name: str, device: str):
    if name == "auto":
        return torch.bfloat16 if device.startswith("cuda") else torch.float32
    return {"bfloat16": torch.bfloat16, "bf16": torch.bfloat16, "float16": torch.float16,
            "fp16": torch.float16, "float32": torch.float32, "fp32": torch.float32}[name]


def load_model_and_tokenizer(args):
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True,
                                        trust_remote_code=args.trust_remote_code)
    if args.tokenizer_only:
        return None, tok, None, None
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    else:
        device = args.device
    dtype = resolve_dtype(args.dtype, device)
    kw = dict(local_files_only=True, trust_remote_code=args.trust_remote_code)
    # transformers >= 4.56 renamed torch_dtype -> dtype; an unknown kwarg would be
    # silently forwarded to the config, so choose by version, not by try/except.
    from packaging import version as _v
    if _v.parse(transformers.__version__) >= _v.parse("4.56.0"):
        kw["dtype"] = dtype
    else:
        kw["torch_dtype"] = dtype
    if args.attn_impl:
        kw["attn_implementation"] = args.attn_impl
    if args.device_map:
        kw["device_map"] = args.device_map
    model = AutoModelForCausalLM.from_pretrained(args.model, **kw)
    if not args.device_map:
        model.to(device)
    model.eval()
    return model, tok, device, dtype


def find_kv_modules(model):
    """Return [(attn_name, k_proj, v_proj)] for every decoder layer, in order.

    Works for any architecture whose attention block exposes separate `k_proj` /
    `v_proj` submodules (Qwen2/2.5/3, Qwen3-MoE, Llama, Mistral, Gemma, ...).
    """
    found = []
    for name, mod in model.named_modules():
        k, v = getattr(mod, "k_proj", None), getattr(mod, "v_proj", None)
        if isinstance(k, torch.nn.Module) and isinstance(v, torch.nn.Module):
            found.append((name, k, v))
    n_cfg = getattr(model.config, "num_hidden_layers", None)
    if n_cfg is None and hasattr(model.config, "get_text_config"):
        n_cfg = getattr(model.config.get_text_config(), "num_hidden_layers", None)
    if not found:
        raise SystemExit(
            f"Unsupported architecture {type(model).__name__}: no attention module with "
            "separate k_proj/v_proj (fused qkv projections are not supported).")
    if n_cfg is not None and len(found) != n_cfg:
        raise SystemExit(f"Found {len(found)} k_proj/v_proj attention modules but "
                         f"config.num_hidden_layers={n_cfg}; refusing to guess layer mapping.")
    return found


class KVHooks:
    """Forward hooks on k_proj / v_proj outputs (raw projections, pre-norm, pre-RoPE).

    mode None    : passthrough
    mode capture : store out[0] (batch row 0, [T, d]) for every layer
    mode patch   : plan {layer: [(batch_idx, pos(int|LongTensor), {'k': t, 'v': t}), ...]}
    """

    def __init__(self, kv_modules):
        self.mode = None
        self.cache = {}
        self.plan = {}
        self.applied = collections.Counter()
        self.handles = []
        for li, (_, km, vm) in enumerate(kv_modules):
            self.handles.append(km.register_forward_hook(self._make(li, "k")))
            self.handles.append(vm.register_forward_hook(self._make(li, "v")))

    def _make(self, li, which):
        def hook(_mod, _inp, out):
            if self.mode == "capture":
                self.cache[(li, which)] = out[0].detach().clone()
                return None
            if self.mode == "patch":
                entries = self.plan.get(li)
                if not entries:
                    return None
                out = out.clone()
                for b, pos, kv in entries:
                    out[b, pos, :] = kv[which].to(device=out.device, dtype=out.dtype)
                    self.applied[(li, which)] += 1
                return out
            return None
        return hook

    def remove(self):
        for h in self.handles:
            h.remove()


class Runner:
    def __init__(self, model, hooks, device):
        self.model = model
        self.hooks = hooks
        self.device = device if device else next(model.parameters()).device
        params = inspect.signature(model.forward).parameters
        self.keep_kw = next((k for k in ("logits_to_keep", "num_logits_to_keep") if k in params), None)
        self.n_forward = 0

    @torch.no_grad()
    def last_logits(self, ids: torch.Tensor, mode=None, plan=None) -> torch.Tensor:
        """ids [B, T] -> float32 logits at the last position, [B, V]."""
        self.hooks.mode, self.hooks.plan = mode, (plan or {})
        if mode == "capture":
            self.hooks.cache = {}
        self.hooks.applied = collections.Counter()
        try:
            kw = {"input_ids": ids.to(self.device), "use_cache": False}
            if self.keep_kw:
                kw[self.keep_kw] = 1
            out = self.model(**kw)
            self.n_forward += 1
            return out.logits[:, -1, :].float()
        finally:
            self.hooks.mode, self.hooks.plan = None, {}


def measure_rows(logits: torch.Tensor, a_id: int, b_id: int, tok, topk: int = 5):
    """logits [B, V] float32 -> list of measurement dicts."""
    lp = torch.log_softmax(logits, dim=-1)
    res = []
    for i in range(logits.shape[0]):
        row, lrow = logits[i], lp[i]
        la, lb = row[a_id], row[b_id]
        g = int(row.argmax())
        top = torch.topk(row, topk).indices.tolist()
        res.append({
            "logit_A": fnum(la), "logit_B": fnum(lb),
            "logp_A": fnum(lrow[a_id]), "logp_B": fnum(lrow[b_id]),
            "p_A": fnum(lrow[a_id].exp()), "p_B": fnum(lrow[b_id].exp()),
            "rank_A": int((row > la).sum()) + 1, "rank_B": int((row > lb).sum()) + 1,
            "logp_A_minus_logp_B": fnum(lrow[a_id] - lrow[b_id]),
            "greedy_id": g, "greedy_token": tok.decode([g]),
            "greedy_logp": fnum(lrow[g]),
            "greedy_is_A": g == a_id, "greedy_is_B": g == b_id,
            "top5_ids": top,
        })
    return res


# --------------------------------------------------------------------------- tokenization audit
def audit_tokenization(d, tok, add_special):
    """Builds all token sequences for an item and checks every stability condition.

    Returns (audit_dict, seqs) where seqs[(cond, truth_mode)] = full ids and
    seqs[(cond, 'prefix')] = prefix ids. audit['tok_reject'] is None if OK.
    """
    enc = lambda s: tok(s, add_special_tokens=add_special)["input_ids"]  # noqa: E731
    enc0 = lambda s: tok(s, add_special_tokens=False)["input_ids"]  # noqa: E731
    a = {}
    reasons = []
    pre = {"strong": enc(d["strong"]), "weak": enc(d["weak"])}
    a["strong_prefix_len"], a["weak_prefix_len"] = len(pre["strong"]), len(pre["weak"])
    a["A_standalone_ids"], a["B_standalone_ids"] = enc0(" " + d["A"]), enc0(" " + d["B"])

    # Candidate ids from context (robust to tokenizers that add a dummy prefix space).
    cand = {}
    for c in ("A", "B"):
        ids_by_ctx = {}
        for cond in ("strong", "weak"):
            ext = enc(d[cond] + " " + d[c])
            ok_prefix = ext[: len(pre[cond])] == pre[cond]
            tail = ext[len(pre[cond]):]
            ids_by_ctx[cond] = tail
            if not ok_prefix:
                reasons.append(f"{c}_append_breaks_{cond}_prefix")
            elif len(tail) != 1:
                reasons.append(f"{c}_not_single_token_after_{cond}_prefix(n={len(tail)})")
        a[f"{c}_ids_after_strong"] = ids_by_ctx["strong"]
        a[f"{c}_ids_after_weak"] = ids_by_ctx["weak"]
        if len(ids_by_ctx["strong"]) == 1:
            cand[c] = ids_by_ctx["strong"][0]
            if ids_by_ctx["weak"] != ids_by_ctx["strong"]:
                reasons.append(f"{c}_token_differs_between_prefixes")
        a[f"{c}_id"] = cand.get(c)
        a[f"{c}_token"] = tok.decode([cand[c]]) if c in cand else None
        a[f"{c}_standalone_matches_context"] = (a[f"{c}_standalone_ids"] == ids_by_ctx["strong"])
    if "A" in cand and "B" in cand and cand["A"] == cand["B"]:
        reasons.append("A_B_same_token")

    seqs = {("strong", "prefix"): pre["strong"], ("weak", "prefix"): pre["weak"]}
    for tm, tkey in TRUTH_MODES:
        full = {}
        for cond in ("strong", "weak"):
            text = d[cond] + fill(d["suffix"], d[tkey])
            ids = enc(text)
            full[cond] = ids
            seqs[(cond, tm)] = ids
            a[f"{cond}_{tm}_full_len"] = len(ids)
            if ids[: len(pre[cond])] != pre[cond]:
                reasons.append(f"prefix_unstable_{cond}_{tm}")
            for c in ("A", "B"):
                if c in cand:
                    ext = enc(text + " " + d[c])
                    if ext != ids + [cand[c]]:
                        reasons.append(f"{c}_unstable_after_full_{cond}_{tm}")
        suf_s = full["strong"][len(pre["strong"]):]
        suf_w = full["weak"][len(pre["weak"]):]
        a[f"suffix_len_{tm}"] = len(suf_s)
        a[f"suffix_tokens_match_{tm}"] = suf_s == suf_w
        if suf_s != suf_w:
            reasons.append(f"suffix_tokens_differ_{tm}")

    s, w = pre["strong"], pre["weak"]
    first_div = next((i for i in range(min(len(s), len(w))) if s[i] != w[i]), None)
    if first_div is None and len(s) != len(w):
        first_div = min(len(s), len(w))
    a["first_divergence_pos"] = first_div
    if first_div is None:
        reasons.append("strong_weak_prefix_tokens_identical")
    a["prefix_len_equal"] = len(s) == len(w)
    a["last_site_same_abs_pos"] = len(s) == len(w)
    a["last_site_same_token"] = bool(s and w and s[-1] == w[-1])
    a["tok_reject"] = ";".join(reasons) if reasons else None
    return a, seqs, cand


def choose_rand_position(s, w, first_div, rng, special_ids, allow_identical_past):
    """Earlier position p shared by the pair: s[p] == w[p] at the same absolute index,
    p < min(len(s), len(w)) - 1 (strictly before both last prefix tokens), not a special
    token, and p >= first divergence (non-identical causal past) when possible."""
    hi = min(len(s), len(w)) - 1
    same = [p for p in range(hi) if s[p] == w[p] and s[p] not in special_ids]
    fd = first_div if first_div is not None else hi
    nonid = [p for p in same if p >= fd]
    info = {"rand_n_candidates_nonidentical_past": len(nonid),
            "rand_n_candidates_any": len(same)}
    if nonid:
        p, ident = rng.choice(nonid), False
    elif same and allow_identical_past:
        p, ident = rng.choice(same), True
    else:
        return None, info
    info["rand_identical_past"] = ident
    return p, info


# --------------------------------------------------------------------------- environment
def environment_info(model, tok, device, dtype):
    import transformers
    env = {
        "python": sys.version, "platform": platform.platform(), "hostname": socket.gethostname(),
        "torch": torch.__version__, "transformers": transformers.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda, "cudnn": torch.backends.cudnn.version()
        if torch.backends.cudnn.is_available() else None,
        "device": str(device), "dtype": str(dtype),
        "HF_HUB_OFFLINE": os.environ.get("HF_HUB_OFFLINE"),
    }
    try:
        import tokenizers
        env["tokenizers"] = tokenizers.__version__
    except Exception:  # noqa: BLE001
        pass
    try:
        import numpy
        env["numpy"] = numpy.__version__
    except Exception:  # noqa: BLE001
        pass
    if torch.cuda.is_available():
        env["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    env["tokenizer_class"] = type(tok).__name__
    env["tokenizer_len"] = len(tok)
    env["bos_token_id"] = tok.bos_token_id
    if model is not None:
        cfg = model.config
        env["model_class"] = type(model).__name__
        env["model_type"] = getattr(cfg, "model_type", None)
        env["model_name_or_path"] = getattr(cfg, "_name_or_path", None)
        env["n_params"] = sum(p.numel() for p in model.parameters())
        env["attn_implementation"] = getattr(cfg, "_attn_implementation", None)
        try:
            env["model_config"] = cfg.to_dict()
        except Exception:  # noqa: BLE001
            env["model_config"] = str(cfg)
    return env


# --------------------------------------------------------------------------- main experiment
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="local path or (already cached) hub id")
    p.add_argument("--stimuli", required=True, help="JSONL with id,family,A,B,strong,weak,suffix")
    p.add_argument("--out", required=True, help="output directory (created)")
    p.add_argument("--min-strong-pa", type=float, default=0.1)
    p.add_argument("--max-strong-rank", type=int, default=5)
    p.add_argument("--min-ratio", type=float, default=2.0, help="strong_pA / weak_pA")
    p.add_argument("--require-equal-prefix-len", action="store_true",
                   help="reject items whose strong/weak prefixes differ in token length "
                        "(guarantees the 'last' site is the same absolute position)")
    p.add_argument("--sites", default="last,rand", help="comma list from {last,rand}")
    p.add_argument("--layers", default="all", help="'all' or comma list of layer indices")
    p.add_argument("--layer-batch", type=int, default=8,
                   help="patched layers per forward (batched rows); 1 = every forward batch-1")
    p.add_argument("--sanity-items", type=int, default=3,
                   help="run identity/transplant checks on first N eligible items (-1 = all)")
    p.add_argument("--identity-tol", type=float, default=1e-4,
                   help="max |logit diff| for identity check vs same-shape unpatched forward")
    p.add_argument("--transplant-tol", type=float, default=None,
                   help="max |logit diff| for transplant check (default: 1e-3 fp32, 0.25 half)")
    p.add_argument("--no-identical-past-fallback", action="store_true",
                   help="skip rand site instead of falling back to an identical-past position")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--limit", type=int, default=None, help="only first N stimuli lines")
    p.add_argument("--device", default="auto")
    p.add_argument("--device-map", default=None, help="e.g. 'auto' for multi-GPU sharding")
    p.add_argument("--dtype", default="auto", help="auto|bfloat16|float16|float32")
    p.add_argument("--attn-impl", default=None, help="eager|sdpa|flash_attention_2 (default: HF)")
    p.add_argument("--no-special-tokens", action="store_true",
                   help="tokenize prompts without BOS/special tokens")
    p.add_argument("--trust-remote-code", action="store_true")
    p.add_argument("--tokenizer-only", action="store_true",
                   help="dry run: tokenization audit only, no model forward passes")
    p.add_argument("--fail-fast", action="store_true")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    t0 = time.time()
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    sites = [s.strip() for s in args.sites.split(",") if s.strip()]
    for s in sites:
        if s not in ("last", "rand"):
            raise SystemExit(f"unknown site {s!r}")
    add_special = not args.no_special_tokens

    log(f"loading tokenizer/model from {args.model} (offline)")
    model, tok, device, dtype = load_model_and_tokenizer(args)
    special_ids = set(tok.all_special_ids or [])

    if model is not None:
        kv_modules = find_kv_modules(model)
        n_layers = len(kv_modules)
        hooks = KVHooks(kv_modules)
        runner = Runner(model, hooks, device if not args.device_map else None)
        layers = list(range(n_layers)) if args.layers == "all" else \
            [int(x) for x in args.layers.split(",") if x.strip()]
        for li in layers:
            if not 0 <= li < n_layers:
                raise SystemExit(f"layer {li} out of range (n_layers={n_layers})")
        half = dtype in (torch.float16, torch.bfloat16)
        transplant_tol = args.transplant_tol if args.transplant_tol is not None else (0.25 if half else 1e-3)
    else:
        kv_modules, n_layers, layers, hooks, runner, transplant_tol = [], None, [], None, None, None

    manifest = {
        "script": os.path.abspath(__file__), "script_version": SCRIPT_VERSION,
        "script_sha256": sha256_file(os.path.abspath(__file__)),
        "argv": sys.argv, "args": vars(args),
        "started": _dt.datetime.now().isoformat(timespec="seconds"),
        "stimuli_sha256": sha256_file(args.stimuli),
        "environment": environment_info(model, tok, device, dtype),
        "n_layers": n_layers, "layers_patched": layers, "sites": sites,
        "kv_module_names": [n for n, _, _ in kv_modules],
        "logits_to_keep_kw": runner.keep_kw if runner else None,
        "transplant_tol": transplant_tol,
        "notes": {
            "patch_point": "forward hooks replace the OUTPUT of self_attn.k_proj and self_attn.v_proj "
                           "(incl. bias) of one layer at one position: raw projections before any "
                           "k_norm (Qwen3) and before RoPE, so the recipient's own position rotation "
                           "is applied to the transplanted key. Residual stream and all other layers "
                           "are untouched; only later query positions reading layer L's KV are affected.",
            "donor": "weak full prompt (same truth/suffix). Because attention is causal, the donor KV at "
                     "prefix positions depends only on the weak prefix.",
            "last_site_positions": "recipient = len(strong_prefix_ids)-1, donor = len(weak_prefix_ids)-1. "
                                   "These are the same absolute position iff prefix_len_equal; otherwise "
                                   "the pre-RoPE content is moved to the recipient's index (flag "
                                   "last_site_same_abs_pos). Use --require-equal-prefix-len to enforce.",
            "rand_site_positions": "same absolute index p in both prompts with identical token id, "
                                   "p < min(len_s,len_w)-1, not a special token, p >= first divergence "
                                   "(non-identical causal past) if any such p exists, else fallback "
                                   "flagged rand_identical_past=True. RNG = sha256(f'{seed}|{id}').",
            "measurement": "all logits/logps are at the LAST token of the full prompt (prefix+suffix), "
                           "candidates = the single context token ids for ' '+A and ' '+B. "
                           "Preselection logps are at the last PREFIX token (prefix-only forwards).",
            "batching": "patched rows are run --layer-batch at a time (one patched layer per batch row); "
                        "baselines are batch-1. sanity.batch_vs_single_* quantifies that numeric noise.",
        },
    }
    with open(os.path.join(args.out, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(dict(manifest, status="running"), f, indent=2, ensure_ascii=False, default=str)

    items_w = JsonlCsvWriter(os.path.join(args.out, "items"))
    res_w = JsonlCsvWriter(os.path.join(args.out, "results"))
    san_w = JsonlCsvWriter(os.path.join(args.out, "sanity"))
    prm_fh = open(os.path.join(args.out, "prompts.jsonl"), "w", encoding="utf-8")

    raw = load_stimuli(args.stimuli)
    if args.limit is not None:
        raw = raw[: args.limit]
    log(f"{len(raw)} stimulus lines; layers={len(layers)} sites={sites}")

    seen_ids = set()
    counts = collections.Counter()
    n_sanity_done = 0
    sanity_fail = 0
    log_ratio_min = math.log(args.min_ratio) if args.min_ratio > 0 else -math.inf

    for idx, d in enumerate(raw):
        item = {"item_index": idx, "line": d.get("_line"), "id": d.get("id"), "family": d.get("family"),
                "A": d.get("A"), "B": d.get("B")}
        reasons = []
        try:
            v = validate_item(d, seen_ids)
            if v:
                reasons.append(v)
                raise _Reject()
            seen_ids.add(d["id"])
            aud, seqs, cand = audit_tokenization(d, tok, add_special)
            item.update(aud)
            for (cond, kind), ids in seqs.items():
                text = d[cond] if kind == "prefix" else d[cond] + fill(d["suffix"], d["A" if kind == "aligned" else "B"])
                prm_fh.write(json.dumps({
                    "prompt_key": f"{d['id']}|{cond}|{kind}", "id": d["id"], "condition": cond,
                    "kind": kind, "text": text, "input_ids": ids,
                    "prefix_len": len(seqs[(cond, "prefix")]),
                    "add_special_tokens": add_special}, ensure_ascii=False) + "\n")
            prm_fh.flush()
            if aud["tok_reject"]:
                reasons.extend(aud["tok_reject"].split(";"))
            if args.require_equal_prefix_len and not aud["prefix_len_equal"]:
                reasons.append("prefix_len_unequal")
            if model is None or "A" not in cand or "B" not in cand:
                raise _Reject()

            # ---- stage 1: prefix-only measurements
            a_id, b_id = cand["A"], cand["B"]
            pm = {}
            for cond in ("strong", "weak"):
                lg = runner.last_logits(torch.tensor([seqs[(cond, "prefix")]]))
                m = measure_rows(lg, a_id, b_id, tok)[0]
                pm[cond] = m
                for k in ("logp_A", "logp_B", "p_A", "p_B", "rank_A", "rank_B", "greedy_id", "greedy_token"):
                    item[f"prefix_{cond}_{k}"] = m[k]
            s_lpa, w_lpa = pm["strong"]["logp_A"], pm["weak"]["logp_A"]
            item["strong_pA"], item["strong_rankA"], item["weak_pA"] = pm["strong"]["p_A"], pm["strong"]["rank_A"], pm["weak"]["p_A"]
            item["log_ratio_strong_weak_pA"] = fnum(s_lpa - w_lpa)
            item["ratio_strong_weak_pA"] = fnum(math.exp(min(s_lpa - w_lpa, 700.0)))
            item["pass_strong_pA"] = pm["strong"]["p_A"] >= args.min_strong_pa
            item["pass_strong_rank"] = pm["strong"]["rank_A"] <= args.max_strong_rank
            item["pass_ratio"] = (s_lpa - w_lpa) >= log_ratio_min
            for key in ("pass_strong_pA", "pass_strong_rank", "pass_ratio"):
                if not item[key]:
                    reasons.append(key.replace("pass_", "fail_"))
            if reasons:
                raise _Reject()

            # ---- stage 2: eligible
            item["eligible"] = True
            counts["eligible"] += 1
            do_sanity = args.sanity_items < 0 or n_sanity_done < args.sanity_items
            rng = item_rng(args.seed, d["id"])
            s_pre, w_pre = seqs[("strong", "prefix")], seqs[("weak", "prefix")]
            site_pos = {}
            if "last" in sites:
                site_pos["last"] = (len(s_pre) - 1, len(w_pre) - 1, {})
            if "rand" in sites:
                p, info = choose_rand_position(s_pre, w_pre, aud["first_divergence_pos"], rng,
                                               special_ids, not args.no_identical_past_fallback)
                item.update(info)
                item["rand_pos"] = p
                if p is None:
                    item["rand_skipped_reason"] = "no_shared_same_token_position"
                else:
                    site_pos["rand"] = (p, p, info)

            base_common = {"id": d["id"], "family": d["family"], "A": d["A"], "B": d["B"],
                           "A_id": a_id, "B_id": b_id,
                           "strong_prefix_len": len(s_pre), "weak_prefix_len": len(w_pre)}
            for tm, tkey in TRUTH_MODES:
                S, W = seqs[("strong", tm)], seqs[("weak", tm)]
                St, Wt = torch.tensor([S]), torch.tensor([W])
                lg_s = runner.last_logits(St, mode="capture")
                cache_s = hooks.cache
                lg_w = runner.last_logits(Wt, mode="capture")
                cache_w = hooks.cache
                tcommon = dict(base_common, truth_mode=tm, truth=d[tkey])
                for cond, lg, ids in (("strong", lg_s, S), ("weak", lg_w, W)):
                    m = measure_rows(lg, a_id, b_id, tok)[0]
                    res_w.write(dict(tcommon, prompt_condition=cond, run_type="baseline", site="none",
                                     layer=-1, recipient_pos=None, donor_pos=None, batch_size=1,
                                     seq_len=len(ids), prompt_key=f"{d['id']}|{cond}|{tm}",
                                     donor_prompt_key=None, **m))

                for site, (rpos, dpos, info) in site_pos.items():
                    same_tok = S[rpos] == W[dpos]
                    for c0 in range(0, len(layers), args.layer_batch):
                        chunk = layers[c0: c0 + args.layer_batch]
                        plan = collections.defaultdict(list)
                        dk = {}
                        for j, li in enumerate(chunk):
                            kv = {"k": cache_w[(li, "k")][dpos], "v": cache_w[(li, "v")][dpos]}
                            plan[li].append((j, rpos, kv))
                            dk[li] = tuple(
                                fnum((kv[w] - cache_s[(li, w)][rpos]).float().norm()
                                     / cache_s[(li, w)][rpos].float().norm().clamp_min(1e-12))
                                for w in ("k", "v"))
                        lg = runner.last_logits(St.repeat(len(chunk), 1), mode="patch", plan=plan)
                        for j, li in enumerate(chunk):
                            if hooks.applied[(li, "k")] != 1 or hooks.applied[(li, "v")] != 1:
                                raise RuntimeError(f"patch hook did not fire exactly once at layer {li}")
                        for j, m in enumerate(measure_rows(lg, a_id, b_id, tok)):
                            li = chunk[j]
                            res_w.write(dict(
                                tcommon, prompt_condition="strong", run_type="patch", site=site, layer=li,
                                recipient_pos=rpos, donor_pos=dpos, same_abs_pos=rpos == dpos,
                                same_token_at_site=same_tok,
                                rand_identical_past=info.get("rand_identical_past") if site == "rand" else None,
                                k_rel_delta=dk[li][0], v_rel_delta=dk[li][1],
                                batch_size=len(chunk), seq_len=len(S),
                                prompt_key=f"{d['id']}|strong|{tm}", donor_prompt_key=f"{d['id']}|weak|{tm}",
                                **m))

                if do_sanity:
                    sanity_fail += run_sanity(runner, hooks, args, layers, d, tm, St, lg_s, lg_w,
                                              cache_s, cache_w, s_pre, w_pre, transplant_tol, san_w)
            if do_sanity:
                n_sanity_done += 1
        except _Reject:
            pass
        except Exception as e:  # noqa: BLE001
            item["error"] = f"{type(e).__name__}: {e}"
            counts["runtime_error"] += 1
            log(f"item {item.get('id')}: ERROR {item['error']}")
            if args.fail_fast:
                raise
            traceback.print_exc(file=sys.stderr)
        if model is None:
            item["eligible"] = None if not reasons else False  # tokenizer-only: unknown
        elif item.get("eligible") is not True:
            item["eligible"] = False
        item["completed"] = bool(item["eligible"]) and "error" not in item
        item["reject_reasons"] = ";".join(reasons) if reasons else None
        for r in reasons:
            counts["reject:" + r.split(":")[0].split("(")[0]] += 1
        items_w.write(item)
        log(f"[{idx + 1}/{len(raw)}] id={item.get('id')} eligible={item['eligible']} "
            f"strong_pA={item.get('strong_pA')} weak_pA={item.get('weak_pA')} "
            f"{'reasons=' + item['reject_reasons'] if item['reject_reasons'] else ''}")

    items_w.close()
    res_w.close()
    san_w.close()
    prm_fh.close()
    if hooks:
        hooks.remove()
    manifest.update(status="complete", finished=_dt.datetime.now().isoformat(timespec="seconds"),
                    runtime_sec=round(time.time() - t0, 2), n_items=len(raw),
                    counts=dict(counts), n_forward=runner.n_forward if runner else 0,
                    n_result_rows=len(res_w.rows), n_sanity_items=n_sanity_done,
                    n_sanity_failures=sanity_fail,
                    files={"items": "items.jsonl/.csv", "results": "results.jsonl/.csv",
                           "sanity": "sanity.jsonl/.csv", "prompts": "prompts.jsonl"})
    with open(os.path.join(args.out, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False, default=str)
    log(f"done: {len(raw)} items, {counts.get('eligible', 0)} eligible, {len(res_w.rows)} result rows, "
        f"sanity failures={sanity_fail}, {manifest['runtime_sec']}s -> {args.out}")
    return 0 if sanity_fail == 0 else 3


class _Reject(Exception):
    pass


def run_sanity(runner, hooks, args, layers, d, tm, St, lg_s, lg_w, cache_s, cache_w,
               s_pre, w_pre, transplant_tol, san_w):
    """Identity (all layers, 'last' site, same batch shapes) + full-prefix transplant."""
    fails = 0
    rpos = len(s_pre) - 1
    for c0 in range(0, len(layers), args.layer_batch):
        chunk = layers[c0: c0 + args.layer_batch]
        batch = St.repeat(len(chunk), 1)
        ref = runner.last_logits(batch)  # unpatched, same shape
        plan = collections.defaultdict(list)
        for j, li in enumerate(chunk):
            plan[li].append((j, rpos, {"k": cache_s[(li, "k")][rpos], "v": cache_s[(li, "v")][rpos]}))
        lg = runner.last_logits(batch, mode="patch", plan=plan)
        for j, li in enumerate(chunk):
            diff = float((lg[j] - ref[j]).abs().max())
            bvs = float((ref[j] - lg_s[0]).abs().max())
            ok = diff <= args.identity_tol and int(lg[j].argmax()) == int(ref[j].argmax())
            fails += 0 if ok else 1
            san_w.write({"id": d["id"], "truth_mode": tm, "check": "identity_self_patch", "site": "last",
                         "layer": li, "recipient_pos": rpos, "batch_size": len(chunk),
                         "max_abs_logit_diff": diff, "tol": args.identity_tol,
                         "batch_vs_single_max_abs_logit_diff": bvs, "pass": ok})
    if len(s_pre) == len(w_pre):
        pos = torch.arange(len(s_pre))
        plan = {li: [(0, pos, {"k": cache_w[(li, "k")][: len(w_pre)], "v": cache_w[(li, "v")][: len(w_pre)]})]
                for li in range(len(hooks.handles) // 2)}
        lg = runner.last_logits(St, mode="patch", plan=plan)
        diff = float((lg[0] - lg_w[0]).abs().max())
        base_gap = float((lg_s[0] - lg_w[0]).abs().max())
        ok = diff <= transplant_tol and int(lg[0].argmax()) == int(lg_w[0].argmax())
        fails += 0 if ok else 1
        san_w.write({"id": d["id"], "truth_mode": tm, "check": "full_prefix_transplant_equals_weak",
                     "site": "all_prefix", "layer": "all", "batch_size": 1,
                     "max_abs_logit_diff": diff, "tol": transplant_tol,
                     "strong_vs_weak_baseline_max_abs_logit_diff": base_gap, "pass": ok})
    else:
        san_w.write({"id": d["id"], "truth_mode": tm, "check": "full_prefix_transplant_equals_weak",
                     "pass": None, "skipped": "prefix_len_unequal"})
    return fails


if __name__ == "__main__":
    sys.exit(main())
