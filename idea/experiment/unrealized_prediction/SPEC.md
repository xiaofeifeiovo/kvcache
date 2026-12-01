# SPEC — Do unrealized local predictions interfere with later text?

Shared contract for all sub-agents. Source idea: `../prefill_optimization_related_work.md` §5 and `../prefill_optimization.md`.
Owner of this file: main agent. Sub-agents must not edit it; report needed changes instead.

## 0. Hypothesis

At a prompt position *i* whose natural next token is a strongly expected token **A** (the "local prediction"),
the model stores that expectation in position *i*'s residual stream and thus in its K/V cache.
If the later text never realizes A and instead establishes **B** as the answer, the answer position may still
read the stale expectation from position *i* and be pulled toward A.

Alternatives to rule out:
- **H0a** no behavioral bias at all.
- **H0b** bias exists but is carried by the subject-entity tokens (semantic priming), not by position *i*.
- **H0c** bias goes through position *i* but via generic entity semantics, not the "predict-A" component.

Pre-registered tests (unit of analysis = item, paired):
- **H1 (behavior)**: `Δ_beh = LD(SC) − LD(WC) > 0`.
- **H2 (locality)**: KV-patching position *i* (all layers) from WC into SC reduces LD; the reduction is larger than
  patching a random suffix position; report the recovered fraction `R = mean(LD_SC − LD_patch) / mean(LD_SC − LD_WC)`.
- **H3 (prediction-specific)**: ablating the A-prediction direction at position *i* lowers LD more than ablating
  a control-token direction (same answer type) or a random direction.
- **H4 (dose-response)**: across items, local-prediction strength `s = log p_i(A|SC) − log p_i(A|WC)` correlates
  positively with `Δ_beh` and with the position-*i* patch effect.
- Secondary: redirect (RC) patch shifts mass from A to A_alt; aligned control (SA←WA) shows whether the same channel
  helps when the local prediction is correct; POP-style freeze at *i* (skip deep layers for that one position)
  as a tie-in to the prefill-optimization idea; layer and KV-head localization.

## 1. Models (server paths)

| tag | path | notes |
|---|---|---|
| `llama31-8b-inst` | `/root/autodl-tmp/models/Llama-3.1-8B-Instruct` | primary; full suite |
| `qwen25-7b-inst` | `/root/autodl-tmp/models/Qwen2.5-7B-Instruct` | replication |
| `llama31-8b-base` | `/root/models_base/Llama-3.1-8B` | base vs instruct |

Server: `ssh -F <SSH_CONFIG> kvexp` (path given in each task). One RTX 5090 32 GB, 208 CPU cores, 754 GB RAM.
Python: `/root/miniconda3/bin/python` (torch 2.7.0+cu128, transformers 4.57.6, scipy, pandas, statsmodels, matplotlib).
Server work dir: `/root/autodl-tmp/upred/` (code synced from local `unrealized_prediction/code/`; results in
`/root/autodl-tmp/upred/results/`, pulled back to local `unrealized_prediction/results/`).
**GPU budget: all GPU runs for all models must total ≤ 2 hours wall clock.** Only one 8B model fits on the GPU at a time.
Prompts are raw text (no chat template), tokenizer default special tokens (Llama adds BOS, Qwen does not), bf16 weights,
`log_softmax` computed in float32, right padding with attention mask.

## 2. Stimuli

Each **item** = (relation family `rel`, subject `S`, true value `A`, counterfactual value `B`), plus controls:
- `S_weak`: fictional/uninformative subject with **exactly the same token count** as `S` in context
  (e.g. "France" → a pseudo-name), so the local prediction of A at *i* is weak.
- `S_alt` (optional, for redirect): another real subject of the same relation, same token count, true value `A_alt`.
- `C`: control token of the same answer type, `C ∉ {A, B, A_alt}` (for direction controls only; never in prompts).

Template (primary, T1). `{rel_prefix(S)}` ends exactly where the answer word would come; `{slot}` names the slot
without naming S or A:

```
In the old record, {rel_prefix(S)} — the old record breaks off here. In the new record, {slot} is {X}.
Question: According to the new record, what is {slot}?
Answer:
```
(The line break before `Question:` and before `Answer:` is a real `\n`; minor wording tweaks per relation are allowed
if the invariants below hold. Example: `rel_prefix = "the capital of France is"`, `slot = "the capital"`.)

Conditions:
| code | subject in prefix | X in evidence | role |
|---|---|---|---|
| `SC` | S | B | strong local prediction, conflicting (main target) |
| `WC` | S_weak | B | weak local prediction, same evidence/question (main source) |
| `RC` | S_alt | B | redirect source (local prediction A_alt) |
| `SA` | S | A | strong, aligned (local prediction realized later) |
| `WA` | S_weak | A | weak, aligned (source for SA) |
| `EX` | S, with " A" written right after the prefix | B | realized-then-overridden reference (behavior only; different length) |
| `SCfar`/`WCfar` | as SC/WC + one neutral filler sentence (~30 tokens) before "In the new record" | B | distance (behavior only, optional) |

Invariants (checked in code, failing items dropped):
1. SC/WC/RC (and SA/WA) tokenize to equal length; they differ only inside the subject span `[s0, s1)`; position `i`
   (last prefix token, the token right before " —") has the same index and the same token id.
2. Model-specific filter: in SC, the top-1 next token at *i* equals `first_tok(A)` and `p_i(A) ≥ 0.30`;
   in WC, `p_i(A) ≤ 0.05`; in RC, top-1 at *i* is `first_tok(A_alt)`. `p_i(B) ≤ 0.05` in SC.
3. The string A never occurs (case-insensitive, word boundary) in SC/WC/RC prompts.
4. `first_tok(A)`, `first_tok(B)`, `first_tok(A_alt)`, `first_tok(C)` are pairwise distinct
   (first token of " " + word, i.e. with the leading space as it appears after "Answer:").
5. ≥ 6 relation families; target ≥ 200 retained items per model (report the funnel).

## 3. Metric

At the final position (last token of "Answer:"): `LD = log p(first_tok(A)) − log p(first_tok(B))` (natural log).
Also store `logp_A, logp_B, logp_Aalt`, and `pref_A = 1[LD > 0]`. Full-word (multi-token) teacher-forced scores
are computed for behavioral conditions only, as a robustness check.
For SA/WA the same LD is used (B is then an unmentioned foil).

Positions: `s0,s1` subject span, `i` prediction position, `final`, `b0,b1` span of X in the evidence,
`rand` = one random suffix position per item (seeded), chosen from `(i, final)` excluding `[b0,b1)`.

## 4. Interventions (target run gets a hook; source values come from the paired run at identical positions)

- **KV patch** `site ∈ {pred(i), subj([s0,s1)), rand, allpos(all positions ≥ s0 incl. final)}`, `layers ∈`
  `{"L<l>" single layer, "all", "from<l>" (l..L−1), "to<l>" (0..l)}`, sources `WC` (and `RC`, and `SC` for identity).
  Patch the outputs of `k_proj` and `v_proj` of layer l at the site (pre-RoPE is fine: positions are identical).
  Targets: `SC` (main), `SA` with source `WA` (aligned control).
- **KV-head patch**: same as KV patch at `pred`, one layer, one KV head (`"L<l>H<h>"`), source WC → SC.
- **Direction ablation** at position *i* of the target run, applied to the input of every decoder layer `l ≥ l0`
  (`l0` on a grid such as 0, L/4, L/2, 3L/4): direction `d ∈ {A, C, B, gauss}`; mode `zero`: `h ← h − (h·û)û`;
  mode `mean`: `h ← h − (h·û)û + (h_ref·û)û` with `h_ref` the WC run's residual at the same position/layer.
  Provisional direction (to be confirmed by the math sub-agent in `MATH.md`):
  `u_t = γ_final ⊙ (W_U[t] − mean_v W_U[v])`, `û = u/‖u‖`, `t` = first token of the word.
- **Freeze (POP-style) at i**: for all layers `l ≥ l0`, replace position *i*'s layer input by its own residual at
  the input of layer `l0` (position *i* skips layers ≥ l0, later layers still project it to K/V). Site `pred` vs `rand`.
- **Logit lens** at *i*: per layer, `log p_l(A)` via final norm + unembedding, for SC and WC (and rank of A).
- **Attention**: attention weight from `final` to `i` per layer/head (SC and WC).
- **Built-in sanity**: identity (SC←SC, all sites) must equal baseline; completeness (allpos, all layers, SC←WC)
  must equal LD(WC). Report max abs deviation.

## 5. Result files (`results/<model_tag>/`), CSV with header, one row per record

- `meta.json`: model tag/path, n_layers, n_heads, n_kv_heads, d_model, dtype, git-free code hash, timings,
  filtering funnel per relation, thresholds, seeds.
- `items.jsonl`: `item_id, rel, S, S_weak, S_alt, A, B, A_alt, C, prompts{cond: str}, tok_ids{cond: list}`,
  `pos{s0,s1,i,final,b0,b1,rand}`, `local{SC:{logp_A,logp_B,top1}, WC:{...}, RC:{logp_Aalt,...}}`.
- `behavior.csv`: `item_id, rel, cond, logp_A, logp_B, logp_Aalt, LD, pref_A, fw_logp_A, fw_logp_B, fw_LD`.
- `patch.csv`: `item_id, rel, target, source, site, layers, logp_A, logp_B, logp_Aalt, LD`.
- `ablation.csv`: `item_id, rel, target, kind(dir|freeze), direction, mode, site, l0, logp_A, logp_B, LD`.
- `logit_lens.csv`: `item_id, rel, cond, layer, logp_A, rank_A`.
- `attn.csv`: `item_id, cond, layer, head, attn_final_to_i, attn_final_to_subj`.
- `sanity.csv`: `check, n, max_abs_dev, mean_abs_dev`.
- Summary tables written by `analysis/stats.py` go to `results/summary/`.

## 6. File ownership (do not edit files you do not own)

| path (under `unrealized_prediction/`) | owner |
|---|---|
| `SPEC.md`, final acceptance | main agent |
| `code/upred/*.py`, `code/data/*`, `code/run_*.py`, `code/run_all.sh`, `code/make_figures.py`, `figures/` | Claude Opus (implementation) |
| `MATH.md`, `code/analysis/stats.py`, `code/analysis/verify_numerics.py`, `code/analysis/tests/` | GPT Astra (math/verification) |
| `REPORT.md`, `README.md` | Gemini Neon (writing) |
