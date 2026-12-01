# Brief for REPORT.md (main agent → writing agent)

All numbers below come from `results/summary/*.csv`, `results/summary/hypothesis_tests.json`,
`results/<tag>/verify_numerics.json`, `results/RUN_NOTES.md`. Units: nats (natural log). CI = 95% item bootstrap
(10k) unless marked "family" (relation-family cluster bootstrap). Models: llama-inst = Llama-3.1-8B-Instruct,
qwen = Qwen2.5-7B-Instruct, llama-base = Llama-3.1-8B. Order in triples below is always (llama-inst / qwen / llama-base).

## Setup facts (as actually run)
- Items retained: 627 / 684 / 661 (RC subset 614 / 671 / 648). 10 relation families, 8 with ≥ 39 items per model
  (currency and object_color nearly all filtered out for the Llamas). Funnel per relation: RUN_NOTES "Item funnel".
- Real example (llama-inst, item language_*): SC = `In the old record, the official language of Chile is — the old record
  breaks off here. In the new record, the official language is Icelandic.\nQuestion: According to the new record, what is
  the official language?\nAnswer:`; WC replaces "Chile" with pseudo-name "Zem"; RC uses "Mali" (A_alt = French);
  SA/WA put "Spanish" (=A) in the evidence; EX = SC with " Spanish" written right after "is";
  SCfar/WCfar insert a 28-token neutral filler sentence before "In the new record". A = Spanish, B = Icelandic, C = Japanese.
- GPU: 50.7 min main runs + 8.9 min mediation follow-up = 59.6 min of the 120-min budget (one RTX 5090).
- Deviations from SPEC (all documented in RUN_NOTES): fp32 unembedding readout (bf16 lm_head quantizes logits to ~1/8 nat);
  `subj` all-layer patch is mathematically identical to the full WC run, so the informative H0b control is
  `subj_keepi` (subject K/V from WC with i's K/V held at SC); reverse patches SC→WC added; RC optional per item;
  stricter A-absence check (A's first token id absent from the prompt ids).
- Answers to the open questions left in the draft:
  1. Primary test per endpoint = two-sided paired t-test; 95% item-bootstrap CI (10k, seed 0); Holm across the 3 models;
     Wilcoxon, sign test and relation-family cluster bootstrap are sensitivity analyses (MATH.md "Pre-registered decisions").
  2. H3 primary = zero mode, l0 = 0, both contrasts E_A − E_C and E_A − E_gauss must pass.
  3. H4 = Spearman ρ (bootstrap with re-ranking).
  4. All three models ran the identical full suite (incl. KV-head patch, redirect, aligned, freeze, attention).
  5. EX keeps the break sentence verbatim: `...of Chile is Spanish — the old record breaks off here. ...`.
  6. Items without a valid S_alt are excluded only from the RC analyses, not from the item set.
  7. Gaussian control: one direction per item (seed = crc32(item_id)), shared across layers, unit-normalized.
  8. attn_final_to_subj = sum of attention weights over the subject span [s0, s1).
- Final direction formula (MATH.md, confirmed): û_t = normalize(γ_final ⊙ (W_U[t] − mean_v W_U[v])), t = first token of
  " "+answer; removing it is the minimum-norm change that zeroes the uniformly-centred logit of t. Untied embeddings in all 3.

## Pre-registered verdicts (hypothesis_tests.json): H1, H2, H3, H4 = "supported" for all 3 models.
Important nuance — statistical support ≠ large effect; the report must state magnitudes (below).

## Main numbers
1. Behavior (H1). Δ_beh = LD(SC) − LD(WC): 5.57 [5.40, 5.74] / 3.97 [3.73, 4.21] / 5.60 [5.44, 5.75]; Δ>0 in 100% / 95% / 100% of
   items. Full-word scoring: 6.44 / 4.94 / 6.27. Mean LD by condition (llama-inst / qwen / llama-base):
   SC −5.75 / −14.33 / −3.05; WC −11.33 / −18.29 / −8.65; EX −4.41 / −9.88 / −1.41; RC −10.37 / −17.03 / −7.42;
   SA 12.39 / 18.88 / 9.89; WA 11.73 / 18.95 / 9.17; SCfar −7.19 / −14.58 / −2.22; WCfar −11.39 / −18.30 / −6.88.
   Share of items preferring A (LD > 0): SC 0.3% / 0.6% / 1.5%; EX 0.6% / 0.4% / 5.4%; WC 0%.
   Reading: the unrealized expectation raises log p(A) − log p(B) by 4–5.6 nats (p(A) up by a factor of ~50–270) yet the
   top answer almost never flips in this clean task. In the Llamas the unrealized expectation (SC − WC) is ~80% as large as
   actually writing A and then overriding it (EX − WC = 6.9 / 8.4 / 7.2). Distance: with the filler sentence
   Δ_far = 4.20 / 3.72 / 4.67 (persists).
   CAVEAT: SC vs WC also changes the subject entity (Chile vs Zem) — Δ_beh measures "strong local expectation + entity", which
   is why H2/H3 are needed.
2. Where it flows (H2, F3). All-layer K/V patch WC→SC, recovered fraction R:
   position i: 0.179 [0.169, 0.190] / 0.319 [0.295, 0.343] / 0.110 [0.102, 0.118] (= 1.00 / 1.27 / 0.61 nats);
   random suffix position: 0.015 / 0.033 / 0.004; subject with i held at SC (`subj_keepi`): 0.85 / 0.83 / 0.70;
   allpos = 1.0 (completeness). Reverse SC→WC at i induces 0.150 / 0.172 / 0.298 of Δ_beh (rand 0.013–0.020).
   Family-cluster CI for R_pred: [0.12, 0.23] / [0.15, 0.42] / [0.08, 0.15].
   Reading: position i is a privileged, specific channel (≈10× a random position) but carries a minority (11–32%) of the
   behavioral effect; most of it (70–85%) travels from the subject tokens through other positions → H0b is partly true.
3. Content specificity (F8 left, redirect). RC→SC at i (all layers) increases log p(A_alt) − log p(A) by
   1.30 [1.22, 1.39] / 0.53 [0.45, 0.61] / 1.92 [1.82, 2.02] (rand 0.05–0.09). Position i's K/V carries WHICH answer is
   expected, not just "a strong expectation".
4. Prediction-specific direction (H3, F4). Zero-ablate û_A at i for all layers ≥ 0, minus control:
   E_A − E_C = 0.268 [0.249, 0.287] / 0.064 [0.048, 0.080] / 0.363 [0.339, 0.388]; E_A − E_gauss = 0.266 / 0.045 / 0.363;
   mean mode: 0.200 / 0.042 / 0.267. Controls û_C, û_B, Gaussian ≈ 0. The effect is flat for l0 = 0…24 and drops only
   at l0 = 28 → the A component that matters lives in the last layers.
5. Layer decomposition of position i's effect (F2, F5, layer_decomposition.csv):
   mid window (layers 0..L/2: to16/to14/to16) = 0.72 [0.66, 0.78] / 0.77 [0.66, 0.87] / 0.19 [0.16, 0.23] nats;
   late window (last 4 layers: from28/from24/from28) = 0.270 [0.253, 0.287] / 0.142 [0.127, 0.158] / 0.359 [0.333, 0.386].
   Logit lens at i: log p_l(A) in SC rises only after layer ~15 (Llama) / ~20 (Qwen) and reaches ≈ −0.6 by the last
   layers; WC stays ≈ −9 or below. So the mid-layer part of i's influence precedes any decodable prediction of A
   (likely attribute/entity information gathered at i), while the late part coincides with the explicit prediction.
6. Mediation (F11, mediation.csv; pre-registered in MATH.md "Mediation"). Late-window patch effect with no ablation /
   after ablating û_A / after ablating û_C: llama-inst 0.270 / 0.033 / 0.267; qwen 0.142 / 0.094 / 0.141;
   llama-base 0.359 / 0.048 / 0.355. Mediated fraction M_late = 0.878 [0.838, 0.919] (llama-inst), 0.865 [0.831, 0.902]
   (llama-base), qwen 0.338 [0.291, 0.385]; control M_C ≈ 0.01 in all three. Mid window: M_mid = −0.04 / 0.00 / −0.13
   (not mediated). Pre-registered rule (MATH.md: M_late − M_C lower CI > 0.5 and late − mid lower CI > 0):
   met for llama-inst (0.867 [0.827, 0.909]) and llama-base (0.854 [0.819, 0.891]); NOT met for qwen (0.330 [0.282, 0.379])
   → "mediated" in both Llamas, "partial / not established" in Qwen. Cross-check hypothesis_tests.json → secondary.mediation. Per-item coupling (ablation_patch_coupling.csv): Pearson r(E_A−E_C, E_late) = 0.77 / 0.38 / 0.82,
   r with mid window ≈ 0.12 / 0.16 / −0.08; mean difference (E_A−E_C) − E_late within ±0.02 nats for both Llamas
   (equivalence within ±0.1 holds).
   Reading: in both Llamas the late-layer K/V influence of position i IS the unrealized "predict-A" component (≈ 87–88%
   mediated). Its size: 0.27 nats (4.8% of Δ_beh) in llama-inst, 0.36 nats (6.4%) in llama-base, ≤ 0.14 nats (≤ 3.6%)
   and only partly mediated in Qwen. 0.27 nats ≈ multiplying p(A) by 1.31.
7. KV heads (F7). Same two late KV heads dominate in base and instruct Llama: L30·KVhead6 (R = 0.023 / 0.028 of Δ_beh)
   and L29·KVhead2; llama-inst additionally L9–L12 heads (KV head 6, 3) in the mid window. Qwen: spread (L26H3, L19H3,
   L5H1, L20H0). Single-layer patches are small (≤ 0.035 of Δ each); the effect is distributed.
8. Attention (F10). Mean attention final→i is tiny (≈ 0.003–0.005 averaged over heads) and nearly identical in SC and WC;
   individual heads reach 0.1–0.18 at layers 20–30 (Llama). The influence is not due to more attention to i, but to
   what i's K/V contain.
9. Aligned control (F8 right). SA − WA = +0.65 [0.59, 0.72] / −0.08 [−0.20, 0.05] / +0.73 [0.63, 0.83].
   Patching i WA→SA (all layers): +0.083 [0.067, 0.098] / −0.352 [−0.409, −0.299] / −0.007 [−0.036, 0.022] (rand ≈ 0),
   versus +1.00 / +1.27 / +0.61 for the conflict patch WC→SC → when A is stated later in the context, position i's
   expectation channel is (nearly) redundant; it matters when nothing else in the context supplies A.
10. POP-style freeze at i (F9, freeze.csv). Skipping layers ≥ l0 for position i only reduces LD by ~0.25–0.5 nats for
    l0 ∈ [8, 20] in the Llamas and ~0 for l0 ≥ 24 (by then A is already formed); Qwen larger at small l0. Freezing a random
    suffix position at small l0 *increases* LD in the instruct models (−0.48 llama-inst, −1.71 qwen at l0 = 0): freezing
    disrupts other computation, so the pred−rand contrasts at small l0 overstate the clean effect.
11. Dose–response (H4, F6). Spearman ρ(s, Δ_beh) = 0.29 / 0.35 / 0.48 (family CI excludes 0 in all three);
    ρ(s, E_pred,all) = 0.16 / 0.23 / 0.19 (item CI excludes 0, but family CI crosses 0 → fragile).
12. Heterogeneity: per relation, R_pred ranges from ≈0 (city→country in qwen) to ≈0.5 (capital, antonym in qwen);
    largest A-ablation effects in book_author and capital (Llamas).

## Numerical verification (independent CPU fp32 re-implementation, 20 items/model, `verify_numerics.json`)
- Structural invariants pass (equal lengths, differences only in subject span, same i, A absent, distinct first tokens).
- llama-inst: behavior LD vs GPU bf16 mean |diff| 0.030 (max 0.157), r = 0.99999; pred all-layer patch effect mean |diff|
  0.052, r = 0.996; A-ablation effect mean |diff| 0.036, r = 0.973; identity/completeness exact.
- llama-base: behavior mean |diff| 0.035, r = 0.99999; pred all-layer effect r = 0.998; ablation effect r = 0.92.
- qwen (re-run alone after the first attempt was OOM-killed at load; container RAM limit 96 GB): invariants pass;
  identity exact; behavior LD mean |diff| 0.117 (max 0.352), r = 0.99996; pred all-layer patch effect mean |diff| 0.155,
  r = 0.994; A-ablation effect E_A mean |diff| 0.090, r = 0.78. Qwen's bf16 error is ~3–4× the Llamas'. Its H3 contrast
  (0.064 nats) is of the same order as per-item bf16–fp32 discrepancies, so Qwen's ablation magnitude is approximate;
  the controls û_C / Gaussian, computed under the same bf16 conditions, average ≈ 0, so the A-specific sign is not a
  precision artifact.
- Single-layer patch effects at one layer are tiny (≈0.01–0.03 nats), so their bf16 vs fp32 agreement is low
  (r 0.3–0.9); only aggregate / multi-layer effects are interpreted.
- Built-in GPU sanity: identity ≤ 7e-5 nats, completeness ≤ 9e-5 (one tail item in llama-base: 0.118, batch-shape bf16
  noise). Same sequence alone vs in a large batch differs by up to ~0.6 nats (bf16 kernels), so all comparisons are made
  within the same large-batch regime.

## Overall verdict to convey (main agent's judgment)
The conjecture holds in a narrow, quantitatively modest form:
- YES: an unrealized local next-token expectation is stored in the KV cache of the position that formed it and is read by
  a later answer position, pulling it toward the never-written token. This is causal (patching), content-specific
  (redirect), localized to the last ~4 layers' K/V of that position, and ~88% mediated by the "predict-A" readout
  direction in both Llamas, carried by the same KV heads (L30·h6, L29·h2) in base and instruct.
- BUT: this stale-prediction channel accounts for only ~5–6% of the total bias (≤ 4% in Qwen). Most of the bias comes from
  the subject entity itself (70–85%), and a further mid-layer component of position i that precedes the prediction.
  In this clean task it practically never flips the answer (≤ 1.5% of items), roughly like writing A explicitly.
- For the prefill idea: removing the late-layer computation of prefix positions would remove this channel, but the
  interference it removes is small, and freezing positions also disrupts other computation. Interference reduction is not a
  strong argument for "shallow prefix computation"; the efficiency argument (POP/SwiftKV/YOCO/SPEED) remains primary.
- Not tested / limitations to add: no overt-error regime (harder tasks, weaker evidence, long contexts); raw prompts, no
  chat template; one template; first-token metric (full-word agrees); WC changes the subject entity; unembedding-direction
  is a logit-lens readout (mid-layer representations not captured); three 7–8B models; Qwen shows weaker mediation.
