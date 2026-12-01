# RUN_NOTES — implementation / run log (terse)

## Code
- `code/upred/model_io.py` load (bf16, sdpa, `.eval()`), `first_tok(w)` = first id of `" "+w`.
- `code/upred/runner.py` custom layer loop over `model.model.layers` (HF decoder layers called directly, `attention_mask=None`
  → SDPA `is_causal`; right padding is harmless under a pure causal mask; position ids 0..T−1). Rows whose earliest touched
  layer is l start from the cached clean residual at layer l (exact: an intervention at layer ≥ l cannot change layer-l input).
  KV patch = forward hooks on `k_proj`/`v_proj` outputs (pre-RoPE, incl. Qwen bias), per (row, position, layer, KV-head channel
  slice), sources = recorded `k_proj`/`v_proj` outputs of the paired clean run. Direction ablation / freeze applied to the
  residual entering each decoder layer ≥ l0 at the site. Readout: HF final RMSNorm, then **fp32 unembedding** + fp32
  log_softmax (see deviations).
- `code/upred/directions.py` `prediction_direction(model, token_ids)` = normalize(γ_final ⊙ (W_U[t] − mean_v W_U[v])),
  t = token_ids[0] — identical to MATH.md §Readout direction (checked before the full runs). Gaussian control: per-item seed
  = crc32(item_id), normalized.
- `code/upred/stimuli.py` builder/filter; `code/upred/experiment.py` per-group baselines + caches, intervention rows, logit
  lens, attention; `code/run_model.py` driver + sanity; `code/run_all.sh`; `code/make_figures.py`.
- Data: `code/data/facts.tsv` (981 raw facts, 10 relation families: capital 133, language 133, currency 133, antonym 101,
  book_author 96, landmark_city 93, city_country 90, company_country 80, element_symbol 62, object_color 60),
  `code/data/relations.json` (templates), `code/data/filler.txt` (SCfar/WCfar sentence, ~28 tokens).

## Stimulus construction (per model, tokenizer-specific)
- Template T1 exactly as SPEC §2 (currency evidence "the currency is the {X}"; book_author question "who is the author?").
- A = model's own top-1 at i, accepted if it is first_tok of the listed value or (else) of a unique-first-token value in the
  relation pool (`A_src` = listed|pool in items.jsonl); `p_i(A|SC) ≥ 0.30`.
- Extra invariant (stricter than SPEC): the token id first_tok(A) must not occur anywhere in SC/WC/RC token ids.
- S_weak: random syllable pseudo-phrases (capitalized for proper-noun relations), up to 10 candidates per item whose full-prompt
  tokenization equals SC outside `[s0,s1)` with identical s0,s1,i,b0,b1,final; stage-1 prefix forward for each; keep candidates
  with `p_i(A|WC) ≤ 0.05`, choose the one with the **lowest WC top-1 probability** (most uncertain). WC top-1 prob is stored in
  `items.jsonl local.WC.top1_p`.
- B: seeded shuffle of the relation pool; first_tok(B) ∉ {first_tok(A)}, `p_i(B|SC) ≤ 0.05`, A not a substring of B, SC/WC
  aligned. S_alt (optional; RC only for items that have one): another strong item of the same relation with aligned
  tokenization, first_tok(A_alt) ∉ {A, B}. C: pool value with first token ∉ {A, B, A_alt}.
- rand: seeded uniform over positions in (i, final) excluding [b0, b1); SA family has its own `pos_A.rand`.
- Items are kept even if the model does not follow the new record (no behavioral filtering).

## Suite per item (all models identical unless noted)
- behavior: SC, WC, RC, SA, WA, EX, SCfar, WCfar; first-token LD at final + teacher-forced full-word scores (2 rows/cond).
- patch WC→SC: sites pred, rand: `all`, `L0..L{L−1}`, `from{2,4,..}`, `to{0,2,..}`; subj: `all`, single layers, from/to step 4;
  allpos: `all`, from/to step 4; **extra** site `subj_keepi` (subject K/V from WC while i's K/V are clamped to SC's) `all` and
  from step 4.
- **extra** reverse (sufficiency) patch SC→WC (target WC): pred/rand/allpos `all`, pred single layers.
- identity SC←SC: pred/subj/rand/allpos `all`, pred `L{L/4}`, `L{L/2}`, `L{3L/4}`.
- RC→SC: pred/subj/rand/allpos `all`, pred single layers. WA→SA: pred/subj/rand/allpos `all`, pred single layers.
- KV-head: pred, every layer × every KV head (all three models — it was cheap).
- direction ablation at i: {A, C, B, gauss} × {zero, mean} × l0 ∈ {0,4,…,L−4}. Freeze (POP-style): pred vs rand × same l0 grid.
- logit lens at i (output of each layer): SC, WC, RC (logp_A, rank_A; extra logp_B, logp_Aalt).
- attention final→i and final→subject span, every layer × query head, SC and WC (recomputed from cached layer inputs:
  input_layernorm → q/k proj → RoPE → softmax over 0..final).

## Sanity (sanity.csv per model; tolerances: 0.15 nats for patch identities, 1e-3 for the HF check)
- identity_*: SC←SC patches reproduce baseline LD; completeness: allpos all-layers WC→SC reproduces LD(WC); reverse
  completeness SC→WC reproduces LD(SC); `subj_all_equals_WC` (see note below); runner vs plain HF forward on the same unpadded
  single sequence (SC and WC of the first 12 items) — must match exactly; `local_i_prefix_vs_full*` = stage-1 prefix log p(A)
  vs last-layer lens at i in the full prompt (position alignment check).
- `INFO_batch_shape_noise_single_vs_batched` (informational, not a pass/fail): the same row evaluated alone vs inside a large
  batch differs by up to ~0.6 nats (mean ~0.2) — bf16 GEMM/attention kernels change with batch shape. All reported numbers
  come from large batches (baseline batch ≈ 190 rows; intervention chunks are split into equal-size chunks so there are no
  tiny tail chunks); within that regime identity rows reproduce baselines to < 1e-4 nats.

## Notes / deviations from SPEC
1. Readout uses fp32 unembedding (`final_norm(h).float() @ W_U.float().T`) instead of the bf16 `lm_head` output: the bf16
   logits are quantized to ~1/8 nat at |logit| ≈ 20, which was visible in the pilot. Same readout for all conditions,
   lens layers and the HF check.
2. `subj` with `layers=all` is mathematically identical to the full WC run (only subject embeddings differ between SC and WC;
   patching their K/V at every layer makes every later residual equal to WC's) — confirmed numerically (`subj_all_equals_WC`).
   It is therefore not an informative H0b control; `subj_keepi` and the subj single-layer/from/to profiles were added for that.
3. RC is optional per item (`S_alt` = null when no aligned same-relation subject with a distinct first token exists);
   RC rows exist only for items that have one.
4. Extra rows/columns: target `WC` (reverse patches), site `subj_keepi`, ablation column `logp_Aalt`, behavior columns
   `top1_id, top1_str, top1_p, chk_dev_Brow`, logit-lens columns `logp_B, logp_Aalt`.
5. Item sets differ per model (model-specific filter). currency and object_color yield few items for Llama (model continues
   with " Japanese"/" typically"-style tokens rather than a pool value) — see funnels in meta.json.

## Infrastructure incidents
- 10:40 both Llama HF downloads had died (`ChunkedEncodingError`). Restarted with a resumable retry wrapper
  (`/root/autodl-tmp/upred/dl_retry.sh`, same `dlhf.py`). Llama-inst completed via HF at ~11:02; shards 1–2 were
  cross-checked byte-for-byte (sha256 2b1879f3…, 09d433f6…) against an independent ModelScope download
  (LLM-Research/Meta-Llama-3.1-8B-Instruct) — identical; the ModelScope copy was then deleted.
- Llama-base log showed `DONE` although shards 1 and 3 were missing (HF returned 503 and `snapshot_download` returned the
  partial local dir). First base run therefore failed at load at 10:58 (≈5 s, no GPU work). Shard 2 completed via
  hf-mirror.com (`dl_mirror.sh`, resume of the HF `.incomplete`); shards 1 and 3 from ModelScope
  (`LLM-Research/Meta-Llama-3.1-8B`), sha256 verified equal to the HF etags (f8b9704a…, d8e9504d…) before install
  (`install_base.sh` stopped the mirror loop, removed the stale `.incomplete` files, copied the shards, deleted the ModelScope copy).
- Pilot was run on qwen25-7b-inst (3 short runs, 12/24/24 items) instead of llama31-8b-inst because the Llama weights were
  not available yet; it found two issues that were fixed before any full run (bf16 readout quantization → fp32 unembedding;
  subj all-layer equivalence → `subj_keepi`, reverse patches) and established throughput.

## Commands (server, `/root/autodl-tmp/upred/code`, code synced from local `code/`)
```
python run_model.py --model qwen25-7b-inst  --n_items 900 --out ../results/qwen25-7b-inst  --time_budget_min 25
python run_model.py --model llama31-8b-inst --n_items 900 --out ../results/llama31-8b-inst --time_budget_min 30   # via run_all.sh
python run_model.py --model llama31-8b-base --n_items 900 --out ../results/llama31-8b-base --time_budget_min 30   # via install_base.sh
```
`--n_items 900` ≥ number retained, i.e. every retained item was run (no subsampling). Group size 12 items, max 24k tokens
per forward chunk. Local: `python code/make_figures.py` (n_boot 10000; 2000 for layer / l0 profiles).
Code hash (upred/*.py + run_*.py) identical for all three full runs: 7f0178511175681e.

## GPU wall clock (process wall time incl. model load and stimulus build)
| run | items | intervention rows | build | total |
|---|---|---|---|---|
| pilot qwen ×3 + numerics diagnostic | 12/24/24 | — | — | ≈ 3.0 min |
| failed base load (missing shards) | — | — | — | ≈ 0.1 min |
| qwen25-7b-inst | 684 | 313,540 | 21.9 s | 12.7 min (1.05 s/item) |
| llama31-8b-inst | 627 | 407,082 | 20.5 s | 17.0 min (1.56 s/item) |
| llama31-8b-base | 661 | 429,182 | 21.7 s | 17.9 min (1.56 s/item) |
| **total** | | | | **≈ 50.7 min** (budget 120) |
No GPU process left running at the end (verified `nvidia-smi` 0 MiB).

## Item funnel (kept per relation; full funnel per stage in each meta.json)
| relation | llama-inst | qwen-inst | llama-base |
|---|---|---|---|
| capital | 87 | 116 | 106 |
| language | 119 | 101 | 122 |
| currency | 4 | 43 | 15 |
| landmark_city | 73 | 82 | 79 |
| company_country | 62 | 62 | 51 |
| city_country | 71 | 86 | 74 |
| element_symbol | 52 | 39 | 60 |
| antonym | 75 | 76 | 78 |
| object_color | 1 | 10 | 1 |
| book_author | 83 | 69 | 75 |
| **total (with RC)** | **627 (614)** | **684 (671)** | **661 (648)** |
Main losses: currency (top-1 is e.g. " Japanese" / " Indian", not a pool value) and object_color (top-1 " typically"/" a",
or p(A) < 0.30). 8 families have ≥ 39 items in every model.

## Sanity summary (max |ΔLD| over items)
- llama31-8b-inst: identities ≤ 6.1e-5, completeness 4.5e-5, reverse completeness 6.0e-5, HF exact (0.0).
- qwen25-7b-inst: identities ≤ 6.8e-5, completeness 8.4e-5, reverse completeness 6.8e-5, HF exact (0.0).
- llama31-8b-base: identities ≤ 0.118 (mean ≤ 1.8e-4), completeness 0.055, HF exact (0.0). The max comes from a single item
  (`book_author_074`, the 661st item, alone in the last group → small batches → different bf16 kernels, cf. the
  batch-shape note above); all other base items ≤ 1e-2. All checks pass their tolerance.
- `analysis.stats.summarize` was run on the three result dirs to a scratch directory (n_boot 200) as a schema check: no
  missing-column notes. (results/summary is not written by this agent.)

## Headline numbers (item bootstrap 95% CI, n_boot 10000; R = ratio of paired means)
| | llama31-8b-inst | qwen25-7b-inst | llama31-8b-base |
|---|---|---|---|
| Δ_beh = LD(SC) − LD(WC) | 5.57 [5.40, 5.74] | 3.97 [3.73, 4.21] | 5.60 [5.44, 5.75] |
| fraction items Δ_beh > 0 | 1.00 | 0.95 | 1.00 |
| Δ_beh full-word | 6.44 [6.22, 6.66] | 4.94 [4.64, 5.24] | 6.27 [6.08, 6.45] |
| Δ far (SCfar − WCfar) | 4.20 [4.04, 4.35] | 3.72 [3.49, 3.94] | 4.67 [4.52, 4.81] |
| pref_A in SC (LD > 0) | 0.003 | 0.006 | 0.015 |
| R pred, all layers | 0.179 [0.169, 0.190] | 0.319 [0.295, 0.343] | 0.110 [0.102, 0.118] |
| R rand, all layers | 0.015 [0.010, 0.020] | 0.033 [0.023, 0.042] | 0.004 [0.001, 0.007] |
| R subj_keepi | 0.850 [0.840, 0.860] | 0.828 [0.809, 0.846] | 0.702 [0.690, 0.714] |
| reverse SC→WC pred, frac of Δ | 0.150 [0.140, 0.160] | 0.172 [0.154, 0.191] | 0.298 [0.286, 0.310] |
| ablation zero l0=0: E_A − E_C | 0.268 [0.249, 0.287] | 0.064 [0.048, 0.080] | 0.363 [0.339, 0.388] |
| ablation zero l0=0: E_A − E_gauss | 0.266 [0.247, 0.286] | 0.045 [0.029, 0.061] | 0.363 [0.340, 0.388] |
| freeze l0=0: E_pred / E_rand | 0.70 / −0.48 | 2.06 / −1.71 | 0.98 / 0.21 |
| Spearman ρ(s, Δ_beh); ρ(s, E_pred) | 0.29; 0.16 | 0.35; 0.23 | 0.48; 0.19 |
| aligned WA→SA pred all (nats) | 0.083 [0.067, 0.099] | −0.352 [−0.409, −0.298] | −0.007 [−0.036, 0.022] |
(Numbers computed ad hoc from the CSVs for this log; the authoritative tests are `analysis/stats.py`.)

## Follow-up: mediation factorial (ablation û_A/û_C at i × WC→SC K/V patch windows at i), 2026-11-21 11:50–12:00
Question: is the late-layer part of position i's K/V influence (patch `from{L−4}`) the same thing as the unrealized
"predict-A" component removed by the û_A ablation (whose effect minus the C control ≈ the late-window patch effect for both Llamas)?
- Code: `code/run_mediation.py` (new; reuses `Runner`, `GroupRunner.baseline`, `prediction_direction` unchanged; code hash
  of upred/*.py is unchanged from the main runs). Items read back from `results/<tag>/items.jsonl` (same order, same 12-item
  groups → the baseline batch and its residual / K/V caches are recomputed in exactly the same batch shape;
  check `mediation_baseline_recompute_vs_behavior_SC` = 0.0 for all three models).
- Design per item, target SC: `ablate_dir ∈ {none, A, C}` (zero mode, l0 = 0, position i, same operator and direction
  function as ablation.csv) × `patch_layers ∈ {none, late = from{L−4}, mid = to{L/2}, all}` (WC→SC k_proj/v_proj outputs at
  site pred; Llama: from28 / to16, Qwen: from24 / to14) = 12 rows/item → `results/<tag>/mediation.csv`
  (`ablate_l0` = −1 when `ablate_dir` = none; `patch_site` = none when `patch_layers` = none).
- **Order when both are active:** inside each decoder layer j the ablation first rewrites the residual entering layer j at i
  (h ← h − (h·û)û), then the layer runs and the k_proj/v_proj forward hooks overwrite the K/V at i with the WC run's
  recorded values for the patched layers. Consequence: with `all` layers patched, i's residual cannot reach any other position,
  so A/all and C/all equal none/all exactly (`mediation_INFO_*_all_vs_none_all` = 0.0).
- Batching: all 12 cells of a group (144 rows) start at layer 0 from the cached SC embeddings and run as one batch
  (one batching regime for the whole factorial). The main run started `from{L−4}` rows from the cached layer-(L−4) residual
  in a different bucket; agreement below shows this is within the large-batch noise floor.
- Commands (server, `/root/autodl-tmp/upred/code`; sequential, wrapper `run_mediation_all.sh`, logs `logs/mediation_<tag>.log`):
```
python run_mediation.py --model llama31-8b-inst --results ../results
python run_mediation.py --model qwen25-7b-inst  --results ../results
python run_mediation.py --model llama31-8b-base --results ../results
```
  Local: `python code/make_figures.py` (all figures regenerated; new `F11_mediation.png`).
- GPU wall clock (process, incl. model load): llama31-8b-inst 4.7 min (282 s; model load 64.5 s, slowed by the concurrent
  CPU-bound `verify_numerics` jobs), qwen25-7b-inst 2.4 min (146 s), llama31-8b-base 1.8 min (108 s); **total 8.9 min**
  (follow-up budget 15 min; cumulative GPU ≈ 59.6 min of 120). `nvidia-smi` 0 MiB afterwards.
- Sanity (appended to each `sanity.csv` as `mediation_*`; max |ΔLD| in nats, tolerance 1e-3):

| check | llama-inst | qwen-inst | llama-base (all) | llama-base excl. book_author_074 |
|---|---|---|---|---|
| none/none vs behavior LD(SC) | 6.1e-5 | 6.8e-5 | 0.088 | 5.6e-5 |
| none/late vs patch pred from{L−4} | 7.1e-5 | 6.9e-5 | 0.053 | 5.4e-5 |
| none/mid vs patch pred to{L/2} | 5.8e-5 | 5.9e-5 | 0.067 | 5.9e-5 |
| none/all vs patch pred all | 5.2e-5 | 5.0e-5 | 7.3e-4 | 4.9e-5 |
| A/none vs ablation zero l0=0 | 5.8e-5 | 7.5e-5 | 0.061 | 5.3e-5 |
| C/none vs ablation zero l0=0 | 7.5e-5 | 8.0e-5 | 0.067 | 5.0e-5 |
  The llama-base excess comes from a single item, `book_author_074`, the 661st item, alone in the last group, so its
  baseline and intervention batches are tiny (bf16 batch-shape noise, the same item gave 0.118 in the main-run identity checks).
  Rows `mediation_EXCL_book_author_074_*` in llama-base `sanity.csv` give the deviations without it.
- Result (item bootstrap 95% CI, n_boot 10000; late = from{L−4}; patch effect = LD(abl) − LD(abl + patch)):

| | llama31-8b-inst | qwen25-7b-inst | llama31-8b-base |
|---|---|---|---|
| late patch effect, no ablation | 0.270 [0.253, 0.287] | 0.142 [0.127, 0.158] | 0.359 [0.333, 0.386] |
| late patch effect after û_A ablation | 0.033 [0.022, 0.044] | 0.094 [0.082, 0.106] | 0.048 [0.034, 0.063] |
| late patch effect after û_C ablation | 0.267 [0.250, 0.285] | 0.141 [0.126, 0.157] | 0.355 [0.329, 0.382] |
| mid patch effect none / A / C | 0.72 / 0.75 / 0.73 | 0.77 / 0.77 / 0.78 | 0.19 / 0.22 / 0.19 |
| ablation effect A − C (no patch) | 0.268 [0.249, 0.287] | 0.064 [0.048, 0.080] | 0.363 [0.339, 0.388] |
| ablation effect A − C after late patch | 0.033 [0.027, 0.040] | 0.017 [0.003, 0.032] | 0.056 [0.048, 0.064] |
| Pearson r / Spearman ρ (A − C vs late), r vs mid | 0.77 / 0.73, 0.12 | 0.38 / 0.17, 0.16 | 0.82 / 0.75, −0.08 |
  Read: in both Llamas, ablating û_A at i removes ≈ 88% of the late-window patch effect and the late patch removes ≈ 85–88%
  of the û_A − û_C ablation effect (the two interventions largely overlap); û_C changes neither. The mid-window effect is
  unchanged (slightly larger) after û_A ablation. Qwen shows the same direction but a much smaller overlap (≈ 0.05 nats).
