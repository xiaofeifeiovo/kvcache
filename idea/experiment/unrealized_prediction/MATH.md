# Operators and decisions

## Readout direction

Column residual $h\in\mathbb R^d$, output rows $w_v^\top$ of the **LM head** $W_U$, $V=W_U.shape[0]$ (all rows, including reserved IDs), $D=\mathrm{diag}(\gamma_{\rm final})$, $r(h)=\sqrt{h^\top h/d+\epsilon}$. The three local checkpoint configs all set `tie_word_embeddings=false`. Llama base/instruct use $\epsilon=10^{-5}$, Qwen uses $10^{-6}$. All three LM heads are bias-free.

$$
 z_v(h)=w_v^\top Dh/r(h),\quad \bar w=V^{-1}\sum_v w_v,\quad
 z_t-\bar z=u_t^\top h/r(h),\quad u_t=D(w_t-\bar w).
$$
Uniform logit centering cancels any common vocabulary-row offset. A contrast against B would use $D(w_t-w_B)$. The gradient of $\log p_t$ instead uses $w_t-\sum_v p_v w_v$ and the derivative of RMS normalization. Even for the centered logit the gradient is $u_t/r-(u_t^\top h)h/(d r^3)$.

$$
 \arg\min_g\{\|g-h\|_2^2:z_t(g)-\bar z(g)=0\}
 =h-(h^\top\hat u_t)\hat u_t,\qquad \hat u_t=u_t/\|u_t\|_2 .
$$
Since $r(g)>0$, the constraint is exactly $u_t^\top g=0$. The nearest point is its orthogonal projection. The readout pulls a covector back by $D^\top=D$; inversion of $D$ would solve a different activation-transport problem. No pseudo-inverse is required.

**Interface.** `prediction_direction(model, token_ids) -> [d_model]` for one answer: $t=\texttt{token_ids[0]}$ from encoding the entire answer with its leading space and no added special tokens. In fp32 compute $\operatorname{normalize}_2(\gamma_{\rm final}\odot(W_U[t]-\operatorname{mean}_{v}W_U[v]))$. Reject an empty sequence or a zero/nonfinite norm. Cache the vocabulary mean once per checkpoint. Batch independent answers rowwise. At intermediate layers this is the fixed logit-lens readout. Subsequent blocks may rotate features and route evidence through other directions and positions.

## Interventions

Let $h_j^\ell$ denote the residual entering decoder block $\ell=0,\ldots,L-1$. Its input for position $i$ is replaced for each $\ell\ge l_0$ by
$$
 \tilde h_i^\ell=(I-\hat u\hat u^\top)h_i^\ell+a_\ell\hat u,\qquad
 a_\ell=0\ \text{(zero)},\quad a_\ell=\hat u^\top h_{i,\rm WC}^\ell\ \text{(mean)}.
$$
Use the unaltered paired WC run for the reference. This clamps the raw coordinate before attention, normalization and the residual skip on every selected layer. A block may rewrite the coordinate after the hook. The next hook removes that rewrite. The final block output and information already copied elsewhere remain unconstrained. Reference replacement matches the numerator coordinate; different RMS denominators can produce different centered logits.

For position $j$, rotary map $R(p_j)$, key $k_j$, value $v_j$: $K_j=R(p_j)k_j,\ V_j=v_j$. With identical rotary parameters, position IDs and scaling, $R(p_j)k_j^{src}=K_j^{src}$; values pass through unchanged. An entire KV head slice is contiguous in each projection output, indices $[h d_h,(h+1)d_h)$. Rotate within that head. GQA broadcasts its replacement to the $n_q/n_{kv}$ query heads sharing the KV head.

**Completeness.** Deterministic causal evaluation, identical mask/positions, differences confined to $[s_0,s_1)$, final token at $f\ge s_1$. For $j<s_0$, causality and identical prefixes imply identical K/V at every layer. Patch every remaining K/V from WC, including $f$. Thus the entire final query's K/V bank equals WC's at each layer. Since $h_f^0$ is identical, induction on $\ell$ gives the same normalized final query, attention output, residual, positionwise MLP, and $h_f^{\ell+1}$. Final norm and LM head give equal full logits. Subject residuals can still differ. Identity follows by induction at every position: each replacement copies the same value back. Finite precision checks use the same execution layout for both runs.

**Freeze.** Save $c=h_i^{l_0}$ from the target and set $\tilde h_i^\ell=c$ for every $\ell\ge l_0$. For the random control substitute its own $j=\mathrm{rand}$ for $i$. Each layer projects the same full target residual through its own weights. Direction clamping modifies one coordinate. KV patching replaces projected keys and values and preserves the target residual input and query.

**Lens convention for comparison.** Use the raw post-block residual for a block-output lens, apply final RMSNorm exactly once. Block-input lens depth zero denotes the embedding. Verify depth numbering against the producer when switching conventions.

## Effects

Final token $f$, $a,b$ first continuation tokens, fp32 $q=\operatorname{logsoftmax}(z_f)$. $LD=q_a-q_b=z_a-z_b$ since both subtract $\log\sum_v e^{z_v}$. Positive LD favors A. Behavioral contrast $D=LD_{SC}-LD_{WC}$. Reduction $E_P=LD_{\rm target}-LD_P$. For WC→SC $R=\bar E_P/\bar D$, over the same paired items. An individual $D_j$ near zero can dominate $\mathrm{mean}(E_j/D_j)$; that is a different estimand. Resample numerator and denominator jointly. For family resampling, use paired numerator and denominator totals for each sampled family. If the 95% bootstrap interval for the mean denominator contains zero, suppress ratio interval endpoints as unidentified. Aligned ratios use SA−WA.

## Pre-registered decisions

Unit = distinct item within a model and contrast. Pair by item ID, remove jointly nonfinite observations, reject duplicate condition keys. Use item-weighted means. Uncertainty = 10,000 percentile item bootstraps (two-sided 95%, seed 0). Robustness = resample relation families uniformly with replacement, include all their items, recompute pooled estimate. Report family count; few families imply coarse robustness estimates.

| Hypothesis | Required positive endpoints |
|---|---|
| H1 | mean $D$ |
| H2 | mean $E_{\rm pred,all}$ and mean $E_{\rm pred,all}-E_{\rm rand,all}$, WC→SC |
| H3 | mean $E_A-E_C$ and mean $E_A-E_{\rm gauss}$, SC, pred, zero, $l_0=0$ |
| H4 | both Spearman correlations of $s=\log p_i(A\mid SC)-\log p_i(A\mid WC)$ with $D$ and with $E_{\rm pred,all}$ |

For each endpoint: two-sided paired t test of zero mean (H4: two-sided Spearman test of zero rank correlation). For each endpoint separately, Holm across three planned models, reserving missing slots at $p=1$. Directional support requires positive estimate, positive pointwise lower CI and adjusted $p<.05$. An endpoint meeting the mirrored negative criterion is evidence against. Hypothesis **supported** if all endpoints support, **not supported** if any endpoint meets the negative criterion, otherwise **inconclusive** (including absent data, unidentifiable endpoints and intervals crossing zero). This intersection rule requires all stated mechanisms within each hypothesis. No joint four-hypothesis omnibus claim. H4 uses paired row bootstrap with ranks recomputed in each resample and family bootstrap as sensitivity. Report unidentifiable resamples; suppress interval when fewer than 95% are valid. Selection on strength restricts the H4 population to retained items.

Paired signed-rank (symmetric differences), exact binomial sign (nonzero signs), and cluster intervals are sensitivity summaries. Secondary endpoints: freeze pred reduction minus rand reduction, A−B, other starts and modes, redirect increase in $q_{Aalt}-q_A$, aligned SA−WA and SA−patched LD, individual-layer/head and cumulative profiles. Holm across models and all reported layers within each profile (head profiles include heads; ablation profiles include starts). Use two-sided tests and report direction; secondary findings do not promote an inconclusive primary test. Correlations with constant input are unidentified.

80% power, balanced independent item differences, paired SD $\sigma_D$, normal approximation: $\mathrm{MDE}/\sigma_D=(z_{1-.05/(2m)}+z_{.80})/\sqrt n$. For $n=200,400$: $0.198,0.140$ at $m=1$; $0.229,0.162$ at $m=3$ (first Holm threshold). Family dependence, joint endpoint gates and selection can reduce power. These are planning quantities, not detectable raw-logit thresholds without an SD.

## Secondary layer and mediation decisions

At position $i$, let $m=\lfloor L/2\rfloor$, $t=[0,m]$, $b=[m,L-1]$, $s=[L-4,L-1]$, $u=[0,L-1]$ (inclusive). Write $E_{jw}=LD_{j,SC}-LD_{j,WC\to SC,w}$, $D_j=LD_{j,SC}-LD_{j,WC}$ and $X_j=LD_{j,C,0}-LD_{j,A,0}$ for zero ablation at $l_0=0$. Bars denote means on the paired items for each estimand.
$$
 R_w=\bar E_w/\bar D,\quad N_k=\overline{E_u-E_t-E_{[k,L-1]}},\quad
 k=\arg\min_{a:\,\mathrm{from}a\ \mathrm{available}}|a-(m+1)|.
$$
Use the larger start on a tie. Only $k=m+1$ partitions the stack. Report Pearson and tied-rank Spearman correlations of $X$ with $E_s,E_t$. Mean equivalence requires $CI_{95}(\overline{X-E_s})\subset(-0.1,0.1)$ nats. Item intervals determine decisions. Resample whole relation families for sensitivity, retaining item weighting and recomputing ranks.

Let $Y_j(d,w)=LD_j(d,w)$ on SC, $d\in\{0,A,C\}$, $w\in\{0,s,t,u\}$, where $0$ denotes the corresponding clean intervention. Within each window use items with all six required cells.
$$
 E_{jw\mid d}=Y_j(d,0)-Y_j(d,w),\quad E_{jA}=Y_j(0,0)-Y_j(A,0),\quad E_{jw}=E_{jw\mid0}.
$$
$$
 M_w=1-\frac{\bar E_{w\mid A}}{\bar E_{w\mid0}},\quad
 M_w^C=1-\frac{\bar E_{w\mid C}}{\bar E_{w\mid0}},\quad
 T_w=M_w-M_w^C=\frac{\bar E_{w\mid C}-\bar E_{w\mid A}}{\bar E_{w\mid0}}.
$$
$$
 I_{jw}=Y_j(0,0)-Y_j(A,w)-(E_{jA}+E_{jw})=E_{jw\mid A}-E_{jw\mid0}.
$$
$I=0$ denotes additivity and $I<0$ subadditivity (operational overlap). Bootstrap all component means jointly, including the late–mid difference on their item intersection. Suppress ratio inference for a resampling scheme when a required denominator's 95% interval contains zero or is unavailable.

Pre-registered decision for “late-window K/V effect is mediated by the A-direction,” using paired item percentile intervals $[l(Z),h(Z)]$:
$$
 l(T_s)>0.5\quad\land\quad
 \big[l(T_t)\le0\le h(T_t)\quad\lor\quad l(T_s-T_t)>0\big].
$$
