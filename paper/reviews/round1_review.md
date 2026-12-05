# Adversarial Q1 Peer Review — Round 1 (*Knowledge-Based Systems*)

**Manuscript:** *ARGOS-NS: Tier-Gated Neuro-Symbolic Verification and Exact Minimum-Cost Knowledge Graph Relaxation for Reliable Conversational Recommendation* (Draft v1, 18 pages)  
**Panel:** Reviewer 1 (Methodology & Formal Theory), Reviewer 2 (Empirical Rigor & Baselines), Reviewer 3 (Clarity, Scope & Presentation), Associate Editor (Meta-Review).

---

## Reviewer 1 — Methodology & Formal Theory
**Recommendation:** Major Revision (Score: 5/10 — Strong core ideas, theoretical tightenings required)

### Strengths
- Formulating over-constrained KG conversational recommendation via monotone finite relaxation lattices solved with Best-First B\&B over an in-memory KG `COUNT` oracle is mathematically clean, well-motivated, and clearly improves upon static sequential dropping (MACS).
- Combining symbolic verification, exact relaxation, and hard-set projection inside generative refinement (`Par+`) provides an end-to-end soundness architecture rarely seen in LLM-CRS.

### Major Weaknesses (P0 / P1)
1. **[P0-T1] Theorem 1 vs. Algorithm 1 Expansion Budget (`B_max = 5000`):** Theorem 1(3) claims unconditional finite completeness and global optimality, yet Algorithm 1 terminates early if `e == B_max` and returns `budget_exhausted`. The theorem statement must explicitly require $B_{\max} \ge \prod_{j \notin \mathcal{I}_{\mathrm{core}}} (L_j + 1)$ (or state optimality conditional on non-exhaustion), accompanied by a formal corollary/empirical bound verifying $0\%$ budget exhaustion across all queries (`max = 443 << 5000`).
2. **[P0-T2] Theorem 2 Scope Ambiguity vs. Table 3 Panel B:** Theorem 2 proves $100\%$ core compliance, while Table 3 Panel B reports $86.6\%$ E2E CPR. The manuscript must explicitly distinguish *deterministic execution soundness* with respect to the active DSL specification $\mathcal{C}_{\mathrm{core}}$ (100% verified on Gold) from *Stage 1 natural-language parsing accuracy*, and formally prove that Stage 4b's semantic soft-floor demotion never injects items outside Stage 4a's symbolic feasible set $F$.
3. **[P1-T3] Proposition 3 Prior Alignment & Empirical Verification:** Proposition 3 compares $\mathbf{w}^{\mathrm{qpp}}$ against a fixed vector using $b_s = w_s^{\mathrm{fix}}$, whereas `ablation_fixed_wrrf` uses the 3-stream static prior $(0.40, 0.35, 0.25, 0)$ while `qpp_zeroshot` uses the 4-stream base prior $(0.12, 0.14, 0.44, 0.30)$. Clarify the exact scope of Proposition 3 relative to the 4-stream base prior $\mathbf{b}$, and provide empirical verification from logged turns confirming that $\sigma_s(q)$ correlates positively with stream target-hit rate (justifying $\underline{\sigma}_{\mathcal{I}} > \overline{\sigma}_{\mathcal{N}}$).
4. **[P1-T4] Formal Multi-Turn State Transitions & Complexity Bounds:** Section 4.1 describes `SessionConstraintState` informally in prose; formalize the three typed state-transition operators (accumulation, scalar overwrite, exclusion reversal) mathematically and provide explicit Big-$O$ worst-case complexity for Stages 2, 4a, and 5.

---

## Reviewer 2 — Empirical Rigor, Baselines & Reproducibility
**Recommendation:** Major Revision (Score: 5.5/10 — Strong empirical results, several framing & fairness flaws to fix)

### Strengths
- Refreshingly honest, 100% local open-weight evaluation across full ReDial ($n=4{,}623$), full INSPIRED ($n=267$), 17 controlled configurations, and 3 model scales (7B/14B/32B) with 10,000-resample Bootstrap CIs and Bonferroni-corrected McNemar/Wilcoxon tests.
- True uncached end-to-end latency/token accounting and candid 69-case HardConst E2E error taxonomy are exemplary.

### Major Weaknesses (P0 / P1)
1. **[P0-E1] Misleading "Training-Free" Claim:** The Abstract, Introduction, and Conclusion describe \argos{} as "training-free (zero LLM fine-tuning)", yet Section 4.2 trains a 3-seed neural network (`MV-SBNet`, 2.2M parameters/member = 6.6M parameters) on the training dialogues for 26--45 epochs plus closed-form $\mathrm{EASE}^R$/Ridge. This must be precisely termed **LLM-training-free** (frozen backbone LLM with lightweight train-only behavioral retrievers fitted in $<15$\,s), matching fair terminology used for CARE (2.7M external recommender).
2. **[P0-E2] Sample-Size Confound in Multi-Scale Table 5 (`n=200` vs. `n=500`):** In Table 5, 7B and 14B evaluate HardConst E2E on $n=200$ queries, whereas the 32B row reports $n=500$. Report 32B on the **exact matched $n=200$ subset** in Table 5 and Figure 5(c) (noting full $n=500$ in Table 3) for strict apples-to-apples scaling comparison.
3. **[P1-E3] Unexplained 7B/14B E2E Anomaly (`MACS-Style` > `ARGOS-NS` on Sat-CSR):** At 7B (`0.3926` vs. `0.3222`) and 14B (`0.7630` vs. `0.7426`), `MACS-Style` slightly exceeds `ARGOS-NS` on E2E Sat-CSR (and ZRR), reversing at 32B. Provide an exact mechanistic diagnosis from the logged predictions explaining this crossover!
4. **[P1-E4] Missing Worked End-to-End Case Study:** Include a concrete worked example drawn verbatim from the verified \hardconst{} E2E logs comparing `ARGOS-NS` (Exact B\&B step-by-step lattice relaxation), `MACS-Style` (static over-dropping), and `ARGOS-v1` (Pure-LLM failure), showing exact costs and returned movies.
5. **[P1-E5] ReDial $n=500$ vs. Full $n=4{,}623$ Variance Disclosure:** Explicitly note that the $n=500$ stratified subset yields slightly higher point estimates than full $n=4{,}623$ ($0.3100$ vs. $0.2823$, overlapping 95\% CIs) and that all headline claims rely on the full $n=4{,}623$ split.

---

## Reviewer 3 — Clarity, Scope & Presentation
**Recommendation:** Major Revision (Score: 5/10 — Publication-quality content currently undermined by severe LaTeX layout defects)

### Major Weaknesses (P0 / P1 / P2)
1. **[P0-P1] Severe LaTeX Overflows & Clipped Tables/Equations:** Visual inspection of `main.pdf` reveals unacceptable margin overflows: Table 1 overflows right off page 4 (`159pt`), Table A.8 collides directly with the References column on page 16 (`88pt`), Tables 6 and 7 overflow single-column widths (`69–72pt`), Table 2 overflows slightly (`45pt`), and several inline/display equations (Eq.~1, 2, 14, DSL operator list) spill into adjacent columns.
2. **[P0-P2] Multi-Panel Figures Shrunk into Single Columns:** Figures 2--6 (`fig1`--`fig5`) are wide two-/three-panel figures compressed into single columns, rendering axis labels and callouts unreadably small ($\approx 4$\,pt). Promote all multi-panel plots to full-width `\begin{figure*}[t]`.
3. **[P1-P3] Journal Extension Transparency:** Add a crisp summary table (or dedicated sub-table in Table 1) detailing the concrete deltas from preliminary conference paper GRACE (SOICT 2025) across methodology, theory, datasets, and open-weight reproducibility.
4. **[P2-P4] LaTeX Font & BibTeX Cleanliness:** Eliminate `TU/txr` font warnings under XeTeX/`tectonic` and ensure zero overfull boxes $>5$\,pt across the entire compiled PDF.

---

## Associate Editor Meta-Review (Round 1)
**Verdict:** **MAJOR REVISION**

All three reviewers agree that the core neuro-symbolic architecture, exact B\&B relaxation framework, \hardconst{} benchmark, and 100% reproducible multi-scale empirical evaluation meet the technical bar of *Knowledge-Based Systems*. However, acceptance is currently blocked by: (i) imprecise "training-free" terminology regarding `MV-SBNet`; (ii) theoretical scoping gaps in Theorems 1--2 and Proposition 3; (iii) the `n=200` vs. `n=500` Table 5 scaling confound and unexplained 7B/14B `MACS` E2E crossover; and (iv) severe LaTeX table/equation overflows and single-column shrunk figures. Please submit a thoroughly revised manuscript and a point-by-point rebuttal addressing every P0, P1, and P2 issue above.
