# Adversarial Q1 Peer Review — Round 2 (*Knowledge-Based Systems*)

**Manuscript:** *ARGOS-NS: Tier-Gated Neuro-Symbolic Verification and Exact Minimum-Cost Knowledge Graph Relaxation for Reliable Conversational Recommendation* (Revision v2, 19 pages)  
**Panel:** Reviewer 1 (Methodology & Formal Theory), Reviewer 2 (Empirical Rigor & Baselines), Reviewer 3 (Clarity, Scope & Presentation), Associate Editor (Meta-Review).

---

## Reviewer 1 — Methodology & Formal Theory
**Recommendation:** **Accept** (Score: 8/10 — All P0/P1 theoretical concerns fully resolved)

### Evaluation of Round 1 Revision
- **Theorem 1 & Corollary 1:** Adding the explicit completeness condition $B_{\max} \ge |\mathcal{S}|$, clarifying global optimality for any `relaxed_optimal` output even under finite $B_{\max}$, and proving worst-case complexity alongside $0/1{,}000$ budget exhaustion completely resolves P0-T1.
- **Theorem 2 & Remark 1:** Explicitly proving Stage 4b invariance inside $V_{\mathrm{pass}}$ and clearly separating execution soundness ($100\%$ Gold) from Stage 1 NL-to-DSL parsing ($86.6\%$ E2E CPR) resolves P0-T2 rigorously.
- **Proposition 3 & Multi-Turn Formalization:** Aligning Proposition 3 with the 4-stream prior $\mathbf{b}$, adding logged QPP weight evidence, and formalizing Eqs.~(11)--(13) resolves P1-T3 and P1-T4.

### Remaining Minor Issue (P2)
- **[P2-T1] Query-Cue Multiplier $\psi_s(q)$ in Proposition 3:** Proposition 3 holds $\psi_s = 1$, whereas Stage 3 uses $\psi_s(q) \ge 1$. Add one concise sentence inside Proposition 3's proof/statement noting that substituting the effective specificity $\tilde{\sigma}_s(q) = \psi_s(q)\,\sigma_s(q)$ leaves the proof identical whenever query-cue boosts align with informative streams.

---

## Reviewer 2 — Empirical Rigor, Baselines & Reproducibility
**Recommendation:** **Weak Accept / Minor Revision** (Score: 7.5/10 — All P0/P1 empirical flaws fixed; two tiny table clarity points remain)

### Evaluation of Round 1 Revision
- Switching to precise **LLM-training-free** terminology (P0-E1), updating Table 5 and Figure 5(c) to the strictly matched $n=200$ cohort across 7B/14B/32B (P0-E2), diagnosing the 7B/14B Tier-Gate crossover mechanistically (P1-E3), adding the verbatim worked case study Table 8 (`C4_006`, P1-E4), and transparently noting ReDial $n=500$ vs.\ full $n=4{,}623$ sampling variance (P1-E5) fully satisfy all major empirical requirements.

### Remaining Minor Issues (P2)
- **[P2-E1] Table 5 Bolded ZRR for `Static-Hybrid` at 7B/14B:** In Table 5, bolding `Static-Hybrid`'s ZRR (`0.6389` at 7B, `0.5972` at 14B) can mislead a skimming reader into thinking `Static-Hybrid` performs better over-constrained recovery than `ARGOS-NS`. In reality, `Static-Hybrid` performs *zero* constraint verification and achieves near-zero overall CPR (`0.1050` / `0.2250`), satisfying ZRR only by returning unconstrained broad-genre hits on `C4/C5`. Add a concise table note explaining this nuance (and restrict bold ZRR on 7B/14B to constraint-enforcing solvers or footnote why unconstrained ZRR is confounded by $10.5\%$--$22.5\%$ CPR).
- **[P2-E2] Decimal Consistency in Table 2 Panel A:** `GRACE` OOC is printed as `0.000` (3 decimals) while Panels B--D print `0.0000` (4 decimals). Standardize to `0.0000`.

---

## Reviewer 3 — Clarity, Scope & Presentation
**Recommendation:** **Minor Revision / Accept Pending Tiny Typo Fixes** (Score: 8/10 — Night-and-day layout improvement!)

### Evaluation of Round 1 Revision
- Visual inspection of all 19 pages confirms that every table fits cleanly within margins, all five empirical multi-panel plots are now full-width and crisp, and overfull boxes $>4.3$\,pt have been completely eliminated.

### Remaining Minor Issues (P2)
- **[P2-P1] Reference [25] Formatting Gluing:** On page 18, `wang2026lumicrs` renders as `Applied Soft Computin-gArXiv:2507.04722` because `elsarticle-num.bst` concatenates `note` immediately after `journal` when `volume`/`pages` are absent. Fix the `references.bib` entry cleanly.
- **[P2-P2] Section 7 Lead-In Count Mismatch:** Section 7 states *"three practical design principles and four explicit limitations"* before a 4-item numbered list; align the lead-in sentence cleanly with the 4-item structure.
- **[P2-P3] Minor Math Spacing in Table 8:** Add spaces before relational symbols in Table 8 (`year $\to$`, `imdb $\ge$`, `runtime $\le$`).

---

## Associate Editor Meta-Review (Round 2)
**Verdict:** **MINOR REVISION (Conditional Accept)**

All P0 and P1 blockers from Round 1 have been thoroughly and convincingly resolved. The manuscript now meets the theoretical, empirical, and presentation standards of *Knowledge-Based Systems*. Please address the 5 minor P2 polish items noted above and submit the camera-ready revision for final verification.
