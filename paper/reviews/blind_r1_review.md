# Independent Blind Peer Review Report — Round 1 (Forensic Audit)

- **Target Venue:** *Knowledge-Based Systems* (Elsevier, Q1, IF ~8.0; calibrated to A* AI/IR rigor)
- **Manuscript Title:** *ARGOS-NS: Tier-Gated Neuro-Symbolic Verification and Exact Minimum-Cost Knowledge Graph Relaxation for Reliable Conversational Recommendation*
- **Review Protocol:** Strict double-blind independent panel (3 distinct reviewer personas + Associate Editor Meta-Review) augmented by full forensic code-to-paper, data-to-table, citation, and PDF visual inspection.
- **Editorial Recommendation:** **REJECT (Reject & Resubmit only after resolving all P0 scientific, theoretical, experimental, and anonymity blockers)**

---

## Executive Verdict Summary

| Panel Role | Soundness (1–4) | Presentation (1–4) | Contribution (1–4) | Overall Rating (1–10) | Confidence (1–5) | Recommendation |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Reviewer 1** (Methodology & Theory Purist) | 2.0 | 2.5 | 2.5 | **4 / 10** | 5 / 5 | Reject |
| **Reviewer 2** (Empirical & Baselines Skeptic) | 1.5 | 2.5 | 2.0 | **3 / 10** | 5 / 5 | Strong Reject |
| **Reviewer 3** (Clarity, Scope & Novelty Critic) | 2.0 | 2.0 | 2.5 | **4 / 10** | 5 / 5 | Reject (Desk-Reject Risk) |
| **Associate Editor (Meta-Review)** | — | — | — | **3.7 / 10** | — | **REJECT (Reject & Resubmit)** |

---

## Reviewer 1: Methodology, Theory & Statistical Rigor Purist

**Scores:** Soundness: 2/4 | Presentation: 2.5/4 | Contribution: 2.5/4 | Overall: **4/10 (Reject)** | Confidence: 5/5

### Summary
The paper proposes **ARGOS-NS**, a six-stage neuro-symbolic conversational recommender combining four-stream retrieval, an unsupervised QPP dynamic WRRF router, a Tier-Gated Dual Verifier, a min-heap KG constraint relaxation solver, and cross-encoder + constrained generative refinement (`Par+`). While the architectural engineering is modular and well-logged, a rigorous audit of the mathematical statements, proofs, and actual implementation exposes **concrete counterexamples to Theorem 2 and Definition 1(3)**, a **broken E2E optimality-gap metric allowing negative gaps**, **terminological inflation** ("Branch-and-Bound"), an **unverified near-tautological Proposition 1 (mislabeled Proposition 3 everywhere)**, and **weak statistical support across the ablation table**.

### Strengths
1. **Formalizing gradual multi-level KG constraint relaxation:** Replacing binary constraint dropping with typed relaxation lattices over an in-memory inverted-index KG engine is clean and runs in $<10$\,ms per query without LLM calls (Section 3.2, Algorithm 1).
2. **Numerical traceability to logs:** Most headline table numbers in Tables 2–5 and Table 8 faithfully match `verified_analysis.json` and raw JSONL logs, and the 10 provided unit tests in `argos_ns/tests/test_argos_ns.py` pass.

### Major Weaknesses (Exact Pointers)

1. **[P0 — Executable Counterexample to Theorem 2 in Actual Code]**
   - **Location:** Section 3.3, Theorem 2 & Proof (`main.tex:209–225`, Eq. 7) vs. `argos_ns/pipeline.py:411–412, 646, 666–668, 1080–1081` and `argos_ns/constraints/relaxation.py:269–273`.
   - **Critique:** Theorem 2 claims that whenever $\mathcal{C}_{\mathrm{core}} \neq \emptyset$, every returned item satisfies $m \in \mathcal{V} \land m \in \Match{\mathcal{C}_{\mathrm{core}}}$ (*"guaranteeing 0.0% out-of-catalog hallucination and 100.0% core-constraint satisfaction"*). Its proof (`main.tex:223`) asserts that Stage 5 produces $F = \Match{\mathcal{C}(\mathbf{l}^*)} \setminus E_{\mathrm{excl}} \subseteq \Match{\mathcal{C}_{\mathrm{core}}}$.
   - **Code Falsification:** `ExactKGRelaxationEngine.relax()` does **not** accept `exclude_ids` ($E_{\mathrm{excl}}$). Suppose $|\Match{\mathcal{C}_{\mathrm{core}}}| \ge \tau$ (so Stage 5 returns `status="relaxed_optimal"`), yet all matched items lie in $E_{\mathrm{excl}}$ (e.g., the user already rejected/watched them), yielding `allowed = relax_result.matched_ids - excl_ids = set()` (`pipeline.py:646`) and `verified_ids = []`. Then `pipeline.py:667–668` (and `run_batch` at `pipeline.py:1080–1081`) executes:
     ```python
     if not verified_ids and (relax_result is None or relax_result.status != "infeasible_core"):
         verified_ids = list(candidate_ids)
     ```
     Next, in Stage 6b, `_fuse_generative_refine` (`pipeline.py:411–412`) finds `par_plus_ids == []` (because `allowed_hard_set` is empty) and executes `return list(verified_ids[:k_out])` — returning unconstrained, **core-violating** candidates! (The same breach also occurs under `budget_exhausted` whenever $F_{\mathrm{core}} \setminus E_{\mathrm{excl}} = \emptyset$, and in `stage1_only`, which never applies `allowed_hard`.)
   - **Verified Live Counterexample:** Running `ARGOSNSPipeline.run_turn` on the INSPIRED KG with `director IN ['scott cooper'] (CORE)`, `year >= 2099 (SOFT)`, and `exclude_ids =` Scott Cooper's 4 catalog films yields `relax_status = "relaxed_optimal"` and returns **5/5 core-violating movies (0% core compliance)** — directly falsifying Theorem 2 as implemented.

2. **[P0 — Definition 1(3) Set-Inclusion Monotonicity Violated by Actual KG Lattice]**
   - **Location:** Section 3.2, Definition 1(3) (`main.tex:151–155`, Eq. 2) and Section 3.2 text (`main.tex:160`) vs. `argos_ns/constraints/relaxation.py:170–188` and `argos_ns/kg/engine.py:384–419`.
   - **Critique:** Definition 1(3) requires $\Match{c_j^{(l)}} \subseteq \Match{c_j^{(l+1)}}$ for all $0 \le l < L_j$, and Theorem 1 assumes every constraint lattice satisfies Definition 1. However, for `DIRECTOR`/`ACTOR` relaxation (`IN/EQ` $\to$ `HOP2_COLLAB`), `movies_by_collaborators_of` (`engine.py:384–419`) never unions `seed_films` into the 2-hop set. If a director has a film with no listed actors, or an actor has a solo film with no listed director/co-stars (`collab_actors.discard(seed_key)`), `HOP2_COLLAB` **drops** the entity's own films!
   - **Verified Violation Count:** Auditing every creator on the ReDial KG reveals **37/3,497 directors** (e.g., `james benning`: 1 $\to$ 0 films; `peter greenaway`: 3 $\to$ 23 losing 1 film) and **2/8,550 actors** (e.g., `robert englund`: 7 $\to$ 71 losing 1 film; `john morgan`: 1 $\to$ 0) **violate Definition 1(3)**.
   - **Semantic Mismatch of `HOP2_COLLAB`:** Section 1 (`main.tex:58`) motivates `HOP2_COLLAB` with *"directed by someone who frequently collaborates with Christopher Nolan"*. Yet `movies_by_collaborators_of("Christopher Nolan", "director")` (`engine.py:394–402`) traverses `Director -> Film <- Actor -> Film2`, returning **every film ever acted in by any actor from any Nolan film**, regardless of director, with no frequency threshold, and including Nolan's own films.

3. **[P0 — Broken E2E Optimality Gap Metric Produces Negative Gaps and Hides 6× Error at 7B]**
   - **Location:** Section 5.3 (`main.tex:422`), Table 3 Panel B (`main.tex:515–516`), Table 5 (`main.tex:608, 614, 620`), Section 6.4 (`main.tex:636`), Figure 3(b) vs. `argos_ns/eval/metrics.py:178–191`.
   - **Critique:** In `metrics.py:189–190`, `optimality_gap = reported_relax_cost - optimal_relax_cost`. Under Natural-Language E2E evaluation, `reported_relax_cost` is the solver's **self-reported cost over its parsed constraints**, NOT the true relaxation cost evaluated against the **gold constraints**! Whenever Stage 1 drops a gold `SOFT` constraint or demotes `SOFT` $\to$ `OPTIONAL`, the parsed problem is artificially easier than the gold problem, yielding `reported_relax_cost < optimal_relax_cost` and a **mathematically impossible negative optimality gap**! Averaging signed gaps allows negative parsing omissions to cancel positive suboptimalities.
   - **Verified Distortion in Raw Logs:**
     - **7B Matched-200 (`Table 5`, `Opt. Gap = 0.0555`):** Out of 72 relaxable queries, only **10** produced finite gaps — and **5 of those 10 are NEGATIVE** (`-0.35, -0.35, -0.30, -0.16, -0.235`, sum `-1.395`), cancelling `+1.950` of positive error! The true mean absolute gap is **`0.3345` — $6.0\times$ larger than the reported `0.0555`!** This refutes Section 6.4 (`main.tex:636`): *"Exact B&B maintains near-zero Optimality Gap (0.025–0.056) at all three scales."*
     - **32B E2E (`Table 3 Panel B`, `Opt. Gap = 0.0450`):** Query `C4_005` has `optimal_relax_cost = 1.0417` vs `reported_relax_cost = 0.2333`, producing **`gap = -0.8083`** and masking 25% of the actual error (`mean_abs_gap = 0.0564` across $n=141$ valid queries, not $n=180$ as mislabeled in Figure 3(b)).
   - **Fix required:** E2E relaxation cost must be evaluated **externally on the gold constraints** (penalizing any dropped/violated gold soft/optional constraints at full drop cost $\alpha_j \cdot 1.0$), never from self-reported solver cost on corrupted parsed constraints.

4. **[P1 — Algorithm 1 Is Plain Uniform-Cost Search (Not Branch-and-Bound) & Corollary 1 Bound Error]**
   - **Location:** Abstract, Section 3.3 (Theorem 1, Corollary 1, `main.tex:176–207`), Section 4.4 (Algorithm 1, `main.tex:342–381`) vs. `argos_ns/constraints/relaxation.py:345–415`.
   - **Critique:** Calling Algorithm 1 *"Exact Best-First Branch-and-Bound (B\&B)"* is a misnomer. Branch-and-Bound requires a bounding function and incumbent upper-bound pruning to prune suboptimal branches. Algorithm 1 maintains **no incumbent**, performs **no branch-and-bound pruning**, and uses **no admissible lower-bound heuristic** $h(\mathbf{l})$ — it is textbook **Uniform-Cost Search (Dijkstra's algorithm)** on a tiny product DAG ($|\mathcal{S}| \le 5^6$) with an upfront core-feasibility check. Notably, Theorem 1's proof (`main.tex:186–198`) never uses set-inclusion monotonicity $\Match{c_j^{(l)}} \subseteq \Match{c_j^{(l+1)}}$ at all (only cost monotonicity and `DROP` terminus).
   - **Complexity Error in Corollary 1 (`main.tex:204`):** The bound $O(\sum_j (L_j+1)T_{\mathrm{idx}} + E m (\bar{S}_{\min} + \log|\mathcal{S}|))$ omits the $O(E m^2)$ work inside the successor loop (`relaxation.py:388–398`), which recomputes `sum(...)` over all $m$ coordinates, slices tuples of length $m$, and performs $O(m)$-tuple heap comparisons for up to $m$ successors per expansion. Furthermore, $\bar{S}_{\min} = \min_j |S_{j,l_j}|$ leaves $l_j$ as a free variable without taking a max/average over expanded states.

5. **[P1 — Proposition 1 (Mislabeled "Proposition 3") Is Formula-Mismatched, Near-Tautological, and Empirically Unverified]**
   - **Location:** Section 3.3 (`main.tex:232–264`), Section 4.3 (`main.tex:321–325`, Eq. 17), Section 6.3 (`main.tex:584`) vs. `argos_ns/retrieval/qpp_router.py:185`.
   - **Critique:**
     1. **Numbering bug:** Rendered PDF page 6 prints **"Proposition 1"**, yet the entire manuscript calls it **"Proposition 3"**.
     2. **Formula mismatch:** Proposition 1 assumes $w^{\mathrm{qpp}}_s \propto b_s \sigma_s(q)$, whereas Eq. (17) and `qpp_router.py:185` actually compute $w^{\mathrm{qpp}}_s \propto \mathbb{I}[|R_s|>0] b_s \psi_s(q)(0.4 + 0.6 \sigma_s(q))$.
     3. **Tautological oracle premise:** Part (2) assumes $\underline{\sigma}_{\mathcal{I}} > \overline{\sigma}_{\mathcal{N}}$ — i.e., that the hand-crafted heuristic $\sigma_s(q)$ *already* strictly separates every informative stream from every noisy stream. Given that assumption, monotone reweighting trivially increases mass on informative streams. The critical scientific question — *does $\sigma_s(q)$ actually satisfy $\underline{\sigma}_{\mathcal{I}} > \overline{\sigma}_{\mathcal{N}}$ in practice?* — is **contradicted by the raw logs**: on INSPIRED (`n=267`), mean $w_{\mathrm{con}}$ is **lower** on hits (`0.1043`) than misses (`0.1122`), and restricting to active-`con` turns (`n=194`), $w_{\mathrm{con}}$ is **identical** on hits vs misses (`0.1518` vs `0.1518`)! Even on ReDial (`n=4,623`), active-`con` hits vs misses differ by only `0.0044` (`0.1224` vs `0.1180`). Thus, the cherry-picked ReDial diagnostic (`main.tex:584`: `0.0753` vs `0.0651`) is merely an artifact of the binary empty-stream indicator $\mathbb{I}[|R_{\mathrm{con}}|>0]$, NOT continuous QPP specificity!

6. **[P1 — Statistical Rigor, Multiple-Testing Scope, and Minor Data Inconsistencies]**
   - **Bonferroni scope (`argos_ns/eval/stats.py:119,128`):** `p_bonf` corrects only across `n_tests = 6` metrics within a single pair, ignoring family-wise error across 16 baselines/ablations in Table 4 (96 tests). Even under `n_tests=6`, **7 of 9 ablations in Table 4 fail to reach significance on R@10** (`Fixed Static WRRF` $p_{\mathrm{bonf}}=0.555$, `Listwise Rerank` $p_{\mathrm{bonf}}=0.348/0.647$, `w/o MV-SBNet+EASE` $p_{\mathrm{bonf}}=0.795/0.381$, `w/o Dialogue-kNN` $p_{\mathrm{bonf}}=1.0$, `w/o Parametric` $p_{\mathrm{bonf}}=1.0$).
   - **Stage 6b (`Par+`) adds zero R@10 on Full ReDial ($n=4{,}623$):** `0.2823` vs `0.2821` ($\Delta = +0.00022$, $p_{\mathrm{bonf}} = 1.000$) and **lowers R@50** (`0.4869` vs `0.4938`, raw $p=0.012$) while almost doubling latency (`1.48 s` vs `0.83 s`).
   - **Tier-Gated still incurs statistically significant recall loss on full datasets:** Versus `No-Verifier`, Full ReDial drops $-0.71$ pts R@10 ($p_{\mathrm{bonf}}=0.0071$) and $-2.25$ pts R@50 ($p_{\mathrm{bonf}}<10^{-6}$), and Full INSPIRED drops $-3.00$ pts R@10 (raw $p=0.021$) and $-4.87$ pts R@50 ($p_{\mathrm{bonf}}=0.0266$). Highlighting the noisy `redial_500` win (`0.3100` vs `0.2980`, `main.tex:541`) while omitting these significant drops on full test sets is selective.
   - **False "stratified" sampling claim (`main.tex:408`):** `_sample_dialogs` (`argos_ns/eval/runner.py:90–101`) performs plain uniform random sampling (`rng.sample`), not stratified sampling.
   - **Table 6 arithmetic & cache-mixing error (`main.tex:658–664`):** The five stage rows sum to $465.7 + 195.6 + 114.4 + 0.03 + 702.8 = \mathbf{1{,}478.53\,\text{ms}} \neq \mathbf{1{,}477.9\,\text{ms}}$, because Stages 2–6 were averaged over all $4{,}623$ turns (500 of which hit Stage-1 cache, `avg_llm_calls = 1.889`), whereas Stage 1 and Total were taken from the $4{,}123$ cold subset. Similarly, Table 3 Panel B reports `States (mean) = 60.0` and `Rel. Lat. = 8.39 ms` by averaging 0-state `infeasible_core`/`none` turns into the 180 denominator (actual mean over the 152 queries where B&B ran is `71.01` states and `8.62 ms`).

---

## Reviewer 2: Empirical Rigor, Baselines & Generalization Skeptic

**Scores:** Soundness: 1.5/4 | Presentation: 2.5/4 | Contribution: 2/4 | Overall: **3/10 (Strong Reject)** | Confidence: 5/5

### Summary
As an empirical CRS and IR evaluation paper targeting Q1 *Knowledge-Based Systems*, this submission suffers from **four severe experimental validity failures** that invalidate its central empirical claims: (1) an **undisclosed cloze-masked target-turn protocol** on ReDial and INSPIRED that leaks recommender descriptions of the target movie and renders all Table 2 Panel A SOTA comparisons invalid; (2) **fatally confounded baselines and "leave-one-out" ablations** (including a hidden 20.9M–35.9M parameter supervised neural network omitted from all baselines, and a "TraceBound" ablation that silently zeroes out the 4th stream); (3) an **oracle-delta multi-turn evaluation misrepresented as end-to-end state tracking** alongside a **prompt-overfitted 8-template synthetic benchmark**; and (4) **narrow single-domain, single-LLM-family, single-seed evaluation**.

### Strengths
1. **End-to-end local open-weight infrastructure:** Demonstrating reproducible vLLM inference on a single A100-80GB across 7B/14B/32B-AWQ models with logged tokens and latencies is practical and appreciated.
2. **Helpful diagnostic failure breakdown:** The error taxonomy in Table 7 transparently exposes the Stage-1 NL-to-DSL parsing bottleneck and distinguishes retrieval misses from reranking misses.

### Major Weaknesses (Exact Pointers)

1. **[P0 — Undisclosed Cloze-Masked Target-Turn Protocol Invalidates Panel A SOTA Comparison & Biases `Zero-Shot LLM`]**
   - **Location:** Section 5.1 (`main.tex:402–408`), Section 6.1 Table 2 (`main.tex:433–489`) vs. `dataset/REDIAL/processed/dialog_data/data_test_with_liked_movies.json`, `dataset/INSPIRED/processed/dialog_data/test_processed_unmasked.json`, `argos_ns/llm/prompts.py:9,10,32,46,82–89,92,97`, `argos_ns/pipeline.py:495–502`, and `argos_ns/eval/runner.py:285,712`.
   - **Critique:** Auditing the actual JSON evaluation files reveals that **4,623/4,623 (100%) of ReDial** and **265/267 (99.3%) of INSPIRED** test inputs append the **recommender's ground-truth target utterance with the movie title masked as `@SUGGESTED_MOVIE` / `[SUGGESTED_MOVIE]`**. Critically, **45.4% (2,100/4,623) of ReDial** and **52.4% (140/267) of INSPIRED** test turns include **descriptive text AFTER the mask** that directly describes the target movie! Real examples from the test files:
     - INSPIRED: `RECOMMENDER: So it's the new "[SUGGESTED_MOVIE]", the Mr. Rogers movie with Tom Hanks the actor.` $\to$ Target: *A Beautiful Day in the Neighborhood (2019)*
     - INSPIRED: `RECOMMENDER: One is [SUGGESTED_MOVIE] which also features The Rock, and the other is any of the Die Hard (1988) movies.` $\to$ Target: *San Andreas (2015)*
     - ReDial: `Respondent: @SUGGESTED_MOVIE was another good xmen movie` $\to$ Target: *X-Men: The Last Stand (2006)*
   - **Why this is a deal-breaker:**
     1. **Complete omission in manuscript:** `main.tex` never discloses that evaluation is cloze-masked response completion rather than standard next-turn CRS prediction (where the recommender's target turn is strictly unavailable before recommending!).
     2. **Invalid Panel A comparison (Table 2, `main.tex:442–450, 486`):** Claiming ARGOS-NS (`0.2823` R@10) *"surpasses published G-CRS (0.244), CARE (0.248), and fine-tuned UniCRS/DCRS (0.224–0.253), approaching HARPO (0.298)"* compares a **cloze target-turn completion task** against papers evaluated on **standard causal history-only CRS**!
     3. **Asymmetric exploitation vs `Zero-Shot LLM`:** `ARGOS-NS` explicitly instructs the LLM in `PROFILER_SYSTEM_PROMPT` (`prompts.py:9,10,32`) and `GENERATIVE_REFINE_SYSTEM_PROMPT` (`prompts.py:92,97`) to mine `@SUGGESTED_MOVIE`/`[SUGGESTED_MOVIE]` clues, encodes the target turn directly in `MV-SBNet`'s `u_last` view (`collaborative.py:179`), applies an **undisclosed hardcoded regex** on `[\[@]suggested_movie` (`pipeline.py:495–502`) to turn off the $0.45\times$ seen-movie discount on follow-up turns (`"How did you like [SUGGESTED_MOVIE]"`), **and** receives pre-extracted `explicit_liked_movies` on `3,727/4,623` ReDial test turns (`runner.py:285`). Meanwhile, `Zero-Shot LLM` (`prompts.py:82–89`, `runner.py:712`) is neither told what `@SUGGESTED_MOVIE` means nor given `explicit_liked_movies`!

2. **[P0 — Severely Confounded Baselines, Miscalculated `MV-SBNet` Size (3.2×–5.4× Error), and Missing Standalone CF Baseline]**
   - **Location:** Section 4.2 (`main.tex:299–311`), Section 5.3 (`main.tex:420`), Table 2 Panels C–D (`main.tex:458–477`) vs. `argos_ns/pipeline.py:114–221` and `argos_ns/retrieval/neural_cf.py:295–325`.
   - **Critique:**
     1. **Grossly misreported parameter count:** Section 4.2 (`main.tex:301`) claims `MV-SBNet` has *`~2.2M params/member`*. Direct parameter calculation of `_MVSBNet` (`neural_cf.py:295–312`, `d_emb=1024, h_dim=512`) reveals: `fc1` ($1.59$M) + `fc2` ($0.26$M) + `skip_full` ($0.52$M) + `skip_last` ($0.52$M) + `item_proj` ($0.52$M) + **`cf_emb` ($n_{\mathrm{cls}} \times 512$)** = **`6.97M` params/member (`20.9M` total across 3 seeds) on ReDial** and **`11.97M` params/member (`35.9M` total across 3 seeds) on INSPIRED** — **3.2× to 5.4× larger per member** than claimed!
     2. **Unfair apples-to-oranges baselines:** Every controlled baseline in Table 2 Panels C–D (`Static-Hybrid`, `Best-of-3`, `ARGOS-v1`, `MACS-Style`, `Zero-Shot`) has **`enable_sb_projector=False, enable_dialogue_knn=False, enable_parametric=False, use_multi_query=False`** (`pipeline.py:114–170`). Comparing a system armed with a **20.9M–35.9M parameter supervised neural recommender** + `EASE^R` + Directed Ridge + BM25/BGE Dialogue-$k$NN against baselines deprived of ALL trained collaborative retrievers proves nothing about the neuro-symbolic architecture's recall advantage!
     3. **Missing `col`-only and `w/o collab` ablations:** `ablation_no_collab` is defined in `PRESET_CONFIGS` (`pipeline.py:208`) yet **completely omitted from Table 4**, and the standalone recall of the trained `col` stream (0 LLM calls!) is never reported. Without it, a reader cannot distinguish how much of `0.2823` R@10 comes from the supervised `MV-SBNet`/`EASE^R`/`Dialogue-kNN` stack vs. the 32B LLM!

3. **[P0 — Confounded "Leave-One-Out" QPP/TraceBound Ablations & Broken Dev Calibration]**
   - **Location:** Section 6.3, Table 4 (`main.tex:544–588`), Figure 4 (`main.tex:575–580`) vs. `argos_ns/retrieval/qpp_router.py:213–230`, `argos_ns/llm/prompts.py:31`, and `argos_ns/eval/runner.py:640–666`.
   - **Critique:** Table 4's caption explicitly claims *"modifying exactly one component relative to full ARGOS-NS"*. Yet auditing `qpp_router.py:213–230` exposes that BOTH `ablation_llm_weights` (`LLM-Guessed Weights (TraceBound)`) and `ablation_fixed_wrrf` (`Fixed Static WRRF (3-Stream)`) **hardcode `w_par = 0.0`**, **drop empty-stream masking (`active_mask`)**, and (for `llm`) only prompt the LLM for 3 weights (`prompts.py:31`)!
   - Thus, the paper's centerpiece ablation (`-6.2` pts R@10 "Empirical Proof of Proposition 3 / TraceBound Collapse") simultaneously removes the 4th stream (`par`), removes empty-stream masking, and switches to an unprompted 3-stream weight split. Crucially, the paper **never ablates the actual Proposition 3 control**: (i) **Static 4-Stream Prior $\mathbf{b}=(0.12, 0.14, 0.44, 0.30)$** (with and without $\mathbb{I}[|R_s|>0]$), and (ii) **4-Stream LLM-Guessed Weights** (prompting for all four streams + active masking).
   - **Broken QPP Dev Calibration (`runner.py:660`):** `argos_ns_calibrated` calibrates on dev examples generated by `RuleBasedFallbackBackend`, which produces **zero `parametric_candidates`** (`par` stream empty on 100% of dev examples, vs 96.9% active at test time!). Consequently, 3-fold CV collapses to $\lambda = 0.0$ on ReDial (`max_w_diff = 0.000000` vs `argos_ns` in raw logs — literally identical weights!) and degrades R@10 on INSPIRED (`0.2360` vs `0.2397`).

4. **[P0 — Oracle-Delta Multi-Turn Evaluation & Prompt-Overfitted Synthetic `CRS-HardConst`]**
   - **Location:** Abstract (`main.tex:41`), Section 5.2 (`main.tex:410–415`), Table 3 (`main.tex:494–520`), Section 6.2 (`main.tex:540`) vs. `argos_ns/eval/runner.py:462–492`, `argos_ns/benchmark/build_hard_const.py:180–432`, and `argos_ns/llm/prompts.py:22–28`.
   - **Multi-Turn Evaluation Is Oracle-Delta Only:** `run_multiturn_eval` (`runner.py:470–478`) feeds **gold structured `delta_constraints` and `lifted_exclusions`** directly into `SessionConstraintState.update()` and passes `explicit_constraints = cur_cs` to every method! **No natural-language multi-turn parsing is ever evaluated** (both `ARGOS-NS` and `MACS-Style` trivially get `100.0%`). Calling this *"100.0% multi-turn state tracking"* and *"directly comparable to MACS [10]"* — when real MACS evaluates end-to-end NL multi-turn parsing (72% macro Pass@5) — is a severe misrepresentation.
   - **Extreme Prompt-to-Benchmark Overfitting:** `CRS-HardConst` generates all 500 utterances from **8 fixed Python f-string templates** (`build_hard_const.py:209–422`), with zero human writing or lexical paraphrasing. Worse, `PROFILER_SYSTEM_PROMPT` (`prompts.py:23–27`) encodes **verbatim template phrasing and benchmark-specific priority hacks**: `"starring BOTH X and Y"` (hardcoded `SOFT`), `"actors who worked with director X"` $\to$ `field="director", op="hop2_collab"`, `"co-stars or directors of actor Y"` $\to$ `field="actor", op="hop2_collab"`, `director` $\to$ `CORE`, `actor` $\to$ `SOFT`, `"strictly"/"insist"/"not negotiable"` $\to$ `CORE`, `"ideally"/"preferably"/runtime/studio/country` $\to$ `OPTIONAL`. Evaluating on out-of-template natural paraphrases (or reversed priorities, e.g., core actor + soft director) would likely reveal far lower E2E compliance than `94.54%`.
   - **Missing Same-Lattice Relaxation Baselines:** Comparing exact search over a multi-level gradual lattice strictly against binary drop-only `MACS-Style` (`{0, DROP}`) conflates *having gradual actions* with *exact optimization*. The paper cites `FastDiag` [29] in Section 2.3 yet never benchmarks **Greedy / Hill-Climbing gradual relaxation** or **FastDiag / Weighted MaxCSP** over the **exact same lattice** $\mathcal{L}(c_j)$!

5. **[P1 — Narrow Generalization Scope & Missing Sensitivity/Multi-Seed Studies]**
   - **Single LLM family:** Only `Qwen2.5` (7B/14B/32B-AWQ) is tested; the claimed "decoupled scaling law" lacks cross-family verification (e.g., `Llama-3.1/3.3`, `Gemma-2/3`, `Mistral`).
   - **Single domain (movies only):** Despite framing against e-commerce `MACS` and `DualAgent-Rec`, zero evaluation exists outside movie catalogs (and `CRS-HardConst` reuses the INSPIRED movie KG).
   - **Lucky $n=500$ ReDial subset for all baselines/ablations:** On `redial_500`, `ARGOS-NS` gets `0.3100` R@10 vs `0.2823` on full `n=4,623` ($+2.77$ pts higher); yet 13 of 17 configurations were evaluated only on `n=500`.
   - **No sensitivity analysis or multi-seed LLM variance:** No ablation of priority weights ($\alpha_{\mathrm{opt}}=0.35$), threshold $\tau=3$, lattice step costs $\delta$, WRRF $k_s \in \{25, 60\}$, or prompt phrasing perturbations; and zero interactive/human or simulator-based (`UserSimCRS v2`) evaluation.

---

## Reviewer 3: Clarity, Scope, Novelty & Presentation Critic

**Scores:** Soundness: 2/4 | Presentation: 2/4 | Contribution: 2.5/4 | Overall: **4/10 (Reject — Desk-Reject Risk)** | Confidence: 5/5

### Summary
While the manuscript is well-structured and addresses a timely reliability–recall trade-off for neuro-symbolic CRS, it exhibits a **blatant double-blind anonymity breach**, a **pervasive broken Proposition numbering defect**, **false/inaccurate bibliographic venues**, **overclaimed framing ("LLM-training-free")**, and **multiple figure overlaps and misleading chart labels** that fall short of *Knowledge-Based Systems* publication standards.

### Strengths
1. **Clear high-level narrative:** The tension between unconstrained open-chat recall and rigid symbolic filtering (Section 1) is well-motivated and easy to follow.
2. **Transparent qualitative case study & error taxonomy:** Attempting to ground abstract relaxation cost numbers in a concrete worked example (`C4_006`, Table 8) and failure taxonomy (Table 7) is good practice for Q1 journals.

### Major & Minor Weaknesses (Exact Pointers)

1. **[P0 — Severe Double-Blind Anonymity Violation (Desk-Reject Risk)]**
   - **Location:** Frontmatter (`main.tex:37–38`), Section 1 (`main.tex:69`), and `references.bib:99–104` (PDF pages 1, 2, 18).
   - **Critique:** The submission explicitly declares `Anonymous Author(s) / Submitted for Double-Blind Peer Review`, yet Section 1 (`main.tex:69`) states verbatim: *"This journal article substantially extends **our** preliminary conference paper GRACE [14] (SOICT 2025)"*, while Reference [14] (`references.bib:99–104`) prints all five full author names! This completely reveals author identity and violates double-blind review policy. (Even for journal extensions of conference papers, double-blind manuscripts must refer to prior work in the third person or anonymize the citation during review.)

2. **[P0 — Pervasive Broken "Proposition 3" Cross-Reference Across Entire Paper & Figures]**
   - **Location:** `main.tex:20` (`\newtheorem{proposition}{Proposition}`), Abstract (`line 41`), Section 1 (`lines 69, 74`), Table 1 (`line 103`), Figure 1 (`fig0_architecture.pdf`), Section 6.3 heading & text (`lines 544, 584`), Figure 4 caption (`line 578`), and Section 8 (`line 754`) vs. rendered PDF page 6.
   - **Critique:** Because `proposition` uses an independent counter rather than sharing the `theorem` counter (`\newtheorem{proposition}[theorem]{Proposition}`), PDF page 6 renders **"Proposition 1 (Signal-Aware QPP Rank-Dilution Control)"**. Yet the authors hardcoded the string `"Proposition 3"` in **at least 10 locations** including Figure 1 and Section 6.3's title! There is no Proposition 2 or Proposition 3 anywhere in the paper. Always use `\ref{prop:qpp}` (and share the counter if sequential numbering is desired).

3. **[P1 — Bibliographic & Citation Integrity Errors]**
   - **False peer-reviewed venue (`references.bib:106–112`, PDF p. 18 Ref. [6]):** `fang2024macrs` (*A Multi-Agent Conversational Recommender System*, arXiv:2402.01135) is falsely cited as published in *Proceedings of the 47th International ACM SIGIR Conference (SIGIR), 2024*. Verification via DBLP and Semantic Scholar confirms it is an **arXiv preprint**, NOT a SIGIR 2024 paper!
   - **Preprint cited instead of published venue:** `lin2024awq` (`references.bib:348–355`) is cited as an arXiv preprint instead of **MLSys 2024 (Best Paper Award)**; `raj2026harpo` (`references.bib:217–224`) is accepted at **ACL 2026** (and its ReDial numbers in Table 2 Panel A — `0.0910 / 0.2980 / 0.5020` — should be cross-checked against the camera-ready table, which lists `0.0864 / 0.3005 / 0.4999`).
   - **Missing DOIs/pages & year checks:** `wang2024macrec` (`references.bib:114–120`) and `kemper2024rarec` (`references.bib:122–128`) omit official SIGIR 2024 pages/DOIs (`10.1145/3626772.3657669` and `10.1145/3626772.3657670`) while retaining arXiv notes; `li2026latentcrs` (`10.1145/3770855.3818202`) and `li2026care` (`10.1007/978-3-032-21300-6_13`) carry 2025/2026 CrossRef metadata that should include exact DOIs and verified proceedings years.
   - **BibTeX syntax defect (`references.bib:169`, PDF p. 18 Ref. [25]):** `note = {, arXiv:2507.04722}` produces an ugly double comma `Applied Soft Computing, , arXiv:2507.04722 (2026)`.
   - **Misattribution of `TraceBound` (`main.tex:62`):** `purkayastha2026tracebound` diagnoses multi-step KGQA action controllers on STaRK ("thinking before retrieval", repeated/zero-result calls, exploration budgets) — it does **not** study LLM self-assignment of WRRF retrieval fusion weights.
   - **Missing related literature:** Section 2.3 omits foundational query-relaxation literature in conversational/knowledge-based recommenders (e.g., Mirzadeh et al. 2005; Jannach 2006; Muslea 2004; Weighted MaxCSP) as well as grammar-constrained structured decoding for LLMs (e.g., Outlines / XGrammar), which directly bears on the 7B/14B NL-to-DSL parsing failure.

4. **[P1 — Misleading Framing ("LLM-Training-Free") and Unconvincing Case-Study Quality Claim]**
   - **Framing:** Prominently branding ARGOS-NS as *"LLM-training-free"* (Abstract, Intro, Contributions) while training a **20.9M–35.9M parameter supervised 3-seed neural network (`MV-SBNet`)** on 36,215 labeled ReDial training dialogues creates a false impression of a zero-training system, especially when Table 1 puts `Required` for UniCRS/DCRS and `Free (+SBNet/CF)` for ARGOS-NS (while omitting the actual 20.9M–35.9M parameter count, which is **8×–13× larger** than CARE's 2.7M external recommender!).
   - **Table 8 Case Study (`C4_006`, `main.tex:708–725`):** While ARGOS-NS achieves a lower synthetic relaxation cost (`0.533` vs MACS's `2.350`), inspect the actual Top-3 movies returned: `MACS-Style` returns *Watership Down* (1978, IMDb 7.6, 91m), *Rikki-Tikki-Tavi* (1975, 8.0, 30m), and *Robin Hood* (1973, 7.6, 83m), whereas `ARGOS-NS` returns *Snoopy Come Home* (1972, 7.4, 81m), *Here Comes Peter Cottontail* (1971, 7.5, 60m), and *Rikki-Tikki-Tavi* (1975, 8.0, 30m). Arguably, MACS's recommendations have **higher IMDb quality and comparable year/runtime proximity**, demonstrating that optimizing synthetic lattice cost $J$ does not automatically guarantee better user-perceived recommendation quality without human evaluation!

5. **[P2 — Visual, Figure, and Typesetting Defects in `main.pdf`]**
   - **Page 1 (`main.tex:38`):** Stray trailing comma: `a Submitted for Double-Blind Peer Review,`.
   - **Page 5 (`main.tex:220`):** Theorem 2 proof forward-references `Eq. (18)` (which is not defined until Section 4.4 on page 8).
   - **Page 7, Figure 1 (`fig0_architecture.pdf`):** Hardcodes `(Prop. 3)`; orange label `|M_G(C*)|` collides with the Stage 5 box border/arrow.
   - **Page 9, Algorithm 1 (`main.tex:358, 367`):** Lines 10 and 18 (`if |F_0| >= \tau then return ...`) have severely stretched inter-word spacing in the two-column box.
   - **Page 12, Figure 2(b) (`fig1_pareto_frontier.pdf`):** Direct text overlap between `No-Verifier Ceiling (29.8%)` and `Stage-1 Only`, and the dashed line cuts through `Tier-Gate`.
   - **Page 13, Figure 3(a) (`fig2_hardconst_category_cost.pdf`):** Plots unconstrained `ARGOS-v1` (~90%) and `Static-Hybrid` (~80%) *higher* than `ARGOS-NS` (63.8%) and `MACS-Style` (53.8%) on `C5 Ent-OC` under the y-axis `"Primary Compliance Metric (%)"` without noting that ZRR on C4–C5 does not penalize full-constraint violations — visually contradicting the paper's narrative!
   - **Page 13, Figure 3(b):** Mislabeled `Natural Lang. E2E (n=180)` (actual sample sizes are $n=141$ for ARGOS-NS, $n=133$ for MACS, $n=129$ paired); uses round-half-to-even (`0.0450 -> gap=0.04`, `2.4850 -> 2.48`) instead of standard `0.05` / `2.49`; slight label overflow on the blue bar.
   - **Page 16, Figure 6(a) (`fig5_latency_pareto.pdf`):** `Stage-1 Only (1 Call)` label collides with the `Listwise Rerank` marker.
   - **Page 17, Appendix A (`main.tex:787`):** Cites internal git commit hash `380a7a3` (note: current repo HEAD is `5bddf38`) with no anonymized artifact repository link.

---

## Associate Editor / Area Chair Meta-Review

### Consensus Synthesis
The three reviewers are in strong agreement. The submission tackles an important and practically relevant problem — reconciling high open-chat conversational recall with deterministic symbolic constraint satisfaction and minimum-cost relaxation using local open-weight LLMs — and demonstrates commendable logging discipline.

However, the forensic audit uncovered **six independent P0 deal-breakers** spanning scientific validity, formal correctness, experimental fairness, and double-blind compliance:

1. **Undisclosed Cloze-Masked Target-Turn Evaluation Protocol (R2):** Nearly half of ReDial (45.4%) and over half of INSPIRED (52.4%) test inputs include the recommender's target utterance describing the target movie after `@SUGGESTED_MOVIE`/`[SUGGESTED_MOVIE]`. ARGOS-NS explicitly exploits this via specialized prompts, `MV-SBNet`'s `u_last` view, an undisclosed regex (`pipeline.py:495–502`), and pre-extracted `liked_movies`, while `Zero-Shot LLM` does not — and Table 2 Panel A compares these cloze-completion numbers directly against standard causal CRS SOTA!
2. **Executable Falsification of Theorem 2 & Definition 1(3) Violations (R1):** The actual pipeline returns **5/5 core-violating items** when `exclude_ids` empties `relax_result.matched_ids` (`pipeline.py:667–668, 411–412`), and 39 ReDial creators violate Definition 1(3) set-inclusion monotonicity under `HOP2_COLLAB`.
3. **Fatally Confounded Baselines & "Leave-One-Out" Ablations (R2, R1):** `ARGOS-NS` trains a 20.9M–35.9M parameter supervised neural network (`MV-SBNet`, misreported as `~2.2M/member`) omitted from every baseline and never evaluated standalone; meanwhile, `ablation_llm_weights` ("TraceBound") and `ablation_fixed_wrrf` silently hardcode `w_par = 0.0` and disable empty-stream masking, invalidating the headline `-6.2` pts TraceBound claim, and the static 4-stream prior $\mathbf{b}$ from Proposition 1 is never ablated.
4. **Oracle-Delta Multi-Turn Evaluation & Template-Coupled `CRS-HardConst` (R2):** Multi-turn state tracking ($n=50$) feeds gold per-turn deltas directly into `SessionConstraintState.update()` without ever parsing natural language, invalidating the *"100.0% multi-turn state tracking comparable to MACS"* claim. Single-turn `CRS-HardConst` relies on 8 rigid templates whose exact wording and arbitrary tier rules are baked into `PROFILER_SYSTEM_PROMPT`.
5. **Broken Signed E2E Optimality Gap Metric (R1):** Computing `reported_relax_cost - optimal_relax_cost` over parsed constraints produces negative gaps (5/10 queries at 7B; `-0.8083` on `C4_005` at 32B) that cancel positive error and understate the 7B optimality gap by $6.0\times$ (`0.0555` vs `0.3345`).
6. **Double-Blind Identity Leak, Broken "Proposition 3" Cross-References, & False Citation Venue (R3):** Outing all five authors via *"our preliminary conference paper GRACE [14]"*, mislabeling rendered "Proposition 1" as "Proposition 3" across 10+ locations/figures, and citing arXiv preprint `fang2024macrs` as SIGIR 2024 are unacceptable in a Q1 submission.

### Final Editorial Decision
**REJECT (Reject & Resubmit).** The manuscript cannot be accepted or sent to minor revision in its current state because fixing the cloze-masked evaluation protocol, unconfounding baselines/ablations, fixing Theorem 2 / monotonicity bugs, implementing genuine end-to-end multi-turn parsing, and correcting the E2E optimality-gap metric will require re-running core experiments and substantially revising the claims. If the authors resolve all P0 items and key P1 items below, the core architecture and problem formulation have genuine potential for a strong *Knowledge-Based Systems* resubmission.

---

## Prioritized Fix Roadmap

### P0 — Mandatory Blockers (Must Fix Before Any Resubmission)

1. **Fix Double-Blind Anonymity Leak & Broken Cross-References:**
   - Rewrite Section 1 (`main.tex:69`) in third person (or blind Ref. [14] as *"Anonymous (SOICT 2025)"* for review); remove any identifying metadata.
   - Fix `\newtheorem{proposition}[theorem]{Proposition}` (or replace all hardcoded `"Proposition 3"` strings in `main.tex` and `fig0_architecture.pdf` with `Proposition~\ref{prop:qpp}`).
2. **Resolve Cloze-Masked Target-Turn Protocol & Re-Evaluate Fairly on Standard Causal CRS:**
   - Strip the recommender's masked target utterance (`@SUGGESTED_MOVIE` / `[SUGGESTED_MOVIE]`) from ReDial and INSPIRED inputs, remove the `asking_about_seen` regex hack (`pipeline.py:495–502`), and do not feed asymmetric test-side `explicit_liked_movies` unavailable to `Zero-Shot LLM`. Re-run headline ReDial/INSPIRED evaluations under strict causal history-only CRS protocol (or, if also reporting cloze-masked numbers for GRACE backwards compatibility, label it explicitly as a separate secondary diagnostic table and give `Zero-Shot LLM` identical prompt cues and inputs).
3. **Fix Theorem 2 Counterexample & Definition 1(3) Monotonicity Bugs in Code:**
   - Pass `exclude_ids` into `ExactKGRelaxationEngine.relax()` so cardinality checks evaluate $|F \setminus E_{\mathrm{excl}}| \ge \tau$; **never** fall back to unconstrained `candidate_ids` (`pipeline.py:667–668, 1080–1081`) when `hard_enforced` / $\mathcal{C}_{\mathrm{core}} \neq \emptyset$ is active; enforce `allowed_hard_set` in `_fuse_generative_refine` even when `par_plus_ids` is empty and in `stage1_only`. Add a unit test covering the `exclude_ids` core-exhaustion counterexample!
   - Union `seed_films` into `movies_by_collaborators_of` (`kg/engine.py:384–419`) so $\Match{c^{(l)}} \subseteq \Match{c^{(l+1)}}$ holds for 100% of entities on both ReDial and INSPIRED; align the Introduction's motivating example (`main.tex:58`) with the actual 2-hop graph semantics (or implement actual `Director -> Film <- Crew/Actor -> DirectedBy` collaborator traversal).
4. **Fix E2E Optimality Gap Metric & Multi-Turn Evaluation:**
   - Compute E2E relaxation cost externally against the **gold** constraints (charging full drop cost $\alpha_j$ for any omitted/violated gold non-core constraint and disqualifying core violations) so negative optimality gaps are impossible; report both coverage (number of recovered queries) and true non-negative optimality gap.
   - Implement and evaluate **true natural-language end-to-end multi-turn state tracking** (where Stage 1 parses each turn's utterance to produce deltas and lifted exclusions, without passing gold `delta_constraints` / `lifted_exclusions`!) alongside the Gold protocol, and clearly separate Gold vs E2E in Abstract, Table 3, and Conclusion.
5. **Unconfound Controlled Baselines, "Leave-One-Out" Ablations, and `MV-SBNet` Reporting:**
   - Correct `MV-SBNet`'s reported parameter count (`6.97M`/member = `20.9M` total on ReDial; `11.97M`/member = `35.9M` total on INSPIRED) and drop misleading "zero-training" phrasing (state clearly: *"frozen LLM + trained 21M–36M behavioral projector"*).
   - Report standalone **`col`-only (zero LLM calls)** and **`w/o collab`** performance so the trained CF contribution is transparent, and run **retriever-matched baselines** (`Static-Hybrid+CF`, `MACS-Style+CF`) so architectural gains are isolated from supervised CF gains.
   - Fix `ablation_llm_weights` and `ablation_fixed_wrrf` (`qpp_router.py:213–230`, `prompts.py:31`) to support all 4 streams (including `par`!) and add the missing **Static 4-Stream Prior $\mathbf{b}=(0.12, 0.14, 0.44, 0.30)$** ablation (with and without $\mathbb{I}[|R_s|>0]$) to genuinely test Proposition 1 Part (2).
   - Fix `argos_ns_calibrated` dev calibration (`runner.py:660`) by generating dev profiles with the actual LLM (including `par`) rather than `RuleBasedFallbackBackend`.
6. **De-Couple `CRS-HardConst` from System Prompts & Add Same-Lattice Baselines:**
   - Create a held-out **paraphrased / natural-phrasing `CRS-HardConst` test set** (diverse human/LLM paraphrases + reversed core/soft priority assignments) and remove benchmark-specific template heuristics (`"starring BOTH X and Y"`, hardcoded `actor=SOFT`) from `PROFILER_SYSTEM_PROMPT`.
   - Benchmark Exact UCS against **Greedy gradual relaxation** and **FastDiag** over the **same gradual lattice** $\mathcal{L}(c_j)$ to separate lattice design from search optimality.

### P1 — High-ROI Levers (Borderline $\to$ Solid Q1 Accept)

1. **Rename "Branch-and-Bound" to Exact Best-First / Uniform-Cost Search** (or implement genuine admissible lower-bound heuristic / incumbent pruning if keeping the B&B name); fix Corollary 1's $O(E m^2)$ term and free variable $l_j$; align Proposition 1's formula with Eq. (17) `(0.4 + 0.6 \sigma_s)` and honestly report active-`con` QPP diagnostics on both ReDial and INSPIRED.
2. **Broaden Generalization Beyond Qwen2.5 & Movies:** Add at least one second open-weight LLM family (e.g., `Llama-3.1-8B/70B` or `Gemma-2/3`) to verify the decoupled scaling law, plus a small cross-domain catalog stress test (e.g., Amazon e-commerce subset with price/brand/rating lattices directly matching `MACS`) or interactive evaluation (`UserSimCRS v2` / small human study on relaxation utility).
3. **Run Full-Split Baselines & Proper Family-Wise Multiple-Testing Correction:** Evaluate key baselines/ablations on full ReDial ($n=4{,}623$) to eliminate the $+2.77$ pt `n=500` sampling optimism; apply Holm–Bonferroni correction across the full comparison family in Table 4; add hyperparameter sensitivity sweeps ($\alpha_{\mathrm{opt}}, \tau, k_s$).
4. **Fix All Citation & Bibliography Errors:** Change `fang2024macrs` from SIGIR 2024 to `@misc` arXiv; upgrade `lin2024awq` to MLSys 2024 and `raj2026harpo` to ACL 2026; add missing SIGIR 2024 pages/DOIs to `wang2024macrec` and `kemper2024rarec`; fix `note = {, arXiv:2507.04722}` in `wang2026lumicrs`; calibrate `TraceBound` attribution; add classical KBRS query-relaxation and constrained-decoding citations.

### P2 — Presentation, Table & Figure Polish

1. Fix Table 6 stage-latency arithmetic (`1,478.53 ms` vs `1,477.9 ms`) by computing all rows over the exact same cold $n=4{,}123$ (or fully uncached $n=4{,}623$) cohort; fix Table 3 Panel B `States (mean)` to distinguish all-180 vs relaxation-triggered-152 means.
2. Fix all visual collisions inspected in `main.pdf`:
   - Frontmatter stray comma (`main.tex:38`);
   - Figure 1 (`fig0_architecture.pdf`): `Prop. 1` label and `|M_G(C*)|` arrow overlap;
   - Algorithm 1 (`main.tex:358, 367`): break `if/then/return` onto separate lines to eliminate word stretching;
   - Figure 2(b) (`fig1_pareto_frontier.pdf`): move `No-Verifier Ceiling (29.8%)` and `Stage-1 Only` labels apart;
   - Figure 3(a) (`fig2_hardconst_category_cost.pdf`): clarify or replace C4–C5 metric with **Core-Valid ZRR** (or clearly annotate why unconstrained `Static-Hybrid`/`ARGOS-v1` have high raw ZRR despite low CPR);
   - Figure 3(b): correct `n=180` $\to$ actual evaluated counts (`n=141/133`, `paired n=129`), fix rounding (`0.05` / `2.49`), and prevent label overflow;
   - Figure 6(a) (`fig5_latency_pareto.pdf`): reposition `Stage-1 Only (1 Call)` away from the `Listwise Rerank` marker.
3. Replace internal commit hash `380a7a3` in Appendix A with a working anonymized reproduction repository link (e.g., Anonymous GitHub / OSF) and fix the "stratified sampling" phrasing in Section 5.1 (`main.tex:408`).
