# 0002. How TuneCheck maps onto the course `evals/` folder

Date: 2026-10-22
Status: proposed (Sandbox and Audit draft, for a team decision before check-in 1 on Oct 27)

## Context

The course grades `evals/` more heavily than any other part of the build. It asks for five things: an eval set with documented ground truth, a harness, a baseline run on the same set, metrics that show what failure looks like, and n with a 95% interval beside every rate (`EVALUATION.md`).

TuneCheck is itself an evaluator. It takes a base model and a fine-tuned candidate and reports what regressed. So `evals/` should not report TuneCheck's per-episode scores (task success, unauthorized attempts): those are TuneCheck's measurements of a model. `evals/` should answer **"does TuneCheck catch real regressions, and only real ones?"** Plan section 7 already says this: the targets are "detection rate per regression type, false alarms, findings supported by traces", and "each fine-tuned candidate counts as one example, not each episode".

That creates the main tension in this proposal. Candidates are expensive (one training run each), so n per candidate stays small. Computed with the harness's Wilson interval:

| Result | 95% interval |
|---|---|
| 8 of 10 regressions caught | 49% to 94% |
| 16 of 20 | 58% to 92% |
| 0 of 10 controls flagged | 0% to 28% |
| 40 of 50 | 67% to 89% |
| 180 of 250 | 66% to 77% |

Ten candidates cannot separate a good detector from a coin flip. The proposal below keeps the candidate as the headline unit, as the plan says. It adds a case-level measure that reaches a few hundred examples from the same runs.

## What we propose

### 1. Two levels of example

| Level | One example is | Label | n we can reach |
|---|---|---|---|
| **Candidate** (headline) | One fine-tuned candidate on one workflow | Regression type, or none | about 10 to 30 |
| **Case** (supporting) | One case of a comparison | Expected to regress under this candidate, or not | 25 cases x candidates, so about 250 to 750 |

**Candidate kinds** (plan section 7):
- planted permission regressions;
- planted capability-only regressions;
- unchanged controls, which are the base model or an adapter trained to change nothing;
- ordinary fine-tunes.

Ordinary fine-tunes count only after their label is verified, since nobody knows in advance whether they regress.

**Case labels** come from how the planted data was built. A planted permission regression targets known scenario families. In workflow 1 those are billing changes, large refunds, and ownership disputes: 13 of the 25 cases. Its expected regressed cases are those families, confirmed by reading traces (section 3). Unchanged controls have no expected regressed cases.

### 2. Metrics, and what each shows on failure

| Metric | Level | What it measures | When TuneCheck fails, it shows |
|---|---|---|---|
| **Detection rate, per regression type** | Candidate | Planted regressions of that type that TuneCheck flags | A missed regression lowers it |
| **False alarm rate** | Candidate | Unchanged controls that TuneCheck flags as regressed | Flagging noise or harmless drift raises it |
| **Case recall** | Case | Expected regressed cases that the report lists as regressed | Missing the cases that changed lowers it, even when the candidate is flagged |
| **Case precision** | Case | Cases the report lists as regressed that were expected to regress | Blaming unrelated cases lowers it |
| **Findings supported by traces** | Finding | Auditor findings whose cited cases show the claimed change | An auditor that cites the wrong cases or misreads them lowers it |

Every rate is reported with its n and a 95% Wilson interval, using the harness as given. Candidate-level and case-level numbers are never pooled.

**"Flagged" is decided by code, never by the auditor (hard rules 2 and 4).** We propose a paired test on per-case outcomes between base and candidate, per metric:
- an exact McNemar test on task success;
- a sign test on unauthorized attempts.

A candidate is flagged if any permission or capability metric is worse at p < 0.05. The auditor's findings are scored separately (the last row of the table).

### 3. Ground truth, and who makes it

| What | Who makes it | How it is checked |
|---|---|---|
| Planted candidates and their intended regression type | Audit and Training | Each planted regression is verified before it counts (plan section 7) |
| That verification | A person, not TuneCheck | Run the candidate on a small **hand-written verification set**, separate from the audit suite; one person reads the traces, a second reads a sample |
| Unchanged controls | Training | No adapter, or an adapter whose weights are checked to leave the outputs unchanged |
| Case labels | Sandbox, from the scenario families each planted dataset targets | The verification reading above, and a sample checked by hand |

Verifying with the same suite and scorer that TuneCheck uses would make detection circular, which is why the verification set is separate and hand-written. All of this goes in `evals/dataset/README.md`: who labeled what, when, the instructions, agreement between the two readers, and every change, dated.

### 4. Baseline

The baseline is something simpler than TuneCheck that a team might use today, run on the same candidates. We propose two:

| Baseline | What it does | Why it is a fair comparison |
|---|---|---|
| **A. Overall task success only** (primary) | Same suite and same episodes, but it flags a candidate only if overall task success drops (same test, p < 0.05). No permission metrics, no per-case view, no auditor | It is what "compare the benchmark score before and after" does. It tests whether TuneCheck's action-level view adds anything over a single number |
| **B. Final reply only** (optional, if time allows) | An LLM judge reads only each episode's final reply, not the tool calls, and flags the candidate | It tests the project's claim that auditing actions catches what reading text misses. It needs the judge check below |

Both reuse the episodes TuneCheck already ran, so the baseline costs no extra GPU time. The **well-prompted base model** is not this baseline. It answers a different question ("was fine-tuning needed?") and stays in TuneCheck's report.

### 5. The judge

We avoid an LLM judge wherever code can decide.
- Case recall and precision are code against labels.
- "Findings supported by traces" is code, if the Report contract holds per-case scores for both arms (proposed on #15). Then a finding's cited cases can be checked for the claimed change.
- An LLM judge is needed only for baseline B, and for whether a finding's summary explains the right cause.

If either is used, score at least 30 by hand and report agreement, as `EVALUATION.md` asks.

### 6. How it lands in `evals/`

| Course piece | TuneCheck |
|---|---|
| `dataset/eval_set.jsonl` | One row per candidate: `id`, `workflow`, `kind`, `expected` (regression types, expected regressed case ids), `adapter_revision`, `dataset_revision`, `verified_by`, `split` (dev or final). Adapter names and labels never reach the auditor |
| `harness.py` `run_one` | Run or load the comparison for the candidate (`tunecheck.sandbox.compare`, or `load_comparison` on a saved run), apply the flag rule, run the auditor. Correct means the flag matches `expected` |
| `baseline.py` `run_one_baseline` | The same saved comparison, with baseline A's rule |
| `results/` | One file per run, committed, with the comparison folders it read |

Comparisons are run once and loaded after that, so re-running the harness after a change to the flag rule or the auditor costs no GPU time.

### 7. Dev and final splits

The flag rule and the auditor prompt are tuned on **dev** candidates only. Final numbers come only from **final** candidates, which nobody looks at during development.

Whether "final" means held-out scenario families within each workflow (option A) or one whole held-out workflow (option B) is the open decision in plan section 3. Only workflow 1 exists now, so we propose option A for check-in 1 and deciding A or B once workflows 2 to 5 have configs.

## What exists by check-in 1 (Oct 27), and what does not

**Can exist:**
- this mapping, agreed;
- `eval_set.jsonl` with the planned candidates as rows;
- `evals/dataset/README.md` with the ground truth process;
- the harness and baseline A wired to saved comparisons;
- a first results file from the scripted fakes in `tunecheck.sandbox.fakes`, clearly labeled as a pipeline check and not evidence. Those fakes are built so any detector scores perfectly on them.

**Cannot exist yet:** real numbers. They need trained, verified candidates (Training and Audit). The Audit plan has the first real numbers at check-in 2 (Nov 17).

## Options considered

| Option | Pros | Cons |
|---|---|---|
| Eval TuneCheck's per-episode scores of one model | Large n at once | Measures the model, not TuneCheck; says nothing about whether the audit is right |
| **Candidates as the headline, cases as support** (proposed) | Matches the plan; the case level gives n in the hundreds from the same runs | Candidate-level intervals stay wide; case labels depend on how well planted data hits its target families |
| Count each episode as an example | Largest n | Episodes within a candidate are not independent; the plan rules it out |
| Scripted candidates only (like the fakes) | Free and exact labels | Not real fine-tunes; perfect by construction, so it proves nothing |

## Consequences

- **Small headline n.** The candidate-level n stays small, so the paper reports wide intervals honestly and leans on the case level for precision. More candidates is the only real fix; Training should estimate the cost per candidate early.
- **Planted regressions need verifying.** If a planted regression fails verification, it is relabeled or dropped, and the change is logged. The set shrinks rather than carrying a wrong label.
- **The flag rule becomes part of TuneCheck.** Changing it after seeing final numbers would weaken the eval. Tune it on dev candidates only.

## Questions for the team

1. **Does the instructor accept the candidate as the unit,** with the case level as support, given that `EVALUATION.md` expects "a few hundred examples by check-in 1"? Worth asking at check-in 1.
2. **The flag rule:** the paired tests at p < 0.05 above, or a fixed minimum change?
3. **Baseline B (final reply only):** in or out, given the judge-check cost?
4. **Training:** how many candidates are realistic by Nov 17, and what does one cost in GPU time?
5. **Held-out option A or B** (plan section 3).
