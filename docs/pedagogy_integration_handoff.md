# Pedagogy integration handoff

## Runtime contract

On explicit confirmation, the Streamlit workspace freezes a submission ID, question and answer. Farman’s `replay_attempt` recognizes the five authored question shapes and a bounded numeric composite of the form a+b*c−(d−e). It passes the question through Shivam’s parser and scope gate, runs the registered operators, and compares predictions with the submitted final answer and independently verified solution. An applicable replay may still fail to match. The trace supports a candidate explanation for the answer. A final answer alone cannot establish the student’s mental process.

Vansh’s symbolic likelihood and fusion policy use a uniform prior, symbolic evidence and zero neural weight. The UI reports the highest misconception probability, while the console also shows the six-class posterior and entropy. A discriminating single match can trigger TEACH at 0.80. Competing matches can trigger PROBE with an unused eligible candidate and expected information gain of at least 0.15 bits. The budget is two probes. An unsupported or unrecognized answer abstains. Live probes reuse authored two-outcome models for the matching families. Their likelihoods are provisional.

Farman’s lesson builder requires a TEACH decision plus an applicable matching replay for the same family whose prediction differs from the correct result. The four teaching moves compare the rules on a counterexample, explain the correct rule, check the submitted question and transfer the rule to practice. The bounded SymPy calculations use common denominators, binomial expansion, multiplication precedence, sign distribution and equation substitution. Practice answers use exact numeric comparison or supported expanded-polynomial notation. Reflection text stays in session. Opt-in profiles store bounded learning events in SQLite. Repeated renders reuse the submission ID. Independent BKT family marginals stay separate from the diagnostic class posterior.

## Midway baseline

The intake bank contains five fixed questions. Each family has one default counterexample and two authored practice prompts. The lesson builder previously excluded the original from practice, but never excluded it from the counterexample. The curated precedence, bracket and equation questions were identical to their counterexamples. A fixed first eligible practice prompt also recurs across attempts. When the default anchor collides with the original, the builder now selects the other authored example and excludes both displayed prompts when selecting practice. The original still appears deliberately in its own correction. General practice on abstention is labeled separately.

The inspected branches contain probe template and verified-candidate **types** plus authored probe models. No callable dynamic, verified practice generator was found. If Shivam later supplies one, connect its output at lesson practice selection, after a verified teaching match. Require a family match, correct solution, discriminating bug prediction and question distinct from both preceding prompts. Keep the item stable across Streamlit reruns.

## Phase 7 workspace

The labeled main-page navigation remains available with the sidebar closed. AI Tutor is the entry route. Reasoning Review preserves the confirmed submission and Adaptive Practice retains the answer and reflection across navigation. Overview manages opt-in anonymous profiles. My Progress and Review Queue read only the attached profile. The Judge Console owns the separate contract fixtures. Research Analytics reads saved simulation outputs.

Practice accuracy uses correct divided by correct plus known-rule-error practice events. Unclassified responses remain visible in the history. Independent model estimates and session-start relapse adjustments use the existing tracer. The review page delegates eligibility, ordering and one-review-per-family enforcement to the queue and tracer.

## Phase 8 practice provider

Source inspection at `origin/dev/shivam` (`d167b85`) and `origin/main` (`ecb2b6d`) found the same symbolic package as the Phase 7 checkout. Both branches expose parsing, scope checks, five bug operators, exact numeric evaluation and candidate data types. The generation benchmark summarizes supplied results. The provisional sampler lives in `buglens/pedagogy/practice_provider.py` and runs offline.

### Selection and verification

`issue_item` accepts a family, a set of excluded fingerprints, a Python `Random` instance and either a profile store or a guest history. Its injectable sampler accepts `(Family, Random)` and returns a bounded prompt string or `None`. For Shivam's handoff, adapt the final generator at this callable boundary. Retain history reservation, the acceptance checks and the returned `PracticeItem` containing the existing worked `Example`, fingerprint and source label. New mathematical shapes will also need a verified worked-solution adapter.

Templates sample proper fractions, numeric or algebraic binomial squares, addition with multiplication, subtraction of a bracketed difference and one-step additive equations. Sampled constants stay between 0 and 20. Verification caps prompt length at 120 and literal magnitudes at 25. The family-specific worked solver verifies the correct solution with bounded SymPy operations or equation substitution. The parser and scope gate check the mathematical structure. The operator registry must produce exactly one applicable replay from the requested family. Its prediction must agree with the independently calculated rule error and differ from the correct answer. Numeric expressions receive an additional exact rational evaluation. Algebraic squares use the existing operator's unsimplified square-of-each-term representation.

Each request tries up to 32 sampled candidates. Both authored fallback prompts pass the same verifier and exclusions. The UI labels a fallback explicitly and offers a retry if every candidate fails. A sampling budget can expire even when the mathematical space still contains eligible questions.

### Delivery, history and feedback

The lesson builder supplies the family, confirmed evidence, correction and contradiction anchor. The learner receives the generated transfer question when opening Adaptive Practice. Direct entry uses the greatest current active probability among families with classified evidence. With no such evidence it draws a neutral family. The session caches the issued question, a separate event ID and the answer draft. Editing a reflection or navigating between pages keeps the question stable. Advancing or changing the diagnostic context starts another question.

The review queue supplies eligible families in its existing order. Only the next family's interactive review is generated. Its cached question survives reruns and changing pages. Review submission still uses the original one-review constraint. The Judge Console fixtures and the saved simulation retain their original authored inputs.

Fingerprints hash the parsed structure with normalized operand order for addition and multiplication. Subtraction, fraction structure and grouping stay significant. Displayed practice and review share the most recent 24 identifiers per family. Current original, counterexample and outstanding activity exclusions supplement this window. A profile reserves a question and trims history in a SQLite write transaction. Successful first submission refreshes its recency in the event transaction. The new table stores only the profile ID, family and hash. Guest history lives in the browser session and demo history uses the separate demo store. Existing profiles gain history from their first Phase 8 display. Older event rows do not contain question fingerprints.

The verifier accepts exact numeric equivalents and bounded expanded quadratics, including reordered terms. Unsupported notation receives unclassified feedback. Only the first saved response for an issued item updates learner memory. A successful completed targeted lesson may also apply the existing remediation transition. Neutral practice records the classified observation alone. Explanations stay in session.

### Seeded evaluation

Run `.venv/bin/python -m experiments.evaluate_practice` from the checkout. Each family used its own stream seeded with 8100 through 8104. This run excluded every earlier fingerprint for that family across 100 requests. Production uses the rolling window above.

| Family | Requests | Dynamic items | Invalid candidates | Duplicate candidates skipped | Unique issued | Fallbacks |
|---|---:|---:|---:|---:|---:|---:|
| Fraction addition | 100 | 100 | 0 | 4 | 100 | 0 |
| Binomial square | 100 | 100 | 0 | 212 | 100 | 0 |
| Operator precedence | 100 | 100 | 14 | 4 | 100 | 0 |
| Bracket subtraction | 100 | 100 | 0 | 0 | 100 | 0 |
| Transposition sign | 100 | 100 | 0 | 17 | 100 | 0 |

The run issued zero duplicate questions and had zero unavailable requests. Binomial squares retried most often because the algebraic template has only 15 offsets and commuted numeric sums share a fingerprint. These counts describe the specified seeds and bounded templates. Classroom effectiveness and broader symbolic equivalence require separate evaluation.

## Safe Git handoff

The tracked trees of the verified remote Farman, Vansh and main tips match. No branch merge is needed for this demonstration. The histories diverge despite matching files. The local edits are on Farman’s checkout only.

```sh
git status --short --branch
git rev-parse HEAD
git ls-remote --heads origin main dev/farman dev/vansh dev/shivam
git diff --stat origin/main origin/dev/farman
git diff --check
git diff
git ls-files --others --exclude-standard
```

Before publication, review new files as well as tracked diffs. If remote tips change, refresh remote-tracking refs with `git fetch origin` and repeat the tree comparison. Once Farman approves a reviewed commit, the team can apply that single commit on a fresh branch based on the current main and open a review. If schemas, the replay adapter or the UI have overlapping edits, stop and reconcile with the owner before publication. Keep shared symbolic and fusion implementations intact.

### Phase 10 learner memory

The learner dashboard, review queue and practice provider share the learner-scoped tracer. See [Learner memory and revision](learner_memory_and_revision.md) for reconstruction, verification and privacy boundaries. Any conversion of independent family estimates into a categorical diagnostic prior requires an explicit joint modeling decision. The diagnostic adapter and published simulation results retain their existing contracts.

### Phase 11 research handoff

Run the separate final evaluation using [the reproduction guide](research_reproduction_guide.md). The original Midway artifacts and team-owned inference pipeline retain their original provenance. The [methodology](final_evaluation_methodology.md) documents which claims the generated artifacts support, including template exhaustion and inconclusive paired comparisons.

### Final integration gate

Locally available origin/main ecb2b6d, origin/dev/shivam d167b85 and origin/dev/vansh 955b0d1 were inspected without checkout. These are local remote-tracking snapshots. Shivam's schema includes VerifiedCandidate(template_id, family_split_id, question, correct_answer, bug_answers, applicable_families). His snapshot contains the parser, scope gate and symbolic operators but no final generator service. Adapt the question field at the sampler boundary, normalize candidate family IDs, validate its band and answer keys against verify and classify, and keep issue_item responsible for atomic exclusion/reservation. Test rival-rule collisions and unavailable output before adopting a candidate source.

Vansh's branch exposes temperature fitting, pooling, ECE, expected information gain and selective decisions. Its predict entry point is a placeholder and models contains no trained weights. Request a versioned prediction callable, class ordering, weights, calibration artifact and disjoint calibration/test split manifest. Fit thresholds on calibration data only, evaluate on held-out examples, test TEACH/PROBE/ABSTAIN and unavailable inference through the existing diagnostic adapter, then compare outputs before enabling inference. The five BKT Bernoulli marginals remain independent. Any categorical prior conversion needs a joint modeling decision.
