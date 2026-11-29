# Pedagogy integration handoff

## Runtime contract

On explicit confirmation, the Streamlit workspace freezes a submission ID, question and answer. Farman’s `replay_attempt` recognizes the five authored question shapes and a bounded numeric composite of the form a+b*c−(d−e). It passes the question through Shivam’s parser and scope gate, runs the registered operators, and compares predictions with the submitted final answer and independently verified solution. An applicable replay may still fail to match. The trace supports a candidate explanation for the answer. A final answer alone cannot establish the student’s mental process.

Vansh’s symbolic likelihood and fusion policy use a uniform prior, symbolic evidence and zero neural weight. The UI reports the highest misconception probability, while the console also shows the six-class posterior and entropy. A discriminating single match can trigger TEACH at 0.80. Competing matches can trigger PROBE with an unused eligible candidate and expected information gain of at least 0.15 bits. The budget is two probes. An unsupported or unrecognized answer abstains. Live probes reuse authored two-outcome models for the matching families. Their likelihoods are provisional.

Farman’s lesson builder requires a TEACH decision plus an applicable matching replay for the same family whose prediction differs from the correct result. The four teaching moves compare the rules on a counterexample, explain the correct rule, check the submitted question and transfer the rule to practice. The bounded SymPy calculations use common denominators, binomial expansion, multiplication precedence, sign distribution and equation substitution. Practice answers use exact numeric comparison or supported expanded-polynomial notation. Reflection text stays in session. Opt-in profiles store bounded learning events in SQLite. Repeated renders reuse the submission ID. Independent BKT family marginals stay separate from the diagnostic class posterior.

## Repetition and navigation

The intake bank contains five fixed questions. Each family has one default counterexample and two authored practice prompts. The lesson builder previously excluded the original from practice, but never excluded it from the counterexample. The curated precedence, bracket and equation questions were identical to their counterexamples. A fixed first eligible practice prompt also recurs across attempts. When the default anchor collides with the original, the builder now selects the other authored example and excludes both displayed prompts when selecting practice. The original still appears deliberately in its own correction. General practice on abstention is labeled separately.

The inspected branches contain probe template and verified-candidate **types** plus authored probe models. No callable dynamic, verified practice generator was found. If Shivam later supplies one, connect its output at lesson practice selection, after a verified teaching match. Require a family match, correct solution, discriminating bug prediction and question distinct from both preceding prompts. Keep the item stable across Streamlit reruns.

## Phase 7 workspace and Phase 8 handoff

The labeled main-page navigation remains available with the sidebar closed. AI Tutor is the entry route. Reasoning Review preserves the confirmed submission and Adaptive Practice retains the answer and reflection across navigation. Overview manages opt-in anonymous profiles. My Progress and Review Queue read only the attached profile. The Judge Console owns the separate contract fixtures. Research Analytics reads saved simulation outputs.

Practice accuracy uses correct divided by correct plus known-rule-error practice events. Unclassified responses remain visible in the history. Independent model estimates and session-start relapse adjustments use the existing tracer. The review page delegates eligibility, ordering and one-review-per-family enforcement to the queue and tracer.

For Phase 8, supply a callable provider at the practice-selection point in `build_lesson`. Agree on family ID, original question, counterexample exclusions, item identity and independently verified correct and rule-error answers. Adapt each accepted item into the existing `Example` representation. Cache it for the confirmed submission. Exercise failure, unsupported notation, duplicate questions and equivalent correct/error values against the authored fallback before enabling the provider. The current checkout exposes candidate schemas and symbolic operators but has no callable verified practice generator.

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
