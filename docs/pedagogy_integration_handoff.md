# Pedagogy integration handoff

## Runtime contract

On explicit confirmation, the Streamlit workspace freezes a submission ID, question and answer. Farman’s `replay_attempt` recognizes the five authored question shapes and a bounded numeric composite of the form a+b*c−(d−e). It passes the question through Shivam’s parser and scope gate, runs the registered operators, and compares predictions with the submitted final answer and independently verified solution. An applicable replay may still fail to match. The trace supports a candidate explanation for the answer. A final answer alone cannot establish the student’s mental process.

Vansh’s symbolic likelihood and fusion policy use a uniform prior, symbolic evidence and zero neural weight. The UI reports the highest misconception probability, while the console also shows the six-class posterior and entropy. A discriminating single match can trigger TEACH at 0.80. Competing matches can trigger PROBE with an unused eligible candidate and expected information gain of at least 0.15 bits. The budget is two probes. An unsupported or unrecognized answer abstains. Live probes reuse authored two-outcome models for the matching families. Their likelihoods are provisional.

Farman’s lesson builder requires a TEACH decision plus an applicable matching replay for the same family whose prediction differs from the correct result. The four teaching moves compare the rules on a counterexample, explain the correct rule, check the submitted question and transfer the rule to practice. The bounded SymPy calculations use common denominators, binomial expansion, multiplication precedence, sign distribution and equation substitution. Practice answers use exact numeric comparison or supported expanded-polynomial notation. Reflection text stays in session. Opt-in profiles store bounded learning events in SQLite. Repeated renders reuse the submission ID. Independent BKT family marginals stay separate from the diagnostic class posterior.

## Repetition and navigation

The intake bank contains five fixed questions. Each family has one default counterexample and two authored practice prompts. The lesson builder previously excluded the original from practice, but never excluded it from the counterexample. The curated precedence, bracket and equation questions were identical to their counterexamples. A fixed first eligible practice prompt also recurs across attempts. When the default anchor collides with the original, the builder now selects the other authored example and excludes both displayed prompts when selecting practice. The original still appears deliberately in its own correction. General practice on abstention is labeled separately.

The inspected branches contain probe template and verified-candidate **types** plus authored probe models. No callable dynamic, verified practice generator was found. If Shivam later supplies one, connect its output at lesson practice selection, after a verified teaching match. Require a family match, correct solution, discriminating bug prediction and question distinct from both preceding prompts. Keep the item stable across Streamlit reruns.

Navigation lives entirely inside `st.sidebar`, with a radio control whose label is hidden. Page configuration leaves the initial sidebar state at Streamlit’s default. When the sidebar collapses, its expander is the only global navigation cue. For the next UI pass, start with `initial_sidebar_state="expanded"` and test desktop and narrow layouts. If narrow layouts still hide destinations, expose a labeled page selector in the main area.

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
