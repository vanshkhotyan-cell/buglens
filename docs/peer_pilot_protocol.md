# Proposed peer pilot for BugLens

**Status** Draft for faculty and institutional review. No recruitment, participant sessions or human data collection took place during this milestone.

**Question** Can a peer find the workspace, confirm an attempt, interpret a replay and complete a distinct practice item with a self-explanation? This is a usability pilot. Educational efficacy and diagnostic accuracy require a different study.

**Before recruitment** A faculty sponsor should determine the applicable institutional approval route, age eligibility, permitted recruitment, storage, retention, deletion and consent process. Obtain approval and voluntary informed consent before any session. For minors, follow the approved guardian permission and participant assent process. Participation and withdrawal should have no effect on grades or team standing.

**Proposed session** Use a scripted synthetic question, an isolated demonstration database and a fresh browser session. Ask the participant to locate navigation, confirm the fraction example, explain what the trace claims, complete a practice question, and locate the dashboard. Include one unsupported question to check whether abstention is understood. The facilitator can assist after recording a requested hint under the approved protocol.

**Minimum observations** Subject to approval, record task completion, navigation hints and a brief coded description of the first obstacle. Avoid names, account IDs, private learner codes, screen recordings, raw working and identifiable quotations. Explain local storage before use, permit skipping or stopping at any time, and follow the approved deletion and withdrawal procedure. Confirm storage isolation and deletion with synthetic records before recruitment.

**Reporting** Summarize task counts with denominators and describe interface problems. Separate assisted from independent completion and report missing observations. A small convenience pilot can guide interface changes. It cannot estimate classroom learning gains. Faculty should review the findings before any wider study.

### Offline paired analysis rehearsal

Only the synthetic fixture has been analyzed. Run `.venv/bin/python -m experiments.pilot_analysis experiments/fixtures/synthetic_paired_scores.csv`. Each anonymous row contains paired pre and post scores on the same 0–1 scale. The two-column schema excludes identifiers. Blank scores mark missing observations. Invalid text and out-of-range scores are rejected. Complete pairs contribute to mean within-row change; incomplete rows are counted separately without imputation. A deterministic 2,000-draw paired percentile bootstrap supplies a descriptive interval for two or more complete pairs. With no complete pairs the mean is undefined.

The fixture contains three complete pairs and one incomplete pair. Mean change is +0.067, with an interval of approximately [−0.20, +0.20]. This is a software check using invented scores. Any addition of paired assessments to the proposed usability protocol requires prior faculty and institutional review, consent and the applicable assent process.
