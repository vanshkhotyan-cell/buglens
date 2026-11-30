# Phase 11 evaluation methods

The final experiment runs alongside the original 500-request generator evaluation and the original simulated learner study. Its inputs are seeded draws, public code and a synthetic four-row score fixture. The runner never reads the application's learner database.

## Generator

Each family and band receives 100 requests under each of two exclusion policies. The matched streams start at seed 8100 plus three times the family index plus the band index. The production selector tries at most 32 candidates with authored fallback disabled for band-specific requests. Rolling mode excludes the last 24 issued fingerprints. Strict mode excludes all earlier fingerprints in that cell. Empty requests consume the budget and remain in the availability denominator. Mean selection latency includes retries and excludes the subsequent audit checks and SQLite reservation cost.

The evaluator checks both canonical answers with the application classifier and reruns the symbolic operators to count items with no applicable rival. These checks use the same mathematical implementation as the product. They measure internal consistency. Independent validation by a mathematical annotator would answer a different question.

Rolling selection issued 1,059/1,500 items, and strict selection issued 884/1,500. All 1,943 issued items passed the three checks. Strict binomial diversity was 10 foundation, 7 intermediate and 13 advanced fingerprints. A cell reaching 100 establishes a lower bound on its template space. Distinct counts are cell-specific. The counts across exclusion modes overlap.

## Adaptive policy and simulation

Fifteen deterministic checks exercise the deployed policy, tracer, review scheduler and a provider exhaustion case. A stricter four-correct promotion threshold leaves the example at foundation where the default promotes it. Every contiguous 13-delivery window of the 40-step rotation scenario covered five families. This is a property of that trace.

The separate matched study reuses the original study's population model, seeded SQLite study clock, gain, censoring and bootstrap functions. Each scenario uses 24 synthetic profiles per seed (17 and 41), copied into four arms. Identical profile-level draws drive initial states, individual learning and relapse rates, assessments and slot-level randomness across arms. There are five sessions, each advancing the simulated clock one day. Each active arm spends its first slot on a rotating family diagnostic and its remaining two slots on practice or review. The control receives the same pre/post forms and relapse exposure with zero activity slots.

Targeted arms use the actual BKT update, review scheduler and recommendation function. A diagnostic error confirms its family for the session. Fixed targeting holds the presented band at foundation; adaptive targeting uses the recommended band. The random arm samples uniformly from five topics. The study represents one binary assessment per family, allows lucky correct responses and slips, and assumes all practice/review slots deliver an item. It abstracts away ambiguous replay, optional skips, self-explanation, numeric item content and generator exhaustion. Diagnostic slots account for information-gathering cost. Slot-level correct classifications drive tracer updates. Latent learning can occur on a practice opportunity regardless of its response, as in the original simulation.

Gain is (post − pre)/(1 − pre), excluding perfect pre-tests. Recurrence divides repeated assessment errors by pre-test errors. First resolution concerns initially active latent families, recorded at session boundaries. Unresolved families contribute five sessions to restricted mean time. Coverage counts distinct families receiving practice or review. A 1,000-draw percentile bootstrap (seed 504) resamples matched profile indices across arms and recomputes each summary before subtraction. Intervals describe Monte Carlo profile variability conditional on these population assumptions. They have no multiplicity adjustment.

Baseline adaptive practice produced 0.5125 mean pre-test, 0.7333 post-test, 0.4216 mean normalized gain and 45/117 repeated pre-test errors. Of 123 initially active families, 46 were censored. The random arm had 0.3248 mean gain. The paired difference was +0.0968 with a 95% interval of approximately [0.011, 0.184]. The interval included zero under lower initial prevalence, higher slip, higher accidental correctness and combined response noise. Higher relapse and lower learning retained positive intervals in this run. Baseline adaptive targeting had a longer restricted mean time to first resolution than random targeting (4.041 versus 3.935 sessions). All results including unfavorable contrasts appear in the aggregate files.

Adaptive and fixed targeted gains coincide under every scenario. Difficulty has no modeled effect on response or learning. The baseline adaptive arm issued zero above-foundation slots within this short budget. The engineering traces separately exercise promotion. These results do not estimate a human difficulty effect.

## Diagnostic evidence boundary

The checkout contains the team's evaluation, reporting and ablation code and historical symbolic benchmark metrics. The processed calibration and test CSVs referenced by DVC are absent, and the models directory contains no trained inference artifact. The fallback seed benchmark is synthetic. Existing scores retain their original provenance. Phase 11 adds no new held-out diagnostic accuracy, neural performance or calibration estimate.
