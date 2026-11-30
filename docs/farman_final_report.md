# Farman final engineering report

Farman owns the learner-facing workflow, cognitive-conflict lessons, practice delivery, learner memory and research presentation. The starting checkpoint was clean dev/farman at b06aad2. The 149-test starting suite passed before editing. Midway 5ffd90d remains in branch history. The final acceptance suite contains 165 passing tests.

## Architecture and measured generator change

The workspace confirms a bounded question and response, invokes symbolic replay, and consumes the team's selective decision. Eligible teaching connects the matched rule to a worked explanation and fresh practice. The provider verifies the worked answer, target prediction, sole applicable replay, mathematical difference and structural exclusions before reservation. A response plus self-explanation drives feedback. Classified evidence feeds independent inverse-BKT state, band replay and the review scheduler. Unclassified answers are neutral. Profile resumption reconstructs bands and streaks. The dashboards distinguish observed errors from modeled session relapse.

Previously, repeated independent draws exhausted small parameter ranges. Commutative structures legitimately shared fingerprints. Intermediate binomials supplied seven offsets. Advanced brackets could exceed the numeric bound. Authored fallback had no guaranteed band and was disabled for band-specific generation. The current provider enumerates finite algebraically constrained pools, starts at a seeded random position and traverses in either direction without replacement within a request. It can recover another in-band candidate until the pool is exhausted. Fingerprints and verification stay mandatory. A 24-item history excludes recent practice; older items can return.

Fractions use equal, nested and non-nested denominators. Binomials progress from numeric sums to scaled symbolic terms. Precedence progresses by product size; bracket subtraction progresses to a negative inner difference. Transposition progresses through larger offsets and negative solutions. Independent tests check rational arithmetic, equation solutions, bracket signs, product precedence, and quadratic values at three points. These cover 100 distinct deliveries per cell. The hard coefficient and constant bound remains 25.

| Mode | Issued before → after | Unique summed | Duplicate candidates | Invalid candidates | Unavailable | Fallback | Mean selection ms |
|---|---|---|---|---|---|---|---|
| Rolling | 1059 → 1500 | 840 → 1350 | 15041 → 150 | 103 → 0 | 441 → 0 | 0 → 0 | 1.068 → 0.135 |
| Strict | 884 → 1500 | 884 → 1500 | 20314 → 954 | 103 → 0 | 616 → 0 | 0 → 0 | 1.230 → 0.157 |

Each run used 100 requests per family and band per mode, starting seed 8100. All 3,000 delivered items passed canonical correct-answer, predicted-error and rival-exclusion checks. The full before/after table with every cell and latency is in reports/final_acceptance/generator_comparison.csv. Timing comparisons span separate runs and are descriptive.

## Performance and integrity

On macOS arm64 with Python 3.12.16 and Streamlit 1.67.0, median AppTest startup including first render was 143.57 ms. A scaled quadratic verification took 0.196 ms. For 100 / 1,000 / 5,000 in-memory events, history reads took 0.129 / 1.188 / 5.924 ms, band replay 0.003 / 0.023 / 0.118 ms, family dashboard summaries 0.031 / 0.279 / 1.473 ms and empty review selection 0.044 / 0.045 / 0.055 ms. Each operation had five measurements. Long-term disk latency, simultaneous user load and cold browser startup require separate measurement.

The original targeted-minus-random gain interval crossed zero (−0.0015 to +0.0778). Phase 11 adaptive and fixed gains were identical under a simulator without a difficulty effect. Several sensitivity intervals include zero. Random practice had faster baseline restricted mean time to first resolution (3.935 versus 4.041 sessions). Neither study establishes human educational efficacy. Team-held diagnostic calibration and held-out evaluation remain open.

## Readiness and reproduction

The offline five-family prototype is ready for a scoped competition demonstration. Calibrated neural inference, final teammate generator integration, human validation and the remaining repository lint findings have separate acceptance gates.

```sh
cd /Users/mohdfarman/BugLens/buglens
uv lock --check --offline
.venv/bin/python -m experiments.final_acceptance
.venv/bin/python -m pytest -q
BUGLENS_LEARNER_DB=data/interim/competition-demo.db .venv/bin/python -m streamlit run app/streamlit_app.py
```

See final_component_matrix.md for the inventory, final_quality_audit.md for privacy and ownership, final_demo_guide.md for the five workflows, final_acceptance_checklist.md for acceptance evidence and pedagogy_integration_handoff.md for teammate interface requirements.
