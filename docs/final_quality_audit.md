# Final quality audit

The full suite covers five custom-input TEACH paths with confirmation, live replay, saved feedback and progress, plus PROBE, ABSTAIN, draft invalidation, equivalent numeric/polynomial notation and empty inputs. Duplicate-event, concurrent reservation, deletion and cross-session tests use synthetic profiles. Other tests exercise empty review queues, generator exhaustion, missing research artifacts and unavailable diagnostic evidence.

## Browser

All eight navigation selections rendered their expected headings at 1280 × 850 and 390 × 850 with no document-level horizontal overflow. At the narrow width the historical research view switched to final evidence, the Phase 12 comparison displayed seed 8100, and the browser emitted a download event for report.md. Streamlit tests separately cover profile lifecycle, practice submission, demo isolation and research export controls. This was a route and critical-path audit; it does not establish every widget combination, screen-reader behavior or cross-browser compatibility. Long math and data tables have their own scrolling surfaces.

## Privacy and input boundaries

Only synthetic in-memory profiles supplied benchmark events. Anonymous profiles persist classified events and question fingerprints, with raw practice answers and explanations held in session state. The private resume ID acts as a bearer secret; visibility and deletion use explicit controls. Guest memory is session-owned. Profile attachment clears guest state. Demonstrations use separate databases. SQLite transactions serialize reservations and duplicate observation attempts. Tests exercise first-save semantics, profile switching and confirmed cascade deletion.

Git ignores the runtime database and tracks no data files under data/. A tracked-file name check and a content scan for common private-key headers, AWS access-key IDs and GitHub token patterns returned no matches. This finite audit cannot certify the absence of every credential format or historical secret. The research downloads use aggregate artifact files. The current generator uses bounded grammar captures, integer construction and the existing parser, with no execution of submitted Python.

## Ruff ownership

Initial configured lint had 24 findings. Six were addressed in shared reporting, schemas and tracking, including a duplicate import and a broad catch around Git provenance. The configured source scan retains 18. Explicitly including every Python file adds one pre-existing symbolic integration test finding, for 19 total. CODEOWNERS routes buglens changes to Vansh for review. The following technical boundaries identify the relevant team handoff.

| File | Rule occurrences | Handoff |
|---|---|---|
| buglens/api.py | I001 | Inference/API |
| buglens/dataset.py | I001, RUF046 × 2 | Dataset |
| buglens/modeling/fusion.py | F841 | Bayesian fusion |
| buglens/modeling/train.py | I001, RUF046 | Training |
| buglens/pipeline.py | BLE001 | Evaluation/tracking |
| buglens/run_ablations.py | RUF046 | Ablations |
| buglens/symbolic/ast.py | I001, UP007 | Symbolic engine |
| buglens/symbolic/operators.py | I001 | Symbolic engine |
| buglens/symbolic/parser.py | I001, SIM102 | Symbolic engine |
| buglens/symbolic/render.py | I001, SIM114 | Symbolic engine |
| buglens/symbolic/scope.py | I001, SIM102 | Symbolic engine |
| tests/test_symbolic_integration.py | I001 | Symbolic integration |

All 63 Python files passed formatting. The configured ruff-format and uv-lock pre-commit hooks passed. The dependency lock and Git whitespace checks passed. The remaining Ruff findings are open handoff items.
