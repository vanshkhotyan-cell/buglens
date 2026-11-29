# Farman’s Midway engineering report

Team InferenceX · IIT Bombay Techfest · December 1, 2026 review

Verified November 29 on `dev/farman` at `4feeaae`, with local Midway edits.

## Responsibilities and delivery

Farman owns the Streamlit intake and confirmation flow, diagnostic policy adapter and Judge Console, five cognitive-conflict lessons, self-explanation, inverse BKT learner memory, SQLite persistence, spaced review, synthetic evaluation and research dashboard. These modules survived integration. This checkpoint connects confirmed attempts to live symbolic replay, displays the outcome and teaching confidence, and prevents a lesson from presenting the same prompt as both the original and the counterexample. Editing the question or answer invalidates the previous diagnosis and reflection.

## Integration audit

GitHub advertised `main@ecb2b6d`, `dev/vansh@955b0d1`, `dev/farman@4feeaae` and `dev/shivam@d167b85`. The first three commits have identical complete file trees (`ec099ca7fc6f54f60d5aa29cf6fce2e85ec7d925`). The symbolic directory also matches Shivam’s branch. From Farman’s historical checkpoint `fd67e3a` to the integrated tree, 14 paths changed in team schemas, symbolic code, modeling, reporting and associated tests. No Farman UI, pedagogy, research artifact or test path was deleted or changed by that integration. The separate branch histories contain overlapping work. The file comparison found no second copy of Farman’s workspace. The user confirmed the fast-forward to `4feeaae` and the pre-edit baseline of 84 tests in 7.64 seconds.

## Verification on the integrated working tree

| Check | Observed result |
| --- | --- |
| Full pytest | 93 passed in 7.91 seconds, zero skips or failures |
| Five-family intake through practice | Each confirmed misconception answer produced TEACH, a matching backend trace, and three distinct problem prompts |
| Correct, ambiguous and unsupported input | Correct answers recognized for all five families. Composite numeric example produced PROBE. Unmatched answer and unsupported question produced ABSTAIN |
| Persistence and research | Suite exercised opt-in SQLite profiles, repeat delivery, resume/deletion, spaced reviews, study reproducibility, and the Streamlit dashboard |
| Ruff lint and format | Nine changed Python files passed both checks |
| Lockfile | `uv lock --offline --check` succeeded, 273 packages resolved. Locked sync was previously confirmed by the team |
| Git and runtime | `git diff --check` passed. A fresh localhost Streamlit process returned HTTP 200 with body `ok` on its health endpoint |

The nine additional pytest cases cover five confirmed live family workflows and four policy inputs. Existing integration assertions now exercise the real producer. Full commands and reference examples appear in [the demonstration guide](midway_demo_guide.md).

## Research evidence and limits

The shipped study uses three seeds and 300 paired synthetic profiles per baseline arm. Mean pre-test was 0.494. Targeted, random and no-practice mean post-tests were 0.792, 0.777 and 0.424. Mean normalized gains among 290 eligible profiles per arm were 0.528, 0.489 and −0.260. The targeted-minus-random difference was +0.039 with paired 95% bootstrap interval [−0.001, +0.078]. Higher relapse reversed the difference to −0.074 [−0.127, −0.020]. These are existing model outputs. Equal within-family difficulty, assumed learning and relapse rates, binary observations and the control’s lack of a learning mechanism limit interpretation. Human learning, diagnostic accuracy and calibrated confidence remain unmeasured. [Study design and artifacts](simulated-learner-study.md)

## Readiness and ownership

The integrated checkout supports the scripted faculty demonstration. Delivery to a shared branch requires Farman’s approval and team review of the local edits. Vansh owns model calibration and inference assets. Shivam owns broader parsing, symbolic equivalence and future verified candidates. Farman’s post-Midway backlog includes visible navigation, broader answer notation, varied practice across attempts and evaluation of any future generator against the existing lesson contract. The proposed peer pilot awaits institutional direction and consent.
