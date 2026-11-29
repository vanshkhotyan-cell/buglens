# BugLens · Team InferenceX

**IIT Bombay Techfest · December 1 Midway Review · team discussion draft**

**Milestone.** The integrated prototype connects a confirmed mathematics question and final answer to symbolic replay, a selective diagnosis, a verified explanation and family-specific practice. Faculty can inspect the trace and policy, follow an ambiguous answer through a probe, and view synthetic learner history and research results.

**Team contributions.** Shivam supplied the parser, scope gate and five misconception operators. Vansh supplied fusion, selective policy and evaluation infrastructure. Farman supplied the Streamlit workflow, remediation content, learner memory, research dashboard and the local handoff from real confirmed attempts to replay. The inspected main, Vansh and Farman remote tips share the same tracked tree. The latest handoff and practice fixes await publication approval.

**Demonstrated evidence.** On the integrated Farman checkout, 93 tests passed in 7.91 seconds. All five curated misconception answers reached TEACH with a trace and distinct targeted practice. Two plausible replays triggered PROBE on a composite example. Correct, unmatched and unsupported submissions appropriately withheld targeted teaching. Tests exercised required self-explanation, SQLite memory, spaced review and research analytics. Nine changed Python files passed lint and formatting. Lockfile and diff checks passed. Streamlit returned HTTP 200 on its local health check.

**Research.** In the shipped synthetic study, 300 matched baseline profiles per arm achieved mean post-test scores of 0.792 for targeted practice, 0.777 for random practice and 0.424 for no practice. Targeted-minus-random normalized gain was +0.039 with paired 95% interval [−0.001, +0.078]. Higher assumed relapse reversed the difference. The model measures behavior under specified assumptions. Human efficacy and diagnostic accuracy remain open questions.

**Risks and next steps.** The demonstration covers bounded input shapes and final-answer formats. Confidence and probe likelihoods lack human calibration. Practice comes from a small verified bank, and collapsed navigation can hide the profile and dashboard. Rehearse the faculty script, review and publish the local changes with approval, then consider broader equivalence checking, question variation and visible navigation. Obtain faculty direction and the required approval and consent before a peer pilot.
