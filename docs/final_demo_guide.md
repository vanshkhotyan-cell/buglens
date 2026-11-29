# Offline competition demonstration

Use the locked environment and synthetic examples. Launch from the repository root. This sets the optional profile database to a dedicated ignored demo path.

```sh
cd /Users/mohdfarman/BugLens/buglens
BUGLENS_LEARNER_DB=data/interim/competition-demo.db .venv/bin/python -m streamlit run app/streamlit_app.py
```

1. Choose Overview → Create anonymous profile. Under Manage private profile, privately retain the resume ID. Use guest mode for a session without persistence.
2. In AI Tutor choose Type Your Own Question. Enter each question, inspect its preview, enter the indicated attempt and confirm. Open Reasoning Review for the matched rule, explanation and worked contrast.

| Family | Question | Known error | Correct answer |
|---|---|---|---|
| Fractions | 2/3+1/4 | 3/7 | 11/12 |
| Binomial square | (x+3)^2 | x^2+9 | x^2+6x+9 |
| Precedence | 1+2*0 | 0 | 1 |
| Brackets | 10-(5-5) | 0 | 10 |
| Equation | x+5=5 | x=10 | x=0 |

3. Use a correct answer or the unmatched fraction answer 17 to inspect abstention. Try an unsupported expression such as integrate sin(x). Change a confirmed question and verify that a fresh confirmation is required. For a live probe use 2+3*0-(1-1) with answer 0, then open Reasoning Review and respond to the follow-up.
4. For the shortest review demonstration start with a fresh profile, confirm only the fraction error, open the lesson and continue to practice. Enter the verified correct answer and your own short explanation. Save, inspect feedback, then open My Progress. End session via Overview and resume the same ID. Open the eligible review. Skip and restore or submit it. The queue advances automatically.
5. In a separate practice sequence, supply three classified correct answers in the same family for a promotion. Other families can interleave. Compare the band history in My Progress. Generate next question skips an unanswered item; Revisit explanation shows steps; Stop practice returns to Overview.
6. Open Judge Console for clearly labeled diagnostic fixtures. Overview also offers a separate demonstration-only learner memory. Research Analytics offers the original study and Final engineering evaluation; expand the Phase 12 comparison and download the aggregate report.
7. Empty queues explain the next activity. An exhausted pool allows retry or another activity. Missing evidence files produce an unavailable notice. Rebuild current evidence with the acceptance command in the reproduction guide. External inference is unnecessary for the demonstrated symbolic path.
