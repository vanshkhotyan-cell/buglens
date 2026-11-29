# December 1 faculty demonstration

Run from the original integrated checkout in a fresh terminal. The database below is reserved for synthetic demonstration profiles. Use the existing server on port 8502 only if it is serving this working tree and uses suitable demonstration storage. Choose another free port if needed.

```sh
cd /Users/mohdfarman/BugLens/buglens
BUGLENS_LEARNER_DB="$PWD/.pytest_cache/faculty-demo.sqlite3" .venv/bin/python -m streamlit run app/streamlit_app.py --server.address 127.0.0.1 --server.port 8502
```

Open [the local workspace](http://127.0.0.1:8502). If navigation is collapsed, expand the upper-left sidebar. Leave the Judge Console’s separate contract demonstration set to **Off**.

1. For the memory demonstration, open **Learner profile** and create an anonymous synthetic profile. Return to **Mathematical workspace**.
2. Select **Fraction addition** and enter `3/7`. Select **Confirm question and attempt**, then **Open reasoning review**. Expand **Under the Hood**. The live operator predicted (2+1)/(3+4). The original sum is 8/12 + 3/12 = 11/12. TEACH confidence rounds to 0.920. This is a model score.
3. Compare the two rules on the counterexample. Continue to **Practice & reflection**. For 1/2 + 2/5 enter `9/10` and “I rewrote the halves and fifths as tenths.” Saving requires both fields. View the learner history, then rerun the page to show that the event counts are stable. Due reviews depend on the stored probability and a later session.
4. Repeat with the curated items below. Edit the attempt and confirm again to show that stale evidence clears. A correct answer receives confirmation and the policy abstains from teaching a misconception.

| Curated topic | Original | Misconception answer | Correct answer |
| --- | --- | --- | --- |
| Fractions | 2/3 + 1/4 | 3/7 | 11/12 |
| Binomial square | (x+3)^2 | x^2+9 | x^2+6x+9 |
| Precedence | 1+2×0 | 0 | 1 |
| Brackets | 10−(5−5) | 0 | 10 |
| Equation | x+5=5 | x=10 | x=0 |

5. Under **Type Your Own Question → Free entry**, submit `2+3*0-(1-1)` with `0`. The correct value is 2. Two rules predict 0. The policy selects PROBE at 0.460 confidence. For the proposed bracket probe, select **Matches 2** to demonstrate the posterior update and ABSTAIN. The probe controls record a response category.
6. Try the fraction question with `17`, then free entry `sin(x)` with `0`. Both abstain. The latter also explains the scope boundary.
7. Open **Research analytics**, inspect baseline and **high_relapse**, and open **Model assumptions and paired differences**. Explain how changing relapse changes the result. Use synthetic inputs throughout.

## Recheck the checkout

```sh
cd /Users/mohdfarman/BugLens/buglens
.venv/bin/python -m pytest -q
files=(app/streamlit_app.py buglens/pedagogy/live_replay.py buglens/pedagogy/remediation.py tests/test_live_replay.py tests/test_remediation.py tests/test_streamlit_workspace.py tests/test_diagnostic_integration.py buglens/pedagogy/review_queue.py tests/test_bkt_tracer.py)
.venv/bin/ruff check "${files[@]}"
.venv/bin/ruff format --check "${files[@]}"
uv lock --offline --check
git diff --check
```

The file-list commands use zsh or Bash. The application accepts final numeric answers, fractions and canonical expanded polynomials. Prose working can be displayed, but automatic diagnosis requires a recognized final-answer form.
