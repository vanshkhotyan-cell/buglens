# Judge Q&A

- **Why is stress-test top-1 only 0.2457 while the ceiling is 0.8000?** Out-of-model slips and bug+slip combos break brittle matching; abstention rises instead of lecturing blindly (`reports/stress_test.json`, seed=7, n=350).
- **Why did TF-IDF + LogReg beat replay on macro-F1 (1.0 vs 0.3041)?** Character n-grams memorize held-out template syntax (`reports/baselines.json`); they cannot replay a derivation or verify target != target-bug != rival-bug.
