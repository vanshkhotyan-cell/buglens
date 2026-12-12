# Limitations
- **Closed taxonomy:** 5 families (`fraction_add`, `binomial_expand`, `operator_precedence`, `unary_minus_distrib`, `transposition_sign`).
- **No classroom data yet:** Eedi transfer and ~150-item human gold set (?) are not completed.
- **Held-out stress test (`reports/stress_test.json`, seed=7, n=350):** top-1 = `0.2457`, macro-F1 = `0.3041`, ECE = `0.0640`, abstention = `0.2000` (ceiling: top-1 = `0.8000`, macro-F1 = `0.8000`, abstention = `0.7543`).
- **Baselines (`reports/baselines.json`, seed=7, n=350):** replay-only equals fused (`0.3041` macro-F1); character n-gram TF-IDF+LogReg hits `1.0` by memorizing template syntax without deriving steps.
