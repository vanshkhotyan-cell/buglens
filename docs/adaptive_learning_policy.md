# Adaptive learning policy

These thresholds and template bands are provisional engineering heuristics. Learning gains and relative difficulty have not been empirically validated.

Overview, AI Tutor, Adaptive Practice and My Progress display the recommended activity, topic, band and reason. Start recommended activity opens the eligible review or practice. Generate next question skips without recording an answer. Revisit explanation shows the worked steps. Stop practice returns to Overview.

The existing scheduler supplies eligible reviews first. For practice, classify only verifier matches as correct or a known rule error. Prefer a family whose latest classified response was an error, then recurrence following remediation, confirmed replay and inverse BKT estimate. After two consecutive deliveries interleave another evidenced candidate when available. After eight deliveries choose the least recently served family absent from that window. Ties follow catalog order. With no evidence rotate general practice. Independent family probabilities only rank practice candidates.

Each family starts at foundation. Three successive classified correct practice or review answers earn one band, and two successive classified rule errors lower it one band. Consume a streak at its threshold. Other answers and skips supply no proficiency evidence. At the top and bottom bands the level saturates.

| Family | Foundation | Intermediate | Advanced |
|---|---|---|---|
| Fraction addition | Equal denominators | One denominator divides the other | Both terms require conversion |
| Binomial square | Numerical square of a sum | Symbolic square with coefficient 1–6 | Symbolic square with coefficient 7–15 |
| Precedence | Small addition and multiplication operands | Larger products | Two-digit operands and larger products |
| Subtract brackets | Small nonnegative inner difference | Larger nonnegative inner difference | Subtract a negative inner difference |
| Transposition | Small nonnegative solution | Larger offset and nonnegative solution | Negative solution |

Opted-in profiles replay verified events and use existing per-family bounded question history for delivery recency. Guests keep observations and deliveries in Streamlit session memory. Dashboard reads issue no questions. Adaptive items pass the existing symbolic verifier and fingerprint reservation. Exhaustion displays a retry instead of substituting an item from an unknown band. Judge fixtures and progress demonstrations use their existing isolated state.

Phase 10 uses the same tracer and question reservation transactions for guest and opted-in practice. A guest's SQLite database exists only in browser-session server memory. My Progress reconstructs the band path and unconsumed streaks with the same event replay as recommendations. Review deferrals affect the current session's recommendations and can be restored in Review Queue.
