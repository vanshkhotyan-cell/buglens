# Reproducing final research evidence

From the original checkout with the locked environment installed:

```sh
cd /Users/mohdfarman/BugLens/buglens
uv lock --check --offline
.venv/bin/python -m experiments.final_acceptance
.venv/bin/python -m experiments.pilot_analysis experiments/fixtures/synthetic_paired_scores.csv
.venv/bin/python -m pytest -q
.venv/bin/python -m streamlit run app/streamlit_app.py
```

Select Research Analytics, then Final engineering evaluation. Choose a population scenario, inspect the paired intervals and use the report or CSV downloads. Original simulated study opens the earlier study.

Phase 12 writes reports/final_acceptance and reads the preserved Phase 11 bundle. The following files describe Phase 11. config.json records seeds, population assumptions, environment, lockfile hash, source hashes, Git revision and working-tree status. generator.csv contains 30 cells, policy.csv contains the checked traces, simulation.csv contains arm-level summaries and sensitivity.csv contains paired contrasts. summary.json and report.md summarize the run. Two PNGs plot observed diversity and synthetic gains. manifest.json records file checksums. The dashboard declines incomplete or checksum-mismatched bundles and labels differences in recorded source hashes. Aggregate exports contain no profile IDs or response rows.

The reference run passed 149 tests, including the original 142. A reproducibility regression compares non-timing generator results across runs and independently repeats a matched synthetic study. Wall-clock latency and execution provenance can vary. See final_evaluation_methodology.md for definitions, denominators and the diagnostic-data boundary.

The historical Phase 11 experiment used the sources preserved in checkpoint b06aad2. Run python -m experiments.run_final_evaluation in a separate reproduction copy of that checkpoint. The current runner guards the saved bundle against overwriting it with a different practice provider. Open the Phase 12 comparison expander to inspect both generations.
