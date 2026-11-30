# Final engineering evaluation

Configuration v1. 3000 seeded requests across 30 cells.

## Generator results

- rolling: 1059/1500 issued; 441 unavailable; 840 distinct within-cell fingerprints summed.
- strict: 884/1500 issued; 616 unavailable; 884 distinct within-cell fingerprints summed.

Policy checks passed: 15/15.

## Matched synthetic normalized gain differences

| Scenario | Adaptive minus | Difference | Paired 95% interval |
|---|---|---:|---|
| baseline | fixed | 0.000 | [0.000, 0.000] |
| baseline | random | 0.097 | [0.011, 0.184] |
| baseline | control | 0.571 | [0.441, 0.703] |
| lower_initial | fixed | 0.000 | [0.000, 0.000] |
| lower_initial | random | 0.069 | [-0.035, 0.179] |
| lower_initial | control | 0.462 | [0.333, 0.605] |
| lower_learning | fixed | 0.000 | [0.000, 0.000] |
| lower_learning | random | 0.113 | [0.028, 0.209] |
| lower_learning | control | 0.393 | [0.270, 0.536] |
| higher_relapse | fixed | 0.000 | [0.000, 0.000] |
| higher_relapse | random | 0.108 | [0.007, 0.205] |
| higher_relapse | control | 0.571 | [0.456, 0.688] |
| higher_slip | fixed | 0.000 | [0.000, 0.000] |
| higher_slip | random | 0.063 | [-0.024, 0.144] |
| higher_slip | control | 0.380 | [0.287, 0.477] |
| higher_accidental | fixed | 0.000 | [0.000, 0.000] |
| higher_accidental | random | 0.033 | [-0.083, 0.143] |
| higher_accidental | control | 0.501 | [0.376, 0.628] |
| noisy_responses | fixed | 0.000 | [0.000, 0.000] |
| noisy_responses | random | 0.017 | [-0.071, 0.108] |
| noisy_responses | control | 0.315 | [0.224, 0.410] |

Difficulty has no response or learning effect in the simulator. Equal adaptive and fixed results follow from that assumption.
The simulation measures synthetic trajectories only. No human outcomes or new held-out diagnostic scores were measured.
The generator CSV includes rejection counts, classification checks, diversity and wall-clock latency for every band.
