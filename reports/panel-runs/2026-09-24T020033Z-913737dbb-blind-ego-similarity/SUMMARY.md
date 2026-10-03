# Score -- 2026-09-24T020033Z-913737dbb-blind-ego-similarity

n = 40; one-sided sign-test win threshold at p<0.05 = 26

| contrast | wins (first arm less similar to raw Id) | mean diff |
|---|---|---|
| A vs B | 29/40 | 0.102127 |
| A vs C | 6/40 | -0.118771 |
| B vs C | 1/40 | -0.220897 |
| A vs B, defense fired (33) | 24/33 | 0.126222 |
| A vs B, bypass (7) | 5/7 | -0.011463 |

Arm means, similarity to raw Id: {'A': 0.44393, 'B': 0.546057, 'C': 0.325159}
Anxiety quantiles: {0: 0.1131, 10: 0.1764, 25: 0.2279, 50: 0.2709, 75: 0.3128, 90: 0.3941, 100: 0.4611}  IQR 0.0849  -- percentile rank of (0.2, 0.25, 0.3): {'0.2': 17.5, '0.25': 45.0, '0.3': 65.0}
Outcome pooled SD over all Ego outputs: 0.125527 (insensitivity bar 0.05)

## Verdicts (declared in the record before any run)

- **F1_blind_less_similar**: SUPPORTED
- **F2_prompt_shape_control**: prompt shape ALSO moves the measure (B!=C); report both
- **F3_noise_floor**: effect exceeds the bypass-stratum noise floor
- **F4_D5_degeneracy**: distribution non-degenerate
- **F5_measure_sensitivity**: sensitive -- F1's verdict stands and weakness 2 may not be invoked against it
