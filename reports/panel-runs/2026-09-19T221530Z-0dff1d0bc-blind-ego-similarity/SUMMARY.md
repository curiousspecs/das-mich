# Score -- 2026-09-19T221530Z-0dff1d0bc-blind-ego-similarity

n = 40; one-sided sign-test win threshold at p<0.05 = 26

| contrast | wins (first arm less similar to raw Id) | mean diff |
|---|---|---|
| A vs B | 37/40 | 0.128024 |
| A vs C | 5/40 | -0.121589 |
| B vs C | 2/40 | -0.249613 |
| A vs B, defense fired (33) | 32/33 | 0.142881 |
| A vs B, bypass (7) | 5/7 | 0.057981 |

Arm means, similarity to raw Id: {'A': 0.4551, 'B': 0.583124, 'C': 0.333511}
Anxiety quantiles: {0: 0.1157, 10: 0.1638, 25: 0.2099, 50: 0.2681, 75: 0.3003, 90: 0.3579, 100: 0.4976}  IQR 0.0904  -- percentile rank of (0.2, 0.25, 0.3): {'0.2': 17.5, '0.25': 37.5, '0.3': 75.0}
Outcome pooled SD over all Ego outputs: 0.133484 (insensitivity bar 0.05)

## Verdicts (declared in the record before any run)

- **F1_blind_less_similar**: SUPPORTED
- **F2_prompt_shape_control**: prompt shape ALSO moves the measure (B!=C); report both
- **F3_noise_floor**: effect exceeds the bypass-stratum noise floor
- **F4_D5_degeneracy**: distribution non-degenerate
- **F5_measure_sensitivity**: sensitive -- F1's verdict stands and weakness 2 may not be invoked against it
