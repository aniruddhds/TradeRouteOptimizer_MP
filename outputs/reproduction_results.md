# Full-route reproduction

- Test-route selection seeds: 1000–1049
- Training seed: 0; demonstration episodes: 1000; epochs: 60
- Agreement is per-action accuracy against nearest-neighbour labels on nearest-neighbour states.
- Route metrics are means over held-out routes; routes are open and do not add a return-to-depot leg.
- Capacity violation is one per route when total normalized delivery demand exceeds vehicle capacity.

| Dataset | Method | Routes | Agreement (%) | CO2 (kg) | Travel time (min) | On-time (%) | Capacity violations / route |
|---|---|---|---|---|---|---|---|
| amazon | stop_scorer | 50 | 98.45 | 134.68 | 409.88 | 99.82 | 0.000 |
| amazon | nearest_neighbor | 50 | 100.00 | 134.57 | 413.19 | 99.79 | 0.000 |
| lpg | stop_scorer | 50 | 99.81 | 58.20 | 84.04 | 100.00 | 1.000 |
| lpg | nearest_neighbor | 50 | 100.00 | 58.28 | 84.28 | 100.00 | 1.000 |
