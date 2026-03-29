# Final Four Analytics Challenge 2026

Predict the NCAA Tournament overall seed (1–68) for each team.

## Data

| File | Description |
|------|-------------|
| `NCAA_Seed_Training_Set2.0.csv` | 1353 rows, seasons 2020-21 to 2024-25 |
| `NCAA_Seed_Test_Set2.0.csv` | 451 rows, historical test set |
| `NCAA_Seed_Test_Set_2026_2026MMDD.csv` | Live 2026 snapshots (weekly: 0208, 0215, 0222, 0301, 0308, 0315) |
| `submission_template2.0.csv` | Submission format |
| `{2021..2026}_team_results.csv` | Barttorvik efficiency data per season |

## Models

### torvik_3.ipynb
GradientBoostingRegressor with OOF predictions for ranking.
- 600 trees, depth=3, lr=0.04, subsample=0.8
- 5-fold OOF averaged predictions used as ranking signal
- CV RMSE: 5.5703 ± 1.0464
- Public: 1.29 (best public) | Private: 2.03

### torvik_7.py
Multi-seed OOF averaging (25 models: 5 seeds × 5 folds).
- Same GBR params as torvik_3
- Seeds: [42, 7, 13, 99, 2025]
- Public: 1.55147 | Private: 1.45754 (best private)

## Approach

1. Feature engineer from NET rankings, W/L records, quadrant wins, conference
2. Train only on tournament teams (teams with an assigned seed)
3. Generate OOF predictions → rank teams within each season
4. Assign available seeds by rank order (rank-match, not raw prediction)
5. Non-tournament teams get seed = 0

## Key Features

`NET_Rank`, `PrevNET`, `NET_delta`, quadrant W/L/pct, `quad_score`, `power_conf`, `AvgOppNETRank`, `NETSOS`
