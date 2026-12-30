# Model selection

Validation snapshot **2022-06-30** (3,960 active projects, dormancy rate 12.4%); trained on 10 snapshots 2016-06-30 to 2020-12-31 (24,005 rows).

| model               | params                                       |   roc_auc |   pr_auc |
|:--------------------|:---------------------------------------------|----------:|---------:|
| lightgbm            | leaves=7, min_child=300, trees=300, lr=0.03  |    0.8552 |   0.4205 |
| lightgbm            | leaves=7, min_child=300, trees=800, lr=0.02  |    0.8543 |   0.4159 |
| lightgbm            | leaves=7, min_child=100, trees=300, lr=0.03  |    0.8536 |   0.4198 |
| lightgbm            | leaves=15, min_child=100, trees=300, lr=0.03 |    0.8527 |   0.4215 |
| lightgbm            | leaves=7, min_child=100, trees=800, lr=0.02  |    0.8526 |   0.4177 |
| lightgbm            | leaves=15, min_child=300, trees=300, lr=0.03 |    0.8525 |   0.4201 |
| logistic_regression | alpha=2 (C=0.5)                              |    0.8513 |   0.4266 |
| lightgbm            | leaves=31, min_child=300, trees=300, lr=0.03 |    0.8488 |   0.4058 |
| lightgbm            | leaves=15, min_child=100, trees=800, lr=0.02 |    0.8487 |   0.4056 |
| lightgbm            | leaves=15, min_child=300, trees=800, lr=0.02 |    0.8485 |   0.4043 |
| lightgbm            | leaves=31, min_child=100, trees=300, lr=0.03 |    0.8479 |   0.4082 |
| lightgbm            | leaves=31, min_child=300, trees=800, lr=0.02 |    0.8429 |   0.3962 |
| lightgbm            | leaves=31, min_child=100, trees=800, lr=0.02 |    0.8427 |   0.3885 |

Shallow trees with large leaves win: the signal is smooth and mostly monotonic, so extra depth only memorises noise. The chosen configuration is the top row.
