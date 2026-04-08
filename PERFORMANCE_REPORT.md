# Model Performance Report

## 🍎 Fruit Identification Accuracy
| Fruit    | Accuracy   |   Samples |
|:---------|:-----------|----------:|
| 🍎 Apple  | 88.9%      |        36 |
| 🍌 Banana | 100.0%     |        49 |
| 🥭 Mango  | 90.0%      |        40 |
| 🍊 Orange | 88.5%      |        26 |
| 🍅 Tomato | 96.6%      |        29 |

## 🟢 Ripeness Classification Accuracy
| Ripeness   | Accuracy   |   Samples |
|:-----------|:-----------|----------:|
| 🟢 Ripe     | 90.0%      |        60 |
| 🟡 Unripe   | 100.0%     |        60 |
| 🔴 Overripe | 95.0%      |        60 |

## 📊 Confusion Matrices
### Fruit (Rows = True, Cols = Pred)
|        |   apple |   banana |   mango |   orange |   tomato |
|:-------|--------:|---------:|--------:|---------:|---------:|
| apple  |      32 |        0 |       2 |        2 |        0 |
| banana |       0 |       49 |       0 |        0 |        0 |
| mango  |       3 |        0 |      36 |        1 |        0 |
| orange |       2 |        0 |       1 |       23 |        0 |
| tomato |       1 |        0 |       0 |        0 |       28 |

### Ripeness (Rows = True, Cols = Pred)
|          |   ripe |   unripe |   overripe |
|:---------|-------:|---------:|-----------:|
| ripe     |     54 |        6 |          0 |
| unripe   |      0 |       60 |          0 |
| overripe |      2 |        1 |         57 |