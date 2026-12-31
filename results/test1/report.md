# Results on test1

Each model was trained for 50 rounds with 10 clients (3 attackers in the attack runs) and seed 0. Scores use the 24,480 records in `test1` and are averaged over the last 10 rounds.

## Main results

| Attack | Method | Accuracy | Macro-F1 | Missed attacks | False alarms | Missed at 5% false alarms | Attackers excluded |
|---|---|---|---|---|---|---|---|
| No attack | FedAvg | 98.00% | 0.978 | 1.64% | 0.62% | 0.41% | - |
| No attack | Miss check | 98.06% | 0.979 | 1.37% | 0.98% | 0.45% | - |
| No attack | FedQCheck | 98.08% | 0.979 | 1.38% | 0.96% | 0.46% | - |
| No attack | FedQCheck (per action) | 98.08% | 0.979 | 1.35% | 0.99% | 0.54% | - |
| Label flip | FedAvg | 96.48% | 0.966 | 4.35% | 0.29% | 0.69% | 0.00% |
| Label flip | Miss check | 98.10% | 0.979 | 1.43% | 1.06% | 0.47% | 100.00% |
| Label flip | FedQCheck | 97.94% | 0.977 | 1.61% | 0.90% | 0.47% | 100.00% |
| Label flip | FedQCheck (per action) | 98.01% | 0.978 | 1.60% | 0.89% | 0.53% | 100.00% |
| Reward poison | FedAvg | 97.73% | 0.976 | 2.18% | 0.45% | 0.52% | 0.00% |
| Reward poison | Miss check | 98.09% | 0.978 | 1.53% | 0.84% | 0.63% | 38.70% |
| Reward poison | FedQCheck | 97.97% | 0.977 | 1.50% | 0.98% | 0.47% | 100.00% |
| Reward poison | FedQCheck (per action) | 97.99% | 0.977 | 1.48% | 0.97% | 0.56% | 100.00% |
| Sign flip x5 | FedAvg | 2.10% | 0.006 | 0.00% | 100.00% | 25.90% | 0.00% |
| Sign flip x5 | Miss check | 96.52% | 0.948 | 0.54% | 5.03% | 0.54% | 22.00% |
| Sign flip x5 | FedQCheck | 97.58% | 0.964 | 1.11% | 1.85% | 0.54% | 59.30% |
| Sign flip x5 | FedQCheck (per action) | 97.64% | 0.967 | 1.00% | 1.98% | 0.54% | 59.30% |

![Comparison](figures/comparison.png)

## After the threshold fix

| Attack | Method | Macro-F1 | Missed attacks | False alarms |
|---|---|---|---|---|
| No attack | FedAvg | 0.971 | 0.95% | 2.24% |
| No attack | Miss check | 0.977 | 1.18% | 1.27% |
| No attack | FedQCheck | 0.977 | 1.18% | 1.26% |
| No attack | FedQCheck (per action) | 0.978 | 1.21% | 1.24% |
| Label flip | FedAvg | 0.957 | 0.92% | 3.41% |
| Label flip | Miss check | 0.977 | 1.28% | 1.31% |
| Label flip | FedQCheck | 0.975 | 1.32% | 1.23% |
| Label flip | FedQCheck (per action) | 0.975 | 1.25% | 1.42% |
| Reward poison | FedAvg | 0.972 | 1.05% | 1.84% |
| Reward poison | Miss check | 0.974 | 1.15% | 1.61% |
| Reward poison | FedQCheck | 0.976 | 1.29% | 1.23% |
| Reward poison | FedQCheck (per action) | 0.977 | 1.31% | 1.14% |
| Sign flip x5 | FedAvg | 0.006 | 0.00% | 100.00% |
| Sign flip x5 | Miss check | 0.950 | 0.58% | 4.60% |
| Sign flip x5 | FedQCheck | 0.963 | 1.03% | 2.08% |
| Sign flip x5 | FedQCheck (per action) | 0.966 | 1.03% | 2.33% |

![Threshold fix](figures/threshold_fix.png)

## F1 for each class

| Attack | Method | benign | ddos | dos | malware | recon | spoofing | access |
|---|---|---|---|---|---|---|---|---|
| No attack | FedAvg | 0.983 | 0.978 | 0.977 | 0.998 | 0.968 | 0.970 | 0.975 |
| No attack | Miss check | 0.983 | 0.979 | 0.978 | 0.998 | 0.969 | 0.972 | 0.970 |
| No attack | FedQCheck | 0.983 | 0.979 | 0.979 | 0.998 | 0.969 | 0.972 | 0.973 |
| No attack | FedQCheck (per action) | 0.984 | 0.979 | 0.978 | 0.998 | 0.969 | 0.973 | 0.971 |
| Label flip | FedAvg | 0.962 | 0.976 | 0.977 | 0.997 | 0.968 | 0.907 | 0.975 |
| Label flip | Miss check | 0.982 | 0.982 | 0.983 | 0.998 | 0.969 | 0.972 | 0.964 |
| Label flip | FedQCheck | 0.982 | 0.978 | 0.978 | 0.998 | 0.969 | 0.969 | 0.965 |
| Label flip | FedQCheck (per action) | 0.982 | 0.981 | 0.980 | 0.998 | 0.969 | 0.970 | 0.967 |
| Reward poison | FedAvg | 0.979 | 0.976 | 0.976 | 0.998 | 0.969 | 0.961 | 0.975 |
| Reward poison | Miss check | 0.983 | 0.981 | 0.981 | 0.998 | 0.969 | 0.973 | 0.963 |
| Reward poison | FedQCheck | 0.982 | 0.978 | 0.977 | 0.998 | 0.969 | 0.971 | 0.966 |
| Reward poison | FedQCheck (per action) | 0.983 | 0.976 | 0.977 | 0.998 | 0.969 | 0.973 | 0.966 |
| Sign flip x5 | FedAvg | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.041 |
| Sign flip x5 | Miss check | 0.970 | 0.962 | 0.969 | 0.988 | 0.969 | 0.954 | 0.826 |
| Sign flip x5 | FedQCheck | 0.981 | 0.973 | 0.975 | 0.996 | 0.970 | 0.967 | 0.885 |
| Sign flip x5 | FedQCheck (per action) | 0.981 | 0.974 | 0.977 | 0.992 | 0.970 | 0.967 | 0.906 |

![Confusion matrices](figures/confusion_matrices.png)

## Training curves

![Training curves](figures/training_curves.png)

## Notes

- This is one seed with one fixed client split, so small differences may be chance.
- Missed attacks means attack records predicted as benign.
- Missed at 5% false alarms sets the cutoff on this test set, like reading one point off an ROC curve.
- Attackers excluded is the average share of attackers the server dropped per round.
- `results.csv` also has `weighted_missed`, which uses the dataset's sampling weights. Those weights are dominated by DDoS and DoS traffic.
