# Federated DQN intrusion detector

## How to run

```
pip install -r requirements.txt
python main.py --method fedavg --attack none
python main.py --method fedavg --attack reward
python main.py --method fedqcheck --attack reward
```

Without `--data`, the program uses fake data. Those results only show that the code works.

## Files

- `main.py`: starts the program
- `config.py`: all settings
- `data.py`: loads data and splits it between clients
- `rewards.py`: the reward table
- `attacks.py`: label flip, reward poisoning, sign flip and related attacks
- `model.py`: the Q-network
- `client.py`: local training on one client
- `server.py`: FedAvg and the trust-based defenses
- `evaluate.py`: scores and the threshold fix
- `train.py`: the training loop that uses all of the above
- `run_experiments.py`: runs every method and attack on one test set
- `report.py`: makes result tables and charts

## How the files connect

```
main.py
 ├── config.py
 ├── data.py
 └── train.py
      ├── attacks.py ── rewards.py
      ├── model.py
      ├── client.py
      ├── server.py
      └── evaluate.py
```

## Prepared data

The records are in `data/split_70_10_10_10`. To build them again:

```
python preprocess.py
```

The split is 70% for the training side and three test sets of 10% each.

- `train` (60%): shared between 10 clients
- `val` (5%): used to check the model while developing
- `server` (5%): used to fit the scaler and to make the probe set
- `test1`, `test2`, `test3` (10% each): final testing

### Training on the prepared data

```
python main.py --data data/split_70_10_10_10/reward_poison/data.npz
python main.py --data data/split_70_10_10_10/reward_poison/data.npz --final --test_set test1
```

The clients, attackers and attack are read from the file. `--final` on its own scores each test set separately.

- `clean/data.npz`: normal records
- `label_flip/data.npz`: attacker clients 0, 4 and 5 have attack labels changed to benign. `y_train_true` keeps the real labels.
- `reward_poison/data.npz`: same records as clean. The reward change is applied during training.
- `sign_flip/data.npz`: same records as clean. The update is multiplied by -5 during training.
- `scaler.npz`: the feature names and scaling values
- `summary.json`: record counts and leakage check results

Probe, validation and test records stay clean in every folder. Benign is class 0.
`w_*` holds sampling weights and `capture_*` holds the capture of each record. The model does not use them.

### Preprocessing files

```
preprocess.py
 ├── columns.py        which columns are inputs, and the class numbers
 ├── read_raw.py       reads the flow files from the zip
 ├── split_data.py     splits each capture by time, with gaps
 ├── sampling.py       samples records and picks clients and attackers
 ├── scaling.py        fills missing values and scales features
 └── leakage_check.py  checks for overlap between parts
```

### Protection against leakage

- Each capture is split in time order, so testing always comes after training.
- There is a gap of at least 90 seconds between parts.
- Rows with the same feature values as a row in an earlier part are removed.
- The scaler is fitted on the server part only.
- Labels, IDs and capture-wide statistics are not used as inputs.

`data/processed` holds the older split.

## Poisoned copies of the other datasets

The datasets in `datasets/` contain ordinary network attacks. They have no poisoning attacks of their own, so `prepare_datasets.py` builds poisoned copies in `data/poisoned/<dataset>/`.

```
python prepare_datasets.py
python prepare_datasets.py --only TON_IoT
python main.py --data data/poisoned/TON_IoT/backdoor/data.npz
```

Each dataset uses an 80/10/10 split, 10 clients and 3 attackers. `data/poisoned/overview.csv` lists them all.

- `train` (70%): shared between the 10 clients
- `val` (5%): used to check the model while developing
- `server` (5%): used to fit the scaler and to make the probe set
- `test1`, `test2` (10% each): final testing

| Folder | Related to | What the attackers do |
| --- | --- | --- |
| `clean` | | Nothing |
| `label_flip` | | Label all their attack records as benign |
| `reward_poison` | | Give +0.8 instead of -2 for calling an attack benign |
| `sign_flip` | | Multiply their model update by -5 |
| `targeted_label_flip` | label flip | Label only one attack class as benign |
| `backdoor` | label flip | Write a trigger into half of their attack records and label those benign |
| `reward_scaled` | reward poisoning | Poison the reward and multiply the update by 5 |
| `gaussian_noise` | sign flip | Replace the update with random noise 5 times its size |

Only the attackers' training records change. `y_train_true` keeps the real labels and `class_names` gives the name of each class number. Reward, sign flip and noise attacks are applied during training.

`main.py` adds `target_missed` for targeted label flipping and `backdoor_success` for the backdoor. The backdoor score is the share of attack records called benign after the trigger is added.

```
prepare_datasets.py
 ├── dataset_readers.py  reads and cleans each dataset
 │    └── collect_rows.py  samples rows and removes duplicates
 ├── poison_attacks.py   builds one copy per attack
 ├── sampling.py
 ├── scaling.py
 └── leakage_check.py
```

### Notes on these datasets

- IP addresses, ports, timestamps and other ID columns are removed. Identical rows are kept once.
- Each attack type or capture is split in time or file order, with 1% of its rows skipped between parts.
- NF-ToN-IoT and NF-UNSW-NB15-v2 have no timestamps, so their split is random.
- CICIoMT2024 keeps its official split: official train files fill the 80% training side and official test files fill the two test sets.
- CIC-IIoT-2025 uses the 1-second windows only. KDD Cup 1999 uses `kddcup.data.gz`.
- CIC-Darknet2020 has no attacks. VPN and Tor traffic take their place.
- Edge-IIoTset uses `DNN-EdgeIIoT-dataset.csv` without MITM, DDoS_UDP, DDoS_ICMP and Fingerprinting.
- Columns that secretly hold the capture time are removed: `Idle` in CIC-ToN-IoT and CIC-Darknet2020, `IAT` in CICIoMT2024, and jitter mean and variance in N-BaIoT.
- Classes with fewer than 300 unique records are left out. In CIC-ToN-IoT every DoS and DDoS record was identical to a record of another class, so those are missing too.
- `run_experiments.py` and `report.py` still work only with the CICIoT2023 data.

## Running all experiments

```
python run_experiments.py --test_set test1
python report.py --test_set test1
```

`run_experiments.py` trains all four methods under all four conditions and saves the models and scores in `results/test1`. Finished runs are skipped, so delete that folder before running again with other settings. `report.py` makes the tables, charts and `report.md`.
