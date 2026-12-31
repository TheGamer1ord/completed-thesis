# All the settings for the experiment are kept here.
# Change a value in this file, or pass it on the command line, for example:
#   python main.py --method fedavg --attack reward --rounds 20

import argparse


def get_config(args=None):
    parser = argparse.ArgumentParser(description="Federated DQN intrusion detector")

    # Data
    # Path to a .npz file. If left empty, fake data is used.
    parser.add_argument("--data", type=str, default="")

    # Experiment
    # method: fedavg, misscheck, fedqcheck, fedqcheck_a
    parser.add_argument("--method", type=str, default="fedqcheck",
                        choices=["fedavg", "misscheck", "fedqcheck", "fedqcheck_a"])
    # attack: none, label, reward, sign, reward_scaled, noise
    # targeted and backdoor only work with a prepared data file.
    parser.add_argument("--attack", type=str, default="none",
                        choices=["none", "label", "reward", "sign",
                                 "targeted", "backdoor", "reward_scaled", "noise"])
    parser.add_argument("--seed", type=int, default=0)

    # Clients
    parser.add_argument("--clients", type=int, default=10)
    parser.add_argument("--attackers", type=int, default=3)
    parser.add_argument("--skew", type=float, default=0.3)

    # Training
    parser.add_argument("--rounds", type=int, default=50)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--buffer", type=int, default=20000)
    parser.add_argument("--explore_min", type=float, default=0.3)
    parser.add_argument("--explore_rounds", type=int, default=10)

    # Model size
    parser.add_argument("--hidden1", type=int, default=128)
    parser.add_argument("--hidden2", type=int, default=64)

    # Evaluation
    parser.add_argument("--average_last", type=int, default=10)
    # Without --final the validation set is used. Use --final only at the end.
    parser.add_argument("--final", action="store_true")
    # Which 10% test set to score with --final. "all" scores each one separately.
    parser.add_argument("--test_set", type=str, default="all",
                        choices=["test1", "test2", "test3", "all"])

    return parser.parse_args(args)
