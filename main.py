# Start here. Example:
#   python main.py --method fedavg --attack reward

import json

from config import get_config
from data import load_data, make_fake_data
from train import run_training


def main():
    config = get_config()

    if config.data:
        print("Loading data from", config.data)
        data = load_data(config.data)
    else:
        print("No data file given, using fake data")
        data = make_fake_data(config.seed)

    results = run_training(config, data)

    output = {"method": config.method, "attack": config.attack, "seed": config.seed}
    output.update(results)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
