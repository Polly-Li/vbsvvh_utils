#!/usr/bin/env python3

import json
import argparse
import os
import matplotlib.pyplot as plt

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("json_path", help="Path to input JSON file")
    parser.add_argument("-n", type=int, default=None, help="Number of epochs to plot")
    args = parser.parse_args()

    # Load JSON
    with open(args.json_path, "r") as f:
        data = json.load(f)

    # Extract arrays
    keys = [#"train_loss", "test_loss",
            #"train_bce", "test_bce",
            "train_disco", "test_disco"]

    arrays = {}
    for k in keys:
        if k not in data:
            raise KeyError(f"'{k}' not found in JSON!")
        arrays[k] = data[k]

    # Determine slicing
    n = args.n
    if n is not None:
        for k in arrays:
            arrays[k] = arrays[k][:n]

    # X-axis = epoch numbers starting from 1
    length = len(arrays[keys[0]])
    epochs = list(range(1, length + 1))

    # Base output name
    json_name = os.path.splitext(os.path.basename(args.json_path))[0]

    # --------- Linear Scale Plot ----------
    plt.figure(figsize=(10, 6))
    for k in arrays:
        plt.plot(epochs, arrays[k], label=k)
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.title(f"Loss Curves (Linear) - {json_name}")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"lindisco_{json_name}.png")
    plt.close()

    # --------- Log Scale Plot ----------
    plt.figure(figsize=(10, 6))
    for k in arrays:
        plt.plot(epochs, arrays[k], label=k)
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.yscale("log")
    plt.title(f"Loss Curves (Log) - {json_name}")
    plt.legend()
    plt.grid(True, which="both")
    plt.tight_layout()
    plt.savefig(f"logdisco_{json_name}.png")
    plt.close()

    print(f"Saved: linloss_{json_name}.png")
    print(f"Saved: logloss_{json_name}.png")

if __name__ == "__main__":
    main()
