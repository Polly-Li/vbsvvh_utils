"""
just copied from HPG, not working currently
"""

#!/usr/bin/env python3
import argparse
import json
import glob
import os
import matplotlib.pyplot as plt

def main():
    parser = argparse.ArgumentParser(
        description="Plot training metrics and find best epoch based on test loss."
    )
    parser.add_argument("config", help="Path to input JSON configuration file.")
    args = parser.parse_args()

    config_path = args.config
    with open(config_path, "r") as f:
        config = json.load(f)

    name = os.path.splitext(os.path.basename(config_path))[0]

    input_dir = config.get("base_dir")
    if not input_dir:
        raise ValueError("Input JSON must contain 'base_dir'.")

    pattern = os.path.join(input_dir, name, f"{name}_model*_history.json")
    files = glob.glob(pattern)
    if not files:
        raise FileNotFoundError(f"No history file found matching {pattern}")
    history_file = files[0]

    with open(history_file, "r") as f:
        history = json.load(f)

    required_keys = ["train_loss", "test_loss", "train_bce", "test_bce",
                     "train_disco", "test_disco"]
    for k in required_keys:
        if k not in history:
            raise KeyError(f"Missing key '{k}' in history file {history_file}")

    # Find best stored epoch
    test_losses = history["test_loss"]
    saved_indices = list(range(4, len(test_losses), 5))
    best_idx = None
    best_loss = float("inf")
    for idx in saved_indices:
        if test_losses[idx] < best_loss:
            best_loss = test_losses[idx]
            best_idx = idx
    best_epoch = best_idx + 1 if best_idx is not None else None
    max_epoch = len(test_losses)

    # Output plots
    out_dir = os.path.join(input_dir, name)
    os.makedirs(out_dir, exist_ok=True)

    def plot_metric(train_key, test_key, out_name, ylabel):
        plt.figure()
        plt.plot(history[train_key], label="train")
        plt.plot(history[test_key], label="test")
        plt.xlabel("Epoch")
        plt.ylabel(ylabel)
        plt.title(f"{name}: {ylabel}")
        plt.legend()
        plt.yscale("log")
        out_path = os.path.join(out_dir, out_name)
        plt.savefig(out_path, bbox_inches="tight")
        plt.close()

    plot_metric("train_loss", "test_loss", f"{name}_total_loss.png", "Total Loss")
    plot_metric("train_bce", "test_bce", f"{name}_bce.png", "BCE Loss")
    plot_metric("train_disco", "test_disco", f"{name}_disco.png", "Disco")

    # Print JSON output with best & max epoch
    result = {"best_epoch": best_epoch, "max_epoch": max_epoch}
    print(json.dumps(result))

if __name__ == "__main__":
    main()