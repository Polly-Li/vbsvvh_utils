#!/usr/bin/env python3
import sys
import json

def main():
    if len(sys.argv) != 2:
        print("Usage: python3 get_best_idx.py file.json")
        sys.exit(1)

    json_file = sys.argv[1]

    # Load JSON
    try:
        with open(json_file, "r") as f:
            data = json.load(f)
    except Exception as e:
        print(f"ERROR: Cannot read {json_file}: {e}")
        sys.exit(1)

    # Ensure "test_loss" exists
    if "test_loss" not in data:
        print("ERROR: JSON does not contain key 'test_loss'")
        sys.exit(1)

    arr = data["test_loss"]

    if not isinstance(arr, list) or len(arr) == 0:
        print("ERROR: 'test_loss' is empty or not a list.")
        sys.exit(1)

    # Find minimum index
    min_idx = min(range(len(arr)), key=lambda i: arr[i])
    min_val = arr[min_idx]

    print(min_idx)   # Only print the index (as requested)
    # If you want to print value also:
    # print("Index:", min_idx, "Value:", min_val)


if __name__ == "__main__":
    main()
