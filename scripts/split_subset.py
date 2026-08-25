#!/usr/bin/env python3
"""Sample a physics-balanced subset from a split JSON."""
import argparse
import json
import random
from collections import defaultdict


def sample_by_physics(data_path, k, seed=42):
    random.seed(seed)
    with open(data_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    buckets = defaultdict(list)
    for item in data:
        buckets[item["phy_know"]].append(item)
    selected = []
    for items in buckets.values():
        selected.extend(random.sample(items, min(k, len(items))))
    return selected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--per-physics", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    selected = sample_by_physics(args.input, args.per_physics, args.seed)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(selected, f, indent=2, ensure_ascii=False)
    print(f"Wrote {len(selected)} samples to {args.output}")


if __name__ == "__main__":
    main()
