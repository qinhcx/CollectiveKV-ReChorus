# -*- coding: UTF-8 -*-
"""Prepare MovieLens-1M for ReChorus top-k sequential recommendation.

Protocol follows ReChorus-master/data/MovieLens_1M/MovieLens-1M.ipynb:
  1. keep ratings >= 4 as positive feedback;
  2. iterative 5-core filtering;
  3. time split by day: <= 80% train, (80%, 90%] dev, > 90% test;
  4. keep dev/test rows whose user and item appear in train;
  5. re-index users and items continuously starting from 1;
  6. sample 99 unique unseen negatives per dev/test row (seeds 1 and 2).

The original notebook downloads ml-1m.zip from GroupLens.  This script accepts a
pre-downloaded raw directory so it also works offline and is fully deterministic.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def five_core(pos: pd.DataFrame) -> pd.DataFrame:
    """Iteratively retain users and items with at least five interactions."""
    df = pos.copy()
    while True:
        ucnt = df["user_id"].value_counts()
        icnt = df["item_id"].value_counts()
        keep_u = set(ucnt[ucnt >= 5].index)
        keep_i = set(icnt[icnt >= 5].index)
        new = df[df["user_id"].isin(keep_u) & df["item_id"].isin(keep_i)]
        if len(new) == len(df):
            return new.reset_index(drop=True)
        df = new
        # The loop must eventually reach a fixed point; guard against bad input.
        if len(df) == 0:
            return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="artifacts/raw_ml1m")
    ap.add_argument("--out-dir", default="ReChorus-master/data/MovieLens_1M_seq")
    args = ap.parse_args()

    raw = Path(args.raw_dir) / "ml-1m"
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    ratings = pd.read_csv(
        raw / "ratings.dat", sep="::", engine="python", encoding="latin-1",
        names=["user_id", "item_id", "rating", "time"],
    )
    pos = ratings[ratings["rating"] >= 4][["user_id", "item_id", "time"]].copy()
    n_before = len(pos)
    pos = five_core(pos)
    print(f"positive={n_before}, after 5-core={len(pos)}, users={pos.user_id.nunique()}, items={pos.item_id.nunique()}")

    # Day index relative to the first positive interaction (same as notebook).
    pos["day"] = ((pos["time"] - pos["time"].min()) // 86400).astype(int)
    max_day = int(pos["day"].max())
    s1, s2 = int(max_day * 0.8), int(max_day * 0.9)
    train = pos[pos["day"] <= s1].copy()
    val = pos[(pos["day"] > s1) & (pos["day"] <= s2)].copy()
    test = pos[pos["day"] > s2].copy()
    train_u, train_i = set(train.user_id.unique()), set(train.item_id.unique())
    val = val[val.user_id.isin(train_u) & val.item_id.isin(train_i)].copy()
    test = test[test.user_id.isin(train_u) & test.item_id.isin(train_i)].copy()

    all_df = pd.concat([train, val, test], ignore_index=True)
    user_ids = sorted(all_df["user_id"].unique())
    item_ids = sorted(all_df["item_id"].unique())
    u2new = {old: i + 1 for i, old in enumerate(user_ids)}
    i2new = {old: i + 1 for i, old in enumerate(item_ids)}
    for df in (train, val, test):
        df["user_id"] = df["user_id"].map(u2new).astype(int)
        df["item_id"] = df["item_id"].map(i2new).astype(int)
        df.sort_values(["user_id", "time"], inplace=True)
        df.reset_index(drop=True, inplace=True)

    # Seen set over the complete timeline (not only the past), as in the notebook.
    clicked = {
        int(u): set(g["item_id"].values.astype(int))
        for u, g in all_df.assign(
            user_id=all_df["user_id"].map(u2new),
            item_id=all_df["item_id"].map(i2new),
        ).groupby("user_id")
    }
    all_items = np.array(sorted(i2new.values()), dtype=int)

    def add_negatives(df: pd.DataFrame, seed: int, n_neg: int = 99) -> pd.DataFrame:
        rng = np.random.default_rng(seed)
        col = []
        # One sampling call per row, without replacement, excluding every seen item.
        for uid in df["user_id"].values:
            seen = clicked[int(uid)]
            candidates = np.setdiff1d(all_items, np.fromiter(seen, dtype=int), assume_unique=False)
            # len(candidates) is far above 99 for both MovieLens splits.
            neg = rng.choice(candidates, size=n_neg, replace=False)
            col.append(neg.tolist())
        df = df.copy()
        df["neg_items"] = col
        return df

    val = add_negatives(val, 1)
    test = add_negatives(test, 2)

    train[["user_id", "item_id", "time"]].to_csv(out / "train.csv", sep="\t", index=False)
    val[["user_id", "item_id", "time", "neg_items"]].to_csv(out / "dev.csv", sep="\t", index=False)
    test[["user_id", "item_id", "time", "neg_items"]].to_csv(out / "test.csv", sep="\t", index=False)
    json.dump({str(k): int(v) for k, v in u2new.items()}, open(out / "user2newid.json", "w"), indent=2)
    json.dump({str(k): int(v) for k, v in i2new.items()}, open(out / "item2newid.json", "w"), indent=2)

    stats = {
        "users": len(user_ids), "items": len(item_ids),
        "train": len(train), "dev": len(val), "test": len(test),
        "max_day": max_day, "split_day_train": s1, "split_day_dev": s2,
        "positive_after_5core": len(pos), "negatives_per_row": 99,
        "source_md5_ratings": hashlib.md5((raw / "ratings.dat").read_bytes()).hexdigest(),
    }
    json.dump(stats, open(out / "stats.json", "w"), indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
