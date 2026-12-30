# -*- coding: UTF-8 -*-
"""Parse completed ReChorus console logs into a tidy leaderboard."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CONSOLE = ROOT / "artifacts" / "experiments" / "console"
OUT = ROOT / "results"


def parse_metrics(text: str) -> dict[str, float]:
    out = {}
    for item in text.split(","):
        if ":" in item:
            k, v = item.split(":", 1)
            try:
                out[k.strip()] = float(v)
            except ValueError:
                pass
    return out


def parse_log(path: Path) -> dict | None:
    data = path.read_bytes()
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        raw = data.decode("utf-16", errors="replace")
    else:
        raw = data.decode("utf-8-sig", errors="replace")
    raw = raw.replace("\r", "\n")
    if "Test After Training" not in raw:
        return None
    stem = path.stem
    parts = stem.split("__")
    if len(parts) < 2:
        return None
    dataset, model = parts[0], parts[1]
    tag = "__".join(parts[2:]) if len(parts) > 2 else "main"
    rec: dict = {"dataset": dataset, "model": model, "tag": tag}
    m = re.search(r"#params:\s*(\d+)", raw)
    if m:
        rec["params"] = int(m.group(1))
    m = re.search(r'"# user":\s*(\d+),\s*"# item":\s*(\d+),\s*"# entry":\s*(\d+)', raw)
    if m:
        rec["n_users"], rec["n_items"], rec["n_interactions"] = map(int, m.groups())
    epochs = []
    ep_re = re.compile(r"Epoch\s+(\d+)\s+loss=([0-9.]+)\s+\[([0-9.]+) s\]\s+dev=\(([^)]*)\)")
    for m in ep_re.finditer(raw):
        epochs.append({
            "epoch": int(m.group(1)), "train_loss": float(m.group(2)),
            "train_seconds": float(m.group(3)),
            "dev": parse_metrics(m.group(4)),
        })
    if epochs:
        rec["epochs_ran"] = len(epochs)
        rec["first_epoch_train_seconds"] = epochs[0]["train_seconds"]
        rec["mean_train_seconds_nonfirst"] = round(
            sum(e["train_seconds"] for e in epochs[1:]) / max(len(epochs) - 1, 1), 2
        ) if len(epochs) > 1 else epochs[0]["train_seconds"]
        rec["last_train_loss"] = epochs[-1]["train_loss"]
    m = re.search(r"Best Iter\(dev\)=\s*(\d+)\s+dev=\(([^)]*)\).*?\[([0-9.]+) s\]", raw)
    if m:
        rec["best_epoch"] = int(m.group(1))
        rec["best_dev"] = parse_metrics(m.group(2))
        rec["total_train_seconds"] = float(m.group(3))
    elif epochs:
        # Run was stopped at an epoch boundary for the CPU budget and the best
        # checkpoint was re-evaluated with --load 1 --train 0.  Reconstruct the
        # selected epoch from the same dev NDCG@5 criterion used by BaseRunner.
        best = max(epochs, key=lambda e: e["dev"].get("NDCG@5", float("-inf")))
        rec["best_epoch"] = best["epoch"]
        rec["best_dev"] = best["dev"]
        rec["total_train_seconds"] = round(sum(e["train_seconds"] for e in epochs), 1)
        rec["stopped_early_by_budget"] = True
    m = re.search(r"Test After Training:\s*\(([^)]*)\)", raw)
    if m:
        rec["test"] = parse_metrics(m.group(1))
    rec["log"] = str(path.relative_to(ROOT)).replace("\\", "/")
    rec["epoch_history"] = epochs
    return rec


def main() -> None:
    OUT.mkdir(exist_ok=True)
    records = []
    for path in sorted(CONSOLE.glob("*.log")):
        rec = parse_log(path)
        if rec is not None:
            records.append(rec)
    (OUT / "results.json").write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    rows = []
    for r in records:
        if r["tag"] != "main" or "test" not in r:
            continue
        row = {
            "dataset": r["dataset"], "model": r["model"], "params": r.get("params"),
            "best_epoch": r.get("best_epoch"), "epochs_ran": r.get("epochs_ran"),
            "train_sec_per_epoch": r.get("mean_train_seconds_nonfirst"),
            "total_train_sec": r.get("total_train_seconds"),
        }
        for metric in ["HR@5", "NDCG@5", "HR@10", "NDCG@10", "HR@20", "NDCG@20", "HR@50", "NDCG@50"]:
            row[metric] = r["test"].get(metric)
        rows.append(row)
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(["dataset", "NDCG@10", "HR@10"], ascending=[True, False, False])
    df.to_csv(OUT / "leaderboard.csv", index=False, encoding="utf-8-sig")
    print(df.to_string(index=False) if not df.empty else "No completed main runs yet.")
    print(f"\nWrote {OUT / 'leaderboard.csv'} and results.json ({len(records)} completed logs)")


if __name__ == "__main__":
    main()
