# -*- coding: UTF-8 -*-
"""Reproduce the main ReChorus experiments reported in the course report.

Usage examples (run from the workspace root with .venv activated):
  python scripts/run_experiments.py --only CollectiveKV,SASRec
  python scripts/run_experiments.py --only CollectiveKV --dataset MovieLens_1M_seq
  python scripts/run_experiments.py --max-parallel 3 --threads-per-job 8

Each run starts ReChorus-master/src/main.py in its own process, uses the
official ReChorus sequential demo hyper-parameters for the three baselines,
and writes raw logs to artifacts/experiments/.  Completed runs are skipped.
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RECHORUS_SRC = ROOT / "ReChorus-master" / "src"
EXP_DIR = ROOT / "artifacts" / "experiments"
LOG_DIR = EXP_DIR / "logs"
CONSOLE_DIR = EXP_DIR / "console"
MODEL_DIR = EXP_DIR / "models"

DATASETS = {
    "Grocery_and_Gourmet_Food": {"epoch": 40, "early_stop": 8, "sasrec_epoch": 60},
    # CPU-budget cap used in the report: SASRec 30 epochs, other models 15.
    "MovieLens_1M_seq": {"epoch": 15, "early_stop": 6, "sasrec_epoch": 30},
}

# Official ReChorus Topk_Amazon.sh settings for GRU4Rec / NARM / SASRec.
COMMON = ["--path", "../data/", "--history_max", "20", "--batch_size", "256", "--num_workers", "0"]
MODELS = {
    "SASRec": ["--emb_size", "64", "--num_layers", "1", "--num_heads", "1", "--lr", "1e-4", "--l2", "1e-6"],
    "GRU4Rec": ["--emb_size", "64", "--hidden_size", "100", "--lr", "1e-3", "--l2", "1e-4"],
    "NARM": ["--emb_size", "64", "--hidden_size", "100", "--attention_size", "4", "--lr", "1e-3", "--l2", "1e-4"],
    # CollectiveKV paper: pool m=10000, peak=0.01, balance=1.0.  m is scaled to
    # 1024 for the ReChorus item scale and CPU budget (see report limitations).
    "CollectiveKV": [
        "--emb_size", "64", "--num_layers", "1", "--num_heads", "1",
        "--user_kv_dim", "1", "--pool_size", "1024", "--peak_weight", "0.01",
        "--balance_weight", "1.0", "--lr", "1e-3", "--l2", "1e-4",
    ],
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="comma-separated model names; empty runs all")
    ap.add_argument("--dataset", default="", help="restrict to one dataset")
    ap.add_argument("--max-parallel", type=int, default=3)
    ap.add_argument("--threads-per-job", type=int, default=8)
    ap.add_argument("--epoch", type=int, default=None, help="override max epochs (pilots only)")
    ap.add_argument("--tag", default="", help="suffix for custom/ablation runs")
    args = ap.parse_args()

    for d in (LOG_DIR, CONSOLE_DIR, MODEL_DIR):
        d.mkdir(parents=True, exist_ok=True)
    models = [m for m in MODELS if not args.only or m in args.only.split(",")]
    datasets = [d for d in DATASETS if not args.dataset or d == args.dataset]

    suffix = "__" + args.tag if args.tag else ""
    runs = []
    for dataset in datasets:
        for model in models:
            ds = DATASETS[dataset]
            epoch = args.epoch or (ds["sasrec_epoch"] if model == "SASRec" else ds["epoch"])
            stem = f"{dataset}__{model}{suffix}"
            log_file = LOG_DIR / (stem + ".txt")
            model_file = MODEL_DIR / (stem + ".pt")
            console = CONSOLE_DIR / (stem + ".log")
            rel_log = os.path.relpath(log_file, RECHORUS_SRC).replace("\\", "/")
            rel_model = os.path.relpath(model_file, RECHORUS_SRC).replace("\\", "/")
            cmd = [
                sys.executable, "-X", "utf8", "main.py",
                "--model_name", model, "--dataset", dataset,
                *COMMON, *MODELS[model],
                "--epoch", str(epoch), "--early_stop", str(ds["early_stop"]),
                "--random_seed", "0", "--save_final_results", "0",
                "--log_file", rel_log, "--model_path", rel_model,
            ]
            if console.exists():
                data = console.read_bytes()
                text = (data.decode("utf-16", errors="replace") if data.startswith((b"\xff\xfe", b"\xfe\xff"))
                        else data.decode("utf-8-sig", errors="replace")).replace("\r", "\n")
                if "Test After Training" in text:
                    print(f"[skip] {dataset} / {stem} already completed")
                    continue
            runs.append((dataset, model, cmd, console, log_file, model_file))
    if not runs:
        print("Nothing to run.")
        return

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(args.threads_per_job)
    env["MKL_NUM_THREADS"] = str(args.threads_per_job)
    env["PYTHONUTF8"] = "1"
    pending = list(runs)
    running = []  # (process, item, output_handle)
    failures = []
    while pending or running:
        while pending and len(running) < args.max_parallel:
            item = pending.pop(0)
            dataset, model, cmd, console, log_file, model_file = item
            print(f"[start] {dataset} / {console.stem}", flush=True)
            out = open(console, "w", encoding="utf-8", errors="replace")
            proc = subprocess.Popen(
                cmd, cwd=str(RECHORUS_SRC), stdout=out, stderr=subprocess.STDOUT, env=env
            )
            running.append((proc, item, out))
        time.sleep(2)
        for i, (proc, item, out) in enumerate(list(running)):
            rc = proc.poll()
            if rc is None:
                continue
            out.close()
            dataset, model, cmd, console, log_file, model_file = item
            print(f"[done]  {dataset} / {console.stem} rc={rc} at {dt.datetime.now():%H:%M:%S}", flush=True)
            running.pop(i)
            data = console.read_bytes()
            text = (data.decode("utf-16", errors="replace") if data.startswith((b"\xff\xfe", b"\xfe\xff"))
                    else data.decode("utf-8-sig", errors="replace")).replace("\r", "\n")
            if rc != 0 or "Test After Training" not in text:
                failures.append((dataset, console.stem, rc))
            break  # re-check the running list after removing an element
    if failures:
        raise SystemExit(f"failed runs: {failures}")
    print("All requested runs completed.")


if __name__ == "__main__":
    main()
