"""Run the baseline and every experiment scenario over several seeds.

    python -m src.run_experiments                       # all scenarios, seeds 42 43 44
    python -m src.run_experiments --exps B E1 --seeds 42
    python -m src.run_experiments --smoke               # 1 epoch each, nothing saved
"""
from __future__ import annotations

import argparse

import pandas as pd

from .train import get_config, run
from .utils import load_yaml, resolve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exps", nargs="*", default=None)
    ap.add_argument("--seeds", nargs="*", type=int, default=[42, 43, 44])
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    exps = args.exps or list(load_yaml(resolve("config/experiments.yaml"))["experiments"])
    out_csv = resolve("outputs/results/runs.csv")
    rows = []
    for exp in exps:
        for seed in args.seeds:
            cfg = get_config(exp)
            if args.smoke:
                cfg["train"]["epochs"] = 1
            res = run(cfg, seed, save_model=not args.smoke, verbose=not args.smoke)
            if args.smoke:
                print(f"smoke {exp}: ok, params={res['params_total']}, "
                      f"val_f1={res['val_f1']:.3f}, {res['train_time_s']:.1f}s")
                continue
            rows.append(res)
            # merge with previous results so partial re-runs do not wipe the table
            new = pd.DataFrame(rows)
            if out_csv.exists():
                old = pd.read_csv(out_csv)
                keys = set(zip(new["exp"], new["seed"]))
                old = old[[(e, s) not in keys for e, s in zip(old["exp"], old["seed"])]]
                new = pd.concat([old, new], ignore_index=True)
            out_csv.parent.mkdir(parents=True, exist_ok=True)
            new.sort_values(["exp", "seed"]).to_csv(out_csv, index=False)


if __name__ == "__main__":
    main()
