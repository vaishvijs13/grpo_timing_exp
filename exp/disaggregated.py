import argparse
import csv
import math
import os

import pandas as pd

BS = 4
G_VALS = [4, 8, 16, 32]
N_INF = [2, 4, 8]


def mean(s):
    v = s.dropna()
    return float(v.mean()) if len(v) > 0 else math.nan


def t_disag(roll, grad, ninf, ntrain=1.0):
    return max(roll / ninf, grad / ntrain)


def compute(rdir, odir):
    rows = []

    for g in G_VALS:
        path = os.path.join(rdir, f"results_G{g}.csv")
        if not os.path.exists(path):
            continue

        df = pd.read_csv(path)
        roll = mean(df["rollout_time"])
        grad = mean(df["gradient_time"])
        total = mean(df["total_step_time"])

        if any(math.isnan(v) for v in [roll, grad, total]):
            continue

        base_thpt = (g * BS) / total
        ratio = roll / grad

        thpt = {}
        for n in N_INF:
            thpt[n] = (g * BS) / t_disag(roll, grad, n)

        opt_thpt = (g * BS) / grad
        speedup = opt_thpt / base_thpt

        rows.append({
            "G": g,
            "mean_rollout_s": roll,
            "mean_grad_s": grad,
            "baseline_thpt": base_thpt,
            "opt_ratio": ratio,
            "theory_thpt_2to1": thpt[2],
            "theory_thpt_4to1": thpt[4],
            "theory_thpt_8to1": thpt[8],
            "theory_thpt_optimal": opt_thpt,
            "speedup_optimal": speedup,
        })

    if not rows:
        return []

    os.makedirs(odir, exist_ok=True)
    out = os.path.join(odir, "disaggregated_theory.csv")
    fields = [
        "G", "mean_rollout_s", "mean_grad_s", "baseline_thpt", "opt_ratio",
        "theory_thpt_2to1", "theory_thpt_4to1", "theory_thpt_8to1",
        "theory_thpt_optimal", "speedup_optimal",
    ]
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results_dir", default="../results")
    p.add_argument("--output_dir", default="../results")
    args = p.parse_args()
    compute(args.results_dir, args.output_dir)


if __name__ == "__main__":
    main()
