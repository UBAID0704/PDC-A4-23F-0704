"""Part B: Metrics engine. Reads results/raw_timings.csv -> results/metrics.csv"""
import math
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_CSV = os.path.join(ROOT, "results", "raw_timings.csv")
OUT_CSV = os.path.join(ROOT, "results", "metrics.csv")


def speedup(t_s, t_p):
    return t_s / t_p


def efficiency(s, p):
    return s / p


def cost(p, t_p):
    return p * t_p


def total_overhead(p, t_p, t_s):
    return p * t_p - t_s


def serial_fraction(s, p):
    """Karp-Flatt / Amdahl serial fraction; undefined for p = 1."""
    if p == 1:
        return float("nan")
    return (1 / s - 1 / p) / (1 - 1 / p)


def compute(raw_path=RAW_CSV):
    raw = pd.read_csv(raw_path)
    med = raw.groupby(["workload", "n", "p"])["time_sec"].median().reset_index()
    serial = med[med.workload == "serial"].set_index("n")["time_sec"]
    par = med[med.workload == "parallel"]
    rows = []
    for _, r in par.iterrows():
        n, p, t_p = int(r.n), int(r.p), r.time_sec
        t_s = serial[n]
        s = speedup(t_s, t_p)
        rows.append({
            "n": n, "p": p, "T_S": t_s, "T_P": t_p,
            "speedup": s, "efficiency": efficiency(s, p),
            "cost": cost(p, t_p), "overhead": total_overhead(p, t_p, t_s),
            "serial_fraction": serial_fraction(s, p),
        })
    return pd.DataFrame(rows).sort_values(["n", "p"]).reset_index(drop=True)


def isoefficiency(df, target=0.6):
    """Bonus: smallest n keeping E >= target as p doubles.

    Fit T_S = c*n and T_o(p) = a_p + b_p*n from the measured sizes, then
    E = T_S/(T_S+T_o) >= target  <=>  T_o <= T_S*(1-target)/target.
    """
    c = np.polyfit(df.n, df.T_S, 1)[0]
    ratio = (1 - target) / target
    out = {}
    for p, g in df[df.p > 1].groupby("p"):
        b, a = np.polyfit(g.n, g.overhead, 1)
        denom = ratio * c - b
        out[int(p)] = max(a / denom, 0) if denom > 0 else math.inf
    return out


def main():
    df = compute()
    df.to_csv(OUT_CSV, index=False)
    print("\n=== Performance metrics (median of runs) ===")
    print(df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\n=== Bonus: problem size needed to keep E >= 0.6 as p doubles ===")
    for p, n in isoefficiency(df).items():
        txt = "not reachable (overhead grows faster than work)" if math.isinf(n) else f"n >= {n:,.0f}"
        print(f"  p = {p}: {txt}")
    print(f"\nSaved {OUT_CSV}")


if __name__ == "__main__":
    main()
