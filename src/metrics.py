import math
from pathlib import Path
from typing import Dict
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_CSV = ROOT / "results" / "raw_timings.csv"
OUT_CSV = ROOT / "results" / "metrics.csv"


def speedup(t_s: float, t_p: float) -> float:
    """Compute parallel speedup: S = T_S / T_P."""
    return t_s / t_p


def efficiency(s: float, p: int) -> float:
    """Compute parallel efficiency: E = S / p."""
    return s / p


def cost(p: int, t_p: float) -> float:
    """Compute parallel cost (work): C = p * T_P."""
    return p * t_p


def total_overhead(p: int, t_p: float, t_s: float) -> float:
    """Compute total parallel overhead: T_o = p * T_P - T_S."""
    return p * t_p - t_s


def serial_fraction(s: float, p: int) -> float:
    """Compute Karp-Flatt serial fraction."""
    if p == 1:
        return float("nan")
    return (1 / s - 1 / p) / (1 - 1 / p)


def compute(raw_path: Path = RAW_CSV) -> pd.DataFrame:
    """Aggregate median timings and compute performance metrics."""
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
            "n": n,
            "p": p,
            "T_S": t_s,
            "T_P": t_p,
            "speedup": s,
            "efficiency": efficiency(s, p),
            "cost": cost(p, t_p),
            "overhead": total_overhead(p, t_p, t_s),
            "serial_fraction": serial_fraction(s, p),
        })

    return pd.DataFrame(rows).sort_values(["n", "p"]).reset_index(drop=True)


def isoefficiency(df: pd.DataFrame, target: float = 0.6) -> Dict[int, float]:
    """Estimate smallest problem size n keeping E >= target as p doubles."""
    c = np.polyfit(df.n, df.T_S, 1)
    ratio = (1 - target) / target
    out = {}

    for p, g in df[df.p > 1].groupby("p"):
        b, a = np.polyfit(g.n, g.overhead, 1)
        denom = ratio * c - b
        out[int(p)] = max(a / denom, 0) if denom > 0 else math.inf

    return out


def main() -> None:
    df = compute()
    df.to_csv(OUT_CSV, index=False)

    print("\n=== Performance metrics (median of runs) ===")
    print(df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n=== Bonus: problem size needed to keep E >= 0.6 as p doubles ===")
    for p, n in isoefficiency(df).items():
        txt = (
            "not reachable (overhead grows faster than work)"
            if math.isinf(n)
            else f"n >= {n:,.0f}"
        )
        print(f"  p = {p}: {txt}")

    print(f"\nSaved {OUT_CSV}")


if __name__ == "__main__":
    main()
