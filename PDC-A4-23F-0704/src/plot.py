"""Part C: Automated visualization. Reads results/metrics.csv -> figures/*.png"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV = os.path.join(ROOT, "results", "metrics.csv")
FIG = os.path.join(ROOT, "figures")


def draw(ax, df, which):
    ns = sorted(df.n.unique())
    if which == "time":
        for n in ns:
            g = df[df.n == n]
            ax.plot(g.p, g.T_P, marker="o", label=f"n = {n:.0e}")
        ax.set(title="Execution Time vs Processes", xlabel="Processes (p)",
               ylabel="Execution time (s)", yscale="log")
    elif which == "speedup":
        for n in ns:
            g = df[df.n == n]
            ax.plot(g.p, g.speedup, marker="o", label=f"n = {n:.0e}")
        ps = sorted(df.p.unique())
        ax.plot(ps, ps, "k--", label="Ideal (S = p)")
        ax.set(title="Speedup vs Processes", xlabel="Processes (p)", ylabel="Speedup (T_S / T_P)")
    elif which == "eff":
        for n in ns:
            g = df[df.n == n]
            ax.plot(g.p, g.efficiency, marker="o", label=f"n = {n:.0e}")
        ax.set(title="Efficiency vs Processes", xlabel="Processes (p)", ylabel="Efficiency (S / p)")
    elif which == "overhead":
        for n in ns:
            g = df[df.n == n]
            ax.plot(g.p, g.overhead, marker="o", label=f"n = {n:.0e}")
        ax.set(title="Total Overhead vs Processes", xlabel="Processes (p)",
               ylabel="Total overhead T_o (s)")
    ax.set_xticks(sorted(df.p.unique()))
    ax.grid(alpha=0.3)
    ax.legend()


PLOTS = [("time", "1_execution_time.png"), ("speedup", "2_speedup.png"),
         ("eff", "3_efficiency.png"), ("overhead", "4_overhead.png")]


def main():
    df = pd.read_csv(CSV)
    os.makedirs(FIG, exist_ok=True)
    for which, name in PLOTS:
        fig, ax = plt.subplots(figsize=(6, 4))
        draw(ax, df, which)
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, name), dpi=150)
        plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for ax, (which, _) in zip(axes.ravel(), PLOTS):
        draw(ax, df, which)
    fig.suptitle("Parallel Performance Dashboard - Sum of n numbers")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "5_dashboard.png"), dpi=150)
    plt.close(fig)
    print(f"Saved 5 figures in {FIG}")


if __name__ == "__main__":
    main()
