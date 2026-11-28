"""Part A: Serial vs parallel SUM OF n NUMBERS (Option 1), timing loop.

Run end-to-end with:  python src/main.py
Writes results/raw_timings.csv, then calls metrics.py and plot.py.
"""
import csv
import os
import statistics
import sys
import time
from multiprocessing import Pool

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
RAW_CSV = os.path.join(RESULTS, "raw_timings.csv")

WORKLOAD = "sum"
SIZES = [10**6, 10**7, 10**8]
PROCS = [1, 2, 4, 8]
REPEATS = 5
CHUNK = 1 << 20  # keeps memory small and inside CPU cache


def sum_range(bounds):
    """Sum the integers in [lo, hi) using cache-sized numpy blocks."""
    lo, hi = bounds
    total = 0
    for s in range(lo, hi, CHUNK):
        total += int(np.arange(s, min(s + CHUNK, hi), dtype=np.int64).sum())
    return total


def serial_sum(n):
    """Fastest single-threaded version (T_S): vectorised, blocked numpy."""
    return sum_range((0, n))


def split(n, p):
    step = n // p
    return [(i * step, n if i == p - 1 else (i + 1) * step) for i in range(p)]


def parallel_sum(pool, n, p):
    return sum(pool.map(sum_range, split(n, p), chunksize=1))


def timed(fn, *args):
    t0 = time.perf_counter()
    result = fn(*args)
    return result, time.perf_counter() - t0


def run_all():
    os.makedirs(RESULTS, exist_ok=True)
    rows = []
    for n in SIZES:
        expected = n * (n - 1) // 2
        serial_times = []
        for r in range(1, REPEATS + 1):
            res, t = timed(serial_sum, n)
            assert res == expected, "serial result wrong"
            serial_times.append(t)
            rows.append(("serial", n, 1, r, t))
        print(f"n={n:>11,} serial   median={statistics.median(serial_times):.5f}s")
    for p in PROCS:
        # Pool is created once per p and warmed up, so timings measure the
        # parallel computation + dispatch/merge overhead, not process start-up.
        with Pool(p) as pool:
            pool.map(sum_range, [(0, 1000)] * p)
            for n in SIZES:
                expected = n * (n - 1) // 2
                times = []
                for r in range(1, REPEATS + 1):
                    res, t = timed(parallel_sum, pool, n, p)
                    assert res == expected, "parallel result wrong"
                    times.append(t)
                    rows.append(("parallel", n, p, r, t))
                print(f"n={n:>11,} p={p}      median={statistics.median(times):.5f}s")
    with open(RAW_CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["workload", "n", "p", "run", "time_sec"])
        w.writerows(rows)
    print(f"Saved {RAW_CSV}")


if __name__ == "__main__":
    run_all()
    import metrics
    import plot
    metrics.main()
    plot.main()
