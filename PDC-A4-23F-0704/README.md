# PDC Assignment 4 - Parallel Performance Analyzer

**Roll No:** 23F-0704  **Course:** Parallel & Distributed Computing

## Description

This project measures how well a simple workload speeds up when it is split across several
worker processes. It implements a serial and a parallel version, times both, computes
standard parallel-performance metrics, and plots them automatically.

**Chosen workload: Option 1 - Sum of n numbers** (sum of the integers 0 .. n-1).

- **Serial (T_S):** single-threaded, vectorised NumPy, processed in cache-sized blocks. The closed form n(n-1)/2 was deliberately not used, because it takes constant time and would make a parallel comparison meaningless.
- **Parallel (T_P):** Python `multiprocessing.Pool`; the range is split into p equal slices, each worker sums its slice with the same kernel, and the partial sums are added. The pool is created and warmed up before timing, so timings exclude process start-up.
- **Experiment:** p = 1, 2, 4, 8 workers; n = 10^6, 10^7, 10^8; 5 runs each; the median is used.
- Every result is checked against n(n-1)/2 for correctness.

## Machine Specs

| Item | Value |
|---|---|
| CPU model | `<FILL IN>` |
| Cores / threads | `<FILL IN>` |
| RAM | `<FILL IN>` |
| OS | Windows `<version>` |
| Python | 3.14 (NumPy 2.5, pandas 3.0, Matplotlib 3.11) |

## Project Structure

```
PDC-A4-23F-0704/
├── src/
│   ├── main.py        # timing loop (serial + parallel); runs everything end-to-end
│   ├── metrics.py     # computes speedup, efficiency, cost, overhead, serial fraction
│   └── plot.py        # generates the figures
├── results/
│   ├── raw_timings.csv
│   └── metrics.csv
├── figures/           # all generated plots
├── README.md
└── requirements.txt
```

## Install and Run

```
pip install -r requirements.txt
python src/main.py
```

`main.py` runs the whole pipeline: timings -> `results/raw_timings.csv` -> metrics table
and `results/metrics.csv` -> figures in `figures/`.

## Results

Terminal output (median of 5 runs):

```
        n  p    T_S    T_P  speedup  efficiency   cost  overhead  serial_fraction
  1000000  1 0.0035 0.0044   0.7982      0.7982 0.0044    0.0009              NaN
  1000000  2 0.0035 0.0060   0.5885      0.2943 0.0120    0.0085           2.3982
  1000000  4 0.0035 0.0036   0.9741      0.2435 0.0146    0.0110           1.0355
  1000000  8 0.0035 0.0059   0.5961      0.0745 0.0476    0.0440           1.7743
 10000000  1 0.0412 0.0409   1.0073      1.0073 0.0409   -0.0003              NaN
 10000000  2 0.0412 0.0401   1.0290      0.5145 0.0801    0.0389           0.9437
 10000000  4 0.0412 0.0316   1.3057      0.3264 0.1263    0.0850           0.6879
 10000000  8 0.0412 0.0423   0.9747      0.1218 0.3383    0.2970           1.0297
100000000  1 0.5180 0.5896   0.8784      0.8784 0.5896    0.0717              NaN
100000000  2 0.5180 0.4287   1.2082      0.6041 0.8574    0.3395           0.6554
100000000  4 0.5180 0.2788   1.8581      0.4645 1.1150    0.5971           0.3842
100000000  8 0.5180 0.3602   1.4378      0.1797 2.8820    2.3640           0.6520

Bonus: problem size needed to keep E >= 0.6 as p doubles
  p = 2: n >= 35,467,217
  p = 4: not reachable (overhead grows faster than work)
  p = 8: not reachable (overhead grows faster than work)
```

Times are in seconds. Serial fraction is undefined (NaN) at p = 1.

### Figures

**Execution time vs p**

![Execution time](figures/1_execution_time.png)

**Speedup vs p (with ideal line)**

![Speedup](figures/2_speedup.png)

**Efficiency vs p**

![Efficiency](figures/3_efficiency.png)

**Total overhead vs p**

![Overhead](figures/4_overhead.png)

**Dashboard (all four)**

![Dashboard](figures/5_dashboard.png)

## Analysis

The parallel sum shows only modest speedup, and the reasons are visible in the overhead,
efficiency and speedup results. The best case is n = 10^8 with p = 4, where speedup reaches
1.86x against an ideal of 4x, giving an efficiency of 46%. At p = 8 speedup falls back to
1.44x and efficiency to 18%, so adding workers beyond four made the program slower.

**Overhead sources.** Total overhead T_o = p*T_P - T_S grows steadily with p: at n = 10^8 it
rises from 0.07 s (p = 1) to 0.34 s, 0.60 s and 2.36 s for p = 2, 4, 8. The main sources are
inter-process communication (sending ranges to workers and returning partial sums through
pickling), task dispatch and synchronisation, and contention for shared memory bandwidth.
Summing numbers does very little arithmetic per byte, so it is memory-bound: extra processes
compete for the same RAM bandwidth instead of adding useful compute. When p exceeds the
number of physical cores, process scheduling and context switching add further overhead.

**Efficiency trends.** Efficiency E = S/p decreases as p increases for every problem size,
and cost p*T_P increases (2.88 s at p = 8 versus 0.52 s serial for n = 10^8), meaning the
parallel version pays for far more processor time than it saves. Efficiency improves with
larger n because overhead is mostly fixed per run while useful work grows: at n = 10^6 and
10^7 the sum takes only milliseconds, so overhead cancels the gain and speedup stays near or
below 1. At p = 2 efficiency exceeds 0.6 only at n = 10^8, and the iso-efficiency estimate
says about n >= 35 million is needed to hold E >= 0.6; for p = 4 and 8 overhead grows faster
than the work, so E = 0.6 is not reachable for this workload.

**Scalability limits and parallel fraction.** The measured serial fraction
f = (1/S - 1/p)/(1 - 1/p) is 0.38 at p = 4 and 0.65 at p = 2 and p = 8 for n = 10^8. By
Amdahl's law the maximum speedup is 1/f, about 2.6x at f = 0.38, which matches the observed
flattening of the speedup curve far below the ideal line. This f is an effective serial
fraction: it includes real serial work (splitting, merging) and also overhead and memory
limits, so the parallel fraction (1 - f) is only about 35-60%. The curve flattens and then
drops because the problem is not strongly scalable: the program is weakly scalable only if
n is increased together with p. The workload suits parallelism poorly; compute-heavy
workloads (primes, Monte-Carlo) would give much better speedup.
