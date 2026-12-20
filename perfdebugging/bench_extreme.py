import gc
import os
import timeit
import numpy as np

LABEL = os.path.basename(os.getcwd())

def measure_best(stmt, setup_globals, repeats=5, target_time=0.05):
    timer = timeit.Timer(stmt, globals=setup_globals)
    timer.timeit(number=10)

    single = timer.timeit(number=3) / 3
    number = max(3, int(target_time / max(single, 1e-9)))

    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        raw_times = timer.repeat(repeat=repeats, number=number)
    finally:
        if gc_was_enabled:
            gc.enable()

    return min(raw_times) / number

print(f"\n=== Extreme Shapes Benchmark: [{LABEL}] (NumPy {np.__version__}) ===\n")

# 1. Ultra-Wide Tuples: K arrays of length N=100 (tests K=2..2,000)
print("1. Ultra-Wide Tuples (K arrays x N=100 float64)")
print(f"{'K arrays':>10} | {'col_stack (µs)':>14} | {'vstack (µs)':>12}")
print("-" * 44)
for k in [2, 10, 32, 64, 128, 500, 2_000]:
    arrays = tuple(np.arange(100, dtype=np.float64) for _ in range(k))
    env = {"np": np, "arrays": arrays}
    t_col = measure_best("np.column_stack(arrays)", env) * 1e6
    t_vst = measure_best("np.vstack(arrays)", env) * 1e6
    print(f"{k:10,d} | {t_col:14.3f} | {t_vst:12.3f}")

# 2. Ultra-Wide & Medium Length: K arrays of length N=2,000 (triggers L1/L2 cache thrashing)
print("\n2. Ultra-Wide Tuples (K arrays x N=2,000 float64)")
print(f"{'K arrays':>10} | {'col_stack (µs)':>14} | {'vstack (µs)':>12}")
print("-" * 44)
for k in [2, 16, 64, 256, 1_000]:
    arrays = tuple(np.arange(2_000, dtype=np.float64) for _ in range(k))
    env = {"np": np, "arrays": arrays}
    t_col = measure_best("np.column_stack(arrays)", env) * 1e6
    t_vst = measure_best("np.vstack(arrays)", env) * 1e6
    print(f"{k:10,d} | {t_col:14.3f} | {t_vst:12.3f}")

# 3. Ultra-Long 1-D Arrays: 2 arrays of length N=500,000 to 5,000,000
print("\n3. Ultra-Long 1-D Arrays (2 arrays x N float64)")
print(f"{'Size (N)':>10} | {'col_stack (ms)':>14} | {'vstack (ms)':>12}")
print("-" * 44)
for n in [500_000, 1_000_000, 2_000_000, 5_000_000]:
    x = np.arange(n, dtype=np.float64)
    y = np.arange(n, dtype=np.float64)
    env = {"np": np, "x": x, "y": y}
    t_col = measure_best("np.column_stack((x, y))", env, repeats=3, target_time=0.05) * 1e3
    t_vst = measure_best("np.vstack((x, y))", env, repeats=3, target_time=0.05) * 1e3
    print(f"{n:10,d} | {t_col:14.3f} | {t_vst:12.3f}")
