import gc
import os
import timeit
import numpy as np

LABEL = os.path.basename(os.getcwd())

def measure_best(stmt, setup_globals, repeats=7, target_time=0.05):
    timer = timeit.Timer(stmt, globals=setup_globals)
    timer.timeit(number=50)

    single = timer.timeit(number=10) / 10
    number = max(10, int(target_time / max(single, 1e-9)))

    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        raw_times = timer.repeat(repeat=repeats, number=number)
    finally:
        if gc_was_enabled:
            gc.enable()

    return min(raw_times) / number

print(f"\n=== Downstream Ecosystem Benchmark (vstack): [{LABEL}] (NumPy {np.__version__}) ===\n")
print(f"{'Library & Workload':<48} | {'Time (µs)':>10}")
print("-" * 63)

rng = np.random.default_rng(42)

# 1. SciPy benchmarks
try:
    from scipy.linalg import solve, svd
    from scipy.spatial.distance import pdist, cdist
    from scipy.stats import chi2_contingency

    # 1a. scipy.linalg.solve on small 3x3 row-stacked systems
    r1, r2, r3 = rng.normal(size=3), rng.normal(size=3), rng.normal(size=3)
    rhs = rng.normal(size=3)
    t = measure_best(
        "solve(np.vstack((r1, r2, r3)), rhs)",
        {"np": np, "solve": solve, "r1": r1, "r2": r2, "r3": r3, "rhs": rhs},
    )
    print(f"{'scipy.linalg.solve (3x3 row-stacked)':<48} | {t * 1e6:10.3f}")

    # 1b. scipy.linalg.svd on (3, 100) row-stacked matrix
    s1, s2, s3 = rng.normal(size=100), rng.normal(size=100), rng.normal(size=100)
    t = measure_best(
        "svd(np.vstack((s1, s2, s3)), full_matrices=False)",
        {"np": np, "svd": svd, "s1": s1, "s2": s2, "s3": s3},
    )
    print(f"{'scipy.linalg.svd (3x100 row-stacked)':<48} | {t * 1e6:10.3f}")

    # 1c. scipy.spatial.distance.pdist on 3 1-D embedding vectors (D=128)
    for dim in (32, 256):
        e1, e2, e3 = rng.normal(size=dim), rng.normal(size=dim), rng.normal(size=dim)
        t = measure_best(
            "pdist(np.vstack((e1, e2, e3)))",
            {"np": np, "pdist": pdist, "e1": e1, "e2": e2, "e3": e3},
        )
        print(f"{f'scipy.spatial.distance.pdist (3x{dim})':<48} | {t * 1e6:10.3f}")

    # 1d. scipy.stats.chi2_contingency on 2x10 contingency table
    obs1 = rng.integers(10, 100, size=10)
    obs2 = rng.integers(10, 100, size=10)
    t = measure_best(
        "chi2_contingency(np.vstack((obs1, obs2)))",
        {"np": np, "chi2_contingency": chi2_contingency, "obs1": obs1, "obs2": obs2},
    )
    print(f"{'scipy.stats.chi2_contingency (2x10 table)':<48} | {t * 1e6:10.3f}")

except ImportError:
    print("SciPy not installed in this environment (skipping SciPy cases)")

# 2. scikit-learn benchmarks
try:
    from sklearn.metrics.pairwise import cosine_similarity, euclidean_distances

    for dim in (32, 256):
        u1, u2, u3 = rng.normal(size=dim), rng.normal(size=dim), rng.normal(size=dim)
        t = measure_best(
            "cosine_similarity(np.vstack((u1, u2, u3)))",
            {"np": np, "cosine_similarity": cosine_similarity, "u1": u1, "u2": u2, "u3": u3},
        )
        print(f"{f'sklearn.metrics.cosine_similarity (3x{dim})':<48} | {t * 1e6:10.3f}")

        t = measure_best(
            "euclidean_distances(np.vstack((u1, u2)), np.vstack((u2, u3)))",
            {"np": np, "euclidean_distances": euclidean_distances, "u1": u1, "u2": u2, "u3": u3},
        )
        print(f"{f'sklearn.metrics.euclidean_distances (2x{dim})':<48} | {t * 1e6:10.3f}")

except ImportError:
    print("scikit-learn not installed in this environment (skipping sklearn cases)")
