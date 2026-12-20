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

print(f"\n=== Downstream Ecosystem Benchmark: [{LABEL}] (NumPy {np.__version__}) ===\n")
print(f"{'Library & Workload':<46} | {'Time (µs)':>10}")
print("-" * 61)

rng = np.random.default_rng(42)

# 1. SciPy benchmarks
try:
    from scipy.spatial import cKDTree, ConvexHull
    from scipy.interpolate import RegularGridInterpolator

    # 1a. cKDTree 2D point queries (N=50 and N=500)
    tree_pts = rng.uniform(0, 1, (5_000, 2))
    tree = cKDTree(tree_pts)
    for n in (10, 100, 500):
        qx = rng.uniform(0, 1, n)
        qy = rng.uniform(0, 1, n)
        t = measure_best(
            "tree.query(np.column_stack((qx, qy)), k=1)",
            {"np": np, "tree": tree, "qx": qx, "qy": qy},
        )
        print(f"{f'scipy.spatial.cKDTree.query (N={n})':<46} | {t * 1e6:10.3f}")

    # 1b. RegularGridInterpolator 2D evaluation (N=50 and N=500)
    gx = np.linspace(0, 1, 100)
    gy = np.linspace(0, 1, 100)
    grid_vals = np.sin(gx[:, None]) * np.cos(gy[None, :])
    interp = RegularGridInterpolator((gx, gy), grid_vals)
    for n in (50, 500):
        qx = rng.uniform(0, 1, n)
        qy = rng.uniform(0, 1, n)
        t = measure_best(
            "interp(np.column_stack((qx, qy)))",
            {"np": np, "interp": interp, "qx": qx, "qy": qy},
        )
        print(f"{f'scipy.interpolate.RegularGridInterp (N={n})':<46} | {t * 1e6:10.3f}")

    # 1c. 2D ConvexHull on small point clouds (N=50)
    hx = rng.uniform(0, 1, 50)
    hy = rng.uniform(0, 1, 50)
    t = measure_best(
        "ConvexHull(np.column_stack((hx, hy)))",
        {"np": np, "ConvexHull": ConvexHull, "hx": hx, "hy": hy},
    )
    print(f"{'scipy.spatial.ConvexHull (N=50)':<46} | {t * 1e6:10.3f}")

except ImportError:
    print("SciPy not installed in this environment (skipping SciPy cases)")

# 2. scikit-learn benchmarks
try:
    from sklearn.metrics.pairwise import paired_euclidean_distances
    from sklearn.preprocessing import StandardScaler

    for n in (50, 500):
        f1 = rng.normal(size=n)
        f2 = rng.normal(size=n)
        g1 = rng.normal(size=n)
        g2 = rng.normal(size=n)
        t = measure_best(
            "paired_euclidean_distances(np.column_stack((f1, f2)), np.column_stack((g1, g2)))",
            {"np": np, "paired_euclidean_distances": paired_euclidean_distances, "f1": f1, "f2": f2, "g1": g1, "g2": g2},
        )
        print(f"{f'sklearn.metrics.paired_distances (N={n})':<46} | {t * 1e6:10.3f}")

    scaler = StandardScaler().fit(rng.normal(size=(100, 3)))
    c1, c2, c3 = rng.normal(size=100), rng.normal(size=100), rng.normal(size=100)
    t = measure_best(
        "scaler.transform(np.column_stack((c1, c2, c3)))",
        {"np": np, "scaler": scaler, "c1": c1, "c2": c2, "c3": c3},
    )
    print(f"{'sklearn.StandardScaler.transform (N=100, 3D)':<46} | {t * 1e6:10.3f}")

except ImportError:
    print("scikit-learn not installed in this environment (skipping sklearn cases)")
