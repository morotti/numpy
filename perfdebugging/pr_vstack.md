ENH: Add C fast-path for np.vstack on 1-D arrays

## Issue
`np.vstack` incurs a ~1.40 us Python dispatch floor when stacking 1-D arrays, slowing down small-to-medium row-wise array construction.

## Explanation
`np.vstack` calls `atleast_2d(*tup)` in Python to promote each 1-D input to a `(1, N)` view before calling `np.concatenate(..., axis=0)`. For 1-D inputs of matching shape and dtype, this view creation and `concatenate` dispatch overhead can be bypassed entirely.

## Fix
Added `_fast_vstack` in `numpy/_core/src/multiarray/multiarraymodule.c`, called inside `np.vstack` when `dtype is None` (preserving `@array_function_dispatch`):
* **Fast-path:** Triggers on non-empty tuples/lists of exact 1-D `ndarray`s with matching shape, identical `PyArray_Descr*`, native byte order, and no object references (`!PyDataType_REFCHK`).
* **Memory layout:** Allocates a C-contiguous `(nrows, ncols)` array and copies each contiguous 1-D row via `memcpy` (with typed register-move loops for strided 1-D views).
* **Fallback:** Returns `NotImplemented` when `dtype` is specified or for empty inputs, >1-D arrays, subclasses, mixed dtypes, or non-native byte order.

## Benchmark
Isolated `np.vstack((x, y))` (`float64`, `t.best`):

| Size (N) | main (us) | PR (us) | Speedup |
|---------:|----------:|--------:|--------:|
|        1 |     1.409 |   0.290 |   4.86x |
|       10 |     1.396 |   0.297 |   4.70x |
|      100 |     1.473 |   0.361 |   4.08x |
|    1,000 |     1.771 |   0.600 |   2.95x |
|    5,000 |     2.691 |   1.507 |   1.79x |
|   50,000 |    14.843 |  12.000 |   1.24x |

Dtypes & fallback checks (`N = 1,000`):

| Case                   | main (us) | PR (us) | Speedup |
|:-----------------------|----------:|--------:|--------:|
| 3-row float64 (N=10)   |     1.638 |   0.306 |   5.35x |
| 1-row promotion (x,)   |     1.375 |   0.414 |   3.32x |
| 2-row uint8 [1B]       |     1.524 |   0.341 |   4.47x |
| 2-row sliced [::2]     |     1.965 |   1.137 |   1.73x |
| dtype=float32 fallback |     2.054 |   2.124 |   0.97x |

Downstream ecosystem (`SciPy` & `scikit-learn`):

| Workload                                  | main (us) | PR (us) | Change |
|:------------------------------------------|----------:|--------:|-------:|
| scipy.spatial.distance.pdist (3x256)      |     9.786 |   7.962 | -18.6% |
| scipy.linalg.svd (3x100 row-stacked)      |    10.435 |   8.707 | -16.5% |
| scipy.linalg.solve (3x3 row-stacked)      |    14.811 |  13.333 | -10.0% |
| sklearn.metrics.euclidean_distances(2x32) |   103.426 |  98.133 |  -5.1% |
