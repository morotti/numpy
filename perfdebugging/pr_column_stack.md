ENH: Add C fast-path for np.column_stack on 1-D arrays

## Issue
`np.column_stack` has a ~1.28 us Python overhead floor on small-to-medium 1-D arrays, making coordinate and feature stacking slow in tight loops.
Closes #10321.

## Explanation
Currently, `np.column_stack` converts each input via `array(..., ndmin=2).T` in Python and delegates to `np.concatenate(..., axis=1)`. Creating intermediate 2-D views and dispatching through `concatenate` dominates runtime for `N <= 2,000`. Using `np.vstack(...).T` as a workaround is not viable because it returns an F-contiguous array, causing downstream C consumers to re-copy the buffer.

## Fix
Added `_fast_column_stack` in `numpy/_core/src/multiarray/multiarraymodule.c`, called inside `np.column_stack` after `@array_function_dispatch`:
* **Fast-path:** Triggers on non-empty tuples/lists of exact 1-D `ndarray`s with matching shape, identical `PyArray_Descr*`, native byte order, and no object references (`!PyDataType_REFCHK`).
* **Memory layout:** Allocates a C-contiguous `(nrows, ncols)` array and uses single-pass 2-column interleaving for contiguous 4B/8B types, with typed register-move loops for general N-column and strided 1-D views.
* **Fallback:** Returns `NotImplemented` for empty inputs, >1-D arrays, subclasses, mixed dtypes, or non-native byte order, delegating to the existing Python path.

## Benchmark
Isolated `np.column_stack((x, y))` (`float64`, `t.best`):

| Size (N) | main (us) | PR (us) | Speedup |
|---------:|----------:|--------:|--------:|
|        1 |     1.273 |   0.251 |   5.07x |
|       10 |     1.296 |   0.257 |   5.04x |
|      100 |     1.402 |   0.341 |   4.11x |
|    1,000 |     1.891 |   0.739 |   2.56x |
|    5,000 |     3.508 |   2.390 |   1.47x |
|   20,000 |     9.499 |   8.090 |   1.17x |
|  100,000 |   229.050 | 210.652 |   1.09x |

Dtypes & fallback checks (`N = 1,000`):

| Case                 | main (us) | PR (us) | Speedup |
|:---------------------|----------:|--------:|--------:|
| 3-col float64 (N=10) |     1.575 |   0.269 |   5.86x |
| 2-col int32 [4B]     |     1.836 |   0.591 |   3.11x |
| 2-col sliced [::2]   |     1.947 |   1.100 |   1.77x |
| mixed dtype fallback |     1.915 |   1.937 |   0.99x |

Downstream ecosystem (`SciPy` & `scikit-learn`):

| Workload                                   | main (us) | PR (us) | Change |
|:-------------------------------------------|----------:|--------:|-------:|
| scipy.spatial.cKDTree.query (N=10)         |     9.627 |   8.473 | -12.0% |
| scipy.interpolate.RegularGridInterp (N=50) |    16.722 |  15.583 |  -6.8% |
| sklearn.metrics.paired_distances (N=50)    |    67.976 |  63.651 |  -6.4% |
