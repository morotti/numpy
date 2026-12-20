python ..\benchmark\bench_extreme.py   

=== Extreme Shapes Benchmark: [numpy-orig] (NumPy 2.7.0.dev0) ===

1. Ultra-Wide Tuples (K arrays x N=100 float64)
  K arrays | col_stack (µs) |  vstack (µs)
--------------------------------------------
         2 |          1.409 |        1.499
        10 |          3.954 |        3.572
        32 |         10.748 |        9.223
        64 |         22.271 |       17.132
       128 |         48.440 |       33.286
       500 |        155.010 |      128.455
     2,000 |       1013.226 |      690.288

2. Ultra-Wide Tuples (K arrays x N=2,000 float64)
  K arrays | col_stack (µs) |  vstack (µs)
--------------------------------------------
         2 |          2.425 |        2.142
        16 |         21.181 |        9.262
        64 |        185.067 |       67.131
       256 |       1550.516 |      545.456
     1,000 |       5494.789 |     2212.527

3. Ultra-Long 1-D Arrays (2 arrays x N float64)
  Size (N) | col_stack (ms) |  vstack (ms)
--------------------------------------------
   500,000 |          1.156 |        0.896
 1,000,000 |          2.447 |        1.711
 2,000,000 |          5.174 |        3.651
 5,000,000 |         12.456 |        9.046
   


python ..\benchmark\bench_extreme.py   

=== Extreme Shapes Benchmark: [numpy] (NumPy 2.7.0.dev0) ===

1. Ultra-Wide Tuples (K arrays x N=100 float64)
  K arrays | col_stack (µs) |  vstack (µs)
--------------------------------------------
         2 |          0.346 |        0.367
        10 |          0.723 |        0.479
        32 |          1.732 |        0.873
        64 |          3.577 |        1.248
       128 |         11.821 |        2.004
       500 |         20.964 |        7.567
     2,000 |        500.496 |      217.878

2. Ultra-Wide Tuples (K arrays x N=2,000 float64)
  K arrays | col_stack (µs) |  vstack (µs)
--------------------------------------------
         2 |          1.230 |        0.923
        16 |         14.422 |        4.487
        64 |        103.787 |       17.416
       256 |       1429.521 |      508.707
     1,000 |       5124.589 |     1882.174

3. Ultra-Long 1-D Arrays (2 arrays x N float64)
  Size (N) | col_stack (ms) |  vstack (ms)
--------------------------------------------
   500,000 |          1.033 |        0.894
 1,000,000 |          1.986 |        1.752
 2,000,000 |          4.203 |        3.353
 5,000,000 |         10.066 |        9.187