# Benchmarks

The two scripts time the same operations on the same inputs, with this package and with
spatialmath-python:

```bash
julia --project=. benchmark/benchmarks.jl
python benchmark/benchmarks.py # needs spatialmath-python
```

Times are nanoseconds per call, averaged over 100 different inputs. The minimum over all
samples is reported, each operation being sampled for half a second. Both scripts also print
the sum of the elements of the first result of each operation as a check. All 13 checks
agreed to the 9 decimals printed.

## Results

| Operation             | SpatialMath.jl           | spatialmath-python  | Julia (ns) | Python (ns) |
| --------------------- | ------------------------ | ------------------- | ---------: | ----------: |
| compose               | `X * Y`                  | `X * Y`             |        5.9 |       3,109 |
| invert                | `inv(X)`                 | `X.inv()`           |        3.0 |       5,787 |
| transform 1 point     | `X * p`                  | `X * p`             |        6.5 |       9,661 |
| transform 1000 points | `X * P`                  | `X * P`             |     11,867 |      14,158 |
| exponential           | `exp(SO3, w)`            | `SO3.Exp(w)`        |       22.4 |      20,639 |
| logarithm             | `Twist3(X)`              | `X.log(twist=True)` |       49.2 |      36,370 |
| from RPY              | `from_rpy(SE3, r, p, y)` | `SE3.RPY(r, p, y)`  |       40.2 |      19,265 |
| to RPY                | `rpy(X)`                 | `X.rpy()`           |       67.0 |       5,508 |
| slerp                 | `interp(q, r, 0.3)`      | `q.interp(r, 0.3)`  |       51.7 |      35,386 |
| interpolate           | `interp(X, Y, 0.3)`      | `X.interp(Y, 0.3)`  |       88.7 |      87,134 |
| adjoint               | `Ad(X)`                  | `X.Ad()`            |       15.1 |       7,788 |
| twist exponential     | `exp(S)`                 | `S.exp()`           |       37.2 |      50,169 |
| B-spline              | `curve(t)`               | `curve(t)`          |      151.6 |      83,050 |

Measured on 2026-12-25, each time being the smaller one of two runs of each script:

- AMD Ryzen 5 5600H (6 cores, 12 threads), 13.5 GiB of memory, Linux 6.6
- Julia 1.12.0
- Python 3.12.8, spatialmath-python 1.1.19, NumPy 2.5.5 and SciPy 1.18.1

**These numbers are only indicative.** The machine was busy with other work, with a load
average of 10 to 14. Some minima differed by more than a third between the two runs.

- Both libraries were called as a user would, with their default checks of the arguments.
  The Python times include creating its objects, which hold lists of values.
- The Julia times are for calls in compiled code. The first call of a function also compiles
  it, which is not included.
- Most of the work on 1000 points at once is done by compiled code in both languages.
