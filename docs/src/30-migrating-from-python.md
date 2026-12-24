# [Migrating from Python](@id migrating_python)

This page is for users of [spatialmath-python](https://github.com/bdaiinstitute/spatialmath-python). The conventions for angles, quaternions and twists are the same. What changes is mostly the way that you call things.

## The main differences

- **Class methods become functions that take the type first.** `SE3.Rx(θ)` is `Rx(SE3, θ)`.
- **Methods and properties become functions.** `X.inv()` is `inv(X)`, and `X.t` is `translation(X)`.
- **An object holds one value.** `SE3.Rx([0.1, 0.2])` is `Rx.(SE3, [0.1, 0.2])`, which gives a `Vector`. See [Conventions](@ref conventions).
- **Options are symbols.** `unit="deg"` is `unit = :deg`, and `order="xyz"` is `order = :xyz`. The names `arm`, `vehicle` and `camera` are `:xyz`, `:zyx` and `:yxz`.
- **Objects can't be changed.** Make a new pose instead of assigning to `X.t`.
- **Indices start at 1.**

## Making objects

| Python | Julia |
| --- | --- |
| `SE3()` | `one(SE3)` |
| `SE3(A)`, `SE3(A, check=False)` | `SE3(A)`, `SE3(A; check = false)` |
| `SO3.Rx(θ)`, `SO3.Ry(θ)`, `SO3.Rz(θ)` | `Rx(SO3, θ)`, `Ry(SO3, θ)`, `Rz(SO3, θ)` |
| `SE3.Tx(x)`, `SE3.Ty(y)`, `SE3.Tz(z)` | `Tx(SE3, x)`, `Ty(SE3, y)`, `Tz(SE3, z)` |
| `SE3.Trans(x, y, z)` | `Trans(SE3, x, y, z)` |
| `SE2.Rot(θ)` | `Rot(SE2, θ)` |
| `SO3.RPY(r, p, y, order="xyz")` | `from_rpy(SO3, r, p, y; order = :xyz)` |
| `SO3.Eul(ϕ, θ, ψ)` | `from_euler(SO3, ϕ, θ, ψ)` |
| `SO3.AngVec(θ, v)` | `from_angvec(SO3, θ, v)` |
| `SO3.EulerVec(w)` | `from_eulervec(SO3, w)` |
| `SO3.OA(o, a)` | `from_oa(SO3, o, a)` |
| `SO3.TwoVectors(...)` | `from_two_vectors(SO3, ...)` |
| `SE3.Delta(d)` | `from_delta(SE3, d)` |
| `SE3.Rand()` | `rand(SE3)` |

## Using objects

| Python | Julia |
| --- | --- |
| `X.A`, `X.R`, `X.t` | `matrix(X)`, `rotation(X)`, `translation(X)` |
| `X.rpy(unit="deg")` | `rpy(X; unit = :deg)` |
| `X.eul()` | `euler(X)` |
| `X.angvec()` | `angvec(X)` |
| `X.eulervec()` | `eulervec(X)` |
| `X * Y` | `X * Y` |
| `X * p` | `X * p` |
| `X.inv()` | `inv(X)` |
| `X ** 3` | `X^3` |
| `X == Y` (allows rounding errors) | `X ≈ Y` |
| `X.log()` | `log(X)` |
| `S.exp()` | `exp(S)` |
| `X.interp(Y, s)` | `interp(X, Y, s)` |
| `X.Ad()`, `S.ad()` | `Ad(X)`, `ad(S)` |
| `X.jacob()` | `jacob(X)` |
| `X.delta(Y)` | `delta(X, Y)` |
| `X.angdist(Y)` | `angdist(X, Y)` |
| `q.vec3` | `vec3(q)` |

Note the difference for `==`. In Python it compares poses with a tolerance. In Julia `==` is exact, and `≈` (`isapprox`) has a tolerance.

## Sequences

| Python | Julia |
| --- | --- |
| `Xs = SE3.Rx([0.1, 0.2])` | `Xs = Rx.(SE3, [0.1, 0.2])` |
| `Xs.inv()` | `inv.(Xs)` |
| `Xs * Y` | `Xs .* Y` |
| `Xs * p` | `Xs .* Ref(p)` |
| `Xs.prod()` | `prod(Xs)` |
| `X.interp(Y, 10)` | `interp.(X, Y, range(0, 1, 10))` |
| `Xs.append(Y)` | `push!(Xs, Y)` |

`Xs * p` returns a matrix with one column for each pose in Python. The Julia version returns a vector of points, and `stack(Xs .* Ref(p))` makes the matrix.

## Functions on plain matrices

Functions in `spatialmath.base` keep their names. They are spread over submodules, so you load each one from the submodule that has it:

| Python module | Julia submodule |
| --- | --- |
| `base.transformsNd` | `SpatialMath.TransformsND` |
| `base.transforms2d` | `SpatialMath.Transforms2D` |
| `base.transforms3d` | `SpatialMath.Transforms3D` |
| `base.quaternions` | `SpatialMath.Quaternions` |
| `base.vectors` | `SpatialMath.Vectors` and `SpatialMath.Angle` |
| `base.numeric` | `SpatialMath.Numeric` |

```python
from spatialmath.base import rpy2tr, tr2rpy
T = rpy2tr(10, 20, 30, unit="deg")
tr2rpy(T, unit="deg")
```

```julia
using SpatialMath.Transforms3D: rpy2tr, tr2rpy
T = rpy2tr(10, 20, 30; unit = :deg)
tr2rpy(T; unit = :deg)
```

## What has no counterpart

- The functions in `base.argcheck`, such as `getvector` and `isscalar`. Julia's types and multiple dispatch do this work.
- The list methods of the classes, such as `append` and `pop`. Use a `Vector`.
- Names that are deprecated in Python.
