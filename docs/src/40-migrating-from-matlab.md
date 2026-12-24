# [Migrating from MATLAB](@id migrating_matlab)

This page is for users of the [Spatial Math Toolbox for MATLAB](https://github.com/petercorke/spatialmath-matlab). The conventions for angles, quaternions and twists are the same.

## The main differences

- **Static methods become functions that take the type first.** `SE3.Rx(θ)` is `Rx(SE3, θ)`.
- **Methods become functions.** `X.inv` is `inv(X)`. The names that start with `to` lose that prefix, so `X.torpy` is `rpy(X)`. The functions that build an object from angles or vectors start with `from_`.
- **Options are keywords.** `'deg'` is `unit = :deg`, and `'xyz'` is `order = :xyz`. The names `'arm'`, `'vehicle'` and `'camera'` are `:xyz`, `:zyx` and `:yxz`.
- **Arrays of objects are ordinary vectors.** Use a dot to apply a function to each element. See [Conventions](@ref conventions).
- **Vectors have one dimension.** There is no difference between a row and a column vector, and `[1, 2, 3]` works everywhere.
- **Twists have a type for each dimension.** `Twist` is `Twist2` or `Twist3`.

## Making objects

| MATLAB | Julia |
| --- | --- |
| `SE3()` | `one(SE3)` |
| `SE3(A)` | `SE3(A)` |
| `SO3.Rx(30, 'deg')` | `Rx(SO3, 30; unit = :deg)` |
| `SE3(x, y, z)` | `Trans(SE3, x, y, z)` |
| `SO3.rpy(r, p, y, 'xyz')` | `from_rpy(SO3, r, p, y; order = :xyz)` |
| `SO3.eul(phi, theta, psi)` | `from_euler(SO3, ϕ, θ, ψ)` |
| `SO3.angvec(theta, v)` | `from_angvec(SO3, θ, v)` |
| `SO3.oa(o, a)` | `from_oa(SO3, o, a)` |
| `SE3.delta(d)` | `from_delta(SE3, d)` |
| `SE3.rand` | `rand(SE3)` |

## Using objects

| MATLAB | Julia |
| --- | --- |
| `X.T`, `X.R`, `X.t` | `matrix(X)`, `rotation(X)`, `translation(X)` |
| `X.torpy('deg')` | `rpy(X; unit = :deg)` |
| `X.toeul` | `euler(X)` |
| `X.toangvec` | `angvec(X)` |
| `X * Y`, `X * p` | `X * Y`, `X * p` |
| `X.inv` | `inv(X)` |
| `X^3` | `X^3` |
| `X.log` | `log(X)` |
| `S.exp` | `exp(S)` |
| `X.interp(Y, s)` | `interp(X, Y, s)` |
| `X.Ad`, `S.ad` | `Ad(X)`, `ad(S)` |
| `X.todelta(Y)` | `delta(X, Y)` |
| `X.angdist(Y)` | `angdist(X, Y)` |

## Arrays of poses

| MATLAB | Julia |
| --- | --- |
| `Xs(i) = SE3.Rx(q(i))` in a loop | `Xs = Rx.(SE3, q)` |
| `Xs * Y` | `Xs .* Y` |
| `Xs.prod` | `prod(Xs)` |
| `X.interp(Y, 10)` | `interp.(X, Y, range(0, 1, 10))` |

## Functions on plain matrices

Most of the classic functions keep their names. Load each one from the submodule that has it:

| Functions | Julia submodule |
| --- | --- |
| `rotx`, `trotx`, `transl`, `rpy2r`, `tr2rpy`, `eul2tr`, `angvec2r`, `trexp`, `trlog`, `trinterp`, `trnorm`, `tr2delta`, `tr2jac` | `SpatialMath.Transforms3D` |
| `rot2`, `trot2`, `transl2`, `trexp2`, `trinterp2` | `SpatialMath.Transforms2D` |
| `r2t`, `t2r`, `rt2tr`, `tr2rt`, `skew`, `vex`, `skewa`, `vexa`, `e2h`, `h2e`, `homtrans` | `SpatialMath.TransformsND` |

```matlab
T = rpy2tr(10, 20, 30, 'deg');
tr2rpy(T, 'deg')
```

```julia
using SpatialMath.Transforms3D: rpy2tr, tr2rpy
T = rpy2tr(10, 20, 30; unit = :deg)
tr2rpy(T; unit = :deg)
```

Some names follow the Python toolbox instead:

| MATLAB | Julia |
| --- | --- |
| `ishomog`, `ishomog2` | `ishom`, `ishom2` |
| `unit` | `unitvec` |
| `Plucker` | `Line3` |
