# [Migrating from MATLAB](@id migrating_matlab)

This page is for users of the [Spatial Math Toolbox for MATLAB](https://github.com/petercorke/spatialmath-matlab). The conventions for angles, quaternions and twists are the same. Where the results differ, see [Results that differ](@ref matlab_results).

## The main differences

- **Static methods become functions that take the type first.** `SE3.Rx(θ)` is `Rx(SE3, θ)`.
- **Methods become functions.** `X.inv` is `inv(X)`. The names that start with `to` lose that prefix, so `X.torpy` is `rpy(X)`. The functions that build an object from angles or vectors start with `from_`.
- **Options are keywords.** `'deg'` is `unit = :deg`, and `'xyz'` is `order = :xyz`. `:arm`, `:vehicle` and `:camera` also work, and mean `:xyz`, `:zyx` and `:yxz`.
- **Arrays of objects are ordinary vectors.** Use a dot to apply a function to each element. See [Conventions](@ref conventions).
- **Vectors have one dimension.** There is no difference between a row and a column vector, and `[1, 2, 3]` works everywhere.
- **Twists have a type for each dimension.** `Twist` is `Twist2` or `Twist3`.

## Making objects

| MATLAB | Julia |
| --- | --- |
| `SE3()` | `one(SE3)` |
| `SE3(A)` | `SE3(A)` |
| `SO3.Rx(30, 'deg')` | `Rx(SO3, 30; unit = :deg)` |
| `SE3(x, y, z)` | `Trans(SE3, x, y, z)` or `SE3(x, y, z)` |
| `SE3(R, t)` | `SE3(R, t)` |
| `SO2(30, 'deg')`, `SE2(x, y, theta)` | `SO2(30; unit = :deg)`, `SE2(x, y, θ)` |
| `SO3.rpy(r, p, y, 'xyz')` | `from_rpy(SO3, r, p, y; order = :xyz)` |
| `SO3.eul(phi, theta, psi)` | `from_euler(SO3, ϕ, θ, ψ)` |
| `SO3.angvec(theta, v)` | `from_angvec(SO3, θ, v)` |
| `SO3.oa(o, a)` | `from_oa(SO3, o, a)` |
| `SE3.delta(d)` | `from_delta(SE3, d)` |
| `SE3.rand` | `rand(SE3)` |
| `SE3.exp(d)` | `exp(SE3, d)` |
| `Twist('R', a, p)`, `Twist('T', a)` | `unit_revolute(Twist3, a, p)`, `unit_prismatic(Twist3, a)` |
| `Plucker(p1, p2)` | `from_points(Line3, p1, p2)` |
| `Plucker.pointdir(p, w)` | `from_point_direction(Line3, p, w)` |
| `UnitQuaternion.omega(w)` | `from_eulervec(UnitQuaternion, w)` |

## Using objects

| MATLAB | Julia |
| --- | --- |
| `X.T`, `X.R`, `X.t` | `matrix(X)`, `rotation(X)`, `translation(X)` |
| `X.torpy('deg')` | `rpy(X; unit = :deg)` |
| `X.toeul` | `euler(X)` |
| `X.toangvec` | `angvec(X)` |
| `X * Y`, `X * p` | `X * Y`, `X * p` |
| `X.inv` | `inv(X)` |
| `X ./ Y` | `normalize(X / Y)` |
| `X.norm` | `normalize(X)` |
| `X^3` | `X^3` |
| `X.log` | `log(X)` |
| `X.Twist` | `Twist3(X)` |
| `S.exp` | `exp(S)` |
| `X.interp(Y, s)` | `interp(X, Y, s)` |
| `X.ctraj(Y, 50)` | `ctraj(X, Y, 50)` |
| `X.Ad`, `S.ad` | `Ad(X)`, `ad(S)` |
| `X.todelta(Y)`, `X.increment(d)` | `delta(X, Y)`, `increment(X, d)` |
| `X.velxform`, `X.velxform('samebody')` | `velxform(X)`, `velxform(X; samebody = true)` |
| `X.angdist(Y)` | `angdist(X, Y)`, with another default, see below |
| `q.double`, `q.unit`, `q.inner(q2)` | `vec(q)`, `UnitQuaternion(q)`, `dot(q, q2)` |
| `S.S`, `S.unit`, `S.line`, `S.pole` | `vec(S)`, `normalize(S)`, `line(S)`, `pole(S)` |
| `L1.intersects(L2)`, `L.closest(p)` | `intersection(L1, L2)`, `closest_to_point(L, p)` |

`normalize` and `dot` are in `LinearAlgebra`, so load them with `using LinearAlgebra`.

## Arrays of poses

| MATLAB | Julia |
| --- | --- |
| `Xs(i) = SE3.Rx(w(i))` in a loop | `Xs = Rx.(SE3, w)` |
| `Xs * Y` | `Xs .* Y` |
| `Xs.prod` | `prod(Xs)` |
| `X.interp(Y, 10)` | `interp.(X, Y, range(0, 1, 10))` |

## Functions on plain matrices

Most of the classic functions keep their names. Load each one from the submodule that has it:

| Functions | Julia submodule |
| --- | --- |
| `rotx`, `trotx`, `transl`, `rpy2r`, `tr2rpy`, `eul2tr`, `angvec2r`, `trexp`, `trlog`, `trinterp`, `trnorm`, `tr2delta`, `tr2jac`, `trchain`, `trscale` | `SpatialMath.Transforms3D` |
| `rot2`, `trot2`, `transl2`, `trexp2`, `trinterp2`, `trchain2` | `SpatialMath.Transforms2D` |
| `r2t`, `t2r`, `rt2tr`, `tr2rt`, `skew`, `vex`, `skewa`, `vexa`, `e2h`, `h2e`, `homtrans` | `SpatialMath.TransformsND` |

```matlab
T = rpy2tr(10, 20, 30, 'deg');
tr2rpy(T, 'deg')
```

```jldoctest
julia> using SpatialMath.Transforms3D: rpy2tr, tr2rpy

julia> T = rpy2tr(10, 20, 30; unit = :deg)
4×4 StaticArraysCore.SMatrix{4, 4, Float64, 16} with indices SOneTo(4)×SOneTo(4):
  0.813798  -0.44097   0.378522   0.0
  0.469846   0.882564  0.0180283  0.0
 -0.34202    0.163176  0.925417   0.0
  0.0        0.0       0.0        1.0

julia> round.(tr2rpy(T; unit = :deg); digits = 6)
3-element StaticArraysCore.SVector{3, Float64} with indices SOneTo(3):
 10.0
 20.0
 30.0
```

`trchain` and `trchain2` take pairs instead of a string, for example `trchain(:Rx => 0.3, :Tz => 1)`.

Some names follow the Python toolbox instead:

| MATLAB | Julia |
| --- | --- |
| `ishomog`, `ishomog2` | `ishom`, `ishom2` |
| `unit` | `unitvec`, in `SpatialMath.Vectors` |
| `angdiff` | `angle_diff`, in `SpatialMath.Angle` |
| `Plucker` | `Line3` |

## [Results that differ](@id matlab_results)

These differences are deliberate, and most follow the Python toolbox:

| Topic | MATLAB | Julia |
| --- | --- | --- |
| Equality | `==` has a tolerance, and is true for `q == -q` | `==` is exact, so `q == -q` is false. `≈` has a tolerance, and `q ≈ -q` is true |
| Equality of lines | `L1 == L2` tests for the same line | `==` compares the coordinates. Use `issameline` |
| `interp` of rotations | Can take the long way around | The shorter way, unless `shortest = false` |
| `interp` outside 0 to 1 | An error | A `DomainError` |
| `angdist` of `SO3` | The norm of `I - R1 * R2'`, or with method 2 the angle `θ` | The angle `θ` |
| `angdist` of `UnitQuaternion` | `1 - abs(q1 ⋅ q2)`, or with method 2 `θ / 2` | The angle `θ`. Use `metric = 0` for the MATLAB default, and `metric = 3` for `θ / 2` |
| `tr2jac(T)` | Maps from A to B, where `T` is the pose of B relative to A | Maps from B to A, so it is the transpose. With `samebody = true` it is the same as in MATLAB |
| `pitch` of a twist | `w ⋅ v` | `w ⋅ v / w ⋅ w`, which is the translation per radian for any length of `w` |

These are errors in the MATLAB toolbox that the Julia package doesn't have, so the results are different:

| Function | In MATLAB |
| --- | --- |
| `X * L` for a `Plucker` line | Isn't the moved line if the pose both rotates and translates |
| `S.line` | Is wrong for a twist with a pitch that isn't zero |
| `S.pole` | Is wrong unless `w` has unit length |
| `S * F` for a `SpatialForce` | Uses the transpose of the adjoint rather than its inverse transpose |
| `S.unit` for a translation in 2D | Is an error |
| `trexp2(S, theta)` for so(2) | Returns the identity if `theta` is negative |
| `L1.distance(L2)` | Is wrong for skew lines, unless they are at right angles and their directions have unit length |
| `L1.commonperp(L2)` | Is wrong for skew lines, unless they are at right angles |
| `L1.intersects(L2)`, `L1 ^ L2`, `L1 * L2` | Depend on the lengths of the direction vectors, so lines that meet can be missed |
