# [Migrating from Python](@id migrating_python)

This page is for users of [spatialmath-python](https://github.com/bdaiinstitute/spatialmath-python). The conventions for angles, quaternions and twists are the same. What changes is mostly the way that you call things. Where the results differ, see [Results that differ](@ref python_results).

## The main differences

- **Class methods become functions that take the type first.** `SE3.Rx(θ)` is `Rx(SE3, θ)`.
- **Methods and properties become functions.** `X.inv()` is `inv(X)`, and `X.t` is `translation(X)`.
- **An object holds one value.** `SE3.Rx([0.1, 0.2])` is `Rx.(SE3, [0.1, 0.2])`, which gives a `Vector`. See [Conventions](@ref conventions).
- **Options are symbols.** `unit="deg"` is `unit = :deg`, and `order="xyz"` is `order = :xyz`. `:arm`, `:vehicle` and `:camera` also work, and mean `:xyz`, `:zyx` and `:yxz`.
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
| `SE3.Rt(R, t)` | `SE3(R, t)` |
| `SO2(θ)`, `SE2(x, y, θ)` | `SO2(θ)`, `SE2(x, y, θ)` |
| `SE2.Rot(θ)` | `Rot(SE2, θ)` |
| `SO3.RPY(r, p, y, order="xyz")` | `from_rpy(SO3, r, p, y; order = :xyz)` |
| `SO3.Eul(ϕ, θ, ψ)` | `from_euler(SO3, ϕ, θ, ψ)` |
| `SO3.AngVec(θ, v)`, `SO3.AngleAxis(θ, v)` | `from_angvec(SO3, θ, v)` |
| `SO3.EulerVec(w)` | `from_eulervec(SO3, w)` |
| `SO3.OA(o, a)` | `from_oa(SO3, o, a)` |
| `SO3.TwoVectors(x=v, y=w)` | `from_two_vectors(SO3; x = v, y = w)` |
| `SO3.RotatedVector(v, w)` | `from_two_vectors(SO3, v, w)` |
| `SO3.Exp(w)`, `SE3.Exp(d)` | `exp(SO3, w)`, `exp(SE3, d)` |
| `SE3.RTvec(w, t)` | `from_rtvec(SE3, w, t)` |
| `SE3.Delta(d)` | `from_delta(SE3, d)` |
| `SE3.Rand()`, `SE3.Rand(N=5)` | `rand(SE3)`, `rand(SE3, 5)` |
| `SE2(1, 2, 0.3).SE3(z=4)` | `SE3(SE2(1, 2, 0.3); z = 4)` |

## Using objects

| Python | Julia |
| --- | --- |
| `X.A`, `X.R`, `X.t` | `matrix(X)`, `rotation(X)`, `translation(X)` |
| `X.rpy(unit="deg")` | `rpy(X; unit = :deg)` |
| `X.eul()` | `euler(X)` |
| `X.angvec()` | `angvec(X)` |
| `X.eulervec()` | `eulervec(X)` |
| `X.rtvec()` | `rtvec(X)` |
| `X.n`, `X.o`, `X.a` | `nvec(X)`, `ovec(X)`, `avec(X)` |
| `X.x` | `translation(X)[1]` |
| `X2.theta()`, `X2.xyt()` for an `SE2` | `angle(X2)`, `xyt(X2)` |
| `X * Y`, `X / Y` | `X * Y`, `X / Y` |
| `X @ Y`, `X.norm()` | `normalize(X * Y)`, `normalize(X)` |
| `X * p` | `X * p` |
| `X.inv()` | `inv(X)` |
| `X ** 3` | `X^3` |
| `X == Y` (allows rounding errors) | `X ≈ Y` |
| `X.log()` | `log(X)` |
| `X.log(twist=True)`, `X.twist()` | `vec(Twist3(X))`, `Twist3(X)` |
| `X.interp(Y, s)`, `X.interp1(s)` | `interp(X, Y, s)`, `interp(X, s)` |
| `X.Ad()` | `Ad(X)` |
| `X.jacob()` | `jacob(X)` |
| `X.delta(Y)` | `delta(X, Y)` |
| `X.angdist(Y)` | `angdist(X, Y)` |
| `X.yaw_SE2()` | `yaw_SE2(X)` |
| `SE3.isvalid(A)` | `isvalid_pose(SE3, A)` |
| `X.printline()`, `X.strline()` | `printline(X)`, `strline(X)` |
| `Xs.mean()` | `mean(Xs)`, after `using Statistics` |

`normalize` and `norm` are in `LinearAlgebra`, so load them with `using LinearAlgebra`.

## Quaternions

| Python | Julia |
| --- | --- |
| `Quaternion([s, x, y, z])` | `Quaternion(s, x, y, z)` |
| `UnitQuaternion.Rx(θ)` | `Rx(UnitQuaternion, θ)` |
| `UnitQuaternion(X)` | `UnitQuaternion(X)` |
| `q.SO3()`, `q.SE3()`, `q.R` | `SO3(q)`, `SE3(q)`, `rotation(q)` |
| `Quaternion.Pure(v)` | `Pure(Quaternion, v)` |
| `q.s`, `q.v` | `real(q)`, `vec3(q)` |
| `q.vec`, `q.vec_xyzs` | `vec(q)`, `vec(q; order = :xyzs)` |
| `q.vec3`, `UnitQuaternion.Vec3(v)` | `q2v(vec(q))`, `UnitQuaternion(v2q(v))` |
| `q.conj()`, `q.norm()`, `q.unit()` | `conj(q)`, `norm(q)`, `UnitQuaternion(q)` |
| `q1.inner(q2)` | `dot(q1, q2)` |
| `q.dot(w)`, `q.dotb(w)` | `qdot(q, w)`, `qdotb(q, w)` |
| `q.increment(w)` | `q = increment(q, w)` |

`q2v` and `v2q` are in `SpatialMath.Quaternions`.

## Twists

| Python | Julia |
| --- | --- |
| `Twist3(X)`, `Twist3(v, w)` | `Twist3(X)`, `Twist3(v, w)` |
| `Twist3.UnitRevolute(a, p)` | `unit_revolute(Twist3, a, p)` |
| `Twist3.UnitPrismatic(a)` | `unit_prismatic(Twist3, a)` |
| `S.S`, `S.v`, `S.w` | `vec(S)`, `linear(S)`, `angular(S)` |
| `S.exp()`, `S.exp(30, "deg")` | `exp(S)`, `exp(S, 30; unit = :deg)` |
| `S.unit()` | `normalize(S)` |
| `S.theta`, `S.pitch`, `S.pole`, `S.line()` | `theta(S)`, `pitch(S)`, `pole(S)`, `line(S)` |
| `S.isprismatic`, `S.isrevolute`, `S.isunit` | `isprismatic(S)`, `isrevolute(S)`, `isunittwist(S)` |
| `S.ad()`, `S.Ad()`, `S.skewa()` | `ad(S)`, `Ad(S)`, `matrix(S)` |
| `S.printline()` | `printline(S)` |

## Lines and planes

| Python | Julia |
| --- | --- |
| `Line3.Join(p1, p2)` | `from_points(Line3, p1, p2)` |
| `Line3.PointDir(p, w)` | `from_point_direction(Line3, p, w)` |
| `Line3.TwoPlanes(π1, π2)`, `Line3.IntersectingPlanes(π1, π2)` | `from_planes(Line3, π1, π2)` |
| `L1 == L2`, <code>L1 &#124; L2</code>, `L1 ^ L2` | `issameline(L1, L2)`, `isparallel(L1, L2)`, `intersects(L1, L2)` |
| `L1.intersects(L2)` (the point) | `intersection(L1, L2)` |
| `L.point(s)`, `L.contains(p)` | `point(L, s)`, `contains(L, p)` |
| `L1.distance(L2)`, `L1.commonperp(L2)` | `distance(L1, L2)`, `commonperp(L1, L2)` |
| `L.closest_to_point(p)`, `L1.closest_to_line(L2)` | `closest_to_point(L, p)`, `closest_to_line(L1, L2)` |
| `L.intersect_plane(π1)` | `intersect_plane(L, π1)` |
| `Plane3([a, b, c, d])` | `Plane3(a, b, c, d)` |
| `Plane3.PointNormal(p, n)` | `from_point_normal(Plane3, p, n)` |
| `Plane3.ThreePoints(...)` | `from_points(Plane3, p1, p2, p3)` |
| `Plane3.LinePoint(L, p)`, `Plane3.TwoLines(L1, L2)` | `from_line_point(Plane3, L, p)`, `from_lines(Plane3, L1, L2)` |

`Line2`, `Polygon2` and `Ellipse` are in `SpatialMath.Geometry2D`, with `join_points(p1, p2)` for `Line2.Join`, `general_line(m, c)` for `Line2.General`, `distance(l, p)` for the distance of a line from a point or a line, `from_points(Ellipse, P)`, `from_perimeter(Ellipse, P)` and `from_polynomial(Ellipse, e)` for `Ellipse.FromPoints`, `FromPerimeter` and `Polynomial`, and `transform(polygon, X)` for `polygon.transformed(X)`.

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
| `len(Xs)`, `Xs[0]` | `length(Xs)`, `Xs[1]` |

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

`angdiff` is called `angle_diff`, `iszero` is called `isnearzero`, `UnitQuaternion.qvmul` is `vvmul` in `SpatialMath.Quaternions`, and `wrap_0_2pi`, `wrap_mpi_pi` and `wrap_0_pi` keep their names. Elementary functions that Julia has already, such as `norm` and `cross`, are in `LinearAlgebra`.

## [Results that differ](@id python_results)

These differences are deliberate:

| Topic | Python | Julia |
| --- | --- | --- |
| Equality | `==` has a tolerance for poses and quaternions, and is true for `q == -q` | `==` is exact, so `q == -q` is false. `≈` has a tolerance, and `q ≈ -q` is true |
| Equality of lines | `L1 == L2` tests for the same line | `==` compares the coordinates. Use `issameline` |
| `interp` outside 0 to 1 | `X.interp(Y, s)` limits `s` to the range | A `DomainError`. Use `clamp(s, 0, 1)` |
| `interp` with a count | `X.interp(Y, 10)` gives 10 poses | `interp.(X, Y, range(0, 1, 10))` |
| `interp` of unit quaternions | `shortest=False` by default | `shortest = true` by default, as for poses |
| `yaw_SE2` with order `xyz` | Heading is the yaw angle | Heading is minus the yaw angle, because yaw turns the y-axis towards the z-axis |
| `X * S` for a twist `S` | An error; only `S * X` works | A pose. The twist stands for `exp(S)` on either side |
| Sign of a unit quaternion | The scalar part is never negative, so `-q` gives `q` | Constructors make the scalar part non-negative, but `-q` and `q1 * q2` can have a negative one. `q2v(vec(q))` always gives the vector part for the non-negative one |
| Exponential of a pure quaternion | A `UnitQuaternion` | Always a `Quaternion`. Use `UnitQuaternion(exp(q))` |
| `Twist3(A)` for a 4×4 matrix | Takes SE(3) and se(3) matrices | Takes an se(3) matrix only. Use `Twist3(SE3(A))` |
| `increment` | Changes the object | Returns a new one |
| `numjac` | Forward differences, step `1e-8` | Central differences, which are more accurate. The step depends on `x` unless you give `dx` |
| Velocity of a spline | `v` in the world frame with `ω` in the body frame | Both in the body frame, or in the world frame with `frame = :world` |
| `angdist` of `UnitQuaternion` | Half the angle, `θ / 2` | The angle `θ`, as for `SO3` and `SE3`. Use `metric = 3` for `θ / 2` |
| Angle of `rand(SO2)` and `rand(SE2)` | From 0 to 2π | From -π to π |
| `X + Y`, `X * 2` | A plain matrix | An error. Use `matrix(X) + matrix(Y)` |
| `X * p` for one point | A matrix with one column | A vector |
| `conjugation` of an `SE3` | Takes a 4×4 matrix | Takes a 3×3 matrix and uses the rotation only |

`angdist` of `SO3` and `SE3`, and `tr2jac`, are the same as in Python.

These are errors in the Python toolbox (checked with version 1.1.19) that the Julia package doesn't have, so the results are different:

| Function | In Python |
| --- | --- |
| `X * L` for a line | Uses the adjoint of the inverse pose, so the result isn't the moved line unless `X` is a pure translation. Often it stops with "invalid Plucker coordinates" |
| `L1.side(L2)` | Stops with an `IndexError` |
| `L1 * L2` | Depends on the lengths of the direction vectors, so it isn't always zero for lines that meet |
| `log`, `eulervec`, `angvec`, `Twist3(X)` | Lose accuracy within about `1e-5` of a rotation by π, and can be completely wrong closer to it. An angle of `1e-8` or less becomes zero |
| `q ** -1` | Is the conjugate, which is the inverse only for a unit quaternion |
| `SE2.Rand(...)` | Mixes up the ranges of `x`, `y` and the angle |
| `S.isrevolute` | Is false for a rotation about an axis that isn't through the origin |
| `S.isunit` | Tests the length of all six elements instead of that of `w` |
| `ICP2d` | Applies each correction on the wrong side, so it doesn't converge in general. It also prints each iteration |
| `Polygon2.contains(p, radius=r)` | A positive radius shrinks the polygon if its vertices are anticlockwise |

## What has no counterpart

- The functions in `base.argcheck`, such as `getvector` and `isscalar`. Julia's types and multiple dispatch do this work.
- The list methods of the classes, such as `append` and `pop`. Use a `Vector`.
- Names that are deprecated in Python.
- The functions that draw with Matplotlib, such as `trplot` and `tranimate`. There are [recipes for Plots.jl](@ref "Plot recipes") instead.
