# [Getting started](@id getting_started)

## Installation

SpatialMath.jl needs Julia 1.10 or later. It isn't in the General registry yet, so install it from its URL:

```julia
using Pkg
Pkg.add(url = "https://github.com/AbdulrhmnGhanem/SpatialMath.jl")
```

## Making a pose

There are four types for orientation and pose:

| | 2D | 3D |
| --- | --- | --- |
| Orientation | `SO2` | `SO3` |
| Pose (orientation and position) | `SE2` | `SE3` |

Functions that build an object take the type you want as their first argument:

```jldoctest start
julia> using SpatialMath

julia> R = Rx(SO3, 0.3)                          # rotate by 0.3 rad about x
SO3{Float64}:
 1.0  0.0                   0.0
 0.0  0.955336489125606    -0.29552020666133955
 0.0  0.29552020666133955   0.955336489125606

julia> T = Rx(SE3, 0.3)                          # the same rotation as a pose
SE3{Float64}:
 1.0  0.0                   0.0                  0.0
 0.0  0.955336489125606    -0.29552020666133955  0.0
 0.0  0.29552020666133955   0.955336489125606    0.0
 0.0  0.0                   0.0                  1.0

julia> P = Trans(SE3, 1, 2, 3)                   # a pure translation
SE3{Float64}:
 1.0  0.0  0.0  1.0
 0.0  1.0  0.0  2.0
 0.0  0.0  1.0  3.0
 0.0  0.0  0.0  1.0

julia> Q = from_rpy(SO3, 10, 20, 30; unit = :deg);       # from roll, pitch and yaw

julia> E = one(SE3)                              # the identity
SE3{Float64}:
 1.0  0.0  0.0  0.0
 0.0  1.0  0.0  0.0
 0.0  0.0  1.0  0.0
 0.0  0.0  0.0  1.0
```

You can also wrap a matrix that you already have. It is checked, so a matrix that isn't a rotation throws a `DomainError`:

```jldoctest start
julia> SO3([0 -1 0; 1 0 0; 0 0 1])
SO3{Float64}:
 0.0  -1.0  0.0
 1.0   0.0  0.0
 0.0   0.0  1.0

julia> SO3([1 2 3; 4 5 6; 7 8 9])
ERROR: DomainError with [1 2 3; 4 5 6; 7 8 9]:
not a valid SO3 matrix
Stacktrace:
[...]
```

Pass `check = false` to skip the test when you know that the matrix is valid. `isvalid_pose(SO3, A)` runs the test on its own.

## Composing and transforming

`*` composes poses and transforms points, and `inv` gives the inverse:

```jldoctest start
julia> T = Trans(SE3, 1, 2, 3) * Rz(SE3, 90; unit = :deg)
SE3{Float64}:
 0.0  -1.0  0.0  1.0
 1.0   0.0  0.0  2.0
 0.0   0.0  1.0  3.0
 0.0   0.0  0.0  1.0

julia> T * [1, 0, 0]
3-element StaticArraysCore.SVector{3, Float64} with indices SOneTo(3):
 1.0
 3.0
 3.0

julia> inv(T) * T ≈ one(SE3)
true
```

Use `≈` rather than `==` to compare the results of calculations, because rounding makes exact equality unlikely.

## Getting values out

```jldoctest start
julia> matrix(T)                                 # 4×4 matrix
4×4 StaticArraysCore.SMatrix{4, 4, Float64, 16} with indices SOneTo(4)×SOneTo(4):
 0.0  -1.0  0.0  1.0
 1.0   0.0  0.0  2.0
 0.0   0.0  1.0  3.0
 0.0   0.0  0.0  1.0

julia> rotation(T)                               # 3×3 rotation matrix
3×3 StaticArraysCore.SMatrix{3, 3, Float64, 9} with indices SOneTo(3)×SOneTo(3):
 0.0  -1.0  0.0
 1.0   0.0  0.0
 0.0   0.0  1.0

julia> translation(T)                            # 3-vector
3-element StaticArraysCore.SVector{3, Float64} with indices SOneTo(3):
 1.0
 2.0
 3.0

julia> rpy(T; unit = :deg)                       # roll, pitch, yaw
3-element StaticArraysCore.SVector{3, Float64} with indices SOneTo(3):
  0.0
  0.0
 90.0

julia> euler(T; unit = :deg)                     # ZYZ Euler angles
3-element StaticArraysCore.SVector{3, Float64} with indices SOneTo(3):
  0.0
  0.0
 90.0

julia> angvec(T; unit = :deg)                    # rotation angle and axis
(90.0, [0.0, 0.0, 1.0])

julia> printline(T)                              # all on one line
t = 1, 2, 3; rpy/zyx = 0°, 0°, 90°
```

The matrices and vectors are static arrays. They work like ordinary arrays, except that you can't change their elements.

## Many poses

One object holds one value. For a sequence, use a vector and broadcasting:

```jldoctest start
julia> Ts = Tx.(SE3, 1:4);                       # four poses

julia> Ts .* Ref([1, 0, 0])                      # one point, transformed by each pose
4-element Vector{StaticArraysCore.SVector{3, Float64}}:
 [2.0, 0.0, 0.0]
 [3.0, 0.0, 0.0]
 [4.0, 0.0, 0.0]
 [5.0, 0.0, 0.0]

julia> translation(prod(Ts))                     # compose them all
3-element StaticArraysCore.SVector{3, Float64} with indices SOneTo(3):
 10.0
  0.0
  0.0

julia> inv.(Ts) .* Ts == fill(one(SE3), 4)       # element by element
true
```

`Ref` stops broadcasting from running over the elements of the point.

`interp` gives the poses between two others:

```jldoctest start
julia> translation.(interp.(Ts[1], Ts[end], range(0, 1, 3)))
3-element Vector{StaticArraysCore.SVector{3, Float64}}:
 [1.0, 0.0, 0.0]
 [2.5, 0.0, 0.0]
 [4.0, 0.0, 0.0]
```

The fraction must be from 0 to 1. A value outside that range throws a `DomainError`.

## Quaternions and twists

A `UnitQuaternion` is another form of an orientation, and a twist is another form of a pose. The constructors convert between them:

```jldoctest start
julia> q = UnitQuaternion(T)
UnitQuaternion{Float64}:  0.7071 <<  0.0000,  0.0000,  0.7071 >>

julia> q * [1, 0, 0] ≈ rotation(T) * [1, 0, 0]
true

julia> S = Twist3(T);

julia> exp(S) ≈ T
true
```

A twist also describes the axis that a joint turns about. This one turns about the line through `(1, 0, 0)` along z:

```jldoctest start
julia> J = unit_revolute(Twist3, [0, 0, 1], [1, 0, 0]);

julia> exp(J, 90; unit = :deg)
SE3{Float64}:
 0.0  -1.0  0.0   1.0
 1.0   0.0  0.0  -1.0
 0.0   0.0  1.0   0.0
 0.0   0.0  0.0   1.0
```

## Lines and planes

`Line3` and `Plane3` are the lines and planes in 3D. `*` moves them with a pose:

```jldoctest start
julia> L = from_point_direction(Line3, [1, 2, 0], [0, 0, 1]);

julia> π1 = from_point_normal(Plane3, [0, 0, 5], [0, 0, 1])
Plane3(0.0, 0.0, 1.0, -5.0)

julia> intersect_plane(L, π1).p
3-element StaticArraysCore.SVector{3, Float64} with indices SOneTo(3):
 1.0
 2.0
 5.0

julia> contains(T * L, T * [1, 2, 0])
true
```

The shapes in the plane are in `SpatialMath.Geometry2D`:

```jldoctest start
julia> using SpatialMath.Geometry2D: Polygon2, area, centroid

julia> square = Polygon2([0 1 1 0; 0 0 1 1]);

julia> area(square)
1.0

julia> centroid(SE2(2, 3) * square)
2-element StaticArraysCore.SVector{2, Float64} with indices SOneTo(2):
 2.5
 3.5
```

## Working with plain matrices

The submodules hold functions on ordinary matrices and vectors, named as in the original toolboxes. Load the ones that you need:

```jldoctest start
julia> using SpatialMath.Transforms3D: rpy2tr, trlog

julia> A = rpy2tr(0.1, 0.2, 0.3)                 # 4×4 matrix
4×4 StaticArraysCore.SMatrix{4, 4, Float64, 16} with indices SOneTo(4)×SOneTo(4):
  0.936293  -0.275096    0.218351  0.0
  0.289629   0.956425   -0.036957  0.0
 -0.198669   0.0978434   0.97517   0.0
  0.0        0.0         0.0       1.0

julia> trlog(A)
4×4 StaticArraysCore.SMatrix{4, 4, Float64, 16} with indices SOneTo(4)×SOneTo(4):
  0.0       -0.288749    0.213226   0.0
  0.288749   0.0        -0.0689246  0.0
 -0.213226   0.0689246   0.0        0.0
  0.0        0.0         0.0        0.0
```

## Plotting

The package has recipes for [Plots.jl](https://github.com/JuliaPlots/Plots.jl). They load by themselves when both packages are loaded:

```julia
using Plots, SpatialMath

plot(Trans(SE3, 1, 2, 3) * Rx(SE3, 0.3))
plot(ctraj(one(SE3), Trans(SE3, 1, 2, 3) * Rx(SE3, 2), 20); posestep = 5)
```

The options are listed under [Plot recipes](@ref). Functions such as [`sphere`](@ref), [`circle`](@ref) and [`frame_axes`](@ref) give the points of shapes for use with other plotting packages.

## Where to go next

- [Conventions](@ref conventions) explains units, angle orders and the layout of twists.
- If you know the original toolboxes, see [Migrating from Python](@ref migrating_python) or [Migrating from MATLAB](@ref migrating_matlab).
- The [reference](@ref reference) lists every function.
