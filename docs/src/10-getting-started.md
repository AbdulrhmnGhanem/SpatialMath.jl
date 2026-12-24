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

```julia
using SpatialMath

R = Rx(SO3, 0.3)                          # rotate by 0.3 rad about x
T = Rx(SE3, 0.3)                          # the same rotation as a pose
P = Trans(SE3, 1, 2, 3)                   # a pure translation
Q = from_rpy(SO3, 10, 20, 30; unit = :deg)
E = one(SE3)                              # the identity
```

You can also wrap a matrix that you already have. It is checked, so a matrix that isn't a rotation throws a `DomainError`:

```julia
SO3([0 -1 0; 1 0 0; 0 0 1])
SO3([1 2 3; 4 5 6; 7 8 9])                # throws a DomainError
```

Pass `check = false` to skip the test when you know that the matrix is valid. `isvalid_pose(SO3, A)` runs the test on its own.

## Composing and transforming

`*` composes poses and transforms points, and `inv` gives the inverse:

```julia
T = Trans(SE3, 1, 2, 3) * Rz(SE3, 90; unit = :deg)
T * [1, 0, 0]                             # ≈ [1, 3, 3]
inv(T) * T ≈ one(SE3)                     # true
```

Use `≈` rather than `==` to compare the results of calculations, because rounding makes exact equality unlikely.

## Getting values out

```julia
matrix(T)                                 # 4×4 matrix
rotation(T)                               # 3×3 rotation matrix
translation(T)                            # 3-vector
rpy(T; unit = :deg)                       # roll, pitch, yaw
euler(T)                                  # ZYZ Euler angles
angvec(T)                                 # rotation angle and axis
```

The matrices and vectors are static arrays. They work like ordinary arrays, except that you can't change their elements.

## Many poses

One object holds one value. For a sequence, use a vector and broadcasting:

```julia
Ts = Rz.(SE3, range(0, π, 5))             # five poses
Ts .* Ref([1, 0, 0])                      # one point, transformed by each pose
inv.(Ts)
prod(Ts)                                  # compose them all
```

`Ref` stops broadcasting from running over the elements of the point.

`interp` gives the poses between two others:

```julia
interp.(Ts[1], Ts[end], range(0, 1, 10))
```

## Working with plain matrices

The submodules hold functions on ordinary matrices and vectors, named as in the original toolboxes. Load the ones that you need:

```julia
using SpatialMath.Transforms3D: rpy2tr, trlog

A = rpy2tr(0.1, 0.2, 0.3)                 # 4×4 matrix
trlog(A)
```

## Where to go next

- [Conventions](@ref conventions) explains units, angle orders and the layout of twists.
- If you know the original toolboxes, see [Migrating from Python](@ref migrating_python) or [Migrating from MATLAB](@ref migrating_matlab).
- The [reference](@ref reference) lists every function.
