# [Conventions](@id conventions)

These are the conventions of the original toolboxes unless the text says otherwise.

## Active transforms

A pose is the matrix that you multiply a column vector by. `T * p` moves the point `p`, with both the old and the new coordinates in the same frame.

You can also read `T` as the pose of a frame B relative to a frame A. Then `T * p` takes the coordinates of a point in B and returns the coordinates of that point in A. If `T_AB` and `T_BC` are such poses, `T_AB * T_BC` is the pose of C relative to A.

In a product, each new factor on the right is a motion relative to the current frame, and each new factor on the left is a motion relative to the fixed frame.

When a matrix holds several points, each column is one point.

## Angles and units

Angles are in radians. Functions that take or return angles have a keyword `unit`, which is `:rad` (the default) or `:deg`:

```jldoctest conventions
julia> using SpatialMath

julia> R = Rx(SO3, 90; unit = :deg)
SO3{Float64}:
 1.0  0.0   0.0
 0.0  0.0  -1.0
 0.0  1.0   0.0

julia> rpy(R; unit = :deg)
3-element StaticArraysCore.SVector{3, Float64} with indices SOneTo(3):
 90.0
  0.0
  0.0
```

Rotations are positive counterclockwise when you look along the axis towards the origin (the right-hand rule).

## Roll, pitch and yaw

Angles are always given and returned in the order roll, pitch, yaw. The keyword `order` says which axes they belong to:

| `order` | Rotation matrix | Typical use | Name in the original toolboxes |
| --- | --- | --- | --- |
| `:zyx` (default) | `Rz(yaw) * Ry(pitch) * Rx(roll)` | Vehicle with x forward | `vehicle` |
| `:xyz` | `Rx(yaw) * Ry(pitch) * Rz(roll)` | Robot gripper with z forward | `arm` |
| `:yxz` | `Ry(yaw) * Rx(pitch) * Rz(roll)` | Camera with z forward | `camera` |

At a pitch of ±90° roll and yaw aren't unique, which is known as gimbal lock. The result then has a roll of zero.

## Euler angles

Euler angles are ZYZ: `from_euler(SO3, ϕ, θ, ψ)` is `Rz(ϕ) * Ry(θ) * Rz(ψ)`.

## Quaternions

Quaternions have the scalar part first, `[s, x, y, z]`, and use the Hamilton product. A unit quaternion `q` and its negative `-q` stand for the same rotation. They are `≈` but not `==`:

```jldoctest conventions
julia> q = Rx(UnitQuaternion, 0.3);

julia> q ≈ -q, q == -q
(true, false)
```

[`angdist`](@ref) with its default metric gives the angle `θ` between two orientations or poses, but `θ / 2` between two unit quaternions, as in the Python toolbox. `metric = 4` gives `θ` for all of them:

```jldoctest conventions
julia> X, Y = Rx(SO3, 0.5), one(SO3);

julia> round(angdist(X, Y); digits = 6)
0.5

julia> round(angdist(UnitQuaternion(X), UnitQuaternion(Y)); digits = 6)
0.25

julia> round(angdist(UnitQuaternion(X), UnitQuaternion(Y); metric = 4); digits = 6)
0.5
```

## Twists

The translational part of a twist comes first, `[v; ω]`:

| Type | Elements |
| --- | --- |
| `Twist2` | `[vx, vy, ω]` |
| `Twist3` | `[vx, vy, vz, ωx, ωy, ωz]` |

The same order applies to `skewa`, `vexa`, the adjoint matrices `Ad` and `ad`, and the differential motion of `delta`. Many books and libraries put `ω` first, so check this when you exchange data with other software.

`Ad(T)` maps a twist from frame B to frame A, where `T` is the pose of B relative to A. [`jacob`](@ref) does the same for a velocity whose reference point stays the same, so it only turns the axes.

`delta(T0, T1)` is expressed in the frame of `T0`. It approximates the motion from `T0` to `T1` when the two are close together.

## Lines in 3D

A [`Line3`](@ref) has the direction `w` and the moment `v = w × p`, where `p` is any point on the line. Many texts use `p × w`, which has the opposite sign, and so does the moment in a twist. For this reason `Ad(T)` doesn't move a line. Use `T * L`.

`from_points(Line3, p, q)` has the direction `p - q`, from `q` to `p`.

## One object, one value

An object such as an `SE3` holds exactly one value and can't be changed. This is the main difference from the original toolboxes, where an object can hold a list. In Julia a sequence is a `Vector{SE3{Float64}}`, and a dot applies a function to each element:

```jldoctest conventions
julia> Ts = Tx.(SE3, [1, 2, 3]);                 # vector of three poses

julia> translation.(Ts)                          # vector of three translations
3-element Vector{StaticArraysCore.SVector{3, Float64}}:
 [1.0, 0.0, 0.0]
 [2.0, 0.0, 0.0]
 [3.0, 0.0, 0.0]

julia> T = Ty(SE3, 5); p = [0, 0, 1];

julia> translation.(T .* Ts)                     # one pose times each of three
3-element Vector{StaticArraysCore.SVector{3, Float64}}:
 [1.0, 5.0, 0.0]
 [2.0, 5.0, 0.0]
 [3.0, 5.0, 0.0]

julia> translation.(Ts .* Ts)                    # element by element
3-element Vector{StaticArraysCore.SVector{3, Float64}}:
 [2.0, 0.0, 0.0]
 [4.0, 0.0, 0.0]
 [6.0, 0.0, 0.0]

julia> Ts .* Ref(p)                              # each pose applied to the point p
3-element Vector{StaticArraysCore.SVector{3, Float64}}:
 [1.0, 0.0, 1.0]
 [2.0, 0.0, 1.0]
 [3.0, 0.0, 1.0]
```

Broadcasting treats a pose, quaternion or twist as a scalar, so `T` needs no `Ref`. A point is a vector, so it does.

## Tolerances

Tests such as `isR` take a keyword `tol`, in units of the machine epsilon (about `2.2e-16`). The default is 20. Constructors allow a larger error of about `1e-8` in the matrices that you give them.

## Errors

| Exception | Cause |
| --- | --- |
| `DimensionMismatch` | A matrix or vector has the wrong size |
| `DomainError` | A value is invalid, for example a matrix that isn't a rotation |
| `ArgumentError` | An option isn't known |
