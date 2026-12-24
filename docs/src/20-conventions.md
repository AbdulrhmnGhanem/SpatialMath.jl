# [Conventions](@id conventions)

These are the conventions of the original toolboxes unless the text says otherwise.

## Active transforms

A pose is the matrix that you multiply a column vector by. `T * p` moves the point `p`, with both the old and the new coordinates in the same frame.

You can also read `T` as the pose of a frame B relative to a frame A. Then `T * p` takes the coordinates of a point in B and returns the coordinates of that point in A. If `T_AB` and `T_BC` are such poses, `T_AB * T_BC` is the pose of C relative to A.

In a product, each new factor on the right is a motion relative to the current frame, and each new factor on the left is a motion relative to the fixed frame.

When a matrix holds several points, each column is one point.

## Angles and units

Angles are in radians. Functions that take or return angles have a keyword `unit`, which is `:rad` (the default) or `:deg`:

```julia
Rx(SO3, 30; unit = :deg)
rpy(R; unit = :deg)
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

Quaternions have the scalar part first, `[s, x, y, z]`, and use the Hamilton product. A unit quaternion `q` and its negative `-q` stand for the same rotation.

## Twists

The translational part of a twist comes first, `[v; ω]`:

| Type | Elements |
| --- | --- |
| `Twist2` | `[vx, vy, ω]` |
| `Twist3` | `[vx, vy, vz, ωx, ωy, ωz]` |

The same order applies to `skewa`, `vexa`, the adjoint matrices `Ad` and `ad`, and the differential motion of `delta`. Many books and libraries put `ω` first, so check this when you exchange data with other software.

`delta(T0, T1)` is expressed in the frame of `T0`. It approximates the motion from `T0` to `T1` when the two are close together.

## One object, one value

An object such as an `SE3` holds exactly one value and can't be changed. This is the main difference from the original toolboxes, where an object can hold a list. In Julia a sequence is a `Vector{SE3{Float64}}`, and a dot applies a function to each element:

```julia
Ts = Rx.(SE3, [0.1, 0.2, 0.3])            # vector of three poses
translation.(Ts)                          # vector of three translations
T .* Ts                                   # one pose times each of three
Ts .* Ts                                  # element by element
Ts .* Ref(p)                              # each pose applied to the point p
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
