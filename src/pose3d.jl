# 3D orientation and pose, `SO3` and `SE3`: part of module SpatialMath.

using .Transforms3D: transl

# Build an object of type P, which may or may not specify the element type, from a valid
# rotation matrix. For SE3 the translation is zero.
_fromrot(::Type{P}, R) where {P<:SO3} = P(SO3(R, unchecked))
_fromrot(::Type{P}, R) where {P<:SE3} = P(SE3(r2t(R), unchecked))
_fromhom(::Type{P}, A) where {P<:SE3} = P(SE3(A, unchecked))

"""
    SE3(x, y, z)
    SE3(t)

Pose with zero rotation and the given translation. Same as [`Trans`](@ref).
"""
SE3(x::Real, y::Real, z::Real) = Trans(SE3, x, y, z)
SE3(t::Union{AbstractVector{<:Real},NTuple{3,Real}}) = Trans(SE3, t)

"""
    SE3(R, t; check = true)
    SE3(R::SO3; t = (0, 0, 0))

Pose with the rotation `R`, an `SO3` or a 3×3 rotation matrix, and the translation `t`.
"""
SE3(R::AbstractMatrix{<:Real}, t; check::Bool = true) = SE3(SO3(R; check), t)
SE3(R::SO3, t) = SE3(rt2tr(R.A, t), unchecked)
SE3(R::SO3; t = SA[0, 0, 0]) = SE3(R, t)

"""
    SO3(X::SE3)

Orientation of the pose `X`.
"""
SO3(X::SE3) = SO3(rotation(X), unchecked)

"""
    Tx(SE3, x)

Pose that is a translation by `x` along the x-axis.
"""
Tx(::Type{P}, x::Real) where {P<:SE3} = _fromhom(P, transl(x, 0, 0))

"""
    Ty(SE3, y)

Pose that is a translation by `y` along the y-axis.
"""
Ty(::Type{P}, y::Real) where {P<:SE3} = _fromhom(P, transl(0, y, 0))

"""
    Tz(SE3, z)

Pose that is a translation by `z` along the z-axis.
"""
Tz(::Type{P}, z::Real) where {P<:SE3} = _fromhom(P, transl(0, 0, z))

"""
    Trans(SE3, x, y, z)
    Trans(SE3, t)

Pose that is a pure translation.
"""
Trans(::Type{P}, x::Real, y::Real, z::Real) where {P<:SE3} = _fromhom(P, transl(x, y, z))
Trans(::Type{P}, t) where {P<:SE3} = _fromhom(P, transl(TransformsND._svec(Val(3), t)))

for (f, rot, axis) in ((:Rx, :rotx, "x"), (:Ry, :roty, "y"), (:Rz, :rotz, "z"))
  @eval begin
    @doc """
        $($f)(SO3, θ; unit = :rad)
        $($f)(SE3, θ; unit = :rad, t = (0, 0, 0))

    Rotation by `θ` about the $($axis)-axis. For a pose, `t` is the translation.
    """ $f(::Type{P}, θ::Real; unit::Symbol = :rad) where {P<:SO3} =
      _fromrot(P, Transforms3D.$rot(θ; unit))
    $f(::Type{P}, θ::Real; unit::Symbol = :rad, t = SA[0, 0, 0]) where {P<:SE3} =
      _fromhom(P, rt2tr(Transforms3D.$rot(θ; unit), t))
  end
end

using .Transforms3D: rpy2r, eul2r, oa2r

"""
    from_rpy(SO3, roll, pitch, yaw; unit = :rad, order = :zyx)
    from_rpy(SE3, rpy; unit = :rad, order = :zyx)

Orientation or pose from roll-pitch-yaw angles, given separately or as one vector:

- `:zyx`: `Rz(yaw) * Ry(pitch) * Rx(roll)`
- `:xyz`: `Rx(yaw) * Ry(pitch) * Rz(roll)`
- `:yxz`: `Ry(yaw) * Rx(pitch) * Rz(roll)`

Inverse of [`rpy`](@ref).
"""
from_rpy(::Type{P}, angles...; kwargs...) where {P<:Union{SO3,SE3}} =
  _fromrot(P, rpy2r(angles...; kwargs...))

"""
    from_euler(SO3, φ, θ, ψ; unit = :rad)
    from_euler(SE3, eul; unit = :rad)

Orientation or pose from ZYZ Euler angles, `Rz(φ) * Ry(θ) * Rz(ψ)`, given separately or as
one vector. Inverse of [`euler`](@ref).
"""
from_euler(::Type{P}, angles...; kwargs...) where {P<:Union{SO3,SE3}} =
  _fromrot(P, eul2r(angles...; kwargs...))

"""
    from_oa(SO3, o, a)

Orientation or pose whose z-axis is along the approach vector `a` and whose y-axis is as
close as possible to the orientation vector `o`.
"""
from_oa(::Type{P}, o, a) where {P<:Union{SO3,SE3}} = _fromrot(P, oa2r(o, a))

using .Vectors: orthogonalize, unitvec

"""
    from_two_vectors(SO3; x, y, z)

Orientation or pose for which two of the axes are given, in terms of the reference frame.
Give exactly two of the keywords, each as a vector or as the name of a reference axis such
as `:x` or `"-y"`.

The two vectors needn't be orthogonal: the first in the order `x`, `y`, `z` is kept, and
the other is adjusted within the plane of both.
"""
function from_two_vectors(
  ::Type{P};
  x = nothing,
  y = nothing,
  z = nothing,
) where {P<:Union{SO3,SE3}}
  count(!isnothing, (x, y, z)) == 2 ||
    throw(ArgumentError("give exactly two of the keywords x, y and z"))
  if z === nothing
    xv = _axisvec(x)
    yv = orthogonalize(_axisvec(y), xv)
    zv = cross(xv, yv)
  elseif x === nothing
    yv = _axisvec(y)
    zv = orthogonalize(_axisvec(z), yv)
    xv = cross(yv, zv)
  else
    xv = _axisvec(x)
    zv = orthogonalize(_axisvec(z), xv)
    yv = cross(zv, xv)
  end
  return _fromrot(P, hcat(xv, yv, zv))
end

_axisvec(v) = unitvec(TransformsND._svec(Val(3), v))
function _axisvec(name::Union{Symbol,AbstractString})
  s = String(name)
  axis = lstrip(s, ('+', '-'))
  k = findfirst(==(axis), ("x", "y", "z"))
  (k === nothing || length(s) > 2) && throw(ArgumentError("unknown axis: $s"))
  l = startswith(s, '-') ? -1 : 1
  return SVector(ntuple(i -> i == k ? l : 0, Val(3)))
end

"""
    from_two_vectors(SO3, v1, v2)

Smallest rotation that takes the direction of `v1` to the direction of `v2`. If they are
opposite the axis isn't unique, and one that is orthogonal to `v1` is chosen.
"""
function from_two_vectors(::Type{P}, v1, v2) where {P<:Union{SO3,SE3}}
  a = unitvec(TransformsND._svec(Val(3), v1))
  b = unitvec(TransformsND._svec(Val(3), v2))
  dot(a, b) ≥ 0 && return _fromrot(P, _acuterotation(a, b))
  # Turn by π about the rotation axis first, which takes a to -a. An acute angle is left.
  v = cross(a, b)
  if norm(v) < 20 * eps(typeof(norm(v)))
    k = argmin(abs.(a))
    v = cross(a, SVector(ntuple(i -> i == k ? one(eltype(a)) : zero(eltype(a)), Val(3))))
  end
  u = v / norm(v)
  # Rounding in the cross product matters when v is short, so make u orthogonal to a again.
  u = unitvec(u - dot(u, a) * a)
  return _fromrot(P, _acuterotation(-a, b) * (2 * u * u' - I))
end

"Rotation between the unit vectors `a` and `b`, for an angle of at most π/2."
function _acuterotation(a, b)
  V = skew(cross(a, b))
  return I + V + V * V / (1 + dot(a, b))
end

"""
    SE3(X::SE2; z = 0)

Pose in 3D of a pose in the xy-plane, at the height `z`.
"""
SE3(X::SE2; z::Real = 0) = lift3(X; z)
# Any other arguments that `SO3` and `SE3` take, now with an element type.
SE3{T}(args...; kwargs...) where {T<:Real} = SE3{T}(SE3(args...; kwargs...))
SO3{T}(args...; kwargs...) where {T<:Real} = SO3{T}(SO3(args...; kwargs...))

export nvec, ovec, avec

"""
    nvec(X)

Direction of the x-axis of a 3D orientation or pose: the first column of its rotation.
"""
nvec(X::Union{SO3,SE3}) = rotation(X)[:, 1]

"""
    ovec(X)

Direction of the y-axis of a 3D orientation or pose: the second column of its rotation.
"""
ovec(X::Union{SO3,SE3}) = rotation(X)[:, 2]

"""
    avec(X)

Direction of the z-axis of a 3D orientation or pose: the third column of its rotation.
"""
avec(X::Union{SO3,SE3}) = rotation(X)[:, 3]

using .Transforms3D: tr2rpy, tr2eul

"""
    rpy(X; unit = :rad, order = :zyx)

Roll-pitch-yaw angles `[roll, pitch, yaw]` of a 3D orientation or pose, with pitch in
[-π/2, π/2]. At a pitch of ±π/2 (gimbal lock) roll is zero. See [`from_rpy`](@ref) for
`order`.
"""
rpy(X::Union{SO3,SE3}; unit::Symbol = :rad, order::Symbol = :zyx) = tr2rpy(X.A; unit, order)

"""
    euler(X; unit = :rad, flip = false)

ZYZ Euler angles `[φ, θ, ψ]` of a 3D orientation or pose, with `θ ≥ 0`, or `θ ≤ 0` if `flip`
is set. When `θ` is 0 or π the angles aren't unique, and `φ` is zero.
"""
euler(X::Union{SO3,SE3}; unit::Symbol = :rad, flip::Bool = false) =
  tr2eul(X.A; unit, flip)

export yaw_SE2

"""
    yaw_SE2(X; order = :zyx)

Projection of a pose to the plane that yaw turns it in, using the roll-pitch-yaw angles for
`order`. The first coordinate of the result is along the forward (roll) axis and the second
along the pitch axis:

| `order` | Coordinates | Heading |
| --- | --- | --- |
| `:zyx` | x, y | yaw about z |
| `:xyz` | z, y | minus yaw about x |
| `:yxz` | z, x | yaw about y |

The sign for `:xyz` is needed because yaw turns the y-axis towards the z-axis.
spatialmath-python returns the opposite heading in this case.
"""
function yaw_SE2(X::SE3; order::Symbol = :zyx)
  axes = Transforms3D._rpyorder(order)
  x, y, z = translation(X)
  yaw = rpy(X; order)[3]
  s, c = sincos(yaw)
  axes === :zyx && return SE2(SA[c -s x; s c y; zero(x) zero(x) one(x)], unchecked)
  axes === :xyz && return SE2(SA[c s z; -s c y; zero(x) zero(x) one(x)], unchecked)
  return SE2(SA[c -s z; s c x; zero(x) zero(x) one(x)], unchecked)
end

using .Quaternions: qrand

# `rand(SE3)`, `rand(rng, SE3{Float32})`, `rand(SE3, 10)` and so on all lead to the methods
# with keywords below, by way of the sampler that Random makes for a type.
_floattype(::Type) = Float64
_floattype(::Type{<:AbstractPose{3,T}}) where {T<:AbstractFloat} = T

for P in (:SO3, :SE3)
  @eval begin
    Random.rand(rng::AbstractRNG, ::Random.SamplerType{Q}) where {Q<:$P} = rand(rng, Q)
    Random.rand(::Type{Q}; kwargs...) where {Q<:$P} =
      rand(Random.default_rng(), Q; kwargs...)
    # makes an array with a concrete element type
    Random.rand(rng::AbstractRNG, ::Type{$P}, dims::Dims) = rand(rng, $P{Float64}, dims)
  end
end

"""
    rand([rng], SO3; theta_range = nothing, unit = :rad)

Random orientation, uniformly distributed over all rotations. With
`theta_range = (min, max)` it is uniform over the rotations with an angle in that range,
which must be within [0, π].
"""
function Random.rand(
  rng::AbstractRNG,
  ::Type{P};
  theta_range = nothing,
  unit::Symbol = :rad,
) where {P<:SO3}
  return _fromrot(P, Quaternions.q2r(qrand(rng, _floattype(P); theta_range, unit)))
end

"""
    rand([rng], SE3; xrange = (-1, 1), yrange = (-1, 1), zrange = (-1, 1),
         theta_range = nothing, unit = :rad)

Random pose. The translation is uniformly distributed over the box with the given ranges,
and the rotation is as for `rand(SO3)`.
"""
function Random.rand(
  rng::AbstractRNG,
  ::Type{P};
  xrange = (-1, 1),
  yrange = (-1, 1),
  zrange = (-1, 1),
  theta_range = nothing,
  unit::Symbol = :rad,
) where {P<:SE3}
  T = _floattype(P)
  t = SVector(_uniform(rng, T, xrange), _uniform(rng, T, yrange), _uniform(rng, T, zrange))
  return P(SE3(rand(rng, SO3{T}; theta_range, unit), t))
end

function _uniform(rng, ::Type{T}, (lo, hi)) where {T}
  a, b = T(lo), T(hi)
  return a + (b - a) * rand(rng, T)
end

using .Transforms3D: angvec2r, tr2angvec, rodrigues, trlog

"""
    from_angvec(SO3, θ, v; unit = :rad)

Orientation or pose for a rotation by `θ` about the axis `v`, which needn't be a unit
vector. A zero axis is allowed only if `θ` is zero. Inverse of [`angvec`](@ref).
"""
from_angvec(::Type{P}, θ::Real, v; unit::Symbol = :rad) where {P<:Union{SO3,SE3}} =
  _fromrot(P, angvec2r(θ, v; unit))

"""
    angvec(X; unit = :rad) -> (θ, v)

Rotation angle in [0, π] and unit axis of a 3D orientation or pose. The axis is zero if
there is no rotation.
"""
angvec(X::Union{SO3,SE3}; unit::Symbol = :rad) = tr2angvec(X.A; unit)

"""
    from_eulervec(SO3, w)

Orientation or pose from an Euler vector, the rotation axis times the angle in radians.
Inverse of [`eulervec`](@ref).
"""
from_eulervec(::Type{P}, w) where {P<:Union{SO3,SE3}} = _fromrot(P, rodrigues(w))

"""
    eulervec(X)

Euler vector of a 3D orientation or pose: the rotation axis times the angle in radians.
"""
eulervec(X::Union{SO3,SE3}) = trlog(rotation(X); twist = true, check = false)

using .Transforms3D: trexp

"""
    exp(SO3, S; check = true)
    exp(SE3, S; check = true)

Exponential map to an orientation or a pose. `S` is an element of the Lie algebra, as a
skew-symmetric 3×3 or an augmented skew-symmetric 4×4 matrix, or the vector that defines it:
the 3-vector `ω` or the twist `[v; ω]`. `check` tests that a matrix has the right form.
Inverse of [`log`](@ref log(::SE3)).
"""
Base.exp(::Type{P}, S; check::Bool = true) where {P<:SO3} =
  _fromrot(P, trexp(_algebra(S, 3); check))
Base.exp(::Type{P}, S; check::Bool = true) where {P<:SE3} =
  _fromhom(P, trexp(_algebra(S, 4); check))

"Check that `S` is an `n`×`n` matrix, or the vector form of one."
function _algebra(S::AbstractMatrix, n)
  size(S) == (n, n) || throw(DimensionMismatch("expected a $n×$n matrix, got $(size(S))"))
  return S
end
function _algebra(S, n)
  k = n == 3 ? 3 : 6
  length(S) == k ||
    throw(DimensionMismatch("expected a vector of length $k, got $(length(S))"))
  return S
end

"""
    log(X::SO3)
    log(X::SE3)

Matrix logarithm of an orientation or a pose: a skew-symmetric 3×3 or an augmented
skew-symmetric 4×4 matrix. See [`eulervec`](@ref) and [`Twist3`](@ref) for the vector forms.
"""
Base.log(X::Union{SO3,SE3}) = trlog(X.A; check = false)

export from_rtvec, rtvec

"""
    from_rtvec(SE3, rvec, tvec)

Pose from a rotation vector (Euler vector) and a translation vector, as used by OpenCV.
Inverse of [`rtvec`](@ref).
"""
from_rtvec(::Type{P}, rvec, tvec) where {P<:SE3} = _fromhom(P, rt2tr(rodrigues(rvec), tvec))

"""
    rtvec(X) -> (rvec, tvec)

Rotation vector (Euler vector) and translation vector of a pose, as used by OpenCV.
"""
rtvec(X::SE3) = (eulervec(X), translation(X))

using .Transforms3D: trnorm

"""
    normalize(X)

Remove the effect of accumulated rounding errors, so that the rotation of the orientation
or pose `X` is orthogonal again. The direction of its z-axis is kept. For a normalised
product or quotient, use `normalize(X * Y)` or `normalize(X / Y)`.
"""
LinearAlgebra.normalize(X::P) where {P<:Union{SO3,SE3}} = P(trnorm(X.A), unchecked)

using .Transforms3D: delta2tr, tr2delta

export increment

"""
    from_delta(SE3, d)

Pose for the differential motion `d = [v; ω]`, which should be small. The result is
normalised. Inverse of [`delta`](@ref) to first order.
"""
from_delta(::Type{P}, d) where {P<:SE3} = _fromhom(P, trnorm(delta2tr(d)))

"""
    delta(X, Y)
    delta(X)

Differential motion `[v; ω]` from the pose `X` to `Y`, in the frame of `X`, or from the
identity to `X`. It is an approximation that is valid when the two are close together.
"""
delta(X::SE3) = tr2delta(X.A)
delta(X::SE3, Y::SE3) = tr2delta(X.A, Y.A)

"""
    increment(X, d)

Pose `X` moved by the small differential motion `d = [v; ω]`, which is in the frame of `X`.
The result is normalised, and `X` isn't changed.
"""
increment(X::SE3, d) = normalize(X * from_delta(SE3, d))

using .Transforms3D: tr2adjoint, tr2jac

export velxform

"""
    Ad(X)

Adjoint matrix of an orientation or a pose `X`. For an `SE3` it is 6×6 and maps a twist
`[v; ω]` from the frame B to A, where `X` is the pose of B relative to A. For an `SO3` it is
the rotation matrix.
"""
Ad(X::Union{SO3,SE3}) = tr2adjoint(X.A)

"""
    ad(X)

Logarithm of the adjoint matrix of an orientation or a pose, so that `exp(ad(X)) ≈ Ad(X)`.
It is the adjoint `ad` of the twist of `X`.
"""
ad(X::SO3) = log(X)
function ad(X::SE3)
  ξ = trlog(X.A; twist = true, check = false)
  V, W = skew(ξ[SA[1, 2, 3]]), skew(ξ[SA[4, 5, 6]])
  return vcat(hcat(W, V), hcat(zero(W), W))
end

"""
    jacob(X)

6×6 matrix `[R 0; 0 R]` that maps a spatial velocity `[v; ω]` from the frame B to A, where
the pose `X` is that of B relative to A. Only the directions of the axes change, not the
point that `v` refers to. See [`velxform`](@ref).
"""
jacob(X::SE3) = tr2jac(X.A)

"""
    velxform(X; samebody = false)

6×6 matrix that maps a spatial velocity `[v; ω]` from the frame B to A, where the pose `X`
is that of B relative to A. If `samebody` is set both frames are attached to the same moving
body, so the velocity of its origin differs, and the matrix is `Ad(X)`. Otherwise it is
`jacob(X)`.
"""
velxform(X::SE3; samebody::Bool = false) = samebody ? Ad(X) : jacob(X)

using .Transforms3D: trinterp

for P in (:SO3, :SE3)
  @eval begin
    interp(X::$P, Y::$P, s::Real; shortest::Bool = true) =
      $P(trinterp(X.A, Y.A, s; shortest), unchecked)
    interp(X::$P, s::Real; shortest::Bool = true) =
      $P(trinterp(nothing, X.A, s; shortest), unchecked)
  end
end

@doc """
    interp(X, Y, s; shortest = true)
    interp(X, s; shortest = true)

Interpolate between the orientations or poses `X` and `Y`, or the identity and `X`, for `s`
from 0 to 1. The rotation is about a fixed axis, the shorter way around if `shortest` is
set, and the translation is linear. `interp.(X, Y, range(0, 1, n))` gives `n` steps.
""" interp(::SE3, ::SE3, ::Real)

export ctraj

"""
    ctraj(X, Y, n)
    ctraj(X, Y, s)

Cartesian trajectory from the pose `X` to `Y`, as a vector of poses. The first form has `n`
points at equal time steps, and its speed has a trapezoidal profile: it rises, is constant
and falls for a third of the time each. In the second form `s` is a vector with the
fraction of the path, from 0 to 1, at each point.
"""
function ctraj(X::SE3, Y::SE3, n::Integer)
  n ≥ 2 || throw(ArgumentError("a trajectory needs at least 2 points, got $n"))
  T = promote_type(eltype(X), eltype(Y))
  return ctraj(X, Y, [_trapezoidal(T(i) / (n - 1)) for i in 0:(n-1)])
end
ctraj(X::SE3, Y::SE3, s::AbstractVector{<:Real}) = interp.(X, Y, s)

"Distance travelled at time `τ` from 0 to 1, with a trapezoidal speed profile."
function _trapezoidal(τ::Real)
  3τ ≤ 1 && return 9 * τ^2 / 4
  3τ ≥ 2 && return 1 - 9 * (1 - τ)^2 / 4
  return (6τ - 1) / 4
end

using .Quaternions: r2q

"""
    angdist(X, Y; metric = 6)

Distance between the rotations of two orientations or two poses. Translation is ignored. In
terms of the angle `θ` of the rotation from `X` to `Y`, which is in [0, π], and the unit
quaternions `p` and `q`:

| `metric` | Distance | Value |
| --- | --- | --- |
| 0 | `1 - abs(p ⋅ q)` | `1 - cos(θ / 2)` |
| 1, 2 | `acos(abs(p ⋅ q))` | `θ / 2` |
| 3 | `2 * atan(norm(p - q) / norm(p + q))` | `θ / 2` |
| 4 | `acos(2 * (p ⋅ q)^2 - 1)` | `θ` |
| 5 | Frobenius norm of `I - Rx * Ry'` | `2 * sqrt(2) * sin(θ / 2)` |
| 6 | Norm of the logarithm of `Rx * Ry'` | `θ` |

Metrics 1, 2 and 3 are the same, as are 4 and 6. All of them are accurate for small angles.
"""
angdist(X::SO3, Y::SO3; metric::Integer = 6) = _angdist(X.A, Y.A, metric)
angdist(X::SE3, Y::SE3; metric::Integer = 6) = _angdist(rotation(X), rotation(Y), metric)

function _angdist(A, B, metric)
  metric in 0:6 || throw(ArgumentError("metric must be from 0 to 6, got $metric"))
  metric == 5 && return TransformsND._length(A - B)
  metric == 6 && return TransformsND._length(trlog(A * B'; twist = true, check = false))
  p, q = r2q(A), r2q(B)
  metric == 0 && return Quaternions._chorddist(p, q)
  θ = Quaternions.qangle(p, q)
  return metric == 4 ? θ : θ / 2
end

using .Transforms3D: tr2str

export strline, printline

"""
    strline(X; orient = "rpy/zyx", label = "", fmt = "%.3g", degsym = true, unit = :deg)

Compact single-line string for an orientation or pose, such as
`"t = 1, 2, 3; rpy/zyx = 10°, 20°, 30°"`. For the options in 3D see
[`tr2str`](@ref SpatialMath.Transforms3D.tr2str).
"""
strline(X::Union{SO3,SE3}; kwargs...) = tr2str(X.A; kwargs...)

"""
    printline([io = stdout], X; kwargs...)

Print an orientation or pose on a single line. The options are those of [`strline`](@ref).
"""
printline(io::IO, X::Union{SO3,SE3}; kwargs...) = println(io, strline(X; kwargs...))
printline(X::Union{SO3,SE3}; kwargs...) = printline(stdout, X; kwargs...)

using Statistics: Statistics

"""
    mean(Xs; tol = 20)

Mean of an array of 3D orientations or poses. The mean rotation minimises the sum of the
squared angles to all others, and is found by iteration to a tolerance of `tol` eps. It is
only well defined if the rotations aren't spread too widely. The translation is the ordinary
mean. Load `mean` with `using Statistics`.
"""
function Statistics.mean(Xs::AbstractArray{<:SO3}; tol::Real = 20)
  isempty(Xs) && throw(ArgumentError("mean of an empty array of rotations"))
  M = first(Xs)
  T = eltype(M)
  previous = convert(T, Inf)
  # Convergence is quick. Rounding can stop it just short of the tolerance. The derivatives
  # of dual numbers converge later than the values, so use all iterations for them.
  for _ in 1:100
    w = _meaneulervec(M, Xs)
    step = TransformsND._length(w)
    M = normalize(M * exp(SO3, w))
    converged = step < tol * eps(T) || (step < 1e-6 && step ≥ previous)
    T <: AbstractFloat && converged && break
    previous = step
  end
  return M
end
"Mean Euler vector of the rotations `Xs` relative to `M`."
_meaneulervec(M, Xs) = sum(X -> eulervec(M \ X), Xs) / length(Xs)

function Statistics.mean(Xs::AbstractArray{<:SE3}; tol::Real = 20)
  isempty(Xs) && throw(ArgumentError("mean of an empty array of poses"))
  return SE3(Statistics.mean(map(SO3, Xs); tol), sum(translation, Xs) / length(Xs))
end
