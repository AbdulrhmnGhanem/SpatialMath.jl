# 2D poses: SO2 and SE2. Composition, inverses and points are in pose_common.jl.

export xyt, lift3, strline, printline

using .Transforms2D:
  _fromrad,
  rot2,
  tr2adjoint2,
  tr2jac2,
  tr2str2,
  tr2xyt,
  transl2,
  trexp2,
  trinterp2,
  trlog2,
  trnorm2,
  trot2

@doc """
    SO2(θ; unit = :rad)
    SO2(X::SE2)

Orientation in 2D from an angle, or the rotational part of a pose. A 2×2 rotation matrix is
accepted too, and validated unless `check = false`.
""" SO2(::Real)
(::Type{P})(θ::Real; unit::Symbol = :rad) where {P<:SO2} = P(rot2(θ; unit), unchecked)

@doc """
    SE2(x, y)
    SE2(x, y, θ; unit = :rad)
    SE2(v; unit = :rad)
    SE2(R::SO2, t = (0, 0))

Pose in 2D from a translation, a translation and an angle, a vector or tuple `v` holding
`(x, y)` or `(x, y, θ)`, or an orientation and a translation `t`. A 3×3 homogeneous
transform is accepted too, and validated unless `check = false`.

For a pure rotation use [`Rot`](@ref)`(SE2, θ)`.
""" SE2(::Real, ::Real)
(::Type{P})(x::Real, y::Real) where {P<:SE2} = P(transl2(x, y), unchecked)
(::Type{P})(x::Real, y::Real, θ::Real; unit::Symbol = :rad) where {P<:SE2} =
  P(trot2(θ; unit, t = (x, y)), unchecked)
function (::Type{P})(
  v::Union{AbstractVector{<:Real},Tuple{Vararg{Real}}};
  unit::Symbol = :rad,
) where {P<:SE2}
  length(v) == 2 && return P(v[1], v[2])
  length(v) == 3 && return P(v[1], v[2], v[3]; unit)
  throw(DimensionMismatch("expected (x, y) or (x, y, θ), got $(length(v)) elements"))
end
(::Type{P})(X::SO2, t::Union{AbstractVector{<:Real},Tuple} = (0, 0)) where {P<:SE2} =
  P(rt2tr(X.A, t), unchecked)
(::Type{P})(X::SE2) where {P<:SO2} = P(t2r(X.A), unchecked)

"""
    Rot(SO2, θ; unit = :rad)
    Rot(SE2, θ; unit = :rad)

Rotation by `θ` in the plane.
"""
Rot(::Type{P}, θ::Real; unit::Symbol = :rad) where {P<:SO2} = P(θ; unit)
Rot(::Type{P}, θ::Real; unit::Symbol = :rad) where {P<:SE2} = P(trot2(θ; unit), unchecked)

"""
    Tx(SE2, x)

Translation by `x` along the x-axis.
"""
Tx(::Type{P}, x::Real) where {P<:SE2} = P(x, zero(x))

"""
    Ty(SE2, y)

Translation by `y` along the y-axis.
"""
Ty(::Type{P}, y::Real) where {P<:SE2} = P(zero(y), y)

"""
    Trans(SE2, x, y)
    Trans(SE2, t)

Pure translation in the plane.
"""
Trans(::Type{P}, x::Real, y::Real) where {P<:SE2} = P(x, y)
Trans(::Type{P}, t::Union{AbstractVector{<:Real},Tuple{Vararg{Real}}}) where {P<:SE2} =
  P(transl2(t), unchecked)

"""
    angle(X; unit = :rad)

Rotation angle of an `SO2` or `SE2`, in (-π, π].
"""
Base.angle(X::Union{SO2,SE2}; unit::Symbol = :rad) =
  _fromrad(atan(X.A[2, 1], X.A[1, 1]), unit)

"""
    xyt(X::SE2; unit = :rad)

Configuration vector `[x, y, θ]` of a pose, with `θ` in (-π, π]. `SE2(xyt(X))` recovers `X`.
"""
xyt(X::SE2; unit::Symbol = :rad) = tr2xyt(X.A; unit)

"""
    exp(SO2, S; check = true)
    exp(SE2, S; check = true)

Orientation or pose from an element of the Lie algebra. For `SO2`, `S` is an angle or a 2×2
skew-symmetric matrix. For `SE2` it is a twist vector `[vx, vy, ω]` or a 3×3 augmented
skew-symmetric matrix. `check` tests that a matrix has the right structure.
"""
function Base.exp(::Type{P}, S; check::Bool = true) where {P<:SO2}
  length(S) in (1, 4) || throw(
    DimensionMismatch("so(2) needs a scalar or a 2×2 matrix, got $(length(S)) elements"),
  )
  return P(trexp2(S; check), unchecked)
end
function Base.exp(::Type{P}, S; check::Bool = true) where {P<:SE2}
  length(S) in (3, 9) || throw(
    DimensionMismatch("se(2) needs a 3-vector or a 3×3 matrix, got $(length(S)) elements"),
  )
  return P(trexp2(S; check), unchecked)
end

"""
    log(X::SO2)
    log(X::SE2)

Matrix logarithm: a 2×2 skew-symmetric or a 3×3 augmented skew-symmetric matrix, with the
angle in (-π, π]. Inverse of `exp(SO2, S)` and `exp(SE2, S)`.
"""
Base.log(X::Union{SO2,SE2}) = trlog2(X.A; check = false)

_checks(s) = 0 ≤ s ≤ 1 ? s : throw(DomainError(s, "s must be in the interval [0, 1]"))

for P in (:SO2, :SE2)
  @eval begin
    function interp(X::$P, Y::$P, s::Real; shortest::Bool = true)
      return $P(trinterp2(X.A, Y.A, _checks(s); shortest), unchecked)
    end
    # From the identity both ways are the same, as angles are in (-π, π].
    interp(X::$P, s::Real; shortest::Bool = true) =
      $P(trinterp2(X.A, _checks(s)), unchecked)
  end
end

@doc """
    interp(X, Y, s; shortest = true)
    interp(X, s; shortest = true)

Interpolate from `X` at `s = 0` to `Y` at `s = 1`, or from the identity to `X`. Values of
`s` outside [0, 1] throw a `DomainError`. In 2D the angle and the translation are each interpolated
linearly. With `shortest` the rotation is at most half a turn, otherwise it goes directly
between the two angles in (-π, π].
""" interp(::SE2, ::SE2, ::Real)

"""
    angdist(X, Y)

Angle in [0, π] of the rotation between two orientations or poses in 2D. Translation is
ignored.
"""
angdist(X::SO2, Y::SO2) = abs(angle(X \ Y))
angdist(X::SE2, Y::SE2) = abs(angle(X \ Y))

"""
    Ad(X)

Adjoint matrix, which moves a twist `[vx, vy, ω]` to another frame: 3×3 for `SE2`, and the
1×1 identity for `SO2`.
"""
Ad(X::Union{SO2,SE2}) = tr2adjoint2(X.A)

"""
    jacob(X::SE2)

3×3 Jacobian that maps a spatial velocity `[vx, vy, ω]` from frame {B} to frame {A}, where
`X` is the pose of {B} relative to {A}.
"""
jacob(X::SE2) = tr2jac2(X.A)

"""
    normalize(X)

Pose with its rotation made exactly orthogonal again, to remove the rounding errors that
build up over many products.
"""
LinearAlgebra.normalize(X::P) where {P<:Union{SO2,SE2}} = P(trnorm2(X.A), unchecked)

"""
    lift3(X::SE2; z = 0)
    SE3(X::SE2; z = 0)

Pose in 3D that moves in the xy-plane as `X` does, at height `z`.
"""
function lift3(X::SE2; z::Real = 0)
  A = X.A
  T = promote_type(eltype(A), typeof(z))
  o, l = zero(T), one(T)
  return SE3(
    SA[
      A[1, 1] A[1, 2] o A[1, 3]
      A[2, 1] A[2, 2] o A[2, 3]
      o o l z
      o o o l
    ],
    unchecked,
  )
end

"Uniform random number between the two limits in `range`."
_uniform2(rng, ::Type{T}, (lo, hi)) where {T} = T(lo) + (T(hi) - T(lo)) * rand(rng, T)

function _rand2(rng, ::Type{SO2{T}}; arange = (-π, π), unit::Symbol = :rad) where {T}
  return SO2{T}(rot2(_uniform2(rng, T, arange); unit), unchecked)
end
function _rand2(
  rng,
  ::Type{SE2{T}};
  xrange = (-1, 1),
  yrange = (-1, 1),
  arange = (-π, π),
  unit::Symbol = :rad,
) where {T}
  x, y = _uniform2(rng, T, xrange), _uniform2(rng, T, yrange)
  return SE2{T}(x, y, _uniform2(rng, T, arange); unit)
end

for P in (:SO2, :SE2)
  @eval begin
    Random.rand(rng::AbstractRNG, ::Random.SamplerType{$P{T}}) where {T<:AbstractFloat} =
      _rand2(rng, $P{T})
    # Without an element type, sample (and fill arrays with) Float64.
    Random.Sampler(::Type{G}, ::Type{$P}, n::Random.Repetition) where {G<:AbstractRNG} =
      Random.Sampler(G, $P{Float64}, n)
    Random.rand(rng::AbstractRNG, ::Type{$P}, dims::Dims) = rand(rng, $P{Float64}, dims)

    Random.rand(rng::AbstractRNG, ::Type{$P}; kwargs...) =
      _rand2(rng, $P{Float64}; kwargs...)
    Random.rand(rng::AbstractRNG, ::Type{$P{T}}; kwargs...) where {T<:AbstractFloat} =
      _rand2(rng, $P{T}; kwargs...)
    Random.rand(::Type{X}; kwargs...) where {X<:$P} =
      rand(Random.default_rng(), X; kwargs...)
  end
end

@doc """
    rand([rng], SO2; arange = (-π, π), unit = :rad)
    rand([rng], SE2; xrange = (-1, 1), yrange = (-1, 1), arange = (-π, π), unit = :rad)

Random orientation or pose. The angle is uniform over `arange`, given in radians or, with
`unit = :deg`, in degrees; the position is uniform over `xrange` and `yrange`.

`rand(SE2, dims...)` makes an array using the default ranges. For other ranges use a
comprehension, such as `[rand(SE2; xrange = (0, 5)) for _ in 1:10]`.
""" rand(::AbstractRNG, ::Type{SE2})

"""
    strline(X; label = "", fmt = "%.3g", unit = :deg)

Compact single-line string for a pose, such as `"t = 1, 2; 17.2°"`.
`fmt` is the `Printf` format of each number.
"""
strline(X::Union{SO2,SE2}; kwargs...) = tr2str2(X.A; kwargs...)

"""
    printline([io = stdout], X; label = "", fmt = "%.3g", unit = :deg)

Print the string made by [`strline`](@ref) and a newline.
"""
printline(io::IO, X::Union{SO2,SE2}; kwargs...) = println(io, strline(X; kwargs...))
printline(X::Union{SO2,SE2}; kwargs...) = printline(stdout, X; kwargs...)
