# Dual quaternions: `real + ε dual` with ε² = 0. The unit ones represent poses in 3D.
#
# The arithmetic is done on plain 4-vectors by the Quaternions submodule.

using .Quaternions: q2r, q2str, qconj, qeye, qinner, qinv, qmatrix, qnorm, qqmul, r2q

export AbstractDualQuaternion, DualQuaternion, UnitDualQuaternion

"Dual quaternion of any kind: [`DualQuaternion`](@ref) or [`UnitDualQuaternion`](@ref)."
abstract type AbstractDualQuaternion{T<:Real} end

"""
    DualQuaternion(real, dual)
    DualQuaternion(v)

Dual quaternion `real + ε dual`, made of two quaternions.

A vector `v` of 8 elements holds the coefficients of `real` followed by those of `dual`,
scalar parts first. A vector of 3 elements is a point, represented by `1 + ε v`.
"""
struct DualQuaternion{T<:Real} <: AbstractDualQuaternion{T}
  real::Quaternion{T}
  dual::Quaternion{T}
  function DualQuaternion{T}(r, d, ::Unchecked) where {T<:Real}
    return new{T}(_fromq4(Quaternion{T}, r), _fromq4(Quaternion{T}, d))
  end
end

"""
    UnitDualQuaternion(X::SE3)
    UnitDualQuaternion(real, dual; check = true)
    UnitDualQuaternion(v; check = true)
    UnitDualQuaternion(dq::DualQuaternion; check = true)

Unit dual quaternion, representing a pose in 3D. `SE3(dq)` converts it back.

The real part is a unit quaternion and the dual part is orthogonal to it. With `check`, a
`DomainError` is thrown if they are not, see `normalize` to make them so. `dq` and `-dq` are
the same pose, but they are not equal.
"""
struct UnitDualQuaternion{T<:Real} <: AbstractDualQuaternion{T}
  real::UnitQuaternion{T}
  dual::Quaternion{T}
  function UnitDualQuaternion{T}(r, d, ::Unchecked) where {T<:Real}
    return new{T}(_fromq4(UnitQuaternion{T}, r), _fromq4(Quaternion{T}, d))
  end
end

_q4(q::AbstractQuaternion) = SA[q.s, q.v[1], q.v[2], q.v[3]]
_fromq4(::Type{Q}, q) where {Q} = Q(q[1], SA[q[2], q[3], q[4]], unchecked)
"Coefficients of the real and the dual part."
_parts(X::AbstractDualQuaternion) = (_q4(X.real), _q4(X.dual))
function _parts(v)
  c = TransformsND._svec(Val(8), v)
  return c[SA[1, 2, 3, 4]], c[SA[5, 6, 7, 8]]
end

for D in (:DualQuaternion, :UnitDualQuaternion)
  @eval function $D(r::SVector{4}, d::SVector{4}, u::Unchecked)
    return $D{_elt(promote_type(eltype(r), eltype(d)))}(r, d, u)
  end
end

DualQuaternion(r::AbstractQuaternion, d::AbstractQuaternion) =
  DualQuaternion(_q4(r), _q4(d), unchecked)
function DualQuaternion(v::Union{AbstractVector{<:Real},Tuple{Vararg{Real}}})
  length(v) == 3 || return DualQuaternion(_parts(v)..., unchecked)
  x, y, z = TransformsND._svec(Val(3), v)
  return DualQuaternion(qeye(typeof(x)), SA[zero(x), x, y, z], unchecked)
end
DualQuaternion(X::AbstractDualQuaternion) = DualQuaternion(_parts(X)..., unchecked)

function _unitdual(r, d, check)
  T = promote_type(eltype(r), eltype(d))
  if check && _checkable(T)
    tol = max(1e-8, sqrt(TransformsND._eps(T)))
    abs(qnorm(r) - 1) < tol || throw(DomainError(r, "the real part must have unit norm"))
    abs(qinner(r, d)) < tol * (1 + qnorm(d)) ||
      throw(DomainError(d, "the dual part must be orthogonal to the real part"))
  end
  return UnitDualQuaternion(r, d, unchecked)
end
UnitDualQuaternion(r::AbstractQuaternion, d::AbstractQuaternion; check::Bool = true) =
  _unitdual(_q4(r), _q4(d), check)
UnitDualQuaternion(
  v::Union{AbstractVector{<:Real},Tuple{Vararg{Real}}};
  check::Bool = true,
) = _unitdual(_parts(v)..., check)
UnitDualQuaternion(X::DualQuaternion; check::Bool = true) = _unitdual(_parts(X)..., check)
UnitDualQuaternion(X::UnitDualQuaternion) = X

"""
    vec(dq)

The 8 coefficients of a dual quaternion: the real part, then the dual part, scalars first.
"""
Base.vec(X::AbstractDualQuaternion) = vcat(_parts(X)...)

Base.eltype(::Type{<:AbstractDualQuaternion{T}}) where {T} = T
Base.broadcastable(X::AbstractDualQuaternion) = Ref(X)

for D in (:DualQuaternion, :UnitDualQuaternion)
  @eval begin
    $D{T}(X::$D) where {T<:Real} = $D{T}(_parts(X)..., unchecked)
    $D{T}(args...; kwargs...) where {T<:Real} = $D{T}($D(args...; kwargs...))
    Base.convert(::Type{$D{T}}, X::$D) where {T<:Real} = $D{T}(X)
    Base.promote_rule(::Type{$D{T}}, ::Type{$D{S}}) where {T,S} = $D{promote_type(T, S)}
    Base.copy(X::$D) = X # `X^1` needs it
    Base.one(::Type{$D}) = one($D{Float64})
    Base.one(::Type{$D{T}}) where {T<:Real} = $D{T}(qeye(T), zero(SVector{4,T}), unchecked)
    Base.one(::$D{T}) where {T} = one($D{T})
  end
end
DualQuaternion{T}(X::UnitDualQuaternion) where {T<:Real} =
  DualQuaternion{T}(_parts(X)..., unchecked)
Base.convert(::Type{DualQuaternion{T}}, X::UnitDualQuaternion) where {T<:Real} =
  DualQuaternion{T}(X)
Base.promote_rule(::Type{DualQuaternion{T}}, ::Type{UnitDualQuaternion{S}}) where {T,S} =
  DualQuaternion{promote_type(T, S)}

# These compare coefficients, so a unit dual quaternion differs from its negative.
Base.:(==)(X::AbstractDualQuaternion, Y::AbstractDualQuaternion) = vec(X) == vec(Y)
Base.isapprox(X::AbstractDualQuaternion, Y::AbstractDualQuaternion; kwargs...) =
  isapprox(vec(X), vec(Y); kwargs...)
Base.isequal(X::AbstractDualQuaternion, Y::AbstractDualQuaternion) =
  isequal(vec(X), vec(Y))
# Adding zero turns -0.0 into 0.0, so that `==` implies the same hash.
Base.hash(X::AbstractDualQuaternion, h::UInt) =
  hash(vec(X) .+ zero(eltype(X)), hash(:DualQuaternion, h))

function Base.show(io::IO, X::AbstractDualQuaternion)
  print(io, nameof(typeof(X)), "(")
  show(io, collect(vec(X)))
  return print(io, ")")
end
function Base.show(io::IO, ::MIME"text/plain", X::AbstractDualQuaternion{<:AbstractFloat})
  get(io, :compact, false) && return show(io, X)
  r, d = _parts(X)
  return print(io, typeof(X), ":\n", q2str(r), " + ε ", q2str(d))
end

Base.:+(X::AbstractDualQuaternion, Y::AbstractDualQuaternion) =
  DualQuaternion(_parts(X) .+ _parts(Y)..., unchecked)
Base.:-(X::AbstractDualQuaternion, Y::AbstractDualQuaternion) =
  DualQuaternion(_parts(X) .- _parts(Y)..., unchecked)
Base.:-(X::DualQuaternion) = DualQuaternion(.-_parts(X)..., unchecked)
Base.:-(X::UnitDualQuaternion) = UnitDualQuaternion(.-_parts(X)..., unchecked)

Base.:*(X::AbstractDualQuaternion, a::Real) = DualQuaternion(_parts(X) .* a..., unchecked)
Base.:*(a::Real, X::AbstractDualQuaternion) = X * a
Base.:/(X::AbstractDualQuaternion, a::Real) = DualQuaternion(_parts(X) ./ a..., unchecked)

function _dqmul((r1, d1), (r2, d2))
  return qqmul(r1, r2), qqmul(r1, d2) + qqmul(d1, r2)
end

"""
    X * Y

Product of dual quaternions. For two unit dual quaternions it is the composition of poses.
"""
Base.:*(X::AbstractDualQuaternion, Y::AbstractDualQuaternion) =
  DualQuaternion(_dqmul(_parts(X), _parts(Y))..., unchecked)
Base.:*(X::UnitDualQuaternion, Y::UnitDualQuaternion) =
  UnitDualQuaternion(_dqmul(_parts(X), _parts(Y))..., unchecked)

"""
    matrix(dq)

8×8 matrix such that `matrix(X) * vec(Y) == vec(X * Y)`.
"""
function matrix(X::AbstractDualQuaternion)
  R, D = map(qmatrix, _parts(X))
  return vcat(hcat(R, zero(R)), hcat(D, R))
end

export dualconj

"""
    conj(dq)

Quaternion conjugate of both parts, `conj(real) + ε conj(dual)`. It reverses products, and
it is the inverse of a unit dual quaternion. See also [`dualconj`](@ref).
"""
Base.conj(X::DualQuaternion) = DualQuaternion(map(qconj, _parts(X))..., unchecked)
Base.conj(X::UnitDualQuaternion) = UnitDualQuaternion(map(qconj, _parts(X))..., unchecked)

"""
    dualconj(dq)

Dual number conjugate, `real - ε dual`. Combined with [`conj`](@ref) it transforms a point:
`X * DualQuaternion(p) * dualconj(conj(X)) == DualQuaternion(X * p)`.
"""
function dualconj(X::DualQuaternion)
  r, d = _parts(X)
  return DualQuaternion(r, -d, unchecked)
end
function dualconj(X::UnitDualQuaternion)
  r, d = _parts(X)
  return UnitDualQuaternion(r, -d, unchecked)
end

"""
    norm(dq)

Norm of a dual quaternion, the dual number `a + ε b` returned as the tuple `(a, b)`. It is
`(1, 0)` for a unit dual quaternion.
"""
function LinearAlgebra.norm(X::AbstractDualQuaternion)
  r, d = _parts(X)
  a = qnorm(r)
  # the norm is multiplicative, so that of `ε d` is `ε` times that of `d`
  return iszero(a) ? (a, qnorm(d)) : (a, qinner(r, d) / a)
end

"""
    normalize(dq)

Unit dual quaternion `dq / norm(dq)`. Use it to remove the rounding errors of a long chain
of products. Throws a `DomainError` if the real part is zero.
"""
function LinearAlgebra.normalize(X::AbstractDualQuaternion)
  r, d = _parts(X)
  a = qnorm(r)
  iszero(a) && throw(DomainError(X, "cannot normalize: the real part is zero"))
  u = r / a
  return UnitDualQuaternion(u, (d - qinner(u, d) * u) / a, unchecked)
end

"""
    inv(dq)

Inverse of a dual quaternion. Throws a `DomainError` if the real part is zero.
"""
function Base.inv(X::DualQuaternion)
  r, d = _parts(X)
  ri = qinv(r)
  return DualQuaternion(ri, -qqmul(qqmul(ri, d), ri), unchecked)
end
Base.inv(X::UnitDualQuaternion) = conj(X)

Base.:/(X::AbstractDualQuaternion, Y::AbstractDualQuaternion) = X * inv(Y)
Base.:\(X::AbstractDualQuaternion, Y::AbstractDualQuaternion) = inv(X) * Y

function Base.:^(X::AbstractDualQuaternion, n::Integer)
  return n < 0 ? Base.power_by_squaring(inv(X), -n) : Base.power_by_squaring(X, n)
end

"Unit dual quaternion parts for a rotation `r`, then a translation `t`."
_rt2parts(r, t) = (r, qqmul(SA[zero(t[1]), t[1], t[2], t[3]], r) / 2)

UnitDualQuaternion(X::SE3) =
  UnitDualQuaternion(_rt2parts(r2q(rotation(X)), translation(X))..., unchecked)

rotation(X::UnitDualQuaternion) = q2r(_q4(X.real))
function translation(X::UnitDualQuaternion)
  r, d = _parts(X)
  return 2 * qqmul(d, qconj(r))[SA[2, 3, 4]]
end

"""
    SE3(dq::UnitDualQuaternion)

Pose represented by a unit dual quaternion.
"""
SE3(X::UnitDualQuaternion) = SE3(rt2tr(rotation(X), translation(X)), unchecked)

"""
    dq * p

Transform the point `p`, or each column of a matrix of points, by a unit dual quaternion.
"""
Base.:*(X::UnitDualQuaternion, p::AbstractVector{<:Real}) = SE3(X) * p
Base.:*(X::UnitDualQuaternion, p::AbstractMatrix{<:Real}) = SE3(X) * p
Base.:*(X::UnitDualQuaternion, p::NTuple{3,Real}) = SE3(X) * p

"""
    interp(X::UnitDualQuaternion, Y::UnitDualQuaternion, s; shortest = true)
    interp(Y::UnitDualQuaternion, s; shortest = true)

Screw linear interpolation (ScLERP) from `X` (default: the identity) at `s = 0` to `Y` at
`s = 1`: a motion at constant speed along and around one fixed screw axis.

With `shortest`, take the way of the smaller rotation. It ends at `-Y`, the same pose as
`Y`, if that is nearer to `X`. Otherwise the rotation can be up to 2π; if it is 2π the screw
axis is undefined, and the motion is a pure translation.
"""
function interp(
  X::UnitDualQuaternion,
  Y::UnitDualQuaternion,
  s::Real;
  shortest::Bool = true,
)
  0 <= s <= 1 || throw(DomainError(s, "s must be in the interval [0, 1]"))
  return X * _screwpow(X \ Y, s, shortest)
end
interp(Y::UnitDualQuaternion, s::Real; shortest::Bool = true) =
  interp(one(Y), Y, s; shortest)

"Fraction `s` of the screw motion `X`."
function _screwpow(X::UnitDualQuaternion, s, shortest)
  shortest && X.real.s < 0 && return _screwpow(-X, s, false)
  t = translation(X)
  v = X.real.v
  n = TransformsND._length(v)
  # Without a rotation the motion is a translation. Terms of first order in v keep the
  # derivatives, unless the rotation is 2π and its axis undefined.
  if n <= 20 * TransformsND._eps(typeof(n))
    if X.real.s > 0
      r = SA[one(s * n), (s * v)...]
      return UnitDualQuaternion(_rt2parts(r, s * (t + (s - 1) * cross(v, t)))..., unchecked)
    end
    return UnitDualQuaternion(_rt2parts(qeye(typeof(s * n)), s * t)..., unchecked)
  end
  l = v / n
  h = atan(n, X.real.s) # half the rotation angle
  sinsh, cossh = sincos(s * h)
  # The translation along the axis is linear in s. The one perpendicular to it, taken as a
  # complex number, is scaled by (exp(2ish) - 1) / (exp(2ih) - 1).
  along = dot(l, t) * l
  perp = t - along
  sinr, cosr = sincos((s - 1) * h)
  ts = s * along + sinsh / n * (cosr * perp + sinr * cross(l, perp))
  return UnitDualQuaternion(_rt2parts(SA[cossh, (sinsh * l)...], ts)..., unchecked)
end
