# Part of module Transforms3D: exponential, logarithm, interpolation, Jacobians, adjoints.

using LinearAlgebra: I, cross, dot, norm, normalize, tr

# Coefficients of the exponential map as functions of x = θ², which keeps them smooth at
# zero, so that automatic differentiation works there:
#
#   A = sin(θ) / θ,  B = (1 - cos(θ)) / θ²,  C = (θ - sin(θ)) / θ³
#   D = (1 - A / 2B) / θ² = E / 2B,  E = (2B - A) / θ²
#
# exp(S) = I + A S + B S²,  V(S) = I + B S + C S²,  V(S)⁻¹ = I - S / 2 + D S²
#
# The closed forms cancel for small θ, so a Taylor series in x is used for x < _XSMALL.
const _XSMALL = 4

_taylor_coeff(::Val{:A}, k) = (-1)^k // factorial(big(2k + 1))
_taylor_coeff(::Val{:B}, k) = (-1)^k // factorial(big(2k + 2))
_taylor_coeff(::Val{:C}, k) = (-1)^k // factorial(big(2k + 3))
_taylor_coeff(::Val{:E}, k) = (-1)^k * (2k + 2) // factorial(big(2k + 4))
# derivatives with respect to x
_taylor_coeff(::Val{:dB}, k) = (k + 1) * _taylor_coeff(Val(:B), k + 1)
_taylor_coeff(::Val{:dE}, k) = (k + 1) * _taylor_coeff(Val(:E), k + 1)

for name in (:A, :B, :C, :E, :dB, :dE)
  coeffs = ntuple(k -> Float64(_taylor_coeff(Val(name), k - 1)), 15)
  @eval _taylor64(::Val{$(QuoteNode(name))}) = $coeffs
end

"Sum the Taylor series `name` at `0 ≤ x < _XSMALL` to the precision of `T`."
@inline function _taylor(name::Val, x::T) where {T<:Real}
  # eps is zero for symbolic numbers, which have no precision to reach
  !iszero(eps(T)) && eps(T) < eps(Float64) && return _taylor_wide(name, x)
  return evalpoly(x, map(c -> oftype(x, c), _taylor64(name)))
end

@noinline function _taylor_wide(name::Val, x::T) where {T<:Real}
  coeffs = T[]
  k = 0
  while true
    c = _taylor_coeff(name, k)
    push!(coeffs, oftype(x, c))
    k += 1
    abs(c) * k * _XSMALL^big(k) < eps(T) / 100 && break
  end
  return evalpoly(x, coeffs)
end

# Symbolic numbers use the closed forms, as comparing them doesn't give a Bool.
_useseries(x) = (x < _XSMALL) === true || iszero(x)

"Coefficients `(A, B, C)` of the exponential map at `x = θ²`."
@inline function _expcoeffs(x::Real)
  if _useseries(x)
    return _taylor(Val(:A), x), _taylor(Val(:B), x), _taylor(Val(:C), x)
  end
  θ = sqrt(x)
  s = sin(θ)
  return s / θ, 2 * sin(θ / 2)^2 / x, (θ - s) / (x * θ)
end

"Coefficient `D` of the inverse of `V` at `x = θ²`."
@inline function _logcoeff(x::Real)
  _useseries(x) && return _taylor(Val(:E), x) / (2 * _taylor(Val(:B), x))
  h = sqrt(x) / 2
  return (1 - h * cot(h)) / x
end

_lie_eps(::Type{T}) where {T} = max(eps(Float64), eps(T))
# isR and friends measure tolerance in eps(Float64); widen it for low-precision input
_lie_tol(::Type{T}, tol) where {T} = tol * Float64(_lie_eps(T) / eps(Float64))

function _lie_torad(θ, unit::Symbol)
  unit === :rad && return float(θ)
  unit === :deg && return deg2rad(float(θ))
  _badunit(unit)
end

"Convert the integers in `v` to floating point, to the precision of `θ` if that is a float."
_floatlike(v::SVector, _) = float.(v)
_floatlike(v::SVector{N,<:Integer}, ::T) where {N,T<:AbstractFloat} = T.(v)

"Convert to an `SVector` of floating-point numbers, checking its length."
_fsvec(n::Val, v) = float.(_svec(n, v))
_throwsize(A) = throw(DimensionMismatch("expected a 3×3 or 4×4 matrix, got $(size(A))"))

"Rotation part and translation of a 4×4 matrix."
@inline function _split4(T::AbstractMatrix)
  A = _smat(Val(4), T)
  return A[SA[1, 2, 3], SA[1, 2, 3]], A[SA[1, 2, 3], 4]
end

export rodrigues

"Rotation matrix `exp([w]×)`."
@inline function _expso3(w::SVector{3})
  A, B, _ = _expcoeffs(dot(w, w))
  S = skew(w)
  return I + A * S + B * (S * S)
end

"""
Rotation matrix `exp([u]× θ)` for a unit vector `u`. A symbolic `θ` gives terms in `sin(θ)`
and `cos(θ)` only.
"""
@inline function _expso3(u::SVector{3}, θ)
  _issymbolic(θ) || return _expso3(u * θ)
  S = skew(u)
  return I + sin(θ) * S + (1 - cos(θ)) * (S * S)
end
_issymbolic(θ) = !((θ < 0) isa Bool)

"""
    rodrigues(w)
    rodrigues(w, θ)

Rotation matrix `exp(skew(w))` or `exp(skew(w) * θ)` by Rodrigues' formula. In the second
form `w` is normally a unit vector: the rotation axis.
"""
rodrigues(w) = _expso3(_fsvec(Val(3), w))
rodrigues(w, θ::Real) = _expso3(_floatlike(_svec(Val(3), w), θ) * θ)

export trexp

"Left Jacobian of SO(3), which is also the matrix `V` coupling translation and rotation."
@inline function _leftjac(w::SVector{3})
  _, B, C = _expcoeffs(dot(w, w))
  S = skew(w)
  return I + B * S + C * (S * S)
end

@inline function _expse3(ξ::SVector{6})
  v, w = ξ[SA[1, 2, 3]], ξ[SA[4, 5, 6]]
  return rt2tr(_expso3(w), _leftjac(w) * v)
end

"Homogeneous transform `exp([ξ] θ)` for a unit twist `ξ`."
@inline function _expse3(ξ::SVector{6}, θ)
  _issymbolic(θ) || return _expse3(ξ * θ)
  v, w = ξ[SA[1, 2, 3]], ξ[SA[4, 5, 6]]
  S = skew(w)
  return rt2tr(_expso3(w, θ), θ * v + (1 - cos(θ)) * (S * v) + (θ - sin(θ)) * (S * (S * v)))
end

_isunit(v) = abs(_length(v) - 1) < 20 * _lie_eps(eltype(v))

"""
    trexp(S; check = true)
    trexp(S, θ; check = true)

Matrix exponential of an element of so(3) or se(3). `S` is a 3×3 skew-symmetric matrix or
its 3-vector, giving a rotation matrix, or a 4×4 augmented skew-symmetric matrix or its
6-vector `[v; ω]`, giving a homogeneous transform.

With `θ` the result is `exp(S * θ)`, and `S` must be a unit twist (or zero).
`check` tests that a matrix `S` belongs to the algebra. Inverse of [`trlog`](@ref).
"""
@inline trexp(S, θ::Union{Nothing,Real} = nothing; check::Bool = true) =
  _trexp(_floatlike(_algvec(S, check), θ), θ)

@inline _trexp(w::SVector{3}, ::Nothing) = _expso3(w)
@inline _trexp(ξ::SVector{6}, ::Nothing) = _expse3(ξ)
@inline function _trexp(w::SVector{3}, θ::Real)
  _isunit(w) || iszero(w) || throw(DomainError(w, "S must be a unit vector if θ is given"))
  return _expso3(w, θ)
end
@inline function _trexp(ξ::SVector{6}, θ::Real)
  v, w = ξ[SA[1, 2, 3]], ξ[SA[4, 5, 6]]
  nw = _length(w)
  unit = _isunit(w) || (nw < 20 * _lie_eps(typeof(nw)) && _isunit(v))
  unit || iszero(ξ) || throw(DomainError(ξ, "S must be a unit twist if θ is given"))
  return _expse3(ξ, θ)
end

"Vector form of an element of so(3) or se(3) given as a vector or a matrix."
@inline function _algvec(S, ::Bool)
  length(S) == 3 && return _svec(Val(3), S)
  length(S) == 6 && return _svec(Val(6), S)
  throw(DimensionMismatch("expected a 3- or 6-vector, got length $(length(S))"))
end
@inline function _algvec(S::AbstractMatrix, check::Bool)
  if size(S) == (3, 3)
    Ω = _smat(Val(3), S)
    check && _checkskew(Ω)
    return float.(vex(Ω))
  elseif size(S) == (4, 4)
    Ω, v = _split4(S)
    if check
      _checkskew(Ω)
      all(j -> iszero(S[4, j]), 1:4) ||
        throw(DomainError(S, "not an augmented skew-symmetric matrix"))
    end
    return float.(vcat(v, vex(Ω)))
  end
  _throwsize(S)
end

_checkskew(Ω) =
  isskew(Ω; tol = _lie_tol(float(eltype(Ω)), 20)) ||
  throw(DomainError(Ω, "not a skew-symmetric matrix"))

export trlog

"Rotation vector of a rotation matrix, with angle in [0, π]."
@inline function _logso3(R0::SMatrix{3,3})
  R = float.(R0)
  T = eltype(R)
  v = vex(R)              # sin(θ) * axis
  c = (tr(R) - 1) / 2     # cos(θ)
  if c ≥ 0
    # θ / sin(θ), as a series near zero to keep derivatives finite
    y = dot(v, v)
    y < sqrt(eps(T)) && return v * (1 + y / 6 + 3 * y^2 / 40)
    s = sqrt(y)
    return v * (atan(s, c) / s)
  end
  # sin(θ) vanishes at π, so take the axis from the symmetric part instead:
  # (R + R') / 2 - cos(θ) I = (1 - cos(θ)) * axis * axis'
  k = argmax(SVector(R[1, 1], R[2, 2], R[3, 3]))
  col = (R[:, k] + R[k, :]) / 2
  u = normalize(SVector(ntuple(i -> i == k ? col[i] - c : col[i], Val(3))))
  s = dot(u, v)
  # The two axes ±u are equivalent at π: ignore the sign of rounding noise, so that the
  # largest component of the result is positive there.
  if s < -20 * eps(T)
    u, s = -u, -s
  end
  return u * (convert(T, π) - atan(s, -c))
end

@inline function _logse3(R::SMatrix{3,3}, t::SVector{3})
  w = _logso3(R)
  wt = cross(w, t)
  return vcat(t - wt / 2 + _logcoeff(dot(w, w)) * cross(w, wt), w)
end

function _checkSO3(R, tol)
  isR(R; tol = _lie_tol(float(eltype(R)), tol)) ||
    throw(DomainError(R, "not a valid rotation matrix"))
  return nothing
end

function _checkbottom(T)
  (iszero(T[4, 1]) && iszero(T[4, 2]) && iszero(T[4, 3]) && isone(T[4, 4])) ||
    throw(DomainError(T, "not a homogeneous transform"))
  return nothing
end

"""
    trlog(T; check = true, twist = false, tol = 20)

Matrix logarithm of a 3×3 rotation matrix or 4×4 homogeneous transform: a skew-symmetric
or augmented skew-symmetric matrix, or its 3- or 6-vector if `twist` is set.

The rotation angle is in [0, π] and is accurate over that whole range. At π (to within 20
eps), where the axis is defined only up to sign, its largest component is positive.
`check` tests that `T` is valid, to `tol` units of eps. Inverse of [`trexp`](@ref).
"""
@inline function trlog(
  T::AbstractMatrix;
  check::Bool = true,
  twist::Bool = false,
  tol::Real = 20,
)
  if size(T) == (3, 3)
    R = _smat(Val(3), T)
    check && _checkSO3(R, tol)
    w = _logso3(R)
    return twist ? w : skew(w)
  elseif size(T) == (4, 4)
    R, t = _split4(T)
    if check
      _checkbottom(T)
      _checkSO3(R, tol)
    end
    ξ = _logse3(R, float.(t))
    return twist ? ξ : skewa(ξ)
  end
  _throwsize(T)
end

export angvec2r, angvec2tr

"""
    angvec2r(θ, v; unit = :rad)

Rotation matrix for a rotation of `θ` about the axis `v`, which need not be a unit vector.
A zero axis is allowed only if `θ` is zero.
"""
function angvec2r(θ::Real, v; unit::Symbol = :rad)
  ϕ = _lie_torad(θ, unit)
  axis = _floatlike(_svec(Val(3), v), ϕ)
  n = norm(axis)
  if n < 20 * _lie_eps(typeof(n))
    abs(ϕ) < 20 * _lie_eps(typeof(ϕ)) || throw(DomainError(v, "rotation axis is zero"))
    return one(SMatrix{3,3,promote_type(typeof(ϕ), typeof(n))})
  end
  return _expso3(axis / n, ϕ)
end

"""
    angvec2tr(θ, v; unit = :rad)

Homogeneous transform for a rotation of `θ` about the axis `v`, see [`angvec2r`](@ref).
"""
angvec2tr(θ::Real, v; unit::Symbol = :rad) = r2t(angvec2r(θ, v; unit))

export exp2r, exp2tr

"""
    exp2r(w)

Rotation matrix from exponential coordinates: the rotation axis scaled by the angle.
"""
exp2r(w) = rodrigues(w)

"""
    exp2tr(w)

Homogeneous transform from exponential coordinates of rotation, see [`exp2r`](@ref).
"""
exp2tr(w) = r2t(rodrigues(w))

export tr2angvec

"""
    tr2angvec(T; unit = :rad, check = false) -> (θ, v)

Rotation angle in [0, π] and unit axis of a rotation matrix or homogeneous transform.
The axis is zero for a null rotation.
"""
function tr2angvec(T::AbstractMatrix; unit::Symbol = :rad, check::Bool = false)
  R = _rotpart(T; check = false, tol = 20)
  check && _checkSO3(R, 20)
  w = _logso3(R)
  θ = _length(w)
  v = θ > 0 ? w / θ : zero(w)
  return _fromrad(θ, unit), v
end

export trnorm, trinv

"""
    trnorm(T)

Restore a rotation matrix or homogeneous transform degraded by rounding to a proper one.
The direction of the third column is kept, and the second stays in the plane it spanned
with the third. The translation is unchanged.
"""
function trnorm(T::AbstractMatrix)
  size(T) == (3, 3) && return _normso3(_smat(Val(3), T))
  size(T) == (4, 4) || _throwsize(T)
  R, t = _split4(T)
  return rt2tr(_normso3(R), t)
end

function _normso3(R::SMatrix{3,3})
  o, a = R[:, 2], R[:, 3]
  n = cross(o, a)
  iszero(n) && throw(DomainError(R, "second and third columns are parallel"))
  return hcat(normalize(n), normalize(cross(a, n)), normalize(a))
end

"""
    trinv(T)

Inverse of a 4×4 homogeneous transform, computed from its structure.
"""
function trinv(T::AbstractMatrix)
  R, t = _split4(T)
  return rt2tr(transpose(R), -(transpose(R) * t))
end

export trinterp

"""
    trinterp(start, stop, s; shortest = true)

Interpolate between two rotation matrices or two homogeneous transforms, from `start` at
`s = 0` to `stop` at `s = 1`. If `start` is `nothing` it is the identity.

Rotation turns at a constant rate about a fixed axis, translation is linear. `shortest`
takes the shorter way around. Otherwise the way is that of a slerp between the unit
quaternions whose largest component is positive, which may be the longer one.

If the rotations are exactly π apart both ways are equally short. The one taken is then a
positive rotation about the axis, in the frame of `start`, whose largest component is
positive, as given by [`trlog`](@ref).
"""
function trinterp(
  start::AbstractMatrix,
  stop::AbstractMatrix,
  s::Real;
  shortest::Bool = true,
)
  size(start) == size(stop) ||
    throw(DimensionMismatch("sizes differ: $(size(start)) and $(size(stop))"))
  0 ≤ s ≤ 1 || throw(DomainError(s, "s must be in the interval [0, 1]"))
  if size(stop) == (3, 3)
    return _interpso3(_smat(Val(3), start), _smat(Val(3), stop), s, shortest)
  elseif size(stop) == (4, 4)
    R0, t0 = _split4(start)
    R1, t1 = _split4(stop)
    return rt2tr(_interpso3(R0, R1, s, shortest), t0 * (1 - s) + t1 * s)
  end
  _throwsize(stop)
end

function trinterp(
  ::Nothing,
  stop::AbstractMatrix{T},
  s::Real;
  shortest::Bool = true,
) where {T}
  size(stop) == (3, 3) && return trinterp(one(SMatrix{3,3,T}), stop, s; shortest)
  size(stop) == (4, 4) && return trinterp(one(SMatrix{4,4,T}), stop, s; shortest)
  _throwsize(stop)
end

function _interpso3(R0::SMatrix{3,3}, R1::SMatrix{3,3}, s, shortest)
  w = _logso3(transpose(R0) * R1)
  if !shortest && dot(_canonquat(R0), _canonquat(R1)) < 0
    θ = norm(w)
    # the way around is undefined if the two rotations are the same
    if θ > 20 * _lie_eps(typeof(θ))
      w = w * (1 - 2 * oftype(θ, π) / θ)
    end
  end
  return R0 * _expso3(w * s)
end

"Unit quaternion (scalar first) of a rotation matrix, with positive largest component."
function _canonquat(R::SMatrix{3,3})
  w = _logso3(R)
  h = dot(w, w) / 4
  q = vcat(SVector(cos(sqrt(h))), w * (first(_expcoeffs(h)) / 2))
  return q[argmax(abs.(q))] < 0 ? -q : q
end

export delta2tr, tr2delta

"""
    delta2tr(d)

Homogeneous transform `I + skewa(d)` for the differential motion `d = [v; ω]`. It is only
a first-order approximation, see [`trexp`](@ref) and [`trnorm`](@ref).
"""
delta2tr(d) = I + skewa(_svec(Val(6), d))

"""
    tr2delta(T)
    tr2delta(T0, T1)

Differential motion `[v; ω]` from the identity to `T`, or from `T0` to `T1` expressed in
the frame `T0`. It is a first-order approximation, valid for small motion only.
"""
function tr2delta(T::AbstractMatrix)
  R, t = _split4(T)
  return vcat(t, vex(R))
end
tr2delta(T0::AbstractMatrix, T1::AbstractMatrix) = tr2delta(trinv(T0) * _smat(Val(4), T1))

export tr2jac, tr2adjoint

_blockdiag(A::SMatrix{3,3}, B::SMatrix{3,3}) =
  vcat(hcat(A, zero(A)), hcat(zero(B), B))

"""
    tr2jac(T; samebody = false)

6×6 matrix mapping spatial velocities `[v; ω]` between the frames A and B, where `T` is the
pose of B relative to A.

By default it is `[R 0; 0 R]`, which maps from B to A and only changes the orientation of
the axes. If `samebody` is set, both frames are attached to the same moving body and the
result is `tr2adjoint(trinv(T))`. Note that this maps the other way, from A to B: each
form follows the toolbox it comes from (Python and MATLAB). See [`tr2adjoint`](@ref) for
the map from B to A for the same body.
"""
function tr2jac(T::AbstractMatrix; samebody::Bool = false)
  R, t = _split4(T)
  samebody && return tr2adjoint(rt2tr(transpose(R), -(transpose(R) * t)))
  return _blockdiag(R, R)
end

"""
    tr2adjoint(T)

Adjoint matrix: `R` itself for a rotation matrix, or the 6×6 matrix `[R [t]×R; 0 R]` acting
on twists `[v; ω]` for a homogeneous transform.
"""
function tr2adjoint(T::AbstractMatrix)
  size(T) == (3, 3) && return _smat(Val(3), T)
  size(T) == (4, 4) || _throwsize(T)
  R, t = _split4(T)
  return vcat(hcat(R, skew(t) * R), hcat(zero(R), R))
end

export eul2jac, rpy2jac, exp2jac

# Rate matrices, given the sine and cosine of the second angle (sb, cb) and of the outermost
# angle (sg, cg): yaw for roll-pitch-yaw, φ for Euler angles.
function _ratematrix(rep::Symbol, sb, cb, sg, cg)
  rep === :xyz && return SA[sb 0 1; -cb*sg cg 0; cb*cg sg 0]
  rep === :zyx && return SA[cb*cg -sg 0; cb*sg cg 0; -sb 0 1]
  rep === :yxz && return SA[cb*sg cg 0; -sb 0 1; cb*cg -sg 0]
  rep === :eul && return SA[0 -sg cg*sb; 0 cg sg*sb; 1 0 cb]
  throw(ArgumentError("unknown rotation representation :$rep"))
end

"""
    eul2jac(Γ)

Matrix mapping the rates of the ZYZ Euler angles `Γ = [φ, θ, ψ]`, in radians, to angular
velocity in the world frame. It is singular when `sin(θ) = 0`.
"""
function eul2jac(Γ)
  φ, θ, _ = _svec(Val(3), Γ)
  return _ratematrix(:eul, sin(θ), cos(θ), sin(φ), cos(φ))
end

"""
    rpy2jac(Γ; order = :zyx)

Matrix mapping the rates of the roll-pitch-yaw angles `Γ = [roll, pitch, yaw]`, in radians,
to angular velocity in the world frame. `order` is `:zyx`, `:xyz` or `:yxz`,
see [`rpy2r`](@ref).
It is singular when `cos(pitch) = 0`.
"""
function rpy2jac(Γ; order::Symbol = :zyx)
  _, β, γ = _svec(Val(3), Γ)
  return _ratematrix(_rpyorder(order), sin(β), cos(β), sin(γ), cos(γ))
end

"""
    exp2jac(w)

Matrix mapping the rate of the exponential coordinates `w` to angular velocity in the world
frame: the left Jacobian of SO(3). It is singular when `norm(w)` is a non-zero multiple of
2π.
"""
exp2jac(w) = _leftjac(_fsvec(Val(3), w))

export rotvelxform

function _ratematrix_inv(rep::Symbol, sb, cb, sg, cg)
  if rep === :eul
    return SA[-cg*cb/sb -sg*cb/sb 1; -sg cg 0; cg/sb sg/sb 0]
  end
  tb = sb / cb
  rep === :xyz && return SA[0 -sg/cb cg/cb; 0 cg sg; 1 sg*tb -cg*tb]
  rep === :zyx && return SA[cg/cb sg/cb 0; -sg cg 0; cg*tb sg*tb 1]
  rep === :yxz && return SA[sg/cb 0 cg/cb; cg 0 -sg; sg*tb 1 cg*tb]
  throw(ArgumentError("unknown rotation representation :$rep"))
end

"Sines and cosines `(sb, cb, sg, cg)` needed by `_ratematrix`."
function _ratetrig(rep::Symbol, Γ::SVector{3})
  β, γ = Γ[2], rep === :eul ? Γ[1] : Γ[3]
  return sin(β), cos(β), sin(γ), cos(γ)
end

# Rotation parameters given as a vector or a rotation matrix
_rotparams(Γ, rep::Symbol) = rep === :exp ? _fsvec(Val(3), Γ) : _svec(Val(3), Γ)
function _rotparams(R::AbstractMatrix, rep::Symbol)
  A = float.(_smat(Val(3), R))
  rep === :exp && return _logso3(A)
  return rep === :eul ? tr2eul(A) : tr2rpy(A; order = rep)
end

function _velxform(w::SVector{3}, rep::Symbol, inverse::Bool)
  if rep === :exp
    inverse || return _leftjac(w)
    S = skew(w)
    return I - S / 2 + _logcoeff(dot(w, w)) * (S * S)
  end
  trig = _ratetrig(rep, w)
  return inverse ? _ratematrix_inv(rep, trig...) : _ratematrix(rep, trig...)
end

"""
    rotvelxform(Γ; inverse = false, full = false, representation = "rpy/xyz")

Matrix mapping the rate of the rotation parameters `Γ` to angular velocity in the world
frame, or the opposite if `inverse` is set. `Γ` is a 3-vector of angles in radians or
exponential coordinates, or a rotation matrix.

`representation` is `"rpy/xyz"`, `"rpy/zyx"`, `"rpy/yxz"`, `"eul"` or `"exp"`, as a string
or `Symbol`, or one of the aliases listed under [`r2x`](@ref).

If `full` is set the result is 6×6 and applies to a spatial velocity `[v; ω]`, leaving the
translational part alone. The inverse has infinite or huge elements at a singularity of the
representation.
"""
@inline function rotvelxform(
  Γ;
  inverse::Bool = false,
  full::Bool = false,
  representation::Union{Symbol,AbstractString} = :rpy_xyz,
)
  rep = _representation(representation)
  A = _velxform(_rotparams(Γ, rep), rep, inverse)
  return full ? _blockdiag(one(A), A) : A
end

export rotvelxform_inv_dot

"Derivative of the coefficient `D` with respect to `x = θ²`."
@inline function _dlogcoeff(x::Real)
  if _useseries(x)
    B, dB = _taylor(Val(:B), x), _taylor(Val(:dB), x)
    E, dE = _taylor(Val(:E), x), _taylor(Val(:dE), x)
    return (dE * B - E * dB) / (2 * B^2)
  end
  θ = sqrt(x)
  h = θ / 2
  return ((h * csc(h)^2 - cot(h)) / (4 * θ) - _logcoeff(x)) / x
end

"""
    rotvelxform_inv_dot(Γ, Γd; full = false, representation = "rpy/xyz")

Time derivative of the inverse matrix given by [`rotvelxform`](@ref), for rotation
parameters `Γ` that change at the rate `Γd`. It relates angular acceleration to the second
derivative of `Γ`. If `full` is set the result is 6×6, zero outside the rotational block.
"""
@inline function rotvelxform_inv_dot(
  Γ,
  Γd;
  full::Bool = false,
  representation::Union{Symbol,AbstractString} = :rpy_xyz,
)
  rep = _representation(representation)
  A = _velxform_inv_dot(_svec(Val(3), Γ), _svec(Val(3), Γd), rep)
  return full ? _blockdiag(zero(A), A) : A
end

function _velxform_inv_dot(Γ::SVector{3}, Γd::SVector{3}, rep::Symbol)
  if rep === :exp
    w, wd = float.(Γ), float.(Γd)
    x = dot(w, w)
    S, Sd = skew(w), skew(wd)
    return -Sd / 2 +
           _logcoeff(x) * (S * Sd + Sd * S) +
           (2 * dot(w, wd) * _dlogcoeff(x)) * (S * S)
  end
  sb, cb, sg, cg = _ratetrig(rep, Γ)
  if rep === :eul
    # derivatives of cos(φ) / sin(θ), sin(φ) / sin(θ), cos(φ) / tan(θ) and sin(φ) / tan(θ)
    φd, θd = Γd[1], Γd[2]
    ds, dt = -θd * cb / sb^2, -θd / sb^2
    dcs, dss = -φd * sg / sb + cg * ds, φd * cg / sb + sg * ds
    dct, dst = -φd * sg * cb / sb + cg * dt, φd * cg * cb / sb + sg * dt
    return SA[-dct -dst 0; -φd*cg -φd*sg 0; dcs dss 0]
  end
  # derivatives of cos(γ) / cos(β), sin(γ) / cos(β), cos(γ) tan(β) and sin(γ) tan(β)
  βd, γd = Γd[2], Γd[3]
  tb = sb / cb
  dc, dt = βd * tb / cb, βd / cb^2
  dcc, dsc = -γd * sg / cb + cg * dc, γd * cg / cb + sg * dc
  dct, dst = -γd * sg * tb + cg * dt, γd * cg * tb + sg * dt
  dcg, dsg = -γd * sg, γd * cg
  rep === :xyz && return SA[0 -dsc dcc; 0 dcg dsg; 0 dst -dct]
  rep === :zyx && return SA[dcc dsc 0; -dsg dcg 0; dct dst 0]
  return SA[dsc 0 dcc; dcg 0 -dsg; dst 0 dct]
end
