"""
Functions on SO(2) and SE(2) matrices, their Lie algebras and 2D point sets.

All functions accept any `AbstractMatrix`/vector/tuple and return `StaticArrays`.
"""
module Transforms2D

using LinearAlgebra: norm
using StaticArrays: SA, SMatrix, SVector
using ..TransformsND
using ..TransformsND: _smat, _svec

export rot2, trot2, transl2, tr2pos2, pos2tr2, xyt2tr, tr2xyt, ishom2, isrot2, trinv2,
  trnorm2

# Tolerances are given in units of eps(Float64); widen them for coarser number types.
_tolscale(::Type) = 1
_tolscale(::Type{T}) where {T<:AbstractFloat} = max(1, Float64(eps(T) / eps(Float64)))

function _checkunit(unit::Symbol)
  unit === :rad || unit === :deg ||
    throw(ArgumentError("unit must be :rad or :deg, got :$unit"))
  return nothing
end

"Convert an angle given in `unit` to radians."
_torad(θ, unit::Symbol) = (_checkunit(unit); unit === :deg ? θ * π / 180 : θ)
"Convert an angle in radians to `unit`."
_fromrad(θ, unit::Symbol) = (_checkunit(unit); unit === :deg ? θ * 180 / π : θ)

_angle(R::AbstractMatrix) = atan(R[2, 1], R[1, 1])

_badsize(T) = throw(DimensionMismatch("expected a 2×2 or 3×3 matrix, got $(size(T))"))

"""
    rot2(θ; unit = :rad)

2×2 rotation matrix for a rotation by `θ`.
"""
function rot2(θ::Real; unit::Symbol = :rad)
  α = _torad(θ, unit)
  s, c = sin(α), cos(α)
  return SA[c -s; s c]
end

"""
    trot2(θ; unit = :rad, t = (0, 0))

3×3 homogeneous transform for a rotation by `θ` and a translation `t`.
"""
trot2(θ::Real; unit::Symbol = :rad, t = (0, 0)) = rt2tr(rot2(θ; unit), t)

"""
    transl2(x, y)
    transl2(t)
    transl2(T)

Homogeneous transform for a pure translation, or the translation vector of the 3×3
transform `T`.
"""
transl2(x::Real, y::Real) = transl2((x, y))
function transl2(t)
  x, y = _svec(Val(2), t)
  o, l = zero(x), one(x)
  return SA[l o x; o l y; o o l]
end
transl2(T::AbstractMatrix) = tr2pos2(T)

"""
    tr2pos2(T)

Translation vector of a 3×3 homogeneous transform.
"""
tr2pos2(T::AbstractMatrix) = _smat(Val(3), T)[SA[1, 2], 3]

"""
    pos2tr2(x, y)
    pos2tr2(t)

Homogeneous transform for a pure translation.
"""
pos2tr2(x::Real, y::Real) = transl2((x, y))
pos2tr2(t) = transl2(_svec(Val(2), t))

"""
    xyt2tr(xyt; unit = :rad)

Homogeneous transform from a configuration vector `(x, y, θ)`. Inverse of [`tr2xyt`](@ref).
"""
function xyt2tr(xyt; unit::Symbol = :rad)
  x, y, θ = _svec(Val(3), xyt)
  return trot2(θ; unit, t = (x, y))
end

"""
    tr2xyt(T; unit = :rad)

Configuration vector `[x, y, θ]` of a homogeneous transform, with `θ` in (-π, π].
"""
function tr2xyt(T::AbstractMatrix; unit::Symbol = :rad)
  x, y = tr2pos2(T)
  return SA[x, y, _fromrad(_angle(T), unit)]
end

"""
    ishom2(T; check = false, tol = 20)

Test whether `T` is a 3×3 matrix and, if `check` is set, a valid SE(2) matrix.
"""
function ishom2(T; check::Bool = false, tol::Real = 20)
  (T isa AbstractMatrix && size(T) == (3, 3)) || return false
  check || return true
  return isrot2(t2r(T); check, tol) &&
         iszero(T[3, 1]) &&
         iszero(T[3, 2]) &&
         isone(T[3, 3])
end

"""
    isrot2(R; check = false, tol = 20)

Test whether `R` is a 2×2 matrix and, if `check` is set, a valid SO(2) matrix.
"""
function isrot2(R; check::Bool = false, tol::Real = 20)
  (R isa AbstractMatrix && size(R) == (2, 2)) || return false
  return !check || isR(R; tol = tol * _tolscale(eltype(R)))
end

"""
    trinv2(T)

Inverse of an SE(2) matrix, computed from its structure.
"""
function trinv2(T::AbstractMatrix)
  size(T) == (3, 3) || throw(DimensionMismatch("expected a 3×3 matrix, got $(size(T))"))
  R, t = tr2rt(T)
  Rt = transpose(R)
  return rt2tr(Rt, -(Rt * t))
end

"""
    trnorm2(T)

Normalise a 2×2 or 3×3 matrix that is close to SO(2) or SE(2) so that its rotation is
orthogonal. The direction of the second column and the translation are kept.
"""
function trnorm2(T::AbstractMatrix)
  if size(T) == (2, 2)
    b = _smat(Val(2), T)[:, 2]
    n = norm(b)
    iszero(n) && throw(DomainError(T, "cannot normalise a zero column"))
    x, y = b / n
    return SA[y x; -x y]
  elseif size(T) == (3, 3)
    R, t = tr2rt(T)
    return rt2tr(trnorm2(R), t)
  end
  _badsize(T)
end

end # module
