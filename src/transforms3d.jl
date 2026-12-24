"""
Functions on SO(3) and SE(3) matrices: constructors and conversions.

Angles are in radians unless `unit = :deg`. Results are `StaticArrays`.
"""
module Transforms3D

using LinearAlgebra: LinearAlgebra, cross
using StaticArrays: SA, SMatrix, SVector

using ..TransformsND
using ..TransformsND: _smat, _svec
using ..Angle
using ..Vector: unitvec

export rotx, roty, rotz, trotx, troty, trotz

_badunit(unit) = throw(ArgumentError("unit must be :rad or :deg, got $(repr(unit))"))

"Sine and cosine of an angle, exact at multiples of 90° when given in degrees."
function _sincos(θ, unit::Symbol)
  unit === :rad && return sin(θ), cos(θ)
  unit === :deg || _badunit(unit)
  return _sincosdeg(θ)
end
_sincosdeg(θ::Union{AbstractFloat,Integer,Rational}) = sincosd(θ)
_sincosdeg(θ) = (φ = deg2rad(θ); (sin(φ), cos(φ)))

"Convert angles in radians to `unit`."
function _fromrad(v, unit::Symbol)
  unit === :rad && return v
  unit === :deg || _badunit(unit)
  return map(rad2deg, v)
end

"""
    rotx(θ; unit = :rad)

3×3 matrix of a rotation by `θ` about the x-axis.
"""
function rotx(θ::Number; unit::Symbol = :rad)
  s, c = _sincos(θ, unit)
  o, l = zero(s), one(s)
  return SA[l o o; o c -s; o s c]
end

"""
    roty(θ; unit = :rad)

3×3 matrix of a rotation by `θ` about the y-axis.
"""
function roty(θ::Number; unit::Symbol = :rad)
  s, c = _sincos(θ, unit)
  o, l = zero(s), one(s)
  return SA[c o s; o l o; -s o c]
end

"""
    rotz(θ; unit = :rad)

3×3 matrix of a rotation by `θ` about the z-axis.
"""
function rotz(θ::Number; unit::Symbol = :rad)
  s, c = _sincos(θ, unit)
  o, l = zero(s), one(s)
  return SA[c -s o; s c o; o o l]
end

"""
    trotx(θ; unit = :rad, t = (0, 0, 0))

Homogeneous transform with a rotation by `θ` about the x-axis and translation `t`.
"""
trotx(θ::Number; unit::Symbol = :rad, t = SA[0, 0, 0]) = rt2tr(rotx(θ; unit), t)

"""
    troty(θ; unit = :rad, t = (0, 0, 0))

Homogeneous transform with a rotation by `θ` about the y-axis and translation `t`.
"""
troty(θ::Number; unit::Symbol = :rad, t = SA[0, 0, 0]) = rt2tr(roty(θ; unit), t)

"""
    trotz(θ; unit = :rad, t = (0, 0, 0))

Homogeneous transform with a rotation by `θ` about the z-axis and translation `t`.
"""
trotz(θ::Number; unit::Symbol = :rad, t = SA[0, 0, 0]) = rt2tr(rotz(θ; unit), t)

include("transforms3d_lie.jl")

end # module
