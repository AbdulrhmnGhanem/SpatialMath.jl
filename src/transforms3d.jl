"""
Functions on SO(3) and SE(3) matrices: constructors and conversions.

Angles are in radians unless `unit = :deg`. Results are `StaticArrays`.
"""
module Transforms3D

using LinearAlgebra: LinearAlgebra, cross
using Printf: Printf
using StaticArrays: SA, SMatrix, SVector

using ..TransformsND
using ..TransformsND: _length, _smat, _svec
using ..Angle
using ..Vectors: unitvec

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

export transl

"""
    transl(x, y, z)
    transl(t)

Homogeneous transform of a pure translation. Integers are converted to floating point.

    transl(T)

Translation vector of the 4×4 homogeneous transform `T`.
"""
transl(x::Number, y::Number, z::Number) = transl(SVector(promote(x, y, z)))
function transl(t)
  v = _floatvec(_svec(Val(3), t))
  o, l = zero(eltype(v)), one(eltype(v))
  return rt2tr(SA[l o o; o l o; o o l], v)
end
transl(T::AbstractMatrix) = last(tr2rt(_smat(Val(4), T)))

_floatvec(v::SVector{N,<:Integer}) where {N} = float.(v)
_floatvec(v::SVector) = v

export trscale

"""
    trscale(s)
    trscale(sx, sy, sz)

Homogeneous transform of a pure scaling, `diag(sx, sy, sz, 1)`. `s` is a uniform scale
factor or a 3-vector. The result does not belong to SE(3) unless all factors are one.
"""
trscale(sx::Number, sy::Number, sz::Number) = trscale(SVector(promote(sx, sy, sz)))
trscale(s::Number) = trscale(s, s, s)
function trscale(s)
  x, y, z = _floatvec(_svec(Val(3), s))
  o = zero(x)
  return r2t(SA[x o o; o y o; o o z])
end

export trchain

"""
    trchain(steps::Pair{Symbol}...; unit = :rad)

Product of elementary transforms, each given as `axis => value` where the axis is `:Rx`,
`:Ry`, `:Rz`, `:Tx`, `:Ty` or `:Tz`. `unit` applies to the rotation angles. For example,
`trchain(:Rx => θ, :Tz => d)` is `trotx(θ) * transl(0, 0, d)`.
"""
trchain(steps::Pair{Symbol}...; unit::Symbol = :rad) =
  prod(step -> _elementary(step, unit), steps)
trchain(; unit::Symbol = :rad) = transl(0, 0, 0)

function _elementary((axis, x)::Pair{Symbol}, unit::Symbol)
  axis === :Rx && return trotx(x; unit)
  axis === :Ry && return troty(x; unit)
  axis === :Rz && return trotz(x; unit)
  axis === :Tx && return transl(x, 0, 0)
  axis === :Ty && return transl(0, x, 0)
  axis === :Tz && return transl(0, 0, x)
  throw(ArgumentError("unknown elementary transform: $(repr(axis))"))
end

export ishom, isrot

"""
    ishom(T; check = false, tol = 20)

Test whether `T` is a 4×4 matrix and, if `check` is set, a valid SE(3) matrix.
"""
function ishom(T; check::Bool = false, tol::Real = 20)
  (T isa AbstractMatrix && size(T) == (4, 4)) || return false
  check || return true
  A = _smat(Val(4), T)
  return isR(t2r(A); tol) && A[4, :] == SA[0, 0, 0, 1]
end

"""
    isrot(R; check = false, tol = 20)

Test whether `R` is a 3×3 matrix and, if `check` is set, a valid SO(3) matrix.
"""
function isrot(R; check::Bool = false, tol::Real = 20)
  (R isa AbstractMatrix && size(R) == (3, 3)) || return false
  return !check || isR(_smat(Val(3), R); tol)
end

"Rotation matrix of a 3×3 or 4×4 matrix, optionally validated."
function _rotpart(T::AbstractMatrix; check::Bool, tol::Real)
  R = size(T) == (4, 4) ? t2r(T) : _smat(Val(3), T)
  check && !isrot(R; check, tol) && throw(DomainError(T, "not a valid SO(3) matrix"))
  return R
end

export rpy2r, rpy2tr

"Canonical axis order of roll-pitch-yaw angles, resolving the aliases."
function _rpyorder(order::Symbol)
  order in (:zyx, :vehicle) && return :zyx
  order in (:xyz, :arm) && return :xyz
  order in (:yxz, :camera) && return :yxz
  throw(ArgumentError("order must be :zyx, :xyz or :yxz, got $(repr(order))"))
end

"""
    rpy2r(roll, pitch, yaw; unit = :rad, order = :zyx)
    rpy2r(rpy; unit = :rad, order = :zyx)

Rotation matrix from roll-pitch-yaw angles. The rotation is composed as

- `:zyx` or `:vehicle`: `rotz(yaw) * roty(pitch) * rotx(roll)`
- `:xyz` or `:arm`: `rotx(yaw) * roty(pitch) * rotz(roll)`
- `:yxz` or `:camera`: `roty(yaw) * rotx(pitch) * rotz(roll)`
"""
function rpy2r(
  roll::Number,
  pitch::Number,
  yaw::Number;
  unit::Symbol = :rad,
  order::Symbol = :zyx,
)
  seq = _rpyorder(order)
  if seq === :zyx
    return rotz(yaw; unit) * roty(pitch; unit) * rotx(roll; unit)
  elseif seq === :xyz
    return rotx(yaw; unit) * roty(pitch; unit) * rotz(roll; unit)
  else
    return roty(yaw; unit) * rotx(pitch; unit) * rotz(roll; unit)
  end
end
rpy2r(rpy; unit::Symbol = :rad, order::Symbol = :zyx) =
  rpy2r(_svec(Val(3), rpy)...; unit, order)

"""
    rpy2tr(roll, pitch, yaw; unit = :rad, order = :zyx)
    rpy2tr(rpy; unit = :rad, order = :zyx)

Homogeneous transform from roll-pitch-yaw angles, see [`rpy2r`](@ref).
"""
rpy2tr(
  roll::Number,
  pitch::Number,
  yaw::Number;
  unit::Symbol = :rad,
  order::Symbol = :zyx,
) = r2t(rpy2r(roll, pitch, yaw; unit, order))
rpy2tr(rpy; unit::Symbol = :rad, order::Symbol = :zyx) = r2t(rpy2r(rpy; unit, order))

export eul2r, eul2tr

"""
    eul2r(φ, θ, ψ; unit = :rad)
    eul2r(eul; unit = :rad)

Rotation matrix from ZYZ Euler angles: `rotz(φ) * roty(θ) * rotz(ψ)`.
"""
eul2r(φ::Number, θ::Number, ψ::Number; unit::Symbol = :rad) =
  rotz(φ; unit) * roty(θ; unit) * rotz(ψ; unit)
eul2r(eul; unit::Symbol = :rad) = eul2r(_svec(Val(3), eul)...; unit)

"""
    eul2tr(φ, θ, ψ; unit = :rad)
    eul2tr(eul; unit = :rad)

Homogeneous transform from ZYZ Euler angles, see [`eul2r`](@ref).
"""
eul2tr(φ::Number, θ::Number, ψ::Number; unit::Symbol = :rad) = r2t(eul2r(φ, θ, ψ; unit))
eul2tr(eul; unit::Symbol = :rad) = r2t(eul2r(eul; unit))

export oa2r, oa2tr

"""
    oa2r(o, a)

Rotation matrix from the orientation vector `o` and approach vector `a`, which become the
y- and z-axes of the rotated frame. Only the direction of `a` is kept exactly: `o` is
adjusted within the plane of both vectors to be orthogonal to it.
"""
function oa2r(o, a)
  av = _svec(Val(3), a)
  n = cross(_svec(Val(3), o), av)
  iszero(n) && throw(DomainError((o, a), "vectors must be nonzero and not parallel"))
  return hcat(unitvec(n), unitvec(cross(av, n)), unitvec(av))
end

"""
    oa2tr(o, a)

Homogeneous transform from orientation and approach vectors, see [`oa2r`](@ref).
"""
oa2tr(o, a) = r2t(oa2r(o, a))

export tr2eul

"""
    tr2eul(T; unit = :rad, flip = false, check = false, tol = 20)

ZYZ Euler angles `[φ, θ, ψ]` of an SO(3) or SE(3) matrix. By default `θ ≥ 0`; `flip`
selects the other solution, with `θ ≤ 0`. At the singularity, where `sin(θ)` is within
`tol` eps of zero, `φ` is set to zero.
"""
function tr2eul(
  T::AbstractMatrix;
  unit::Symbol = :rad,
  flip::Bool = false,
  check::Bool = false,
  tol::Real = 20,
)
  R = _rotpart(T; check, tol)
  x, y = R[1, 3], R[2, 3]
  δ = tol * eps(float(eltype(R)))
  if abs(x) < δ && abs(y) < δ
    φ = zero(atan(y, x))
    # The sign of x is only noise, but decides between θ = π and -π.
    sθ = flip ? -abs(x) : abs(x)
  else
    φ = flip ? atan(-y, -x) : atan(y, x)
    sθ = cos(φ) * x + sin(φ) * y
  end
  # Given φ, the other two angles are well conditioned everywhere.
  s, c = sincos(φ)
  θ = atan(sθ, R[3, 3])
  ψ = atan(c * R[2, 1] - s * R[1, 1], c * R[2, 2] - s * R[1, 2])
  return _fromrad(SA[φ, θ, ψ], unit)
end

export tr2rpy

"""
    tr2rpy(T; unit = :rad, order = :zyx, check = false, tol = 20)

Roll-pitch-yaw angles `[roll, pitch, yaw]` of an SO(3) or SE(3) matrix, with pitch in
[-π/2, π/2]. See [`rpy2r`](@ref) for `order`. At the singularity, where `cos(pitch)` is
within `tol` eps of zero, roll is set to zero.
"""
function tr2rpy(
  T::AbstractMatrix;
  unit::Symbol = :rad,
  order::Symbol = :zyx,
  check::Bool = false,
  tol::Real = 20,
)
  seq = _rpyorder(order)
  R = _rotpart(T; check, tol)
  # Roll comes from the row holding only sin(pitch) and cos(pitch) terms. Yaw then follows
  # from R * R_roll', which keeps it well conditioned even close to the singularity.
  # Writing `0 - x` rather than `-x` avoids negative zeros, hence angles of -π for π.
  if seq === :zyx
    roll, pitch, s, c = _rollpitch(R[3, 2], R[3, 3], 0 - R[3, 1], tol)
    yaw = atan(s * R[1, 3] - c * R[1, 2], c * R[2, 2] - s * R[2, 3])
  elseif seq === :xyz
    roll, pitch, s, c = _rollpitch(0 - R[1, 2], R[1, 1], R[1, 3], tol)
    yaw = atan(s * R[3, 1] + c * R[3, 2], s * R[2, 1] + c * R[2, 2])
  else
    roll, pitch, s, c = _rollpitch(R[2, 1], R[2, 2], 0 - R[2, 3], tol)
    yaw = atan(s * R[3, 2] - c * R[3, 1], c * R[1, 1] - s * R[1, 2])
  end
  return _fromrad(SA[roll, pitch, yaw], unit)
end

"""
Roll and pitch, plus sine and cosine of roll, from `y = sin(roll) * cos(pitch)`,
`x = cos(roll) * cos(pitch)` and `sp = sin(pitch)`.
"""
function _rollpitch(y, x, sp, tol)
  cp = hypot(x, y)
  if cp < tol * eps(typeof(cp))
    # The derivatives of `cp` are undefined here, so leave it out.
    pitch = atan(sp, zero(cp))
    return zero(pitch), pitch, zero(pitch), one(pitch)
  end
  roll = atan(y, x)
  s, c = sincos(roll)
  return roll, atan(sp, cp), s, c
end

export r2x, x2r

const _REP_XYZ = (Symbol("rpy/xyz"), :rpy_xyz, :arm)
const _REP_ZYX = (Symbol("rpy/zyx"), :rpy_zyx, :vehicle)
const _REP_YXZ = (Symbol("rpy/yxz"), :rpy_yxz, :camera)

"""
Canonical name of a rotational representation: `:xyz`, `:zyx`, `:yxz`, `:eul` or `:exp`.
"""
function _representation(rep::Union{Symbol,AbstractString})
  r = Symbol(rep)
  r in _REP_XYZ && return :xyz
  r in _REP_ZYX && return :zyx
  r in _REP_YXZ && return :yxz
  (r === :eul || r === :exp) && return r
  throw(ArgumentError("unknown representation: $rep"))
end

"""
    r2x(R; representation = "rpy/xyz")

Convert an SO(3) matrix to a minimal rotational representation, a 3-vector. The
representation is a string or `Symbol`:

- `"rpy/xyz"`, `:rpy_xyz` or `:arm`: roll-pitch-yaw angles in XYZ order
- `"rpy/zyx"`, `:rpy_zyx` or `:vehicle`: roll-pitch-yaw angles in ZYX order
- `"rpy/yxz"`, `:rpy_yxz` or `:camera`: roll-pitch-yaw angles in YXZ order
- `"eul"` or `:eul`: ZYZ Euler angles
- `"exp"` or `:exp`: exponential coordinates (Euler vector)
"""
function r2x(R::AbstractMatrix; representation::Union{Symbol,AbstractString} = :rpy_xyz)
  rep = _representation(representation)
  rep === :eul && return tr2eul(R)
  rep === :exp && return trlog(_smat(Val(3), R); twist = true)
  return tr2rpy(R; order = rep)
end

"""
    x2r(x; representation = "rpy/xyz")

SO(3) matrix from a minimal rotational representation. Inverse of [`r2x`](@ref).
"""
function x2r(x; representation::Union{Symbol,AbstractString} = :rpy_xyz)
  rep = _representation(representation)
  v = _svec(Val(3), x)
  rep === :eul && return eul2r(v)
  rep === :exp && return exp2r(v)
  return rpy2r(v; order = rep)
end

export tr2x, x2tr

"""
    tr2x(T; representation = "rpy/xyz")

Convert an SE(3) matrix to a 6-vector: translation followed by the rotational
representation given by [`r2x`](@ref).
"""
function tr2x(T::AbstractMatrix; representation::Union{Symbol,AbstractString} = :rpy_xyz)
  R, t = tr2rt(_smat(Val(4), T))
  return vcat(t, r2x(R; representation))
end

"""
    x2tr(x; representation = "rpy/xyz")

SE(3) matrix from a 6-vector. Inverse of [`tr2x`](@ref).
"""
function x2tr(x; representation::Union{Symbol,AbstractString} = :rpy_xyz)
  v = _svec(Val(6), x)
  return rt2tr(x2r(v[SA[4, 5, 6]]; representation), v[SA[1, 2, 3]])
end

export tr2str

"""
    tr2str(T; orient = "rpy/zyx", label = "", fmt = "%.3g", degsym = true, unit = :deg)

Compact single-line string for an SO(3) or SE(3) matrix. `orient` is `"rpy/zyx"`,
`"rpy/xyz"`, `"rpy/yxz"` (or an alias, see [`r2x`](@ref)), `"rpy"`, `"eul"` or `"angvec"`,
as a string or `Symbol`. `fmt` is the `Printf` format of each number, and `degsym` appends
a degree symbol to angles in degrees.
"""
function tr2str(
  T::AbstractMatrix;
  orient::Union{Symbol,AbstractString} = "rpy/zyx",
  label::AbstractString = "",
  fmt::AbstractString = "%.3g",
  degsym::Bool = true,
  unit::Symbol = :deg,
)
  f = Printf.Format(fmt)
  deg = degsym && unit === :deg ? "°" : ""
  s = isempty(label) ? "" : "$label: "
  if ishom(T)
    s *= "t = $(_vec2str(f, transl(T)));"
  end
  if Symbol(orient) === :angvec
    θ, v = tr2angvec(T; unit)
    iszero(θ) && return s * " R = nil"
    return s * " angvec = ($(Printf.format(f, θ))$deg | $(_vec2str(f, v)))"
  elseif Symbol(orient) === :eul
    return s * " eul = " * _vec2str(f, tr2eul(T; unit), deg)
  elseif Symbol(orient) === :rpy
    return s * " rpy = " * _vec2str(f, tr2rpy(T; unit), deg)
  end
  order = _representation(orient)
  order === :exp && throw(ArgumentError("unknown orientation format: $orient"))
  return s * " rpy/$order = " * _vec2str(f, tr2rpy(T; unit, order), deg)
end

"Format the elements of `v`, showing tiny values as zero."
_vec2str(f, v, suffix = "") =
  join((Printf.format(f, abs(x) > 1e-6 ? x : zero(x)) * suffix for x in v), ", ")

export trprint

"""
    trprint([io = stdout], T; kwargs...)

Print an SO(3) or SE(3) matrix on a single line. Keywords are those of [`tr2str`](@ref).
"""
trprint(io::IO, T::AbstractMatrix; kwargs...) = println(io, tr2str(T; kwargs...))
trprint(T::AbstractMatrix; kwargs...) = trprint(stdout, T; kwargs...)

include("transforms3d_lie.jl")

end # module
