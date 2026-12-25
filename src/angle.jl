"""
Functions on angles in radians: wrapping to a range, differences, mean and spread.
"""
module Angle

using Match: @match
using StaticArrays: StaticVector, SVector
using Statistics: mean

export wrap_0_2pi,
  wrap_mpi_pi, wrap_0_pi, wrap_mpi2_pi2, angle_wrap, angle_diff, angle_std, angle_mean,
  vector_diff

# π in the precision of `θ`. Anything that isn't a plain float (integers, dual or symbolic
# numbers) uses Float64 and relies on promotion.
_pi(::T) where {T<:AbstractFloat} = T(π)
_pi(::Real) = Float64(π)

"""
    wrap_0_2pi(θ)

Wrap an angle, or each angle in a collection, to the range [0, 2π).
"""
wrap_0_2pi(θ) = _wrap_0_2pi.(θ)
_wrap_0_2pi(θ::Union{Integer,Rational}) = _wrap_0_2pi(float(θ))
# Rounding can make the result slightly negative for large θ, or 2π for tiny negative θ.
function _wrap_0_2pi(θ::AbstractFloat)
  y = _wrap_2pi(θ)
  return y < 0 || y >= 2 * _pi(θ) ? zero(θ) : y
end
_wrap_0_2pi(θ::Real) = _wrap_2pi(θ)
_wrap_2pi(θ) = θ - 2 * _pi(θ) * floor(θ / (2 * _pi(θ)))

"""
    wrap_mpi_pi(θ)

Wrap an angle, or each angle in a collection, to the range [-π, π).
"""
wrap_mpi_pi(θ) = _wrap_mpi_pi.(θ)
_wrap_mpi_pi(θ::Real) = mod(θ + _pi(θ), 2 * _pi(θ)) - _pi(θ)

"""
    wrap_0_pi(θ)

Fold an angle of colatitude, or each angle in a collection, to the range [0, π].
"""
wrap_0_pi(θ) = _wrap_0_pi.(θ)
function _wrap_0_pi(θ::Real)
  θ = abs(θ)
  p = _pi(θ)
  n = floor(θ / p)
  y = ifelse(mod(n, 2) == 0, θ - n * p, (n + 1) * p - θ)
  # Rounding for large θ can put y just outside the range.
  return clamp(y, zero(p), p)
end

"""
    wrap_mpi2_pi2(θ)

Fold an angle of latitude, or each angle in a collection, to the range [-π/2, π/2].
"""
wrap_mpi2_pi2(θ) = _wrap_mpi2_pi2.(θ)
function _wrap_mpi2_pi2(θ::Real)
  p = _pi(θ)
  θ = θ - 2p * round(θ / 2p)
  return ifelse(abs(θ) <= p / 2, θ, copysign(p, θ) - θ)
end

"""
    angle_wrap(θ; mode = :mpi2pi)

Wrap angles to the range selected by `mode`:

| mode        | range        | function                |
|:------------|:-------------|:------------------------|
| `:mpi2pi`   | [-π, π)      | [`wrap_mpi_pi`](@ref)   |
| `:zero22pi` | [0, 2π)      | [`wrap_0_2pi`](@ref)    |
| `:zero2pi`  | [0, π]       | [`wrap_0_pi`](@ref)     |
| `:mpi22pi2` | [-π/2, π/2]  | [`wrap_mpi2_pi2`](@ref) |
"""
function angle_wrap(θ; mode = :mpi2pi)
  @match mode begin
    :mpi2pi => wrap_mpi_pi(θ)
    :zero2pi => wrap_0_pi(θ)
    :zero22pi => wrap_0_2pi(θ)
    :mpi22pi2 => wrap_mpi2_pi2(θ)
    _ => throw(ArgumentError("Invalid mode: $mode"))
  end
end

"""
    angle_diff(a, b)
    angle_diff(a)

Difference `a - b` of angles, wrapped to the range [-π, π). Broadcasts over collections.
With one argument, just wrap it.
"""
angle_diff(a, b) = wrap_mpi_pi(a .- b)
angle_diff(a) = wrap_mpi_pi(a)

"""
    vector_diff(v1, v2, mode)

Difference `v1 - v2` of vectors whose elements may be angles. `mode` gives the kind of each
element, as a string such as `"rrc"` or a tuple of symbols such as `(:r, :r, :c)`:

| mode | element                                |
|:-----|:---------------------------------------|
| `r`  | real number, not wrapped               |
| `c`  | angle on a circle, wrapped to [-π, π)  |
| `C`  | angle on a circle, wrapped to [0, 2π)  |
| `l`  | latitude angle, folded to [-π/2, π/2]  |
| `L`  | colatitude angle, folded to [0, π]     |
"""
function vector_diff(v1, v2, mode)
  v = _vector(v1) - _vector(v2)
  length(mode) == length(v) ||
    throw(DimensionMismatch("got $(length(mode)) modes for $(length(v)) elements"))
  return _wrap_as.(v, _modes(mode, v))
end

_vector(v::Tuple) = SVector(promote(v...))
_vector(v) = v

_modes(mode, v) = mode
_modes(mode::AbstractString, v) = collect(mode)
_modes(mode::AbstractString, ::StaticVector{N}) where {N} = NTuple{N,Char}(mode)

_wrap_as(x, m::Symbol) = _wrap_as(x, _mode_char(m))
_wrap_as(x::Union{Integer,Rational}, m::Char) = _wrap_as(float(x), m)
function _wrap_as(x, m::Char)
  m == 'r' && return x
  m == 'c' && return _wrap_mpi_pi(x)
  m == 'C' && return _wrap_0_2pi(x)
  m == 'l' && return _wrap_mpi2_pi2(x)
  m == 'L' && return _wrap_0_pi(x)
  throw(ArgumentError("invalid mode '$m', use one of r, c, C, l, L"))
end

function _mode_char(m::Symbol)
  m === :r && return 'r'
  m === :c && return 'c'
  m === :C && return 'C'
  m === :l && return 'l'
  m === :L && return 'L'
  throw(ArgumentError("invalid mode :$m, use one of :r, :c, :C, :l, :L"))
end

"""
    angle_std(Θ)

Circular standard deviation of a collection of angles.
"""
function angle_std(Θ)
  R = hypot(_mean(cos, Θ), _mean(sin, Θ))
  # Rounding can make R slightly larger than 1 when all the angles are equal.
  return sqrt(max(zero(R), -2 * log(R)))
end

"""
    angle_mean(Θ)

Circular mean of a collection of angles, in the range [-π, π].
"""
angle_mean(Θ) = atan(_mean(sin, Θ), _mean(cos, Θ))

# Unlike `mean(f, Θ)`, give NaN rather than an error if there are no angles.
_mean(f, Θ) = isempty(Θ) ? oftype(f(zero(eltype(Θ))), NaN) : mean(f, Θ)

end # module
