# Points of geometric shapes and coordinate frames, for use with any plotting package.
# This file draws nothing: the recipes for Plots.jl are in ext/SpatialMathRecipesBaseExt.jl.

export circle, arc

"Points `f(φ)` at `n` angles evenly spread from `φ0`, optionally repeating the first."
function _around(f, ::Type{T}, φ0, n::Integer, closed::Bool) where {T}
  n ≥ 3 || throw(ArgumentError("resolution must be at least 3, got $n"))
  points = [f(φ0 + 2 * T(π) * k / n) for k = 0:(n-1)]
  closed && push!(points, first(points))
  return stack(points)
end

"""
    circle(centre = (0, 0), radius = 1; resolution = 50, closed = false)

`resolution` points on a circle, as the columns of a matrix. With `closed` the first point
is repeated at the end. A 3-element `centre` gives 3D points at constant z.
"""
function circle(centre = (0, 0), radius::Real = 1; resolution = 50, closed::Bool = false)
  length(centre) in (2, 3) ||
    throw(DimensionMismatch("centre needs 2 or 3 elements, got $(length(centre))"))
  c = TransformsND._svec(Val(length(centre)), centre)
  T = _elt(promote_type(eltype(c), typeof(radius)))
  return _around(T, zero(T), resolution, closed) do φ
    s, co = sincos(φ)
    return c + radius * _pad(c, co, s)
  end
end

_pad(::StaticVector{2}, x, y) = SA[x, y]
_pad(::StaticVector{3}, x, y) = SA[x, y, zero(x)]

"""
    arc(centre, radius, θ1, θ2; resolution = 50, unit = :rad)

`resolution` points, both ends included, on the arc of a circle from angle `θ1` to `θ2`.
The arc is anticlockwise if `θ2 > θ1` and clockwise otherwise.
"""
function arc(centre, radius::Real, θ1::Real, θ2::Real; resolution = 50, unit = :rad)
  unit in (:rad, :deg) || throw(ArgumentError("unit must be :rad or :deg, got $unit"))
  resolution ≥ 2 || throw(ArgumentError("resolution must be at least 2, got $resolution"))
  c = TransformsND._svec(Val(2), centre)
  a, b = unit === :deg ? deg2rad.((θ1, θ2)) : (θ1, θ2)
  return stack(0:(resolution-1)) do k
    s, co = sincos(a + (b - a) * k / (resolution - 1))
    return c + radius * SA[co, s]
  end
end
