"""
Planar geometry: lines, line segments, polygons and ellipses.

Points are vectors or tuples; a set of points is a 2×N matrix with one point per column.
"""
module Geometry2D

using LinearAlgebra: LinearAlgebra, I, cross, det, dot, norm, tr
using StaticArrays: SA, SMatrix, SVector
using ..TransformsND: _length, homtrans

import Base: contains

export Line2,
  contains,
  distance,
  signed_distance,
  general,
  general_line,
  join_points,
  LineSegment2,
  intersect_segment,
  Polygon2,
  area,
  bbox,
  centroid,
  edges,
  intersect_line,
  intersects,
  moment,
  radius,
  vertices,
  transform,
  Ellipse,
  from_perimeter,
  from_points,
  from_polynomial,
  points,
  polygon,
  polynomial,
  radii,
  theta

"""
    Line2(a, b, c)
    Line2(v)

Line in the plane, as the homogeneous vector of `a*x + b*y + c = 0`.
"""
struct Line2{T} <: AbstractVector{T}
  a::T
  b::T
  c::T
end

Line2(a, b, c) = Line2(promote(a, b, c)...)
function Line2(v)
  length(v) == 3 || throw(DimensionMismatch("a line needs 3 elements, got $(length(v))"))
  return Line2(v[1], v[2], v[3])
end

Base.show(io::IO, l::Line2) = print(io, "Line2($(l.a), $(l.b), $(l.c))")
Base.size(::Line2) = (3,)
Base.@propagate_inbounds function Base.getindex(l::Line2, i::Int)
  @boundscheck checkbounds(l, i)
  return i == 1 ? l.a : i == 2 ? l.b : l.c
end

_vec(l::Line2) = SVector(l.a, l.b, l.c)
# Length of the line's normal: `l ⋅ p` is this times the distance from `p` to the line.
_normal(l::Line2) = hypot(l.a, l.b)

_eps(::Type{T}) where {T} = eps(float(T))

"Homogeneous 3-vector of a point given in Euclidean or homogeneous coordinates."
function _hom(p)
  length(p) in (2, 3) ||
    throw(DimensionMismatch("a 2D point needs 2 or 3 elements, got $(length(p))"))
  w = length(p) == 2 ? one(p[1]) : p[3]
  return SVector(promote(p[1], p[2], w)...)
end

"""
    join_points(p1, p2)

Line through two points, each given in Euclidean or homogeneous coordinates.
"""
function join_points(p1, p2)
  q1, q2 = _hom(p1), _hom(p2)
  l = cross(q1, q2)
  isone(q1[3]) && isone(q2[3]) || return Line2(l)
  # x₁y₂ - x₂y₁ cancels if the points are close together but far from the origin.
  return Line2(l[1], l[2], -(l[1] * q1[1] + l[2] * q1[2]))
end

"""
    general_line(m, c)

Line `y = m*x + c`. Inverse of [`general`](@ref).
"""
general_line(m::Number, c::Number) = Line2(m, -1, c)

"""
    general(l) -> (m, c)

Slope and intercept of the line `y = m*x + c`. They are not finite for a vertical line.
"""
general(l::Line2) = (-l.a / l.b, -l.c / l.b)

"""
    contains(l::Line2, p; tol = 20)

Test whether the point `p`, Euclidean or homogeneous, lies on the line. The tolerance is
in units of `eps`, relative to the size of the coordinates of `p`.
"""
function contains(l::Line2, p; tol::Real = 20)
  v = _vec(l)
  q = _hom(p)
  d = dot(v, q)
  return abs(d) ≤ tol * _eps(typeof(d)) * _normal(l) * (hypot(q[1], q[2]) + abs(q[3]))
end

"""
    intersects(l1::Line2, l2::Line2; tol = 20)

Test whether two lines meet at a point, i.e. are not parallel. The tolerance, in units of
`eps`, applies to the sine of the angle between them.
"""
function intersects(l1::Line2, l2::Line2; tol::Real = 20)
  d = l1.a * l2.b - l2.a * l1.b
  return abs(d) > tol * _eps(typeof(d)) * _normal(l1) * _normal(l2)
end

# `Base.intersect` computes a set, so the predicate of the same name stays unexported.
"Alias of [`intersects`](@ref), not to be confused with `Base.intersect`."
const intersect = intersects

"Length of the normal, which must not be zero: the line at infinity has no direction."
function _finite_normal(l::Line2)
  n = _normal(l)
  iszero(n) && throw(DomainError(l, "a line with a = b = 0 is at infinity"))
  return n
end

"""
    normalize(l::Line2)

The same line scaled so that its normal `(a, b)` has unit length. Then `dot(l, [x, y, 1])`
is the signed distance from a point to the line, see [`signed_distance`](@ref). Throws a
`DomainError` for the line at infinity, `a = b = 0`.
"""
LinearAlgebra.normalize(l::Line2) = Line2(_vec(l) / _finite_normal(l))

"""
    signed_distance(l::Line2, p)

Distance from a line to the point `p`, positive on the side its normal `(a, b)` points to.
For `join_points(p1, p2)` that is the left of the direction from `p1` to `p2`. Throws a
`DomainError` for the line at infinity.
"""
function signed_distance(l::Line2, p)
  q = _hom(p)
  return dot(_vec(l), q) / (_finite_normal(l) * q[3])
end

"""
    distance(l::Line2, p)
    distance(l1::Line2, l2::Line2; tol = 20)

Shortest distance between a line and a point, or between two lines (zero unless they are
parallel within `tol`).
"""
distance(l::Line2, p) = abs(signed_distance(l, p))
function distance(l1::Line2, l2::Line2; tol::Real = 20)
  n1, n2 = _finite_normal(l1), _finite_normal(l2)
  s = l1.a * l2.a + l1.b * l2.b < 0 ? -1 : 1
  d = abs(l1.c / n1 - s * l2.c / n2)
  return intersects(l1, l2; tol) ? zero(d) : d
end

"""
    LineSegment2(p1, p2)

Straight segment between two points, each in Euclidean or homogeneous coordinates.
"""
struct LineSegment2{T<:Real}
  p1::SVector{2,T}
  p2::SVector{2,T}
end

function LineSegment2(p1, p2)
  a, b = promote(_euclid(p1), _euclid(p2))
  return LineSegment2(a, b)
end

"Euclidean 2-vector, in floating point, of a Euclidean or homogeneous point."
function _euclid(p)
  q = _hom(p)
  return SVector(q[1] / q[3], q[2] / q[3])
end

Base.show(io::IO, s::LineSegment2) =
  print(io, "LineSegment2($(Tuple(s.p1)), $(Tuple(s.p2)))")

"Line through both ends of a segment."
Line2(s::LineSegment2) = join_points(s.p1, s.p2)

function distance(s::LineSegment2, p)
  q = _euclid(p)
  d = s.p2 - s.p1
  len² = dot(d, d)
  len² > 0 || return _length(q - s.p1)
  t = clamp(dot(q - s.p1, d) / len², 0, 1)
  return _length(q - (s.p1 + t * d))
end

# Rounding error to allow when testing whether points of this size coincide.
_slack(tol, ps::SVector{2,T}...) where {T} =
  tol * _eps(T) * (1 + maximum(p -> maximum(abs, p), ps))

"""
    contains(s::LineSegment2, p; tol = 20)

Test whether the point `p` lies on the segment, ends included.
"""
function contains(s::LineSegment2, p; tol::Real = 20)
  return distance(s, p) ≤ _slack(tol, s.p1, s.p2)
end

"""
    intersects(l::Line2, s::LineSegment2; tol = 20)

Test whether a line meets a segment, ends included.
"""
function intersects(l::Line2, s::LineSegment2; tol::Real = 20)
  z1, z2 = dot(_vec(l), _hom(s.p1)), dot(_vec(l), _hom(s.p2))
  return sign(z1) != sign(z2) || contains(l, s.p1; tol) || contains(l, s.p2; tol)
end
intersects(s::LineSegment2, l::Line2; tol::Real = 20) = intersects(l, s; tol)

"""
    intersect_segment(l::Line2, p1, p2; tol = 20)

Test whether a line meets the segment from `p1` to `p2`, ends included.
"""
intersect_segment(l::Line2, p1, p2; tol::Real = 20) =
  intersects(l, LineSegment2(p1, p2); tol)

"""
    intersects(s1::LineSegment2, s2::LineSegment2; tol = 20)

Test whether two segments have a point in common, ends included.
"""
function intersects(s1::LineSegment2, s2::LineSegment2; tol::Real = 20)
  a, b, c, d = promote(s1.p1, s1.p2, s2.p1, s2.p2)
  crossing =
    _side(a, b, c) * _side(a, b, d) < 0 && _side(c, d, a) * _side(c, d, b) < 0
  crossing && return true
  # Otherwise they can only touch at an end of one of them.
  gap = min(distance(s1, c), distance(s1, d), distance(s2, a), distance(s2, b))
  return gap ≤ _slack(tol, a, b, c, d)
end

"Sign of the side of the line `a → b` on which `p` lies: 1 is left, 0 is on the line."
function _side(a, b, p)
  u, v = b - a, p - a
  return sign(u[1] * v[2] - u[2] * v[1])
end

"""
    Polygon2(vertices; close = true)

Polygon from a 2×N matrix with one vertex per column, or from a list of points. The last
vertex is joined to the first. Use `close = false` if the last vertex already repeats the
first.
"""
struct Polygon2{T<:Real}
  vertices::Matrix{T}
  function Polygon2{T}(vertices::AbstractMatrix; close::Bool = true) where {T<:Real}
    size(vertices, 1) == 2 ||
      throw(DimensionMismatch("vertices must be a 2×N matrix, got $(size(vertices))"))
    isempty(vertices) && throw(DimensionMismatch("a polygon needs at least one vertex"))
    if !close
      vertices[:, begin] == vertices[:, end] ||
        throw(ArgumentError("close = false needs the last vertex to equal the first"))
      size(vertices, 2) > 1 && (vertices = vertices[:, begin:(end-1)])
    end
    return new{T}(vertices)
  end
end

Polygon2(vertices::AbstractMatrix{T}; close::Bool = true) where {T<:Real} =
  Polygon2{T}(vertices; close)

function Polygon2(points::AbstractVector; close::Bool = true)
  all(p -> length(p) == 2, points) ||
    throw(DimensionMismatch("every vertex must have 2 coordinates"))
  isempty(points) && throw(DimensionMismatch("a polygon needs at least one vertex"))
  # A list of mixed tuples such as [(1, 2.5), (3, 2)] has an abstract element type.
  T = mapreduce(p -> promote_type(typeof(p[1]), typeof(p[2])), promote_type, points)
  return Polygon2{T}([p[i] for i = 1:2, p in points]; close)
end

# As upstream, the count shown includes the repeated first vertex that closes the polygon.
Base.show(io::IO, p::Polygon2) =
  print(io, "Polygon2 with $(size(p.vertices, 2) + 1) vertices")
Base.length(p::Polygon2) = size(p.vertices, 2)
Base.:(==)(p::Polygon2, q::Polygon2) = p.vertices == q.vertices
Base.hash(p::Polygon2, h::UInt) = hash(p.vertices, hash(:Polygon2, h))
Base.isapprox(p::Polygon2, q::Polygon2; kw...) = isapprox(p.vertices, q.vertices; kw...)

"""
    vertices(p; unique = true)

Vertices as the columns of a 2×N matrix. With `unique = false` the first is repeated at the
end.
"""
function vertices(p::Polygon2; unique::Bool = true)
  if unique
    return p.vertices
  else
    return hcat(p.vertices, p.vertices[:, 1])
  end
end

_vertex(p::Polygon2, i) = SVector(p.vertices[1, i], p.vertices[2, i])
_segments(p::Polygon2) =
  (LineSegment2(_vertex(p, i), _vertex(p, mod1(i + 1, length(p)))) for i = 1:length(p))

"""
    moment(p, px, qy)

Moment of order `px` in x and `qy` in y, the integral of `x^px * y^qy` over the polygon. It
is positive for anticlockwise vertices and negative for clockwise ones.
"""
function moment(p::Polygon2{T}, px::Integer, qy::Integer) where {T}
  min(px, qy) ≥ 0 || throw(DomainError((px, qy), "moment orders must not be negative"))
  F = float(T)
  m = zero(F)
  x0, y0 = F.(_vertex(p, length(p)))
  for l = 1:length(p)
    x, y = F.(_vertex(p, l))
    dx, dy = x - x0, y - y0
    s = zero(F)
    for i = 0:px, j = 0:qy
      c = (-1)^(i + j) * binomial(px, i) * binomial(qy, j)
      s += c * x^(px - i) * y^(qy - j) * dx^i * dy^j / (i + j + 1)
    end
    m += (x * dy - y * dx) * s
    x0, y0 = x, y
  end
  return m / (px + qy + 2)
end

"""
    area(p)

Area, never negative. The signed area is `moment(p, 0, 0)`.
"""
area(p::Polygon2) = abs(moment(first(_centred(p)), 0, 0))

# Polygon shifted to have its first vertex at the origin, and that vertex. The terms of the
# moments of a polygon far from the origin would nearly cancel.
function _centred(p::Polygon2)
  v = float.(_vertex(p, 1))
  return Polygon2(p.vertices .- v), v
end

"""
    centroid(p)

Centre of area of a polygon.
"""
function centroid(p::Polygon2)
  q, v = _centred(p)
  return v + SVector(moment(q, 1, 0), moment(q, 0, 1)) / moment(q, 0, 0)
end

"""
    radius(p)

Largest distance from the centroid to a vertex.
"""
function radius(p::Polygon2)
  c = centroid(p)
  return maximum(norm(_vertex(p, i) - c) for i = 1:length(p))
end

"""
    bbox(p) -> [xmin, ymin, xmax, ymax]

Axis-aligned bounding box.
"""
function bbox(p::Polygon2)
  (xmin, xmax), (ymin, ymax) = extrema(p.vertices; dims = 2)
  return SVector(xmin, ymin, xmax, ymax)
end

# Even-odd rule: count the edges crossed by a ray from the point towards +x.
function _inside(p::Polygon2, point)
  inside = false
  x, y = _euclid(point)
  x0, y0 = _vertex(p, length(p))
  for i = 1:length(p)
    x1, y1 = _vertex(p, i)
    if (y1 > y) != (y0 > y) && x < (x0 - x1) * (y - y1) / (y0 - y1) + x1
      inside = !inside
    end
    x0, y0 = x1, y1
  end
  return inside
end

"""
    contains(p::Polygon2, point; radius = 0)

Test whether a point is inside the polygon, or each column of a 2×N matrix. A positive
`radius` grows the polygon by that distance and a negative one shrinks it, whatever the
order of the vertices. Points exactly on an edge may go either way if `radius` is zero.
"""
function contains(p::Polygon2, point; radius::Real = 0.0)
  inside = _inside(p, point)
  iszero(radius) && return inside
  gap = minimum(s -> distance(s, point), _segments(p))
  return radius > 0 ? inside || gap ≤ radius : inside && gap ≥ -radius
end
contains(p::Polygon2, points::AbstractMatrix; radius::Real = 0.0) =
  [contains(p, q; radius) for q in _columns(points)]

function _columns(points::AbstractMatrix)
  size(points, 1) == 2 ||
    throw(DimensionMismatch("points must be a 2×N matrix, got $(size(points))"))
  return (SVector(points[1, i], points[2, i]) for i in axes(points, 2))
end

"""
    edges(p)

Iterator over the edges, each a pair of `(x, y)` tuples.
"""
function edges(p::Polygon2)
  n = length(p)
  return ((Tuple(_vertex(p, i)), Tuple(_vertex(p, mod1(i + 1, n)))) for i = 1:n)
end

"""
    intersects(p::Polygon2, other; tol = 20)

Test whether a polygon has a point in common with a line, a segment or another polygon, or
with any element of a vector of those. Polygons are filled, so one inside the other counts,
and so does touching.
"""
intersects(p::Polygon2, l::Line2; tol::Real = 20) =
  any(s -> intersects(l, s; tol), _segments(p))
intersects(p::Polygon2, s::LineSegment2; tol::Real = 20) =
  _inside(p, s.p1) || any(e -> intersects(e, s; tol), _segments(p))
intersects(p::Polygon2, q::Polygon2; tol::Real = 20) =
  _inside(q, _vertex(p, 1)) || any(s -> intersects(p, s; tol), _segments(q))
intersects(p::Polygon2, v::AbstractVector{<:Union{Line2,LineSegment2,Polygon2}}; kw...) =
  any(x -> intersects(p, x; kw...), v)
intersects(x::Union{Line2,LineSegment2}, p::Polygon2; tol::Real = 20) =
  intersects(p, x; tol)

"""
    intersect_line(p::Polygon2, l::Line2; tol = 20)

Test whether a line meets a polygon. Same as [`intersects`](@ref).
"""
intersect_line(p::Polygon2, l::Line2; tol::Real = 20) = intersects(p, l; tol)

"""
    transform(p, T)

Polygon with every vertex transformed by the 3×3 homogeneous matrix `T`, e.g. from SE(2).
"""
function transform(p::Polygon2, T::AbstractMatrix)
  size(T) == (3, 3) || throw(DimensionMismatch("expected a 3×3 matrix, got $(size(T))"))
  return Polygon2(homtrans(T, p.vertices))
end

"""
    Ellipse(E; centre = (0, 0))
    Ellipse(radii; theta = 0, centre = (0, 0), unit = :rad)

Ellipse `(x - centre)' * E * (x - centre) = 1`, from the symmetric positive definite 2×2
matrix `E`, or from two radii with the axis of the first at angle `theta` to the x-axis. The
fields are `E` and `centre`.
"""
struct Ellipse{T<:Real}
  E::SMatrix{2,2,T,4}
  centre::SVector{2,T}
  function Ellipse{T}(E, centre) where {T<:Real}
    det(E) > 0 && E[1, 1] > 0 ||
      throw(DomainError(E, "the matrix of an ellipse must be positive definite"))
    return new{T}(E, centre)
  end
end

function Ellipse(E::AbstractMatrix{<:Real}; centre = (0, 0))
  size(E) == (2, 2) || throw(DimensionMismatch("expected a 2×2 matrix, got $(size(E))"))
  isapprox(E, transpose(E)) || throw(DomainError(E, "matrix must be symmetric"))
  length(centre) == 2 || throw(DimensionMismatch("centre must have 2 elements"))
  c = (E[1, 2] + E[2, 1]) / 2
  T = float(promote_type(eltype(E), typeof(centre[1]), typeof(centre[2])))
  return Ellipse{T}(SMatrix{2,2,T}(E[1, 1], c, c, E[2, 2]), SVector{2,T}(centre...))
end

function Ellipse(radii; theta::Real = 0, centre = (0, 0), unit::Symbol = :rad)
  length(radii) == 2 || throw(DimensionMismatch("an ellipse has 2 radii"))
  all(>(0), radii) || throw(DomainError(radii, "radii must be positive"))
  unit in (:rad, :deg) || throw(ArgumentError("unit must be :rad or :deg, got :$unit"))
  s, c = unit === :deg ? sincosd(theta) : sincos(theta)
  p, q = inv(radii[1])^2, inv(radii[2])^2
  xy = (p - q) * s * c
  return Ellipse(SA[p*c^2+q*s^2 xy; xy p*s^2+q*c^2]; centre)
end

"""
    from_polynomial(Ellipse, e; point = nothing)

Ellipse `e[1]*x^2 + e[2]*y^2 + e[3]*x*y + e[4]*x + e[5]*y + e[6] = 0`. Given only 5
coefficients, the first is taken to be one. If `point` is given the ellipse is scaled to
pass through it and the constant term is ignored. Inverse of [`polynomial`](@ref).
"""
function from_polynomial(::Type{Ellipse}, e; point = nothing)
  length(e) in (5, 6) ||
    throw(DimensionMismatch("expected 5 or 6 coefficients, got $(length(e))"))
  k = length(e) - 5
  a = k == 0 ? one(e[1]) : e[1]
  E = SA[a e[k+2]/2; e[k+2]/2 e[k+1]]
  centre = -(E \ SA[e[k+3], e[k+4]]) / 2
  s = if point === nothing
    dot(centre, E, centre) - e[k+5]
  else
    d = _euclid(point) - centre
    dot(d, E, d)
  end
  return Ellipse(E / s; centre)
end

"""
    from_points(Ellipse, p)

Ellipse with the same second moments as the points inside it, the columns of `p`.
"""
function from_points(::Type{Ellipse}, p::AbstractMatrix)
  n = size(p, 2)
  centre = sum(_columns(p)) / n
  J = sum((x - centre) * (x - centre)' for x in _columns(p)) / n
  return Ellipse(inv(4J); centre)
end

"""
    from_perimeter(Ellipse, p)

Least-squares fit of an ellipse to 5 or more points on its perimeter, the columns of `p`.
"""
function from_perimeter(::Type{Ellipse}, p::AbstractMatrix)
  size(p, 1) == 2 && size(p, 2) ≥ 5 ||
    throw(DimensionMismatch("expected a 2×N matrix with N ≥ 5, got $(size(p))"))
  # Fit about the mean, which is better conditioned for an ellipse far from the origin.
  mid = sum(_columns(p)) / size(p, 2)
  x, y = p[1, :] .- mid[1], p[2, :] .- mid[2]
  e = hcat(y .^ 2, x .* y, x, y, one.(x)) \ .-(x .^ 2)
  fit = from_polynomial(Ellipse, e)
  return Ellipse(fit.E; centre = fit.centre + mid)
end

Base.show(io::IO, e::Ellipse) = print(
  io,
  "Ellipse(radii=$(Tuple(radii(e))), centre=$(Tuple(e.centre)), theta=$(theta(e)))",
)
Base.isapprox(a::Ellipse, b::Ellipse; rtol::Real = sqrt(eps(Float64))) =
  isapprox(a.E, b.E; rtol) &&
  norm(a.centre - b.centre) ≤ rtol * max(norm(a.centre), norm(b.centre), radii(a)[2])

"""
    radii(e)

Radii of the ellipse, the smaller first. The axis of the first is at angle [`theta`](@ref).
"""
function radii(e::Ellipse)
  a, b, c = e.E[1, 1], e.E[2, 2], e.E[1, 2]
  λ = (a + b) / 2 + hypot((a - b) / 2, c)
  return SVector(sqrt(inv(λ)), sqrt(λ / det(e.E)))
end

"""
    theta(e; unit = :rad)

Angle from the x-axis to the axis of the smaller radius, in the interval [-π/2, π/2].
"""
function theta(e::Ellipse; unit::Symbol = :rad)
  unit in (:rad, :deg) || throw(ArgumentError("unit must be :rad or :deg, got :$unit"))
  θ = atan(2 * e.E[1, 2], e.E[1, 1] - e.E[2, 2]) / 2
  return unit === :deg ? rad2deg(θ) : θ
end

area(e::Ellipse) = π / sqrt(det(e.E))

"""
    polynomial(e)

Coefficients of `e₁x² + e₂y² + e₃xy + e₄x + e₅y + e₆ = 0`. Inverse of
[`from_polynomial`](@ref).
"""
function polynomial(e::Ellipse)
  g = -2 * (e.E * e.centre)
  k = dot(e.centre, e.E, e.centre) - 1
  return SVector(e.E[1, 1], e.E[2, 2], 2 * e.E[1, 2], g[1], g[2], k)
end

"""
    contains(e::Ellipse, p; tol = 20)

Test whether a point, or each column of a 2×N matrix, is inside or on the ellipse.
"""
function contains(e::Ellipse{T}, p; tol::Real = 20) where {T}
  d = _euclid(p) - e.centre
  return dot(d, e.E, d) ≤ 1 + tol * _eps(T)
end
contains(e::Ellipse, points::AbstractMatrix; tol::Real = 20) =
  [contains(e, p; tol) for p in _columns(points)]

"""
    points(e; resolution = 20)

`resolution` points around the perimeter, as the columns of a matrix. The first is not
repeated at the end.
"""
function points(e::Ellipse{T}; resolution::Integer = 20) where {T}
  resolution > 0 || throw(DomainError(resolution, "resolution must be positive"))
  # Principal square root of a 2×2 matrix, by Cayley-Hamilton.
  A = inv(e.E)
  s = sqrt(det(A))
  R = (A + s * I) / sqrt(tr(A) + 2s)
  xy = Matrix{T}(undef, 2, resolution)
  for i = 1:resolution
    sn, cs = sincospi(T(2 * (i - 1)) / resolution)
    xy[:, i] = R * SVector(cs, sn) + e.centre
  end
  return xy
end

"""
    polygon(e; resolution = 10)

Polygon approximating the ellipse. As upstream, `resolution` counts the vertex that closes
the polygon, so there are `resolution - 1` distinct ones.
"""
polygon(e::Ellipse; resolution::Integer = 10) =
  Polygon2(points(e; resolution = resolution - 1))

end  # module
