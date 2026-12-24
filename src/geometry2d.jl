"""
Planar geometry: lines, line segments and polygons.

Points are vectors or tuples; a set of points is a 2×N matrix with one point per column.
"""
module Geometry2D

using LinearAlgebra: LinearAlgebra, cross, dot, norm
using StaticArrays: SVector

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
  transform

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
join_points(p1, p2) = Line2(cross(_hom(p1), _hom(p2)))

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
  iszero(len²) && return norm(q - s.p1)
  t = clamp(dot(q - s.p1, d) / len², 0, 1)
  return norm(q - (s.p1 + t * d))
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
area(p::Polygon2) = abs(moment(p, 0, 0))

"""
    centroid(p)

Centre of area of a polygon.
"""
centroid(p::Polygon2) = SVector(moment(p, 1, 0), moment(p, 0, 1)) / moment(p, 0, 0)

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

function _point_in_polygon(point::AbstractVector, polygon::Matrix, radius::Real)
  inside = false
  n = size(polygon, 2)
  j = n

  for i = 1:n
    # Check if point is within radius of any edge
    if radius > 0
      # Get current edge points
      p1, p2 = polygon[:, i], polygon[:, j]

      # Calculate distance from point to line segment
      edge = p2 - p1
      len_sq = sum(abs2, edge)
      if len_sq != 0
        t = max(0, min(1, dot(point - p1, edge) / len_sq))
        projection = p1 + t * edge
        dist = norm(point - projection)
        if dist ≤ radius
          return true
        end
      end
    end

    # Standard odd-parity test
    if ((polygon[2, i] > point[2]) != (polygon[2, j] > point[2])) && (
      point[1] <
      (polygon[1, j] - polygon[1, i]) * (point[2] - polygon[2, i]) /
      (polygon[2, j] - polygon[2, i]) + polygon[1, i]
    )
      inside = !inside
    end
    j = i
  end

  # For negative radius, shrink the polygon
  if radius < 0 && inside
    # Check if point is at least |radius| distance from all edges
    for i = 1:n
      p1, p2 = polygon[:, i], polygon[:, mod1(i + 1, n)]
      edge = p2 - p1
      len_sq = sum(abs2, edge)
      if len_sq != 0
        t = max(0, min(1, dot(point - p1, edge) / len_sq))
        projection = p1 + t * edge
        if norm(point - projection) < abs(radius)
          return false
        end
      end
    end
  end

  return inside
end

function contains(p::Polygon2, point::AbstractVector; radius::Real = 0.0)
  return _point_in_polygon(point, vertices(p, unique = true), radius)
end

function edges(p::Polygon2)
  verts = vertices(p, unique = true)
  n = size(verts, 2)
  return ((tuple(verts[:, i]...), tuple(verts[:, mod1(i + 1, n)]...)) for i = 1:n)
end

function intersect(p::Polygon2)
  return false
end

function intersect_line(::Polygon2, ::Line2)
  return false
end

function transform(::Polygon2)
  return false
end

end  # module
