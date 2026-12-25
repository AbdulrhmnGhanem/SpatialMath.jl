# Planes and lines in 3D.
#
# Sign convention: the moment of a line is v = w × p, for direction w and any point p on
# the line. Many texts use p × w instead, which is the negative.

import Base: contains
import .Geometry2D: distance, from_points, intersects

export Line3
export uw, pp, ppd, point, lam
export from_points, from_point_direction
export issameline, isparallel
export distance, closest_to_point, closest_to_line
export side
export intersects, intersection, commonperp
export skew
export Plane3
export from_point_normal, from_line_point, from_lines
export from_planes
export intersect_plane
export intersect_volume

"""
    Line3(v, w; check = true)
    Line3(x; check = true)

Directed line in 3D in Plücker coordinates: moment `v` and direction `w`, or both stacked
as the 6-vector `x = [v; w]`. The fields are `L.v` and `L.w`, and `vec(L)` is `[v; w]`.

The moment is `v = w × p`, where `p` is any point on the line. This is the convention of
the spatialmath toolboxes for Python and MATLAB; note that many texts use `p × w`.

Neither vector needs unit length: scaling both by the same factor gives the same line. The
check requires `w ≠ 0` and `v ⟂ w`.
"""
struct Line3{T<:Real}
  v::SVector{3,T}
  w::SVector{3,T}
  Line3{T}(v, w, ::Unchecked) where {T<:Real} = new{T}(v, w)
end

function Line3(v::StaticVector{3}, w::StaticVector{3}, u::Unchecked)
  return Line3{_elt(promote_type(eltype(v), eltype(w)))}(v, w, u)
end

function Line3(v, w; check::Bool = true)
  a, b = TransformsND._svec(Val(3), v), TransformsND._svec(Val(3), w)
  L = Line3(a, b, unchecked)
  if check && _checkable(eltype(L))
    _checkdirection(L)
    tol = sqrt(TransformsND._eps(eltype(L)))
    abs(dot(L.v, L.w)) <= tol * _length(L.v) * _length(L.w) ||
      throw(DomainError((v, w), "the moment of a line must be orthogonal to its direction"))
  end
  return L
end

function Line3(x; check::Bool = true)
  a = TransformsND._svec(Val(6), x)
  return Line3(a[SA[1, 2, 3]], a[SA[4, 5, 6]]; check)
end

# Unlike `norm`, free of branches and so usable with symbolic numbers.
_length(x) = sqrt(dot(x, x))

function _checkdirection(L::Line3{T}) where {T}
  _checkable(T) &&
    iszero(L.w) &&
    throw(DomainError(L.w, "a line needs a nonzero direction"))
  return L
end

Line3(L::Line3) = L
Line3{T}(L::Line3) where {T<:Real} = Line3{T}(L.v, L.w, unchecked)
Line3{T}(args...; kwargs...) where {T<:Real} = Line3{T}(Line3(args...; kwargs...))
Base.convert(::Type{Line3{T}}, L::Line3) where {T<:Real} = Line3{T}(L)
Base.promote_rule(::Type{Line3{T}}, ::Type{Line3{S}}) where {T,S} =
  Line3{promote_type(T, S)}
Base.eltype(::Type{Line3{T}}) where {T} = T
Base.broadcastable(L::Line3) = Ref(L)
Base.copy(L::Line3) = L # immutable

"""
    vec(L::Line3)

Plücker coordinates `[v; w]`, moment first.
"""
Base.vec(L::Line3) = vcat(L.v, L.w)

Base.show(io::IO, L::Line3) = print(io, "Line3(", L.v, ", ", L.w, ")")

"""
    uw(L::Line3)

Unit vector along the line.
"""
uw(L::Line3) = L.w / _length(L.w)

"""
    pp(L::Line3)

Principal point: the point of the line closest to the origin.
"""
pp(L::Line3) = cross(L.v, L.w) / dot(L.w, L.w)

"""
    ppd(L::Line3)

Distance of the principal point, and so of the line, from the origin.
"""
ppd(L::Line3) = sqrt(dot(L.v, L.v) / dot(L.w, L.w))

"""
    point(L::Line3, λ)

Point on the line at the signed distance `λ` from the principal point, along the direction
of the line. Broadcast for several: `point.(L, λs)`. The inverse is [`lam`](@ref).
"""
point(L::Line3, λ::Real) = pp(L) + uw(L) * λ

"""
    lam(L::Line3, p)

Signed distance along the line from the principal point to the point `p`, or to its
projection if `p` is not on the line. The inverse of [`point`](@ref).
"""
lam(L::Line3, p) = dot(TransformsND._svec(Val(3), p) - pp(L), uw(L))

"""
    from_point_direction(Line3, p, w)

Line through the point `p` with direction `w`.
"""
function from_point_direction(::Type{P}, p, w) where {P<:Line3}
  d = TransformsND._svec(Val(3), w)
  L = Line3(cross(d, TransformsND._svec(Val(3), p)), d, unchecked)
  return P(_checkdirection(L))
end

"""
    from_points(Line3, p, q)

Line joining two points. As in the spatialmath toolboxes for Python and MATLAB, its
direction is `p - q`, from `q` to `p`.
"""
function from_points(::Type{P}, p, q) where {P<:Line3}
  a = TransformsND._svec(Val(3), p)
  return from_point_direction(P, a, a - TransformsND._svec(Val(3), q))
end

"""
    L1 == L2

Exact equality of the Plücker coordinates. The same line may have other coordinates: use
[`issameline`](@ref) to compare the lines themselves. Likewise `L1 ≈ L2` compares the
coordinates approximately.
"""
Base.:(==)(L1::Line3, L2::Line3) = L1.v == L2.v && L1.w == L2.w
Base.isequal(L1::Line3, L2::Line3) = isequal(L1.v, L2.v) && isequal(L1.w, L2.w)
Base.hash(L::Line3, h::UInt) = hash(L.w, hash(L.v, hash(:Line3, h)))
Base.isapprox(L1::Line3, L2::Line3; kwargs...) = isapprox(vec(L1), vec(L2); kwargs...)

# Rounding error to allow for numbers as large as `sizes`: `tol` in units of eps, relative
# to the largest of them but at least 1.
_slack3(tol, ::Type{T}, sizes...) where {T} = tol * TransformsND._eps(T) * max(1, sizes...)

"""
    issameline(L1::Line3, L2::Line3; directed = false, tol = 20)

Test whether two objects describe the same line, whatever the scale of their coordinates.
With `directed = true` they must also point the same way.
"""
function issameline(L1::Line3, L2::Line3; directed::Bool = false, tol::Real = 20)
  isparallel(L1, L2; tol) || return false
  directed && dot(L1.w, L2.w) < 0 && return false
  T = promote_type(eltype(L1), eltype(L2))
  return _length(pp(L1) - pp(L2)) <= _slack3(tol, T, ppd(L1), ppd(L2))
end

"""
    isparallel(L1::Line3, L2::Line3; tol = 20)

Test whether two lines are parallel or antiparallel. The tolerance, in units of `eps`,
applies to the sine of the angle between them.
"""
function isparallel(L1::Line3, L2::Line3; tol::Real = 20)
  s = cross(uw(L1), uw(L2))
  return _length(s) <= _slack3(tol, eltype(s))
end

"""
    distance(L::Line3, p)
    distance(L1::Line3, L2::Line3; tol = 20)

Shortest distance between a line and a point, or between two lines. Lines that are
[`isparallel`](@ref) within `tol` are treated as exactly parallel.
"""
distance(L::Line3, p) = _length(cross(TransformsND._svec(Val(3), p) - pp(L), uw(L)))
function distance(L1::Line3, L2::Line3; tol::Real = 20)
  isparallel(L1, L2; tol) && return distance(L1, pp(L2))
  n = cross(uw(L1), uw(L2))
  return abs(dot(pp(L2) - pp(L1), n)) / _length(n)
end

"""
    closest_to_point(L::Line3, x) -> (; p, d)

Point `p` of the line closest to the point `x`, and the distance `d` between them.
"""
function closest_to_point(L::Line3, x)
  q = TransformsND._svec(Val(3), x)
  p = point(L, lam(L, q))
  return (; p, d = _length(q - p))
end

"""
    closest_to_line(L1::Line3, L2::Line3; tol = 20) -> (; p, d)

Point `p` of the line `L1` closest to `L2`, and the distance `d` between the lines. Swap the
arguments for the point on `L2`. All points of parallel lines are equally close, and `p` is
then the principal point of `L1`.
"""
function closest_to_line(L1::Line3, L2::Line3; tol::Real = 20)
  d = distance(L1, L2; tol)
  isparallel(L1, L2; tol) && return (; p = pp(L1), d)
  w1, w2 = uw(L1), uw(L2)
  n = cross(w1, w2)
  return (; p = point(L1, dot(cross(pp(L2) - pp(L1), w2), n) / dot(n, n)), d)
end

"""
    contains(L::Line3, p; tol = 20)

Test whether the point `p` lies on the line. The tolerance on its distance is in units of
`eps`, relative to the size of the coordinates if that is larger than 1.
"""
function contains(L::Line3, p; tol::Real = 20)
  x = TransformsND._svec(Val(3), p)
  T = promote_type(eltype(L), eltype(x))
  return distance(L, x) <= _slack3(tol, T, _length(x), ppd(L))
end

"""
    side(L1::Line3, L2::Line3)

Plücker side operator `v1 ⋅ w2 + w1 ⋅ v2`. It is zero if the lines intersect or are
parallel, otherwise its sign tells on which side of `L1` the line `L2` passes. It equals
`(p2 - p1) ⋅ (w1 × w2)` for any points `p1` and `p2` on the lines. It is negative if `L2`
turns around `L1` by the right-hand rule, that is if the moment of `L2` about `L1` is
positive.
"""
side(L1::Line3, L2::Line3) = dot(L1.v, L2.w) + dot(L1.w, L2.v)

"""
    L1 * L2

Reciprocal product of two lines: [`side`](@ref) for unit direction vectors. Its magnitude is
the distance between the lines times the sine of the angle between them.
"""
Base.:*(L1::Line3, L2::Line3) = side(L1, L2) / (_length(L1.w) * _length(L2.w))

"""
    intersects(L1::Line3, L2::Line3; tol = 20)

Test whether two lines meet at a single point, so `false` for parallel or identical lines.
The tolerance, in units of `eps`, applies to `L1 * L2` relative to the distance of the lines
from the origin if that is larger than 1.
"""
function intersects(L1::Line3, L2::Line3; tol::Real = 20)
  isparallel(L1, L2; tol) && return false
  T = promote_type(eltype(L1), eltype(L2))
  return abs(L1 * L2) <= _slack3(tol, T, ppd(L1), ppd(L2))
end

"""
    intersection(L1::Line3, L2::Line3; tol = 20)

Point where two lines meet, or `nothing` if they do not, see [`intersects`](@ref).
"""
function intersection(L1::Line3, L2::Line3; tol::Real = 20)
  return intersects(L1, L2; tol) ? closest_to_line(L1, L2; tol).p : nothing
end

"""
    commonperp(L1::Line3, L2::Line3; tol = 20)

Line that meets both lines at right angles, with direction `w1 × w2`, or `nothing` if they
are parallel.
"""
function commonperp(L1::Line3, L2::Line3; tol::Real = 20)
  isparallel(L1, L2; tol) && return nothing
  p = closest_to_line(L1, L2; tol).p
  return from_point_direction(Line3, p, cross(uw(L1), uw(L2)))
end

"""
    skew(L::Line3)

Plücker matrix: the 4×4 skew-symmetric matrix `P * Q' - Q * P'` for homogeneous points `P`
and `Q` on the line with `w = P - Q`. Products with it can be written `L * A` and `A * L`.

`L * vec(π)` is the homogeneous point where the line meets the plane `π`. For a 3×4 camera
matrix `C`, the image of the line is the homogeneous 2D line `vex(C * L * C')`.
"""
function TransformsND.skew(L::Line3)
  v, w = L.v, L.w
  z = zero(eltype(L))
  return SA[
    z v[3] -v[2] w[1]
    -v[3] z v[1] w[2]
    v[2] -v[1] z w[3]
    -w[1] -w[2] -w[3] z
  ]
end

Base.:*(L::Line3, A::AbstractVecOrMat{<:Real}) = TransformsND.skew(L) * A
Base.:*(A::AbstractMatrix{<:Real}, L::Line3) = A * TransformsND.skew(L)

"""
    X * L

Line `L` moved by the pose `X`, an `SO3` or `SE3`: it contains `X * p` for every point
`p` of `L`.

With `v = w × p` the moment becomes `R * v + (R * w) × t`. The adjoint `Ad(X)` applies to
the opposite sign of the moment, as in a twist, so it does not transform a `Line3`.
"""
Base.:*(X::SO3, L::Line3) = Line3(X.A * L.v, X.A * L.w, unchecked)
function Base.:*(X::SE3, L::Line3)
  R, t = tr2rt(X.A)
  w = R * L.w
  return Line3(R * L.v + cross(w, t), w, unchecked)
end

"""
    Line3(S::Twist3)

Screw axis of the twist `S = [v; ω]`, with direction `ω`. A pure translation (`ω = 0`) has
no axis and is a `DomainError`.
"""
function Line3(S::Twist3)
  v, w = S.S[SA[1, 2, 3]], S.S[SA[4, 5, 6]]
  # A twist is v = p × ω + pitch * ω, and the moment of a line is ω × p.
  L = Line3(w * (dot(w, v) / dot(w, w)) - v, w, unchecked)
  return _checkdirection(L)
end

"""
    Plane3(a, b, c, d)
    Plane3(x)

Plane `a*x + b*y + c*z + d = 0` in 3D, also given by its coefficients as a 4-vector `x`. The
fields are the normal `π.n = [a, b, c]`, not necessarily of unit length, and the offset
`π.d`, so that `π.n ⋅ p + π.d = 0` for points on the plane. `vec(π)` is `[n; d]`.
"""
struct Plane3{T<:Real}
  n::SVector{3,T}
  d::T
  Plane3{T}(n, d, ::Unchecked) where {T<:Real} = new{T}(n, d)
end

function Plane3(n::StaticVector{3}, d::Real, ::Unchecked)
  T = _elt(promote_type(eltype(n), typeof(d)))
  _checkable(T) && iszero(n) && throw(DomainError(n, "a plane needs a nonzero normal"))
  return Plane3{T}(n, d, unchecked)
end

function Plane3(x)
  a = TransformsND._svec(Val(4), x)
  return Plane3(a[SA[1, 2, 3]], a[4], unchecked)
end
Plane3(a::Real, b::Real, c::Real, d::Real) = Plane3((a, b, c, d))

Plane3(π::Plane3) = π
Plane3{T}(π::Plane3) where {T<:Real} = Plane3{T}(π.n, π.d, unchecked)
Plane3{T}(args...) where {T<:Real} = Plane3{T}(Plane3(args...))
Base.convert(::Type{Plane3{T}}, π::Plane3) where {T<:Real} = Plane3{T}(π)
Base.promote_rule(::Type{Plane3{T}}, ::Type{Plane3{S}}) where {T,S} =
  Plane3{promote_type(T, S)}
Base.eltype(::Type{Plane3{T}}) where {T} = T
Base.broadcastable(π::Plane3) = Ref(π)
Base.copy(π::Plane3) = π # immutable

"""
    vec(π::Plane3)

Coefficients `[a, b, c, d]` of the plane.
"""
Base.vec(π::Plane3) = vcat(π.n, SVector(π.d))

Base.:(==)(π1::Plane3, π2::Plane3) = vec(π1) == vec(π2)
Base.isequal(π1::Plane3, π2::Plane3) = isequal(vec(π1), vec(π2))
Base.hash(π::Plane3, h::UInt) = hash(vec(π), hash(:Plane3, h))
Base.isapprox(π1::Plane3, π2::Plane3; kwargs...) = isapprox(vec(π1), vec(π2); kwargs...)

Base.show(io::IO, π::Plane3) = print(io, "Plane3(", join(repr.(vec(π)), ", "), ")")

"""
    distance(π::Plane3, p)

Shortest distance between a plane and a point.
"""
distance(π::Plane3, p) =
  abs(dot(π.n, TransformsND._svec(Val(3), p)) + π.d) / _length(π.n)

"""
    contains(π::Plane3, p; tol = 20)

Test whether the point `p` lies on the plane. The tolerance on its distance is in units of
`eps`, relative to the size of the coordinates if that is larger than 1.
"""
function contains(π::Plane3, p; tol::Real = 20)
  x = TransformsND._svec(Val(3), p)
  T = promote_type(eltype(π), eltype(x))
  return distance(π, x) <= _slack3(tol, T, _length(x), abs(π.d) / _length(π.n))
end

"""
    from_point_normal(Plane3, p, n)

Plane through the point `p` with normal `n`.
"""
function from_point_normal(::Type{P}, p, n) where {P<:Plane3}
  a = TransformsND._svec(Val(3), n)
  return P(Plane3(a, -dot(a, TransformsND._svec(Val(3), p)), unchecked))
end

"""
    from_points(Plane3, p, q, r)

Plane through three points, with normal `(q - p) × (r - p)`. Collinear points are a
`DomainError`.
"""
function from_points(::Type{P}, p, q, r) where {P<:Plane3}
  a = TransformsND._svec(Val(3), p)
  b, c = TransformsND._svec(Val(3), q) - a, TransformsND._svec(Val(3), r) - a
  return from_point_normal(P, a, _checkedcross(b, c, "the points are collinear"))
end

"Cross product of vectors that must not be parallel."
function _checkedcross(a, b, msg)
  n = cross(a, b)
  T = _elt(eltype(n))
  _checkable(T) &&
    _length(n) <= 20 * TransformsND._eps(T) * _length(a) * _length(b) &&
    throw(DomainError((a, b), msg))
  return n
end

"""
    from_line_point(Plane3, L::Line3, p)

Plane containing the line `L` and the point `p`, which must not be on the line.
"""
function from_line_point(::Type{P}, L::Line3, p) where {P<:Plane3}
  a = TransformsND._svec(Val(3), p)
  n = _checkedcross(L.w, a - pp(L), "the point is on the line")
  return P(Plane3(n, dot(L.v, a), unchecked))
end

"""
    from_lines(Plane3, L1::Line3, L2::Line3; tol = 20)

Plane containing two different lines that intersect or are parallel. For skew lines it is
the plane that contains `L1` and is parallel to `L2`. The normal is `w1 × w2`, unless the
lines are parallel within `tol`.
"""
function from_lines(
  ::Type{P},
  L1::Line3,
  L2::Line3;
  tol::Real = 20,
) where {P<:Plane3}
  isparallel(L1, L2; tol) && return from_line_point(P, L1, pp(L2))
  return P(Plane3(cross(L1.w, L2.w), dot(L1.v, L2.w), unchecked))
end

"""
    from_planes(Line3, π1::Plane3, π2::Plane3)

Line where two planes meet, with direction `n1 × n2`. Parallel planes are a `DomainError`.
"""
function from_planes(::Type{P}, π1::Plane3, π2::Plane3) where {P<:Line3}
  w = _checkedcross(π1.n, π2.n, "the planes are parallel")
  return P(Line3(π2.d * π1.n - π1.d * π2.n, w, unchecked))
end

"""
    intersection(π1::Plane3, π2::Plane3, π3::Plane3; tol = 20)

Point where three planes meet, or `nothing` if there is no such point or more than one. The
tolerance, in units of `eps`, applies to the determinant of the unit normals.
"""
function intersection(π1::Plane3, π2::Plane3, π3::Plane3; tol::Real = 20)
  a, b, c = cross(π2.n, π3.n), cross(π3.n, π1.n), cross(π1.n, π2.n)
  D = dot(π1.n, a)
  scale = _length(π1.n) * _length(π2.n) * _length(π3.n)
  abs(D) <= _slack3(tol, typeof(D)) * scale && return nothing
  return -(π1.d * a + π2.d * b + π3.d * c) / D
end

"""
    intersect_plane(L::Line3, π::Plane3; tol = 20) -> (; p, lam)

Point `p` where the line meets the plane, and its parameter `lam` on the line, such that
`p = point(L, lam)`. The result is `nothing` if they are parallel: the tolerance, in units
of `eps`, applies to the sine of the angle between them.
"""
function intersect_plane(L::Line3, π::Plane3; tol::Real = 20)
  den = dot(L.w, π.n)
  abs(den) <= _slack3(tol, typeof(den)) * _length(L.w) * _length(π.n) && return nothing
  p = (cross(L.v, π.n) - π.d * L.w) / den
  return (; p, lam = lam(L, p))
end

"""
    intersect_volume(L::Line3, bounds; tol = 20) -> (; p, lam)

Segment of the line inside the axis-aligned box `bounds = [xmin, xmax, ymin, ymax, zmin,
zmax]`, faces included. `p` holds its two end points in the direction of the line and `lam`
their parameters, such that `p[i] = point(L, lam[i])`. Both ends coincide if the line only
touches an edge or corner. The result is `nothing` if the line misses the box.
"""
function intersect_volume(L::Line3, bounds; tol::Real = 20)
  limits = TransformsND._svec(Val(6), bounds)
  T = _elt(promote_type(eltype(L), eltype(limits)))
  b = T.(limits)
  all(i -> isfinite(b[2i-1]) && isfinite(b[2i]) && b[2i-1] <= b[2i], 1:3) ||
    throw(DomainError(bounds, "expected finite limits in increasing order"))
  # Measure from the point closest to the middle of the box, to be accurate near the box
  # even if the line's principal point is far away.
  mid = SVector((b[1] + b[2]) / 2, (b[3] + b[4]) / 2, (b[5] + b[6]) / 2)
  λ0 = lam(L, mid)
  q, u = point(L, λ0), uw(L)
  slack = _slack3(tol, T, ppd(L), maximum(abs, b))
  lo, hi = T(-Inf), T(Inf)
  for i = 1:3
    if abs(u[i]) <= _slack3(tol, T)  # parallel to these two faces
      b[2i-1] - slack <= q[i] <= b[2i] + slack || return nothing
    else
      λ1, λ2 = minmax((b[2i-1] - q[i]) / u[i], (b[2i] - q[i]) / u[i])
      lo, hi = max(lo, λ1), min(hi, λ2)
    end
  end
  if lo > hi
    lo - hi <= slack || return nothing
    lo = hi = (lo + hi) / 2
  end
  return (; p = (q + u * lo, q + u * hi), lam = (λ0 + lo, λ0 + hi))
end

"""
    X * π

Plane `π` moved by the pose `X`, an `SO3` or `SE3`: it contains `X * p` for every point
`p` of `π`.
"""
Base.:*(X::SO3, π::Plane3) = Plane3(X.A * π.n, π.d, unchecked)
function Base.:*(X::SE3, π::Plane3)
  R, t = tr2rt(X.A)
  n = R * π.n
  return Plane3(n, π.d - dot(n, t), unchecked)
end
