# Planes and lines in 3D.
#
# Sign convention: the moment of a line is v = w × p, for direction w and any point p on
# the line. Many texts use p × w instead, which is the negative.

import .Geometry2D: from_points

export Line3
export uw, pp, ppd, point, lam
export from_points, from_point_direction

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
    abs(dot(L.v, L.w)) <= sqrt(TransformsND._eps(eltype(L))) * _length(L.v) * _length(L.w) ||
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
  _checkable(T) && iszero(L.w) && throw(DomainError(L.w, "a line needs a nonzero direction"))
  return L
end

Line3(L::Line3) = L
Line3{T}(L::Line3) where {T<:Real} = Line3{T}(L.v, L.w, unchecked)
Base.convert(::Type{Line3{T}}, L::Line3) where {T<:Real} = Line3{T}(L)
Base.promote_rule(::Type{Line3{T}}, ::Type{Line3{S}}) where {T,S} =
  Line3{promote_type(T, S)}
Base.eltype(::Type{Line3{T}}) where {T} = T
Base.broadcastable(L::Line3) = Ref(L)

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
function from_point_direction(::Type{Line3}, p, w)
  d = TransformsND._svec(Val(3), w)
  return _checkdirection(Line3(cross(d, TransformsND._svec(Val(3), p)), d, unchecked))
end

"""
    from_points(Line3, p, q)

Line joining two points. As in the spatialmath toolboxes for Python and MATLAB, its
direction is `p - q`, from `q` to `p`.
"""
function from_points(::Type{Line3}, p, q)
  a = TransformsND._svec(Val(3), p)
  return from_point_direction(Line3, a, a - TransformsND._svec(Val(3), q))
end
