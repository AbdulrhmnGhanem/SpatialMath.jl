# Points of geometric shapes and coordinate frames, for use with any plotting package.
# This file draws nothing: the recipes for Plots.jl are in ext/SpatialMathRecipesBaseExt.jl.

export circle, arc, box, ellipse
export sphere, ellipsoid, cylinder, cone, cuboid, CUBOID_EDGES, CUBOID_FACES
export frame_axes, pose_sequence, expand_dims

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

"""
    box(; closed = false, kwargs...)

Corners of an axis-aligned box as the columns of a 2×4 matrix, anticlockwise from the
bottom left. With `closed` the first corner is repeated at the end. Give one of

- `lbrt`, `lrbt` or `ltrb`: the left, bottom, right and top edges in that order
- `lbwh`: left and bottom edges, width and height
- two opposite corners: `lb` and `rt`, or `lt` and `rb`
- `wh`, a pair or a scalar for a square, with one corner or the `centre`
"""
function box(;
  lbrt = nothing,
  lrbt = nothing,
  ltrb = nothing,
  lbwh = nothing,
  lb = nothing,
  lt = nothing,
  rb = nothing,
  rt = nothing,
  centre = nothing,
  wh = nothing,
  closed::Bool = false,
)
  l, b, w, h = if !isnothing(lbrt)
    _edges(lbrt[1], lbrt[2], lbrt[3], lbrt[4])
  elseif !isnothing(lrbt)
    _edges(lrbt[1], lrbt[3], lrbt[2], lrbt[4])
  elseif !isnothing(ltrb)
    _edges(ltrb[1], ltrb[4], ltrb[3], ltrb[2])
  elseif !isnothing(lbwh)
    lbwh
  elseif !isnothing(wh)
    w, h = wh isa Real ? (wh, wh) : wh
    if !isnothing(centre)
      (centre[1] - w / 2, centre[2] - h / 2, w, h)
    elseif !isnothing(lb)
      (lb[1], lb[2], w, h)
    elseif !isnothing(lt)
      (lt[1], lt[2] - h, w, h)
    elseif !isnothing(rb)
      (rb[1] - w, rb[2], w, h)
    elseif !isnothing(rt)
      (rt[1] - w, rt[2] - h, w, h)
    else
      throw(ArgumentError("wh needs a corner or the centre of the box"))
    end
  elseif !isnothing(lb) && !isnothing(rt)
    _edges(lb[1], lb[2], rt[1], rt[2])
  elseif !isnothing(lt) && !isnothing(rb)
    _edges(lt[1], rb[2], rb[1], lt[2])
  else
    throw(ArgumentError("insufficient parameters to compute a box"))
  end
  w ≥ 0 || throw(DomainError(w, "box width must not be negative"))
  h ≥ 0 || throw(DomainError(h, "box height must not be negative"))
  corners = [l l+w l+w l; b b b+h b+h]
  return closed ? hcat(corners, corners[:, 1]) : corners
end

_edges(l, b, r, t) = (l, b, r - l, t - b)

"""
    _chi2_radius(N, p)

Square root of the `p` quantile of the χ² distribution with `N` = 2 or 3 degrees of freedom:
the size in standard deviations of the region holding a fraction `p` of an `N`-D Gaussian.
"""
function _chi2_radius(N::Integer, p::Real)
  0 < p < 1 || throw(DomainError(p, "confidence must be between 0 and 1"))
  N == 2 && return sqrt(-2 * log1p(-p))
  # Newton's method on the CDF. Starting at its inflection point, x = 1, the iteration
  # approaches the root monotonically from one side.
  x = one(float(p))
  for _ = 1:200
    step = (_chi2_cdf3(x) - p) / (sqrt(x / (2 * oftype(x, π))) * exp(-x / 2))
    x -= step
    abs(step) ≤ 4 * eps(x) && break
  end
  return sqrt(x)
end

"CDF of the χ² distribution with 3 degrees of freedom, as a series of positive terms."
function _chi2_cdf3(x::Real)
  term = total = one(x)
  n = 0
  while term > eps(total) / 4
    n += 1
    term *= x / (2n + 3)
    total += term
  end
  return sqrt(2 * x / oftype(x, π)) * exp(-x / 2) * x / 3 * total
end

"Symmetric square root of the shape matrix of an ellipse or ellipsoid."
function _shape_root(E::StaticMatrix{N,N,T}, inverted::Bool) where {N,T}
  F = LinearAlgebra.eigen(LinearAlgebra.Symmetric((E + E') / 2))
  λ = F.values
  if _checkable(T)
    rtol = sqrt(eps(eltype(λ)))
    norm(E - E') ≤ rtol * norm(E) || throw(DomainError(E, "matrix must be symmetric"))
    # A singular E⁻¹ is fine: it describes a flattened ellipse.
    if inverted ? minimum(λ) < -rtol * maximum(abs, λ) : minimum(λ) ≤ 0
      throw(DomainError(E, "matrix must be positive definite"))
    end
  end
  r = inverted ? sqrt.(max.(λ, 0)) : inv.(sqrt.(λ))
  return F.vectors * (r .* F.vectors')
end

"""
    ellipse(E, centre = (0, 0); scale = 1, confidence = nothing, resolution = 40,
            inverted = false, closed = false)

`resolution` points on the ellipse `xᵀ E x = scale²`, as the columns of a matrix. With
`closed` the first point is repeated at the end.

Use `inverted` if the matrix given is already `E⁻¹`, for example a covariance matrix. Then
`confidence`, between 0 and 1, sizes the ellipse to hold that fraction of the distribution.
"""
function ellipse(
  E::AbstractMatrix,
  centre = (0, 0);
  scale::Real = 1,
  confidence::Union{Nothing,Real} = nothing,
  resolution = 40,
  inverted::Bool = false,
  closed::Bool = false,
)
  A = _shape_root(TransformsND._smat(Val(2), E), inverted)
  c = TransformsND._svec(Val(2), centre)
  s = isnothing(confidence) ? scale : scale * _chi2_radius(2, confidence)
  T = eltype(A)
  return _around(T, zero(T), resolution, closed) do φ
    y, x = sincos(φ)
    return c + s * (A * SA[x, y])
  end
end

"""
    _revolve(profile, T, centre, pose, n)

Surface of revolution about the z-axis from `(radius, z)` pairs, moved to `centre` and then
by `pose`. Returns `(X, Y, Z)` with one row per pair and `n` columns around the axis.
"""
function _revolve(profile, ::Type{T}, centre, pose, n::Integer) where {T}
  c = TransformsND._svec(Val(3), centre)
  n ≥ 4 || throw(ArgumentError("resolution must be at least 4, got $n"))
  P = [
    begin
      s, co = sincos(-T(π) + 2 * T(π) * k / (n - 1))
      _move(pose, c + SA[r*co, r*s, z])
    end for (r, z) in profile, k = 0:(n-1)
  ]
  return getindex.(P, 1), getindex.(P, 2), getindex.(P, 3)
end

_move(::Nothing, p) = p
_move(X::SO3, p) = rotation(X) * p
_move(X::SE3, p) = rotation(X) * p + translation(X)

"""
    sphere(radius = 1, centre = (0, 0, 0); pose = nothing, resolution = 50)

Points on a sphere as three matrices `(X, Y, Z)`, ready for a surface or wireframe plot.
Rows run from the +z pole to the -z pole and columns run around the z-axis. If given, `pose`
(an `SO3` or `SE3`) moves the finished shape.
"""
function sphere(radius::Real = 1, centre = (0, 0, 0); pose = nothing, resolution = 50)
  T = _elt(typeof(radius))
  profile = [radius .* sincos(T(π) * k / (resolution - 1)) for k = 0:(resolution-1)]
  return _revolve(profile, T, centre, pose, resolution)
end

"""
    ellipsoid(E, centre = (0, 0, 0); scale = 1, confidence = nothing, pose = nothing,
              inverted = false, resolution = 40)

Points on the ellipsoid `xᵀ E x = scale²` as three matrices `(X, Y, Z)`. The options are
those of [`ellipse`](@ref) and [`sphere`](@ref).
"""
function ellipsoid(
  E::AbstractMatrix,
  centre = (0, 0, 0);
  scale::Real = 1,
  confidence::Union{Nothing,Real} = nothing,
  pose = nothing,
  inverted::Bool = false,
  resolution = 40,
)
  A = _shape_root(TransformsND._smat(Val(3), E), inverted)
  c = TransformsND._svec(Val(3), centre)
  s = isnothing(confidence) ? scale : scale * _chi2_radius(3, confidence)
  P = map(sphere(one(eltype(A)); resolution)...) do x, y, z
    return _move(pose, c + s * (A * SA[x, y, z]))
  end
  return getindex.(P, 1), getindex.(P, 2), getindex.(P, 3)
end

"""
    cylinder(radius, height, centre = (0, 0, 0); ends = false, pose = nothing,
             resolution = 50)

Points on a cylinder parallel to the z-axis as three matrices `(X, Y, Z)`. `height` is a
number, or a pair of z values, both relative to `centre`. `ends` adds the two flat ends.
"""
function cylinder(
  radius::Real,
  height,
  centre = (0, 0, 0);
  ends::Bool = false,
  pose = nothing,
  resolution = 50,
)
  z1, z2 = height isa Real ? (zero(height), height) : height
  profile = [(radius, z1), (radius, z2)]
  ends && (profile = [(zero(radius), z1); profile; (zero(radius), z2)])
  return _revolve(profile, _elt(typeof(radius)), centre, pose, resolution)
end

"""
    cone(radius, height, centre = (0, 0, 0); flip = false, ends = false, pose = nothing,
         resolution = 50)

Points on a cone parallel to the z-axis as three matrices `(X, Y, Z)`. The point is at
`centre` and the open end is `height` above it; `flip` swaps the two. `ends` adds the flat
end.
"""
function cone(
  radius::Real,
  height::Real,
  centre = (0, 0, 0);
  flip::Bool = false,
  ends::Bool = false,
  pose = nothing,
  resolution = 50,
)
  tip, base = flip ? (height, zero(height)) : (zero(height), height)
  profile = [(zero(radius), tip), (radius, base)]
  ends && push!(profile, (zero(radius), base))
  return _revolve(profile, _elt(typeof(radius)), centre, pose, resolution)
end

"Pairs of columns of [`cuboid`](@ref) joined by its 12 edges."
const CUBOID_EDGES =
  (
    ((1, 2), (2, 4), (4, 3), (3, 1)),
    ((5, 6), (6, 8), (8, 7), (7, 5)),
    ((1, 5), (2, 6), (4, 8), (3, 7)),
  ) |>
  Iterators.flatten |>
  Tuple

"Columns of [`cuboid`](@ref) around each of its 6 faces."
const CUBOID_FACES =
  ((1, 2, 4, 3), (5, 6, 8, 7), (1, 2, 6, 5), (3, 4, 8, 7), (1, 3, 7, 5), (2, 4, 8, 6))

"""
    cuboid(sides = (1, 1, 1), centre = (0, 0, 0); pose = nothing)

Vertices of a cuboid as the columns of a 3×8 matrix, with z varying fastest and x slowest.
[`CUBOID_EDGES`](@ref) and [`CUBOID_FACES`](@ref) say how they are joined.
"""
function cuboid(sides = (1, 1, 1), centre = (0, 0, 0); pose = nothing)
  d = TransformsND._svec(Val(3), sides) / 2
  c = TransformsND._svec(Val(3), centre)
  return stack(
    _move(pose, c + SA[x, y, z] .* d) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)
  )
end

"""
    frame_axes(X; length = 1) -> (; origin, tips)

Origin of the coordinate frame `X`, and a matrix whose columns are the ends of its axes.
`length` is a number or one length per axis. `SO2` and `SO3` frames are at the origin.
"""
function frame_axes(X::AbstractPose{N}; length = 1) where {N}
  o = _origin(X)
  l =
    length isa Real ? SVector(ntuple(_ -> length, Val(N))) :
    TransformsND._svec(Val(N), length)
  return (; origin = o, tips = o .+ rotation(X) .* l')
end

_origin(X::Union{SE2,SE3}) = translation(X)
_origin(::AbstractPose{N,T}) where {N,T} = zero(SVector{N,T})

"""
    pose_sequence(X1, X2; n = 100)
    pose_sequence(X; n = 100)

Vector of `n` poses moving from `X1` to `X2`, both included, for example to animate a
coordinate frame. With one argument the motion starts at the identity.

The origin moves along a straight line and the orientation turns at a constant rate about a
fixed axis, taking the shorter way round.
"""
function pose_sequence(X1::P, X2::P; n::Integer = 100) where {P<:AbstractPose}
  n ≥ 2 || throw(ArgumentError("a sequence needs at least 2 poses, got n = $n"))
  R1 = rotation(X1)
  axis, θ = _axis_angle(R1' * rotation(X2))
  t1, t2 = _origin(X1), _origin(X2)
  return map(0:(n-1)) do k
    s = (k // (n - 1))
    return _compose(P, R1 * _turn(axis, θ * s), t1 + (t2 - t1) * s)
  end
end
function pose_sequence(X1::AbstractPose, X2::AbstractPose; n::Integer = 100)
  nameof(typeof(X1)) == nameof(typeof(X2)) ||
    throw(ArgumentError("cannot interpolate between $(typeof(X1)) and $(typeof(X2))"))
  T = promote_type(eltype(X1), eltype(X2))
  return pose_sequence(_retype(T, X1), _retype(T, X2); n)
end
pose_sequence(X::AbstractPose; n::Integer = 100) = pose_sequence(_identity(X), X; n)

for P in (:SO2, :SE2, :SO3, :SE3)
  @eval _retype(::Type{T}, X::$P) where {T} = $P{T}(matrix(X), unchecked)
  @eval _identity(X::$P{T}) where {T} = $P{T}(one(matrix(X)), unchecked)
end
_compose(::Type{P}, R, t) where {P<:Union{SO2,SO3}} = P(R, unchecked)
_compose(::Type{P}, R, t) where {P<:Union{SE2,SE3}} = P(rt2tr(R, t), unchecked)

# In 2D the axis is ±z, so fold its sign into the angle.
_axis_angle(R::StaticMatrix{2,2}) = (nothing, atan(R[2, 1] - R[1, 2], R[1, 1] + R[2, 2]))
_turn(::Nothing, θ) = ((s, c) = sincos(θ); SA[c -s; s c])

"Rotation axis and angle in [0, π], accurate for all angles including those close to π."
function _axis_angle(R::StaticMatrix{3,3})
  # Unnormalised quaternion, computed from its largest element to avoid cancellation.
  a, b, c, t = R[1, 1], R[2, 2], R[3, 3], tr(R)
  x, y, z = R[3, 2] - R[2, 3], R[1, 3] - R[3, 1], R[2, 1] - R[1, 2]
  xy, yz, zx = R[1, 2] + R[2, 1], R[2, 3] + R[3, 2], R[3, 1] + R[1, 3]
  m = max(a, b, c, t)
  w, v = if m == t
    (1 + t, SA[x, y, z])
  elseif m == a
    (x, SA[1+a-b-c, xy, zx])
  elseif m == b
    (y, SA[xy, 1-a+b-c, yz])
  else
    (z, SA[zx, yz, 1-a-b+c])
  end
  l = norm(v)
  iszero(l) && return (SA[zero(l), zero(l), one(l)], zero(l))
  return ((w < 0 ? -v : v) / l, 2 * atan(l, abs(w)))
end

function _turn(axis::StaticVector{3}, θ)
  K = skew(axis)
  s, c = sincos(θ)
  return I + s * K + (1 - c) * K * K
end

"""
    expand_dims(dims, nd = 2)

Axis limits `[xmin, xmax, ymin, ymax]`, and `zmin, zmax` if `nd` is 3, from a short form: a
number `d` for `±d` on every axis, a pair for the same limits on every axis, or all of them.
"""
function expand_dims(dims, nd::Integer = 2)
  nd in (2, 3) || throw(ArgumentError("nd is 2 or 3, got $nd"))
  length(dims) == 2nd && return collect(dims)
  length(dims) == 2 && return repeat(collect(dims), nd)
  length(dims) == 1 || throw(DimensionMismatch("expected 1, 2 or $(2nd) limits"))
  d = abs(only(dims))
  return repeat([-d, d], nd)
end
