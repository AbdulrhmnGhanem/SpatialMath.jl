# Trajectories in SE(3) parameterised by splines.

using .Transforms3D:
  exp2jac, rodrigues, rotvelxform, rotvelxform_inv_dot, tr2jac, trexp, trlog

export SplineSE3, BSplineSE3

"""
Trajectory in SE(3). A spline `s` is callable: `s(t)` is the pose at time `t`, an `SE3`.
See [`BSplineSE3`](@ref), [`InterpSplineSE3`](@ref) and [`derivative`](@ref).
"""
abstract type SplineSE3{T<:Real} end

Base.broadcastable(s::SplineSE3) = Ref(s)

"Floating-point type able to hold the elements of all the poses and of `x`."
_splinetype(poses, x) =
  float(promote_type(eltype(x), mapreduce(eltype, promote_type, poses)))

"""
    BSplineSE3(control_poses; degree = 3, knots = nothing)

B-spline trajectory guided by, but in general not passing through, `control_poses`.

Each control pose is converted to its twist, the 6-vector `log(X)`, and the trajectory is
the exponential of an ordinary B-spline in that vector space. By default the knots are
uniform and clamped: the curve runs over `0 ≤ t ≤ 1`, starts at the first control pose and
ends at the last one. Otherwise `knots` must hold `length(control_poses) + degree + 1`
non-decreasing values. Outside its domain the curve is extrapolated.

The logarithm takes rotation angles in [0, π], all relative to the identity. The curve
therefore depends on the choice of reference frame, and swings the long way around where
the orientations of neighbouring control poses are on opposite sides of a half turn.
"""
struct BSplineSE3{T<:Real} <: SplineSE3{T}
  control_poses::Base.Vector{SE3{T}}
  twists::Base.Vector{SVector{6,T}}
  degree::Int
  knots::Base.Vector{T}
end

function BSplineSE3(
  control_poses::AbstractVector{<:SE3};
  degree::Integer = 3,
  knots::Union{Nothing,AbstractVector{<:Real}} = nothing,
)
  n = length(control_poses)
  degree ≥ 0 || throw(DomainError(degree, "degree must not be negative"))
  n > degree || throw(
    ArgumentError("a spline of degree $degree needs $(degree + 1) control poses, got $n"),
  )
  if isnothing(knots)
    T = _splinetype(control_poses, Bool)
    m = n - degree
    u = T[clamp(T(i) / m, 0, 1) for i in (-degree):(m+degree)]
  else
    T = _splinetype(control_poses, knots)
    length(knots) == n + degree + 1 ||
      throw(DimensionMismatch("expected $(n + degree + 1) knots, got $(length(knots))"))
    issorted(knots) || throw(ArgumentError("knots must be in non-decreasing order"))
    u = collect(T, knots)
    u[degree+1] < u[n+1] || throw(ArgumentError("the domain of the spline is empty"))
  end
  poses = SE3{T}[SE3{T}(X) for X in control_poses]
  twists = SVector{6,T}[trlog(X.A; twist = true, check = false) for X in poses]
  return BSplineSE3{T}(poses, twists, degree, u)
end

(s::BSplineSE3)(t::Real) = SE3(trexp(_twist(s, t)), unchecked)

"Index of the non-empty knot span that contains `t`, or of the nearest one."
function _span(s::BSplineSE3, t)
  u = s.knots
  lo = searchsortedlast(u, u[s.degree+1])
  hi = searchsortedfirst(u, u[length(s.twists)+1]) - 1
  return clamp(searchsortedlast(u, t), lo, hi)
end

_twist(s::BSplineSE3, t) =
  _deboor(i -> s.twists[i], s.knots, _span(s, t), s.degree, s.degree, t)

"De Boor's recursion at level `r` for a B-spline of degree `k` with control points `c(i)`."
function _deboor(c::F, u, i, k, r, t) where {F}
  r == 0 && return c(i) * one(t / one(eltype(u)))
  α = (t - u[i]) / (u[i+k+1-r] - u[i])
  return (1 - α) * _deboor(c, u, i - 1, k, r - 1, t) + α * _deboor(c, u, i, k, r - 1, t)
end
