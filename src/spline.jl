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

export derivative

"""
    derivative(s, t; frame = :body)

Velocity of the trajectory `s` at time `t`, as a `Twist3` holding `[v; ω]`.

- `:body`: the body twist `ξ`, the vector form of `inv(X) * dX/dt`, with both parts
  expressed in the moving frame. To first order `s(t + h) ≈ s(t) * exp(h * ξ)`.
- `:world`: the time derivative of the position, and the angular velocity, both along the
  axes of the world frame. This is `tr2jac(X) * ξ`, not the spatial twist `Ad(X) * ξ`.

This differs from spatialmath-python, which combines `v` of `:world` with `ω` of `:body`.
"""
function derivative(s::SplineSE3, t::Real; frame::Symbol = :body)
  X, ξ = _pose_velocity(s, t)
  frame === :body && return Twist3{eltype(ξ)}(ξ, unchecked)
  frame === :world && return Twist3{eltype(ξ)}(tr2jac(X.A) * ξ, unchecked)
  throw(ArgumentError("frame must be :body or :world, got $(repr(frame))"))
end

function _pose_velocity(s::BSplineSE3, t)
  ξ = _twist(s, t)
  return SE3(trexp(ξ), unchecked), _bodytwist(ξ, _twistrate(s, t))
end

"Derivative of the twist coordinates: a B-spline of one degree less on the same knots."
function _twistrate(s::BSplineSE3, t)
  c, u, k = s.twists, s.knots, s.degree
  k == 0 && return zero(_twist(s, t))
  return _deboor(i -> k * (c[i] - c[i-1]) / (u[i+k] - u[i]), u, _span(s, t), k - 1, k - 1, t)
end

"""
Body twist of `exp(ξ)` when `ξ` changes at the rate `ξd`: the right Jacobian of SE(3) times
`ξd`, summed as the series `Σ (-ad(ξ))ⁿ ξd / (n + 1)!`, which converges for all `ξ`.
"""
function _bodytwist(ξ::SVector{6}, ξd::SVector{6})
  ρ, φ = ξ[SA[1, 2, 3]], ξ[SA[4, 5, 6]]
  term = total = ξd
  ε = eps(eltype(total)) / (1 + norm(ξ))
  for n in 1:1000
    v, w = term[SA[1, 2, 3]], term[SA[4, 5, 6]]
    term = -vcat(cross(φ, v) + cross(ρ, w), cross(φ, w)) / (n + 1)
    total += term
    norm(term) ≤ ε * norm(total) && break
  end
  return total
end
