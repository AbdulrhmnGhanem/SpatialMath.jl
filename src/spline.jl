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
  control_poses::Vector{SE3{T}}
  twists::Vector{SVector{6,T}}
  degree::Int
  knots::Vector{T}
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
  rate(i) = k * (c[i] - c[i-1]) / (u[i+k] - u[i])
  return _deboor(rate, u, _span(s, t), k - 1, k - 1, t)
end

"""
Body twist of `exp(ξ)` when `ξ` changes at the rate `ξd`: the right Jacobian of SE(3) times
`ξd`, summed as the series `Σ (-ad(ξ))ⁿ ξd / (n + 1)!`, which converges for all `ξ`.
"""
function _bodytwist(ξ::SVector{6}, ξd::SVector{6})
  ρ, φ = ξ[SA[1, 2, 3]], ξ[SA[4, 5, 6]]
  term = total = ξd
  T = eltype(total)
  size = TransformsND._length(ξ)
  ε = eps(T) / (1 + size)
  bound = one(size) # on the size of a term relative to ξd
  for n in 1:1000
    v, w = term[SA[1, 2, 3]], term[SA[4, 5, 6]]
    term = -vcat(cross(φ, v) + cross(ρ, w), cross(φ, w)) / (n + 1)
    total += term
    bound *= 2 * size / (n + 1)
    # A term can be zero while its derivatives, for dual numbers, are not.
    (T <: AbstractFloat ? norm(term) ≤ ε * norm(total) : bound ≤ ε) && break
  end
  return total
end

# Cubic spline through points, with continuous second derivative (as SciPy's CubicSpline).

"""
Slopes at the knots of the cubic spline through the points `p` at times `t`. `bc` is
`:periodic`, or the end condition, or a tuple of the start and end conditions. An end
condition is `:not_a_knot`, `:natural`, `:clamped`, `1 => velocity` or `2 => acceleration`.
"""
function _cubic_slopes(t::Vector{T}, p::Vector{SVector{3,T}}, bc) where {T}
  n = length(t)
  h = diff(t)
  m = diff(p) ./ h
  bc === :periodic && return _periodic_slopes(h, p, m)
  first_bc, last_bc = _endconditions(bc)
  if n == 2
    # too few points for not-a-knot: end with the slope of the chord instead
    first_bc === :not_a_knot && (first_bc = 1 => m[1])
    last_bc === :not_a_knot && (last_bc = 1 => m[1])
  elseif n == 3 && first_bc === last_bc === :not_a_knot
    # the spline is the parabola through the three points
    a = (m[2] - m[1]) / (h[1] + h[2])
    return [m[1] - a * h[1], m[1] + a * h[1], m[2] + a * h[2]]
  end
  dl, d, du = zeros(T, n - 1), zeros(T, n), zeros(T, n - 1)
  b = zeros(T, n, 3)
  for i in 2:(n-1)
    dl[i-1], d[i], du[i] = h[i], 2 * (h[i-1] + h[i]), h[i-1]
    b[i, :] = 3 * (h[i] * m[i-1] + h[i-1] * m[i])
  end
  # the end condition reads the spline backwards from the far end, which flips the sign of
  # the times but not that of the slopes
  d[1], du[1], b[1, :] = _endrow(first_bc, h[1], m[1], n > 2 ? (h[2], m[2]) : nothing, 1)
  d[n], dl[n-1], b[n, :] =
    _endrow(last_bc, h[n-1], m[n-1], n > 2 ? (h[n-2], m[n-2]) : nothing, -1)
  x = LinearAlgebra.Tridiagonal(dl, d, du) \ b
  return [SVector{3,T}(x[i, 1], x[i, 2], x[i, 3]) for i in 1:n]
end

_badbc(bc) = throw(ArgumentError("unknown boundary condition $(repr(bc))"))
_endconditions(bc::Union{Symbol,Pair}) = (_endcondition(bc), _endcondition(bc))
_endconditions(bc::Tuple{Any,Any}) = map(_endcondition, bc)
_endconditions(bc) = _badbc(bc)
function _endcondition(bc)
  bc === :not_a_knot && return bc
  bc === :natural && return 2 => SA[0, 0, 0]
  bc === :clamped && return 1 => SA[0, 0, 0]
  bc isa Pair && bc.first in (1, 2) &&
    return bc.first => TransformsND._svec(Val(3), bc.second)
  return _badbc(bc)
end

"Coefficients of the slopes at an end and its neighbour, and right-hand side, for one end."
function _endrow(bc, h1, m1, inner, direction)
  if bc isa Pair
    order, x = bc
    order == 1 && return one(h1), zero(h1), x
    return 2 * h1, h1, 3 * h1 * m1 - direction * h1^2 * x / 2
  end
  h2, m2 = inner
  d = h1 + h2
  return h2, d, ((h1 + 2 * d) * h2 * m1 + h1^2 * m2) / d
end

function _periodic_slopes(h::Vector{T}, p, m) where {T}
  k = length(h) # number of distinct points: the last one repeats the first
  isapprox(p[1], p[end]; atol = sqrt(eps(T)) * maximum(norm, p)) ||
    throw(ArgumentError("first and last position must be the same for a periodic spline"))
  k == 1 && return zero(p)
  if k == 2
    s = (m[1] / h[1] + m[2] / h[2]) / (1 / h[1] + 1 / h[2])
    return [s, s, s]
  end
  # Cyclic tridiagonal system. Solve for all slopes but the last in terms of the last,
  # x = y - z * last, then find that from the equation left over.
  prev(i) = i == 1 ? k : i - 1
  diagonal = [2 * (h[prev(i)] + h[i]) for i in 1:k]
  rhs = [3 * (h[i] * m[prev(i)] + h[prev(i)] * m[i]) for i in 1:k]
  B = zeros(T, k - 1, 4)
  for i in 1:(k-1)
    B[i, 1:3] = rhs[i]
  end
  B[1, 4] += h[1]
  B[k-1, 4] += h[prev(k-1)]
  upper = [h[prev(i)] for i in 1:(k-2)]
  A = LinearAlgebra.Tridiagonal(h[2:(k-1)], diagonal[1:(k-1)], upper)
  X = A \ B
  row(i) = SVector{3,T}(X[i, 1], X[i, 2], X[i, 3])
  below, above = h[k], h[k-1] # coefficients of slopes k-1 and 1 in equation k
  last_slope =
    (rhs[k] - below * row(k - 1) - above * row(1)) /
    (diagonal[k] - below * X[k-1, 4] - above * X[1, 4])
  slopes = [row(i) - X[i, 4] * last_slope for i in 1:(k-1)]
  return [slopes; [last_slope, slopes[1]]]
end

"Polynomial coefficients of a cubic segment of length `h` from its end points and slopes."
function _hermite(p0, p1, v0, v1, h)
  m = (p1 - p0) / h
  return (p0, v0, (3 * m - 2 * v0 - v1) / h, (v0 + v1 - 2 * m) / h^2)
end

_polyrate(c::NTuple{4}, τ) = evalpoly(τ, (c[2], 2 * c[3], 3 * c[4]))

# Rotation spline: on each segment R(t) = R[i] * exp(φ(t)), where φ is a cubic polynomial.

# Right Jacobian of SO(3), which maps dφ/dt to angular velocity in the body frame, its
# inverse, and the part of the angular acceleration that depends on dφ/dt only.
_rate2body(φ) = exp2jac(-φ)
_body2rate(φ) = rotvelxform(-φ; representation = :exp, inverse = true)
function _accel_bias(φ, φd)
  J = _rate2body(φ)
  return -(J * (rotvelxform_inv_dot(-φ, -φd; representation = :exp) * (J * φd)))
end

const _MAXITER = 50

"""
Angular velocities `ω` at the knots, in the body frame, that make the angular acceleration
continuous. `φ[i]` is the rotation vector from knot `i` to the next, `h[i]` the time. The
velocities at both ends are those of a constant-rate rotation over the end segment.

This is the method of SciPy's RotationSpline: a block tridiagonal system that is linear but
for the bias acceleration, which is found by fixed-point iteration.
"""
function _angular_velocities(h::Vector{T}, φ::Vector{SVector{3,T}}) where {T}
  k = length(h)
  k == 1 && return [φ[1] / h[1], φ[1] / h[1]]
  ω = [[φ[1] / h[1]]; φ ./ h] # knot i + 1 starts from the mean rate of the segment before
  J, Jinv = _rate2body.(φ), _body2rate.(φ)
  # Equation i, at knot i + 1: L[i] ω[i] + d[i] ω[i+1] + U[i] ω[i+2] = b[i]
  L = [2 / h[i] * J[i] for i in 1:(k-1)]
  U = [2 / h[i+1] * Jinv[i+1] for i in 1:(k-1)]
  b = [6 * (φ[i] / h[i]^2 + φ[i+1] / h[i+1]^2) for i in 1:(k-1)]
  b[1] -= L[1] * ω[1]
  b[k-1] -= U[k-1] * ω[k+1]
  # Block elimination. The system is diagonally dominant, so it needs no pivoting.
  D = [4 * (1 / h[i] + 1 / h[i+1]) * one(L[i]) for i in 1:(k-1)]
  for i in 2:(k-1)
    L[i] = L[i] / D[i-1]
    D[i] -= L[i] * U[i-1]
  end
  tol = eps(T)^(3 // 4)
  y = similar(b)
  for iteration in 1:_MAXITER
    for i in 1:(k-1)
      y[i] = b[i] - _accel_bias(φ[i], Jinv[i] * ω[i+1])
      i > 1 && (y[i] -= L[i] * y[i-1])
    end
    converged = true
    for i in (k-1):-1:1
      x = D[i] \ (i < k - 1 ? y[i] - U[i] * ω[i+2] : y[i])
      converged &= TransformsND._length(x - ω[i+1]) ≤ tol * (1 + norm(x))
      ω[i+1] = x
    end
    # The derivatives of dual numbers converge later than the values, so use all iterations.
    converged && (T <: AbstractFloat || iteration == _MAXITER) && return ω
  end
  @warn "the angular velocities of the spline did not converge, so its angular \
         acceleration is not continuous; use more evenly spaced times or closer poses"
  return ω
end

export InterpSplineSE3

"""
    InterpSplineSE3(timepoints, control_poses; normalize_time = false,
                    bc_type = :not_a_knot)

Trajectory that passes through `control_poses` at the strictly increasing `timepoints`.
With `normalize_time` the times are mapped to [0, 1]. Outside the time range the first or
last segment is extrapolated.

Position is a cubic spline with continuous acceleration. `bc_type` is its boundary
condition: `:periodic`, or one of the following for both ends, or a tuple of two of them
for the start and the end.

- `:not_a_knot`: the first two segments, or the last two, are the same cubic
- `:natural`: zero acceleration
- `:clamped`: zero velocity
- `1 => v` or `2 => a`: velocity `v` or acceleration `a`, both 3-vectors

Orientation is interpolated separately and `bc_type` does not affect it. Relative to the
control pose before it, its rotation vector is a cubic function of time, such that angular
velocity and acceleration are continuous. At both ends the angular velocity is the mean one
of the end segment. Consecutive poses are joined by the shorter rotation.

Both follow SciPy, as used by spatialmath-python. The equations for the angular velocities
are nonlinear and solved by iteration. If it does not converge, which takes large rotations
between consecutive poses and very uneven times, a warning is logged and only the angular
velocity is continuous.
"""
struct InterpSplineSE3{T<:Real} <: SplineSE3{T}
  timepoints::Vector{T}
  control_poses::Vector{SE3{T}}
  position::Vector{NTuple{4,SVector{3,T}}}
  rotvec::Vector{NTuple{4,SVector{3,T}}}
end

function InterpSplineSE3(
  timepoints::AbstractVector{<:Real},
  control_poses::AbstractVector{<:SE3};
  normalize_time::Bool = false,
  bc_type = :not_a_knot,
)
  n = length(timepoints)
  length(control_poses) == n || throw(
    DimensionMismatch("got $n timepoints but $(length(control_poses)) control poses"),
  )
  n ≥ 2 || throw(ArgumentError("need at least 2 poses to make a trajectory"))
  issorted(timepoints; lt = ≤) ||
    throw(ArgumentError("timepoints must be strictly increasing"))
  T = _splinetype(control_poses, timepoints)
  t = collect(T, timepoints)
  if normalize_time
    t = (t .- t[1]) ./ (t[end] - t[1])
  end
  h = diff(t)
  poses = SE3{T}[SE3{T}(X) for X in control_poses]

  p = SVector{3,T}[translation(X) for X in poses]
  v = _cubic_slopes(t, p, bc_type)
  position = [_hermite(p[i], p[i+1], v[i], v[i+1], h[i]) for i in 1:(n-1)]

  R = rotation.(poses)
  φ = SVector{3,T}[
    trlog(R[i]' * R[i+1]; twist = true, check = false) for i in 1:(n-1)
  ]
  ω = _angular_velocities(h, φ)
  rotvec = [
    _hermite(zero(φ[i]), φ[i], ω[i], _body2rate(φ[i]) * ω[i+1], h[i]) for i in 1:(n-1)
  ]
  return InterpSplineSE3{T}(t, poses, position, rotvec)
end

"Index of the segment to use at `t`, and the time since its start."
function _segment(s::InterpSplineSE3, t)
  i = clamp(searchsortedlast(s.timepoints, t), 1, length(s.position))
  return i, t - s.timepoints[i]
end

(s::InterpSplineSE3)(t::Real) = _pose(s, _segment(s, t)...)

function _pose(s::InterpSplineSE3, i, τ)
  R = rotation(s.control_poses[i]) * rodrigues(evalpoly(τ, s.rotvec[i]))
  return SE3(rt2tr(R, evalpoly(τ, s.position[i])), unchecked)
end

function _pose_velocity(s::InterpSplineSE3, t)
  i, τ = _segment(s, t)
  X = _pose(s, i, τ)
  v = rotation(X)' * _polyrate(s.position[i], τ)
  ω = _rate2body(evalpoly(τ, s.rotvec[i])) * _polyrate(s.rotvec[i], τ)
  return X, vcat(v, ω)
end

export SplineFit, angular_errors, euclidean_errors

"""
    SplineFit(timepoints, poses)

Trajectory data to approximate by a spline with fewer control poses, see
[`stochastic_downsample_interpolation`](@ref).
"""
struct SplineFit{T<:Real}
  timepoints::Vector{T}
  poses::Vector{SE3{T}}
  function SplineFit(
    timepoints::AbstractVector{<:Real},
    poses::AbstractVector{<:SE3},
  )
    length(timepoints) == length(poses) || throw(
      DimensionMismatch("got $(length(timepoints)) timepoints but $(length(poses)) poses"),
    )
    length(poses) ≥ 2 || throw(ArgumentError("need at least 2 poses to make a trajectory"))
    issorted(timepoints; lt = ≤) ||
      throw(ArgumentError("timepoints must be strictly increasing"))
    T = _splinetype(poses, timepoints)
    return new{T}(timepoints, SE3{T}[SE3{T}(X) for X in poses])
  end
end

"Time on the spline `s` of data point `i`. It is not the same if `s` has normalised time."
function _splinetime(fit::SplineFit, s::InterpSplineSE3, i)
  t, u = fit.timepoints, s.timepoints
  (t[1] == u[1] && t[end] == u[end]) && return t[i]
  return u[1] + (t[i] - t[1]) / (t[end] - t[1]) * (u[end] - u[1])
end

"Rotation angle and distance between data point `i` and the spline."
function _fiterrors(fit::SplineFit, s::InterpSplineSE3, i)
  X, Y = fit.poses[i], s(_splinetime(fit, s, i))
  angle = norm(trlog(rotation(X)' * rotation(Y); twist = true, check = false))
  return angle, norm(translation(X) - translation(Y))
end

"""
    angular_errors(fit, s)

Angle in radians between each pose of the data and the spline `s` at the same time. The
time ranges of the data and of `s` are taken to correspond, even if `s` has normalised time.
"""
angular_errors(fit::SplineFit, s::InterpSplineSE3) =
  [first(_fiterrors(fit, s, i)) for i in eachindex(fit.poses)]

"""
    euclidean_errors(fit, s)

Distance between each position of the data and the spline `s` at the same time, see
[`angular_errors`](@ref).
"""
euclidean_errors(fit::SplineFit, s::InterpSplineSE3) =
  [last(_fiterrors(fit, s, i)) for i in eachindex(fit.poses)]

export stochastic_downsample_interpolation

"""
    stochastic_downsample_interpolation([rng], fit; kwargs...) -> (spline, kept)

Approximate the data in `fit` by an [`InterpSplineSE3`](@ref) through some of its poses.
Returns the spline and the sorted indices of the poses kept.

All poses but the first and last are tried in random order. A pose is dropped if the spline
through the others stays within `epsilon_xyz` in position and `epsilon_angle` in
orientation, in radians.

- `epsilon_xyz = 1e-3`, `epsilon_angle = 1e-1`: the tolerances
- `check_type = :local`: compare at the pose being dropped only. This is much faster, but
  since later removals change the spline, errors at poses dropped before may end up larger
  than the tolerance. With `:global` all the data is compared each time, so that the
  tolerance holds for the result.
- `normalize_time = true`, `bc_type = :not_a_knot`: see [`InterpSplineSE3`](@ref)
"""
function stochastic_downsample_interpolation(
  rng::AbstractRNG,
  fit::SplineFit;
  epsilon_xyz::Real = 1e-3,
  epsilon_angle::Real = 1e-1,
  normalize_time::Bool = true,
  bc_type = :not_a_knot,
  check_type::Symbol = :local,
)
  check_type in (:local, :global) ||
    throw(ArgumentError("check_type must be :local or :global, got $(repr(check_type))"))
  n = length(fit.poses)
  keep = trues(n)
  interpolate() =
    InterpSplineSE3(fit.timepoints[keep], fit.poses[keep]; normalize_time, bc_type)
  function isclose(s, i)
    angle, distance = _fiterrors(fit, s, i)
    return angle ≤ epsilon_angle && distance ≤ epsilon_xyz
  end
  for i in Random.shuffle(rng, 2:(n-1))
    keep[i] = false
    s = interpolate()
    keep[i] = !(check_type === :local ? isclose(s, i) : all(j -> isclose(s, j), 1:n))
  end
  return interpolate(), findall(keep)
end
stochastic_downsample_interpolation(fit::SplineFit; kwargs...) =
  stochastic_downsample_interpolation(Random.default_rng(), fit; kwargs...)

_domain(s::BSplineSE3) = s.knots[s.degree+1], s.knots[length(s.twists)+1]
_domain(s::InterpSplineSE3) = s.timepoints[1], s.timepoints[end]

function Base.show(io::IO, s::SplineSE3)
  a, b = _domain(s)
  print(io, typeof(s), " with ", length(s.control_poses), " control poses, ")
  return print(io, a, " ≤ t ≤ ", b)
end
function Base.show(io::IO, fit::SplineFit)
  return print(io, typeof(fit), " with ", length(fit.poses), " poses")
end
