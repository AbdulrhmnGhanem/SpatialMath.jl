module Angle

using Match: @match
using Statistics: mean

export wrap_0_2pi,
  wrap_mpi_pi, wrap_0_pi, wrap_mpi2_pi2, angle_wrap, angle_diff, angle_std, angle_mean

# π in the precision of `θ`. Anything that isn't a plain float (integers, dual or symbolic
# numbers) uses Float64 and relies on promotion.
_pi(::T) where {T<:AbstractFloat} = T(π)
_pi(::Real) = Float64(π)

"""
    wrap_0_2pi(θ)

Wrap an angle, or each angle in a collection, to the range [0, 2π).
"""
wrap_0_2pi(θ) = _wrap_0_2pi.(θ)
_wrap_0_2pi(θ::Real) = θ - 2 * _pi(θ) * floor(θ / (2 * _pi(θ)))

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
  return ifelse(mod(n, 2) == 0, θ - n * p, (n + 1) * p - θ)
end

"""
    wrap_mpi2_pi2(θ)

Fold an angle of latitude, or each angle in a collection, to the range [-π/2, π/2].
"""
wrap_mpi2_pi2(θ) = _wrap_mpi2_pi2.(θ)
function _wrap_mpi2_pi2(θ::Real)
  p = _pi(θ)
  θ = rem(θ, 2p)
  θ = ifelse(θ > p, θ - 2p, ifelse(θ < -p, θ + 2p, θ))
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

function angle_diff(a, b = nothing)
  if !isnothing(b)
    a = a .- b
  end

  y = mod.(a .+ π, 2π) .- π
  return length(y) == 1 ? y[1] : y
end

function angle_std(Θ)
  X, Y = mean.([cos.(Θ), sin.(Θ)])
  R = hypot(X, Y)
  return sqrt(-2log(R))
end

function angle_mean(Θ)
  X, Y = mean.([cos.(Θ), sin.(Θ)])
  return atan(Y, X)
end

end # module
