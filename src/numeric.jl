"""
Numerical helpers: Jacobians, Hessians, Gaussians, formatting.
"""
module Numeric

using LinearAlgebra: det
using Printf: Printf
using StaticArrays: SArray, SMatrix, StaticArray, StaticVector, SVector, setindex

using ..TransformsND: _smat, t2r, tr2rt, vex

export numjac, numhess, array2str, str2array, bresenham, mpq_point, gauss1d, gauss2d

"""
    numjac(f, x; dx = nothing, SO = 0, SE = 0)

Numerical Jacobian of `f` at the vector (or number) `x`, with one column per element of `x`.
A matrix returned by `f` is flattened column by column.

If `f` returns an SO(N) matrix `R`, set `SO = N` to express each derivative as the angular
velocity `vex(Ṙ * R')`. If it returns an SE(N) matrix, set `SE = N` to get the derivative of
the translation stacked on that angular velocity.

Central differences are used. The default step for element `xᵢ` is
`cbrt(eps) * max(1, |xᵢ|)`, which balances the truncation error of order `dx^2` against the rounding error of order
`eps / dx`. Set `dx` to use the same step for all elements.

# Examples

```jldoctest
julia> using SpatialMath.Numeric

julia> round.(numjac(x -> [x[1] * x[2], x[1]^2], [2.0, 3.0]); digits = 6)
2×2 Matrix{Float64}:
 3.0  2.0
 4.0  0.0
```
"""
function numjac(f, x; dx = nothing, SO::Integer = 0, SE::Integer = 0)
  SO in (0, 2, 3) || throw(ArgumentError("SO must be 2 or 3, got $SO"))
  SE in (0, 2, 3) || throw(ArgumentError("SE must be 2 or 3, got $SE"))
  SO == 0 || SE == 0 || throw(ArgumentError("SO and SE cannot be used together"))

  p = _point(x, dx)
  SO == 2 && return _numjac_so(f, p, dx, Val(2))
  SO == 3 && return _numjac_so(f, p, dx, Val(3))
  SE == 2 && return _numjac_se(f, p, dx, Val(3))
  SE == 3 && return _numjac_se(f, p, dx, Val(4))
  return _hcat(i -> _flat(_central(f, p, i, dx)), p)
end
numjac(f, x::Number; kwargs...) = numjac(v -> f(v[1]), SVector(x); kwargs...)

function _numjac_so(f, x, dx, n::Val)
  R = _smat(n, f(x))
  return _hcat(i -> vex(_smat(n, _central(f, x, i, dx)) * R'), x)
end

function _numjac_se(f, x, dx, n::Val)
  R = t2r(_smat(n, f(x)))
  return _hcat(x) do i
    Ṙ, ṫ = tr2rt(_smat(n, _central(f, x, i, dx)))
    return vcat(ṫ, vex(Ṙ * R'))
  end
end

# Derivative of `f` with respect to element `i` of `x`, by central difference
function _central(f, x, i, dx)
  h = _step(dx, x[i])
  hi, lo = x[i] + h, x[i] - h
  # Divide by the step actually taken after rounding.
  return (_value(f(_replace(x, i, hi))) - _value(f(_replace(x, i, lo)))) / (hi - lo)
end

_step(::Nothing, x) = cbrt(eps(typeof(x))) * max(abs(x), one(x))
_step(dx, x) = dx

_point(x::Tuple) = float(SVector(promote(x...)))
_point(x) = float(x)
# Promote to the type of the step, which could otherwise be rounded away.
_point(x, ::Nothing) = _point(x)
_point(x, dx) = _point(x) .+ zero(float(dx))

_replace(x::StaticVector, i, xi) = setindex(x, xi, i)
function _replace(x, i, xi)
  y = collect(x)
  y[i] = xi
  return y
end

_value(y::Tuple) = SVector(promote(y...))
_value(y) = y

_flat(y::Number) = SVector(y)
_flat(y) = vec(y)

_hcat(col, ::StaticVector{N}) where {N} = hcat(ntuple(col, Val(N))...)
_hcat(col, x) = stack(col, eachindex(x))

"""
    numhess(J, x; dx = nothing)

Numerical Hessian of a function given its Jacobian function `J`, evaluated at `x`. If `J`
returns an m×n matrix the result is an n×m×n array with `H[i, j, k] = ∂J[j, k] / ∂x[i]`.
If `J` returns a gradient vector it is a matrix with `H[i, j] = ∂J[j] / ∂x[i]`.

The differences are taken as in [`numjac`](@ref).
"""
function numhess(J, x; dx = nothing)
  p = _point(x, dx)
  return _stack_first(i -> _central(J, p, i, dx), p)
end

# Stack the derivatives with respect to each element of `x` along a new first dimension
_stack_first(slice, x) = stack(slice, eachindex(x); dims = 1)
_stack_first(slice, ::StaticVector{N}) where {N} = _stack_first(ntuple(slice, Val(N)))
_stack_first(slices::Tuple) = stack(slices; dims = 1)
function _stack_first(slices::NTuple{N,D}) where {N,D<:StaticArray}
  elements = ntuple(k -> slices[mod1(k, N)][cld(k, N)], Val(N * length(D)))
  return SArray{Tuple{N,size(D)...}}(elements)
end

"""
    array2str(X; valuesep = ", ", rowsep = " | ", fmt = "%.3g", brackets = ("[ ", " ]"),
              suppress_small = true)

Compact single-line string for a vector or matrix. `fmt` is a `Printf` format for each
element. Set `brackets = nothing` to omit the brackets. Elements smaller than 1e-12 in
magnitude are shown as zero if `suppress_small` is set.

# Examples

```jldoctest
julia> using SpatialMath.Numeric

julia> array2str([1 2.5; 1e-15 4])
"[ 1, 2.5 | 0, 4 ]"
```
"""
function array2str(
  X::AbstractVecOrMat;
  valuesep = ", ",
  rowsep = " | ",
  fmt = "%.3g",
  brackets = ("[ ", " ]"),
  suppress_small::Bool = true,
)
  format = Printf.Format(fmt)
  element(x) = Printf.format(format, suppress_small && abs(x) < 1e-12 ? zero(x) : x)
  row(r) = join((element(x) for x in r), valuesep)
  s = X isa AbstractVector ? row(X) : join((row(r) for r in eachrow(X)), rowsep)
  return isnothing(brackets) ? s : string(brackets[1], s, brackets[2])
end
array2str(X::Tuple; kwargs...) = array2str(SVector(promote(X...)); kwargs...)

"""
    str2array(s)

Parse a matrix from a string such as `"[1 2; 3 4]"`. Elements are separated by spaces or
commas, and rows by `;`, `|` or newlines, so the output of [`array2str`](@ref) can be read
back. The result is always a matrix, with a single row if there is no row separator.
"""
function str2array(s::AbstractString)
  rows = split(strip(s, [' ', '\t', '\r', '\n', '[', ']']), [';', '|', '\n'])
  filter!(!isempty ∘ strip, rows)
  isempty(rows) && throw(ArgumentError("no numbers in \"$s\""))
  values = [parse.(Float64, split(row, r"[,\s]+"; keepempty = false)) for row in rows]
  any(isempty, values) && throw(ArgumentError("row without numbers in \"$s\""))
  allequal(length.(values)) ||
    throw(DimensionMismatch("rows have different lengths in \"$s\""))
  return stack(values; dims = 1)
end

"""
    bresenham(p0, p1) -> (x, y)

Coordinates of the grid cells on the line from `p0` to `p1`, including both ends, which must
have integer values. Adjacent cells are at most √2 apart.
"""
function bresenham(p0, p1)
  length(p0) == length(p1) == 2 || throw(DimensionMismatch("expected two 2-vectors"))
  x0, y0 = Int(p0[1]), Int(p0[2])
  x1, y1 = Int(p1[1]), Int(p1[2])
  if abs(x1 - x0) >= abs(y1 - y0)
    return _bresenham(x0, y0, x1, y1)
  end
  y, x = _bresenham(y0, x0, y1, x1)
  return x, y
end

# Step along `u`, the axis of greatest change, rounding `v` in exact integer arithmetic
function _bresenham(u0, v0, u1, v1)
  du, dv = u1 - u0, v1 - v0
  u = collect(u0:(du < 0 ? -1 : 1):u1)
  du == 0 && return u, [v0]
  return u, [div(v0 * du + (k - u0) * dv, du, RoundNearest) for k in u]
end

"""
    mpq_point(data, p, q)

Moment of order `(p, q)`, `Σ xᵖ yᵠ`, of the points in the columns of the 2×N matrix `data`.
"""
function mpq_point(data::AbstractMatrix, p::Integer, q::Integer)
  size(data, 1) == 2 || throw(DimensionMismatch("expected 2 rows, got $(size(data, 1))"))
  return sum(i -> data[1, i]^p * data[2, i]^q, axes(data, 2); init = zero(eltype(data)))
end

"""
    gauss1d(μ, var, x)

Gaussian density with mean `μ` and variance `var` at `x`, a number or a collection.
"""
function gauss1d(μ, var, x)
  var > 0 || throw(DomainError(var, "variance must be positive"))
  return @. exp(-(x - μ)^2 / (2 * var)) / sqrt(2 * (π * var))
end

"""
    gauss2d(μ, P, X, Y)

Gaussian density with mean `μ` (2-vector) and covariance `P` (2×2) at the points with
coordinates `X` and `Y`. These are broadcast together, so `gauss2d(μ, P, x', y)` evaluates a
grid without building coordinate matrices.
"""
function gauss2d(μ, P::AbstractMatrix, X, Y)
  length(μ) == 2 || throw(DimensionMismatch("mean must have 2 elements"))
  C = _smat(Val(2), P)
  (C[1, 1] > 0 && det(C) > 0) ||
    throw(DomainError(P, "covariance must be positive definite"))
  W = inv(C)
  k = 1 / (2 * (π * sqrt(det(C))))
  a, b, c = W[1, 1], W[1, 2] + W[2, 1], W[2, 2]
  density(x, y) = k * exp(-(a * x^2 + b * x * y + c * y^2) / 2)
  return density.(X .- μ[1], Y .- μ[2])
end

end # module
