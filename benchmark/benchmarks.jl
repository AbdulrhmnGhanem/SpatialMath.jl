# Time common operations. Run from the root of the repository with
#
#     julia --project=. benchmark/benchmarks.jl
#
# `benchmarks.py` does the same operations on the same inputs with spatialmath-python.

using SpatialMath

const INPUTS = 100   # different inputs per operation
const BUDGET = 0.5   # seconds per operation

"Apply `f` to each input and keep the results, so that no call can be optimised away."
@noinline function run!(out, f::F, inputs) where {F}
  @inbounds for i in eachindex(out, inputs)
    out[i] = f(inputs[i])
  end
  return out
end

"Nanoseconds per call of `f`, the minimum over samples that take at least 10 μs each."
function mintime(f::F, inputs) where {F}
  out = map(f, inputs) # also compiles `f`
  run!(out, f, inputs)
  repeats = 1
  while (@elapsed for _ = 1:repeats
    run!(out, f, inputs)
  end) < 1e-5
    repeats *= 2
  end
  best = Inf
  stop = time() + BUDGET
  while time() < stop
    t0 = time_ns()
    for _ = 1:repeats
      run!(out, f, inputs)
    end
    best = min(best, (time_ns() - t0) / (repeats * length(inputs)))
  end
  return best
end

# The sum of the elements of the first result, to compare with the other script.
total(x::AbstractArray) = sum(x)
total(X::SpatialMath.AbstractPose) = sum(matrix(X))
total(x) = sum(vec(x))

function report(name, f::F, inputs) where {F}
  println(
    rpad(name, 34),
    lpad(round(mintime(f, inputs); digits = 1), 10),
    " ns   ",
    "check ",
    round(total(f(inputs[1])); digits = 9),
  )
end

function main()
  pose(i) = Trans(SE3, 0.1i, -0.2, 0.3) * from_rpy(SE3, 0.01i, 0.2, -0.3)
  X = [pose(i) for i = 1:INPUTS]
  Y = Trans(SE3, 1, 2, 3) * from_rpy(SE3, 0.5, -0.4, 1.1)
  S = Twist3.(X)
  q = UnitQuaternion.(X)
  r = UnitQuaternion(Y)
  s = [i / (INPUTS + 1) for i = 1:INPUTS]
  p = [1.0, -2.0, 0.5]
  P = [sin(i * j) for i = 1:3, j = 1:1000]
  curve = BSplineSE3([pose(10i) for i = 1:8])

  report("compose: X * Y", X -> X * Y, X)
  report("invert: inv(X)", inv, X)
  report("transform 1 point: X * p", X -> X * p, X)
  report("transform 1000 points: X * P", X -> X * P, X)
  report(
    "exponential: exp(SO3, w)",
    w -> exp(SO3, w),
    [[0.01i, 0.2, -0.3] for i = 1:INPUTS],
  )
  report("logarithm: Twist3(X)", Twist3, X)
  report("from RPY: from_rpy(SE3, r, p, y)", a -> from_rpy(SE3, a, 0.2, -0.3), s)
  report("to RPY: rpy(X)", rpy, X)
  report("slerp: interp(q, r, 0.3)", q -> interp(q, r, 0.3), q)
  report("interpolate: interp(X, Y, 0.3)", X -> interp(X, Y, 0.3), X)
  report("adjoint: Ad(X)", Ad, X)
  report("twist exponential: exp(S)", exp, S)
  report("B-spline: curve(t)", t -> curve(t), s)
end

main()
