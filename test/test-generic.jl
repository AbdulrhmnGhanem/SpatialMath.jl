# Element types other than Float64: dual numbers, BigFloat and Float32.
using ForwardDiff: ForwardDiff, Dual
using LinearAlgebra, StaticArrays
using SpatialMath.Transforms3D, SpatialMath.Transforms2D, SpatialMath.TransformsND
using SpatialMath.Vectors, SpatialMath.Angle
using SpatialMath.Quaternions: r2q, q2r, qslerp
using Statistics: mean

_numbers(x::Number) = [x]
_numbers(x::AbstractArray) = reduce(vcat, map(_numbers, collect(vec(x))))
_numbers(x::Union{Tuple,NamedTuple}) = reduce(vcat, map(_numbers, collect(values(x))))
_numbers(X::AbstractPose) = collect(vec(matrix(X)))
_numbers(x) = collect(vec(x))

"""
Largest difference of the Jacobian of `f` at `x` from finite differences in `BigFloat`,
in the given columns.

It takes one column at a time, always with the same type of dual number. That way functions
aren't compiled again for every `f` and length of `x`.
"""
function ad_error(@nospecialize(f), x; columns = eachindex(x), h = big"1e-20")
  X = BigFloat.(x)
  return maximum(columns) do i
    y = _numbers(f([Dual(Float64(x[j]), Float64(i == j)) for j in eachindex(x)]))
    e = [i == j ? h : zero(h) for j in eachindex(x)]
    d = (_numbers(f(X + e)) - _numbers(f(X - e))) / 2h
    Float64(maximum(abs, ForwardDiff.partials.(y, 1) - d))
  end
end

const ω3, ξ6 = [0.3, -0.5, 0.7], [1.0, -2.0, 0.5, 0.3, -0.5, 0.7]
const HARD = [(rotx, 0.0), (rotx, 0.8), (roty, 3.0), (rotx, π), (roty, π), (rotz, π)]
# A rotation or a pose with coordinates x around a base rotation
_near((rot, θ), x) = rot(eltype(x)(Float64(θ))) * trexp(x[1:3])
_nearpose((rot, θ), x) =
  SE3(rt2tr(rot(eltype(x)(Float64(θ))), (1, 2, 3)) * trexp(x[1:6]))

@testset "derivatives of exponentials" begin
  for w in (ω3, zeros(3), [1e-9, 0, 2e-9], [2.0, 0, 0], [0, Float64(π), 0])
    @test ad_error(rodrigues, w) < 1e-10
    @test ad_error(exp2jac, w) < 1e-10
    @test ad_error(trexp, [1; -2; 0.5; w]) < 1e-10
    @test ad_error(x -> exp(Twist3(x)), [1; -2; 0.5; w]) < 1e-10
    @test ad_error(x -> from_eulervec(UnitQuaternion, x), w) < 1e-10
    @test ad_error(x -> rotvelxform(x; inverse = true, representation = :exp), w) < 1e-10
    @test ad_error(trexp2, [1, 2, w[2]]) < 1e-10
  end
  H = ForwardDiff.jacobian(x -> ForwardDiff.jacobian(rodrigues, x), zeros(3))
  @test all(isfinite, H)
end

@testset "derivatives of logarithms" begin
  for R in HARD
    @test ad_error(x -> Twist3(_nearpose(R, x)), zeros(6)) < 1e-9
    @test ad_error(x -> eulervec(UnitQuaternion(_nearpose(R, x))), zeros(6)) < 1e-9
    @test ad_error(x -> UnitDualQuaternion(_nearpose(R, x)), zeros(6)) < 1e-9
    @test ad_error(x -> r2q(_near(R, x)), zeros(3)) < 1e-9
    @test ad_error(x -> interp(_nearpose(R, x), 0.25), zeros(6)) < 1e-9
  end
  for θ in (0.0, 1e-3, 3.0)
    @test ad_error(x -> Twist2(SE2(x[1], x[2], x[3])), [1, 2, θ]) < 1e-10
  end
end

@testset "zero lengths of dual numbers" begin
  # rounding makes the value of R * R' - I exactly zero, but not its derivatives
  for R in HARD
    @test ad_error(x -> trlog(_near(R, x); twist = true), zeros(3)) < 1e-9
  end
  ε = Dual(0.0, 1.0)
  @test isskew(SA[0 ε; ε 0])
  @test iszerovec(SA[ε, 0])
  # the angle of no rotation has no derivative, but it does have a value
  for (θ, v) in (tr2angvec(rotx(ε)), angvec(Rx(UnitQuaternion, ε)))
    @test ForwardDiff.value(θ) == 0
    @test ForwardDiff.value.(v) == [0, 0, 0]
  end
  # a unit translation whose rotation varies
  @test ForwardDiff.value.(trexp(SA[1, 0, 0, 0, 0, ε], 2.0)) == transl(2, 0, 0)
  @test isprismatic(Twist3((1, 0, 0, 0, 0, ε)))
end

@testset "a distance of zero has a value for dual numbers" begin
  v = ForwardDiff.value
  θ = Dual(0.3, 1.0)
  for m in 0:6
    @test v(angdist(Rx(SO3, θ), Rx(SO3, 0.3); metric = m)) ≈ 0 atol = 1e-15
  end
  @test v(angdist(Rx(UnitQuaternion, θ), Rx(UnitQuaternion, 0.3))) == 0
  @test v(theta(Twist3((1, 0, 0, 0, 0, Dual(0.0, 1.0))))) == 0
  s = SpatialMath.Geometry2D.LineSegment2((0.0, 0.0), (2.0, 0.0))
  @test v(SpatialMath.Geometry2D.distance(s, (1.0, Dual(0.0, 1.0)))) == 0
end

@testset "derivatives at gimbal lock" begin
  # roll is zero there, so a changing yaw is seen as such
  for order in (:zyx, :xyz, :yxz), pitch in (π / 2, -π / 2)
    f(yaw) = tr2rpy(rpy2r(0, pitch, yaw; order); order)
    @test ForwardDiff.derivative(f, 0.3) ≈ [0, 0, 1]
  end
  R = SA[0 0 1; 0 1 0; -1 0 0] # the elements are exactly zero
  @test ForwardDiff.derivative(θ -> tr2rpy(rotz(θ) * R), 0.0) ≈ [0, 0, 1]
  for θ in (0.0, Float64(π))
    @test ForwardDiff.derivative(ψ -> tr2eul(eul2r(0, θ, ψ)), 0.3) ≈ [0, 0, 1]
  end
end

@testset "derivatives of slerp between equal rotations" begin
  @test ForwardDiff.derivative(θ -> vec(interp(Rx(UnitQuaternion, θ), 0.25)), 0.0) ≈
        [0, 0.125, 0, 0]
  for R in HARD
    q(x) = UnitQuaternion(SO3(_near(R, x)))
    @test ad_error(x -> interp(q(x[1:3]), q(x[4:6]), 0.25), zeros(6)) < 1e-9
  end
end

@testset "derivatives of screw interpolation between equal poses" begin
  X(R, x) = UnitDualQuaternion(_nearpose(R, x))
  for R in HARD, s in (0, 0.25, 1)
    @test ad_error(x -> SE3(interp(X(R, x), s)), zeros(6)) < 1e-9
    @test ad_error(x -> SE3(interp(X(R, x[1:6]), X(R, x[7:12]), s)), zeros(12)) < 1e-9
  end
  # the same rotation, but another position
  Y(x) = UnitDualQuaternion(SE3(3, 2, 0) * _nearpose(HARD[2], x))
  @test ad_error(x -> SE3(interp(X(HARD[2], x[1:6]), Y(x[7:12]), 0.25)), zeros(12)) < 1e-9
end

@testset "derivative of angdist between equal rotations" begin
  # 1 - cos(θ/2) is smooth, unlike the angle itself
  for P in (SO3, SE3, UnitQuaternion)
    d(θ) = angdist(Rx(P, θ), Rx(P, 0.3); metric = 0)
    @test ForwardDiff.derivative(d, 0.3) ≈ 0 atol = 1e-15
    @test ForwardDiff.derivative(d, 0.8) ≈ sin(0.25) / 2
    @test d(0.8) ≈ 1 - cos(0.25)
  end
end

@testset "derivatives of splines" begin
  poses(x) = [SE3(trexp(x[(6k-5):(6k)])) for k in 1:5]
  times = [0, 1, 2.2, 3, 4]
  generic = [0.3ξ6; 0.5ξ6; 0.2; 1; 2; 0.1; 0.9; 0.2; 1; 1; 1; -0.2; 0.4; 0.5; ξ6]
  turning = reduce(vcat, [[0, 0, 0, 0, 0, 0.3k] for k in 1:5]) # constant rate about z
  columns = (2, 6, 7, 17, 24, 28)
  for c in (generic, turning, zeros(30))
    @test ad_error(x -> BSplineSE3(poses(x))(0.375), c; columns) < 1e-9
    @test ad_error(x -> derivative(BSplineSE3(poses(x)), 0.375), c; columns) < 1e-9
    S(x) = InterpSplineSE3(eltype(x).(times), poses(x))
    @test ad_error(x -> matrix(S(x)(1.375)), c; columns) < 1e-9
    s = BSplineSE3(poses(c))
    Ẋ = ForwardDiff.derivative(t -> matrix(s(t)), 0.375)
    @test vexa(matrix(inv(s(0.375))) * Ẋ) ≈ vec(derivative(s, 0.375)) atol = 1e-12
  end
end

@testset "wrapping dual numbers" begin
  for wrap in (wrap_mpi_pi, wrap_0_2pi, wrap_0_pi, wrap_mpi2_pi2)
    @test all(x -> ad_error(x -> wrap(x[1]), [x]) < 1e-12, (0.3, 2.0, 4.0, 7.0, -4.0, -8.0))
    @test wrap(Dual(4.0f0, 1.0f0)) isa Dual{Nothing,Float32}
    @test ForwardDiff.value(wrap(Dual(big(4.0), big(1.0)))) == wrap(big(4.0))
  end
end

@testset "integer axes keep the precision of the angle" begin
  @test trexp([0, 0, 1], 0.3f0) isa SMatrix{3,3,Float32}
  @test trexp([1, 2, 3, 0, 0, 1], 0.3f0) isa SMatrix{4,4,Float32}
  @test rodrigues([0, 0, 1], 0.3f0) isa SMatrix{3,3,Float32}
  @test from_angvec(SE3, 0.3f0, [1, 1, 0]) isa SE3{Float32}
  third = big(1) / 3
  R = angvec2r(third, [1, 1, 0])
  @test tr(R) ≈ 1 + 2cos(third) rtol = 1e-70
end

@testset "tolerances of vector tests for Float32" begin
  for k in 1:20
    v = Float32[k, 1, 3]
    @test isunitvec(v / norm(v))
    @test isunittwist(unittwist([v; reverse(v)]))
    @test isunittwist2(unittwist2(v))
  end
  @test iszerovec(Float32[1.0f-7, 0])
  @test removesmall(Float32[1, 1.0f-7]) == [1, 0]
  @test !isunitvec(Float32[1.001, 0, 0])
  @test !iszerovec([1e-7, 0])
end

@testset "ctraj in other precisions" begin
  X, Y = SE3(big.([0, 0, 0])), SE3(big.([1, 0, 0]))
  # 9τ²/4 at τ = 1/6
  @test translation(ctraj(X, Y, 7)[2])[1] ≈ 1 // big(16) rtol = 1e-70
  @test ctraj(Rx(SE3, 0.1f0), Rx(SE3, 0.5f0), 4) isa Base.Vector{SE3{Float32}}
end

@testset "Float32 stays Float32" begin
  P = Float32[0 1 2 0.5; 0 0.3 1 2]
  @test ICP2d(P, P) isa SMatrix{3,3,Float32}
  L = from_points(Line3, Float32[0.1, 0.2, -0.3], Float32[0.6, -0.5, 0.4])
  hit = SpatialMath.intersect_volume(L, (-1, 1, -1, 1, -1, 1))
  @test eltype(hit.lam) == Float32
  @test eltype(hit.p[1]) == Float32
end

@testset "derivatives of the mean rotation" begin
  M(x) = mean([SO3(trexp(x[1:3])), SO3(trexp(x[4:6])), SO3(trexp(x[7:9]))])
  @test ad_error(M, [ω3; ω3; ω3]) < 1e-9
  @test ad_error(M, [ω3; -ω3; 2ω3]) < 1e-9
  @test ad_error(M, [0, 0, 0, 0, 0, 0.6, 0, 0, -0.6]) < 1e-9
end

@testset "nearly opposite vectors in BigFloat" begin
  b = big.([-1.0, 1e-20, 0.0])
  R = rotation(from_two_vectors(SO3, big.([1, 0, 0]), b))
  @test norm(R * [1, 0, 0] - b / norm(b)) < 1e-70
end
