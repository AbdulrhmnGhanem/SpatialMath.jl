using SpatialMath
using LinearAlgebra
using StaticArrays

const SPATIAL_VECTORS =
  (SpatialVelocity, SpatialAcceleration, SpatialForce, SpatialMomentum)

@testset "construct $V" for V in SPATIAL_VECTORS
  x = V([1, 2, 3, 4, 5, 6])
  @test x isa V{Float64}
  @test x isa SpatialVector{Float64}
  @test x isa (V in (SpatialVelocity, SpatialAcceleration) ? SpatialM6 : SpatialF6)
  @test vec(x) === SA[1.0, 2, 3, 4, 5, 6]
  @test linear(x) === SA[1.0, 2, 3]
  @test angular(x) === SA[4.0, 5, 6]
  @test V((1, 2, 3, 4, 5, 6)) === x
  @test V([1, 2, 3], (4, 5, 6)) === x
  @test V(SA[1.0f0, 2, 3, 4, 5, 6]) isa V{Float32}
  @test V{Float32}(x) isa V{Float32}
  @test V(x) === x
  @test eltype(V(big.(1:6))) == BigFloat
  @test eltype([V{Float32}(x), x]) == V{Float64}
  @test V.(eachcol([1:6 7:12])) isa Vector{V{Float64}}
  @test_throws DimensionMismatch V([1, 2, 3])
  @test_throws DimensionMismatch V([1, 2, 3], [4, 5])
  @test (@inferred V(SA[1, 2, 3], SA[4, 5, 6])) === x
end

@testset "linear operations on $V" for V in SPATIAL_VECTORS
  r1, r2 = SVector(1:6...), SVector(7:12...)
  x, y = V(r1), V(r2)
  @test vec(x + y) == r1 + r2
  @test vec(x - y) == r1 - r2
  @test vec(-x) == -r1
  @test 2x == x * 2 == x + x == x / 0.5
  @test sum([x, y]) == x + y
  @test zero(V) + x == x == x + zero(x)
  @test zero(V{Float32}) isa V{Float32}
  @test x == V(r1) != y
  @test hash(x) == hash(V(r1))
  @test x ≈ V(r1 .+ 1e-12) && !(x ≈ y)
  @test isapprox(x, V(r1 .+ 0.01); atol = 0.1)
  @test [x, y] .+ x == [x + x, y + x]
  for W in SPATIAL_VECTORS
    W === V && continue
    @test_throws MethodError x + W(r2)
    @test_throws MethodError x - W(r2)
    @test x != W(r1)
  end
  @test (@allocated 2x + y) == 0
end

@testset "show $V" for V in SPATIAL_VECTORS
  x = V(1:6)
  @test repr(x) == "$V([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])"
  @test eval(Meta.parse(repr(x))) == x
  @test repr(MIME("text/plain"), x) ==
        "$V{Float64}:\n linear:  1.0  2.0  3.0\n angular: 4.0  5.0  6.0"
end

const V1 = SpatialVelocity(1:6)
const S2 = SA[6.0, -5, 4, 3, -2, 1]

@testset "cross products" begin
  # Golden values from spatialmath-python.
  @test V1 × SpatialVelocity(S2) === SpatialAcceleration([58, 28, -58, 17, 14, -23])
  @test V1 × SpatialForce(S2) === SpatialForce([50, 20, -50, 40, 28, -40])
  @test V1 × SpatialMomentum(S2) === SpatialForce([50, 20, -50, 40, 28, -40])
  @test V1 × SpatialAcceleration(S2) === SpatialAcceleration([58, 28, -58, 17, 14, -23])
  @test V1 × V1 == zero(SpatialAcceleration)
  @test_throws MethodError SpatialForce(S2) × V1
  @test_throws MethodError SpatialAcceleration(S2) × V1

  # Both products together keep the scalar product constant: d(f·m) = 0.
  m, f = SpatialVelocity([3, 1, -4, 1, 5, 9]), SpatialForce(S2)
  @test dot(V1 × f, m) + dot(f, V1 × m) == 0
end

@testset "scalar product" begin
  @test dot(SpatialForce(S2), V1) == dot(V1, SpatialForce(S2)) == 16
  @test dot(SpatialMomentum(S2), V1) == 16
  @test_throws MethodError dot(V1, V1)
  @test_throws MethodError dot(SpatialForce(S2), SpatialForce(S2))
end
