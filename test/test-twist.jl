using SpatialMath
using LinearAlgebra
using Random
using StaticArrays

@testset "construct twists" begin
  S = Twist3([1, 2, 3, 4, 5, 6])
  @test S isa Twist3{Float64}
  @test linear(S) == [1, 2, 3]
  @test angular(S) == [4, 5, 6]
  @test linear(S) isa SVector{3} && angular(S) isa SVector{3}
  for U in (
    Twist3([1, 2, 3], [4, 5, 6]),
    Twist3((1, 2, 3), SA[4.0, 5.0, 6.0]),
    Twist3((1, 2, 3, 4, 5, 6)),
    Twist3(S),
    Twist3{Float64}([1, 2, 3], [4, 5, 6]),
  )
    @test U isa Twist3{Float64} && U.S == 1:6
  end
  @test Twist3{Float32}(1:6) isa Twist3{Float32}
  @test Twist3(1.0f0:6.0f0) isa Twist3{Float32}
  @test Twist3{BigFloat}(S) isa Twist3{BigFloat}
  @test [S, Twist3{Float32}(S)] isa Vector{Twist3{Float64}}
  @test_throws DimensionMismatch Twist3([1, 2, 3])
  @test_throws DimensionMismatch Twist3([1, 2], [4, 5, 6])
  @test_throws DimensionMismatch Twist3(zeros(3, 3))

  U = Twist2([1, 2, 3])
  @test U isa Twist2{Float64}
  @test linear(U) == [1, 2]
  @test angular(U) === 3.0
  @test Twist2([1, 2], 3).S == Twist2((1, 2), 3.0).S == Twist2(U).S == U.S
  @test Twist2{Float32}([1, 2], 3) isa Twist2{Float32}
  @test_throws DimensionMismatch Twist2(1:6)
  @test_throws DimensionMismatch Twist2([1, 2, 3], 4)
  @test_throws DimensionMismatch Twist2(zeros(4, 4))
end

@testset "matrix and vector forms" begin
  S = Twist3(1:6)
  A = [0 -6 5 1; 6 0 -4 2; -5 4 0 3; 0 0 0 0]
  @test matrix(S) == A
  @test SpatialMath.TransformsND.skewa(S) == A
  @test vec(S) == 1:6
  @test Twist3(A).S == Twist3(A; check = false).S == S.S
  U = Twist2(1:3)
  B = [0 -3 1; 3 0 2; 0 0 0]
  @test matrix(U) == B
  @test vec(U) == 1:3
  @test Twist2(B).S == Twist2(B; check = false).S == U.S

  @test_throws DomainError Twist3(Matrix(1.0I, 4, 4))
  @test_throws DomainError Twist2(Matrix(1.0I, 3, 3))
  @test_throws DomainError Twist3([zeros(3, 4); 0 0 0 1])
  @test_throws DomainError Twist2([0 1 0; 1 0 0; 0 0 0])
end

@testset "algebra of $(nameof(P))" for (P, n) in ((Twist2, 3), (Twist3, 6))
  S = P(1:n)
  @test S * 2 == 2 * S == P(2:2:2n)
  @test S / 2 == P((1:n) / 2)
  @test inv(S) == -S == P(-1:-1:-n)
  @test zero(P) == one(P) == zero(S) == one(S) == P(zeros(n))
  @test zero(P) isa P{Float64} && one(P{Float32}) isa P{Float32}
  @test S != 2 * S
  @test S == P{Float32}(S) && hash(S) == hash(P{Float32}(S))
  @test S ≈ S * (1 + 1e-12)
  @test !(S ≈ S * 1.01)
  @test isapprox(S, S * 1.01; rtol = 0.1)
  @test [S, S] .* 2 == [2 * S, 2 * S]
end

@testset "show twists" begin
  for S in (Twist2([1, 2.5, -3]), Twist3(1:6), Twist3{Float32}(1:6))
    U = eval(Meta.parse(repr(S)))
    @test U == S && typeof(U) == typeof(S)
  end
  @test repr(Twist2(1:3)) == "Twist2([1.0, 2.0, 3.0])"
  text = MIME("text/plain")
  @test repr(text, Twist2(1:3)) == "Twist2{Float64}:\n v = [1.0, 2.0]\n ω = 3.0"
  @test repr(text, Twist3{Float32}(1:6)) ==
        "Twist3{Float32}:\n v = [1.0, 2.0, 3.0]\n ω = [4.0, 5.0, 6.0]"
end

@testset "unit twists" begin
  u = normalize([1, 2, 3])
  @test vec(unit_revolute(Twist3, [1, 2, 3], [0, 0, 0])) ≈ [0; 0; 0; u]
  # reference values from spatialmath-python
  @test vec(unit_revolute(Twist3, [1, 2, 3], (4, 5, 6); pitch = 0.5)) ≈ [
    0.935414346693485, -1.3363062095621219, 1.20267558860591,
    0.2672612419124244, 0.5345224838248488, 0.8017837257372732,
  ]
  @test vec(unit_prismatic(Twist3, [1, 2, 3])) ≈ [u; 0; 0; 0]
  @test vec(unit_revolute(Twist2, [1, 2])) == [2, -1, 1]
  @test vec(unit_prismatic(Twist2, [1, 2])) ≈ [normalize([1, 2]); 0]
  @test unit_revolute(Twist3{Float32}, [0, 0, 1], [1, 0, 0]) isa Twist3{Float32}
  @test_throws DomainError unit_revolute(Twist3, [0, 0, 0], [1, 2, 3])
  @test_throws DomainError unit_prismatic(Twist2, [0, 0])
  @test_throws DimensionMismatch unit_revolute(Twist2, [1, 2, 3])
end

@testset "elementary twists" begin
  e(k, x) = [i == k ? x : 0.0 for i in 1:6]
  for (k, f) in enumerate((Tx, Ty, Tz, Rx, Ry, Rz))
    @test vec(f(Twist3, 0.3)) == e(k, 0.3)
  end
  for (k, f) in ((4, Rx), (5, Ry), (6, Rz))
    @test vec(f(Twist3, 90; unit = :deg)) ≈ e(k, π / 2)
  end
  @test vec(Tx(Twist2, 2)) == [2, 0, 0]
  @test vec(Ty(Twist2, 2)) == [0, 2, 0]
  @test Rx(Twist3{Float32}, 1) isa Twist3{Float32}
  @test_throws ArgumentError Rx(Twist3, 1; unit = :grad)
end

@testset "predicates" begin
  R = unit_revolute(Twist3, [1, 2, 3], [4, 5, 6])
  P = unit_prismatic(Twist3, [1, 2, 3])
  H = unit_revolute(Twist3, [1, 2, 3], [4, 5, 6]; pitch = 0.1)
  @test isrevolute(R) && !isprismatic(R)
  @test !isrevolute(P) && isprismatic(P)
  @test !isrevolute(H) && !isprismatic(H)
  @test all(isunittwist, (R, P, H))
  @test !any(isunittwist, (2 * R, P / 2, 3 * H, zero(R)))
  @test isrevolute(2 * R)

  R2, P2 = unit_revolute(Twist2, [1, 2]), unit_prismatic(Twist2, [1, 2])
  @test isrevolute(R2) && !isprismatic(R2) && isunittwist(R2) && !isunittwist(2 * R2)
  @test !isrevolute(P2) && isprismatic(P2) && isunittwist(P2) && !isunittwist(2 * P2)

  # the null twist
  @test isprismatic(zero(Twist3)) && !isrevolute(zero(Twist3)) && !isunittwist(zero(Twist3))

  # tolerance
  N = Twist3([1, 0, 0], [0, 0, 1e-12])
  @test !isprismatic(N) && isprismatic(N; tol = 1e5)
  @test isprismatic(Twist3([1, 0, 0], [0, 0, 1e-15]))
  @test isunittwist(Twist3{Float32}(R)) && isrevolute(Twist3{Float32}(R))
end

@testset "normalize" begin
  S = Twist3([1, 2, 3], [0.4, -0.5, 0.6])
  U = normalize(S)
  @test isunittwist(U) && norm(angular(U)) ≈ 1
  @test vec(U) ≈ vec(S) / norm(angular(S))
  @test vec(normalize(Twist3([3, 4, 0, 0, 0, 0]))) ≈ [0.6, 0.8, 0, 0, 0, 0]
  # a negligible rotation is dropped
  @test vec(normalize(Twist3([3, 4, 0, 0, 0, 1e-17]))) ≈ [0.6, 0.8, 0, 0, 0, 0]
  @test vec(normalize(Twist2([1, 2, -0.5]))) == [2, 4, -1]
  @test vec(normalize(Twist2([3, 4], 0))) ≈ [0.6, 0.8, 0]
  @test normalize(Twist3{Float32}(S)) isa Twist3{Float32}
  @test normalize(Twist2{Float32}([3, 4, 0])) isa Twist2{Float32}
  @test_throws DomainError normalize(zero(Twist3))
  @test_throws DomainError normalize(zero(Twist2))
end

@testset "theta, pitch and pole" begin
  S = Twist3([1, 2, 3], [0.4, -0.5, 0.6])
  @test theta(S) ≈ 0.8774964387392122
  @test pitch(S) ≈ 1.558441558441558
  @test pole(S) ≈ [-3.5064935064935066, -0.7792207792207795, 1.6883116883116884]
  @test normalize(S) * theta(S) ≈ S
  @test pitch(Twist3([0, 0, 4], [0, 0, 2])) == 2
  @test pitch(unit_revolute(Twist3, [0, 0, 1], [1, 2, 0]; pitch = 3)) == 3
  @test pitch(unit_revolute(Twist3, [1, 2, 3], [4, 5, 6])) ≈ 0 atol = 1e-15
  @test pitch(unit_prismatic(Twist3, [1, 2, 3])) == Inf

  # the pole is the point of the axis closest to the origin
  a, q = normalize([1, 2, 3]), [4, 5, 6]
  @test pole(3 * unit_revolute(Twist3, a, q; pitch = 2)) ≈ q - dot(a, q) * a

  U = Twist2([1, 2, -0.5])
  @test theta(U) == 0.5
  @test pole(U) == [4, -2]
  @test pole(unit_revolute(Twist2, [1, 2])) == [1, 2]
  @test !any(isfinite, pole(unit_prismatic(Twist2, [1, 2])))
end
