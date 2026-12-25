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

@testset "exponential" begin
  S = Twist3([1, 2, 3], [0.4, -0.5, 0.6])
  # reference values from spatialmath-python
  @test matrix(exp(S)) ≈ [
    0.7140753634021542 -0.6196565105099437 -0.3257640010263893 -0.3120743166049921
    0.43216494552774976 0.7562609655231478 -0.49122582574921003 1.3755785788477743
    0.550753879005022 0.20998847827591904 0.8078211458932512 3.3543650267764735
    0 0 0 1
  ]
  H = unit_revolute(Twist3, [1, 2, 3], [4, 5, 6]; pitch = 0.5)
  @test matrix(exp(H, 30; unit = :deg)) ≈ [
    0.875595017799836 -0.38175263483784205 0.29597008395861607 0.7005314287532831
    0.420031090899431 0.9043038598460277 -0.07621293686382875 -0.6044283826146636
    -0.23855239986623264 0.1910483050485956 0.9521519299230138 0.495962983229209
    0 0 0 1
  ]
  @test matrix(exp(Twist2([1, 2, 0.5]))) ≈ [
    0.8775825618903728 -0.479425538604203 0.46918132476989705
    0.479425538604203 0.8775825618903728 2.1625370306360665
    0 0 1
  ]
  @test exp(S, 0.7) ≈ exp(S * 0.7)
  @test exp(S, 0) == one(SE3)
  @test exp(unit_revolute(Twist2, [1, 2]), π / 2) ≈ SE2([0 -1 3; 1 0 1; 0 0 1])
  @test exp(unit_revolute(Twist2, [1, 0]), 90; unit = :deg) ≈ SE2([0 -1 1; 1 0 -1; 0 0 1])
  @test translation(exp(unit_prismatic(Twist3, [0, 0, 2]), 3)) == [0, 0, 3]
  # points on the axis do not move
  @test exp(unit_revolute(Twist3, [1, 2, 3], [4, 5, 6]), 2) * [5, 7, 9] ≈ [5, 7, 9]
  @test_throws ArgumentError exp(unit_prismatic(Twist3, [0, 0, 2]), 3; unit = :deg)
  @test_throws ArgumentError exp(unit_prismatic(Twist2, [0, 2]), 3; unit = :deg)
  @test_throws ArgumentError exp(S, 3; unit = :grad)
end

@testset "twist of a pose" begin
  T = SE3([0 0 1 1; 0 1 0 2; -1 0 0 3; 0 0 0 1])
  @test vec(Twist3(T)) ≈ [-π / 2, 2, π, 0, π / 2, 0]
  @test SE3(Twist3(T)) ≈ T
  @test matrix(Twist3(T)) ≈ log(Matrix(matrix(T)))
  X = SE2([0 -1 1; 1 0 2; 0 0 1])
  @test vec(Twist2(X)) ≈ [3π / 4, π / 4, π / 2]
  @test SE2(Twist2(X)) ≈ X
  @test Twist3(one(SE3)) == zero(Twist3)
  @test Twist2(one(SE2)) == zero(Twist2)
  @test Twist3(SE3([1 0 0 1; 0 1 0 2; 0 0 1 3; 0 0 0 1])) == Twist3([1, 2, 3, 0, 0, 0])
  @test Twist3{Float32}(T) isa Twist3{Float32}

  # round trips over the range of angles, including 0 and π
  for θ in (0, 1e-9, 1e-4, 0.1, 1, 3, π - 1e-4, π - 1e-9, π)
    S = unit_revolute(Twist3, [1, 2, 3], [4, 5, 6]; pitch = 0.5) * θ
    @test Twist3(exp(S)) ≈ S atol = 1e-12 rtol = 1e-6
    @test exp(Twist3(exp(S))) ≈ exp(S)
    U = unit_revolute(Twist2, [4, 5]) * θ
    @test Twist2(exp(U)) ≈ U atol = 1e-12
    @test Twist2(exp(-U)) ≈ -U atol = 1e-12
  end
end

@testset "compose twists" begin
  S, U = Twist3([1, 2, 3], [0.4, -0.5, 0.6]), Twist3([0.3, -0.2, 0.1], [-0.7, 0.8, 0.9])
  @test vec(S * U) ≈ [
    0.749725985778839, -0.15640668728526125, 3.9276253213730103,
    -0.7734000808245279, -0.05746796356956898, 1.304357340056604,
  ]
  S2, U2 = Twist2([1, 2, 0.5]), Twist2([-1, 0.5, -1.2])
  @test vec(S2 * U2) ≈ [-1.3565476043009512, 2.4654207392342893, -0.7]
  for (A, B) in ((S, U), (S2, U2))
    @test exp(A * B) ≈ exp(A) * exp(B)
    @test A * inv(A) ≈ zero(A) atol = 1e-15
    @test A * one(A) ≈ A
    @test exp(inv(A)) ≈ inv(exp(A))
    @test exp(prod([A, B, A])) ≈ exp(A) * exp(B) * exp(A)
    @test prod(typeof(A)[]) == one(A)
    @test A * exp(B) == exp(A) * exp(B) == exp(A) * B
  end
  @test_throws MethodError S * S2
end

@testset "adjoints" begin
  S, U = Twist3([1, 2, 3], [0.4, -0.5, 0.6]), Twist3([0.3, -0.2, 0.1], [-0.7, 0.8, 0.9])
  S2, U2 = Twist2([1, 2, 0.5]), Twist2([-1, 0.5, -1.2])
  # reference values from spatialmath-python
  @test ad(S) ≈ [
    0 -0.6 -0.5 0 -3 2
    0.6 0 -0.4 3 0 -1
    0.5 0.4 0 -2 1 0
    0 0 0 0 -0.6 -0.5
    0 0 0 0.6 0 -0.4
    0 0 0 0.5 0.4 0
  ]
  @test Ad(S)[1:3, 4:6] ≈ [
    -0.6920337409004161 -2.2479196813458597 2.7589721939735634
    2.567145565886928 -2.013022116616024 -0.8406311399819976
    -1.1171343536151492 0.6163765981103715 0.6014129454410532
  ]
  @test ad(S2) == [0 -0.5 2; 0.5 0 -1; 0 0 0]
  @test Ad(S2) ≈ [
    0.8775825618903728 -0.479425538604203 2.1625370306360665
    0.479425538604203 0.8775825618903728 -0.46918132476989705
    0 0 1
  ]
  for (A, B) in ((S, U), (S2, U2))
    @test Ad(A) ≈ exp(Matrix(ad(A)))
    # Ad(A) maps B as conjugation by exp(A) does
    P, X = typeof(A), matrix(exp(A))
    @test Ad(A) * vec(B) ≈ vec(P(X * matrix(B) / X; check = false))
    @test exp(P(Ad(A) * vec(B))) ≈ exp(A) * exp(B) * inv(exp(A))
    @test Ad(A * B) ≈ Ad(A) * Ad(B)
    @test Ad(inv(A)) ≈ inv(Ad(A))
    M, N = matrix(A), matrix(B)
    @test ad(A) * vec(B) ≈ vec(P(M * N - N * M))
  end
end

@testset "type stability and allocations" begin
  # called through a function, so that global variables don't count
  allocs(f, args...) = (f(args...); @allocated f(args...))
  for S in (Twist2([1, 2, 0.5]), Twist3([1, 2, 3], [0.4, -0.5, 0.6]))
    P, X = typeof(S), @inferred exp(S)
    for f in (vec, matrix, linear, angular, inv, theta, pole, normalize, isrevolute, Ad, ad)
      @inferred f(S)
      @test allocs(f, S) == 0
    end
    @test (@inferred P(X)) isa P
    @test (@inferred S * S) isa P
    @test (@inferred S * X) isa typeof(X)
    @test allocs(*, S, S) == 0
    @test allocs(exp, S, 0.5) == 0
  end
  S = Twist3{BigFloat}([1, 2, 3], [0.4, -0.5, 0.6])
  @test Twist3(exp(S)) isa Twist3{BigFloat}
  @test Twist3(exp(S)) ≈ S rtol = big"1e-60"
  @test exp(Twist3{Float32}(S)) isa SE3{Float32}
end

@testset "axis line" begin
  L = SpatialMath.line(Twist3([1, 2, 3], [0.4, -0.5, 0.6]))
  @test L isa Line3
  # reference values from spatialmath-python
  @test L.v ≈ [-0.37662337662337675, -2.779220779220779, -2.064935064935065]
  @test L.w == [0.4, -0.5, 0.6]
  a, q = [1, 2, 3], [4, 5, 6]
  M = SpatialMath.line(unit_revolute(Twist3, a, q; pitch = 0.5) * 2)
  # both points lie on the line, whose moment is ω × p
  @test cross(M.w, q) ≈ M.v
  @test cross(M.w, q + a) ≈ M.v
  @test cross(M.w, pole(unit_revolute(Twist3, a, q))) ≈ M.v
  @test_throws DomainError SpatialMath.line(unit_prismatic(Twist3, a))
end

@testset "from_rpy" begin
  S = from_rpy(Twist3, 0.1, 0.2, 0.3)
  @test S isa Twist3{Float64}
  @test exp(S) ≈ from_rpy(SE3, 0.1, 0.2, 0.3)
  D = from_rpy(Twist3, 10, 20, 30; unit = :deg, order = :xyz)
  @test exp(D) ≈ from_rpy(SE3, 10, 20, 30; unit = :deg, order = :xyz)
  @test from_rpy(Twist3, 0, 0, 0.3) ≈ Rz(Twist3, 0.3)
end

@testset "random twists" begin
  S = rand(Xoshiro(1), Twist3)
  @test S isa Twist3{Float64}
  @test S == Twist3(rand(Xoshiro(1), SE3))
  @test rand(Twist3{Float32}) isa Twist3{Float32}
  @test rand(Twist3, 3) isa Vector{Twist3{Float64}}
  @test all(x -> 5 <= x <= 6, translation(exp(rand(Twist3; xrange = (5, 6))))[1])
  U = rand(Xoshiro(1), Twist2)
  @test U isa Twist2{Float64} && U == Twist2(rand(Xoshiro(1), SE2))
  @test rand(Twist2{Float32}) isa Twist2{Float32}
  @test rand(Twist2, 3) isa Vector{Twist2{Float64}}
  for _ in 1:20
    X = rand(SE2)
    @test Ad(Twist2(X)) ≈ Ad(X)
    @test exp(Twist2(X)) ≈ X
    T = rand(SE3)
    @test Ad(Twist3(T)) ≈ Ad(T)
    @test exp(Twist3(T)) ≈ T
  end
end
