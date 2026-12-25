using SpatialMath.Vectors
using Symbolics
using LinearAlgebra
using StaticArrays: SA, SVector


@testset "unitvec" begin
  @test unitvec([1, 0, 0]) ≈ [1, 0, 0]
  @test unitvec([0, 1, 0]) ≈ [0, 1, 0]
  @test unitvec([0, 0, 1]) ≈ [0, 0, 1]

  @test unitvec((1, 0, 0)) ≈ [1, 0, 0]
  @test unitvec((0, 1, 0)) ≈ [0, 1, 0]
  @test unitvec((0, 0, 1)) ≈ [0, 0, 1]

  @test unitvec([9, 0, 0]) ≈ [1, 0, 0]
  @test unitvec([0, 9, 0]) ≈ [0, 1, 0]
  @test unitvec([0, 0, 9]) ≈ [0, 0, 1]

  @test_throws DomainError unitvec([0, 0, 0])
  @test_throws DomainError unitvec([0])
  @test_throws DomainError unitvec(0)
end

@testset "isunitvec" begin
  @test isunitvec([1, 0, 0])
  @test isunitvec((1, 0, 0))
  @test isunitvec([1, 0, 0])

  @test !isunitvec([9, 0, 0])
  @test !isunitvec((9, 0, 0))
  @test !isunitvec([9, 0, 0])

  @test isunitvec(1)
  @test isunitvec([1])
  @test isunitvec(-1)
  @test isunitvec([-1])

  @test !isunitvec(2)
  @test !isunitvec([2])
  @test !isunitvec(-2)
  @test !isunitvec([-2])
end


@testset "normsq" begin
  @test normsq([0, 0, 0]) ≈ 0
  @test normsq([1, 2, 3]) ≈ 14
  @test normsq([1, 2, 3]) ≈ 14
end

@testset "symbolic norm" begin
  @variables x y
  v = [x; y]
  @test isequal(norm(v), sqrt(abs2(y) + abs2(x)))
  @test isequal(normsq(v), x^2 + y^2)
end

@testset "iszerovec" begin
  @test iszerovec([0])
  @test iszerovec([0, 0])
  @test iszerovec([0, 0, 0])

  @test !iszerovec([1])
  @test !iszerovec([0, 1])
  @test !iszerovec([0, 1, 0])
end

@testset "isunittwist" begin
  @test isunittwist([1, 2, 3, 1, 0, 0])
  @test isunittwist((1, 2, 3, 1, 0, 0))
  @test isunittwist([1, 2, 3, 1, 0, 0])
  @test !isunittwist([1, 2, 3, 1, 0, 1])
  @test isunittwist([1, 0, 0, 0, 0, 0])
  @test !isunittwist([2, 0, 0, 0, 0, 0])
  @test_throws DomainError isunittwist([3, 4])
end

@testset "isunittwist2" begin
  @test isunittwist2([1, 2, 1])
  @test !isunittwist2([1, 2, 3])
  @test isunittwist2([1, 0, 0])
  @test !isunittwist2([2, 0, 0])
  @test_throws DomainError isunittwist2([3, 4])
end

@testset "unittwist" begin
  @test unittwist([0, 0, 0, 1, 0, 0]) ≈ [0, 0, 0, 1, 0, 0]
  @test unittwist([0, 0, 0, 0, 2, 0]) ≈ [0, 0, 0, 0, 1, 0]
  @test unittwist([0, 0, 0, 0, 0, -3]) ≈ [0, 0, 0, 0, 0, -1]

  @test unittwist([1, 0, 0, 1, 0, 0]) ≈ [1, 0, 0, 1, 0, 0]
  @test unittwist([1, 0, 0, 0, 2, 0]) ≈ [0.5, 0, 0, 0, 1, 0]
  @test unittwist([1, 0, 0, 0, 0, -2]) ≈ [0.5, 0, 0, 0, 0, -1]

  @test unittwist([1, 0, 0, 0, 0, 0]) ≈ [1, 0, 0, 0, 0, 0]
  @test unittwist([0, 2, 0, 0, 0, 0]) ≈ [0, 1, 0, 0, 0, 0]
  @test unittwist([0, 0, -2, 0, 0, 0]) ≈ [0, 0, -1, 0, 0, 0]

  @test isnothing(unittwist([0, 0, 0, 0, 0, 0]))
end

@testset "unittwist2" begin
  @test unittwist2([0, 0, 1]) ≈ [0, 0, 1]
  @test unittwist2([0, 0, 2]) ≈ [0, 0, 1]
  @test unittwist2([0, 0, -3]) ≈ [0, 0, -1]

  @test unittwist2([1, 0, 0]) ≈ [1, 0, 0]
  @test unittwist2([0, 2, 0]) ≈ [0, 1, 0]
  @test unittwist2([0, 0, -2]) ≈ [0, 0, -1]

  @test isnothing(unittwist2([0, 0, 0]))
end

@testset "unittwist_norm" begin
  a = unittwist_norm([0, 0, 0, 1, 0, 0])
  @test a[1] ≈ [0, 0, 0, 1, 0, 0]
  @test a[2] ≈ 1

  a = unittwist_norm([0, 0, 0, 0, 2, 0])
  @test a[1] ≈ [0, 0, 0, 0, 1, 0]
  @test a[2] ≈ 2

  a = unittwist_norm([0, 0, 0, 0, 0, -3])
  @test a[1] ≈ [0, 0, 0, 0, 0, -1]
  @test a[2] ≈ 3

  a = unittwist_norm([1, 0, 0, 1, 0, 0])
  @test a[1] ≈ [1, 0, 0, 1, 0, 0]
  @test a[2] ≈ 1

  a = unittwist_norm([1, 0, 0, 0, 2, 0])
  @test a[1] ≈ [0.5, 0, 0, 0, 1, 0]
  @test a[2] ≈ 2

  a = unittwist_norm([1, 0, 0, 0, 0, -2])
  @test a[1] ≈ [0.5, 0, 0, 0, 0, -1]
  @test a[2] ≈ 2

  a = unittwist_norm([1, 0, 0, 0, 0, 0])
  @test a[1] ≈ [1, 0, 0, 0, 0, 0]
  @test a[2] ≈ 1

  a = unittwist_norm([0, 2, 0, 0, 0, 0])
  @test a[1] ≈ [0, 1, 0, 0, 0, 0]
  @test a[2] ≈ 2

  a = unittwist_norm([0, 0, -2, 0, 0, 0])
  @test a[1] ≈ [0, 0, -1, 0, 0, 0]
  @test a[2] ≈ 2

  a = unittwist_norm([0, 0, 0, 0, 0, 0])
  @test isnothing(a[1])
  @test isnothing(a[2])
end

@testset "unittwist2_norm" begin
  a = unittwist2_norm([1, 0, 0])
  @test a[1] ≈ [1, 0, 0]
  @test a[2] ≈ 1

  a = unittwist2_norm([0, 2, 0])
  @test a[1] ≈ [0, 1, 0]
  @test a[2] ≈ 2

  a = unittwist2_norm([0, 0, -3])
  @test a[1] ≈ [0, 0, -1]
  @test a[2] ≈ 3

  a = unittwist2_norm([2, 0, -2])
  @test a[1] ≈ [1, 0, -1]
  @test a[2] ≈ 2

  a = unittwist2_norm([0, 0, 0])
  @test isnothing(a[1])
  @test isnothing(a[2])
end

@testset "static twists" begin
  S6, S3 = SA[1.0, 2, 3, 0, 0, 2], SA[1.0, 2, -4]
  @test @inferred(isunittwist(S6)) == false
  @test @inferred(isunittwist2(S3)) == false
  @test unittwist(S6) === SA[0.5, 1, 1.5, 0, 0, 1]
  @test unittwist2(S3) === SA[0.25, 0.5, -1]
  @test unittwist((1, 2, 3, 0, 0, 2)) === unittwist([1, 2, 3, 0, 0, 2]) === unittwist(S6)
  @test unittwist2_norm(S3) === (SA[0.25, 0.5, -1], 4.0)

  allocs(f, S) = @allocated f(S)
  for (f, S) in (
    (isunittwist, S6),
    (unittwist, S6),
    (unittwist_norm, S6),
    (isunittwist2, S3),
    (unittwist2, S3),
    (unittwist2_norm, S3),
  )
    allocs(f, S)
    @test allocs(f, S) == 0
  end

  # a negligible rotation must not leak into the translational magnitude
  U, θ = unittwist2_norm([3, 4, 1e-15])
  @test θ === 5.0
  @test U ≈ [0.6, 0.8, 0]

  @test_throws DimensionMismatch unittwist([1, 2, 3])
  @test_throws DimensionMismatch unittwist2([1, 2, 3, 4])
end

@testset "tolerances" begin
  @test isunitvec([1 + 10eps(), 0, 0])
  @test !isunitvec([1 + 10eps(), 0, 0]; tol = 5)
  @test !isunitvec([1 + 10eps(), 0, 0]; atol = eps(), rtol = eps())
  @test !isunitvec([1 + 100eps(), 0, 0])
  @test isunitvec([1.01, 0, 0]; atol = 0.1)

  @test iszerovec([10eps(), 0])
  @test !iszerovec([10eps(), 0]; atol = eps())
  @test !iszerovec([100eps(), 0])
  @test iszerovec([100eps(), 0]; tol = 1000)

  @test isunittwist([1, 2, 3, 1 + 10eps(), 0, 0])
  @test !isunittwist([1, 2, 3, 1 + 10eps(), 0, 0]; atol = eps(), rtol = eps())

  @test isnearzero(0)
  @test !isnearzero(1)
  @test isnearzero(-10eps())
  @test !isnearzero(-100eps())
  @test isnearzero(1e-10; tol = 1e8)
end

@testset "unitvec_norm" begin
  u, n = unitvec_norm([1, 2, 3])
  @test u ≈ [0.2672612419124244, 0.5345224838248488, 0.8017837257372732]
  @test n ≈ 3.7416573867739413
  @test @inferred(unitvec_norm(SA[0.0, 3, 4])) === (SA[0.0, 0.6, 0.8], 5.0)
  @test unitvec((0, 3, 4)) === SA[0.0, 0.6, 0.8]
  @test_throws DomainError unitvec_norm([0, 0, 0])
  @test_throws DomainError unitvec([1e-16, 0, 0])
  @test unitvec([1e-16, 0, 0]; tol = 0) == [1, 0, 0]
end

@testset "removesmall" begin
  @test removesmall([1, 2, 3]) == [1, 2, 3]
  @test removesmall([1, 2, 3, 1e-6, -1e-6]) == [1, 2, 3, 1e-6, -1e-6]
  @test removesmall([1, 2, 3, 1e-15, -1e-15]) == [1, 2, 3, 0, 0]
  @test removesmall([1, 2, 3, 1e-10, -1e-10]) == [1, 2, 3, 1e-10, -1e-10]
  @test removesmall([1, 2, 3, 1e-10, -1e-10]; tol = 1e8) == [1, 2, 3, 0, 0]
  @test removesmall([1, 1e-15, -4.4e-15, -4.5e-15]) == [1, 0, 0, -4.5e-15]
  @test removesmall([1 1e-16; -1e-16 1]) == [1 0; 0 1]
  @test @inferred(removesmall(SA[1.0, 1e-16])) === SA[1.0, 0.0]
end

@testset "project" begin
  for scale in (1, 2, -3, 1e-200, 1e200)
    @test project([3, 1, 4], [scale, scale, 0]) ≈ [2, 2, 0]
  end
  @test project((3, 1, 4), (2, 2, 0)) === SA[2.0, 2.0, 0.0]
  @test project([1, 2, 3], [0, 0, 0]) == [0, 0, 0]
  @test project([1, 2, 3], [4, -5, 6.5]) ≈
        [0.6486486486486486, -0.8108108108108107, 1.054054054054054]
  @test @inferred(project(SA[3.0, 1, 4], SA[2.0, 2, 0])) === SA[2.0, 2.0, 0.0]
  @test_throws DimensionMismatch project([1, 2, 3], [1, 2])
end

@testset "orthogonalize" begin
  v = orthogonalize([3, 1, 4], [2, 2, 0]; normalize = false)
  @test v ≈ [1, -1, 4]
  u = orthogonalize([3, 1, 4], [2, 2, 0])
  @test norm(u) ≈ 1
  @test dot(u, [2, 2, 0]) ≈ 0 atol = 1e-15
  @test orthogonalize([1, 2, 3], [4, -5, 6.5]) ≈
        [0.10223551093896367, 0.817884087511709, 0.5662274452004141]
  @test orthogonalize((3, 1, 4), (2, 2, 0)) isa SVector{3,Float64}
  @test orthogonalize([1e-20, 1e-20, 0], [1, 0, 0]) ≈ [0, 1, 0]
  @test_throws DomainError orthogonalize([1, 2, 3], [0.1, 0.2, 0.3])
  @test_throws DomainError orthogonalize([0, 0, 0], [1, 0, 0])
end

@testset "atol alone sets the tolerance" begin
  @test !isunitvec([1 + 10eps(), 0, 0]; atol = eps())
  @test !isunittwist([1, 2, 3, 1 + 10eps(), 0, 0]; atol = eps())
  @test !isunittwist2([1, 2, 1 + 10eps()]; atol = eps())
end

@testset "unitvec of NaN" begin
  @test_throws DomainError unitvec([NaN, 0, 0])
end

@testset "mixed tuples and vectors" begin
  @test project([3, 1, 4], (2, 2, 0)) ≈ [2, 2, 0]
  @test orthogonalize((3, 1, 4), [2, 2, 0]; normalize = false) ≈ [1, -1, 4]
end

@testset "orthogonalize precision" begin
  @test_throws DomainError orthogonalize(Float32[1, 2, 3], Float32[0.1, 0.2, 0.3])
  @test orthogonalize(big.([1.0, 1e-30, 0]), big.([1, 0, 0])) ≈ [0, 1, 0]
  @test_throws DomainError orthogonalize([1.0, 1e-30, 0], [1, 0, 0])
end
