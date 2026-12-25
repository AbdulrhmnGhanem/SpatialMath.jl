using SpatialMath.Angle
using StaticArrays: SA, SVector

@testset "wrap_0_to_pi" begin
  @test wrap_0_2pi(0) ≈ 0
  @test wrap_0_2pi(2 * π) ≈ 0
  @test wrap_0_2pi(3 * π) ≈ π
  @test wrap_0_2pi(-π) ≈ π
  @test wrap_0_2pi([0, 2 * π, 3 * π, -π]) ≈ [0, 0, π, π]
end

@testset "wrap_mpi_pi" begin
  @test wrap_mpi_pi(0) ≈ 0
  @test wrap_mpi_pi(-π) ≈ -π
  @test wrap_mpi_pi(π) ≈ -π
  @test wrap_mpi_pi(2 * π) ≈ 0
  @test wrap_mpi_pi(1.5 * π) ≈ -0.5 * π
  @test wrap_mpi_pi(-1.5 * π) ≈ 0.5 * π
  @test wrap_mpi_pi([0, -π, π, 2 * π, 1.5 * π, -1.5 * π]) ≈
        [0, -π, -π, 0, -0.5 * π, 0.5 * π]
end

@testset "wrap_0_pi" begin
  @test wrap_0_pi(0) ≈ 0
  @test wrap_0_pi(π) ≈ π
  @test wrap_0_pi(1.2 * π) ≈ 0.8 * π
  @test wrap_0_pi(-0.2 * π) ≈ 0.2 * π
  @test wrap_0_pi([0, π, 1.2 * π, -0.2 * π]) ≈ [0, π, 0.8 * π, 0.2 * π]
end


@testset "wrap_mpi2_pi2" begin
  @test wrap_mpi2_pi2(0) ≈ 0
  @test wrap_mpi2_pi2(-0.5 * π) ≈ -0.5 * π
  @test wrap_mpi2_pi2(0.5 * π) ≈ 0.5 * π
  @test wrap_mpi2_pi2(0.6 * π) ≈ 0.4 * π
  @test wrap_mpi2_pi2(-0.6 * π) ≈ -0.4 * π
  @test wrap_mpi2_pi2([0, -0.5 * π, 0.5 * π, 0.6 * π, -0.6 * π]) ≈
        [0, -0.5 * π, 0.5 * π, 0.4 * π, -0.4 * π]
end


@testset "angle_wrap" begin
  angles = [0, 0.3, 0.5, 0.8, 1.0, 1.3, 1.5, 1.7, 2]
  for angle_factor in angles
    θ = angle_factor * π
    @test angle_wrap(θ) ≈ wrap_mpi_pi(θ)
    @test angle_wrap(-θ) ≈ wrap_mpi_pi(-θ)
    @test angle_wrap(θ, mode = :mpi2pi) ≈ wrap_mpi_pi(θ)
    @test angle_wrap(-θ, mode = :mpi2pi) ≈ wrap_mpi_pi(-θ)
    @test angle_wrap(θ, mode = :zero22pi) ≈ wrap_0_2pi(θ)
    @test angle_wrap(-θ, mode = :zero22pi) ≈ wrap_0_2pi(-θ)
    @test angle_wrap(θ, mode = :zero2pi) ≈ wrap_0_pi(θ)
    @test angle_wrap(-θ, mode = :zero2pi) ≈ wrap_0_pi(-θ)
    @test angle_wrap(θ, mode = :mpi22pi2) ≈ wrap_mpi2_pi2(θ)
    @test angle_wrap(-θ, mode = :mpi22pi2) ≈ wrap_mpi2_pi2(-θ)
    @test_throws ArgumentError angle_wrap(θ, mode = :foo)
  end
end

@testset "angle_diff" begin
  @test isa(angle_diff(0, 0), Float64)
  @test angle_diff(π, 0) == -π
  @test angle_diff(-π, π) == 0

  x = angle_diff([0, -π, π], 0)
  @test x ≈ [0, -π, -π]
  @test isa(x, Vector{Float64})
  @test angle_diff([0, -π, π], π) ≈ [-π, 0, 0]

  x = angle_diff(0, [0, -π, π])
  @test x ≈ [0, -π, -π]
  @test isa(x, Vector{Float64})
  @test angle_diff(π, [0, -π, π]) ≈ [-π, 0, 0]

  x = angle_diff([1, 2, 3], [1, 2, 3])
  @test x ≈ [0, 0, 0]
  @test isa(x, Vector{Float64})
end

@testset "angle_stats" begin
  θ = range(3π / 2, stop = 5π / 2, length = 50)
  @test isapprox(angle_mean(θ), 0, atol = 1e-12)
  @test angle_std(θ) ≈ 0.9717284050981313

  θ = range(π / 2, stop = 3π / 2, length = 50)
  @test angle_mean(θ) ≈ π
  @test angle_std(θ) ≈ 0.9717284050981313
end

@testset "wrap golden values" begin
  θ = [-20.0, -7.5, -4.0, -1.7, 0.3, 2.0, 5.0, 9.0, 33.3]
  #! format: off
  @test wrap_0_2pi(θ) ≈ [
    5.132741228718345, 5.0663706143591725, 2.2831853071795862, 4.583185307179586, 0.3,
    2.0, 5.0, 2.7168146928204138, 1.884073464102066]
  @test wrap_mpi_pi(θ) ≈ [
    -1.1504440784612413, -1.2168146928204138, 2.2831853071795862, -1.7, 0.3,
    2.0, -1.2831853071795862, 2.7168146928204138, 1.8840734641020696]
  @test wrap_0_pi(θ) ≈ [
    1.1504440784612413, 1.2168146928204138, 2.2831853071795862, 1.7, 0.3,
    2.0, 1.2831853071795862, 2.7168146928204138, 1.884073464102066]
  @test wrap_mpi2_pi2(θ) ≈ [
    -1.1504440784612413, -1.2168146928204138, 0.8584073464102069, -1.4415926535897932, 0.3,
    1.1415926535897931, -1.2831853071795862, 0.42477796076937935, 1.2575191894877271]
  #! format: on
end

@testset "wrap_mpi2_pi2 multiple turns" begin
  θ = π .* (-4:0.5:4)
  expected = π .* [0, 0.5, 0, -0.5, 0, 0.5, 0, -0.5, 0, 0.5, 0, -0.5, 0, 0.5, 0, -0.5, 0]
  @test wrap_mpi2_pi2(θ) ≈ expected atol = 1e-14
  @test angle_wrap(θ; mode = :mpi22pi2) ≈ expected atol = 1e-14

  # latitude folding preserves the sine
  θ = range(-30, 30; length = 1001)
  @test sin.(wrap_mpi2_pi2(θ)) ≈ sin.(θ)
  @test all(abs.(wrap_mpi2_pi2(θ)) .<= π / 2)
  # colatitude folding preserves the cosine
  @test cos.(wrap_0_pi(θ)) ≈ cos.(θ)
end

@testset "wrap_mpi2_pi2 boundaries and small angles" begin
  ϵ = 1e-12
  θ = [-π / 2 - ϵ, -π / 2 + ϵ, π / 2 - ϵ, π / 2 + ϵ]
  expected = [-π / 2 + ϵ, -π / 2 + ϵ, π / 2 - ϵ, π / 2 - ϵ]
  @test wrap_mpi2_pi2(θ) ≈ expected rtol = 0 atol = 1e-15
  @test wrap_mpi2_pi2([1e-16, -1e-16]) == [1e-16, -1e-16]
  @test isempty(wrap_mpi2_pi2(Float64[]))
end

@testset "wrap types" begin
  for f in (wrap_0_2pi, wrap_mpi_pi, wrap_0_pi, wrap_mpi2_pi2)
    @test @inferred(f(5)) isa Float64
    @test @inferred(f(5.0f0)) isa Float32
    @test @inferred(f(SA[5.0, 6.0])) isa SVector{2,Float64}
    @test @inferred(f([5.0])) isa Base.Vector{Float64}
    @test abs(sin(2f(big(20.0)))) ≈ abs(sin(big(40.0))) rtol = 1e-70
    # large angles used to overflow the conversion to Int
    @test isfinite(f(1e25))
  end
end

@testset "angle_std of identical angles" begin
  for θ in range(-3.1, 3.1; length = 63), n in (1, 2, 3, 7, 10, 100)
    @test 0 <= angle_std(fill(θ, n)) < 1e-6
  end
end

@testset "angle statistics golden values" begin
  Θ = [0.1, 0.4, -0.3, 6.0]
  for x in (Θ, Tuple(Θ), SVector{4}(Θ))
    @test angle_std(x) ≈ 0.2924696038109291
    @test angle_mean(x) ≈ -0.022358882599293896
  end
  @test angle_mean([3.0f0, -3.0f0]) isa Float32
end

@testset "vector_diff" begin
  v1, v2 = [10, 4, -1, 3, 5], [1, -1, 1, -2.5, 1]
  expected =
    [9, -1.2831853071795862, 4.283185307179586, -0.7831853071795862, 2.2831853071795862]
  @test vector_diff(v1, v2, "rcClL") ≈ expected
  @test vector_diff(v1, v2, (:r, :c, :C, :l, :L)) ≈ expected
  @test vector_diff(Tuple(v1), Tuple(v2), "rcClL") ≈ expected

  s1, s2, modes = SVector{5,Float64}(v1), SVector{5}(v2), (:r, :c, :C, :l, :L)
  @test @inferred(vector_diff(s1, s2, "rcClL")) isa SVector{5,Float64}
  @test @inferred(vector_diff(s1, s2, modes)) ≈ expected
  allocs(a, b, m) = @allocated vector_diff(a, b, m)
  allocs(s1, s2, modes)
  @test allocs(s1, s2, modes) == 0

  @test vector_diff([1, 2], [3, 5], "rr") == [-2, -3]
  @test vector_diff([1, 2], [3, 5], "rc") isa Base.Vector{Float64}
  @test_throws ArgumentError vector_diff([1, 2], [3, 5], "rx")
  @test_throws ArgumentError vector_diff([1, 2], [3, 5], (:r, :foo))
  @test_throws DimensionMismatch vector_diff([1, 2], [3, 5], "r")
  @test_throws DimensionMismatch vector_diff([1, 2], [3, 5], "rrr")
end

# From unit_test/UtilityTest.m of the MATLAB toolbox
@testset "angle_diff MATLAB cases" begin
  a = 3π / 4
  @test angle_diff(2, 1) ≈ 1
  @test angle_diff(1, 2) ≈ -1
  @test angle_diff(a, a) ≈ 0 atol = 1e-15
  @test angle_diff(a, -a) ≈ -π / 2
  @test angle_diff(-a, a) ≈ π / 2
  @test angle_diff([a, a, -a], [a, -a, a]) ≈ [0, -π / 2, π / 2]
  @test_throws DimensionMismatch angle_diff([a, a, -a], [a, -a])
end

@testset "wraps stay in range" begin
  @test wrap_0_2pi(-967.6106f0) >= 0
  @test wrap_0_pi(-961.32733f0) >= 0
  for θ in range(-1000.0f0, 1000.0f0; length = 2001)
    @test 0 <= wrap_0_2pi(θ) <= 2 * Float32(π)
    @test 0 <= wrap_0_pi(θ) <= Float32(π)
    @test abs(wrap_mpi2_pi2(θ)) <= Float32(π) / 2
  end
end

@testset "statistics of no angles" begin
  @test isnan(angle_mean(Float64[]))
  @test isnan(angle_std(Float64[]))
end

@testset "wrap_0_2pi never returns 2π" begin
  for θ in (-1e-300, -1e-17, -1e-16, -1.0f-9)
    @test wrap_0_2pi(θ) === zero(θ)
  end
  @test wrap_0_2pi(-1e-15) ≈ 2π
  @test wrap_0_2pi(-1e-15) < 2π
  @test isnan(wrap_0_2pi(NaN))
end
