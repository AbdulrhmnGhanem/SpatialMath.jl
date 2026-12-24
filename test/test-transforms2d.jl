using SpatialMath.Transforms2D
using SpatialMath.TransformsND
using LinearAlgebra
using Random
using StaticArrays

@testset "rot2 and trot2" begin
  @test rot2(0) == I(2)
  @test rot2(π / 2) ≈ [0 -1; 1 0] ≈ rot2(90; unit = :deg)
  @test rot2(π) ≈ -I(2) ≈ rot2(180; unit = :deg)
  @test det(rot2(0.3)) ≈ 1
  @test rot2(0.3) isa SMatrix{2,2,Float64}
  @test rot2(0.3f0; unit = :deg) isa SMatrix{2,2,Float32}
  @test rot2(big(60); unit = :deg)[1, 1] ≈ big(1) / 2 atol = 1e-70
  @test_throws ArgumentError rot2(1; unit = :grad)
  for t in ([3, 4], (3, 4), SA[3, 4])
    @test trot2(π / 2; t) ≈ [0 -1 3; 1 0 4; 0 0 1]
  end
  @test trot2(0.3) == r2t(rot2(0.3))
  @test t2r(trot2(0.3)) == rot2(0.3)
  @test trot2(90; unit = :deg, t = (1, 2)) ≈ [0 -1 1; 1 0 2; 0 0 1]
  @test_throws DimensionMismatch trot2(0.3; t = [1, 2, 3])
end

@testset "translations" begin
  T = [1 0 1; 0 1 2; 0 0 1]
  @test transl2(1, 2) == transl2([1, 2]) == transl2((1, 2)) == T
  @test pos2tr2(1, 2) == pos2tr2([1, 2]) == pos2tr2((1, 2)) == T
  @test transl2(T) == tr2pos2(T) == [1, 2]
  @test transl2(rt2tr(rot2(0.2), [1, 2])) == [1, 2]
  @test transl2(1, 2.5) isa SMatrix{3,3,Float64}
  @test_throws DimensionMismatch transl2([1, 2, 3])
  @test_throws DimensionMismatch transl2(ones(2, 2))
end
