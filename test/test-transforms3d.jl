using SpatialMath.Transforms3D
using SpatialMath.TransformsND
using LinearAlgebra
using StaticArrays

@testset "elementary rotations" begin
  cases = (
    (rotx, [1 0 0; 0 0 -1; 0 1 0], [1 0 0; 0 -1 0; 0 0 -1]),
    (roty, [0 0 1; 0 1 0; -1 0 0], [-1 0 0; 0 1 0; 0 0 -1]),
    (rotz, [0 -1 0; 1 0 0; 0 0 1], [-1 0 0; 0 -1 0; 0 0 1]),
  )
  for (rot, R90, R180) in cases
    @test rot(0) == rot(0; unit = :deg) == I
    @test rot(π / 2) ≈ R90
    @test rot(π) ≈ R180
    @test rot(90; unit = :deg) == R90
    @test rot(180; unit = :deg) == R180
    @test rot(30; unit = :deg) ≈ rot(π / 6)
    @test det(rot(0.3)) ≈ 1
    @test rot(0.3) isa SMatrix{3,3,Float64}
    @test eltype(rot(0.3f0)) == Float32
    @test isR(rot(big"0.3"))
    @test_throws ArgumentError rot(1; unit = :grad)
  end
end

@testset "elementary transforms" begin
  for (trot, rot) in ((trotx, rotx), (troty, roty), (trotz, rotz))
    @test trot(0.3) == r2t(rot(0.3))
    for t in ([3, 4, 5], (3, 4, 5), SA[3.0, 4.0, 5.0])
      @test trot(π / 2; t) == rt2tr(rot(π / 2), [3, 4, 5])
    end
    @test_throws DimensionMismatch trot(0.3; t = [1, 2])
  end
  @test trotx(90; unit = :deg, t = (3, 4, 5)) == [1 0 0 3; 0 0 -1 4; 0 1 0 5; 0 0 0 1]
end
