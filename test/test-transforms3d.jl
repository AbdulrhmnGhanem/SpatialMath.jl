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

@testset "transl" begin
  T = [1 0 0 1; 0 1 0 2; 0 0 1 3; 0 0 0 1]
  @test transl(1, 2, 3) == transl([1, 2, 3]) == transl((1, 2, 3)) == T
  @test transl(1, 2, 3) isa SMatrix{4,4,Float64}
  @test transl(1, 2.5f0, 3) isa SMatrix{4,4,Float32}
  @test transl(T) == [1, 2, 3]
  @test transl(trotx(0.3; t = [1, 2, 3])) == [1, 2, 3]
  @test_throws DimensionMismatch transl([1, 2])
  @test_throws DimensionMismatch transl(ones(3, 3))
end

@testset "trscale" begin
  @test trscale(1) == I
  @test trscale(2) == diagm([2, 2, 2, 1])
  @test trscale([1, 2, 3]) == trscale((1, 2, 3)) == trscale(1, 2, 3) == diagm([1, 2, 3, 1])
  @test trscale(1, 2, 3) isa SMatrix{4,4,Float64}
  @test !ishom(trscale(2); check = true)
  @test_throws DimensionMismatch trscale([1, 2])
end

@testset "trchain" begin
  @test trchain() == I
  @test trchain(:Tx => 0, :Ty => 0, :Tz => 0, :Rx => 0, :Ry => 0, :Rz => 0) == I
  @test trchain(:Tx => 1, :Ty => 2, :Tz => 3) == transl(1, 2, 3)
  @test trchain(:Rx => 0.3, :Ry => 0.4, :Rz => 0.5) ≈ trotx(0.3) * troty(0.4) * trotz(0.5)
  T =
    trotx(0.3) *
    transl(1, 0, 0) *
    troty(0.4) *
    transl(0, 2, 0) *
    trotz(0.5) *
    transl(0, 0, 3)
  steps = (:Rx => 0.3, :Tx => 1, :Ry => 0.4, :Ty => 2, :Rz => 0.5, :Tz => 3)
  @test trchain(steps...) ≈ T
  @test trchain(:Tx => 1, :Rx => 90, :Ry => 45, :Tz => 2; unit = :deg) ≈
        transl(1, 0, 0) * trotx(π / 2) * troty(π / 4) * transl(0, 0, 2)
  @test_throws ArgumentError trchain(:Rw => 1)
  @test_throws ArgumentError trchain(:Rx => 1; unit = :grad)
end
