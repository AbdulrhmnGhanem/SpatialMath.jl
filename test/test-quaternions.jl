using LinearAlgebra: I, norm, normalize
using SpatialMath
using SpatialMath.Quaternions
using StaticArrays

# Rotation matrices built independently of the package.
_qtest_rot(x, y, z, θ) =
  let K = [0 -z y; z 0 -x; -y x 0]
    I + sin(θ) * K + (1 - cos(θ)) * K^2
  end
_qtest_rx(θ) = _qtest_rot(1, 0, 0, θ)
_qtest_ry(θ) = _qtest_rot(0, 1, 0, θ)
_qtest_rz(θ) = _qtest_rot(0, 0, 1, θ)
const _QTEST_A = normalize(SA[1.0, 2, 3, 4])
const _QTEST_C = normalize(SA[4, -3, 2, 0.5])

@testset "Construction and predicates" begin
  @test qeye() === SA[1.0, 0, 0, 0]
  @test qeye(Float32) === SA[1.0f0, 0, 0, 0]
  for v in ([1, 2, 3], (1, 2, 3), SA[1, 2, 3])
    @test qpure(v) === SA[0, 1, 2, 3]
  end
  for q in ([1, 2, 3, 4], (1, 2, 3, 4), SA[1, 2, 3, 4])
    @test qnorm(q) ≈ √30
    @test qunit(q) ≈ SA[1, 2, 3, 4] / √30
  end
  @test qpositive([-1, 2, -3, 4]) === SA[1, -2, 3, -4]
  @test qpositive([1, 2, -3, 4]) === SA[1, 2, -3, 4]
  @test qpositive([0, -1, 0, 0]) === SA[0, -1, 0, 0]
  @test qunit([-1, 2, 3, 4]) ≈ SA[1, -2, -3, -4] / √30
  @test qunit(SA[1.0f0, 2, 3, 4]) isa SVector{4,Float32}
  @test_throws DomainError qunit(zeros(4))
  @test_throws DomainError qunit([0, 1e-16, 0, 0])
  @test_throws DimensionMismatch qunit([1, 2, 3])
  @test_throws DimensionMismatch qpure([1, 2, 3, 4])

  @test qisunit([1, 0, 0, 0])
  @test qisunit(_QTEST_A)
  @test qisunit(qunit(SA[1.0f0, 2, 3, 4]))
  @test !qisunit([0, 1, 2, 3])
  @test !qisunit([0, 0, 0, 0])
  @test !qisunit([1 + 1e-10, 0, 0, 0])
  @test qisunit([1 + 1e-10, 0, 0, 0]; tol = 1e6)

  @test qisequal([1, 2, 3, 4], [1, 2, 3, 4])
  @test !qisequal([1, 2, 3, 4], [5, 6, 7, 8])
  @test qisequal([1, 1, 0, 0] / √2, [-1, -1, 0, 0] / √2; unitq = true)
  @test !qisequal([1, 1, 0, 0] / √2, [-1, -1, 0, 0] / √2)
end

@testset "Products" begin
  p, q = SA[1, 2, 3, 4], SA[5, 6, 7, 8]
  @test qqmul(p, q) === SA[-60, 12, 30, 24]
  @test qqmul([1, 2, 3, 4], (1, 2, 3, 4)) === SA[-28, 4, 6, 8]
  @test qmatrix(p) * q === SA[-60, 12, 30, 24]
  @test qmatrix([1, 2, 3, 4]) * p === SA[-28, 4, 6, 8]
  @test qinner(p, q) == 70
  @test qinner(_QTEST_A, _QTEST_C) ≈ 0.20254787341673336
  @test qconj([1, 2, 3, 4]) === SA[1, -2, -3, -4]
  @test qqmul(p, qconj(p)) == SA[30, 0, 0, 0]

  r = SA[-1, 2, -3, 4]
  @test qinv(p) ≈ SA[1, -2, -3, -4] / 30
  @test qinv(_QTEST_A) ≈ qconj(_QTEST_A)
  for a in (p, q, r)
    @test qqmul(a, qinv(a)) ≈ qeye()
    @test qqmul(qinv(a), a) ≈ qeye()
    @test qqmul(a, qinv(qeye())) == a
    @test qqmul(qqmul(a, qinv(q)), q) ≈ a
  end
  @test_throws DomainError qinv(zeros(4))
end

@testset "qpow" begin
  q = SA[1, 2, 3, 4]
  @test qpow(q, 0) === qeye()
  @test qpow(q, 1) == q
  @test qpow([1, 2, 3, 4], 1) == q
  @test qpow(q, 2) == SA[-28, 4, 6, 8]
  # Upstream only conjugates for negative powers, which is not the inverse of a non-unit q.
  @test qpow(q, -1) ≈ qinv(q)
  @test qpow(q, -2) ≈ SA[-28, -4, -6, -8] / 900
  @test qqmul(qpow(q, -3), qpow(q, 3)) ≈ qeye()
  @test_throws DomainError qpow(zeros(4), -1)
  @test qpow(q, 7) == reduce(qqmul, fill(q, 7))
  @test qpow(_QTEST_A, 5) ≈
        SA[0.7944005685889739, 0.2255805496095351, 0.33837082441430255, 0.45116109921907]
  @test qqmul(qpow(_QTEST_A, -3), qpow(_QTEST_A, 3)) ≈ qeye()
  @test_throws MethodError qpow(q, 0.5)
end

@testset "qvmul" begin
  @test qvmul([0, 1, 0, 0], [0, 0, 1]) === SA[0, 0, -1]
  @test qvmul(_QTEST_A, [0.3, -0.2, 0.5]) ≈ SA[0.14, 0.6, -0.02]
  v = SA[0.3, -0.2, 0.5]
  @test qpure(qvmul(_QTEST_A, v)) ≈ qqmul(qqmul(_QTEST_A, qpure(v)), qconj(_QTEST_A))
end

@testset "Vector part representation" begin
  @test q2v([1, 0, 1, 0] / √2) ≈ SA[0, 1, 0] / √2
  @test q2v([-1, 0, 1, 0] / √2) ≈ SA[0, -1, 0] / √2
  @test v2q([0.1, 0.2, 0.3]) ≈ SA[0.9273618495495703, 0.1, 0.2, 0.3]
  @test v2q(q2v(_QTEST_C)) ≈ _QTEST_C
  @test v2q([1, 0, 0]) == SA[0, 1, 0, 0]
  @test v2q([1 + eps(), 0, 0])[1] == 0
  @test_throws DomainError v2q([1, 1, 0])

  @test vvmul(q2v(_QTEST_A), q2v(_QTEST_C)) ≈
        SA[-0.05063696835418363, 0.033757978902789254, 0.9958603776322721]
  # The product has a negative scalar part here, so the sign must flip.
  a, b = SA[0.9, 0, 0], SA[0.8, 0, 0]
  @test qqmul(v2q(a), v2q(b))[1] < 0
  @test qisequal(v2q(vvmul(a, b)), qqmul(v2q(a), v2q(b)); unitq = true)
end

@testset "q2r" begin
  @test q2r([0, 1, 0, 0]) ≈ _qtest_rx(π)
  @test q2r([0, 0, 1, 0]) ≈ _qtest_ry(π)
  @test q2r([0, 0, 0, 1]) ≈ _qtest_rz(π)
  R = [-2/3 2/15 11/15; 2/3 -1/3 2/3; 1/3 14/15 2/15]
  @test q2r(_QTEST_A) ≈ R
  @test q2r(_QTEST_A[SA[2, 3, 4, 1]]; order = :xyzs) ≈ R
  @test q2r(_QTEST_A; order = :xyzs)[1, :] ≈
        [0.13333333333333353, -0.6666666666666666, 0.7333333333333332]
  @test q2r(-_QTEST_A) ≈ R
  @test q2r(_QTEST_A) * [0.3, -0.2, 0.5] ≈ qvmul(_QTEST_A, [0.3, -0.2, 0.5])
  @test_throws ArgumentError q2r(_QTEST_A; order = :aaa)
end
