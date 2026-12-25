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

@testset "r2q" begin
  @test r2q(I(3)) == qeye()
  for (i, rot) in enumerate((_qtest_rx, _qtest_ry, _qtest_rz))
    e = SVector(ntuple(k -> Float64(k == i + 1), 4))
    @test r2q(rot(π / 2)) ≈ (qeye() + e) / √2
    @test r2q(rot(-π / 2)) ≈ (qeye() - e) / √2
    @test r2q(rot(π)) ≈ e
    @test r2q(rot(-π)) ≈ e
  end
  @test r2q([0 -1 0; -1 0 0; 0 0 -1]) ≈ SA[0, 1, -1, 0] / √2
  R = [
    0.879923176281257 -0.3275796727282262 0.3441318960200754
    0.3720255519422596 0.9255641594466819 -0.07019954023933843
    -0.29552020666133955 0.18979606097868743 0.9362933635841992
  ]
  @test r2q(R) ≈
        SA[0.9671841473204752, 0.06720426558332449, 0.165338757994931, 0.18083557991740754]
  @test r2q(_qtest_rx(0.1); order = :sxyz) ≈ SA[cos(0.05), sin(0.05), 0, 0]
  @test r2q(_qtest_rx(0.1); order = :xyzs) ≈ SA[sin(0.05), 0, 0, cos(0.05)]
  @test_throws ArgumentError r2q(R; order = :aaa)
  @test_throws DimensionMismatch r2q(zeros(2, 2))
  @test_throws DomainError r2q(2 * R; check = true)
  @test r2q(R; check = true) == r2q(R)

  q1 = r2q(_qtest_rx(π + 0.01))
  q2 = r2q(_qtest_rx(π + 0.01); shortest = true)
  @test q1[1] < 0 < q2[1]
  @test qisequal(q1, q2; unitq = true)
  q3 = r2q(_qtest_rx(π + 0.01); shortest = true, order = :xyzs)
  @test q3 == q2[SA[2, 3, 4, 1]]

  # Every branch, all around the axis, including 180° and its neighbourhood.
  axes = [normalize(SA[x, y, z]) for x = -1:1, y = -1:1, z = -1:1 if (x, y, z) != (0, 0, 0)]
  push!(axes, normalize(SA[1.0, 1e-8, -1e-9]), normalize(SA[0.3, -0.5, 0.7]))
  angles = [0, 1e-9, 1e-4, 1, 2π / 3, 2, 3, π - 1e-4, π - 1e-9, π, π + 1e-9, 4, 2π - 1e-9]
  @test all(Iterators.product(axes, angles)) do (n, θ)
    q = SA[cos(θ / 2), (sin(θ/2)*n)...]
    p = r2q(q2r(q))
    return min(norm(p - q), norm(p + q)) < 1e-14 && r2q(q2r(q); shortest = true)[1] >= 0
  end
end

@testset "qslerp" begin
  q1, q2 = SA[0, 1, 0, 0], SA[0, 0, 1, 0]
  @test qslerp(q1, q2, 0) == q1
  @test qslerp(q1, q2, 1) == q2
  @test qslerp(q1, q2, 0.5) ≈ SA[0, 1, 1, 0] / √2
  @test qslerp([0, 1, 0, 0], (0, 0, 1, 0), 0.5) ≈ SA[0, 1, 1, 0] / √2
  @test qslerp(r2q(_qtest_rx(-0.3)), r2q(_qtest_rx(0.3)), 0.5) ≈ qeye()
  @test qslerp(r2q(_qtest_ry(0.3)), r2q(_qtest_ry(0.5)), 0.5) ≈ r2q(_qtest_ry(0.4))
  @test qslerp(_QTEST_A, -_QTEST_C, 0.3) ≈
        SA[-0.20691548543961816, 0.6404824136615854, 0.33772025690007434, 0.657961463730867]
  @test qslerp(_QTEST_A, -_QTEST_C, 0.3; shortest = true) ≈ SA[
    -0.45347161627863675,
    -0.07895368047830097,
    -0.6076970742186626,
    -0.6471739144578129,
  ]
  @test qslerp(_QTEST_A, -_QTEST_C, 0; shortest = true) == _QTEST_A
  @test_throws DomainError qslerp(q1, q2, -0.1)
  @test_throws DomainError qslerp(q1, q2, 1.1)

  @testset "long and short way between Rx(±0.9π)" begin
    a, b = SA[cos(0.45π), sin(0.45π), 0, 0], SA[cos(0.45π), -sin(0.45π), 0, 0]
    @test qslerp(a, b, 0.5) ≈ qeye()
    @test q2r(qslerp(a, b, 0.5; shortest = true)) ≈ _qtest_rx(π)
  end

  @testset "same rotation" begin
    q = r2q(_qtest_rx(0.3))
    for s in (0, 0.25, 0.5, 1), shortest in (false, true)
      @test qslerp(q, q, s; shortest) ≈ q
      @test q2r(qslerp(q, -q, s; shortest)) ≈ _qtest_rx(0.3)
    end
  end

  @testset "near parallel and antipodal, θ = $θ" for θ in (
    1e-13,
    1e-6,
    1e-3,
    0.5,
    1.5,
    π - 1e-3,
    π - 1e-6,
  )
    v = normalize(SA[0, 0, 1, 0] - _QTEST_A[3] * _QTEST_A)
    b = cos(θ) * _QTEST_A + sin(θ) * v
    for s in (0.25, 0.5, 0.75)
      qi = qslerp(_QTEST_A, b, s)
      @test qi ≈ cos(s * θ) * _QTEST_A + sin(s * θ) * v atol = 1e-9
      @test norm(qi) ≈ 1
    end
  end

  @testset "stays unit length within rounding of antipodal" begin
    for δ in (1e-14, 1e-12, 1e-9)
      b = -normalize(_QTEST_A + δ * SA[0, 0, 1, 0])
      @test norm(qslerp(_QTEST_A, b, 0.5)) ≈ 1 atol = 0.05
      @test q2r(qslerp(_QTEST_A, b, 0.5; shortest = true)) ≈ q2r(_QTEST_A)
    end
  end
end

# Kolmogorov-Smirnov distance between a sample and the distribution function F.
function _qtest_ks(x, F)
  n = length(x)
  y = F.(sort(x))
  return maximum(i -> max(abs(y[i] - i / n), abs(y[i] - (i - 1) / n)), 1:n)
end

@testset "qrand" begin
  rng = SpatialMath.Random.Xoshiro(42)
  N = 50_000
  ks = 3 / √N # exceeded with probability 3e-8

  @test all(q -> abs(norm(q) - 1) < 1e-14, (qrand(rng) for _ = 1:1000))
  @test qisunit(qrand())
  @test qisunit(qrand(; theta_range = (0, 1)))
  @test qrand(Float32) isa SVector{4,Float32}
  @test qrand(rng, Float32; theta_range = (0, π)) isa SVector{4,Float32}
  @test qrand(SpatialMath.Random.Xoshiro(1)) == qrand(SpatialMath.Random.Xoshiro(1))

  @testset "uniform" begin
    qs = [qrand(rng) for _ = 1:N]
    @test sum(qs) / N ≈ zeros(4) atol = 6 * 2 * 0.5 / √N
    @test sum(q * q' for q in qs) / N ≈ I / 4 atol = 0.01
    @test _qtest_ks([2 * acos(min(abs(q[1]), 1)) for q in qs], θ -> (θ - sin(θ)) / π) < ks
  end

  @testset "theta_range = ($lo, $hi)" for (lo, hi) in ((0, π), (0, 0.5), (1, 2), (3, π))
    qs = [qrand(rng; theta_range = (lo, hi)) for _ = 1:N]
    θs = [2 * atan(norm(q[SA[2, 3, 4]]), q[1]) for q in qs]
    @test all(θ -> lo - 1e-12 <= θ <= hi + 1e-12, θs)
    G(θ) = θ - sin(θ)
    @test _qtest_ks(θs, θ -> (G(θ) - G(lo)) / (G(hi) - G(lo))) < ks
    ns = [normalize(q[SA[2, 3, 4]]) for q in qs]
    @test sum(ns) / N ≈ zeros(3) atol = 6 / √N
    @test sum(n * n' for n in ns) / N ≈ I / 3 atol = 0.01
  end

  @testset "tiny range" begin
    lo, hi = 1e-7, 2e-7
    θs = [2 * norm(qrand(rng; theta_range = (lo, hi))[SA[2, 3, 4]]) for _ = 1:N]
    @test all(θ -> lo * (1 - 1e-12) <= θ <= hi * (1 + 1e-12), θs)
    @test _qtest_ks(θs, θ -> (θ^3 - lo^3) / (hi^3 - lo^3)) < ks
  end

  @testset "arguments" begin
    q = qrand(rng; theta_range = (90, 90), unit = :deg)
    @test q[1] ≈ cosd(45)
    @test qrand(rng; theta_range = (180, 180), unit = :deg)[1] ≈ 0 atol = 1e-15
    @test qrand(rng; theta_range = (0, 0)) == qeye()
    for range in ((-0.1, 1), (0, 3.2), (2, 1))
      @test_throws DomainError qrand(rng; theta_range = range)
    end
    @test_throws ArgumentError qrand(rng; theta_range = (0, 1), unit = :grad)
    @test_throws DimensionMismatch qrand(rng; theta_range = (0, 1, 2))
  end

  @testset "CDF inversion" begin
    f, g = SpatialMath.Quaternions._xmsinx, SpatialMath.Quaternions._invxmsinx
    θs = [10.0 .^ (-8:0.1:0); range(0.4, π; length = 200)]
    @test all(θ -> isapprox(g(f(θ)), θ; rtol = 1e-14), θs)
    @test all(θ -> isapprox(f(θ), Float64(big(θ) - sin(big(θ))); rtol = 1e-14), θs)
  end
end

@testset "Rates" begin
  ω = [0.3, -0.2, 0.5]
  @test qdot(_QTEST_A, ω) ≈
        [-0.182574185835055, -0.182574185835055, -0.036514837167011, 0.164316767251550]
  @test qdotb(_QTEST_A, ω) ≈
        [-0.18257418583505536, 0.23734644158557197, 0, -0.07302967433402215]
  # finite rotation about ω in the world frame
  h = 1e-6
  dq = qunit(SA[1, (h/2*SVector{3}(ω))...])
  @test (qqmul(dq, _QTEST_A) - _QTEST_A) / h ≈ qdot(_QTEST_A, ω) atol = 1e-6
  @test (qqmul(_QTEST_A, dq) - _QTEST_A) / h ≈ qdotb(_QTEST_A, ω) atol = 1e-6
end

@testset "qangle" begin
  @test qangle([1, 0, 0, 0], [1, 0, 1, 0] / √2) ≈ π / 2
  @test qangle([1, 0, 0, 0], [1, 1, 0, 0] / √2) ≈ π / 2
  @test qangle(_QTEST_A, _QTEST_C) ≈ 2.7336746002569696
  @test qangle(_QTEST_A, -_QTEST_C) ≈ 2.7336746002569696
  @test qangle(_QTEST_A, _QTEST_A) == 0
  @test qangle(_QTEST_A, -_QTEST_A) == 0
  @test qangle([1, 0, 0, 0], [0, 1, 0, 0]) ≈ π
  @test qangle(qeye(), [cos(5e-10), sin(5e-10), 0, 0]) ≈ 1e-9
end

@testset "Display" begin
  s = " 1.0000 <  2.0000,  3.0000,  4.0000 >"
  @test q2str(SA[1, 2, 3, 4]) == s
  @test q2str([1, 2, 3, 4]) == s
  @test q2str(_QTEST_A) == " 0.1826 <  0.3651,  0.5477,  0.7303 >"
  @test q2str([1, 2, 3, 4]; delim = ("<<", ">>")) ==
        " 1.0000 <<  2.0000,  3.0000,  4.0000 >>"
  a, b, c, d = lpad.(("1.000000", "2.000000", "3.000000", "4.000000"), 20)
  @test q2str([1, 2, 3, 4]; fmt = "%20.6f") == "$a < $b, $c, $d >"
  @test sprint(qprint, SA[1, 2, 3, 4]) == s * "\n"
  @test sprint(io -> qprint(io, [1, 2, 3, 4]; fmt = "%.1f")) == "1.0 < 2.0, 3.0, 4.0 >\n"
end

function _qtest_allocs(rng, p, q, v, R)
  return @allocated begin
    qslerp(qqmul(p, qconj(q)), qunit(q), 0.3; shortest = true)
    qpow(p, 3)
    qdot(p, qvmul(q, v))
    vvmul(v / 2, v / 2)
    qangle(p, r2q(R; shortest = true))
    q2r(p; order = :xyzs)
    qrand(rng)
    qrand(rng; theta_range = (0.1, 0.2))
  end
end

@testset "Type stability and allocations" begin
  v, R = SA[0.3, -0.2, 0.5], q2r(_QTEST_C)
  args = (SpatialMath.Random.Xoshiro(1), _QTEST_A, _QTEST_C, v, R)
  _qtest_allocs(args...)
  @test _qtest_allocs(args...) == 0
  @test (@inferred r2q(R)) isa SVector{4,Float64}
  @test (@inferred qslerp(_QTEST_A, _QTEST_C, 0.3)) isa SVector{4,Float64}
  @test (@inferred qslerp(SA[1, 0, 0, 0], SA[0, 1, 0, 0], 0)) isa SVector{4,Float64}
  @test (@inferred q2v(_QTEST_A)) isa SVector{3,Float64}
  @test (@inferred qrand(args[1])) isa SVector{4,Float64}

  qb = r2q(q2r(qunit(SA[big(1), 2, 3, 4])))
  @test eltype(qb) == BigFloat
  @test norm(qb - SA[big(1), 2, 3, 4] / sqrt(big(30))) < 1e-70
end

@testset "qslerp keeps unit length close to antipodal inputs" begin
  a = SVector(0.5, 0.5, -0.5, 0.5)
  for δ in (1e-3, 1e-6, 1e-8, 1e-10, 1e-12, 1e-14), s in (0.1, 0.5, 0.8)
    b = -(a + δ * SVector(0.3, -0.2, 0.7, 0.4))
    b /= norm(b)
    q = qslerp(a, b, s)
    @test norm(q) ≈ 1 atol = 1e-15
    # moves by sθ from the start
    @test 2 * atan(norm(q - a), norm(q + a)) ≈ s * 2 * atan(norm(b - a), norm(b + a))
  end
end
