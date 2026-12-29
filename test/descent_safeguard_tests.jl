using MOSolvers
using LinearAlgebra
using Test

# Descent safeguard for badly scaled Jacobians (_scaled_descent_direction!): at points where one
# gradient is many orders of magnitude larger than v(x), the computed v(x) can fail the descent
# test by rounding alone. Problem AP4 of Ansary and Panda (2014), written here as in
# MultiObjectiveProblems.jl; at x_big, f₃ ≈ 8.2e33 and ‖v(x_big)‖ ≈ 780.
ap4_f(x) = [((x[1] - 1)^4 + 2(x[2] - 2)^4 + 3(x[3] - 3)^4) / 9,
            exp(sum(x) / 3) + sum(abs2, x),
            (3exp(-x[1]) + 4exp(-x[2]) + 3exp(-x[3])) / 12]
function ap4_J(x)
    e = exp(sum(x) / 3) / 3
    return [4(x[1] - 1)^3/9 8(x[2] - 2)^3/9 12(x[3] - 3)^3/9
            e + 2x[1]       e + 2x[2]       e + 2x[3]
            -exp(-x[1])/4   -exp(-x[2])/3   -exp(-x[3])/4]
end
const x_big = [81.32733364707173, -79.1921185612469, 19.469459108660686]

@testset "Descent safeguard: scaled steepest descent direction" begin
    J = ap4_J(x_big)
    n = length(x_big)
    d, slopes = zeros(n), zeros(3)
    @test MOSolvers._scaled_descent_direction!(d, slopes, J)
    @test slopes == J * d && all(<(0), slopes)
    # d is the steepest descent direction of the rows scaled by 1/max(1, ‖∇fᵢ‖∞)
    s = [max(1.0, norm(J[i, :], Inf)) for i in 1:3]
    @test d ≈ -((J ./ s)' * MOSolvers.steepest_descent_weights(J ./ s)[1])
    @test norm(J * d - slopes) == 0

    # Gradients with ‖∇fᵢ‖∞ ≤ 1 are not scaled: the direction is v(x)
    G = [0.5 -0.2 0.1; -0.3 0.4 0.0; 0.1 0.1 -1.0]
    v = zeros(n)
    MOSolvers.steepest_descent_direction!(v, G)
    @test MOSolvers._scaled_descent_direction!(d, slopes, G) && d == v

    # Nonfinite Jacobian and a critical point (zero gradient): no direction
    @test !MOSolvers._scaled_descent_direction!(d, slopes, [NaN 1.0; 1.0 0.0])
    @test !MOSolvers._scaled_descent_direction!(zeros(2), zeros(2), [1.0 0.0; -1.0 0.0])

    # Float32 keeps the element type
    J32 = Float32[1f20 0 0; 0 1 0; 0 0 -1]
    d32, s32 = zeros(Float32, 3), zeros(Float32, 3)
    @test MOSolvers._scaled_descent_direction!(d32, s32, J32) == (maximum(s32) < 0)
end

# Whether v(x) fails the test at a given point depends on the last bits of JF(x): the runs start
# at the first point, a few units of rounding away from x_big, where it fails.
function safeguard_start()
    points = (x_big .* (1 .+ i * eps() .* [1, -1, 2]) for i in 0:199)
    fails(J) = !(maximum(J * -(J' * MOSolvers.steepest_descent_weights(J)[1])) < 0)
    return first(Iterators.filter(x -> fails(ap4_J(x)), points))
end

@testset "Descent safeguard in SteepestDescent and ConjugateGradient (AP4, F₃ ≈ 8e33)" begin
    x0 = safeguard_start()
    sd = SteepestDescent(ap4_f, ap4_J, x0, SteepestDescent_options(; verbose=0, max_iter=5000);
                         linesearch=Wolfe(; condition=:strong))
    @test sd.status !== :numerical_failure && sd.iter >= 1
    @test all(sd.Fval .<= sd.F_init)
    @test converged(sd)
    cg = ConjugateGradient(ap4_f, ap4_J, x0, ConjugateGradient_options(; verbose=0, max_iter=5000))
    @test cg.status !== :numerical_failure && cg.iter >= 1
    @test all(cg.Fval .<= cg.F_init)
    @test converged(cg)
    @test sd.n_scaled_directions >= 1 && cg.n_scaled_directions >= 1
end
