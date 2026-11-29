using MOSolvers
using MOSolvers: JuMP, HiGHS
using LinearAlgebra
using Random
using Test

# The convex term h of F = f + h: RobustTerm (hⱼ(x) = δ‖Ãⱼ⁻ᵀx‖₁ against its epigraph and a BigFloat
# reference, its validation), the keyword `h` of the solvers (h = nothing, m from evalf, checks of
# the term) and the protocol of AbstractConvexTerm with a user-defined term.

evaluate(term, x, m) = (h = zeros(eltype(x), m); (term_value!(h, term, x)..., h))

# min t over the epigraph of hⱼ at the fixed point u = x: hⱼ(x) by a linear program.
function epigraph_value(term, j, x)
    model = JuMP.Model(HiGHS.Optimizer)
    JuMP.set_silent(model)
    u = JuMP.@variable(model, [1:length(x)])
    JuMP.fix.(u, x)
    t = term_epigraph!(model, term, j, u)
    JuMP.@objective(model, Min, t)
    JuMP.optimize!(model)
    @assert JuMP.termination_status(model) == JuMP.MOI.OPTIMAL
    return JuMP.objective_value(model)
end

# Bound of the closed form against the exact value: c κ u ‖c‖₁ δ with this c.
const EVALH_ERROR_CONSTANT = 2.0

@testset "Closed form of h against the linear program of its epigraph" begin
    for n in (2, 5, 10), delta in (0.01, 0.1, 1.0), seed in 1:5
        rng = MersenneTwister(100n + seed)
        A = [rand(rng, n, n) + n * I for _ in 1:2]
        x = randn(rng, n)
        term = RobustTerm(A, delta)
        ok, _, h = evaluate(term, x, 2)
        h_lp = [epigraph_value(term, j, x) for j in 1:2]
        @test ok
        @test isapprox(h, h_lp; atol=1e-6)
    end
end

@testset "Closed form of h against a BigFloat reference" begin
    for n in (2, 5, 10, 30, 100), seed in 1:20
        rng = MersenneTwister(1000n + seed)
        A = [rand(rng, n, n)]
        kappa = h_matrix_diagnostics(A)[1].kappa
        kappa <= 1e8 || continue
        x = randn(rng, n)
        delta = 0.1
        ok, _, h = evaluate(RobustTerm(A, delta), x, 1)
        c = big.(A[1])' \ big.(x)
        exact = big(delta) * norm(c, 1)
        @test ok
        @test abs(h[1] - exact) <= EVALH_ERROR_CONSTANT * kappa * eps(Float64) * norm(c, 1) * delta
    end
end

@testset "Fold of h: exact where the linear program errs" begin
    # c₁ ≈ -5e-8 lies below the optimality tolerance of HiGHS, which keeps the wrong
    # sign of that component: error -2δ|c₁| (INV-003-explicacao, §2).
    A = [[0.8 0.3; 0.2 0.9]]
    c = [-4.786e-8, 0.1186]
    x = A[1]' * c
    delta = 0.1
    exact = big(delta) * norm(big.(A[1])' \ big.(x), 1)
    _, _, h = evaluate(RobustTerm(A, delta), x, 1)
    @test abs(h[1] - exact) <= 4 * eps(Float64)
end

@testset "Solvers with a RobustTerm: F = f + h at the returned point" begin
    evalf(x) = [sum(abs2, x), sum(abs2, x .- 1)]
    evalJf(x) = vcat(permutedims(2x), permutedims(2(x .- 1)))
    A = [[1.0 0.2; 0.1 1.0], [0.9 0.3; 0.2 1.1]]
    x0 = [2.0, -1.5]
    term = RobustTerm(A, 0.1)
    bounds = (; h=term, lb=fill(-5.0, 2), ub=fill(5.0, 2))
    runs = (PDFPM(evalf, x0, PDFPM_options(verbose=0, max_iter=5, epsilon=1e-4); evalJf, bounds...),
            PDFPM(evalf, x0, PDFPM_options(verbose=0, max_iter=3, epsilon=1e-4); bounds...),
            ProxGrad(evalf, evalJf, x0, ProxGrad_options(verbose=0, max_iter=5); bounds...),
            CondG(evalf, evalJf, x0, CondG_options(verbose=0, max_iter=5); bounds...))
    @test all(r -> r.iter >= 1, runs)
    @test all(r -> r.status !== :evaluation_failure, runs)
    for r in runs
        h = zeros(2)
        term_value!(h, term, r.x)
        @test r.Fval ≈ evalf(r.x) + h
    end
end

@testset "Validation of the matrices" begin
    singular = [1.0 1.0; 1.0 1.0]
    ill = [1.0 1.0; 1.0 1.0 + 1e-10]
    good = [1.0 0.0; 0.0 2.0]
    @test_throws r"A\[2\] is singular.*κ₂ = Inf.*max_cond_A" RobustTerm([good, singular], 0.1)
    @test_throws r"A\[2\] is ill conditioned.*κ₂ = .*max_cond_A` = 1.0e8" RobustTerm([good, ill], 0.1)
    @test_throws ArgumentError RobustTerm([good, ill], 0.1)
    @test_throws r"A\[1\] has nonfinite" RobustTerm([[NaN 0.0; 0.0 1.0]], 0.1)
    @test_throws r"A\[1\] has nonfinite" RobustTerm([[Inf 0.0; 0.0 1.0]], 0.1)
    @test_throws r"A\[1\] must be square" RobustTerm([ones(2, 3)], 0.1)
    @test_throws r"A\[2\] has size \(3, 3\)" RobustTerm([good, Matrix(1.0I, 3, 3)], 0.1)
    @test_throws r"at least one matrix" RobustTerm(Matrix{Float64}[], 0.1)
    @test_throws ArgumentError RobustTerm([good], -0.1)
    @test_throws ArgumentError RobustTerm([good], NaN)
    @test_throws ArgumentError RobustTerm([good], Inf)

    # The limit is configurable; κ₂(good) = 2.
    @test RobustTerm([good], 0.1; max_cond_A=2.5).factors !== nothing
    @test_throws r"κ₂ = 2.0.*max_cond_A` = 1.5" RobustTerm([good], 0.1; max_cond_A=1.5)
    @test_throws ArgumentError RobustTerm([good], 0.1; max_cond_A=0.0)
    @test_throws ArgumentError RobustTerm([good], 0.1; max_cond_A=-1.0)
    @test_throws ArgumentError RobustTerm([good], 0.1; max_cond_A=NaN)
    # An infinite limit still rejects a singular matrix.
    @test_throws r"singular" RobustTerm([singular], 0.1; max_cond_A=Inf)

    diagnostics = h_matrix_diagnostics([good, singular, [NaN 0.0; 0.0 1.0]])
    @test diagnostics[1].kappa ≈ cond(good) && diagnostics[1].sigma_min ≈ 1.0
    @test diagnostics[2].kappa == Inf && diagnostics[2].sigma_min <= eps()
    @test isnan(diagnostics[3].kappa) && isnan(diagnostics[3].sigma_min)
    @test h_matrix_diagnostics([zeros(2, 2)])[1] == (; kappa=Inf, sigma_min=0.0)

    # max_cond_A moved from the solver options to RobustTerm.
    for opts in (CondG_options, ProxGrad_options, PDFPM_options)
        @test !hasproperty(opts(), :max_cond_A)
        @test_throws MethodError opts(max_cond_A=1e8)
    end

    # Through the solvers: the term is validated when it is built.
    evalf(x) = [sum(abs2, x) / 2]
    evalJf(x) = permutedims(x)
    start(A) = fill(2.0, size(A[1], 1))
    for solve in ((A, d; kw...) -> CondG(evalf, evalJf, start(A), CondG_options(verbose=0, max_iter=0); h=RobustTerm(A, d; kw...)),
                  (A, d; kw...) -> ProxGrad(evalf, evalJf, start(A), ProxGrad_options(verbose=0, max_iter=0); h=RobustTerm(A, d; kw...)),
                  (A, d; kw...) -> PDFPM(evalf, start(A), PDFPM_options(verbose=0, max_iter=0); evalJf, h=RobustTerm(A, d; kw...)))
        @test_throws r"A\[1\] is singular" solve([zeros(1, 1)], 0.1)
        @test_throws r"A\[1\] is ill conditioned" solve([[1.0 1.0; 1.0 1.0 + 1e-10]], 0.1)
        @test_throws r"A\[1\] is ill conditioned" solve([[1.0 0.0; 0.0 2.0]], 0.1; max_cond_A=1.0)
    end
end

@testset "delta = 0: no factorization and no validation" begin
    singular = [1.0 1.0; 1.0 1.0]
    for A in ([singular], [[NaN 0.0; 0.0 1.0]])
        term = RobustTerm(A, 0.0)
        @test term.factors === nothing && term.delta == 0.0
        ok, _, h = evaluate(term, [1.0, -2.0], 1)
        @test ok && h == [0.0]
    end
    evalf(x) = [sum(abs2, x)]
    evalJf(x) = permutedims(2x)
    r = ProxGrad(evalf, evalJf, [1.0, 1.0], ProxGrad_options(verbose=0, max_iter=2); h=RobustTerm([singular], 0.0))
    @test r.status !== :evaluation_failure
end

@testset "term_value! of RobustTerm: failures, types and allocations" begin
    A = [[1.0 0.0; 0.0 2.0]]
    term = RobustTerm(A, 0.1)
    @test ncomponents(term) == 1 && ncomponents(RobustTerm([A[1], A[1]], 0.0)) == 2
    @test sprint(show, term) == "RobustTerm{Float64}(m = 1, n = 2, δ = 0.1)"
    for bad in ([NaN, 1.0], [Inf, 1.0])
        ok, message, _ = evaluate(term, bad, 1)
        @test !ok && occursin("h_1", message) && occursin("nonfinite", message)
    end
    big_h = RobustTerm([[1e-300 0.0; 0.0 1e-300]], 1.0)
    ok, message, _ = evaluate(big_h, [1e300, 1e300], 1)
    @test !ok && occursin("h_1", message) && occursin("not finite", message)

    x = [1.0, -2.0]
    h = zeros(1)
    @test (@inferred term_value!(h, term, x)) isa Tuple{Bool, String}
    @test h == [0.1 * (1.0 + 1.0)]
    @test (term_value!(h, term, view([0.0, 1.0, -2.0], 2:3)); h == [0.2])

    # Element type: the promotion of A and delta; integer matrices give Float64.
    t32 = RobustTerm([Float32[1 0; 0 2]], 0.5f0)
    h32 = zeros(Float32, 1)
    @test t32 isa RobustTerm{Float32}
    @test term_value!(h32, t32, Float32[2, 4])[1] && h32 == Float32[2]
    @test t32.factors isa Vector{LU{Float32, Matrix{Float32}, Vector{Int}}}
    @test RobustTerm([[1 0; 0 2]], 1) isa RobustTerm{Float64}
    @test RobustTerm([Float32[1 0; 0 2]], 0.5) isa RobustTerm{Float64}
    @test MOSolvers._convert_term(Float32, RobustTerm(A, 0.1)) isa RobustTerm{Float32}

    # Only the work vector is allocated.
    for n in (2, 30, 100)
        p = RobustTerm([rand(MersenneTwister(n), n, n) + n * I], 0.1)
        y, g = randn(MersenneTwister(n), n), zeros(1)
        term_value!(g, p, y)
        @test (@allocated term_value!(g, p, y)) <= 8n + 128
    end
end

# ---------------------------------------------------------------------------
# The keyword h of the solvers
# ---------------------------------------------------------------------------

const KW_A = [[1.0 0.2; 0.1 1.0], [0.9 0.3; 0.2 1.1]]
kw_f(x) = [x[1]^2 + x[2]^2, (x[1] - 5.0)^2 + (x[2] - 5.0)^2]
kw_J(x) = [2x[1] 2x[2]; 2(x[1] - 5.0) 2(x[2] - 5.0)]
const KW_BOUNDS = (; lb=fill(-10.0, 2), ub=fill(10.0, 2))
const KW_X0 = [7.0, -3.0]

function kw_solve(method, h; evalf=kw_f, evalJf=kw_J, x0=KW_X0, max_iter=20)
    kw = (; verbose=0, max_iter, store_level=:medium)
    method === :condg && return CondG(evalf, evalJf, x0, CondG_options(; kw...); h, KW_BOUNDS...)
    method === :proxgrad && return ProxGrad(evalf, evalJf, x0, ProxGrad_options(; kw...); h, KW_BOUNDS...)
    method === :pdfpm && return PDFPM(evalf, x0, PDFPM_options(; kw..., epsilon=1e-4); evalJf, h, KW_BOUNDS...)
    return PDFPM(evalf, x0, PDFPM_options(; kw..., epsilon=1e-4); h, KW_BOUNDS...)  # finite differences
end

const KW_METHODS = (:condg, :proxgrad, :pdfpm, :pdfpm_fd)

result_fields(r) = Tuple(getfield(r, f) for f in fieldnames(typeof(r)) if f ∉ (:total_time, :subproblem_time))

@testset "h = nothing: the same run as a RobustTerm with delta = 0" begin
    for method in KW_METHODS
        plain = kw_solve(method, nothing)
        zero_term = kw_solve(method, RobustTerm(KW_A, 0.0))
        @test plain.iter >= 1
        @test isequal(result_fields(plain), result_fields(zero_term))
        # The default of the keyword is nothing.
        default = method === :condg ? CondG(kw_f, kw_J, KW_X0, CondG_options(verbose=0, max_iter=20, store_level=:medium); KW_BOUNDS...) :
                  method === :proxgrad ? ProxGrad(kw_f, kw_J, KW_X0, ProxGrad_options(verbose=0, max_iter=20, store_level=:medium); KW_BOUNDS...) :
                  nothing
        default === nothing || @test isequal(result_fields(default), result_fields(plain))
    end

    # The subproblems without a term equal those of a vanishing RobustTerm.
    x, J, h = [1.0, -2.0], [1.0 2.0; -1.0 0.5], zeros(2)
    bounds = (fill(-3.0, 2), fill(3.0, 2))
    for sub in (MOSolvers.subproblem_condg, MOSolvers.subproblem_proxgrad, MOSolvers.subproblem_pdfpm)
        @test isequal(sub(x, J, h, nothing, bounds...), sub(x, J, h, RobustTerm(KW_A, 0.0), bounds...))
    end
end

@testset "m comes from evalf(x0), and that evaluation is counted once" begin
    # Three objectives with h = nothing: no matrix is needed to give m.
    f3(x) = [sum(abs2, x), sum(abs2, x .- [1, 0]), sum(abs2, x .- [0, 1])]
    J3(x) = vcat(permutedims(2x), permutedims(2(x .- [1, 0])), permutedims(2(x .- [0, 1])))
    for method in KW_METHODS
        r = kw_solve(method, nothing; evalf=f3, evalJf=J3, x0=[2.0, 2.0])
        @test length(r.Fval) == 3 && r.iter >= 1 && length(r.Fval_trace[1]) == 3
    end

    # evalf and evalJf are called exactly n_f_evals and n_Jf_evals times (finite differences
    # count one Jacobian evaluation and the evaluations of f they make).
    for method in KW_METHODS, h in (nothing, RobustTerm(KW_A, 0.1))
        calls_f, calls_J = Ref(0), Ref(0)
        counted_f(x) = (calls_f[] += 1; kw_f(x))
        counted_J(x) = (calls_J[] += 1; kw_J(x))
        r = kw_solve(method, h; evalf=counted_f, evalJf=counted_J)
        @test calls_f[] == r.n_f_evals
        @test calls_J[] == (method === :pdfpm_fd ? 0 : r.n_Jf_evals)
    end

    # max_iter = 0: one evaluation of f at x0 (and the Jacobian), as before the keyword h.
    for method in (:condg, :proxgrad, :pdfpm)
        r = kw_solve(method, RobustTerm(KW_A, 0.1); max_iter=0)
        @test r.n_f_evals == 1 && r.n_Jf_evals == 1 && r.x == KW_X0
    end
end

@testset "The term must match evalf(x0) and x0" begin
    one_matrix = RobustTerm(KW_A[1:1], 0.1)
    three = RobustTerm([KW_A..., KW_A[1]], 0.0)
    wrong_n = RobustTerm([Matrix(1.0I, 3, 3) for _ in 1:2], 0.1)
    for method in KW_METHODS
        @test_throws r"`h` has 1 components, but evalf\(x0\) has 2" kw_solve(method, one_matrix)
        @test_throws r"`h` has 3 components, but evalf\(x0\) has 2" kw_solve(method, three)
        @test_throws r"RobustTerm are 3×3, but x0 has length 2" kw_solve(method, wrong_n)
        @test_throws r"AbstractConvexTerm" kw_solve(method, KW_A)
    end
    @test_throws r"at least one value" ProxGrad(x -> Float64[], x -> zeros(0, 1), [1.0], ProxGrad_options(verbose=0))
    # The checks come before any iteration: f was evaluated once, at x0, to learn m.
    calls = Ref(0)
    @test_throws ArgumentError CondG(x -> (calls[] += 1; kw_f(x)), kw_J, KW_X0, CondG_options(verbose=0);
                                     h=one_matrix, KW_BOUNDS...)
    @test calls[] == 1
    # Float32 x0 with a Float64 term: the term is rebuilt in Float32.
    r = ProxGrad(kw_f, kw_J, Float32.(KW_X0), ProxGrad_options(verbose=0, max_iter=5);
                 h=RobustTerm(KW_A, 0.1), lb=fill(-10f0, 2), ub=fill(10f0, 2))
    @test eltype(r.x) === Float32 && eltype(r.Fval) === Float32 && r.iter >= 1
end

# ---------------------------------------------------------------------------
# A user-defined term: hⱼ(x) = cⱼ‖x‖₁
# ---------------------------------------------------------------------------

struct L1Term <: AbstractConvexTerm
    c::Vector{Float64}
end

MOSolvers.ncomponents(term::L1Term) = length(term.c)

function MOSolvers.term_value!(hx, term::L1Term, x)
    all(isfinite, x) || return false, "x has nonfinite entries"
    for j in eachindex(term.c)
        hx[j] = term.c[j] * norm(x, 1)
    end
    return true, "ok"
end

# cⱼ‖u‖₁ = min{cⱼ eᵀs : s ≥ u, s ≥ -u}: polyhedral, so CondG accepts it as well.
function MOSolvers.term_epigraph!(model, term::L1Term, j, u)
    s = JuMP.@variable(model, [eachindex(u)])
    JuMP.@constraint(model, s .>= u)
    JuMP.@constraint(model, s .>= -u)
    return term.c[j] * sum(s)
end

struct FailingTerm <: AbstractConvexTerm end
MOSolvers.ncomponents(::FailingTerm) = 2
MOSolvers.term_value!(hx, ::FailingTerm, x) = (false, "backend down")

@testset "User-defined term against RobustTerm where they coincide" begin
    # With Ãⱼ = I, RobustTerm gives hⱼ(x) = δ‖x‖₁: the L1Term with cⱼ = δ.
    delta = 0.3
    user = L1Term([delta, delta])
    robust = RobustTerm([Matrix(1.0I, 2, 2) for _ in 1:2], delta)
    @test ncomponents(user) == 2
    for x in ([1.0, -2.0], [0.0, 0.5], [-3.0, 0.25])
        hu, hr = zeros(2), zeros(2)
        @test term_value!(hu, user, x)[1] && term_value!(hr, robust, x)[1]
        @test hu ≈ hr
        @test [epigraph_value(user, j, x) for j in 1:2] ≈ hu atol = 1e-9
    end
    for method in KW_METHODS
        ru = kw_solve(method, user; max_iter=50)
        rr = kw_solve(method, robust; max_iter=50)
        @test ru.status === rr.status && converged(ru)
        @test ru.x ≈ rr.x atol = 1e-5
        @test ru.Fval ≈ rr.Fval atol = 1e-5
        hu = zeros(2)
        term_value!(hu, user, ru.x)
        @test ru.Fval ≈ kw_f(ru.x) + hu
    end
    # Different weights: only the user term expresses them; the solution still satisfies F = f + h.
    r = kw_solve(:proxgrad, L1Term([0.1, 2.0]); max_iter=50)
    @test converged(r) && r.Fval ≈ kw_f(r.x) + [0.1, 2.0] .* norm(r.x, 1)
    # A failure of term_value! stops the run with its message.
    r = kw_solve(:proxgrad, FailingTerm())
    @test r.status === :evaluation_failure && occursin("backend down", r.message)
end
