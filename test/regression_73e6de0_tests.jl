using MOSolvers
using Test

include("regression_cases.jl")
include("regression_reference.jl")

# PDFPM with decrease_rule = :epsilon_trace and BFGS, ProxGrad and CondG reproduce
# commit 73e6de0. The reference keeps the bits of x and F produced at that commit (Linux).
# Status and counts must match exactly. x and F are compared with a tolerance: their last
# bits depend on the platform and on the BLAS kernel used by Ipopt, so a bit-for-bit
# comparison only holds on the machine that generated them.
const REGRESSION_RTOL = sqrt(eps(Float64))
const REGRESSION_ATOL = 1e-10   # the subproblem tolerance of the cases

regression_floats(bits) = reinterpret(Float64, bits)
regression_maxdiff(a, b) = isempty(a) ? 0.0 : maximum(abs.(a .- b))

@testset "Regression against 73e6de0" begin
    common = (verbose=0, max_iter=30, subproblem_tol=1e-10)
    compared = 0
    max_dx = max_dF = 0.0
    n_bits_differ = 0
    for p in regression_problems(), delta in REGRESSION_DELTAS
        h = RobustTerm([regression_A(length(p.x0), j) for j in 1:length(p.evalf(p.x0))], delta)
        runs = (PDFPM=() -> PDFPM(p.evalf, p.x0,
                                  PDFPM_options(; common..., epsilon=1e-4, max_subproblem_iter=20,
                                                decrease_rule=:epsilon_trace, curvature=:bfgs);
                                  evalJf=p.evalJf, h, lb=p.lb, ub=p.ub),
                ProxGrad=() -> ProxGrad(p.evalf, p.evalJf, p.x0, ProxGrad_options(; common...); h, lb=p.lb, ub=p.ub),
                CondG=() -> CondG(p.evalf, p.evalJf, p.x0, CondG_options(; common...); h, lb=p.lb, ub=p.ub))
        for (solver, run) in pairs(runs)
            got, ref = regression_record(run()), REGRESSION_REFERENCE[(solver, p.name, delta)]
            @testset "$solver $(p.name) δ=$delta" begin
                for field in (:status, :iter, :n_f_evals, :n_Jf_evals, :n_sigma_doublings)
                    @test getfield(got, field) == getfield(ref, field)
                end
                x, xref = regression_floats(got.x), regression_floats(ref.x)
                F, Fref = regression_floats(got.Fval), regression_floats(ref.Fval)
                @test x ≈ xref rtol=REGRESSION_RTOL atol=REGRESSION_ATOL
                @test F ≈ Fref rtol=REGRESSION_RTOL atol=REGRESSION_ATOL
                if length(x) == length(xref) && length(F) == length(Fref)
                    max_dx = max(max_dx, regression_maxdiff(x, xref))
                    max_dF = max(max_dF, regression_maxdiff(F, Fref))
                end
                n_bits_differ += (got.x != ref.x || got.Fval != ref.Fval)
            end
            compared += 1
        end
    end
    @test compared == length(REGRESSION_REFERENCE) == 30
    @test any(k -> k[1] === :PDFPM && REGRESSION_REFERENCE[k].n_sigma_doublings > 0, keys(REGRESSION_REFERENCE))
    @info "Regression against 73e6de0: largest difference from the reference bits" max_abs_dx = max_dx max_abs_dF = max_dF cases_not_bit_for_bit = "$n_bits_differ/$compared"
end
