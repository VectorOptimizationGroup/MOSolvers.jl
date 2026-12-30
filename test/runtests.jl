using Test

# A single parent test set: a failure in one file is reported without stopping the
# files that follow it.
@testset "MOSolvers" begin
    include("bk_tests.jl")
    include("convex_term_tests.jl")
    include("termination_tests.jl")
    include("pdfpm_step_tolerance_tests.jl")
    include("pdfpm_trace_tests.jl")
    include("pdfpm_diagnostics_tests.jl")
    include("pdfpm_curvature_tests.jl")
    include("regression_73e6de0_tests.jl")
    include("store_level_tests.jl")
    include("linesearch_interface_tests.jl")
    include("callback_contract_tests.jl")
    include("steepest_descent_subproblem_tests.jl")
    include("descent_safeguard_tests.jl")
    include("min_norm_point_tests.jl")
    include("steepest_descent_tests.jl")
    include("steepest_descent_wolfe_tests.jl")
    include("conjugate_gradient_tests.jl")
    include("conjugate_gradient_reference_tests.jl")
    include("conjugate_gradient_cd_mdy_tests.jl")
    include("conjugate_gradient_cd_mdy_reference_tests.jl")
    include("conjugate_gradient_prp_hs_tests.jl")
    include("conjugate_gradient_prp_hs_reference_tests.jl")
    include("conjugate_gradient_fr_tests.jl")
    include("conjugate_gradient_fr_reference_tests.jl")
    include("conjugate_gradient_strong_search_tests.jl")
    include("conjugate_gradient_hz_tests.jl")
    include("conjugate_gradient_hz_reference_tests.jl")
end
