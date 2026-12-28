# Solver sources

- `condg.jl`: conditional-gradient method.
- `proxgrad.jl`: proximal-gradient method.
- `pdfpm.jl`: partially derivative-free proximal method.
- `steepest_descent.jl`: multiobjective steepest descent method.
- `conjugate_gradient.jl`: nonlinear conjugate gradient method (β of Dai–Yuan, conjugate descent or modified Dai–Yuan with the strong Wolfe line search; β of Polak–Ribière–Polyak or Hestenes–Stiefel, truncated at zero, of Fletcher–Reeves or of Hager–Zhang, with the Wolfe line search with an upper tolerance).

See the [algorithm guide](../../docs/src/algorithms/index.md) and
[problem formulation](../../docs/src/guides/problems.md) for usage and mathematical inputs.
