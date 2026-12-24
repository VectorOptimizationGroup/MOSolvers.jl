# MOSolvers.jl

Julia solvers for composite multiobjective optimization: [CondG](https://doi.org/10.1080/02331934.2023.2257709),
[ProxGrad](https://doi.org/10.1007/s10589-018-0043-x), and
[PDFPM](https://doi.org/10.48550/arXiv.2508.20071). For smooth unconstrained
problems it also provides [SteepestDescent](https://doi.org/10.1007/s001860000043)
and [ConjugateGradient](https://doi.org/10.1137/17M1126588).

## Installation

```julia
import Pkg
Pkg.add(url="https://github.com/VectorOptimizationGroup/MultiObjectiveLineSearches.jl")
Pkg.add(url="https://github.com/VectorOptimizationGroup/MOSolvers.jl")
```

## Example

```julia
using MOSolvers

f(x) = [x[1]^2, (x[1] - 2)^2]
Jf(x) = reshape([2x[1], 2(x[1] - 2)], 2, 1)

result = ProxGrad(f, Jf, [3.0], ProxGrad_options(verbose=0); lb=[-3.0], ub=[3.0])

converged(result)
result.x, result.Fval, result.status
```

A convex term `h` (here the robust term `hⱼ(x) = δ‖Aⱼ⁻ᵀx‖₁`) is passed as a keyword:

```julia
A = [ones(1, 1), ones(1, 1)]
result = ProxGrad(f, Jf, [3.0], ProxGrad_options(verbose=0); h=RobustTerm(A, 0.1),
                  lb=[-3.0], ub=[3.0])
```

## Documentation

The [documentation](docs/src/index.md) covers the problem formulation, solver
options, stopping criteria, line searches, API, and references.
See [docs/README.md](docs/README.md) to browse it on a local server.

## License

MOSolvers.jl is distributed under the [MIT License](LICENSE).
