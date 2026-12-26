# API reference

## Module

```@docs
MOSolvers
```

## Solvers

```@docs
MOSolvers.CondG
MOSolvers.ProxGrad
MOSolvers.PDFPM
MOSolvers.SteepestDescent
MOSolvers.ConjugateGradient
```

## Options

```@docs
MOSolvers.CondG_options
MOSolvers.ProxGrad_options
MOSolvers.PDFPM_options
MOSolvers.CondGOptions
MOSolvers.ProxGradOptions
MOSolvers.PDFPMOptions
MOSolvers.SteepestDescent_options
MOSolvers.SteepestDescentOptions
MOSolvers.ConjugateGradient_options
MOSolvers.ConjugateGradientOptions
```

## Results

```@docs
MOSolvers.OptimResult
MOSolvers.converged
```

## Convex term

```@docs
MOSolvers.AbstractConvexTerm
MOSolvers.ncomponents
MOSolvers.term_value!
MOSolvers.term_epigraph!
MOSolvers.RobustTerm
MOSolvers.h_matrix_diagnostics
```

## Line-search configuration

`BackTracking`, `InitialStatic` and `Wolfe` are provided by
[MultiObjectiveLineSearches.jl](https://github.com/VectorOptimizationGroup/MultiObjectiveLineSearches.jl)
and exported by MOSolvers. See [Line search](@ref backtracking) for their use
with CondG, ProxGrad and SteepestDescent; `Wolfe` is accepted only by SteepestDescent
and ConjugateGradient.

```@docs
MOSolvers.STEEPEST_DESCENT_LINESEARCH
MOSolvers.CONJUGATE_GRADIENT_LINESEARCH
MOSolvers.CONJUGATE_GRADIENT_TOLERANCE_LINESEARCH
```
