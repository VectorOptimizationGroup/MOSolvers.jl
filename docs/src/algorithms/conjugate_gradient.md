# ConjugateGradient

`ConjugateGradient` implements the nonlinear conjugate gradient method for
vector optimization of Lucambio Pérez and Prudente
[LucambioPerez2018Nonlinear](@cite), with the parameter ``\beta`` of Dai and
Yuan [Dai1999Nonlinear](@cite) by default and the strong Wolfe line search. It minimizes
``F(x)=(f_1(x),\ldots,f_m(x))`` over ``\mathbb{R}^n``, without constraints and
without the term `h`.

```julia
result = ConjugateGradient(evalf, evalJf, x0, ConjugateGradient_options();
                           callback=callback, linesearch=search)
```

`evalf(x)` returns the vector of the ``m`` objectives and `evalJf(x)` returns
the ``m\times n`` Jacobian, whose row ``i`` is ``\nabla f_i(x)^\top``.

## [Direction subproblem](@id cg-direction-subproblem)

Let

```math
f(x,d)=\max_{i=1,\ldots,m}\nabla f_i(x)^\top d .
```

A direction ``d`` is a descent direction at ``x`` when ``f(x,d)<0``. The
steepest descent direction ``v(x)`` is the solution of

```math
\min_{v\in\mathbb{R}^n}\ f(x,v)+\tfrac12\lVert v\rVert^2 ,
```

and ``\theta(x)`` is the optimal value of this problem. The solver solves the
dual,

```math
\gamma\in\operatorname*{arg\,min}_{\gamma\in\Delta_m}\ \tfrac12\lVert J_F(x)^\top\gamma\rVert^2 ,
\qquad v(x)=-J_F(x)^\top\gamma ,
\qquad \theta(x)=-\tfrac12\lVert v(x)\rVert^2 ,
```

where ``\Delta_m`` is the unit simplex. A point ``x`` is Pareto critical
exactly when ``v(x)=0``. The computation of ``\gamma`` is described in
[Direction subproblems](@ref).

## [Iteration](@id cg-iteration)

The method generates ``x^{k+1}=x^k+\alpha_k d^k`` with

```math
d^0=v(x^0),\qquad d^k=v(x^k)+\beta_k d^{k-1}\quad(k\ge 1),
```

and ``\beta_k=\eta\,\beta_k^{DY}``, where

```math
\beta_k^{DY}=\frac{-f(x^k,v(x^k))}{f(x^k,d^{k-1})-f(x^{k-1},d^{k-1})}
```

is the vector extension of the Dai and Yuan parameter
[LucambioPerez2018Nonlinear](@cite).

The factor ``\eta\in[0,1]`` is the option `beta_factor`. The default is
``\eta=0.99\,(1-\sigma)/(1+\sigma)``, where ``\sigma`` is the parameter `c_2`
of the line search. With ``\sigma=0.1`` this gives ``\eta=0.81``. This is the
value used in the experiments of [LucambioPerez2018Nonlinear](@cite), and it
satisfies the condition ``0\le\eta<(1-\sigma)/(1+\sigma)`` of the convergence
result of that article for the strong Wolfe line search. The value ``\eta=1``
gives the Dai and Yuan parameter without the factor, whose convergence with
the strong Wolfe line search is treated in
[LucambioPerez2026FletcherReeves](@cite). The value ``\eta=0`` gives the
steepest descent method with the Wolfe line search.

The option `beta` selects two other parameters of
[LucambioPerez2018Nonlinear](@cite).

With `beta = :CD`, the method uses ``\beta_k=\eta\,\beta_k^{CD}``, where

```math
\beta_k^{CD}=\frac{f(x^k,v(x^k))}{f(x^{k-1},d^{k-1})}
```

is the vector extension of the conjugate descent parameter. The factor
``\eta\in[0,1]`` is again the option `beta_factor`, and its default is
``\eta=0.99\,(1-\sigma)``, the value used in the experiments of that article,
which satisfies the condition ``0\le\eta<1-\sigma`` of its convergence result
for the strong Wolfe line search.

With `beta = :mDY`, the method uses ``\beta_k=\beta_k^{mDY}``, where

```math
\beta_k^{mDY}=\frac{-f(x^k,v(x^k))}{f(x^k,d^{k-1})-\tau\,f(x^{k-1},d^{k-1})}
```

is the modified Dai and Yuan parameter. The parameter ``\tau\ge 1`` is the
option `tau`, and its default is ``\tau=1.02``, the value used in the
experiments of that article, whose convergence result for the strong Wolfe
line search requires ``\tau>1``. The value ``\tau=1`` gives the Dai and Yuan
parameter without the factor. This rule has no factor, and `beta_factor` must
be `nothing`.

With `beta = :PRPplus` and `beta = :HSplus`, the method uses
``\beta_k=\max\{\beta_k^{PRP},0\}`` and
``\beta_k=\max\{\beta_k^{HS},0\}``, where

```math
\beta_k^{PRP}=\frac{-f(x^k,v(x^k))+f(x^{k-1},v(x^k))}{-f(x^{k-1},v(x^{k-1}))},
\qquad
\beta_k^{HS}=\frac{-f(x^k,v(x^k))+f(x^{k-1},v(x^k))}{f(x^k,d^{k-1})-f(x^{k-1},d^{k-1})}
```

are the vector extensions of the Polak–Ribière–Polyak and Hestenes–Stiefel
parameters [LucambioPerez2018Nonlinear](@cite). These two rules have neither
a factor nor the parameter ``\tau``, so `beta_factor` and `tau` must be
`nothing`. Their directions must pass the test of the next section.

With `beta = :FR`, the method uses ``\beta_k=\delta\,\beta_k^{FR}``, where

```math
\beta_k^{FR}=\frac{f(x^k,v(x^k))}{f(x^{k-1},v(x^{k-1}))}
```

is the vector extension of the Fletcher–Reeves parameter
[LucambioPerez2018Nonlinear](@cite). The factor ``\delta\in(0,1]`` is the
option `beta_factor`. Its default, ``\delta=0.98``, is the value used in the
experiments of that article, whose convergence results for this parameter
require ``\delta<1``. The value ``\delta=1`` gives the Fletcher–Reeves
parameter without the factor, whose convergence with the Wolfe conditions
with an upper tolerance is treated in
[LucambioPerez2026FletcherReeves](@cite). This rule has no parameter
``\tau``, so `tau` must be `nothing`. Its directions must also pass the test
of the next section.

With `beta = :HZ` and `beta = :HZplus`, the method uses the vector extension
of the Hager–Zhang parameter [Goncalves2020Extension](@cite),

```math
\beta_k^{HZ}=\frac{1}{\Delta_k}\left(\tau_{1,k}
-\mu\,\frac{f(x^k,d^{k-1})\,(\tau_{1,k}+\tau_{3,k})}{\Delta_k}\right),
```

where

```math
\begin{aligned}
\Delta_k&=f(x^k,d^{k-1})-f(x^{k-1},d^{k-1}),\\
\tau_{1,k}&=-f(x^k,v(x^k))+f(x^{k-1},v(x^k)),\\
\tau_{3,k}&=f(x^k,v(x^{k-1}))-f(x^{k-1},v(x^{k-1})).
\end{aligned}
```

The parameter ``\mu>1/4`` is the option `hz_mu`. Its default, ``\mu=1``, is
the value used in the experiments of that article.

The value ``\beta_k^{HZ}`` can be negative. With `beta = :HZ`, the method
uses

```math
\beta_k=\max\left\{\beta_k^{HZ},\;
\frac{-1}{\lVert d^{k-1}\rVert\,\min\{\bar\eta,\lVert v(x^{k-1})\rVert\}}\right\},
```

and ``\beta_k`` can still be negative. The constant ``\bar\eta>0`` is the
option `hz_eta`, and its default, ``\bar\eta=0.01``, is the value of the
experiments of the same article. With `beta = :HZplus`, the method uses
``\beta_k=\max\{\beta_k^{HZ},0\}``, and `hz_eta` must be `nothing`. With both
rules, `beta_factor` and `tau` must be `nothing`, and the directions must
pass the test of the next section.

## [Sufficient descent test](@id cg-sufficient-descent)

A direction ``d^k`` satisfies the sufficient descent condition with the
constant ``c>0`` when

```math
f(x^k,d^k)\le c\,f(x^k,v(x^k)).
```

With `beta = :PRPplus`, `:HSplus`, `:FR`, `:HZ` and `:HZplus`, the solver obtains
this condition by the scheme of Algorithm 1 of [Goncalves2020Extension](@cite), which repeats
the line search with a smaller tolerance. The point ``x^k`` and the direction
``d^k`` are computed together, in rounds ``\ell=0,1,\ldots`` from
``x^{k-1}`` along ``d^{k-1}``.

Round ``\ell`` computes a step ``\alpha_{k-1,\ell}`` that satisfies the
Wolfe conditions with the upper tolerance ``\varepsilon_\ell`` of the
section [Wolfe line search](@ref). The first tolerance, ``\varepsilon_0``, is
given below for each rule. The round then computes the point
``x^{k,\ell}=x^{k-1}+\alpha_{k-1,\ell}\,d^{k-1}``, the parameter
``\beta_{k,\ell}`` at this point and the direction
``d^{k,\ell}=v(x^{k,\ell})+\beta_{k,\ell}\,d^{k-1}``. If

```math
f(x^{k,\ell},d^{k,\ell})\le c\,f(x^{k,\ell},v(x^{k,\ell})),
```

then ``x^k=x^{k,\ell}`` and ``d^k=d^{k,\ell}``. If the test fails and
``\beta_{k,\ell}<0``, which happens only with `beta = :HZ`, the point is kept,
``x^k=x^{k,\ell}``, and ``\beta_{k,\ell}`` is replaced by

```math
\beta_k=\frac{(1-c)\,f(x^k,v(x^k))}{f(x^k,-d^{k-1})} .
```

The direction ``d^k=v(x^k)+\beta_k d^{k-1}`` is then accepted. It satisfies
the sufficient descent condition, because ``\beta_k<0`` gives

```math
f(x^k,d^k)\le f(x^k,v(x^k))-\beta_k\,f(x^k,-d^{k-1})=c\,f(x^k,v(x^k)).
```

In the remaining case, the test fails with ``\beta_{k,\ell}\ge 0``, and the
next round uses

```math
\varepsilon_{\ell+1}=\min\left\{\frac{-0.75\,(1-c)\,f(x^{k,\ell},v(x^{k,\ell}))}{\beta_{k,\ell}},\;
\frac{f(x^{k,\ell},d^{k-1})}{2}\right\},
```

and its first trial step is ``\alpha_{k-1,\ell}``. This is the tolerance of
the experiments of [Goncalves2020Extension](@cite). It is at most half of the
directional derivative at the rejected step, so the tolerance is at least
halved at each round.

The constant ``c\in(0,1]`` is the option `sufficient_descent`. Its default is
``c=0.1`` with `:PRPplus`, `:HSplus` and `:FR`, the value of the experiments
of [LucambioPerez2018Nonlinear](@cite), and ``c=0.4`` with `:HZ` and
`:HZplus`, the value of the experiments of [Goncalves2020Extension](@cite).

The option `sufficient_descent_factor` relaxes the test. With the factor
``\rho\in(0,1]``, the direction is accepted when

```math
f(x^{k,\ell},d^{k,\ell})\le \rho\,c\,f(x^{k,\ell},v(x^{k,\ell})).
```

The tolerance ``\varepsilon_{\ell+1}`` and the replacement of a negative
``\beta_{k,\ell}`` use ``c`` without the factor. The default, ``\rho=1``, is
the test of [Goncalves2020Extension](@cite).

The search is not repeated when ``\varepsilon_{\ell+1}<\varepsilon_T/2``,
where ``\varepsilon_T`` is the machine epsilon of the type of `x0`. In this
case ``x^k=x^{k,\ell}`` and ``d^k=v(x^k)``. With ``c=1`` the first term of the
minimum is zero, so a direction that fails the test is always replaced by
``v(x^k)``.

With `beta = :HZ` and `beta = :HZplus`, ``\varepsilon_0=+\infty``, and the
step of the first round satisfies the standard Wolfe conditions. With one
objective, ``c\le 1-1/(4\mu)`` and `beta = :HZ`, every direction passes the
test, and the method is the one of Hager and Zhang with the standard Wolfe
conditions [Goncalves2020Extension](@cite).

With `beta = :PRPplus`, `:HSplus` and `:FR`, the option `search_condition`
chooses the tolerance of the first round. The default, `nothing`, means
`:strong`, which is

```math
\varepsilon_0=-\sigma\,f(x^{k-1},d^{k-1}),
```

where ``\sigma`` is the parameter `c_2` of the line search. The curvature
condition of the first round is then

```math
\lvert f(x^{k,0},d^{k-1})\rvert\le\sigma\,\lvert f(x^{k-1},d^{k-1})\rvert ,
```

and the step satisfies the strong Wolfe conditions, the ones used with these
three rules in the experiments of [LucambioPerez2018Nonlinear](@cite). Since
``\varepsilon_{\ell+1}\le f(x^{k,\ell},d^{k-1})/2``, the tolerances of the
other rounds are smaller than ``\varepsilon_0``, and their steps also satisfy
the strong Wolfe conditions. The article obtains the sufficient descent
condition by reducing ``f(x^k,d^{k-1})`` in the line search. It does not state
a rule for this reduction, and the solver uses the tolerances
``\varepsilon_{\ell+1}`` above.

With `search_condition = :standard`, ``\varepsilon_0=+\infty`` and the default
of `sufficient_descent` is ``c=0.4``, as with `:HZ` and `:HZplus`. The step of
the first round then satisfies the standard Wolfe conditions, as in the scheme
of [Goncalves2020Extension](@cite). The other rounds are the same.

A point ``x^{k,\ell}`` that satisfies the stopping criterion ends the run
without the test. A point returned with a warning of the line search is
accepted, and the next direction is ``v(x^k)``, as with the other rules.

The rounds are not iterations. The iteration counter, the traces and the
callback see only the accepted point ``x^k``. The field
`n_repeated_searches` of the result counts the rounds ``\ell\ge 1``, and
their evaluations are included in `n_f_evals` and `n_Jf_evals`.

## Wolfe line search

The step ``\alpha_k`` satisfies the strong Wolfe conditions for vector
optimization [LucambioPerez2018Nonlinear](@cite),

```math
\begin{aligned}
f_i(x^k+\alpha d^k)&\le f_i(x^k)+c_1\,\alpha\,f(x^k,d^k),\qquad i=1,\ldots,m,\\
\lvert f(x^k+\alpha d^k,d^k)\rvert&\le c_2\,\lvert f(x^k,d^k)\rvert ,
\end{aligned}
```

with ``0<c_1<c_2<1``. The line search is `Wolfe` from
[MultiObjectiveLineSearches.jl](https://github.com/VectorOptimizationGroup/MultiObjectiveLineSearches.jl),
which follows the algorithm of [LucambioPerez2019Wolfe](@cite). The default,
[`MOSolvers.CONJUGATE_GRADIENT_LINESEARCH`](@ref), has ``c_1=10^{-4}``,
``c_2=0.1`` and steps in ``[10^{-15},10^{10}]``.

With `beta = :PRPplus`, `:HSplus`, `:FR`, `:HZ` and `:HZplus`, the second condition
is replaced by the curvature condition with an upper tolerance
[Goncalves2020Extension, LucambioPerez2026FletcherReeves](@cite),

```math
c_2\,f(x^k,d^k)\le f(x^k+\alpha d^k,d^k)\le\varepsilon ,
```

where ``\varepsilon\ge 0`` is given at each line search. With
``\varepsilon=+\infty`` these are the standard Wolfe conditions, and with
``\varepsilon=-c_2\,f(x^k,d^k)`` the strong ones. The first line search of each
iteration uses the strong conditions with `:PRPplus`, `:HSplus` and `:FR`, and
the standard ones with `:HZ` and `:HZplus` and with
`search_condition = :standard`. The default line search of these five rules,
[`MOSolvers.CONJUGATE_GRADIENT_TOLERANCE_LINESEARCH`](@ref), is `Wolfe` with
`condition = :tolerance` and the same constants.

The `linesearch` keyword accepts another `Wolfe`. Its `condition` must be
`:strong` with `:DY`, `:CD` and `:mDY`, and `:tolerance` with the other five
rules, for both values of `search_condition`. The default, `nothing`, selects
the default line search of the rule. The `minstep` of the line search cannot be larger than
`initial_step_min` nor than ``1``. `BackTracking`,
`Wolfe(condition = :standard)` and a condition that the rule does not accept
are rejected with an `ArgumentError`. Each trial step evaluates ``F`` and the
Jacobian together, and the accepted step reuses these evaluations.

The first trial step of each line search is

```math
\alpha^0_0=\frac{1}{\lVert d^0\rVert},
\qquad
\alpha^0_k=\alpha_{k-1}\,\frac{f(x^{k-1},d^{k-1})}{f(x^k,d^k)}\quad(k\ge 1),
```

with ``\alpha^0_k`` truncated to ``[`` `initial_step_min`,
`initial_step_max` ``]`` for ``k\ge 1``. The rule for ``k=0`` is the one of
[LucambioPerez2018Nonlinear](@cite). It is the default of the option
`first_step`, `:inverse_norm`. With `first_step = :at_least_one`, the first
trial step of the first iteration is ``\max(1/\lVert d^0\rVert,\,1)``. No
trial step exceeds the `maxstep` of the line search, and the first trial
step of the first iteration is not below its `minstep`. The rule for ``k\ge 1``
is the one of Shanno and Phua [Shanno1980Remark](@cite), used in
[LucambioPerez2018Nonlinear](@cite).

## Restarts

The direction returns to ``d^k=v(x^k)`` in the cases below.

- The line search of the previous iteration ended with a warning. The step of
  that line search is accepted, unless the point obtained is ``x`` itself. In
  this last case the method stops with `:line_search_failure`.
- The denominator of ``\beta_k^{DY}`` or of ``\beta_k^{mDY}`` is not
  positive, or ``\beta_k`` is not finite or is negative.
- With `:DY`, `:CD` and `:mDY`, the conjugate direction is not a descent
  direction, that is, ``f(x^k,d^k)\ge 0`` or some directional derivative is
  not finite.
- With `:PRPplus` and `:HSplus`, the denominator of ``\beta_k^{PRP}`` or of
  ``\beta_k^{HS}`` is not positive, ``f(x^k,v(x^k))\ge 0``, the quotient or
  some directional derivative of the direction is not finite, or the
  direction fails the [sufficient descent test](@ref cg-sufficient-descent)
  with a tolerance below ``\varepsilon_T/2``.
- With `:FR`, ``f(x^k,v(x^k))\ge 0`` or ``f(x^{k-1},v(x^{k-1}))\ge 0``, the
  quotient or some directional derivative of the direction is not finite, or
  the direction fails the sufficient descent test with a tolerance below
  ``\varepsilon_T/2``.
- With `:HZ` and `:HZplus`, ``\Delta_k\le 0`` or ``f(x^k,v(x^k))\ge 0``, the
  value ``\beta_k^{HZ}`` or some directional derivative of the direction is
  not finite, or the direction fails the sufficient descent test with
  ``\beta_k\ge 0`` and a tolerance below ``\varepsilon_T/2``. With `:HZ`, also
  when rounding prevents the replacement of a negative ``\beta_k``, that is,
  when ``f(x^k,-d^{k-1})\le 0``, the new value is not finite, or the new
  direction is not a descent direction.

The field `n_restarts` of the result counts these iterations. A parameter
``\beta_k^{PRP}``, ``\beta_k^{HS}`` or ``\beta_k^{HZ}`` truncated at zero also
gives ``d^k=v(x^k)``, and this is not counted as a restart. The replacement of
a negative ``\beta_k`` is not counted either.

## [Stopping criterion](@id cg-stopping)

The method stops with `status = :optimality_tolerance` when
`abs_theta < opt_tol`, with strict inequality, or when ``v(x)=0``. The test
is also made at the initial point. With `stationarity_norm = :euclidean`,
`abs_theta` is ``\lvert\theta(x)\rvert=\tfrac12\lVert v(x)\rVert^2``. The
default of `opt_tol` is ``5\sqrt{\varepsilon}``, where ``\varepsilon`` is the
machine epsilon of the type of `x0`, about ``7.45\times10^{-8}`` in
`Float64`. It is the tolerance of the test
``\theta(x^k)\ge-5\sqrt{\varepsilon}`` of
[LucambioPerez2018Nonlinear](@cite). The default of `max_iter`, 10000, is
also the iteration limit of the experiments of that article.

With `stationarity_norm = :max`, `abs_theta` is
``\min_{\gamma\in\Delta_m}\lVert J_F(x)^\top\gamma\rVert_\infty``, computed
by a linear program. The direction is the same in both cases.

## [Options](@id cg-options)

[`ConjugateGradient_options`](@ref) accepts the options below.

| Option | Default | Meaning |
| --- | --- | --- |
| `max_iter` | `10000` | Maximum number of iterations |
| `opt_tol` | `nothing` | Tolerance of the test `abs_theta < opt_tol`; `nothing` means ``5\sqrt{\varepsilon}`` |
| `max_time` | `3600.0` | Time limit, in seconds |
| `stationarity_norm` | `:euclidean` | Stationarity measure, `:euclidean` or `:max` |
| `beta` | `:DY` | Rule of the parameter ``\beta``: `:DY`, `:CD`, `:mDY`, `:PRPplus`, `:HSplus`, `:FR`, `:HZ` or `:HZplus` |
| `beta_factor` | `nothing` | Factor ``\eta\in[0,1]`` of `:DY` and `:CD`; `nothing` means ``0.99\,(1-\sigma)/(1+\sigma)`` with `:DY` and ``0.99\,(1-\sigma)`` with `:CD`. Factor ``\delta\in(0,1]`` of `:FR`; `nothing` means ``0.98`` |
| `tau` | `nothing` | Parameter ``\tau\ge 1`` of `:mDY`; `nothing` means ``1.02`` |
| `sufficient_descent` | `nothing` | Constant ``c\in(0,1]`` of the sufficient descent test of `:PRPplus`, `:HSplus`, `:FR`, `:HZ` and `:HZplus`; `nothing` means ``0.1`` with `:PRPplus`, `:HSplus` and `:FR` (``0.4`` with `search_condition = :standard`) and ``0.4`` with `:HZ` and `:HZplus` |
| `sufficient_descent_factor` | `nothing` | Factor ``\rho\in(0,1]`` that relaxes the sufficient descent test of the same rules to ``\rho\,c`` in place of ``c``; `nothing` means ``1`` |
| `hz_mu` | `nothing` | Parameter ``\mu>1/4`` of `:HZ` and `:HZplus`; `nothing` means ``1`` |
| `hz_eta` | `nothing` | Constant ``\bar\eta>0`` of the truncation of `:HZ`; `nothing` means ``0.01`` |
| `search_condition` | `nothing` | Conditions of the first line search of each iteration with `:PRPplus`, `:HSplus` and `:FR`, `:strong` or `:standard` (strong or standard Wolfe conditions); `nothing` means `:strong` |
| `first_step` | `:inverse_norm` | First trial step of the first iteration, `:inverse_norm` (``1/\lVert d^0\rVert``) or `:at_least_one` (``\max(1/\lVert d^0\rVert,\,1)``), where ``d^0`` is the first direction |
| `initial_step_min`, `initial_step_max` | `1e-2`, `1e2` | Truncation of the first trial step after the first iteration |
| `verbose` | `1` | `0` suppresses the output |
| `print_interval` | `1` | Iterations between two lines of the output |
| `store_level` | `:none` | Traces kept in the result |

## [Example](@id cg-example)

```jldoctest cg
julia> using MOSolvers

julia> f(x) = [x[1]^2 + x[2]^2, (x[1] - 2)^2 + x[2]^2];

julia> Jf(x) = [2x[1] 2x[2]; 2(x[1] - 2) 2x[2]];

julia> r = ConjugateGradient(f, Jf, [3.0, 1.0], ConjugateGradient_options(verbose=0));

julia> (converged(r), r.status, r.abs_theta < 5sqrt(eps()))
(true, :optimality_tolerance, true)

julia> r.n_scaled_directions
0

julia> dy = ConjugateGradient(f, Jf, [3.0, 1.0],
           ConjugateGradient_options(verbose=0, beta_factor=1.0));

julia> converged(dy)
true

julia> prp = ConjugateGradient(f, Jf, [3.0, 1.0],
           ConjugateGradient_options(verbose=0, beta=:PRPplus));

julia> converged(prp)
true

julia> fr = ConjugateGradient(f, Jf, [3.0, 1.0],
           ConjugateGradient_options(verbose=0, beta=:FR));

julia> converged(fr)
true

julia> fr = ConjugateGradient(f, Jf, [3.0, 1.0],
           ConjugateGradient_options(verbose=0, beta=:FR, search_condition=:standard));

julia> converged(fr)
true

julia> hz = ConjugateGradient(f, Jf, [3.0, 1.0],
           ConjugateGradient_options(verbose=0, beta=:HZ));

julia> converged(hz)
true
```

## [Result](@id cg-result)

The result is a [`MOSolvers.OptimResult`](@ref). The fields specific to this
method are the following.

| Field | Meaning |
| --- | --- |
| `abs_theta` | Stationarity measure at `x`, according to `stationarity_norm` |
| `n_f_evals`, `n_Jf_evals` | Evaluations of ``F`` and of the Jacobian, one per trial step plus the initial one |
| `n_restarts` | Iterations after the first in which the direction returned to ``v(x)`` |
| `n_repeated_searches` | Line searches repeated by the sufficient descent test of `:PRPplus`, `:HSplus`, `:FR`, `:HZ` and `:HZplus` |
| `n_scaled_directions` | Iterations in which the direction of the scaled objectives was formed |

Besides `:optimality_tolerance`, the values of `status` are `:max_iter`,
`:max_time`, `:callback`, `:evaluation_failure` (an evaluation failed during
the line search), `:subproblem_failure` (the subproblem returned no
direction), `:line_search_failure` (the line search failed, or ended with a
warning at ``x`` itself) and `:numerical_failure` (nonfinite values, or no
descent direction available). See [Results and stopping](@ref).

!!! note "Differences from the article"
    The implementation differs from the statement and from the experiments of
    [LucambioPerez2018Nonlinear](@cite) in the points below. The section
    [Credits](@ref cg-credits) lists the ones that follow the authors' code.

    - **Truncation of the initial step.** After the first iteration, the
      first trial step is truncated to ``[10^{-2},10^{2}]`` (options
      `initial_step_min` and `initial_step_max`). The article uses the same
      rule without truncation.
    - **Restarts.** The direction returns to ``v(x)`` in the cases of the
      section [Restarts](@ref), among them after a warning of the line
      search. The article analyzes the method without restarts.
    - **Sufficient descent with `:PRPplus`, `:HSplus` and `:FR`.** The
      article uses these three rules with the strong Wolfe conditions and the
      constant ``c=0.1`` in its experiments, and the defaults of the solver
      are these. The article does not state how the line search is continued
      when a direction fails the test. The solver repeats it with the
      tolerances of the scheme of [Goncalves2020Extension](@cite), described
      in the section [Sufficient descent test](@ref cg-sufficient-descent).
      That article states the scheme for the Hager–Zhang parameter and also
      uses it with the Hestenes–Stiefel parameter. The option
      `search_condition = :standard` gives the whole scheme, with the standard
      Wolfe conditions in the first line search and ``c=0.4``. The option
      `sufficient_descent_factor` relaxes the test. One point of the solver is
      not in the statement of the scheme: the line search is not repeated when
      the tolerance is below ``\varepsilon_T/2``.
    - **Hager–Zhang parameter.** The rules `:HZ` and `:HZplus` are not in the
      article. They follow the scheme and the constants of
      [Goncalves2020Extension](@cite). In addition to the threshold
      ``\varepsilon_T/2``, the solver checks that the direction obtained by
      the replacement of a negative ``\beta_k`` is a descent direction in
      floating point.
    - **Descent safeguard.** In exact arithmetic, ``v(x)`` is a descent
      direction for every objective. In floating point, the test
      ``f(x,v(x))<0`` can fail when some gradient is many orders of
      magnitude larger than ``\lVert v(x)\rVert``. In that case the iteration
      uses the steepest descent direction of the objectives scaled by
      ``1/\max(1,\lVert\nabla f_i(x)\rVert_\infty)``, which is a descent
      direction for every objective. This replacement is not part of the
      convergence theory of the cited articles. It counts as a restart after
      the first iteration, and the field `n_scaled_directions` counts all the
      iterations in which the scaled direction is formed, including the one
      whose line search fails. The measure `abs_theta` and the stopping
      test still use ``v(x)``. The method stops with `:numerical_failure`
      only if this direction also fails the test.
    - **Subproblem.** The direction ``v(x)`` is obtained from the dual over
      the simplex, and not from the primal problem of the statement. Both
      forms have the same solution, and ``\theta(x)`` is computed as
      ``-\tfrac12\lVert v(x)\rVert^2``.
    - **Evaluation counts.** `n_f_evals` and `n_Jf_evals` count evaluations
      of the whole vector ``F`` and of the whole Jacobian. In the tables of
      the article, each objective and each gradient counts as one evaluation.

## [Credits](@id cg-credits)

**Conjugate gradient method.** Julia reimplementation of the method of
L. R. Lucambio Pérez and L. F. Prudente, *Nonlinear conjugate gradient methods
for vector optimization*, SIAM J. Optim. 28(3):2690–2720, 2018
[LucambioPerez2018Nonlinear](@cite). The rules `:HZ` and `:HZplus` and the
scheme that repeats the line search are those of M. L. N. Gonçalves and
L. F. Prudente, *On the extension of the Hager–Zhang conjugate gradient method
for vector optimization*, Comput. Optim. Appl. 76(3):889–916, 2020
[Goncalves2020Extension](@cite).

**Authors' code.** The points below follow the behavior of CGMOP, the code of
these methods published by L. F. Prudente
(<https://github.com/lfprudente/CGMOP>, GPL-3.0). No code was copied.

- The truncation of the first trial step to ``[10^{-2},10^{2}]`` after the
  first iteration (options `initial_step_min` and `initial_step_max`).
- The return to ``v(x)`` after a line search that ended with a warning, whose
  step is accepted.
- The use of the scheme of [Goncalves2020Extension](@cite) also with
  `:PRPplus` and `:FR`. The whole scheme, with the standard Wolfe conditions
  in the first line search and ``c=0.4``, is the option
  `search_condition = :standard`, which is not the default. The default uses
  from this scheme the repetition of the line search.
- The first trial step ``\max(1/\lVert d^0\rVert,\,1)`` of the option
  `first_step = :at_least_one`, which is not the default.
- The factor ``0.99`` in the sufficient descent test, obtained with
  `sufficient_descent_factor = 0.99`. The default is ``1``.
