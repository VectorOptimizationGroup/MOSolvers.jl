# Direction subproblems

This page describes how the methods solve their direction subproblems and how
a failure of the inner solver is reported.

## Steepest descent direction

`SteepestDescent` and `ConjugateGradient` use the steepest descent direction
``d=-J_F(x)^\top\gamma``, where ``\gamma`` minimizes
``\tfrac12\|J_F(x)^\top\gamma\|^2`` over the unit simplex; ``\gamma`` gives
the point of least Euclidean norm in the convex hull of the gradients.

- For ``m\le 6`` objectives, ``\gamma`` comes from the enumeration of the
  faces of the simplex, and is checked on the rows of the Jacobian. If it
  fails the check, the algorithm of the next item is run, and of the two
  sets of weights the one that gives the shorter ``J_F(x)^\top\gamma`` is
  kept. If the products of the gradients overflow, ``\gamma`` comes from
  that algorithm.
- For ``m\ge 7``, ``\gamma`` comes from Wolfe's minimum-norm-point algorithm
  [Wolfe1976Finding](@cite), written in Julia. It works in the element type
  of `x0` (including `Float32`), does not allocate in its main loop, and
  needs no external solver. It replaces the HiGHS quadratic program of
  earlier versions.

If Wolfe's method finds no solution within its limit of major cycles, or the
Jacobian is not finite, the solver stops with `:subproblem_failure` and a
message that contains `"minimum-norm point (Wolfe): "`.

### Implementation notes

- **Changes to Wolfe's method.** The minimizer over the affine hull of the
  corral uses the points divided by their norms, with the constraint
  ``\sum_i\lambda_i=1`` removed by a Householder reflection and a QR
  factorization with column pivoting, instead of the normal equations of
  Method D of [Wolfe1976Finding](@cite). When rounding makes a corral affinely
  dependent, one point leaves along a vector of the null space, as in the
  proof of Carathéodory's theorem.
- **Scaling.** The Jacobian is scaled by a power of two, which is exact, so
  that its largest entry is below 2. The weights do not depend on this scale.
- **Optimality test.** The test of Step 1(c) allows for rounding a term
  proportional to ``\|p_j\|`` times ``\|x\|`` plus the size of the corral
  points, with relative tolerance ``10\sqrt{\max(m,n)}`` times the machine
  epsilon of the type. A point ``x`` at the rounding level of zero therefore
  passes the test. A gradient whose norm underflows against the largest one
  is taken as zero and gives its unit vector as ``\gamma``.
- **Stopping.** A major cycle that does not decrease ``\|x\|``, which cannot
  happen in exact arithmetic, stops the method; the point found is accepted.
  The number of major cycles is limited, because it can grow exponentially
  with the dimension [DeLoera2020Minimum](@cite).

## Optimality measures and subproblems with HiGHS and Ipopt

The stationarity measure ``\min_\gamma\|J_F(x)^\top\gamma\|_\infty`` over the
unit simplex, used by `SteepestDescent` and `ConjugateGradient` with
`stationarity_norm=:max`, and the CondG subproblem are linear programs solved
by HiGHS. The ProxGrad and PDFPM subproblems are solved by Ipopt.

- **Time limit.** HiGHS stops at the time left of `max_time`; in CondG, at
  most 5 seconds, its former limit. When no time is left, the subproblem keeps
  its own limits (5 seconds in CondG, none for the measure), so that the initial convergence test still
  runs with `max_time=0`; the solver then stops with `:max_time` at its next
  check.
- **Iteration limit.** HiGHS also stops after 10 000 simplex or interior-point
  iterations.
- **Exceptions.** An exception thrown by HiGHS or Ipopt stops the solver with
  `:subproblem_failure` and a message that contains `"HiGHS: exception "` or
  `"Ipopt: exception "`, followed by the type of the exception and the first
  line of its message. An interrupt (`Ctrl-C`) is not caught.

The ProxGrad and PDFPM subproblems are otherwise unchanged, so their results
match earlier versions bit for bit.

## Credits

**Minimum-norm point.** Julia reimplementation of the algorithm of
P. Wolfe, *Finding the nearest point in a polytope*, Math. Program.
11:128–149, 1976 [Wolfe1976Finding](@cite), Sections 3 and 4, with the
changes listed above. The limit on major cycles follows the exponential
example of J. A. De Loera, J. Haddock and L. Rademacher, *The minimum
Euclidean-norm point in a convex polytope: Wolfe's combinatorial algorithm
is exponential*, SIAM J. Comput. 49(1):138–169, 2020
[DeLoera2020Minimum](@cite). No code was copied. The following open-source
implementations were consulted, and the ideas taken from them are named:

- `sfo_min_norm_point.m`, SFO toolbox of A. Krause (BSD license, version 2.0,
  2010): the affine minimizer computed from differences of the corral points,
  and tolerances on the weights.
- `minnormpoint.m` in the repository of SteinDiscrepancy.jl by J. Gorham and
  L. Mackey (<https://github.com/jgorham/stein_discrepancy>, MIT license):
  balancing the constraint row by the largest squared norm of the points, a
  limit on the inner cycles, and an exit when the factorization fails.
- `fujishige_wolfe.py` in the product-mix repository of E. Lock
  (<https://github.com/edwinlock/product-mix>, AGPL-3.0): the rounding
  allowance of Step 1(c) and the test of a repeated point before it is added.
- `min_norm_point.py` in the discrete-modulus repository of N. Albin
  (<https://github.com/nathan-albin/discrete-modulus>, BSD-3-Clause):
  limits on the cycles with an explicit failure.
