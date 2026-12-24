# SteepestDescent

`SteepestDescent` implementa o método de máxima descida multiobjetivo de
Fliege e Svaiter [Fliege2000Steepest](@cite). Ele minimiza
``F(x)=(f_1(x),\ldots,f_m(x))`` em ``\mathbb{R}^n``, sem restrições e sem o
termo `h`. Há duas opções além do método original. O passo inicial de cada
busca pode ser o de Barzilai e Borwein [Barzilai1988TwoPoint](@cite), e a
busca pode ser a não monótona do tipo máximo de Mita, Fukuda e Yamashita
[Mita2019Nonmonotone](@cite).

```julia
result = SteepestDescent(evalf, evalJf, x0, SteepestDescent_options();
                         callback=callback, linesearch=search)
```

`evalf(x)` devolve o vetor dos ``m`` objetivos e `evalJf(x)` devolve a
Jacobiana ``m\times n``, cuja linha ``i`` é ``\nabla f_i(x)^\top``.

## Subproblema de direção

A direção de máxima descida ``v(x)`` é a solução de

```math
\min_{v\in\mathbb{R}^n}\ \max_{i=1,\ldots,m}\nabla f_i(x)^\top v+\tfrac12\lVert v\rVert^2 ,
```

e ``\theta(x)`` é o valor ótimo desse problema. O solver resolve o dual,

```math
\gamma\in\operatorname*{arg\,min}_{\gamma\in\Delta_m}\ \tfrac12\lVert J_F(x)^\top\gamma\rVert^2 ,
\qquad v(x)=-J_F(x)^\top\gamma ,
\qquad \theta(x)=-\tfrac12\lVert v(x)\rVert^2 ,
```

em que ``\Delta_m`` é o simplex unitário. Um ponto ``x`` é Pareto crítico
exatamente quando ``v(x)=0``. O cálculo de ``\gamma`` está descrito em
[Direction subproblems](@ref).

## Iteração

Em ``x^k``, com ``d^k=v(x^k)``, o método faz
``x^{k+1}=x^k+\alpha_k d^k``. O passo ``\alpha_k`` vem da busca linear, cuja
primeira tentativa é ``1`` ou o passo de Barzilai–Borwein (opção
`initial_step`).

Com `initial_step=:bb`, a partir da segunda iteração a primeira tentativa é

```math
\alpha^{BB}_k=\frac{\langle s,s\rangle}{\langle s,y\rangle},
\qquad s=x^k-x^{k-1},
\qquad y=\bigl(J_F(x^k)-J_F(x^{k-1})\bigr)^\top\gamma^k ,
```

truncada em ``[`` `bb_min`, `bb_max` ``]``, em que ``\gamma^k`` são os pesos
da direção atual. A tentativa é ``1`` na primeira iteração e quando
``\langle s,y\rangle\le 0``.

## Busca linear

O padrão é o `BackTracking` do
[MultiObjectiveLineSearches.jl](https://github.com/VectorOptimizationGroup/MultiObjectiveLineSearches.jl)
com ``c_1=10^{-4}``, redução do passo pela metade (`tau_1 = tau_2 = 0.5`) e
passos em ``[10^{-20},10^{10}]``. Um passo ``\alpha`` é aceito quando

```math
f_i(x^k+\alpha d^k)\le R_i^k+c_1\,\alpha\,\nabla f_i(x^k)^\top d^k ,
\qquad i=1,\ldots,m .
```

Com `memory = 0`, ``R^k=F(x^k)`` e a condição é a de Armijo de
[Fliege2000Steepest](@cite). Com `memory = M > 0`, ``R_i^k`` é o maior valor
de ``f_i`` nos últimos ``\min(k,M)+1`` iterados, como na busca do tipo máximo
de [Mita2019Nonmonotone](@cite).

A palavra-chave `linesearch` também aceita `Wolfe`, nas condições padrão ou
fortes, com `memory = 0`. Nesse caso cada tentativa avalia ``F`` e a Jacobiana
juntas, e o passo aceito reaproveita essas avaliações. O intervalo
``[`` `minstep`, `maxstep` ``]`` da busca deve conter ``1`` e, com
`initial_step=:bb`, também ``[`` `bb_min`, `bb_max` ``]``. Veja
[Line search](@ref backtracking).

## Critério de parada

O método para com `status = :optimality_tolerance` quando
`abs_theta < opt_tol`, com desigualdade estrita, ou quando a direção é nula.
O teste também é feito no ponto inicial. A medida `abs_theta` depende de
`stationarity_norm`.

- `:euclidean` dá ``\lvert\theta(x)\rvert=\tfrac12\lVert v(x)\rVert^2``.
- `:max` dá ``\min_{\gamma\in\Delta_m}\lVert J_F(x)^\top\gamma\rVert_\infty``,
  calculada por um problema de programação linear.

As duas medidas se anulam exatamente nos pontos Pareto críticos, e a direção
é a mesma nos dois casos.

## Opções

[`SteepestDescent_options`](@ref) aceita as opções abaixo.

| Opção | Padrão | Significado |
| --- | --- | --- |
| `max_iter` | `1000` | Número máximo de iterações |
| `opt_tol` | `1e-4` | Tolerância do teste `abs_theta < opt_tol` |
| `max_time` | `3600.0` | Limite de tempo, em segundos |
| `stationarity_norm` | `:euclidean` | Medida de estacionariedade, `:euclidean` ou `:max` |
| `initial_step` | `:unit` | Primeira tentativa de passo, `:unit` (igual a 1) ou `:bb` |
| `bb_min`, `bb_max` | `1e-10`, `1e10` | Truncamento do passo de Barzilai–Borwein |
| `memory` | `0` | Memória ``M`` da busca não monótona; `0` é a busca monótona |
| `verbose` | `1` | `0` suprime a saída |
| `print_interval` | `1` | Iterações entre duas linhas da saída |
| `store_level` | `:none` | Históricos guardados no resultado |

## Exemplo

```jldoctest steepest
julia> using MOSolvers

julia> f(x) = [x[1]^2 + x[2]^2, (x[1] - 2)^2 + x[2]^2];

julia> Jf(x) = [2x[1] 2x[2]; 2(x[1] - 2) 2x[2]];

julia> r = SteepestDescent(f, Jf, [3.0, 1.0], SteepestDescent_options(verbose=0));

julia> (converged(r), r.status, r.abs_theta < 1e-4)
(true, :optimality_tolerance, true)

julia> bb = SteepestDescent(f, Jf, [3.0, 1.0],
           SteepestDescent_options(verbose=0, initial_step=:bb, memory=4));

julia> w = SteepestDescent(f, Jf, [3.0, 1.0], SteepestDescent_options(verbose=0);
           linesearch=Wolfe(condition=:strong));

julia> (converged(bb), converged(w))
(true, true)
```

## Resultado

O resultado é um [`MOSolvers.OptimResult`](@ref). Os campos próprios deste
método são os seguintes.

| Campo | Significado |
| --- | --- |
| `abs_theta` | Medida de estacionariedade em `x`, conforme `stationarity_norm` |
| `n_f_evals` | Avaliações de ``F``, incluídas a inicial e as tentativas da busca |
| `n_Jf_evals` | Jacobianas avaliadas. Com `BackTracking`, uma por iteração mais a inicial. Com `Wolfe`, uma por tentativa mais a inicial |
| `n_scaled_directions` | Iterações que usaram a direção dos objetivos escalados |

Além de `:optimality_tolerance`, os valores de `status` são `:max_iter`,
`:max_time`, `:callback`, `:evaluation_failure` (uma avaliação falhou durante
a busca), `:subproblem_failure` (o subproblema não devolveu direção),
`:line_search_failure` (a busca falhou, ou terminou com aviso no próprio
``x``) e `:numerical_failure` (valores não finitos, ou nenhuma direção de
descida disponível). Veja [Results and stopping](@ref).

!!! note "Diferenças em relação ao enunciado do método"
    A implementação difere de [Fliege2000Steepest](@cite) nos pontos abaixo.

    - **Subproblema.** A direção é obtida pelo dual no simplex, e não pelo
      problema primal do enunciado. As duas formas têm a mesma solução
      ``v(x)``.
    - **Salvaguarda de descida.** Em aritmética exata, ``v(x)`` é direção de
      descida para todos os objetivos. Em ponto flutuante, o teste
      ``\nabla f_i(x)^\top v(x)<0`` pode falhar quando algum gradiente é
      muitas ordens de grandeza maior que ``\lVert v(x)\rVert``. Nesse caso
      a iteração usa a direção de máxima descida dos objetivos escalados por
      ``1/\max(1,\lVert\nabla f_i(x)\rVert_\infty)``, que é de descida para
      todos os objetivos. Essa troca não faz parte da teoria de convergência
      do artigo. O campo `n_scaled_directions` conta as iterações em que ela
      ocorre. A medida `abs_theta` e o teste de parada continuam usando
      ``v(x)``. O método só para com `:numerical_failure` se essa direção
      também falhar no teste.
    - **Aviso da busca de Wolfe.** Quando a busca de `Wolfe` termina com
      aviso, o passo é aceito, salvo se o ponto obtido for o próprio ``x``.
      Nesse último caso o método para com `:line_search_failure`.
    - **Opções adicionais.** O passo inicial de Barzilai–Borwein, a memória
      não monótona e a busca de Wolfe não fazem parte do método original. Com
      as opções padrão, a busca é a de Armijo com redução do passo pela
      metade a partir de ``1``.
