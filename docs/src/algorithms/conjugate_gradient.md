# ConjugateGradient

`ConjugateGradient` implementa o método de gradiente conjugado não linear
para otimização vetorial de Lucambio Pérez e Prudente
[LucambioPerez2018Nonlinear](@cite), com o parâmetro ``\beta`` de Dai e Yuan
[Dai1999Nonlinear](@cite) e a busca de Wolfe forte. Ele minimiza
``F(x)=(f_1(x),\ldots,f_m(x))`` em ``\mathbb{R}^n``, sem restrições e sem o
termo `h`.

```julia
result = ConjugateGradient(evalf, evalJf, x0, ConjugateGradient_options();
                           callback=callback, linesearch=search)
```

`evalf(x)` devolve o vetor dos ``m`` objetivos e `evalJf(x)` devolve a
Jacobiana ``m\times n``, cuja linha ``i`` é ``\nabla f_i(x)^\top``.

## Subproblema de direção

Seja

```math
f(x,d)=\max_{i=1,\ldots,m}\nabla f_i(x)^\top d .
```

Uma direção ``d`` é de descida em ``x`` quando ``f(x,d)<0``. A direção de
máxima descida ``v(x)`` é a solução de

```math
\min_{v\in\mathbb{R}^n}\ f(x,v)+\tfrac12\lVert v\rVert^2 ,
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

O método gera ``x^{k+1}=x^k+\alpha_k d^k`` com

```math
d^0=v(x^0),\qquad d^k=v(x^k)+\beta_k d^{k-1}\quad(k\ge 1),
```

e ``\beta_k=\eta\,\beta_k^{DY}``, em que

```math
\beta_k^{DY}=\frac{-f(x^k,v(x^k))}{f(x^k,d^{k-1})-f(x^{k-1},d^{k-1})}
```

é a extensão vetorial do parâmetro de Dai e Yuan
[LucambioPerez2018Nonlinear](@cite).

O fator ``\eta\in[0,1]`` é a opção `beta_factor`. O padrão é
``\eta=0{,}99\,(1-\sigma)/(1+\sigma)``, em que ``\sigma`` é o parâmetro `c_2`
da busca. Com ``\sigma=0{,}1`` isso dá ``\eta=0{,}81``. Esse é o valor usado
nos experimentos de [LucambioPerez2018Nonlinear](@cite), e ele satisfaz a
condição ``0\le\eta<(1-\sigma)/(1+\sigma)`` do resultado de convergência
desse artigo para a busca de Wolfe forte. O valor ``\eta=1`` dá o parâmetro
de Dai e Yuan sem fator, cuja convergência com a busca de Wolfe forte é
tratada em [LucambioPerez2026FletcherReeves](@cite). O valor ``\eta=0`` dá o
método de máxima descida com a busca de Wolfe.

## Busca de Wolfe

O passo ``\alpha_k`` satisfaz as condições de Wolfe fortes para otimização
vetorial [LucambioPerez2018Nonlinear](@cite),

```math
\begin{aligned}
f_i(x^k+\alpha d^k)&\le f_i(x^k)+c_1\,\alpha\,f(x^k,d^k),\qquad i=1,\ldots,m,\\
\lvert f(x^k+\alpha d^k,d^k)\rvert&\le c_2\,\lvert f(x^k,d^k)\rvert ,
\end{aligned}
```

com ``0<c_1<c_2<1``. A busca é o `Wolfe` do
[MultiObjectiveLineSearches.jl](https://github.com/VectorOptimizationGroup/MultiObjectiveLineSearches.jl),
que segue o algoritmo de [LucambioPerez2019Wolfe](@cite). O padrão,
[`MOSolvers.CONJUGATE_GRADIENT_LINESEARCH`](@ref), tem ``c_1=10^{-4}``,
``c_2=0{,}1`` e passos em ``[10^{-15},10^{10}]``.

A palavra-chave `linesearch` aceita outro `Wolfe` com `condition = :strong`.
O `minstep` da busca não pode ser maior que `initial_step_min` nem que ``1``.
`BackTracking` e `Wolfe(condition = :standard)` são recusados com
`ArgumentError`. Cada tentativa de passo avalia ``F`` e a Jacobiana juntas, e
o passo aceito reaproveita essas avaliações.

A primeira tentativa de passo de cada busca é

```math
\alpha^0_0=\max\!\left(\frac{1}{\lVert d^0\rVert},\,1\right),
\qquad
\alpha^0_k=\alpha_{k-1}\,\frac{f(x^{k-1},d^{k-1})}{f(x^k,d^k)}\quad(k\ge 1),
```

com ``\alpha^0_k`` truncado em ``[`` `initial_step_min`,
`initial_step_max` ``]`` para ``k\ge 1``. Nenhuma tentativa passa do `maxstep`
da busca. A regra para ``k\ge 1`` é a de Shanno e Phua
[Shanno1980Remark](@cite), usada em [LucambioPerez2018Nonlinear](@cite).

## Reinícios

A direção volta a ser ``d^k=v(x^k)`` nos casos abaixo.

- A busca da iteração anterior terminou com aviso. O passo dessa busca é
  aceito, salvo se o ponto obtido for o próprio ``x``. Nesse último caso o
  método para com `:line_search_failure`.
- O denominador de ``\beta_k^{DY}`` não é positivo, ou ``\beta_k`` não é
  finito ou é negativo.
- A direção conjugada não é de descida, isto é, ``f(x^k,d^k)\ge 0`` ou
  alguma derivada direcional não é finita.

O campo `n_restarts` do resultado conta essas iterações.

## Critério de parada

O método para com `status = :optimality_tolerance` quando
`abs_theta < opt_tol`, com desigualdade estrita, ou quando ``v(x)=0``. O
teste também é feito no ponto inicial. Com `stationarity_norm = :euclidean`,
`abs_theta` é ``\lvert\theta(x)\rvert=\tfrac12\lVert v(x)\rVert^2``. O padrão
de `opt_tol` é ``5\sqrt{\varepsilon}``, em que ``\varepsilon`` é o épsilon de
máquina do tipo de `x0`, cerca de ``7{,}45\times10^{-8}`` em `Float64`. É a
tolerância do teste ``\theta(x^k)\ge-5\sqrt{\varepsilon}`` de
[LucambioPerez2018Nonlinear](@cite). O padrão de `max_iter`, 10000, também é
o limite de iterações dos experimentos desse artigo.

Com `stationarity_norm = :max`, `abs_theta` é
``\min_{\gamma\in\Delta_m}\lVert J_F(x)^\top\gamma\rVert_\infty``, calculada
por um problema de programação linear. A direção é a mesma nos dois casos.

## Opções

[`ConjugateGradient_options`](@ref) aceita as opções abaixo.

| Opção | Padrão | Significado |
| --- | --- | --- |
| `max_iter` | `10000` | Número máximo de iterações |
| `opt_tol` | `nothing` | Tolerância do teste `abs_theta < opt_tol`; `nothing` significa ``5\sqrt{\varepsilon}`` |
| `max_time` | `3600.0` | Limite de tempo, em segundos |
| `stationarity_norm` | `:euclidean` | Medida de estacionariedade, `:euclidean` ou `:max` |
| `beta` | `:DY` | Regra do parâmetro ``\beta``; só `:DY` está disponível |
| `beta_factor` | `nothing` | Fator ``\eta\in[0,1]``; `nothing` significa ``0{,}99\,(1-\sigma)/(1+\sigma)`` |
| `initial_step_min`, `initial_step_max` | `1e-2`, `1e2` | Truncamento da primeira tentativa de passo depois da primeira iteração |
| `verbose` | `1` | `0` suprime a saída |
| `print_interval` | `1` | Iterações entre duas linhas da saída |
| `store_level` | `:none` | Históricos guardados no resultado |

## Exemplo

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
```

## Resultado

O resultado é um [`MOSolvers.OptimResult`](@ref). Os campos próprios deste
método são os seguintes.

| Campo | Significado |
| --- | --- |
| `abs_theta` | Medida de estacionariedade em `x`, conforme `stationarity_norm` |
| `n_f_evals`, `n_Jf_evals` | Avaliações de ``F`` e da Jacobiana, uma por tentativa de passo mais a inicial |
| `n_restarts` | Iterações depois da primeira em que a direção voltou a ser ``v(x)`` |
| `n_scaled_directions` | Iterações que usaram a direção dos objetivos escalados |

Além de `:optimality_tolerance`, os valores de `status` são `:max_iter`,
`:max_time`, `:callback`, `:evaluation_failure` (uma avaliação falhou durante
a busca), `:subproblem_failure` (o subproblema não devolveu direção),
`:line_search_failure` (a busca falhou, ou terminou com aviso no próprio
``x``) e `:numerical_failure` (valores não finitos, ou nenhuma direção de
descida disponível). Veja [Results and stopping](@ref).

!!! note "Diferenças em relação ao artigo"
    A implementação difere do enunciado e dos experimentos de
    [LucambioPerez2018Nonlinear](@cite) nos pontos abaixo.

    - **Primeiro passo.** A primeira tentativa de passo da primeira iteração
      é ``\max(1/\lVert v(x^0)\rVert,\,1)``. O artigo usa
      ``1/\lVert v(x^0)\rVert``. Essa regra está em avaliação numérica e pode
      mudar em versões futuras.
    - **Truncamento do passo inicial.** Depois da primeira iteração, a
      primeira tentativa de passo é truncada em ``[10^{-2},10^{2}]``
      (opções `initial_step_min` e `initial_step_max`). O artigo usa a mesma
      regra sem truncamento.
    - **Reinícios.** A direção volta a ``v(x)`` nos casos da seção
      [Reinícios](@ref), entre eles depois de um aviso da busca. O artigo
      analisa o método sem reinícios.
    - **Salvaguarda de descida.** Em aritmética exata, ``v(x)`` é direção de
      descida para todos os objetivos. Em ponto flutuante, o teste
      ``f(x,v(x))<0`` pode falhar quando algum gradiente é muitas ordens de
      grandeza maior que ``\lVert v(x)\rVert``. Nesse caso a iteração usa a
      direção de máxima descida dos objetivos escalados por
      ``1/\max(1,\lVert\nabla f_i(x)\rVert_\infty)``, que é de descida para
      todos os objetivos. Essa troca não faz parte da teoria de convergência
      dos artigos citados. Ela conta como reinício depois da primeira
      iteração, e o campo `n_scaled_directions` conta todas as iterações em
      que ela ocorre. A medida `abs_theta` e o teste de parada continuam
      usando ``v(x)``. O método só para com `:numerical_failure` se essa
      direção também falhar no teste.
    - **Subproblema.** A direção ``v(x)`` é obtida pelo dual no simplex, e
      não pelo problema primal do enunciado. As duas formas têm a mesma
      solução, e ``\theta(x)`` é calculado como
      ``-\tfrac12\lVert v(x)\rVert^2``.
    - **Contagem de avaliações.** `n_f_evals` e `n_Jf_evals` contam
      avaliações do vetor ``F`` inteiro e da Jacobiana inteira. Nas tabelas
      do artigo, cada objetivo e cada gradiente contam uma avaliação.
