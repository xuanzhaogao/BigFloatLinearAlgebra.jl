# BigFloatLinearAlgebra.jl

BigFloatLinearAlgebra provides dense real CPU linear algebra for `BigFloat`
and IEEE 754 binary128 (`Float128` from Quadmath.jl). Both types support GEMM,
GEMV, LU, QR, Cholesky, SVD, triangular solves, symmetric rank updates, and
restarted GMRES, symmetric eigensystems, and conjugate gradient.

## Installation

Install the package from its GitHub repository in a Julia project.

```julia
using Pkg
Pkg.add(url="https://github.com/xuanzhaogao/BigFloatLinearAlgebra.jl")
```

## Multiply and solve

The multiplication routines have allocating and in-place forms. The
factorization routines live under the package namespace, and the resulting
factorizations work with Julia's `\` and `ldiv!` interfaces.

```jldoctest
julia> using BigFloatLinearAlgebra, LinearAlgebra

julia> A = BigFloat[4 1; 1 3]; b = BigFloat[9, 5];

julia> gemv(A, BigFloat[2, 1]; precision=384) == b
true

julia> F = BigFloatLinearAlgebra.lu(A; precision=384);

julia> F \ b ≈ BigFloat[2, 1]
true

julia> precision(F)
384
```

Use [`gemm!`](@ref) and [`gemv!`](@ref) when you already have an output
array. Use a [`GemmWorkspace`](@ref) to retain scratch storage across repeated
calls. Multiplication supports strided arrays and real transpose or adjoint
views. A zero `β` permits uninitialized output.

## Iterative solves

Use [`gmres`](@ref) to start from zero, or [`gmres!`](@ref) to supply an
initial guess. The solver returns the iterate, convergence flag, Arnoldi
iteration count, and recomputed residual norm.

```jldoctest
julia> using BigFloatLinearAlgebra

julia> A = BigFloat[4 1; -1 3]; b = BigFloat[9, 1];

julia> work = GMRESWorkspace(BigFloat, length(b); precision=384);

julia> result = gmres(A, b; precision=384, workspace=work, rtol=BigFloat("1e-100"));

julia> result.converged && result.x ≈ BigFloat[2, 1]
true
```
