# Symmetric problems

## Eigenvalues and eigenvectors

Use [`BigFloatLinearAlgebra.eigen`](@ref) for a real symmetric matrix when
you need eigenvectors. Use [`BigFloatLinearAlgebra.eigvals`](@ref) for the
eigenvalues alone. The default order is increasing. A `Symmetric(A, :U)`
or `Symmetric(A, :L)` wrapper selects the stored triangle.

```jldoctest
julia> using BigFloatLinearAlgebra, LinearAlgebra

julia> A = Symmetric(BigFloat[4 1; 1 3]);

julia> E = BigFloatLinearAlgebra.eigen(A; precision=384);

julia> E.values[1] < E.values[2] && precision(E.values[1]) == 384
true

julia> A * E.vectors ≈ E.vectors * Diagonal(E.values)
true
```

Use `eigen!` or `eigvals!` when the matrix storage can be overwritten.
A `SymTridiagonal` input can use its diagonals directly.

## Conjugate gradient

For a symmetric positive-definite system, [`cg`](@ref) uses short
recurrences and workspace proportional to the number of unknowns. Use
[`cg!`](@ref) to supply an initial guess. The routines check the true
residual before reporting convergence.

```jldoctest
julia> using BigFloatLinearAlgebra, LinearAlgebra

julia> A = Symmetric(BigFloat[4 1; 1 3]); b = BigFloat[9, 5];

julia> work = CGWorkspace(BigFloat, length(b); precision=384);

julia> result = cg(A, b; precision=384, workspace=work, rtol=BigFloat("1e-100"));

julia> result.converged && result.x ≈ BigFloat[2, 1]
true
```

For a general nonsymmetric system, use [`gmres`](@ref).
