```@meta
CurrentModule = BigFloatLinearAlgebra
```

# API reference

## Multiplication

```@docs
GemmWorkspace
gemm
gemm!
gemv
gemv!
syrk!
```

## Factorizations and direct solves

Use the `BigFloatLinearAlgebra` namespace for the factorization routines.
A factorization exposes its factors through the corresponding Julia
property names, such as `F.L`, `F.U`, or `F.Q`. Use `F \ b` to allocate
a solution or `LinearAlgebra.ldiv!` to solve into existing storage.

```@docs
BigFloatLinearAlgebra.lu
BigFloatLinearAlgebra.lu!
BigFloatLinearAlgebra.qr
BigFloatLinearAlgebra.qr!
BigFloatLinearAlgebra.cholesky
BigFloatLinearAlgebra.cholesky!
BigFloatLinearAlgebra.svd
BigFloatLinearAlgebra.svd!
BigFloatLinearAlgebra.svdvals
trsm!
```

## Symmetric eigensystems

```@docs
BigFloatLinearAlgebra.eigen
BigFloatLinearAlgebra.eigen!
BigFloatLinearAlgebra.eigvals
BigFloatLinearAlgebra.eigvals!
```

## Iterative solves

```@docs
GMRESWorkspace
gmres
gmres!
CGWorkspace
cg
cg!
```
