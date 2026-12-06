# Precision and performance

## Working precision

`Float128` has 113 significand bits. `BigFloat` routines accept a
`precision` keyword in bits and default to `precision(BigFloat)`.
Working precision governs arithmetic in the routine. Construct inputs at the
accuracy you need, for example by parsing a decimal string directly as
`BigFloat`.

Factorization objects retain their working precision for subsequent solves,
including calls made from a different `BigFloat` precision context. With
Julia 1.10 and 1.11, use an explicit `precision` for overlapping calls
because the ambient setting is process-wide.

## SIMD and threading

[`gemm!`](@ref) selects a `Float128` backend with the `algorithm` keyword.

| Value | Behavior |
| --- | --- |
| `:auto` | Use the SIMD backend when the operands are eligible and the matrix dimensions justify its setup cost. |
| `:simd` | Request SIMD and fall back to the direct kernel for an ineligible product. |
| `:scalar` | Use the direct kernel. |

The SIMD backend splits values into exact integer significand slices and
uses binary64 BLAS to accumulate them. It rounds each dot product to
binary128 before applying `α` and `β`. It supports finite operands, inner
dimensions up to 262,144, and bit spans up to 147 bits per row of `A` and
column of `B`. Different accumulation orders can give different rounding in
the last bits.

Start Julia with `--threads=N` to enable Julia workers. The `threaded`
keyword controls these workers on direct GEMM, GEMV, and the routines built
on them. SIMD GEMM uses the BLAS backend's own thread setting, which you can
set with `LinearAlgebra.BLAS.set_num_threads`. LU, Cholesky, and QR use
blocked GEMM updates. SVD and singular value computation use the generic
bidiagonalization in GenericLinearAlgebra.jl.

Use a separate [`GemmWorkspace`](@ref) or [`GMRESWorkspace`](@ref) for each
concurrent call. A workspace stores typed scratch space and must match the
working precision. A GMRES workspace also fixes the system dimension and
the maximum restart length.

## Benchmarking

From a checkout of the package, build a warmed GEMM and GEMV comparison
against Julia's generic multiplication.

```sh
julia --project --threads=4 benchmark/multiply.jl 192 3 1
julia --project --threads=4 benchmark/multiply.jl 512x256x128 3 1 gemv
```

The first argument selects a square order or an `mxkxn` shape for an
`m×k` matrix times a `k×n` matrix. The next two arguments select measured
repetitions and BLAS threads. The optional final argument `gemm` or `gemv`
limits the measurement to that operation. The script reports elapsed time
and allocation bytes for each path with preallocated output.

Compare time, allocation, and final residual over a fixed iteration budget
for the two Krylov solvers on a 256-bit BigFloat symmetric positive-definite
system.

```sh
julia --project --threads=4 benchmark/krylov.jl
```
