# BigFloatLinearAlgebra.jl

Dense real CPU linear algebra for Julia `BigFloat` and IEEE 754 binary128
(`Float128` from Quadmath.jl).

## Use

From this directory, run `julia --project -e 'using Pkg; Pkg.instantiate()'`.
In a Julia session for that project:

```julia
using BigFloatLinearAlgebra
using LinearAlgebra
const HP = BigFloatLinearAlgebra

A = BigFloat[4 1; 1 3]
b = BigFloat[1, 2]
C = similar(A)
work = GemmWorkspace(BigFloat; precision=384)

gemm!(C, A, A; precision=384, workspace=work)  # C ← A*A
y = gemv(A, b; precision=384)                # y ← A*b

F = HP.lu(A; precision=384)
x = F \ b
X = hcat(b, 2b)
ldiv!(F, X)                                 # solve for both columns

S = HP.cholesky(Symmetric(A); precision=384)
Q = HP.qr(A; precision=384)
singular_values = HP.svdvals(A; precision=384)
decomposition = HP.svd(A; precision=384)

K = GMRESWorkspace(BigFloat, length(b); restart=2, precision=384)
result = gmres(A, b; restart=2, precision=384, workspace=K,
               rtol=BigFloat("1e-100"))
result.converged && result.x ≈ x

E = HP.eigen(Symmetric(A); precision=384)
cg_result = cg(Symmetric(A), b; precision=384)
```

`gemm!(C, A, B, α, β)` and `gemv!(y, A, x, α, β)` compute
`α*A*B + β*C` and `α*A*x + β*y`, respectively. A zero `β` allows
uninitialized output. Their allocating counterparts are `gemm` and `gemv`.
Use one-based strided arrays and transpose or adjoint views with a uniform
element type. Multiplication destinations need storage disjoint from the
operands and distinct storage for each output element.

`trsm!(T, B)` replaces a vector or matrix of right-hand sides with the
solution of a triangular system. `syrk!(Symmetric(C, :L), A, α, β)`
updates the selected triangle with `α*A*A' + β*C`. LU uses partial
pivoting. LU, Cholesky and Householder QR use blocked GEMM updates. QR
can solve full-column-rank overdetermined systems. The SVD and singular
value routines use GenericLinearAlgebra.jl.

Use `HP.eigen` or `HP.eigvals` for real symmetric eigensystems. Use `cg`
or `cg!` for symmetric positive-definite systems. A `CGWorkspace` retains
the linear-size buffers for repeated solves.

`gmres` starts from zero, and `gmres!` uses its destination as the initial
guess. Both return the iterate, convergence flag, iteration count, and true
residual norm. The solver uses restarted Arnoldi with reorthogonalization;
specify `rtol` to target a particular accuracy. The default relative tolerance
is the square root of machine epsilon at the working precision.

## Precision and performance

- `Float128` has 113 significand bits. `BigFloat` uses the `precision`
  keyword in bits, with `precision(BigFloat)` as the default. Factorization
  solves use the precision recorded when the factors were computed. Create
  input values at the desired accuracy before calling the routines.
- With Julia 1.10 and 1.11, use the `precision` keyword for overlapping calls.
  Direct changes to Julia's process-wide `BigFloat` precision should happen
  before starting threaded work.
- With `algorithm=:auto`, Float128 GEMM may use binary64 BLAS on exact
  integer significand slices. The binary128 result is reconstructed before
  applying `α` and `β`. Use `algorithm=:simd` to request this path or
  `algorithm=:scalar` to force the direct kernel. The slicing kernel
  supports finite operands, inner dimensions up to 262,144, and a bit span
  of up to 147 bits per row of `A` and column of `B`. Other products use
  the direct kernel. The two accumulation orders can give different
  rounding in the last bits.
- `threaded=false` disables the package's Julia tile workers. For SIMD
  GEMM, the BLAS backend controls its own threads through
  `BLAS.set_num_threads`. Launch Julia with `--threads` to enable package
  workers. One `GemmWorkspace` per concurrent call lets repeated BigFloat
  GEMMs and GEMVs reuse scratch at a fixed precision. The GMRES workspace
  keeps the Arnoldi basis and its GEMV scratch across solves.

Run the test suite and a bounded benchmark from the project directory:

```sh
julia --project --threads=4 -e 'using Pkg; Pkg.test()'
julia --project --threads=4 benchmark/multiply.jl 192 3 1
```

The benchmark takes a square order or `mxkxn` shape, repetitions, and
BLAS thread count. Append `gemm` or `gemv` to measure one operation. The
script reports time and allocation bytes for preallocated outputs against
Julia's generic multiplication.

## Build the manual

The Documenter manual includes the API reference and checks the examples
as part of the build. Run these commands from the package directory.

```sh
julia --project=docs -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
julia --project=docs docs/make.jl
```

Open `docs/build/index.html` locally or download the `julia-documentation`
artifact from a successful GitHub Actions run.
