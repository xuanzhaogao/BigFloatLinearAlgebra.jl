# The standard factorization holds the compact factors. The wrapper also carries
# the arithmetic context needed to solve with those factors later.
struct PrecisionFactorization{T,F<:LinearAlgebra.Factorization{T}} <: LinearAlgebra.Factorization{T}
    factorization::F
    precision::Int
    threaded::Bool
end

Base.parent(F::PrecisionFactorization) = getfield(F, :factorization)
Base.precision(F::PrecisionFactorization) = getfield(F, :precision)
Base.size(F::PrecisionFactorization) = size(parent(F))
Base.size(F::PrecisionFactorization, d::Integer) = size(parent(F), d)
Base.iterate(F::PrecisionFactorization, state...) = iterate(parent(F), state...)
Base.iterate(F::PrecisionFactorization{T,<:LinearAlgebra.Cholesky}) where {T} = (F.L, Val(:U))
Base.iterate(F::PrecisionFactorization{T,<:LinearAlgebra.Cholesky}, ::Val{:U}) where {T} =
    (F.U, Val(:done))
Base.iterate(::PrecisionFactorization{T,<:LinearAlgebra.Cholesky}, ::Val{:done}) where {T} = nothing
Base.propertynames(F::PrecisionFactorization, private::Bool=false) =
    (propertynames(parent(F), private)..., :precision, :threaded)
function Base.getproperty(F::PrecisionFactorization, name::Symbol)
    if name === :precision || name === :threaded
        return getfield(F, name)
    end
    return _factor_property(parent(F), name)
end

_factor_property(F, name) = getproperty(F, name)

function _factor_property(F::LinearAlgebra.Cholesky, name)
    # Keep the unstored triangle untouched, including when it is uninitialized.
    if name === :L
        return F.uplo == 'L' ? LinearAlgebra.LowerTriangular(F.factors) :
                              transpose(LinearAlgebra.UpperTriangular(F.factors))
    elseif name === :U
        return F.uplo == 'U' ? LinearAlgebra.UpperTriangular(F.factors) :
                              transpose(LinearAlgebra.LowerTriangular(F.factors))
    end
    return getproperty(F, name)
end
LinearAlgebra.issuccess(F::PrecisionFactorization) = _factor_success(parent(F))
function LinearAlgebra.issuccess(F::PrecisionFactorization{T,<:LinearAlgebra.LU};
                                 allowsingular::Bool=false) where {T}
    info = parent(F).info
    return allowsingular ? info >= 0 : iszero(info)
end
_factor_success(F::LinearAlgebra.Cholesky) = LinearAlgebra.issuccess(F)
_factor_success(::Union{LinearAlgebra.QR,LinearAlgebra.SVD}) = true

function Base.Matrix(F::PrecisionFactorization{T}) where {T}
    return _with_precision(T, precision(F)) do
        _factor_matrix(parent(F))
    end
end

_factor_matrix(F) = Matrix(F)
_factor_matrix(F::LinearAlgebra.Cholesky) = _factor_property(F, :L) * _factor_property(F, :U)
function _factor_matrix(F::LinearAlgebra.SVD)
    k = length(F.S)
    return (view(F.U, :, 1:k) * LinearAlgebra.Diagonal(F.S)) * view(F.Vt, 1:k, :)
end

function _factor_blocksize(blocksize::Integer)
    blocksize > 0 || throw(ArgumentError("blocksize must be positive"))
    return Int(blocksize)
end

function _check_factor_product_options(::Type{T}, bits, algorithm, workspace) where {T}
    algorithm in (:auto, :scalar, :simd) ||
        throw(ArgumentError("unknown GEMM algorithm $algorithm"))
    return _check_multiply_workspace(workspace, T, bits)
end

function _factor_copy(A::AbstractMatrix{T}) where {T}
    Base.require_one_based_indexing(A)
    return copyto!(Matrix{T}(undef, size(A)), A)
end

_factor_scalar(::Type{T}, x, ::Int) where {T} = convert(T, x)
_factor_scalar(::Type{BigFloat}, x, bits::Int) = BigFloat(x; precision=bits)
_factor_scalar(::Type{BigFloat}, x::BigFloat, bits::Int) =
    precision(x) == bits ? x : BigFloat(x; precision=bits)

_factor_round!(A, ::Int) = A
function _factor_round!(A::AbstractArray{BigFloat}, bits::Int)
    @inbounds for i in eachindex(A)
        A[i] = _factor_scalar(BigFloat, A[i], bits)
    end
    return A
end

_factor_rowview(B::AbstractVector, rows) = view(B, rows)
_factor_rowview(B::AbstractMatrix, rows) = view(B, rows, :)
_factor_view(A, rows, cols) = view(A, rows, cols)
_factor_view(A::LinearAlgebra.Transpose, rows, cols) =
    transpose(view(parent(A), cols, rows))
_factor_view(A::LinearAlgebra.Adjoint, rows, cols) =
    adjoint(view(parent(A), cols, rows))

const _UpperFactor = Union{LinearAlgebra.UpperTriangular,LinearAlgebra.UnitUpperTriangular}
const _UnitFactor = Union{LinearAlgebra.UnitLowerTriangular,LinearAlgebra.UnitUpperTriangular}

function _check_triangular_diagonal(A::LinearAlgebra.AbstractTriangular)
    A isa _UnitFactor && return
    @inbounds for i in axes(A, 1)
        iszero(A[i, i]) && throw(LinearAlgebra.SingularException(i))
    end
    return
end

function _trsm_column!(A, B, col)
    n = size(A, 1)
    upper = A isa _UpperFactor
    unit = A isa _UnitFactor
    @inbounds for j in (upper ? (n:-1:1) : (1:n))
        x = B[j, col]
        if !unit
            x = x / A[j, j]
            B[j, col] = x
        end
        rows = upper ? (1:(j - 1)) : ((j + 1):n)
        for i in rows
            B[i, col] -= A[i, j] * x
        end
    end
    return nothing
end

function _trsm_columns!(A, B::AbstractVecOrMat{Float128}, columns, bits, rounding)
    for j in columns
        _trsm_column!(A, B, j)
    end
    return B
end

@inline function _mpfr_subtract!(result, x, y, rounding)
    ccall((:mpfr_sub, _MPFR.libmpfr), Cint,
          (Ref{BigFloat}, Ref{BigFloat}, Ref{BigFloat}, _MPFRRounding), result, x, y, rounding)
    return nothing
end

@inline function _mpfr_divide!(result, x, y, rounding)
    ccall((:mpfr_div, _MPFR.libmpfr), Cint,
          (Ref{BigFloat}, Ref{BigFloat}, Ref{BigFloat}, _MPFRRounding), result, x, y, rounding)
    return nothing
end

function _trsm_columns!(A, B::AbstractVecOrMat{BigFloat}, columns, bits, rounding)
    n = size(A, 1)
    upper = A isa _UpperFactor
    unit = A isa _UnitFactor
    term = BigFloat(; precision=bits)
    @inbounds for col in columns
        for i in (upper ? (n:-1:1) : (1:n))
            # Own the accumulator so a shared BigFloat in the RHS or factor
            # is never modified in place.
            value = BigFloat(; precision=bits)
            _mpfr_copy!(value, B[i, col], rounding)
            previous = upper ? (n:-1:(i + 1)) : (1:(i - 1))
            for j in previous
                _mpfr_multiply!(term, A[i, j], B[j, col], rounding)
                _mpfr_subtract!(value, value, term, rounding)
            end
            if !unit
                _mpfr_divide!(value, value, A[i, i], rounding)
            end
            B[i, col] = value
        end
    end
    return B
end

function _trsm_noalias!(A, B, threaded::Bool)
    ncols = size(B, 2)
    T = eltype(B)
    bits = precision(T)
    rounding = _multiply_rounding(T)
    if threaded && B isa _DenseRealMatrix && Threads.nthreads() > 1 &&
       ncols > 1 && size(A, 1) >= 16 && _multiply_threadsafe(T)
        workers = min(Threads.nthreads(), ncols)
        group_size = cld(ncols, workers)
        bounds = _multiply_exponent_bounds(T)
        Threads.@threads :dynamic for firstcol in 1:group_size:ncols
            lastcol = firstcol + min(group_size - 1, ncols - firstcol)
            _with_multiply_exponent_bounds(bounds) do
                _trsm_columns!(A, B, firstcol:lastcol, bits, rounding)
            end
        end
        return B
    end
    return _trsm_columns!(A, B, 1:ncols, bits, rounding)
end

"""
    trsm!(A::LinearAlgebra.AbstractTriangular, B, α=1; precision, threaded=true)

Overwrite a vector or matrix `B` with the solution of `A * X = α * B`.
The operands use the same high-precision element type and disjoint storage.
If `α` is zero, fill `B` with zeros without reading either operand.
"""
function trsm!(A::LinearAlgebra.AbstractTriangular{T}, B::StridedVecOrMat{T},
               α::Real=one(T); precision::Integer=Base.precision(T),
               threaded::Bool=true) where {T<:HighPrecision}
    Base.require_one_based_indexing(A, B)
    _require_unique_output(B)
    size(A, 1) == size(B, 1) ||
        throw(DimensionMismatch("triangular matrix and right-hand side have different row counts"))
    Base.mightalias(parent(A), B) &&
        throw(ArgumentError("right-hand side must not alias the triangular matrix"))
    bits = _working_precision(T, precision)
    return _with_precision(T, bits) do
        αT = _factor_scalar(T, α, bits)
        iszero(αT) && return fill!(B, zero(T))
        _check_triangular_diagonal(A)
        if !isone(αT)
            @inbounds for i in eachindex(B)
                B[i] = αT * B[i]
            end
        end
        _trsm_noalias!(A, B, threaded)
    end
end

function _syrk_diagonal!(C::AbstractMatrix{T}, A, α, β, rows, upper) where {T}
    product = !iszero(α) && size(A, 2) != 0
    add_existing = !iszero(β)
    @inbounds for j in rows
        active = upper ? (first(rows):j) : (j:last(rows))
        for i in active
            value = zero(T)
            if product
                for k in axes(A, 2)
                    value = muladd(A[i, k], A[j, k], value)
                end
                value *= α
            end
            C[i, j] = add_existing ? value + β * C[i, j] : value
        end
    end
    return nothing
end

function _syrk_diagonal!(C::AbstractMatrix{BigFloat}, A, α, β, rows, upper)
    bits = precision(BigFloat)
    rounding = _multiply_rounding(BigFloat)
    product = !iszero(α) && size(A, 2) != 0
    add_existing = !iszero(β)
    @inbounds for j in rows
        active = upper ? (first(rows):j) : (j:last(rows))
        for i in active
            value = BigFloat(; precision=bits)
            _mpfr_zero!(value)
            if product
                for k in axes(A, 2)
                    _mpfr_fma!(value, A[i, k], A[j, k], value, rounding)
                end
                if !isone(α)
                    _mpfr_multiply!(value, α, value, rounding)
                end
            end
            if add_existing
                _mpfr_fma!(value, β, C[i, j], value, rounding)
            end
            C[i, j] = value
        end
    end
    return nothing
end

function _syrk_noalias!(C, A, α, β, upper, blocksize, bits, threaded, algorithm, workspace)
    n = size(C, 1)
    for firstcol in 1:blocksize:n
        lastcol = firstcol + min(blocksize - 1, n - firstcol)
        cols = firstcol:lastcol
        _syrk_diagonal!(C, A, α, β, cols, upper)
        rows = upper ? (1:(firstcol - 1)) : ((lastcol + 1):n)
        if !isempty(rows)
            _gemm_noalias!(_factor_view(C, rows, cols), _factor_view(A, rows, :),
                           transpose(_factor_view(A, cols, :)),
                           α, β; precision=bits, threaded, algorithm, workspace)
        end
    end
    return C
end

"""
    syrk!(C, A, α=1, β=0; uplo=:L, precision, threaded=true,
          blocksize=32, algorithm=:auto, workspace=nothing)

Update the selected triangle of `C` with `α * A * transpose(A) + β * C`.
For a `LinearAlgebra.Symmetric` destination, use the triangle declared by its wrapper.
Overlapping storage between the operands is unsupported.
"""
function syrk!(C::_DenseRealMatrix{T}, A::_DenseRealMatrix{T}, α::Real=one(T),
               β::Real=zero(T); uplo::Symbol=:L, precision::Integer=Base.precision(T),
               threaded::Bool=true, blocksize::Integer=32, algorithm::Symbol=:auto,
               workspace=nothing) where {T<:HighPrecision}
    Base.require_one_based_indexing(C, A)
    _require_unique_output(C)
    n = LinearAlgebra.checksquare(C)
    n == size(A, 1) || throw(DimensionMismatch("A must have as many rows as C"))
    uplo in (:L, :U) || throw(ArgumentError("uplo must be :L or :U"))
    Base.mightalias(C, A) && throw(ArgumentError("syrk! destination must not alias its input"))
    bs = _factor_blocksize(blocksize)
    bits = _working_precision(T, precision)
    _check_factor_product_options(T, bits, algorithm, workspace)
    return _with_precision(T, bits) do
        αT = _factor_scalar(T, α, bits)
        βT = _factor_scalar(T, β, bits)
        _syrk_noalias!(C, A, αT, βT, uplo === :U, bs, bits, threaded, algorithm, workspace)
    end
end

function syrk!(C::LinearAlgebra.Symmetric{T,<:_DenseRealMatrix{T}}, A::_DenseRealMatrix{T},
               α::Real=one(T), β::Real=zero(T); kwargs...) where {T<:HighPrecision}
    syrk!(parent(C), A, α, β; kwargs..., uplo=C.uplo == 'U' ? :U : :L)
    return C
end

function _lu_panel!(A, ipiv, rows, m, n)
    info = 0
    @inbounds for k in rows
        p = k
        vmax = abs(A[k, k])
        for i in (k + 1):m
            value = abs(A[i, k])
            if value > vmax
                vmax = value
                p = i
            end
        end
        ipiv[k] = p
        if iszero(vmax)
            iszero(info) && (info = k)
            continue
        end
        if p != k
            for j in 1:n
                A[k, j], A[p, j] = A[p, j], A[k, j]
            end
        end
        pivot = A[k, k]
        for i in (k + 1):m
            A[i, k] /= pivot
        end
        for j in (k + 1):last(rows)
            pivotrow = A[k, j]
            for i in (k + 1):m
                A[i, j] -= A[i, k] * pivotrow
            end
        end
    end
    return info
end

"""
    lu(A; precision, threaded=true, blocksize=32, check=true, allowsingular=false)

Compute a blocked LU factorization with partial pivoting, preserving `A`.
With `check=true`, a zero pivot throws unless `allowsingular=true`.
"""
lu(A::AbstractMatrix{T}; kwargs...) where {T<:HighPrecision} = lu!(_factor_copy(A); kwargs...)

"""
    lu!(A; kwargs...)

Compute the partial-pivoted LU factorization in the storage of `A`.
"""
function lu!(A::StridedMatrix{T}; precision::Integer=Base.precision(T), threaded::Bool=true,
             blocksize::Integer=32, check::Bool=true, allowsingular::Bool=false,
             algorithm::Symbol=:auto, workspace=nothing) where {T<:HighPrecision}
    _require_unique_output(A)
    bs = _factor_blocksize(blocksize)
    bits = _working_precision(T, precision)
    _check_factor_product_options(T, bits, algorithm, workspace)
    m, n = size(A)
    d = min(m, n)
    BlasInt = LinearAlgebra.BLAS.BlasInt
    ipiv = Vector{BlasInt}(undef, d)
    return _with_precision(T, bits) do
        check && !all(isfinite, A) && throw(ArgumentError("matrix must contain only finite values"))
        _factor_round!(A, bits)
        info = 0
        for firstcol in 1:bs:d
            lastcol = firstcol + min(bs - 1, d - firstcol)
            panel = firstcol:lastcol
            panelinfo = _lu_panel!(A, ipiv, panel, m, n)
            iszero(info) && (info = panelinfo)
            if lastcol < n
                trailing_cols = (lastcol + 1):n
                U = view(A, panel, trailing_cols)
                L11 = LinearAlgebra.UnitLowerTriangular(view(A, panel, panel))
                _trsm_noalias!(L11, U, threaded)
                if lastcol < m
                    trailing_rows = (lastcol + 1):m
                    L21 = view(A, trailing_rows, panel)
                    _gemm_noalias!(view(A, trailing_rows, trailing_cols), L21, U,
                                   -one(T), one(T); precision=bits, threaded, algorithm, workspace)
                end
            end
        end
        check && !allowsingular && !iszero(info) && throw(LinearAlgebra.SingularException(info))
        PrecisionFactorization(LinearAlgebra.LU(A, ipiv, BlasInt(info)), bits, threaded)
    end
end

function _cholesky_panel!(A, cols)
    @inbounds for j in cols
        diagonal = A[j, j]
        isfinite(diagonal) && diagonal > 0 || return j
        pivot = sqrt(diagonal)
        A[j, j] = pivot
        for i in (j + 1):last(cols)
            A[i, j] /= pivot
        end
        for k in (j + 1):last(cols)
            factor = A[k, j]
            for i in k:last(cols)
                A[i, k] -= A[i, j] * factor
            end
        end
    end
    return 0
end

"""
    cholesky(A; precision, threaded=true, blocksize=32, check=true)

Compute a blocked Cholesky factorization without modifying `A`.
A `Symmetric` input specifies which triangle stores the matrix.
"""
cholesky(A::AbstractMatrix{T}; kwargs...) where {T<:HighPrecision} =
    cholesky!(_factor_copy(A); kwargs...)
function cholesky(A::LinearAlgebra.Symmetric{T}; kwargs...) where {T<:HighPrecision}
    raw = Matrix{T}(undef, size(A))
    upper = A.uplo == 'U'
    @inbounds for j in axes(A, 2), i in (upper ? (1:j) : (j:size(A, 1)))
        raw[i, j] = A[i, j]
    end
    return cholesky!(LinearAlgebra.Symmetric(raw, upper ? :U : :L); kwargs...)
end

"""
    cholesky!(A; kwargs...)

Compute a blocked Cholesky factorization in the storage of the selected triangle.
For a plain matrix, require symmetry and use the upper triangle.
"""
function cholesky!(A::StridedMatrix{T}; check::Bool=true,
                   precision::Integer=Base.precision(T), threaded::Bool=true,
                   kwargs...) where {T<:HighPrecision}
    _require_unique_output(A)
    LinearAlgebra.checksquare(A)
    if !LinearAlgebra.issymmetric(A)
        check && throw(LinearAlgebra.PosDefException(-1))
        bits = _working_precision(T, precision)
        return PrecisionFactorization(LinearAlgebra.Cholesky(A, 'U', -1), bits, threaded)
    end
    return cholesky!(LinearAlgebra.Symmetric(A, :U); check, precision, threaded, kwargs...)
end

function cholesky!(A::LinearAlgebra.Symmetric{T,<:StridedMatrix{T}};
                   precision::Integer=Base.precision(T), threaded::Bool=true,
                   blocksize::Integer=32, check::Bool=true,
                   algorithm::Symbol=:auto, workspace=nothing) where {T<:HighPrecision}
    bs = _factor_blocksize(blocksize)
    bits = _working_precision(T, precision)
    _check_factor_product_options(T, bits, algorithm, workspace)
    raw = parent(A)
    _require_unique_output(raw)
    n = size(raw, 1)
    upper = A.uplo == 'U'
    lower_layout = upper ? transpose(raw) : raw
    return _with_precision(T, bits) do
        if T === BigFloat
            @inbounds for j in 1:n, i in j:n
                lower_layout[i, j] = _factor_scalar(T, lower_layout[i, j], bits)
            end
        end
        info = 0
        for firstcol in 1:bs:n
            lastcol = firstcol + min(bs - 1, n - firstcol)
            panel = firstcol:lastcol
            info = _cholesky_panel!(lower_layout, panel)
            iszero(info) || break
            if lastcol < n
                trailing = (lastcol + 1):n
                X = upper ? transpose(view(raw, panel, trailing)) : view(raw, trailing, panel)
                lower = LinearAlgebra.LowerTriangular(_factor_view(lower_layout, panel, panel))
                _trsm_noalias!(lower, transpose(X), threaded)
                _syrk_noalias!(view(raw, trailing, trailing), X, -one(T), one(T),
                               upper, bs, bits, threaded, algorithm, workspace)
            end
        end
        check && !iszero(info) && throw(LinearAlgebra.PosDefException(info))
        PrecisionFactorization(LinearAlgebra.Cholesky(raw, A.uplo, info), bits, threaded)
    end
end

function _qr_reflector!(x::AbstractVector{T}) where {T}
    normx = LinearAlgebra.norm(x)
    iszero(normx) && return zero(T)
    @inbounds begin
        x1 = x[1]
        ν = copysign(normx, x1)
        denominator = x1 + ν
        x[1] = -ν
        if isinf(denominator) && isfinite(ν)
            # Divide in two stages when the norm fits but x1 + ν overflows.
            τ = one(T) + x1 / ν
            for i in 2:length(x)
                x[i] = (x[i] / ν) / τ
            end
            return τ
        end
        for i in 2:length(x)
            x[i] /= denominator
        end
        return denominator / ν
    end
end

function _qr_panel!(A, τ, panel)
    m = size(A, 1)
    for j in first(panel):min(last(panel), m - 1)
        x = view(A, j:m, j)
        τ[j] = _qr_reflector!(x)
        LinearAlgebra.reflectorApply!(x, τ[j], view(A, j:m, (j + 1):last(panel)))
    end
    return nothing
end

# A panel's reflector product is I - V * T * V'. Build T one column at a
# time, multiplying the new column by the previous triangular block.
function _form_qr_block!(V::AbstractMatrix{S}, T, panel, A, τ) where {S}
    m, b = size(V)
    zeroS = zero(S)
    @inbounds for j in 1:b
        col = first(panel) + j - 1
        V[1:(j - 1), j] .= zeroS
        V[j, j] = one(S)
        for i in (j + 1):m
            V[i, j] = A[first(panel) + i - 1, col]
        end
        τj = τ[col]
        T[j, j] = τj
        if iszero(τj)
            T[1:(j - 1), j] .= zeroS
            continue
        end
        for i in 1:(j - 1)
            product = V[j, i]
            for k in (j + 1):m
                product = muladd(V[k, i], V[k, j], product)
            end
            T[i, j] = -τj * product
        end
        for i in 1:(j - 1)
            value = T[i, i] * T[i, j]
            for k in (i + 1):(j - 1)
                value = muladd(T[i, k], T[k, j], value)
            end
            T[i, j] = value
        end
    end
    return nothing
end

function _transpose_qr_block_mul!(T, W)
    @inbounds for j in axes(W, 2)
        for i in size(W, 1):-1:1
            value = T[i, i] * W[i, j]
            for k in 1:(i - 1)
                value = muladd(T[k, i], W[k, j], value)
            end
            W[i, j] = value
        end
    end
    return W
end

"""
    qr(A; precision, threaded=true, blocksize=32, algorithm=:auto, workspace=nothing)

Compute a compact Householder QR factorization without modifying `A`.
"""
qr(A::AbstractMatrix{T}; kwargs...) where {T<:HighPrecision} = qr!(_factor_copy(A); kwargs...)

"""
    qr!(A; kwargs...)

Compute a compact Householder QR factorization in `A`. Applying a panel of
reflectors to the trailing matrix uses the selected GEMM backend.
"""
function qr!(A::StridedMatrix{T}; precision::Integer=Base.precision(T),
             threaded::Bool=true, blocksize::Integer=32, algorithm::Symbol=:auto,
             workspace=nothing) where {T<:HighPrecision}
    _require_unique_output(A)
    bs = _factor_blocksize(blocksize)
    bits = _working_precision(T, precision)
    _check_factor_product_options(T, bits, algorithm, workspace)
    return _with_precision(T, bits) do
        _factor_round!(A, bits)
        m, n = size(A)
        d = min(m, n)
        τ = zeros(T, d)
        if iszero(d) || n <= bs
            _qr_panel!(A, τ, 1:n)
            return PrecisionFactorization(LinearAlgebra.QR(A, τ), bits, threaded)
        end
        width = min(bs, d)
        reflectors = Matrix{T}(undef, m, width)
        block = Matrix{T}(undef, width, width)
        work = Matrix{T}(undef, width, n - width)
        for firstcol in 1:bs:d
            lastcol = firstcol + min(bs - 1, d - firstcol)
            panel = firstcol:lastcol
            _qr_panel!(A, τ, panel)
            if lastcol < n
                trailing = (lastcol + 1):n
                C = view(A, firstcol:m, trailing)
                V = view(reflectors, 1:size(C, 1), 1:length(panel))
                W = view(work, 1:length(panel), 1:length(trailing))
                _form_qr_block!(V, block, panel, A, τ)
                _gemm_noalias!(W, transpose(V), C, one(T), zero(T);
                               precision=bits, threaded, algorithm, workspace)
                _transpose_qr_block_mul!(block, W)
                _gemm_noalias!(C, V, W, -one(T), one(T);
                               precision=bits, threaded, algorithm, workspace)
            end
        end
        PrecisionFactorization(LinearAlgebra.QR(A, τ), bits, threaded)
    end
end

"""
    svd(A; precision, full=false, threaded=true)

Compute a singular value decomposition using generic bidiagonalization, preserving `A`.
Set `full=true` to compute full matrices of singular vectors.
"""
svd(A::AbstractMatrix{T}; kwargs...) where {T<:HighPrecision} = svd!(_factor_copy(A); kwargs...)

"""
    svd!(A; precision, full=false, threaded=true)

Compute a singular value decomposition, using `A` as working storage.
"""
function svd!(A::StridedMatrix{T}; precision::Integer=Base.precision(T), full::Bool=false,
              threaded::Bool=true) where {T<:HighPrecision}
    _require_unique_output(A)
    bits = _working_precision(T, precision)
    return _with_precision(T, bits) do
        all(isfinite, A) || throw(ArgumentError("matrix must contain only finite values"))
        _factor_round!(A, bits)
        m, n = size(A)
        F = if isempty(A)
            I = LinearAlgebra.I
            LinearAlgebra.SVD(Matrix{T}(I, m, full ? m : 0), T[],
                              Matrix{T}(I, full ? n : 0, n))
        else
            LinearAlgebra.svd!(A; full)
        end
        PrecisionFactorization(F, bits, threaded)
    end
end

"""
    svdvals(A; precision)

Return the singular values of `A` in descending order without forming singular vectors.
"""
function svdvals(A::AbstractMatrix{T}; precision::Integer=Base.precision(T)) where {T<:HighPrecision}
    bits = _working_precision(T, precision)
    all(isfinite, A) || throw(ArgumentError("matrix must contain only finite values"))
    isempty(A) && return T[]
    return _with_precision(T, bits) do
        B = _factor_round!(_factor_copy(A), bits)
        LinearAlgebra.svdvals!(B)
    end
end

_factor_storage(F::LinearAlgebra.Factorization) = (F.factors,)
_factor_storage(F::LinearAlgebra.SVD) = (F.U, F.S, F.Vt)

function _require_disjoint_rhs(F, B)
    any(A -> Base.mightalias(A, B), _factor_storage(F)) &&
        throw(ArgumentError("right-hand side must not alias factorization storage"))
    return nothing
end

function _check_solve(F::LinearAlgebra.LU)
    LinearAlgebra.checksquare(F)
    iszero(F.info) || throw(LinearAlgebra.SingularException(F.info))
    return nothing
end
function _check_solve(F::LinearAlgebra.Cholesky)
    iszero(F.info) || throw(LinearAlgebra.PosDefException(F.info))
    return nothing
end
_check_solve(::Union{LinearAlgebra.QR,LinearAlgebra.SVD}) = nothing

function _solve_noalias!(F::LinearAlgebra.LU, B, bits, threaded)
    @inbounds for j in axes(B, 2), i in eachindex(F.ipiv)
        p = F.ipiv[i]
        B[i, j], B[p, j] = B[p, j], B[i, j]
    end
    _trsm_noalias!(LinearAlgebra.UnitLowerTriangular(F.factors), B, threaded)
    return _trsm_noalias!(LinearAlgebra.UpperTriangular(F.factors), B, threaded)
end

function _solve_noalias!(F::LinearAlgebra.Cholesky, B, bits, threaded)
    L = _factor_property(F, :L)
    _trsm_noalias!(L, B, threaded)
    return _trsm_noalias!(transpose(L), B, threaded)
end

function _solve_noalias!(F::LinearAlgebra.QR, B, bits, threaded)
    m, n = size(F)
    if m < n
        return LinearAlgebra.ldiv!(F, B)
    end
    R = LinearAlgebra.UpperTriangular(view(F.factors, 1:n, :))
    _check_triangular_diagonal(R)
    LinearAlgebra.lmul!(adjoint(F.Q), B)
    _trsm_noalias!(R, _factor_rowview(B, 1:n), threaded)
    return B
end

function _solve_noalias!(F::LinearAlgebra.SVD{T}, B, bits, threaded) where {T}
    m, n = size(F)
    tol = isempty(F.S) ? zero(T) : min(m, n) * eps(T) * first(F.S)
    k = count(>(tol), F.S)
    rhs = _factor_rowview(B, 1:m)
    out = _factor_rowview(B, 1:n)
    if iszero(k)
        fill!(out, zero(T))
        return B
    end
    tmp = Matrix{T}(undef, k, size(B, 2))
    _gemm_noalias!(tmp, transpose(view(F.U, :, 1:k)), _rhs_matrix(rhs),
                   one(T), zero(T); precision=bits, threaded)
    @inbounds for j in axes(tmp, 2), i in axes(tmp, 1)
        tmp[i, j] /= F.S[i]
    end
    _gemm_noalias!(_rhs_matrix(out), transpose(view(F.Vt, 1:k, :)), tmp,
                   one(T), zero(T); precision=bits, threaded)
    return B
end

_rhs_matrix(B::AbstractVector) = reshape(B, length(B), 1)
_rhs_matrix(B::AbstractMatrix) = B

function Base.:\(F::PrecisionFactorization{T}, B::AbstractVecOrMat{<:Real}) where {T}
    m, n = size(F)
    Base.require_one_based_indexing(B)
    size(B, 1) == m || throw(DimensionMismatch("right-hand side must have $m rows"))
    inner = parent(F)
    _check_solve(inner)
    bits = precision(F)
    dims = B isa AbstractVector ? (max(m, n),) : (max(m, n), size(B, 2))
    work = Array{T}(undef, dims)
    return _with_precision(T, bits) do
        _copy_factor_rhs!(_factor_rowview(work, 1:m), B, bits)
        _solve_noalias!(inner, work, bits, F.threaded)
        m > n ? _factor_rowview(work, 1:n) : work
    end
end

function _copy_factor_rhs!(dest::AbstractArray{T}, src, bits) where {T}
    @inbounds for i in eachindex(dest, src)
        dest[i] = _factor_scalar(T, src[i], bits)
    end
    return dest
end

function LinearAlgebra.ldiv!(F::PrecisionFactorization{T}, B::StridedVecOrMat{T}) where {T}
    m, n = size(F)
    Base.require_one_based_indexing(B)
    _require_unique_output(B)
    size(B, 1) == max(m, n) ||
        throw(DimensionMismatch("in-place right-hand side must have $(max(m, n)) rows"))
    inner = parent(F)
    _check_solve(inner)
    _require_disjoint_rhs(inner, B)
    bits = precision(F)
    return _with_precision(T, bits) do
        _factor_round!(_factor_rowview(B, 1:m), bits)
        _solve_noalias!(inner, B, bits, F.threaded)
    end
end

function _ldiv_factor!(Y, F::PrecisionFactorization{T}, B) where {T}
    m, n = size(F)
    Base.require_one_based_indexing(Y, B)
    _require_unique_output(Y)
    size(Y, 1) == n && size(B, 1) == m && size(Y, 2) == size(B, 2) ||
        throw(DimensionMismatch("destination and right-hand side must match the factorization dimensions"))
    inner = parent(F)
    _check_solve(inner)
    _require_disjoint_rhs(inner, Y)
    if m > n
        return copyto!(Y, F \ B)
    end
    source = Y !== B && Base.mightalias(Y, B) ? copy(B) : B
    bits = precision(F)
    return _with_precision(T, bits) do
        _copy_factor_rhs!(_factor_rowview(Y, 1:m), source, bits)
        _solve_noalias!(inner, Y, bits, F.threaded)
    end
end

LinearAlgebra.ldiv!(Y::StridedVector{T}, F::PrecisionFactorization{T},
                    B::AbstractVector{<:Real}) where {T} = _ldiv_factor!(Y, F, B)
LinearAlgebra.ldiv!(Y::StridedMatrix{T}, F::PrecisionFactorization{T},
                    B::AbstractMatrix{<:Real}) where {T} = _ldiv_factor!(Y, F, B)
