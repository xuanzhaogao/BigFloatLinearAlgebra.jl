const _DenseRealMatrix{T} = Union{
    StridedMatrix{T},
    LinearAlgebra.Transpose{T,<:StridedMatrix{T}},
    LinearAlgebra.Adjoint{T,<:StridedMatrix{T}},
}

const _MPFR = Base.MPFR
const _MPFRRounding = _MPFR.MPFRRoundingMode
const _GEMM_ROWS = 32
const _GEMM_COLUMNS = 4

"""
    GemmWorkspace(T; precision=Base.precision(T))

Create reusable tile buffers for scalar `gemm!` and `gemv!` at the given
element type and working precision. Use a separate workspace for each
concurrent call.
"""
struct GemmWorkspace{T<:HighPrecision}
    precision::Int
    tiles::Vector{Vector{T}}

    function GemmWorkspace(::Type{T}; precision=Base.precision(T)) where {T<:HighPrecision}
        new{T}(_working_precision(T, precision), Vector{T}[])
    end
end

"""
    gemm!(C, A, B, α=one(T), β=zero(T); precision=Base.precision(T),
          threaded=true, algorithm=:auto, workspace=nothing)

Overwrite `C` with `α*A*B + β*C` for dense strided matrices of the same
element type `T` (`BigFloat` or `Float128`). Real transpose and adjoint
wrappers are supported. `C` must have storage disjoint from the inputs.
When `α` is zero, only the `β*C` term is computed. A zero `β` permits an
uninitialized destination.

`threaded` enables Julia workers for large scalar products. With `:auto`,
eligible `Float128` products may use the BLAS-backed SIMD kernel. `:simd`
requests that kernel when supported and `:scalar` always uses the scalar
kernel. The SIMD kernel uses BLAS's thread configuration. Supply a
`GemmWorkspace(T; precision)` to reuse scalar tile buffers across calls.
"""
function gemm!(C::_DenseRealMatrix{T}, A::_DenseRealMatrix{T}, B::_DenseRealMatrix{T},
               α::Real=one(T), β::Real=zero(T); kwargs...) where {T<:HighPrecision}
    _require_disjoint_output(C, A, B)
    return _gemm_noalias!(C, A, B, α, β; kwargs...)
end

"""
    gemm(A, B; α=one(T), kwargs...)

Allocate the product `α*A*B`. The remaining keywords are those of [`gemm!`](@ref).
"""
function gemm(A::_DenseRealMatrix{T}, B::_DenseRealMatrix{T};
              α::Real=one(T), kwargs...) where {T<:HighPrecision}
    C = Matrix{T}(undef, size(A, 1), size(B, 2))
    return _gemm_noalias!(C, A, B, α, zero(T); kwargs...)
end

function _gemm_noalias!(C::_DenseRealMatrix{T}, A::_DenseRealMatrix{T}, B::_DenseRealMatrix{T},
                        α::Real, β::Real; precision=Base.precision(T), threaded::Bool=true,
                        algorithm::Symbol=:auto, workspace=nothing) where {T<:HighPrecision}
    Base.require_one_based_indexing(C, A, B)
    size(A, 2) == size(B, 1) || throw(DimensionMismatch("inner matrix dimensions must agree"))
    size(C) == (size(A, 1), size(B, 2)) || throw(DimensionMismatch("destination has the wrong dimensions"))
    bits = _working_precision(T, precision)
    algorithm in (:auto, :scalar, :simd) || throw(ArgumentError("unknown GEMM algorithm $algorithm"))
    _check_multiply_workspace(workspace, T, bits)

    α = _multiply_coefficient(T, α, bits)
    β = _multiply_coefficient(T, β, bits)
    isempty(C) && return C
    rounding = _multiply_rounding(T)
    if iszero(α) || size(A, 2) == 0
        return _scale_multiply_output!(C, β, bits, rounding)
    end
    if T === Float128 && (algorithm === :simd || (algorithm === :auto && _simd_candidate(C, A)))
        _gemm_quad_simd!(C, A, B, α, β) && return C
    end
    return _multiply_scalar!(C, A, B, α, β, bits, threaded, workspace, rounding)
end

"""
    gemv!(y, A, x, α=one(T), β=zero(T); precision=Base.precision(T),
          threaded=true, workspace=nothing)

Overwrite the strided vector `y` with `α*A*x + β*y`. Operands must share the
same element type `T` (`BigFloat` or `Float128`). `A` can be a dense strided
matrix or its real transpose or adjoint. `y` must be disjoint from `A` and `x`.
When `α` is zero, only the `β*y` term is computed. A zero `β` permits an
uninitialized destination. Supply a `GemmWorkspace(T; precision)` to reuse
tile buffers across calls.
"""
function gemv!(y::StridedVector{T}, A::_DenseRealMatrix{T}, x::StridedVector{T},
               α::Real=one(T), β::Real=zero(T); precision=Base.precision(T),
               threaded::Bool=true, workspace=nothing) where {T<:HighPrecision}
    _require_disjoint_output(y, A, x)
    return _gemv_noalias!(y, A, x, α, β, precision, threaded, workspace)
end

"""
    gemv(A, x; α=one(T), kwargs...)

Allocate the product `α*A*x`. The remaining keywords are those of [`gemv!`](@ref).
"""
function gemv(A::_DenseRealMatrix{T}, x::StridedVector{T}; α::Real=one(T),
              precision=Base.precision(T), threaded::Bool=true, workspace=nothing) where {T<:HighPrecision}
    y = Vector{T}(undef, size(A, 1))
    return _gemv_noalias!(y, A, x, α, zero(T), precision, threaded, workspace)
end

function _gemv_noalias!(y, A, x, α, β, precision, threaded, workspace)
    Base.require_one_based_indexing(y, A, x)
    length(x) == size(A, 2) || throw(DimensionMismatch("vector length must match matrix columns"))
    length(y) == size(A, 1) || throw(DimensionMismatch("destination length must match matrix rows"))
    T = eltype(y)
    bits = _working_precision(T, precision)
    _check_multiply_workspace(workspace, T, bits)
    α = _multiply_coefficient(T, α, bits)
    β = _multiply_coefficient(T, β, bits)
    isempty(y) && return y
    rounding = _multiply_rounding(T)
    if iszero(α) || size(A, 2) == 0
        return _scale_multiply_output!(y, β, bits, rounding)
    end
    # Trailing singleton dimensions let the tile kernel index vectors as columns.
    return _multiply_scalar!(y, A, x, α, β, bits, threaded, workspace, rounding)
end

function _check_multiply_workspace(workspace, ::Type{T}, bits) where {T}
    if workspace !== nothing && !(workspace isa GemmWorkspace{T} && workspace.precision == bits)
        throw(ArgumentError("workspace element type and precision must match the product"))
    end
    return nothing
end

function _require_disjoint_output(C, A, B)
    _require_unique_output(C)
    if Base.mightalias(C, A) || Base.mightalias(C, B)
        throw(ArgumentError("output storage must be disjoint from the inputs"))
    end
end

function _require_unique_output(C)
    isempty(C) && return nothing
    for (extent, step) in zip(size(C), strides(C))
        extent > 1 && iszero(step) &&
            throw(ArgumentError("output elements must have distinct storage"))
    end
    return nothing
end

@inline function _simd_candidate(C, A)
    m, n, k = size(C, 1), size(C, 2), size(A, 2)
    return min(m, n, k) >= 16 && Float64(length(C)) * k >= 32_768
end

_multiply_coefficient(::Type{Float128}, x, bits) = Float128(x)
_multiply_coefficient(::Type{BigFloat}, x, bits) = BigFloat(x; precision=bits)
_multiply_coefficient(::Type{BigFloat}, x::BigFloat, bits) = x

_multiply_rounding(::Type{Float128}) = nothing
_multiply_rounding(::Type{BigFloat}) = _MPFR.rounding_raw(BigFloat)

function _scale_multiply_output!(C, β::Float128, bits, rounding)
    iszero(β) && return fill!(C, zero(Float128))
    isone(β) && return C
    @inbounds for i in eachindex(C)
        C[i] = β * C[i]
    end
    return C
end

function _scale_multiply_output!(C, β::BigFloat, bits, rounding)
    iszero(β) && return fill!(C, BigFloat(0; precision=bits))
    @inbounds for i in eachindex(C)
        value = BigFloat(; precision=bits)
        _mpfr_multiply!(value, β, C[i], rounding)
        C[i] = value
    end
    return C
end

function _multiply_scalar!(C, A, B, α::T, β::T, bits, threaded, workspace, rounding) where {T}
    m, n, k = size(C, 1), size(C, 2), size(A, 2)
    rowtiles = cld(m, _GEMM_ROWS)
    ntiles = rowtiles * cld(n, _GEMM_COLUMNS)
    workers = 1
    vector_product = C isa AbstractVector
    min_threaded_terms = vector_product ? 131_072 : 32_768
    if threaded && ntiles > 1 && Float64(length(C)) * k >= min_threaded_terms && _multiply_threadsafe(T)
        workers = min(Threads.nthreads(), ntiles)
    end
    # Unit α and zero β let the standard GEMV accumulate directly into C.
    if T === Float128 && vector_product && workers == 1 && isone(α) && iszero(β)
        return LinearAlgebra.mul!(C, A, B)
    end

    buffers = _tile_buffers(T, workspace, workers, min(m, _GEMM_ROWS) * min(n, _GEMM_COLUMNS), bits)
    if workers == 1
        _multiply_tiles!(C, A, B, α, β, bits, rounding, buffers[1], rowtiles, 1, ntiles)
    else
        per_worker, extra = divrem(ntiles, workers)
        exponent_bounds = _multiply_exponent_bounds(T)
        Threads.@threads :dynamic for worker in 1:workers
            before = (worker - 1) * per_worker + min(worker - 1, extra)
            last = worker * per_worker + min(worker, extra)
            _with_multiply_exponent_bounds(exponent_bounds) do
                _multiply_tiles!(C, A, B, α, β, bits, rounding, buffers[worker], rowtiles, before + 1, last)
            end
        end
    end
    return C
end

_multiply_threadsafe(::Type{Float128}) = true
_multiply_threadsafe(::Type{BigFloat}) = ccall((:mpfr_buildopt_tls_p, _MPFR.libmpfr), Cint, ()) != 0

_multiply_exponent_bounds(::Type{Float128}) = nothing
function _multiply_exponent_bounds(::Type{BigFloat})
    emin = ccall((:mpfr_get_emin, _MPFR.libmpfr), Clong, ())
    emax = ccall((:mpfr_get_emax, _MPFR.libmpfr), Clong, ())
    return emin, emax
end

function _set_multiply_exponent_bounds(bounds)
    emin, emax = bounds
    ccall((:mpfr_set_emin, _MPFR.libmpfr), Cint, (Clong,), emin)
    ccall((:mpfr_set_emax, _MPFR.libmpfr), Cint, (Clong,), emax)
    return nothing
end

_with_multiply_exponent_bounds(f, ::Nothing) = f()
function _with_multiply_exponent_bounds(f, bounds::Tuple{Clong,Clong})
    # MPFR's exponent range is native-thread local. The tile loop has no task yields.
    previous = _multiply_exponent_bounds(BigFloat)
    previous == bounds && return f()
    _set_multiply_exponent_bounds(bounds)
    try
        return f()
    finally
        _set_multiply_exponent_bounds(previous)
    end
end

function _tile_buffers(::Type{T}, workspace, workers, entries, bits) where {T}
    buffers = workspace === nothing ? Vector{T}[] : workspace.tiles
    while length(buffers) < workers
        push!(buffers, T[])
    end
    for worker in 1:workers
        _grow_tile!(buffers[worker], entries, bits)
    end
    return buffers
end

function _grow_tile!(tile::Vector{Float128}, entries, bits)
    length(tile) < entries && resize!(tile, entries)
    return nothing
end

function _grow_tile!(tile::Vector{BigFloat}, entries, bits)
    while length(tile) < entries
        push!(tile, BigFloat(; precision=bits))
    end
    return nothing
end

function _multiply_tiles!(C, A, B, α, β, bits, rounding, scratch, rowtiles, first, last)
    for tile in first:last
        column_tile, row_tile = divrem(tile - 1, rowtiles)
        row = row_tile * _GEMM_ROWS
        column = column_tile * _GEMM_COLUMNS
        m = min(size(C, 1) - row, _GEMM_ROWS)
        n = min(size(C, 2) - column, _GEMM_COLUMNS)
        _multiply_tile!(C, A, B, α, β, bits, rounding, scratch, row, column, m, n)
    end
    return nothing
end

function _multiply_tile!(C, A, B, α::Float128, β::Float128, bits, rounding,
                         scratch, row, column, m, n)
    k = size(A, 2)
    α_is_one, β_is_zero, β_is_one = isone(α), iszero(β), isone(β)
    @inbounds for j in 1:n
        offset = (j - 1) * m
        for i in 1:m
            scratch[offset + i] = zero(Float128)
        end
        for p in 1:k
            b = B[p, column + j]
            for i in 1:m
                scratch[offset + i] += A[row + i, p] * b
            end
        end
        for i in 1:m
            total = scratch[offset + i]
            value = α_is_one ? total : α * total
            if !β_is_zero
                old = C[row + i, column + j]
                value += β_is_one ? old : β * old
            end
            C[row + i, column + j] = value
        end
    end
    return nothing
end

function _multiply_tile!(C, A, B, α::BigFloat, β::BigFloat, bits, rounding,
                         scratch, row, column, m, n)
    k = size(A, 2)
    α_is_one, β_is_zero, β_is_one = isone(α), iszero(β), isone(β)
    @inbounds for j in 1:n
        offset = (j - 1) * m
        for i in 1:m
            _mpfr_zero!(scratch[offset + i])
        end
        for p in 1:k
            b = B[p, column + j]
            for i in 1:m
                total = scratch[offset + i]
                _mpfr_fma!(total, A[row + i, p], b, total, rounding)
            end
        end
        for i in 1:m
            total = scratch[offset + i]
            value = BigFloat(; precision=bits)
            if α_is_one
                _mpfr_copy!(value, total, rounding)
            else
                _mpfr_multiply!(value, α, total, rounding)
            end
            if !β_is_zero
                old = C[row + i, column + j]
                if β_is_one
                    _mpfr_add!(value, value, old, rounding)
                else
                    _mpfr_fma!(value, β, old, value, rounding)
                end
            end
            C[row + i, column + j] = value
        end
    end
    return nothing
end

@inline function _mpfr_zero!(result)
    ccall((:mpfr_set_zero, _MPFR.libmpfr), Cvoid, (Ref{BigFloat}, Cint), result, 1)
    return nothing
end

@inline function _mpfr_copy!(result, x, rounding)
    ccall((:mpfr_set, _MPFR.libmpfr), Cint, (Ref{BigFloat}, Ref{BigFloat}, _MPFRRounding), result, x, rounding)
    return nothing
end

@inline function _mpfr_multiply!(result, x, y, rounding)
    ccall((:mpfr_mul, _MPFR.libmpfr), Cint,
          (Ref{BigFloat}, Ref{BigFloat}, Ref{BigFloat}, _MPFRRounding), result, x, y, rounding)
    return nothing
end

@inline function _mpfr_add!(result, x, y, rounding)
    ccall((:mpfr_add, _MPFR.libmpfr), Cint,
          (Ref{BigFloat}, Ref{BigFloat}, Ref{BigFloat}, _MPFRRounding), result, x, y, rounding)
    return nothing
end

@inline function _mpfr_fma!(result, x, y, z, rounding)
    ccall((:mpfr_fma, _MPFR.libmpfr), Cint,
          (Ref{BigFloat}, Ref{BigFloat}, Ref{BigFloat}, Ref{BigFloat}, _MPFRRounding), result, x, y, z, rounding)
    return nothing
end
