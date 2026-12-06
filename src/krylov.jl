function _krylov_require_disjoint_output(x, A, b)
    _require_unique_output(x)
    if _krylov_matrix_mightalias(x, A) || Base.mightalias(x, b)
        throw(ArgumentError("output storage must be disjoint from the inputs"))
    end
    return nothing
end

function _krylov_matrix_mightalias(x, A)
    # Some LinearAlgebra wrappers only report their parent storage on newer Julia versions.
    Base.mightalias(x, A) && return true
    storage = parent(A)
    return storage !== A && _krylov_matrix_mightalias(x, storage)
end

function _krylov_matrix_mightalias(x, A::Union{LinearAlgebra.SymTridiagonal,LinearAlgebra.Bidiagonal})
    return Base.mightalias(x, A.dv) || Base.mightalias(x, A.ev)
end

function _krylov_matrix_mightalias(x, A::LinearAlgebra.Tridiagonal)
    return Base.mightalias(x, A.dl) || Base.mightalias(x, A.d) || Base.mightalias(x, A.du)
end

function _krylov_relative_threshold(b, rtol)
    norm_b = LinearAlgebra.norm(b)
    if isinf(norm_b)
        scale = maximum(abs, b)
        if isfinite(scale)
            # Apply the tolerance before rescaling a finite vector whose norm overflowed.
            return (rtol * scale) * sqrt(sum(value -> abs2(value / scale), b))
        end
    end
    return rtol * norm_b
end

function _krylov_matvec!(y, A, x, α, β, workspace, threaded)
    return LinearAlgebra.mul!(y, A, x, α, β)
end

function _krylov_matvec!(y, A::_DenseRealMatrix{T}, x::StridedVector{T}, α, β,
                       workspace, threaded) where {T<:HighPrecision}
    return gemv!(y, A, x, α, β; precision=workspace.precision, threaded,
                 workspace=workspace.multiplication)
end

function _krylov_matvec!(y, A::LinearAlgebra.Symmetric{T,<:_DenseRealMatrix{T}}, x, α, β,
                     workspace, threaded) where {T<:HighPrecision}
    isempty(y) && return y
    return _multiply_scalar!(y, A, x, α, β, workspace.precision, threaded,
                             workspace.multiplication, _multiply_rounding(T))
end

_krylov_copy!(dest, src, rounding) = copyto!(dest, src)
function _krylov_copy!(dest::AbstractVector{BigFloat}, src, rounding)
    @inbounds for i in eachindex(dest, src)
        _mpfr_copy!(dest[i], src[i], rounding)
    end
    return nothing
end

_krylov_save_iterate!(dest, src, bits, rounding) = copyto!(dest, src)
function _krylov_save_iterate!(dest::AbstractVector{BigFloat}, src, bits, rounding)
    @inbounds for i in eachindex(dest, src)
        # Solutions stay independent of the reusable mutable MPFR basis.
        value = BigFloat(; precision=bits)
        _mpfr_copy!(value, src[i], rounding)
        dest[i] = value
    end
    return nothing
end

_krylov_dot(x, y, rounding) = LinearAlgebra.dot(x, y)
function _krylov_dot(x::AbstractVector{BigFloat}, y, rounding)
    value = zero(BigFloat)
    @inbounds for i in eachindex(x, y)
        _mpfr_fma!(value, x[i], y[i], value, rounding)
    end
    return value
end

function _krylov_axpy!(y, α, x, rounding)
    @inbounds for i in eachindex(y, x)
        y[i] += α * x[i]
    end
    return nothing
end

function _krylov_axpy!(y::AbstractVector{BigFloat}, α, x, rounding)
    @inbounds for i in eachindex(y, x)
        _mpfr_fma!(y[i], α, x[i], y[i], rounding)
    end
    return nothing
end

function _krylov_normalize!(x, norm, rounding)
    @inbounds for i in eachindex(x)
        x[i] /= norm
    end
    return nothing
end

function _krylov_normalize!(x::AbstractVector{BigFloat}, norm, rounding)
    @inbounds for i in eachindex(x)
        value = x[i]
        _mpfr_divide!(value, value, norm, rounding)
    end
    return nothing
end
