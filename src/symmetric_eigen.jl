"""
    eigen(A; precision=Base.precision(eltype(A)), sortby=identity)

Compute the eigenvalues and eigenvectors of a real high-precision symmetric
matrix without changing its storage. The result is a `LinearAlgebra.Eigen`.
A `Symmetric` wrapper specifies the stored triangle. A `SymTridiagonal`
uses its diagonals directly. Eigenvalues are sorted in ascending order by
default. With `sortby=nothing`, the eigenvalues are left in solver order.
"""
eigen(A::AbstractMatrix{T}; kwargs...) where {T<:HighPrecision} =
    _symmetric_eigen_copy(A, Val(true); kwargs...)

"""
    eigvals(A; precision=Base.precision(eltype(A)), sortby=identity)

Compute the eigenvalues of a real high-precision symmetric matrix without
changing it or computing its eigenvectors.
"""
eigvals(A::AbstractMatrix{T}; kwargs...) where {T<:HighPrecision} =
    _symmetric_eigen_copy(A, Val(false); kwargs...)

"""
    eigen!(A; precision=Base.precision(eltype(A)), sortby=identity)

Compute the eigendecomposition using the storage of `A` as workspace. For a
`Symmetric` wrapper backed by a strided matrix, only the selected triangle is
read or overwritten. A plain strided matrix must be symmetric.
"""
eigen!(A::_DenseRealMatrix{T}; kwargs...) where {T<:HighPrecision} =
    _symmetric_eigen_dense!(A, Val(true); kwargs...)
eigen!(A::LinearAlgebra.Symmetric{T,<:_DenseRealMatrix{T}}; kwargs...) where {T<:HighPrecision} =
    _symmetric_eigen_dense!(A, Val(true); kwargs...)
eigen!(A::LinearAlgebra.SymTridiagonal{T,<:StridedVector{T}}; kwargs...) where {T<:HighPrecision} =
    _symmetric_eigen_direct!(A, Val(true); kwargs...)

"""
    eigvals!(A; precision=Base.precision(eltype(A)), sortby=identity)

Compute only eigenvalues using the storage of `A` as workspace.
"""
eigvals!(A::_DenseRealMatrix{T}; kwargs...) where {T<:HighPrecision} =
    _symmetric_eigen_dense!(A, Val(false); kwargs...)
eigvals!(A::LinearAlgebra.Symmetric{T,<:_DenseRealMatrix{T}}; kwargs...) where {T<:HighPrecision} =
    _symmetric_eigen_dense!(A, Val(false); kwargs...)
eigvals!(A::LinearAlgebra.SymTridiagonal{T,<:StridedVector{T}}; kwargs...) where {T<:HighPrecision} =
    _symmetric_eigen_direct!(A, Val(false); kwargs...)

function _check_symmetric_eigen_input(A)
    Base.require_one_based_indexing(A)
    n = LinearAlgebra.checksquare(A)
    LinearAlgebra.issymmetric(A) || throw(ArgumentError("matrix must be symmetric"))
    return n
end

_symmetric_eigen_lower(A::LinearAlgebra.Symmetric) =
    A.uplo == 'L' ? parent(A) : transpose(parent(A))

function _symmetric_eigen_copy(A::AbstractMatrix{T}, vectors; kwargs...) where {T}
    n = _check_symmetric_eigen_input(A)
    data = Matrix{T}(undef, n, n)
    source = A isa LinearAlgebra.Symmetric ? _symmetric_eigen_lower(A) : A
    @inbounds for j in 1:n, i in j:n
        data[i, j] = source[i, j]
    end
    return _symmetric_eigen_dense!(LinearAlgebra.Symmetric(data, :L), vectors; kwargs...)
end

function _symmetric_eigen_copy(A::LinearAlgebra.SymTridiagonal, vectors; kwargs...)
    Base.require_one_based_indexing(A.dv, A.ev)
    active_offdiagonal = view(A.ev, 1:max(length(A.dv) - 1, 0))
    copied = LinearAlgebra.SymTridiagonal(collect(A.dv), collect(active_offdiagonal))
    return _symmetric_eigen_direct!(copied, vectors; kwargs...)
end

function _symmetric_eigen_dense!(A::_DenseRealMatrix, vectors; kwargs...)
    _check_symmetric_eigen_input(A)
    return _symmetric_eigen_dense!(LinearAlgebra.Symmetric(A, :L), vectors; kwargs...)
end

function _symmetric_eigen_dense!(A::LinearAlgebra.Symmetric{T}, vectors;
                                 precision::Integer=Base.precision(T),
                                 sortby=identity) where {T}
    _require_unique_output(parent(A))
    data = _symmetric_eigen_lower(A)
    n = size(data, 1)
    bits = _working_precision(T, precision)
    return _with_precision(T, bits) do
        largest = zero(T)
        tridiagonal = true
        @inbounds for j in 1:n, i in j:n
            value = data[i, j]
            isfinite(value) || throw(ArgumentError("stored matrix entries must be finite"))
            largest = max(largest, abs(value))
            tridiagonal &= i <= j + 1 || iszero(value)
        end

        Z = _symmetric_eigen_vectors(T, n, vectors)
        shift = 0
        if !tridiagonal
            shift = _symmetric_eigen_scale(largest)
            τ = _symmetric_eigen_reduce!(data, shift, bits)
            _symmetric_eigen_backtransform!(Z, data, τ, bits, vectors)
        end
        S = _symmetric_eigen_diagonals(data, bits)
        _symmetric_eigen_tridiagonal!(S, Z)
        iszero(shift) || _symmetric_eigen_unscale!(S.dv, shift)
        return _symmetric_eigen_result(S.dv, Z, sortby, vectors)
    end
end

function _symmetric_eigen_direct!(A::LinearAlgebra.SymTridiagonal{T}, vectors;
                                  precision::Integer=Base.precision(T),
                                  sortby=identity) where {T}
    d, e = A.dv, view(A.ev, 1:max(length(A.dv) - 1, 0))
    Base.require_one_based_indexing(d, e)
    _require_unique_output(d)
    _require_unique_output(e)
    !isempty(e) && Base.mightalias(d, e) &&
        throw(ArgumentError("tridiagonal diagonal storage must be disjoint"))
    bits = _working_precision(T, precision)
    return _with_precision(T, bits) do
        all(isfinite, d) && all(isfinite, e) ||
            throw(ArgumentError("stored matrix entries must be finite"))
        _factor_round!(d, bits)
        _factor_round!(e, bits)
        Z = _symmetric_eigen_vectors(T, length(d), vectors)
        _symmetric_eigen_tridiagonal!(A, Z)
        return _symmetric_eigen_result(d, Z, sortby, vectors)
    end
end

# Leave enough room for the intermediate sums in the reduction and the QL
# shifts, and scale tiny matrices up before their off-diagonals can underflow.
_symmetric_eigen_exponent_bounds(::Type{Float128}) = (-16382, 16383)
_symmetric_eigen_exponent_bounds(::Type{BigFloat}) = _multiply_exponent_bounds(BigFloat)

function _symmetric_eigen_scale(largest::T) where {T}
    iszero(largest) && return 0
    e = exponent(largest)
    emin, emax = _symmetric_eigen_exponent_bounds(T)
    return e < emin + 128 || e > emax - 32 ? e : 0
end

function _symmetric_eigen_normal_scale!(A::LinearAlgebra.SymTridiagonal{T}, Z, largest) where {T}
    if size(Z, 1) == 0
        emin, emax = _symmetric_eigen_exponent_bounds(T)
        if div(emin, 2) + 128 <= exponent(largest) <= div(emax, 2) - 32
            # PWK stores squared off-diagonals. Its stopping test multiplies
            # tol by sqrt(abs(d[i]*d[i+1])). The scaled squared tolerance
            # keeps its implied off-diagonal threshold of order eps(T)*norm(A).
            unit = eps(T)
            floor = unit * largest
            e = view(A.ev, 1:(length(A.dv) - 1))
            # A global normwise threshold can obscure a small, well-resolved
            # cluster. Use unsquared QL on inputs with widely graded entries.
            resolvable(x) = iszero(x) || abs(x) >= floor
            if floor >= sqrt(floatmin(T)) && all(resolvable, A.dv) && all(resolvable, e)
                tol = unit * floor
                if !iszero(tol) && isfinite(tol)
                    GenericLinearAlgebra.eigvalsPWK!(A; tol)
                    return nothing
                end
            end
        end
    end
    GenericLinearAlgebra.eigQL!(A; vectors=Z)
    return nothing
end

function _symmetric_eigen_unscale!(values, shift)
    @inbounds for i in eachindex(values)
        values[i] = ldexp(values[i], shift)
    end
    return values
end

function _symmetric_eigen_diagonals(A::AbstractMatrix{T}, bits) where {T}
    n = size(A, 1)
    d = [_factor_scalar(T, A[i, i], bits) for i in 1:n]
    e = [_factor_scalar(T, A[i + 1, i], bits) for i in 1:max(n - 1, 0)]
    return LinearAlgebra.SymTridiagonal(d, e)
end

_symmetric_eigen_vectors(::Type{T}, n, ::Val{true}) where {T} =
    Matrix{T}(LinearAlgebra.I, n, n)
_symmetric_eigen_vectors(::Type{T}, n, ::Val{false}) where {T} = Matrix{T}(undef, 0, n)

function _symmetric_eigen_tridiagonal!(A::LinearAlgebra.SymTridiagonal{T}, Z) where {T}
    d, e = A.dv, A.ev
    n = length(d)
    zeroT = zero(T)
    largest = block_largest = zeroT
    first = 1
    scale_blocks = false
    @inbounds for i in 1:n
        block_largest = max(block_largest, abs(d[i]))
        offdiagonal = i < n ? abs(e[i]) : zeroT
        if iszero(offdiagonal)
            largest = max(largest, block_largest)
            if first < i && !scale_blocks
                scale_blocks = !iszero(_symmetric_eigen_scale(block_largest))
            end
            block_largest = zeroT
            first = i + 1
        else
            block_largest = max(block_largest, offdiagonal)
        end
    end

    if scale_blocks
        # Exact zero off-diagonals separate blocks whose eigenvalues can
        # be computed at different scales, even within the same matrix.
        first = 1
        @inbounds for last in 1:n
            if last == n || iszero(e[last])
                if first < last
                    _symmetric_eigen_scaled_block!(d, e, Z, first:last)
                end
                first = last + 1
            end
        end
    elseif n > 1 && !iszero(largest)
        _symmetric_eigen_normal_scale!(A, Z, largest)
    end
    return nothing
end

function _symmetric_eigen_scaled_block!(d, e, Z::Matrix{T}, block) where {T}
    diagonal = view(d, block)
    offdiagonal = view(e, first(block):(last(block) - 1))
    largest = max(maximum(abs, diagonal), maximum(abs, offdiagonal))
    shift = _symmetric_eigen_scale(largest)
    if !iszero(shift)
        _symmetric_eigen_unscale!(diagonal, -shift)
        _symmetric_eigen_unscale!(offdiagonal, -shift)
    end
    S = LinearAlgebra.SymTridiagonal(diagonal, offdiagonal)
    n = length(block)
    if size(Z, 1) == 0
        GenericLinearAlgebra.eigQL!(S)
    else
        V = Matrix{T}(LinearAlgebra.I, n, n)
        GenericLinearAlgebra.eigQL!(S; vectors=V)
        columns = view(Z, :, block)
        copyto!(columns, columns * V)
    end
    iszero(shift) || _symmetric_eigen_unscale!(diagonal, shift)
    return nothing
end

function _symmetric_eigen_result(d, Z, sortby, ::Val{true})
    return LinearAlgebra.Eigen(LinearAlgebra.sorteig!(d, Z, sortby)...)
end

_symmetric_eigen_result(d, Z, sortby, ::Val{false}) = LinearAlgebra.sorteig!(d, sortby)

# SYTD2: p = τAv, w = p - (τ v'p / 2)v, then A -= vw' + wv'.
function _symmetric_eigen_reduce!(A::AbstractMatrix{Float128}, shift, bits)
    n = size(A, 1)
    if !iszero(shift)
        @inbounds for j in 1:n, i in j:n
            A[i, j] = ldexp(A[i, j], -shift)
        end
    end
    τ = zeros(Float128, n - 2)
    w = Vector{Float128}(undef, n)
    oneT = one(Float128)
    @inbounds for k in 1:(n - 2)
        all(i -> iszero(A[i, k]), (k + 2):n) && continue
        rows = (k + 1):n
        v = view(A, rows, k)
        τk = _qr_reflector!(v)
        τ[k] = τk
        subdiagonal = A[k + 1, k]
        A[k + 1, k] = oneT
        fill!(view(w, rows), zero(Float128))
        for j in rows
            vj = A[j, k]
            cross = zero(Float128)
            for i in (j + 1):n
                a = A[i, j]
                w[i] += a * vj
                cross += a * A[i, k]
            end
            w[j] += A[j, j] * vj + cross
        end
        product = zero(Float128)
        for i in rows
            w[i] *= τk
            product += A[i, k] * w[i]
        end
        coefficient = (τk / 2) * product
        for i in rows
            w[i] -= coefficient * A[i, k]
        end
        for j in rows, i in j:n
            A[i, j] -= A[i, k] * w[j] + w[i] * A[j, k]
        end
        A[k + 1, k] = subdiagonal
    end
    return τ
end

function _symmetric_eigen_reduce!(A::AbstractMatrix{BigFloat}, shift, bits)
    n = size(A, 1)
    rounding = _multiply_rounding(BigFloat)
    # Own every overwritten BigFloat, including when the caller reused one
    # scalar in several entries or kept references to entries of A.
    @inbounds for j in 1:n, i in j:n
        value = A[i, j]
        if iszero(shift)
            owned = BigFloat(; precision=bits)
            _mpfr_copy!(owned, value, rounding)
            A[i, j] = owned
        else
            A[i, j] = ldexp(_factor_scalar(BigFloat, value, bits), -shift)
        end
    end
    τ = zeros(BigFloat, n - 2)
    w = [BigFloat(; precision=bits) for _ in 1:n]
    cross = BigFloat(; precision=bits)
    product = BigFloat(; precision=bits)
    term = BigFloat(; precision=bits)
    oneT, half = BigFloat(1), BigFloat(0.5)
    @inbounds for k in 1:(n - 2)
        all(i -> iszero(A[i, k]), (k + 2):n) && continue
        rows = (k + 1):n
        v = view(A, rows, k)
        τk = _qr_reflector!(v)
        τ[k] = τk
        subdiagonal = A[k + 1, k]
        A[k + 1, k] = oneT
        for i in rows
            _mpfr_zero!(w[i])
        end
        for j in rows
            vj = A[j, k]
            _mpfr_zero!(cross)
            for i in (j + 1):n
                a = A[i, j]
                _mpfr_fma!(w[i], a, vj, w[i], rounding)
                _mpfr_fma!(cross, a, A[i, k], cross, rounding)
            end
            _mpfr_add!(w[j], w[j], cross, rounding)
            _mpfr_fma!(w[j], A[j, j], vj, w[j], rounding)
        end
        _mpfr_zero!(product)
        for i in rows
            _mpfr_multiply!(w[i], w[i], τk, rounding)
            _mpfr_fma!(product, A[i, k], w[i], product, rounding)
        end
        _mpfr_multiply!(product, product, τk, rounding)
        _mpfr_multiply!(product, product, half, rounding)
        for i in rows
            _mpfr_multiply!(term, product, A[i, k], rounding)
            _mpfr_subtract!(w[i], w[i], term, rounding)
        end
        for j in rows
            vj, wj = A[j, k], w[j]
            for i in j:n
                _mpfr_multiply!(term, A[i, k], wj, rounding)
                _mpfr_fma!(term, w[i], vj, term, rounding)
                _mpfr_subtract!(A[i, j], A[i, j], term, rounding)
            end
        end
        A[k + 1, k] = subdiagonal
    end
    return τ
end

_symmetric_eigen_backtransform!(Z, A, τ, bits, ::Val{false}) = nothing

function _symmetric_eigen_backtransform!(Z::Matrix{Float128}, A, τ, bits, ::Val{true})
    n = size(A, 1)
    @inbounds for k in length(τ):-1:1
        τk = τ[k]
        iszero(τk) && continue
        for j in (k + 1):n
            dot = Z[k + 1, j]
            for i in (k + 2):n
                dot += A[i, k] * Z[i, j]
            end
            dot *= τk
            Z[k + 1, j] -= dot
            for i in (k + 2):n
                Z[i, j] -= A[i, k] * dot
            end
        end
    end
    return nothing
end

function _symmetric_eigen_backtransform!(Z::Matrix{BigFloat}, A, τ, bits, ::Val{true})
    n = size(A, 1)
    rounding = _multiply_rounding(BigFloat)
    dot, term = BigFloat(; precision=bits), BigFloat(; precision=bits)
    @inbounds for j in 2:n, i in 2:n
        value = BigFloat(; precision=bits)
        _mpfr_copy!(value, Z[i, j], rounding)
        Z[i, j] = value
    end
    @inbounds for k in length(τ):-1:1
        τk = τ[k]
        iszero(τk) && continue
        for j in (k + 1):n
            _mpfr_copy!(dot, Z[k + 1, j], rounding)
            for i in (k + 2):n
                _mpfr_fma!(dot, A[i, k], Z[i, j], dot, rounding)
            end
            _mpfr_multiply!(dot, dot, τk, rounding)
            _mpfr_subtract!(Z[k + 1, j], Z[k + 1, j], dot, rounding)
            for i in (k + 2):n
                _mpfr_multiply!(term, A[i, k], dot, rounding)
                _mpfr_subtract!(Z[i, j], Z[i, j], term, rounding)
            end
        end
    end
    return nothing
end
