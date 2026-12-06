"""
    GMRESWorkspace(T, n; restart=min(n, 30), precision=Base.precision(T))

Allocate reusable storage for an `n`-dimensional GMRES solve. The workspace
supports restarts up to the requested length, capped at `n`. Use a separate
workspace for each concurrent solve and keep its buffers separate from the
operands.
"""
struct GMRESWorkspace{T<:HighPrecision}
    precision::Int
    basis::Matrix{T}
    hessenberg::Matrix{T}
    cosines::Vector{T}
    sines::Vector{T}
    projected::Vector{T}
    coefficients::Vector{T}
    work::Vector{T}
    multiplication::GemmWorkspace{T}
end

function GMRESWorkspace(::Type{T}, n::Integer; restart::Integer=min(n, 30),
                        precision::Integer=Base.precision(T)) where {T<:HighPrecision}
    n >= 0 || throw(ArgumentError("workspace dimension must be nonnegative"))
    m = _gmres_restart(n, restart)
    bits = _working_precision(T, precision)
    basis = Matrix{T}(undef, n, m + 1)
    if T === BigFloat
        for i in eachindex(basis)
            basis[i] = BigFloat(; precision=bits)
        end
    end
    return GMRESWorkspace{T}(bits, basis, Matrix{T}(undef, m, m), Vector{T}(undef, m),
                             Vector{T}(undef, m), Vector{T}(undef, m + 1), Vector{T}(undef, m),
                             Vector{T}(undef, n), GemmWorkspace(T; precision=bits))
end

function _gmres_restart(n, restart)
    restart >= (n == 0 ? 0 : 1) || throw(ArgumentError("restart must be positive for a nonempty system"))
    return Int(min(n, restart))
end

_gmres_default_restart(n, workspace) = min(n, 30)
_gmres_default_restart(n, workspace::GMRESWorkspace) = size(workspace.hessenberg, 1)

"""
    gmres(A, b; kwargs...)

Solve `A*x = b` by restarted GMRES from a zero initial guess. Return the
result of [`gmres!`](@ref), including the solution and convergence status.
"""
function gmres(A::AbstractMatrix{T}, b::AbstractVector{T};
               precision::Integer=Base.precision(T), kwargs...) where {T<:HighPrecision}
    bits = _working_precision(T, precision)
    x = fill(_multiply_coefficient(T, 0, bits), length(b))
    return gmres!(x, A, b; precision=bits, kwargs...)
end

"""
    gmres!(x, A, b; restart=min(length(b), 30), maxiter=length(b), rtol=nothing,
           atol=0, precision=Base.precision(T), threaded=true, workspace=nothing)

Solve `A*x = b` by restarted GMRES using the strided vector `x` as the initial
guess and destination. The real operands share element type `BigFloat` or `Float128`.
Return a named tuple `(x, converged, iterations, residual_norm)`.

`iterations` counts Arnoldi steps, and `residual_norm` is the recomputed
2-norm of `b - A*x` at the requested precision. The stopping threshold is
`max(atol, rtol*norm(b))`, with `rtol` defaulting to `sqrt(eps(T))` at the
working precision. `restart` is capped by the system dimension and defaults
to the workspace capacity when a workspace is supplied. For dense strided
matrices and their real transposes, `threaded` controls matrix-vector products.
`x` must have storage disjoint from `A` and `b`.
"""
function gmres!(x::StridedVector{T}, A::AbstractMatrix{T}, b::AbstractVector{T};
                maxiter::Integer=length(b), rtol::Union{Nothing,Real}=nothing, atol::Real=0,
                precision::Integer=Base.precision(T), threaded::Bool=true, workspace=nothing,
                restart::Integer=_gmres_default_restart(length(b), workspace)) where {T<:HighPrecision}
    Base.require_one_based_indexing(x, A, b)
    n = LinearAlgebra.checksquare(A)
    length(x) == length(b) == n || throw(DimensionMismatch("vector lengths must match the matrix dimension"))
    _require_disjoint_output(x, A, b)
    m = _gmres_restart(n, restart)
    maxiter >= 0 || throw(ArgumentError("maxiter must be nonnegative"))
    bits = _working_precision(T, precision)
    if workspace !== nothing && !(workspace isa GMRESWorkspace{T} && workspace.precision == bits &&
                                  size(workspace.basis, 1) == n && size(workspace.hessenberg, 1) >= m)
        throw(ArgumentError("workspace type, dimension, precision and restart capacity must match the solve"))
    end
    return _with_precision(T, bits) do
        relative = rtol === nothing ? sqrt(eps(T)) : _multiply_coefficient(T, rtol, bits)
        absolute = _multiply_coefficient(T, atol, bits)
        isfinite(relative) && relative >= 0 || throw(ArgumentError("rtol must be finite and nonnegative"))
        isfinite(absolute) && absolute >= 0 || throw(ArgumentError("atol must be finite and nonnegative"))
        work = workspace === nothing ? GMRESWorkspace(T, n; restart=m, precision=bits) : workspace
        return _gmres_solve!(x, A, b, m, maxiter, relative, absolute, threaded, work)
    end
end

function _gmres_solve!(x, A, b, restart, maxiter, rtol, atol, threaded, workspace)
    T = eltype(x)
    rounding = _multiply_rounding(T)
    threshold = iszero(rtol) ? atol : max(atol, _gmres_relative_threshold(b, rtol))
    residual_norm = _gmres_residual!(workspace, A, x, b, threaded)
    iterations = 0
    breakdown_tolerance = 8eps(T)
    while isfinite(residual_norm) && residual_norm > threshold && iterations < maxiter
        steps = Int(min(restart, maxiter - iterations))
        used, attempted, stalled = _gmres_cycle!(workspace, A, residual_norm, steps, threshold,
                                                 breakdown_tolerance, threaded, rounding)
        iterations += attempted
        iszero(used) && break
        _gmres_update!(x, workspace, used, rounding) || break
        residual_norm = _gmres_residual!(workspace, A, x, b, threaded)
        stalled && break
    end
    converged = isfinite(residual_norm) && residual_norm <= threshold
    return (; x, converged, iterations, residual_norm)
end

function _gmres_relative_threshold(b, rtol)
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

function _gmres_matvec!(y, A, x, α, β, workspace, threaded)
    return LinearAlgebra.mul!(y, A, x, α, β)
end

function _gmres_matvec!(y, A::_DenseRealMatrix{T}, x::StridedVector{T}, α, β,
                       workspace, threaded) where {T<:HighPrecision}
    return gemv!(y, A, x, α, β; precision=workspace.precision, threaded,
                 workspace=workspace.multiplication)
end

function _gmres_residual!(workspace, A, x, b, threaded)
    unit = one(eltype(x))
    copyto!(workspace.work, b)
    _gmres_matvec!(workspace.work, A, x, -unit, unit, workspace, threaded)
    return LinearAlgebra.norm(workspace.work)
end

function _gmres_cycle!(workspace, A, residual_norm, steps, threshold, breakdown_tolerance,
                       threaded, rounding)
    basis, H, g = workspace.basis, workspace.hessenberg, workspace.projected
    cs, sn = workspace.cosines, workspace.sines
    T = eltype(basis)
    first = view(basis, :, 1)
    _gmres_copy!(first, workspace.work, rounding)
    _gmres_normalize!(first, residual_norm, rounding)
    g[1] = residual_norm
    for j in 1:steps
        _gmres_matvec!(workspace.work, A, view(basis, :, j), one(T), zero(T), workspace, threaded)
        original_norm = LinearAlgebra.norm(workspace.work)
        isfinite(original_norm) || return j - 1, j, true
        next = view(basis, :, j + 1)
        _gmres_copy!(next, workspace.work, rounding)
        _gmres_orthogonalize!(next, basis, H, j, rounding)
        subdiagonal = LinearAlgebra.norm(next)

        @inbounds for i in 1:(j - 1)
            upper, lower = H[i, j], H[i + 1, j]
            H[i, j] = cs[i] * upper + sn[i] * lower
            H[i + 1, j] = cs[i] * lower - sn[i] * upper
        end
        diagonal = H[j, j]
        rotation = hypot(diagonal, subdiagonal)
        breakdown = iszero(subdiagonal) || subdiagonal / original_norm <= breakdown_tolerance
        # At breakdown a dependent column can leave a roundoff-sized pivot.
        # The previous projected system already minimizes the residual in that space.
        if !isfinite(rotation) || iszero(rotation) ||
           (breakdown && abs(diagonal) / original_norm <= breakdown_tolerance)
            return j - 1, j, true
        end
        cs[j], sn[j] = diagonal / rotation, subdiagonal / rotation
        H[j, j] = rotation
        g[j + 1] = -sn[j] * g[j]
        g[j] *= cs[j]
        if breakdown || abs(g[j + 1]) <= threshold || j == steps
            return j, j, false
        end
        _gmres_normalize!(next, subdiagonal, rounding)
    end
    return 0, 0, true
end

function _gmres_orthogonalize!(next, basis, H, column, rounding)
    @inbounds for i in 1:column
        vector = view(basis, :, i)
        projection = _gmres_dot(vector, next, rounding)
        _gmres_axpy!(next, -projection, vector, rounding)
        H[i, column] = projection
    end
    @inbounds for i in 1:column
        vector = view(basis, :, i)
        correction = _gmres_dot(vector, next, rounding)
        _gmres_axpy!(next, -correction, vector, rounding)
        H[i, column] += correction
    end
    return nothing
end

function _gmres_update!(x, workspace, used, rounding)
    H, g, y = workspace.hessenberg, workspace.projected, workspace.coefficients
    @inbounds for j in used:-1:1
        value = g[j]
        for i in (j + 1):used
            value -= H[j, i] * y[i]
        end
        y[j] = value / H[j, j]
        isfinite(y[j]) || return false
    end
    trial = view(workspace.basis, :, used + 1)
    _gmres_copy!(trial, x, rounding)
    @inbounds for j in 1:used
        _gmres_axpy!(trial, y[j], view(workspace.basis, :, j), rounding)
    end
    all(isfinite, trial) || return false
    _gmres_save_iterate!(x, trial, workspace.precision, rounding)
    return true
end

_gmres_copy!(dest, src, rounding) = copyto!(dest, src)
function _gmres_copy!(dest::AbstractVector{BigFloat}, src, rounding)
    @inbounds for i in eachindex(dest, src)
        _mpfr_copy!(dest[i], src[i], rounding)
    end
    return nothing
end

_gmres_save_iterate!(dest, src, bits, rounding) = copyto!(dest, src)
function _gmres_save_iterate!(dest::AbstractVector{BigFloat}, src, bits, rounding)
    @inbounds for i in eachindex(dest, src)
        # Solutions stay independent of the reusable mutable MPFR basis.
        value = BigFloat(; precision=bits)
        _mpfr_copy!(value, src[i], rounding)
        dest[i] = value
    end
    return nothing
end

_gmres_dot(x, y, rounding) = LinearAlgebra.dot(x, y)
function _gmres_dot(x::AbstractVector{BigFloat}, y, rounding)
    value = zero(BigFloat)
    @inbounds for i in eachindex(x, y)
        _mpfr_fma!(value, x[i], y[i], value, rounding)
    end
    return value
end

function _gmres_axpy!(y, α, x, rounding)
    @inbounds for i in eachindex(y, x)
        y[i] += α * x[i]
    end
    return nothing
end

function _gmres_axpy!(y::AbstractVector{BigFloat}, α, x, rounding)
    @inbounds for i in eachindex(y, x)
        _mpfr_fma!(y[i], α, x[i], y[i], rounding)
    end
    return nothing
end

function _gmres_normalize!(x, norm, rounding)
    @inbounds for i in eachindex(x)
        x[i] /= norm
    end
    return nothing
end

function _gmres_normalize!(x::AbstractVector{BigFloat}, norm, rounding)
    @inbounds for i in eachindex(x)
        value = x[i]
        _mpfr_divide!(value, value, norm, rounding)
    end
    return nothing
end
