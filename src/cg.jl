"""
    CGWorkspace(T, n; precision=Base.precision(T))

Allocate linear-size reusable storage for an `n`-dimensional conjugate
gradient solve. Use a separate workspace for each concurrent solve and keep
its buffers disjoint from the operands.
"""
struct CGWorkspace{T<:HighPrecision}
    precision::Int
    residual::Vector{T}
    direction::Vector{T}
    product::Vector{T}
    iterate::Vector{T}
    trial::Vector{T}
    multiplication::GemmWorkspace{T}
end

function CGWorkspace(::Type{T}, n::Integer;
                     precision::Integer=Base.precision(T)) where {T<:HighPrecision}
    n >= 0 || throw(ArgumentError("workspace dimension must be nonnegative"))
    bits = _working_precision(T, precision)
    residual, direction, iterate, trial = ntuple(4) do _
        buffer = Vector{T}(undef, n)
        if T === BigFloat
            for i in eachindex(buffer)
                buffer[i] = BigFloat(; precision=bits)
            end
        end
        buffer
    end
    return CGWorkspace{T}(bits, residual, direction, Vector{T}(undef, n), iterate, trial,
                          GemmWorkspace(T; precision=bits))
end

"""
    cg(A, b; kwargs...)

Solve the real symmetric positive definite system `A*x = b` by conjugate
gradient from a zero initial guess. Return the result of [`cg!`](@ref).
"""
function cg(A::AbstractMatrix{T}, b::AbstractVector{T};
            precision::Integer=Base.precision(T), kwargs...) where {T<:HighPrecision}
    bits = _working_precision(T, precision)
    x = fill(_multiply_coefficient(T, 0, bits), length(b))
    return cg!(x, A, b; precision=bits, kwargs...)
end

"""
    cg!(x, A, b; maxiter=length(b), rtol=nothing, atol=0, precision=Base.precision(T),
        threaded=true, workspace=nothing)

Solve the real symmetric positive definite system `A*x = b` by conjugate
gradient, using the strided vector `x` as the initial guess and destination.
The operands share element type `BigFloat` or `Float128`. Return a named tuple
`(x, converged, iterations, residual_norm)`.

The stopping threshold is `max(atol, rtol*norm(b))`, with `rtol` defaulting to
`sqrt(eps(T))` at the working precision. The reported `residual_norm` is the
recomputed 2-norm of `b - A*x` at that precision. Each attempted search step
counts toward `iterations`. The solver stops if the search direction has
nonpositive curvature. The caller supplies a symmetric positive definite
matrix.

For dense strided matrices, their real transposes, and dense `Symmetric`
wrappers, `threaded` controls matrix-vector products. A `Symmetric` wrapper
uses its selected triangle of the parent matrix. The destination must have
storage disjoint from `A` and `b`.
"""
function cg!(x::StridedVector{T}, A::AbstractMatrix{T}, b::AbstractVector{T};
             maxiter::Integer=length(b), rtol::Union{Nothing,Real}=nothing, atol::Real=0,
             precision::Integer=Base.precision(T), threaded::Bool=true,
             workspace=nothing) where {T<:HighPrecision}
    Base.require_one_based_indexing(x, A, b)
    n = LinearAlgebra.checksquare(A)
    length(x) == length(b) == n || throw(DimensionMismatch("vector lengths must match the matrix dimension"))
    _krylov_require_disjoint_output(x, A, b)
    maxiter >= 0 || throw(ArgumentError("maxiter must be nonnegative"))
    bits = _working_precision(T, precision)
    if workspace !== nothing && !(workspace isa CGWorkspace{T} && workspace.precision == bits &&
                                  length(workspace.residual) == n)
        throw(ArgumentError("workspace type, dimension and precision must match the solve"))
    end
    return _with_precision(T, bits) do
        relative = rtol === nothing ? sqrt(eps(T)) : _multiply_coefficient(T, rtol, bits)
        absolute = _multiply_coefficient(T, atol, bits)
        isfinite(relative) && relative >= 0 || throw(ArgumentError("rtol must be finite and nonnegative"))
        isfinite(absolute) && absolute >= 0 || throw(ArgumentError("atol must be finite and nonnegative"))
        work = workspace === nothing ? CGWorkspace(T, n; precision=bits) : workspace
        return _cg_solve!(x, A, b, maxiter, relative, absolute, threaded, work)
    end
end

function _cg_solve!(x, A, b, maxiter, rtol, atol, threaded, workspace)
    T = eltype(x)
    rounding = _multiply_rounding(T)
    unit, zero_value = one(T), zero(T)
    threshold = iszero(rtol) ? atol : max(atol, _cg_relative_threshold(b, rtol))
    residual, direction, product = workspace.residual, workspace.direction, workspace.product
    residual_norm = _cg_true_residual!(product, A, x, b, unit, workspace, threaded)
    iterations = 0
    current, trial = x, workspace.iterate
    true_residual_current = true
    if isfinite(residual_norm) && residual_norm > threshold && maxiter > 0
        _krylov_copy!(residual, product, rounding)
        _krylov_copy!(direction, residual, rounding)
        _krylov_normalize!(direction, residual_norm, rounding)
        while iterations < maxiter
            _krylov_matvec!(product, A, direction, unit, zero_value, workspace, threaded)
            iterations += 1
            curvature = _krylov_dot(direction, product, rounding)
            isfinite(curvature) && curvature > 0 || break
            # The direction is p / norm(r), where p is the usual CG direction.
            # This keeps the step formula from squaring an extreme residual norm.
            step = _cg_step(residual_norm, curvature)
            step === nothing && break
            _cg_trial!(trial, current, step, direction, rounding)
            all(isfinite, trial) || break
            current = trial
            trial = current === workspace.iterate ? workspace.trial : workspace.iterate
            true_residual_current = false
            iterations == maxiter && break

            _cg_update_residual!(residual, step, product, rounding)
            next_norm = _cg_recursive_norm(residual, rounding)
            isfinite(next_norm) || break
            if next_norm <= threshold
                next_norm = _cg_true_residual!(product, A, current, b, unit, workspace, threaded)
                true_residual_current = true
                residual_norm = next_norm
                (!isfinite(next_norm) || next_norm <= threshold) && break
                # The recursively updated residual reached tolerance first.
                # Restart the search from the recomputed residual.
                _krylov_copy!(residual, product, rounding)
                _krylov_copy!(direction, residual, rounding)
                _krylov_normalize!(direction, next_norm, rounding)
            else
                _cg_direction!(direction, residual, next_norm, next_norm / residual_norm, rounding)
                residual_norm = next_norm
            end
        end
    end
    if !true_residual_current
        residual_norm = _cg_true_residual!(product, A, current, b, unit, workspace, threaded)
    end
    if current !== x
        _krylov_save_iterate!(x, current, workspace.precision, rounding)
    end
    converged = isfinite(residual_norm) && residual_norm <= threshold
    return (; x, converged, iterations, residual_norm)
end

function _cg_true_residual!(product, A, x, b, unit, workspace, threaded)
    copyto!(product, b)
    _krylov_matvec!(product, A, x, -unit, unit, workspace, threaded)
    return _cg_true_norm(product)
end

_cg_true_norm(x) = LinearAlgebra.norm(x)
_cg_true_norm(x::AbstractVector{Float128}) = _cg_recursive_norm(x, nothing)

_cg_relative_threshold(b, rtol) = _krylov_relative_threshold(b, rtol)
function _cg_relative_threshold(b::AbstractVector{Float128}, rtol)
    norm_b = _cg_true_norm(b)
    return isinf(norm_b) ? _krylov_relative_threshold(b, rtol) : rtol * norm_b
end

function _cg_recursive_norm(residual, rounding)
    squared = _krylov_dot(residual, residual, rounding)
    return isfinite(squared) && !iszero(squared) ? sqrt(squared) : LinearAlgebra.norm(residual)
end

function _cg_recursive_norm(residual::AbstractVector{Float128}, rounding)
    squared = _krylov_dot(residual, residual, rounding)
    if isfinite(squared) && squared >= floatmin(Float128)
        return sqrt(squared)
    end
    # The sum of squares can lose precision before it underflows to zero.
    scale = maximum(abs, residual; init=zero(Float128))
    isfinite(scale) && !iszero(scale) || return scale
    return scale * sqrt(sum(value -> abs2(value / scale), residual))
end

struct _CGScaledStep
    significand::Float128
    exponent::Int
end

function _cg_step(residual_norm, curvature)
    step = residual_norm / curvature
    return isfinite(step) && !iszero(step) ? step : nothing
end

function _cg_step(residual_norm::Float128, curvature::Float128)
    step = residual_norm / curvature
    if isfinite(step)
        return iszero(step) ? nothing : step
    end
    # The quotient can overflow even when every component of the update fits.
    numerator, numerator_exp = frexp(residual_norm)
    denominator, denominator_exp = frexp(curvature)
    return _CGScaledStep(numerator / denominator, numerator_exp - denominator_exp)
end

_cg_step_product(step, value) = step * value
function _cg_step_product(step::_CGScaledStep, value)
    fraction, exponent = frexp(value)
    return ldexp(step.significand * fraction, step.exponent + exponent)
end

_cg_update_residual!(residual, step, product, rounding) = _krylov_axpy!(residual, -step, product, rounding)
function _cg_update_residual!(residual, step::_CGScaledStep, product, rounding)
    @inbounds for i in eachindex(residual, product)
        residual[i] -= _cg_step_product(step, product[i])
    end
    return nothing
end

function _cg_trial!(trial, current, step, direction, rounding)
    @inbounds for i in eachindex(trial, current, direction)
        trial[i] = current[i] + _cg_step_product(step, direction[i])
    end
    return nothing
end

function _cg_trial!(trial::Vector{BigFloat}, current, step, direction, rounding)
    @inbounds for i in eachindex(trial, current, direction)
        _mpfr_fma!(trial[i], step, direction[i], current[i], rounding)
    end
    return nothing
end

function _cg_direction!(direction::Vector{Float128}, residual, norm, ratio, rounding)
    inverse_norm = inv(norm)
    use_reciprocal = isfinite(inverse_norm) && inverse_norm >= floatmin(Float128)
    @inbounds for i in eachindex(direction, residual)
        normalized = use_reciprocal ? residual[i] * inverse_norm : residual[i] / norm
        direction[i] = normalized + ratio * direction[i]
    end
    return nothing
end

function _cg_direction!(direction::Vector{BigFloat}, residual, norm, ratio, rounding)
    value = zero(BigFloat)
    @inbounds for i in eachindex(direction, residual)
        _mpfr_divide!(value, residual[i], norm, rounding)
        _mpfr_fma!(direction[i], ratio, direction[i], value, rounding)
    end
    return nothing
end
