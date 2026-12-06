const _QUAD_FRACTION_MASK = (UInt128(1) << 112) - 1
const _QUAD_SIGN_MASK = UInt128(1) << 127
const _QUAD_EXPONENT_MASK = UInt128(0x7fff) << 112
const _QUAD_DIGIT_BITS = 21
const _QUAD_DIGIT_MASK = (1 << _QUAD_DIGIT_BITS) - 1
const _QUAD_MAX_DIGITS = 7
const _QUAD_PANEL = 128
const _QUAD_TILE = 128
const _QUAD_MAX_INNER = 1 << 18
const _QUAD_GROUP_BITS = 6 * _QUAD_DIGIT_BITS
const _QUAD_GROUP_MASK = (UInt128(1) << _QUAD_GROUP_BITS) - 1

@inline function _quad_components(x::Float128)
    bits = reinterpret(UInt128, x)
    exponent_field = Int((bits >> 112) & 0x7fff)
    significand = bits & _QUAD_FRACTION_MASK
    significand |= ifelse(iszero(exponent_field), UInt128(0), UInt128(1) << 112)
    return (bits & _QUAD_SIGN_MASK) != 0, significand, max(exponent_field, 1) - 16495
end

# Each row of A and each column of B has its own unit. Removing the common
# trailing zero bits reduces the number of BLAS calls for narrower inputs.
function _quad_scales(A, ::Val{BY_ROW}) where {BY_ROW}
    count = size(A, BY_ROW ? 1 : 2)
    minimum_bit = fill(typemax(Int), count)
    maximum_bit = fill(typemin(Int), count)
    @inbounds for j in axes(A, 2), i in axes(A, 1)
        x = A[i, j]
        (reinterpret(UInt128, x) & _QUAD_EXPONENT_MASK) == _QUAD_EXPONENT_MASK && return nothing
        _, significand, unit = _quad_components(x)
        iszero(significand) && continue
        index = BY_ROW ? i : j
        minimum_bit[index] = min(minimum_bit[index], unit + trailing_zeros(significand))
        maximum_bit[index] = max(maximum_bit[index], unit + 127 - leading_zeros(significand))
    end

    width = 1
    @inbounds for index in 1:count
        if minimum_bit[index] == typemax(Int)
            minimum_bit[index] = 0
        else
            width = max(width, maximum_bit[index] - minimum_bit[index] + 1)
        end
    end
    digits = cld(width, _QUAD_DIGIT_BITS)
    digits > _QUAD_MAX_DIGITS && return nothing
    return minimum_bit, digits
end

function _quad_pack!(panel, A, rows, cols, scale, ::Val{BY_ROW}) where {BY_ROW}
    digits = size(panel, 3)
    low_digits = min(digits, 128 ÷ _QUAD_DIGIT_BITS)
    @inbounds for (local_j, j) in enumerate(cols), (local_i, i) in enumerate(rows)
        negative, significand, unit = _quad_components(A[i, j])
        shift = unit - scale[BY_ROW ? i : j]
        low = significand << shift
        for digit in 1:low_digits
            value = Float64(low & _QUAD_DIGIT_MASK)
            panel[local_i, local_j, digit] = ifelse(negative, -value, value)
            low >>= _QUAD_DIGIT_BITS
        end
        if digits > low_digits
            # The seventh digit starts two bits below the UInt128 boundary.
            high = ifelse(shift > 0, significand >> (128 - shift), UInt128(0))
            value = Float64((low | (high << (128 % _QUAD_DIGIT_BITS))) & _QUAD_DIGIT_MASK)
            panel[local_i, local_j, digits] = ifelse(negative, -value, value)
        end
    end
    return panel
end

function _quad_accumulate!(coefficients, temp, a_digits, b_digits, nr, nc, nk)
    na, nb = size(a_digits, 3), size(b_digits, 3)
    rows, cols, inner = 1:nr, 1:nc, 1:nk
    output = view(temp, rows, cols)
    @inbounds for band in axes(coefficients, 3)
        first_digit = max(1, band + 1 - nb)
        last_digit = min(na, band)
        for a in first_digit:last_digit
            b = band + 1 - a
            pa = view(a_digits, rows, inner, a)
            pb = view(b_digits, inner, cols, b)
            LinearAlgebra.BLAS.gemm!('N', 'N', 1.0, pa, pb, a == first_digit ? 0.0 : 1.0, output)
        end
        for j in cols
            @simd for i in rows
                coefficients[i, j, band] += unsafe_trunc(Int64, temp[i, j])
            end
        end
    end
    return coefficients
end

# Carry six digits into one 126-bit group. Padding an incomplete group with
# the sign-extended carry avoids materializing zero coefficient bands.
@inline function _quad_carry_group(coefficients, i, j, carry, first_band)
    value = UInt128(0)
    count = clamp(size(coefficients, 3) - first_band + 1, 0, 6)
    @inbounds for digit in 0:(count - 1)
        carry += coefficients[i, j, first_band + digit]
        value |= UInt128(carry & _QUAD_DIGIT_MASK) << (digit * _QUAD_DIGIT_BITS)
        carry >>= _QUAD_DIGIT_BITS
    end
    bits = count * _QUAD_DIGIT_BITS
    value |= (reinterpret(UInt128, Int128(carry)) << bits) & _QUAD_GROUP_MASK
    return value, carry >> (_QUAD_GROUP_BITS - bits)
end

@inline function _quad_round_integer(top, next, sticky, shift)
    if shift > 0
        shift > _QUAD_GROUP_BITS && return UInt128(0)
        guard = isodd(top >> (shift - 1))
        sticky |= !iszero(next) || !iszero(top & ((UInt128(1) << (shift - 1)) - 1))
        kept = top >> shift
    else
        next_shift = _QUAD_GROUP_BITS + shift
        kept = (top << -shift) | (next >> next_shift)
        guard = isodd(next >> (next_shift - 1))
        sticky |= !iszero(next & ((UInt128(1) << (next_shift - 1)) - 1))
    end
    return kept + (guard && (sticky || isodd(kept)))
end

@inline function _quad_round_dot(lo, mid, hi, unit)
    sign = UInt128(0)
    if hi < 0
        sign = _QUAD_SIGN_MASK
        hi = -hi - !(iszero(mid) && iszero(lo))
        mid = (-mid - !iszero(lo)) & _QUAD_GROUP_MASK
        lo = -lo & _QUAD_GROUP_MASK
    end

    if !iszero(hi)
        top, next, sticky = UInt128(hi), mid, !iszero(lo)
        unit += 2 * _QUAD_GROUP_BITS
    elseif !iszero(mid)
        top, next, sticky = mid, lo, false
        unit += _QUAD_GROUP_BITS
    else
        iszero(lo) && return zero(Float128)
        top, next, sticky = lo, UInt128(0), false
    end

    bits = 128 - leading_zeros(top)
    exponent = unit + bits - 1
    if exponent > 16383
        return reinterpret(Float128, sign | _QUAD_EXPONENT_MASK)
    elseif exponent < -16382
        rounded = _quad_round_integer(top, next, sticky, -16494 - unit)
        return reinterpret(Float128, sign | rounded)
    end
    rounded = _quad_round_integer(top, next, sticky, bits - 113)
    # Adding the implicit leading bit supplies the final exponent bias. A
    # rounding carry into the next exponent also works at the overflow edge.
    return reinterpret(Float128, sign | ((UInt128(exponent + 16382) << 112) + rounded))
end

@inline function _quad_dot(coefficients, i, j, unit)
    lo, carry = _quad_carry_group(coefficients, i, j, Int64(0), 1)
    mid, hi = _quad_carry_group(coefficients, i, j, carry, 7)
    if size(coefficients, 3) == 13
        hi += @inbounds coefficients[i, j, 13]
    end
    return _quad_round_dot(lo, mid, hi, unit)
end

# Each binary64 coefficient accumulates at most seven products per inner
# index. At 128 indices and 21 bits per digit, the sum of absolute products
# is below 2^52. Totals across panels stay below 2^63, including carry.
function _gemm_quad_simd!(C, A, B, α::Float128, β::Float128)::Bool
    m, k, n = size(A, 1), size(A, 2), size(B, 2)
    (iszero(m) || iszero(n) || !(0 < k <= _QUAD_MAX_INNER) || iszero(α)) && return false
    (isfinite(α) && isfinite(β)) || return false
    row_data = _quad_scales(A, Val(true))
    isnothing(row_data) && return false
    col_data = _quad_scales(B, Val(false))
    isnothing(col_data) && return false
    row_scale, na = row_data
    col_scale, nb = col_data

    max_rows, max_cols, max_inner = min(m, _QUAD_TILE), min(n, _QUAD_TILE), min(k, _QUAD_PANEL)
    a_digits = Array{Float64}(undef, max_rows, max_inner, na)
    b_digits = Array{Float64}(undef, max_inner, max_cols, nb)
    temp = Matrix{Float64}(undef, max_rows, max_cols)
    coefficients = Array{Int64}(undef, max_rows, max_cols, na + nb - 1)
    unit_alpha, zero_beta = isone(α), iszero(β)

    for j in 1:_QUAD_TILE:n, i in 1:_QUAD_TILE:m
        rows = i:min(i + _QUAD_TILE - 1, m)
        cols = j:min(j + _QUAD_TILE - 1, n)
        nr, nc = length(rows), length(cols)
        fill!(view(coefficients, 1:nr, 1:nc, :), 0)
        for p in 1:_QUAD_PANEL:k
            inner = p:min(p + _QUAD_PANEL - 1, k)
            _quad_pack!(a_digits, A, rows, inner, row_scale, Val(true))
            _quad_pack!(b_digits, B, inner, cols, col_scale, Val(false))
            _quad_accumulate!(coefficients, temp, a_digits, b_digits, nr, nc, length(inner))
        end
        @inbounds for (local_j, cj) in enumerate(cols), (local_i, ci) in enumerate(rows)
            dot = _quad_dot(coefficients, local_i, local_j, row_scale[ci] + col_scale[cj])
            result = unit_alpha ? dot : α * dot
            C[ci, cj] = zero_beta ? result : result + β * C[ci, cj]
        end
    end
    return true
end
