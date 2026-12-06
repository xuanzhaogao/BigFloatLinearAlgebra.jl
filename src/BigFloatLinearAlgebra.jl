module BigFloatLinearAlgebra

import GenericLinearAlgebra
import LinearAlgebra
using Quadmath: Float128

export Float128, GemmWorkspace, gemm, gemm!, gemv, gemv!, syrk!, trsm!
export GMRESWorkspace, gmres, gmres!
export CGWorkspace, cg, cg!

const HighPrecision = Union{BigFloat,Float128}

function _working_precision(::Type{BigFloat}, bits::Integer)
    1 <= bits <= typemax(Clong) - 256 ||
        throw(ArgumentError("BigFloat working precision must be a valid MPFR precision in bits"))
    return Int(bits)
end

function _working_precision(::Type{Float128}, bits::Integer)
    bits == precision(Float128) ||
        throw(ArgumentError("Float128 has a fixed working precision of 113 bits"))
    return Int(bits)
end

_with_precision(f, ::Type{Float128}, ::Int) = f()

@static if VERSION >= v"1.12"
    _with_precision(f, ::Type{BigFloat}, bits::Int) = setprecision(f, BigFloat, bits)
else
    const _bigfloat_precision_lock = ReentrantLock()

    function _with_precision(f, ::Type{BigFloat}, bits::Int)
        return lock(_bigfloat_precision_lock) do
            setprecision(f, BigFloat, bits)
        end
    end
end

include("quad_simd.jl")
include("multiply.jl")
include("factorizations.jl")
include("symmetric_eigen.jl")
include("krylov.jl")
include("gmres.jl")
include("cg.jl")

end
