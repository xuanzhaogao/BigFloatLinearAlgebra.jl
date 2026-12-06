using Test
using Random
import LinearAlgebra
using BigFloatLinearAlgebra

const HP = BigFloatLinearAlgebra

include("precision.jl")
include("multiply.jl")
include("quad_simd.jl")
include("integration.jl")
include("factorizations.jl")
include("symmetric_eigen.jl")
include("gmres.jl")
include("cg.jl")
