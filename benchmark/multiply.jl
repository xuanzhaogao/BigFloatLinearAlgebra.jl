using BigFloatLinearAlgebra
using LinearAlgebra
using Printf
using Random

# Generate values with low significand bits populated, including binary128.
function random_matrix(rng, ::Type{Float128}, m, n)
    high = Float128.(randn(rng, m, n))
    low = Float128.(randn(rng, m, n))
    return high .+ ldexp.(low, -60)
end

random_matrix(rng, ::Type{BigFloat}, m, n) = rand(rng, BigFloat, m, n) .- BigFloat(1) / 2

function measure(f, repetitions)
    f()
    best = (time=Inf, bytes=0)
    for _ in 1:repetitions
        sample = @timed f()
        if sample.time < best.time
            best = (time=sample.time, bytes=sample.bytes)
        end
    end
    return best
end

function report(f, label, repetitions)
    sample = measure(f, repetitions)
    @printf("  %-30s %9.3f ms   %11d B\n", label, 1000 * sample.time, sample.bytes)
end

function run_case(T, m, k, n, repetitions, operation)
    rng = MersenneTwister(42)
    A = random_matrix(rng, T, m, k)
    workspace = GemmWorkspace(T)
    println(T, " / ", precision(T), " bits")
    if operation != "gemv"
        B = random_matrix(rng, T, k, n)
        C = Matrix{T}(undef, m, n)
        println("  GEMM ", m, "×", k, " by ", k, "×", n)
        report(() -> mul!(C, A, B), "LinearAlgebra GEMM", repetitions)
        report("scalar GEMM, one worker", repetitions) do
            gemm!(C, A, B; algorithm=:scalar, threaded=false, workspace=workspace)
        end
        report("scalar GEMM, Julia threads", repetitions) do
            gemm!(C, A, B; algorithm=:scalar, threaded=true, workspace=workspace)
        end
        if T === Float128
            report(() -> gemm!(C, A, B; algorithm=:simd), "GEMM, SIMD requested", repetitions)
        end
    end
    if operation != "gemm"
        x = vec(random_matrix(rng, T, k, 1))
        y = Vector{T}(undef, m)
        println("  GEMV ", m, "×", k)
        report(() -> mul!(y, A, x), "LinearAlgebra GEMV", repetitions)
        report(() -> gemv!(y, A, x; threaded=false, workspace), "GEMV, one worker", repetitions)
        report(() -> gemv!(y, A, x; threaded=true, workspace), "GEMV, Julia threads", repetitions)
    end
end

dimensions = parse.(Int, split(get(ARGS, 1, "192"), 'x'))
if length(dimensions) == 1
    dimensions = fill(only(dimensions), 3)
end
length(dimensions) == 3 && all(>(0), dimensions) ||
    throw(ArgumentError("expected a positive square order or an mxkxn shape"))
repetitions = parse(Int, get(ARGS, 2, "3"))
blas_threads = parse(Int, get(ARGS, 3, "1"))
operation = get(ARGS, 4, "all")
repetitions >= 1 && blas_threads >= 1 || throw(ArgumentError("expected positive integers"))
operation in ("all", "gemm", "gemv") || throw(ArgumentError("expected all, gemm, or gemv"))
BLAS.set_num_threads(blas_threads)
println("Julia ", VERSION, " / ", Threads.nthreads(), " Julia threads / ", BLAS.get_num_threads(), " BLAS threads")
run_case(Float128, dimensions..., repetitions, operation)
for bits in (128, 256, 512)
    setprecision(BigFloat, bits) do
        run_case(BigFloat, dimensions..., repetitions, operation)
    end
end
