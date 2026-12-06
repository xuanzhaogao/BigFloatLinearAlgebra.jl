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

function run_case(T, n, repetitions)
    rng = MersenneTwister(42)
    A = random_matrix(rng, T, n, n)
    B = random_matrix(rng, T, n, n)
    C = similar(A)
    x = copy(view(B, :, 1))
    y = similar(x)
    workspace = GemmWorkspace(T)
    println(T, " / ", precision(T), " bits / ", n, "×", n)
    report(() -> mul!(C, A, B), "LinearAlgebra GEMM", repetitions)
    report("scalar GEMM, one worker", repetitions) do
        gemm!(C, A, B; algorithm=:scalar, threaded=false, workspace=workspace)
    end
    report("scalar GEMM, Julia threads", repetitions) do
        gemm!(C, A, B; algorithm=:scalar, threaded=true, workspace=workspace)
    end
    if T === Float128
        report(() -> gemm!(C, A, B; algorithm=:simd), "SIMD GEMM", repetitions)
    end
    report(() -> mul!(y, A, x), "LinearAlgebra GEMV", repetitions)
    report(() -> gemv!(y, A, x; threaded=false, workspace), "GEMV, one worker", repetitions)
    report(() -> gemv!(y, A, x; threaded=true, workspace), "GEMV, Julia threads", repetitions)
end

n = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 192
repetitions = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 3
blas_threads = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 1
n >= 1 && repetitions >= 1 && blas_threads >= 1 || throw(ArgumentError("expected positive integers"))
BLAS.set_num_threads(blas_threads)
println("Julia ", VERSION, " / ", Threads.nthreads(), " Julia threads / ", BLAS.get_num_threads(), " BLAS threads")
run_case(Float128, n, repetitions)
for bits in (128, 256, 512)
    setprecision(BigFloat, bits) do
        run_case(BigFloat, n, repetitions)
    end
end
