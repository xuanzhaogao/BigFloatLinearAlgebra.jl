using BigFloatLinearAlgebra, LinearAlgebra, Random

function report(name, f)
    f()
    samples = [@timed f() for _ in 1:3]
    best = samples[argmin(sample.time for sample in samples)]
    println(name, " ", round(1000 * best.time; digits=2), " ms / ", best.bytes,
            " B / ", best.value.iterations, " steps / residual ",
            Float64(best.value.residual_norm))
end

println("Julia ", VERSION, " / ", Threads.nthreads(), " Julia threads / 256-bit BigFloat")
setprecision(BigFloat, 256) do
    n, budget = 192, 12
    rng = MersenneTwister(17)
    data = rand(rng, BigFloat, n, n) .- BigFloat(0.5)
    for i in 1:n
        data[i, i] += n + 2
    end
    A = Symmetric(data, :L)
    b = rand(rng, BigFloat, n)
    workspace = GMRESWorkspace(BigFloat, n; restart=budget)
    report("GMRES", () -> gmres(A, b; maxiter=budget, rtol=0, workspace))
    if isdefined(BigFloatLinearAlgebra, :cg)
        cg_workspace = CGWorkspace(BigFloat, n)
        report("CG", () -> cg(A, b; maxiter=budget, rtol=0, workspace=cg_workspace))
    end
end
