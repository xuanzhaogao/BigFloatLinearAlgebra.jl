using BigFloatLinearAlgebra: Float128, GemmWorkspace, gemm, gemm!, gemv, gemv!

@testset "GEMM dispatch and isolated precision" begin
    @testset "Overlapping destination elements" begin
        duplicate = Base.StepRangeLen(1, 0, 2)
        A = Float128[1 2; 3 4]
        B = Float128[1 0; 0 1]
        output = zeros(Float128, 1, 2)
        y = zeros(Float128, 1)
        @test_throws ArgumentError gemm!(view(output, duplicate, :), A, B)
        @test_throws ArgumentError gemm!(transpose(view(output, duplicate, :)), A, B)
        @test_throws ArgumentError gemv!(view(y, duplicate), A, Float128[1, 1])
        @test output == zeros(Float128, 1, 2) && y == zeros(Float128, 1)
    end

    @testset "Explicit SIMD and safe fallback" begin
        A = ones(Float128, 1, 258)
        B = zeros(Float128, 258, 1)
        tiny = ldexp(one(Float128), -130)
        B[1] = 1
        B[129] = tiny
        B[257] = -1
        @test only(gemm(A, B; algorithm=:simd)) == tiny

        B[129] = ldexp(one(Float128), -160)
        output = fill(Float128(3), 1, 1)
        expected = gemm!(copy(output), A, B, 2, 3; algorithm=:scalar)
        @test gemm!(output, A, B, 2, 3; algorithm=:simd) == expected
    end

    @testset "BigFloat GEMM error at different working precisions" begin
        rng = MersenneTwister(401)
        A, B, original, α, β = setprecision(BigFloat, 311) do
            A = rand(rng, BigFloat, 33, 39) .- BigFloat(0.5)
            B = rand(rng, BigFloat, 39, 29) .- BigFloat(0.5)
            original = rand(rng, BigFloat, 33, 29)
            A, B, original, BigFloat("1.123456789123456789"), BigFloat("-0.81")
        end
        reference = setprecision(BigFloat, 768) do
            α * (A * B) + β * original
        end
        for bits in (129, 257)
            actual = gemm!(copy(original), A, B, α, β; precision=bits, algorithm=:scalar)
            @test all(value -> precision(value) == bits, actual)
            setprecision(BigFloat, 768) do
                @test LinearAlgebra.norm(actual - reference) <=
                    ldexp(BigFloat(1), 10 - bits) * LinearAlgebra.norm(reference)
            end
        end
    end

    @testset "Concurrent BigFloat workspaces" begin
        ratio = BigFloat(1) / 3
        A = fill(ratio, 33, 31)
        B = fill(ratio, 31, 29)
        mutable_results = map((157, 313)) do bits
            Threads.@spawn begin
                work = GemmWorkspace(BigFloat; precision=bits)
                C = gemm(A, B; precision=bits, workspace=work, algorithm=:scalar)
                y = gemv(A, view(B, :, 1); precision=bits)
                C, y
            end
        end
        for (bits, task) in zip((157, 313), mutable_results)
            C, y = fetch(task)
            @test all(value -> precision(value) == bits, C)
            @test all(value -> precision(value) == bits, y)
            @test C[:, 1] == y
        end
        @test all(==(ratio), A)
    end
end
