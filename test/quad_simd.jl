using Quadmath: Float128
using Random: Xoshiro
using Test

function quad_oracle(A, B, α, β, C)
    return setprecision(BigFloat, 384) do
        [
            α * Float128(sum(k -> BigFloat(A[i, k]) * BigFloat(B[k, j]), axes(A, 2))) +
            (iszero(β) ? zero(β) : β * C[i, j]) for i in axes(A, 1), j in axes(B, 2)
        ]
    end
end

@testset "Float128 SIMD GEMM" begin
    @test isdefined(BigFloatLinearAlgebra, :_gemm_quad_simd!)
    if isdefined(BigFloatLinearAlgebra, :_gemm_quad_simd!)
        simd! = BigFloatLinearAlgebra._gemm_quad_simd!
        one128, zero128 = one(Float128), zero(Float128)

        @testset "Full significands and strided, transposed inputs" begin
            rng = Xoshiro(731)
            fraction_mask = (UInt128(1) << 112) - 1
            function random_quad()
                bits = rand(rng, UInt128)
                exponent = UInt128(rand(rng, 16370:16391)) << 112
                return reinterpret(Float128, (bits & (fraction_mask | (UInt128(1) << 127))) | exponent)
            end
            A = transpose(view([random_quad() for k in 1:137, i in 1:9], :, 1:2:9))
            B = view([random_quad() for k in 1:274, j in 1:6], 1:2:274, :)
            storage = fill(Float128(3), 11, 6)
            C = view(storage, 1:2:9, :)
            α, β = Float128(3) / 2, -one128 / 2
            expected = quad_oracle(A, B, α, β, C)
            @test simd!(C, A, B, α, β)
            @test C == expected
            @test all(==(Float128(3)), view(storage, 2:2:10, :))
        end

        @testset "Cancellation across inner panels and signed carries" begin
            tiny = ldexp(one128, -130)
            A = fill(one128, 1, 258)
            B = zeros(Float128, 258, 2)
            B[1, :] .= one128
            B[129, :] .= (tiny, -tiny)
            B[257, :] .= -one128
            C = fill(Float128(NaN), 1, 2)
            @test simd!(C, A, B, one128, zero128)
            @test vec(C) == [tiny, -tiny]
        end

        @testset "Seven digits across partial tiles" begin
            m, n, k = 129, 131, 259
            A = zeros(Float128, m, k)
            B = zeros(Float128, k, n)
            row_signs = [isodd(i) ? one128 : -one128 for i in 1:m]
            col_values = [ldexp(isodd(j) ? one128 : -one128, j % 7) for j in 1:n]
            tiny = ldexp(one128, -146)
            A[:, 1] .= row_signs
            A[:, 129] .= -row_signs
            A[:, k - 1] .= row_signs
            A[:, k] .= tiny .* row_signs
            B[1, :] .= ldexp.(col_values, -40)
            B[129, :] .= B[1, :]
            B[k - 1, :] .= tiny .* col_values
            B[k, :] .= col_values
            C = Matrix{Float128}(undef, m, n)
            α = Float128(3) / 2
            expected = [α * (2tiny) * s * b for s in row_signs, b in col_values]
            @test simd!(C, A, B, α, zero128)
            @test C == expected
        end

        @testset "Rounding ties and a distant sticky bit" begin
            half_ulp = ldexp(one128, -113)
            sticky_bit = ldexp(one128, -145)
            A = fill(one128, 1, 3)
            B = [one128 nextfloat(one128) -one128;
                 half_ulp half_ulp -half_ulp;
                 zero128 zero128 -sticky_bit]
            C = Matrix{Float128}(undef, 1, 3)
            @test simd!(C, A, B, one128, zero128)
            @test vec(C) == [one128, nextfloat(nextfloat(one128)), -nextfloat(one128)]
        end

        @testset "The full binary128 exponent range" begin
            tiny = reinterpret(Float128, UInt128(1))
            A = reshape([tiny, -tiny, floatmax(Float128)], 3, 1)
            B = reshape([Float128(0.5), Float128(0.75), Float128(2)], 1, 3)
            C = Matrix{Float128}(undef, 3, 3)
            @test simd!(C, A, B, one128, zero128)
            @test isequal(C[1, 1], zero128)
            @test isequal(C[2, 1], -zero128)
            @test C[1, 2] == tiny
            @test C[2, 3] == -2tiny
            @test isinf(C[3, 3])
        end

        @testset "Declined products leave the destination intact" begin
            A = [one128 zero128; one128 ldexp(one128, -160)]
            B = fill(one128, 2, 3)
            C = fill(Float128(17), 2, 3)
            @test !simd!(C, A, B, one128, zero128)
            @test C == fill(Float128(17), 2, 3)
            A[2, 2] = Float128(Inf)
            @test !simd!(C, A, B, one128, zero128)
            @test C == fill(Float128(17), 2, 3)
        end
    end
end
