@testset "GEMM and GEMV" begin
    for T in (Float128, BigFloat)
        @testset "$T" begin
            A = T[1 2 3; 4 5 6]
            B = T[7 8; 9 10; 11 12]
            Aᵀ = copy(transpose(A))
            Bᵀ = copy(transpose(B))
            C = fill(T(3), 2, 2)
            product = T[58 64; 139 154]
            x = T[1, -2, 3]
            @test gemm(A, B; algorithm=:scalar) == product
            @test gemm(A, B; α=2, algorithm=:scalar) == 2product
            @test gemm!(C, transpose(Aᵀ), adjoint(Bᵀ), 2, -1; algorithm=:scalar) === C
            @test C == 2product .- 3
            transposed_output = transpose(Matrix{T}(undef, 2, 2))
            @test gemm!(transposed_output, A, B) === transposed_output
            @test transposed_output == product
            @test gemv(A, x) == T[6, 12]
            @test gemv(A, x; α=2) == T[12, 24]
            y = T[9, 10]
            @test gemv!(y, transpose(Aᵀ), x, 2, -1) === y
            @test y == T[3, 14]

            Aparent = zeros(T, 4, 3)
            Aview = @view Aparent[1:2:4, :]
            Aview .= A
            Bparent = zeros(T, 6, 2)
            Bview = @view Bparent[6:-2:2, :]
            Bview .= B
            Cparent = fill(T(-1), 5, 4)
            Cview = @view Cparent[1:2:3, 2:2:4]
            @test gemm!(Cview, Aview, Bview) === Cview
            @test Cview == product
            @test Cparent[2:2:4, :] == fill(T(-1), 2, 4)
            xparent = T[-1, 3, -1, -2, -1, 1]
            yparent = fill(T(-1), 5)
            @test gemv!(@view(yparent[1:2:3]), Aview, @view(xparent[6:-2:2])) == T[6, 12]
            @test yparent == T[6, -1, 12, -1, -1]

            @test gemm!(Matrix{T}(undef, 2, 2), A, B) == product
            @test gemv!(Vector{T}(undef, 2), A, x) == T[6, 12]
            @test gemv!(fill(T(NaN), 2), transpose(Aᵀ), x; threaded=false) == T[6, 12]
            @test gemm!(copy(C), Matrix{T}(undef, 2, 3), Matrix{T}(undef, 3, 2), 0, 2) == 2C
            @test gemv!(copy(y), Matrix{T}(undef, 2, 3), Vector{T}(undef, 3), 0, 2) == 2y
            @test gemm!(copy(C), Matrix{T}(undef, 2, 0), Matrix{T}(undef, 0, 2), T(Inf), 2) == 2C
            @test gemv!(copy(y), Matrix{T}(undef, 2, 0), T[], T(Inf), 2) == 2y
            @test gemm!(Matrix{T}(undef, 2, 2), A, B, 0, 0) == zeros(T, 2, 2)
            @test gemv!(Vector{T}(undef, 2), A, x, 0, 0) == zeros(T, 2)
            @test size(gemm(Matrix{T}(undef, 0, 3), B)) == (0, 2)
            @test isempty(gemv(Matrix{T}(undef, 0, 3), x))

            @test_throws DimensionMismatch gemm(A, A)
            @test_throws DimensionMismatch gemm!(zeros(T, 2, 3), A, B)
            @test_throws DimensionMismatch gemv(A, zeros(T, 2))
            @test_throws DimensionMismatch gemv!(zeros(T, 3), A, x)
            @test_throws ArgumentError gemm!(C, C, C)
            @test_throws ArgumentError gemm!(transpose(C), C, C)
            @test_throws ArgumentError gemv!(y, C, y)
            @test_throws ArgumentError gemv!(@view(C[:, 1]), C, y)
            @test_throws ArgumentError gemm(A, B; algorithm=:unknown)

            Athread = reshape(T.(mod.(1:1056, 19) .- 9), 32, 33)
            Bthread = reshape(T.(mod.(1:1089, 23) .- 11), 33, 33)
            threaded_product = gemm(Athread, Bthread; threaded=true, algorithm=:scalar)
            @test threaded_product == gemm(Athread, Bthread; threaded=false, algorithm=:scalar)
            @test threaded_product == Athread * Bthread
            Athread = repeat(Athread, 128, 1)
            xthread = Bthread[:, 1]
            @test gemv(Athread, xthread; threaded=true) == gemv(Athread, xthread; threaded=false)
        end
    end

    @testset "BigFloat working precision and scratch ownership" begin
        p = 173
        x = BigFloat("0.123456789012345678901234567890123456789"; precision=301)
        A = fill(x, 35, 33)
        B = reshape(BigFloat.(1:1089), 33, 33)
        workspace = GemmWorkspace(BigFloat; precision=p)
        C = fill(x, 35, 33)
        @test gemm!(C, A, B, 2, 3; precision=p, workspace, threaded=true) === C
        @test all(v -> precision(v) == p, C)
        @test all(v -> v === x, A)
        @test precision(x) == 301
        @test x == BigFloat("0.123456789012345678901234567890123456789"; precision=301)
        saved = copy(C)
        @test gemm!(C, A, B, -2, 0; precision=p, workspace, threaded=true) === C
        @test all(saved .> 0)
        @test all(C .< 0)
        expected = (2sum(B[:, 1]) + 3) * x
        @test abs(saved[1, 1] - expected) <= abs(expected) * BigFloat(2)^(-165)
        @test_throws ArgumentError gemm!(C, A, B; precision=p+1, workspace)
        @test_throws ArgumentError gemm(A, B; precision=0)
        @test precision(gemv(A, B[:, 1]; precision=91)[1]) == 91
        @test precision(gemm(A, B)[1]) == precision(BigFloat)
        y = Vector{BigFloat}(undef, size(A, 1))
        @test gemv!(y, A, B[:, 1]; precision=p, workspace) === y
        @test y == gemv(A, B[:, 1]; precision=p, workspace)
        @test_throws ArgumentError gemv(A, B[:, 1]; precision=91, workspace)

        ones_and_small = BigFloat[1 BigFloat(2)^(-40)]
        @test setrounding(BigFloat, RoundDown) do
            only(gemv(ones_and_small, BigFloat[1, 1]; precision=24)) == 1
        end
        @test setrounding(BigFloat, RoundUp) do
            only(gemv(ones_and_small, BigFloat[1, 1]; precision=24)) > 1
        end

        large = fill(BigFloat(256), 32, 33)
        previous = Base.MPFR.get_emax()
        try
            Base.MPFR.set_emax!(10)
            @test all(isinf, gemm(large, transpose(large); precision=p, threaded=true))
            @test Base.MPFR.get_emax() == 10
        finally
            Base.MPFR.set_emax!(previous)
        end
    end
end
