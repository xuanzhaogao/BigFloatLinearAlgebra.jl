@testset "Symmetric eigensolver" begin
    @testset "Dense matrices at $bits bits" for (T, bits) in ((Float128, 113), (BigFloat, 181))
        setprecision(BigFloat, 256) do
            A = T[6 2 1 3; 2 -4 4 0; 1 4 1 2; 3 0 2 4]
            original = copy(A)
            tol = T(2)^(-bits + 10)
            E = HP.eigen(A; precision=bits)
            @test E isa LinearAlgebra.Eigen
            @test eltype(E.values) === eltype(E.vectors) === T
            @test issorted(E.values)
            @test LinearAlgebra.norm(A * E.vectors - E.vectors * LinearAlgebra.Diagonal(E.values)) <=
                  tol * LinearAlgebra.norm(A)
            @test LinearAlgebra.norm(E.vectors' * E.vectors - LinearAlgebra.I) <= tol
            @test LinearAlgebra.norm(A - E.vectors * LinearAlgebra.Diagonal(E.values) * E.vectors') <=
                  tol * LinearAlgebra.norm(A)
            @test isapprox(HP.eigvals(A; precision=bits), E.values; rtol=tol)
            @test A == original
            @test Base.precision(BigFloat) == 256
            if T === BigFloat
                @test all(x -> Base.precision(x) == bits, E.values)
                @test all(x -> Base.precision(x) == bits, E.vectors)
                @test all(x -> Base.precision(x) == bits, HP.eigvals(A; precision=bits))
            end

            @testset "Stored $uplo triangle" for uplo in (:L, :U)
                data = Matrix{T}(undef, size(A))
                for j in axes(A, 2), i in (uplo === :L ? (j:size(A, 1)) : (1:j))
                    data[i, j] = A[i, j]
                end
                wrapped = LinearAlgebra.Symmetric(data, uplo)
                @test HP.eigvals(wrapped; precision=bits) ≈ E.values rtol=tol
                @test data[1, 1] == A[1, 1]
                ignored = uplo === :L ? (1, 2) : (2, 1)
                data[ignored...] = T(NaN)
                result = HP.eigen!(wrapped; precision=bits)
                @test isnan(data[ignored...])
                @test result.values ≈ E.values rtol=tol
                @test LinearAlgebra.norm(A * result.vectors -
                      result.vectors * LinearAlgebra.Diagonal(result.values)) <=
                      tol * LinearAlgebra.norm(A)
            end

            raw = fill(T(0), 8, 8)
            strided = view(raw, 1:2:7, 1:2:7)
            copyto!(strided, A)
            @test HP.eigvals!(strided; precision=bits) ≈ E.values rtol=tol
            @test all(iszero, view(raw, 2:2:8, :))
            repeated_storage = view(fill(T(2), 2, 2), Base.StepRangeLen(1, 0, 2), :)
            @test_throws ArgumentError HP.eigen!(repeated_storage; precision=bits)

            repeated = T[3 1 1; 1 3 1; 1 1 3]
            R = HP.eigen(repeated; precision=bits)
            @test R.values ≈ T[2, 2, 5] rtol=tol
            @test LinearAlgebra.norm(R.vectors' * R.vectors - LinearAlgebra.I) <= tol
            @test HP.eigvals(repeated; precision=bits, sortby=-) ≈ T[5, 2, 2] rtol=tol
            D = HP.eigen(T[3 0 0; 0 2 0; 0 0 1]; precision=bits)
            @test D.values == T[1, 2, 3]
            @test D.vectors == T[0 0 1; 0 1 0; 1 0 0]
            @test isempty(HP.eigvals(zeros(T, 0, 0); precision=bits))
            @test size(HP.eigen(zeros(T, 0, 0); precision=bits).vectors) == (0, 0)
            @test HP.eigen(reshape(T[-3], 1, 1); precision=bits).values == T[-3]

            @test_throws DimensionMismatch HP.eigen(zeros(T, 2, 3); precision=bits)
            invalid = T[1 2; 3 4]
            @test_throws ArgumentError HP.eigvals!(invalid; precision=bits)
            @test invalid == T[1 2; 3 4]
            @test_throws ArgumentError HP.eigen(LinearAlgebra.Symmetric(T[1 Inf; 0 2]); precision=bits)
            @test_throws ArgumentError HP.eigvals(A; precision=0)
        end
    end

    @testset "Direct tridiagonals at $bits bits" for (T, bits) in ((Float128, 113), (BigFloat, 181))
        d = T[2, 3, 0, 3]
        e = T[1, 0, 2, NaN]
        S = LinearAlgebra.SymTridiagonal(d, e)
        tol = T(2)^(-bits + 10)
        M = Matrix(S)
        E = HP.eigen(S; precision=bits)
        @test E.values ≈ HP.eigvals(M; precision=bits) rtol=tol
        @test LinearAlgebra.norm(S * E.vectors - E.vectors * LinearAlgebra.Diagonal(E.values)) <=
              tol * LinearAlgebra.norm(M)
        @test LinearAlgebra.norm(E.vectors' * E.vectors - LinearAlgebra.I) <= tol
        @test d == T[2, 3, 0, 3]
        @test isequal(e, T[1, 0, 2, NaN])
        @test HP.eigen!(S; precision=bits).values ≈ E.values rtol=tol
        @test HP.eigvals!(LinearAlgebra.SymTridiagonal(T[2, 3, 0, 3], T[1, 0, 2, NaN]);
                          precision=bits) ≈ E.values rtol=tol
        @test isnan(e[4])

        storage = T[2, 3, 1, 4]
        alias = LinearAlgebra.SymTridiagonal(view(storage, 1:3), view(storage, 2:3))
        @test_throws ArgumentError HP.eigen!(alias; precision=bits)
        @test storage == T[2, 3, 1, 4]
        @test HP.eigen(alias; precision=bits).values ≈ HP.eigvals(Matrix(alias); precision=bits) rtol=tol
        @test isempty(HP.eigvals!(LinearAlgebra.SymTridiagonal(T[], T[]); precision=bits))
        @test size(HP.eigen(LinearAlgebra.SymTridiagonal(T[], T[]); precision=bits).vectors) == (0, 0)
        duplicate = view(T[2, 3, 4], Base.StepRangeLen(1, 0, 3))
        offdiag = view(T[1, 1], Base.StepRangeLen(1, 1, 2))
        @test_throws ArgumentError HP.eigvals!(LinearAlgebra.SymTridiagonal(duplicate, offdiag);
                                              precision=bits)
        split = ldexp(one(T), -div(3 * bits, 4))
        clustered = LinearAlgebra.SymTridiagonal(T[1, 1, 3], T[split, 0])
        @test HP.eigvals(clustered; precision=bits) == [one(T) - split, one(T) + split, T(3)]

        tiny = ldexp(one(T), -2 * bits)
        coupling = tiny^2
        mixed = LinearAlgebra.SymTridiagonal(T[1, 2, tiny, tiny], T[0.25, coupling, tiny / 4])
        values_only = HP.eigvals(mixed; precision=bits)
        values_and_vectors = HP.eigen(mixed; precision=bits).values
        @test values_only[1:2] ≈ T[3 * tiny / 4, 5 * tiny / 4] rtol=tol
        @test all(isapprox.(values_only, values_and_vectors; rtol=tol))
    end

    @testset "Caller-owned BigFloat values" begin
        x = BigFloat(2; precision=181)
        raw = fill(x, 4, 4)
        E = HP.eigen!(LinearAlgebra.Symmetric(raw, :L); precision=181)
        @test x == 2
        @test raw[1, 2] === x
        @test E.values ≈ BigFloat[0, 0, 0, 8] rtol=big"1e-50"
    end

    @testset "Tridiagonal scaling at Float128 extremes" begin
        tiny = ldexp(one(Float128), -10000)
        isolated = LinearAlgebra.SymTridiagonal(Float128[1, 0, 0], Float128[0, tiny])
        @test HP.eigvals(isolated) == HP.eigen(isolated).values == [-tiny, tiny, one(Float128)]

        subnormal = nextfloat(zero(Float128))
        disconnected = LinearAlgebra.SymTridiagonal(Float128[1, 0, 0, 0], Float128[0, subnormal, subnormal])
        @test HP.eigvals(disconnected) == Float128[-subnormal, 0, subnormal, 1]
        @test HP.eigen(disconnected).values == Float128[-subnormal, 0, subnormal, 1]
        for scale in (ldexp(one(Float128), 16381), ldexp(one(Float128), -16380))
            S = LinearAlgebra.SymTridiagonal(Float128[1, 2, 3] .* scale, Float128[1, -1] .* scale)
            E = HP.eigen(S)
            scaled = LinearAlgebra.SymTridiagonal(Float128[1, 2, 3], Float128[1, -1])
            @test LinearAlgebra.norm(scaled * E.vectors -
                  E.vectors * LinearAlgebra.Diagonal(E.values ./ scale)) <= 64 * eps(Float128)
            @test HP.eigvals(S) ./ scale ≈ E.values ./ scale rtol=64 * eps(Float128)
            A = Float128[1 1 -1; 1 2 0; -1 0 3] .* scale
            key(x) = abs(x / scale - 3)
            @test issorted(HP.eigvals(A; sortby=key); by=key)
            @test issorted(HP.eigen(A; sortby=key).values; by=key)
        end
    end
end
