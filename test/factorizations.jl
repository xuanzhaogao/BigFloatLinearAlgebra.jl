@testset "Dense factorizations and solves" begin
    LA = LinearAlgebra
    HP = BigFloatLinearAlgebra

    for T in (BigFloat, HP.Float128)
        @testset "$T" begin
            tol = 256eps(T)

            @testset "Blocked pivoted LU" begin
                A = T[0 2 1 0; 1 0 4 1; 6 0 2 3; 2 3 0 2]
                original = copy(A)
                F = HP.lu(A; blocksize=2)
                L, U, p = F
                @test A == original
                @test p[1] == 3
                @test L * U ≈ A[p, :] rtol=tol

                X = T[1 1; 2 -4; -3 2; 4 3]
                B = A * X
                @test F \ B ≈ X rtol=tol
                @test F \ B[:, 1] ≈ X[:, 1] rtol=tol
                out = similar(B)
                @test LA.ldiv!(out, F, B) === out
                @test out ≈ X rtol=tol
                @test LA.ldiv!(F, B) === B
                @test B ≈ X rtol=tol

                for rectangular in (A[:, 1:2], A[1:2, :])
                    G = HP.lu(rectangular; blocksize=1)
                    @test G.L * G.U ≈ rectangular[G.p, :] rtol=tol
                end
                storage = fill(T(-11), 8, 8)
                V = view(storage, 1:2:8, 1:2:8)
                V .= A
                G = HP.lu!(V; blocksize=2)
                @test G.factors === V
                @test G.L * G.U ≈ A[G.p, :] rtol=tol
                @test all(==(T(-11)), storage[2:2:8, :])

                singular = T[1 2; 2 4]
                @test_throws LA.SingularException HP.lu(singular; blocksize=1)
                Fbad = HP.lu(singular; check=false, blocksize=1)
                @test !LA.issuccess(Fbad)
                @test LA.issuccess(Fbad; allowsingular=true)
                @test Fbad.L * Fbad.U ≈ singular[Fbad.p, :] rtol=tol
                @test_throws LA.SingularException Fbad \ T[1, 2]

                repeated = view(T[2 3; 4 5], Base.StepRangeLen(1, 0, 2), :)
                @test_throws ArgumentError HP.lu!(repeated)
            end

            @testset "Compact Householder QR" begin
                A = T[1 1; 1 0; 0 1; 1 -1]
                saved = copy(A)
                F = HP.qr(A; blocksize=1)
                @test A == saved
                @test F.Q * F.R ≈ A rtol=tol
                Q = Matrix(F.Q)
                @test Q' * Q ≈ Matrix{T}(LA.I, 2, 2) rtol=tol
                B = T[2 0; 1 2; 4 1; 1 1]
                X = F \ B
                @test size(X) == (2, 2)
                @test LA.norm(A' * (A * X - B)) <= tol * LA.norm(B)
                @test F \ B[:, 1] ≈ X[:, 1] rtol=tol
                Y = similar(X)
                @test LA.ldiv!(Y, F, B) === Y
                @test Y ≈ X rtol=tol
                @test LA.ldiv!(F, copy(B))[1:2, :] ≈ X rtol=tol

                wide = copy(transpose(A))
                G = HP.qr!(wide; blocksize=1)
                @test G.factors === wide
                @test G.Q * G.R ≈ A' rtol=tol
                v = T[2, 1]
                y = G \ v
                @test A' * y ≈ v rtol=tol
                @test y ≈ A * ((A' * A) \ v) rtol=tol
                out = similar(y)
                @test LA.ldiv!(out, G, v) === out
                @test out ≈ y rtol=tol

                three_cols = hcat(A, T[1, -2, 3, 1])
                H = HP.qr(three_cols; blocksize=2)
                @test H.Q * H.R ≈ three_cols rtol=tol
                Q = Matrix(H.Q)
                @test Q' * Q ≈ Matrix{T}(LA.I, 3, 3) rtol=tol
            end

            @testset "Blocked Cholesky" begin
                X = T[2 0 0 0; 1 2 0 0; 3 1 1 0; 0 1 1 2]
                A = X * X'
                @test HP.cholesky(A; blocksize=1).L ≈ X rtol=tol
                for uplo in (:L, :U)
                    storage = Matrix{T}(undef, size(A)...)
                    for j in axes(A, 2), i in axes(A, 1)
                        if uplo == :L ? i >= j : i <= j
                            storage[i, j] = A[i, j]
                        end
                    end
                    view_of_storage = view(storage, :, :)
                    @test HP.cholesky(LA.Symmetric(view_of_storage, uplo); blocksize=2).L ≈ X rtol=tol
                    F = HP.cholesky!(LA.Symmetric(storage, uplo); blocksize=2)
                    @test F.factors === storage
                    @test F.L * F.U ≈ A rtol=tol
                    L, U = F
                    @test L * U ≈ A rtol=tol
                    @test Matrix(F) ≈ A rtol=tol
                    @test if isbitstype(T)
                        true
                    else
                        !isassigned(storage, (uplo == :L ? (1, 2) : (2, 1))...)
                    end
                    B = T[1 2; 3 4; 2 1; 1 2]
                    @test A * (F \ B) ≈ B rtol=tol
                    rhs = copy(B)
                    @test LA.ldiv!(F, rhs) === rhs
                    @test A * rhs ≈ B rtol=tol
                end
                bad = T[1 0; 0 -1]
                @test_throws LA.PosDefException HP.cholesky(bad)
                G = HP.cholesky(bad; check=false)
                @test !LA.issuccess(G)
                @test_throws LA.PosDefException G \ T[1, 2]
                @test_throws LA.PosDefException HP.cholesky(T[1 2; 0 1])
                @test_throws DimensionMismatch HP.cholesky(T[1 2])
            end

            @testset "Singular value decomposition" begin
                A = T[3 0; 0 0; 4 0]
                original = copy(A)
                F = HP.svd(A)
                @test A == original
                @test F.U * LA.Diagonal(F.S) * F.Vt ≈ A rtol=tol
                @test Matrix(F) ≈ A rtol=tol
                @test F.S ≈ T[5, 0] rtol=tol
                @test HP.svdvals(A) ≈ F.S rtol=tol
                @test F \ T[3, 0, 4] ≈ T[1, 0] rtol=tol
                @test F \ A ≈ T[1 0; 0 0] rtol=tol

                W = HP.svd!(copy(transpose(A)); full=true)
                @test size(W.U) == (2, 2)
                @test size(W.Vt) == (3, 3)
                @test W.U * LA.Diagonal(W.S) * W.Vt[1:2, :] ≈ A' rtol=tol
                @test Matrix(W) ≈ A' rtol=tol
                @test A' * (W \ T[5, 0]) ≈ T[5, 0] rtol=tol

                E = HP.svd(Matrix{T}(undef, 0, 3); full=true)
                @test size(E.U) == (0, 0)
                @test size(E.Vt) == (3, 3)
                @test isempty(E.S)
                @test size(Matrix(E)) == (0, 3)
                @test isempty(HP.svdvals(Matrix{T}(undef, 3, 0)))
            end

            @testset "TRSM" begin
                raw = T[2 7 1; 3 4 2; 2 1 5]
                X = T[1 -2; 3 -4; 5 5]
                for A in (LA.LowerTriangular(raw), LA.UnitLowerTriangular(raw),
                          LA.UpperTriangular(raw), LA.UnitUpperTriangular(raw),
                          transpose(LA.LowerTriangular(raw)))
                    B = A * X
                    scaled = copy(B)
                    @test HP.trsm!(A, scaled, 2) === scaled
                    @test scaled ≈ 2X rtol=tol
                    v = B[:, 1]
                    @test HP.trsm!(A, v; threaded=false) === v
                    @test v ≈ X[:, 1] rtol=tol
                end
                zero_rhs = Matrix{T}(undef, 3, 2)
                singular = LA.LowerTriangular(fill(T(0), 3, 3))
                @test HP.trsm!(singular, zero_rhs, 0) === zero_rhs
                @test all(iszero, zero_rhs)
                @test_throws LA.SingularException HP.trsm!(singular, copy(X))
                @test_throws DimensionMismatch HP.trsm!(singular, T[1, 2])
                @test_throws ArgumentError HP.trsm!(LA.LowerTriangular(raw), raw)
                repeated = view(T[1, 2, 3], Base.StepRangeLen(1, 0, 3))
                @test_throws ArgumentError HP.trsm!(LA.LowerTriangular(raw), repeated)
            end

            @testset "SYRK only writes its chosen triangle" begin
                A = T[1 2; 3 4; 1 3; -2 2]
                for uplo in (:L, :U)
                    storage = fill(T(-40), 4, 4)
                    C = LA.Symmetric(storage, uplo)
                    before = Matrix(C)
                    @test HP.syrk!(C, A, 2, 3; blocksize=2) === C
                    @test Matrix(C) ≈ 2(A * A') + 3before rtol=tol
                    @test (uplo == :L ? storage[1, 2] : storage[2, 1]) == -40

                    raw = Matrix{T}(undef, 4, 4)
                    @test HP.syrk!(raw, A; uplo, blocksize=2) === raw
                    @test Matrix(LA.Symmetric(raw, uplo)) ≈ A * A' rtol=tol
                end
                raw = fill(T(7), 4, 4)
                @test HP.syrk!(raw, similar(A, 4, 0), T(Inf), 3; blocksize=2) === raw
                @test Matrix(LA.Symmetric(raw, :L)) == fill(T(21), 4, 4)
                Atrans = transpose(Matrix(transpose(A)))
                @test HP.syrk!(transpose(raw), Atrans; blocksize=2) == transpose(raw)
                @test Matrix(LA.Symmetric(transpose(raw), :L)) ≈ A * A' rtol=tol
                @test_throws DimensionMismatch HP.syrk!(fill(T(0), 2, 2), A)
                @test_throws ArgumentError HP.syrk!(raw, raw)
                @test_throws ArgumentError HP.syrk!(fill(T(0), 4, 4), A; algorithm=:invalid)
                @test_throws ArgumentError HP.syrk!(fill(T(0), 4, 4), A; workspace=1)
            end
        end
    end

    @testset "Float128 Householder normalization near overflow" begin
        T = HP.Float128
        s = ldexp(one(T), 16383)
        A = T[s 0; s/4 1; s/4 0]
        for blocksize in (32, 1)
            F = blocksize == 32 ? HP.qr(A) : HP.qr(A; blocksize)
            @test all(isfinite, F.factors)
            @test all(isfinite, F.τ)
            recovered = Matrix(F.Q) * F.R
            @test recovered[:, 1] ./ s ≈ A[:, 1] ./ s rtol=256eps(T)
            @test recovered[:, 2] ≈ A[:, 2] rtol=256eps(T)
        end
    end

    @testset "Working precision follows each factorization" begin
        A = BigFloat[3 1; 2 4]
        B = BigFloat[1, 1]
        F = HP.lu(A; precision=192, blocksize=1)
        Q = HP.qr(A; precision=160)
        C = HP.cholesky(BigFloat[4 1; 1 3]; precision=224, blocksize=1)
        S = HP.svd(A; precision=176)
        @test all(==(192), precision.(F.factors))
        @test all(==(176), precision.(S.S))
        setprecision(BigFloat, 48) do
            @test all(==(192), precision.(F \ B))
            @test all(==(160), precision.(Q \ B))
            @test all(==(224), precision.(C \ B))
            @test all(==(176), precision.(S \ B))
            @test all(==(192), precision.(LA.ldiv!(F, copy(B))))
            @test all(==(192), precision.(HP.trsm!(LA.UpperTriangular(A), copy(B); precision=192)))
            @test all(==(192), precision.(HP.svdvals(A; precision=192)))
            @test precision(BigFloat) == 48
        end
        R = LA.UpperTriangular(fill(BigFloat(2), 16, 16))
        rhs = fill(BigFloat(3), 16, 3)
        HP.trsm!(R, rhs; precision=144)
        @test all(==(144), precision.(rhs))
        @test_throws ArgumentError HP.lu(HP.Float128[1;;]; precision=64)
    end
end
