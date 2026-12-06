using BigFloatLinearAlgebra: Float128, CGWorkspace, cg, cg!, gemv

@testset "Conjugate gradient" begin
    for T in (Float128, BigFloat)
        @testset "$T" begin
            for triangle in (:U, :L)
                A = T[5 1 0; 1 6 2; 0 2 7]
                stored = copy(A)
                for j in 1:3, i in 1:3
                    if triangle === :U ? i > j : i < j
                        stored[i, j] = T(NaN)
                    end
                end
                S = LinearAlgebra.Symmetric(stored, triangle)
                expected = T[2, -1, 3]
                b = gemv(A, expected; threaded=false)
                input_A, input_b = deepcopy(stored), deepcopy(b)
                rtol = 128eps(T)
                workspace = CGWorkspace(T, 3)

                short = cg(S, b; maxiter=1, rtol, workspace, threaded=false)
                @test !short.converged && short.iterations == 1
                @test short.residual_norm == LinearAlgebra.norm(b - gemv(A, short.x))
                @test short.residual_norm < LinearAlgebra.norm(b)

                result = cg(S, b; rtol, workspace)
                @test result.converged && 1 < result.iterations <= length(b)
                @test result.residual_norm == LinearAlgebra.norm(b - gemv(A, result.x))
                @test result.residual_norm <= rtol * LinearAlgebra.norm(b)
                @test isapprox(result.x, expected; rtol)
                saved = deepcopy(result)

                exact = cg!(copy(expected), S, b; workspace)
                @test exact.converged && exact.iterations == 0 && iszero(exact.residual_norm)
                storage = T[3, 0, 1, 0, 1]
                x = view(storage, 1:2:5)
                updated = cg!(x, transpose(A), b; rtol, workspace)
                @test updated.x === x && updated.converged
                @test isapprox(x, expected; rtol)
                @test result == saved
                @test isequal(stored, input_A) && b == input_b

                x = T[1, 1, 1]
                limited = cg!(x, S, b; maxiter=0)
                @test limited.iterations == 0 && !limited.converged
                @test x == T[1, 1, 1]
                @test limited.residual_norm == LinearAlgebra.norm(b - gemv(A, x))

                @test_throws DimensionMismatch cg(A[:, 1:2], b)
                @test_throws DimensionMismatch cg(S, T[1, 2])
                @test_throws DimensionMismatch cg!(zeros(T, 2), S, b)
                @test_throws ArgumentError cg(S, b; maxiter=-1)
                @test_throws ArgumentError cg(S, b; rtol=-1)
                @test_throws ArgumentError cg(S, b; atol=Inf)
                @test_throws ArgumentError cg!(b, S, b)
                @test_throws ArgumentError cg!(view(stored, :, 1), S, b)
                @test_throws ArgumentError cg(S, b; workspace=CGWorkspace(T, 2))
                @test_throws ArgumentError CGWorkspace(T, -1)
            end

            diagonal = LinearAlgebra.Diagonal(T[2, 2])
            @test_throws ArgumentError cg!(parent(diagonal), diagonal, T[1, 2])
            diagonal_values = T[3, 4]
            tridiagonal = LinearAlgebra.SymTridiagonal(diagonal_values, T[1])
            @test_throws ArgumentError cg!(diagonal_values, tridiagonal, T[1, 2])
            tridiagonal = LinearAlgebra.Tridiagonal(T[1], diagonal_values, T[1])
            @test_throws ArgumentError cg!(diagonal_values, tridiagonal, T[1, 2])
            zero_rhs = cg(diagonal, zeros(T, 2))
            @test zero_rhs.converged && zero_rhs.iterations == 0 && iszero(zero_rhs.residual_norm)
            nonzero_guess = cg!(T[2, 0], diagonal, zeros(T, 2); atol=64eps(T))
            @test nonzero_guess.converged && nonzero_guess.iterations == 1
            @test iszero(nonzero_guess.residual_norm)
            empty = cg(zeros(T, 0, 0), T[])
            @test empty.converged && empty.iterations == 0 && isempty(empty.x)

            for diagonal_entry in (0, -1)
                A = LinearAlgebra.Diagonal(T[diagonal_entry, 2])
                result = cg(A, T[1, 0])
                @test !result.converged && result.iterations == 1
                @test result.x == zeros(T, 2) && result.residual_norm == one(T)
            end
        end
    end

    @testset "Working precision" begin
        ambient = precision(BigFloat)
        bits = 179
        A = BigFloat[7 1; 1 4]
        b = BigFloat[1, 2]
        workspace = CGWorkspace(BigFloat, 2; precision=bits)
        result = cg(A, b; precision=bits, workspace)
        @test result.converged
        @test precision(BigFloat) == ambient
        @test all(value -> precision(value) == bits, result.x)
        @test precision(result.residual_norm) == bits
        @test_throws ArgumentError cg(A, b; precision=bits + 1, workspace)
        @test_throws ArgumentError cg(ones(Float128, 1, 1), ones(Float128, 1); precision=128)
    end

    @testset "Float128 exponent range" begin
        T = Float128
        for exponent in (-10_000, 10_000)
            scale = ldexp(one(T), exponent)
            A = T[2 0; 0 2]
            b = T[scale, scale]
            result = cg(A, b; rtol=64eps(T))
            @test result.converged && result.iterations == 1
            @test isapprox(result.x, b / 2; rtol=64eps(T))
            @test result.residual_norm <= 64eps(T) * LinearAlgebra.norm(b)
        end

        scale = ldexp(one(T), -8245)
        A = T[1 0; 0 2]
        b = fill(scale, 2)
        result = cg(A, b)
        @test result.converged && result.iterations == 2
        @test all(isapprox(actual, expected; rtol=64eps(T)) for (actual, expected) in zip(result.x, T[scale, scale / 2]))

        diagonal = T(0.625) * floatmin(T)
        A = T[diagonal 0; 0 diagonal]
        b = T[2, 2]
        result = cg(A, b)
        @test result.converged && result.iterations == 1
        @test all(value -> isapprox(value, T(2) / diagonal; rtol=64eps(T)), result.x)
    end
end
