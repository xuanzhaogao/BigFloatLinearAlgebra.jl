using BigFloatLinearAlgebra: Float128, GMRESWorkspace, gmres, gmres!, gemv

@testset "Restarted GMRES" begin
    for T in (Float128, BigFloat)
        @testset "$T" begin
            A = T[4 1 0; -1 5 2; 0 -1 6]
            expected = T[2, -1, 3]
            b = gemv(A, expected; threaded=false)
            input_A, input_b = deepcopy(A), deepcopy(b)
            rtol = 64eps(T)
            workspace = GMRESWorkspace(T, 3; restart=2)

            @testset "Restart and iteration limit" begin
                short = gmres(A, b; restart=2, maxiter=1, rtol)
                @test !short.converged
                @test short.iterations == 1
                @test short.residual_norm ≈ LinearAlgebra.norm(b - gemv(A, short.x))
                @test short.residual_norm < LinearAlgebra.norm(b)

                result = gmres(A, b; maxiter=160, rtol, workspace)
                @test result.converged
                @test 2 < result.iterations <= 160
                @test result.residual_norm == LinearAlgebra.norm(b - gemv(A, result.x))
                @test result.residual_norm <= rtol * LinearAlgebra.norm(b)
                @test isapprox(result.x, expected; rtol=4rtol)

                saved = deepcopy(result.x)
                x = copy(expected)
                exact = gmres!(x, A, b; workspace)
                @test exact.x === x
                @test exact.converged && exact.iterations == 0 && iszero(exact.residual_norm)

                x = T[3, 1, 1]
                updated = gmres!(x, A, b; restart=1, maxiter=160, rtol, workspace)
                @test updated.x === x && updated.converged
                @test isapprox(x, expected; rtol=4rtol)
                @test result.x == saved
                @test A == input_A && b == input_b

                unchanged = copy(x)
                limited = gmres!(x, A, b; maxiter=0, rtol=0)
                @test limited.iterations == 0
                @test x == unchanged
                @test limited.residual_norm == LinearAlgebra.norm(b - gemv(A, x))
            end

            @testset "Breakdown and empty or zero right-hand sides" begin
                square = T[3 0; 0 3]
                solved = gmres(square, T[3, 0]; rtol=0, restart=8)
                @test solved.converged && solved.iterations == 1
                @test iszero(solved.residual_norm) && solved.x == T[1, 0]

                unsolved = gmres(zeros(T, 2, 2), T[1, 0])
                @test !unsolved.converged && unsolved.iterations == 1
                @test unsolved.residual_norm == one(T) && unsolved.x == zeros(T, 2)

                singular = T[3 0; 0 0]
                inconsistent = gmres(singular, T[1, 1]; maxiter=6)
                @test !inconsistent.converged
                @test inconsistent.residual_norm ≈ one(T)
                @test inconsistent.residual_norm == LinearAlgebra.norm(T[1, 1] - gemv(singular, inconsistent.x))
                @test maximum(abs, inconsistent.x) <= one(T)

                zero_rhs = gmres(square, zeros(T, 2))
                @test zero_rhs.converged && zero_rhs.iterations == 0 && iszero(zero_rhs.residual_norm)
                nonzero_guess = gmres!(T[2, 0], square, zeros(T, 2); atol=64eps(T))
                @test nonzero_guess.converged && nonzero_guess.iterations == 1
                @test nonzero_guess.residual_norm <= 64eps(T)

                empty_result = gmres(zeros(T, 0, 0), T[])
                @test empty_result.converged && empty_result.iterations == 0
                @test iszero(empty_result.residual_norm) && isempty(empty_result.x)
            end

            @testset "Matrix wrappers and input errors" begin
                triangular = LinearAlgebra.UpperTriangular(A)
                wrapped = gmres(triangular, triangular * expected)
                @test wrapped.converged && isapprox(wrapped.x, expected; rtol=128eps(T))
                transposed = gmres(transpose(A), gemv(transpose(A), expected))
                @test transposed.converged && isapprox(transposed.x, expected; rtol=128eps(T))

                raw = T[4 1; NaN 3]
                symmetric = LinearAlgebra.Symmetric(raw, :U)
                fitted = gmres(symmetric, T[9, 5]; rtol=128eps(T))
                @test fitted.converged && isapprox(fitted.x, T[2, 1]; rtol=128eps(T))
                @test_throws ArgumentError gmres!(view(raw, :, 1), symmetric, T[9, 5])
                @test isequal(raw, T[4 1; NaN 3])

                @test_throws DimensionMismatch gmres(A, T[1, 2])
                @test_throws DimensionMismatch gmres(A[:, 1:2], b)
                @test_throws DimensionMismatch gmres!(zeros(T, 2), A, b)
                @test_throws ArgumentError gmres(A, b; restart=0)
                @test_throws ArgumentError gmres(A, b; maxiter=-1)
                @test_throws ArgumentError gmres(A, b; rtol=-1)
                @test_throws ArgumentError gmres(A, b; atol=Inf)
                @test_throws ArgumentError gmres(A, b; restart=3, workspace)
                @test_throws ArgumentError gmres!(b, A, b)
                storage = fill(T(11), 3)
                repeated = view(storage, Base.StepRangeLen(1, 0, 3))
                @test_throws ArgumentError gmres!(repeated, A, b)
                @test storage == fill(T(11), 3)
            end
        end
    end

    @testset "Working precision" begin
        ambient = precision(BigFloat)
        bits = 179
        A = BigFloat[7 -1; 2 4]
        b = BigFloat[1, 2]
        workspace = GMRESWorkspace(BigFloat, 2; precision=bits)
        result = gmres(A, b; precision=bits, workspace)
        @test result.converged
        @test precision(BigFloat) == ambient
        @test all(value -> precision(value) == bits, result.x)
        @test precision(result.residual_norm) == bits
        @test_throws ArgumentError gmres(A, b; precision=bits + 1, workspace)
        @test_throws ArgumentError gmres(ones(Float128, 1, 1), ones(Float128, 1); precision=128)
    end

    @testset "Scaled norms and rotations" begin
        T = Float128
        for exponent in (-10_000, 10_000)
            scale = ldexp(one(T), exponent)
            A = T[scale 0; 0 scale]
            result = gmres(A, T[1, 1]; rtol=64eps(T))
            @test result.converged && result.iterations == 1
            @test isapprox(result.x, fill(inv(scale), 2); rtol=64eps(T))
        end
    end

    @testset "Relative tolerance with an overflowing right-hand side norm" begin
        T = Float128
        largest = floatmax(T)
        A = T[1 0; 0 1]
        b = T[largest, -largest]
        x = T[0, -largest]
        @test isinf(LinearAlgebra.norm(b))

        strict = gmres!(x, A, b; rtol=T(0.01), maxiter=0)
        @test !strict.converged && strict.residual_norm == largest
        loose = gmres!(x, A, b; rtol=T(0.75), maxiter=0)
        @test loose.converged && loose.residual_norm == largest
    end
end
