using BigFloatLinearAlgebra: Float128
@testset "working precision" begin
    @test HP._working_precision(BigFloat, 257) === 257
    @test_throws ArgumentError HP._working_precision(BigFloat, 0)
    @test HP._working_precision(Float128, 113) === 113
    @test_throws ArgumentError HP._working_precision(Float128, 128)
    before = precision(BigFloat)
    @test HP._with_precision(() -> precision(BigFloat(1)), BigFloat, 333) == 333
    @test precision(BigFloat) == before
end
