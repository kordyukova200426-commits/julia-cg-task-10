using LinearAlgebra
using Printf
using Random
using SparseArrays
using Statistics

include(joinpath(@__DIR__, "src", "solvers.jl"))

const N = 1000
const KAPPA = 1e4
const SEED = 10
const RTOL = 1e-8
const REPEATS = 7

function model_matrices(rng)
    Q = Matrix(qr(randn(rng, N, N)).Q)
    uniform = range(1.0, KAPPA; length=N)
    clustered = vcat(range(1.0, 1.005; length=250),
                     range(499.75, 500.25; length=250),
                     range(2999.75, 3000.25; length=250),
                     range(9999.5, KAPPA; length=250))
    A_uniform = Symmetric(Q * Diagonal(uniform) * Q')
    A_clustered = Symmetric(Q * Diagonal(clustered) * Q')

    # Grid for -Δ with homogeneous Dirichlet conditions. Set h_x = 1
    # and choose 1/h_y² analytically from the extreme eigenvalues.
    nx, ny = 200, 5
    spectrum_1d(n) = [4 * sinpi(j / (2 * (n + 1)))^2 for j in 1:n]
    sx, sy = spectrum_1d(nx), spectrum_1d(ny)
    weight_y = (last(sx) - KAPPA * first(sx)) / (KAPPA * first(sy) - last(sy))
    @assert nx * ny == N && weight_y > 0
    stencil(n) = spdiagm(-1 => fill(-1.0, n - 1), 0 => fill(2.0, n),
                         1 => fill(-1.0, n - 1))
    A_laplace = kron(spdiagm(0 => ones(ny)), stencil(nx)) +
                weight_y * kron(stencil(ny), spdiagm(0 => ones(nx)))

    return ("uniform" => A_uniform, "clustered" => A_clustered,
            "laplace" => A_laplace), weight_y
end

function timed_solve(build, A, b)
    t0 = time_ns()
    M = build(A)
    t1 = time_ns()
    solution = cg(A, b; M, rtol=RTOL)
    t2 = time_ns()
    return (; M, solution, build_ms=(t1 - t0) / 1e6,
             solve_ms=(t2 - t1) / 1e6, total_ms=(t2 - t0) / 1e6)
end

function experiment(output)
    BLAS.set_num_threads(1)
    rng = MersenneTwister(SEED)
    matrices, weight_y = model_matrices(rng)
    b = randn(rng, N)
    methods = ("CG" => (_ -> nothing),
               "Jacobi" => (A -> Jacobi(inv.(Vector(diag(A))))),
               "IC" => incomplete_cholesky)
    mkpath(output)
    open(joinpath(output, "spectra.csv"), "w") do io
        println(io, "matrix,index,eigenvalue")
        for (name, A) in matrices
            eigenvalues = eigvals(Symmetric(Matrix(A)))
            kappa = last(eigenvalues) / first(eigenvalues)
            @assert issymmetric(A) && first(eigenvalues) > 0
            @assert isapprox(kappa, KAPPA; rtol=1e-8)
            for (index, value) in pairs(eigenvalues)
                println(io, name, ',', index, ',', value)
            end
            @printf("%-10s λmin=%.6g  λmax=%.6g  κ₂=%.6f\n",
                    name, first(eigenvalues), last(eigenvalues), kappa)
        end
    end

    open(joinpath(output, "summary.csv"), "w") do summary
        println(summary, "matrix,method,iterations,true_residual,setup_ms,solve_ms,total_ms,ic_shift,ic_nnz")
        open(joinpath(output, "residuals.csv"), "w") do residuals
            println(residuals, "matrix,method,iteration,relative_residual,cg_bound")
            rho = (sqrt(KAPPA) - 1) / (sqrt(KAPPA) + 1)
            for (name, A) in matrices
                # Прогрев компиляции и чередование методов для замеров.
                for (_, build) in methods
                    timed_solve(build, A, b)
                end
                measurements = [[timed_solve(build, A, b) for (_, build) in methods]
                                for _ in 1:REPEATS]
                for (index, (method, _)) in pairs(methods)
                    runs = [measurement[index] for measurement in measurements]
                    result = first(runs)
                    @assert all(run -> run.solution.true_residual <= RTOL, runs)
                    history = result.solution.history
                    iterations = length(history) - 1
                    setup_ms = median(run.build_ms for run in runs)
                    solve_ms = median(run.solve_ms for run in runs)
                    total_ms = median(run.total_ms for run in runs)
                    shift = method == "IC" ? result.M.shift : ""
                    nonzeros_L = method == "IC" ? nnz(parent(result.M.lower)) : ""
                    println(summary, join((name, method, iterations, result.solution.true_residual,
                                           setup_ms, solve_ms, total_ms, shift, nonzeros_L), ','))
                    for (i, residual) in pairs(history)
                        k = i - 1
                        bound = method == "CG" ? 2 * sqrt(KAPPA) * rho^k : ""
                        println(residuals, join((name, method, k, residual, bound), ','))
                    end
                    @printf("%-10s %-6s %4d ит.  %8.3f мс  ‖b − Ax‖/‖b‖=%.3e\n",
                            name, method, iterations, total_ms, result.solution.true_residual)
                end
            end
        end
    end
    @printf("1/h_y² = %.10f, h_y/h_x = %.6f\n", weight_y, inv(sqrt(weight_y)))
    println("Julia ", VERSION, ", ", Sys.ARCH, ", BLAS: ", BLAS.get_config())
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    experiment(isempty(ARGS) ? joinpath(@__DIR__, "results") : only(ARGS))
end
