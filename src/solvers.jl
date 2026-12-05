using LinearAlgebra
using SparseArrays

struct Jacobi
    inverse_diagonal::Vector{Float64}
end

struct IncompleteCholesky
    lower::LowerTriangular{Float64,SparseMatrixCSC{Float64,Int}}
    shift::Float64
end

apply_preconditioner!(z, ::Nothing, r) = copyto!(z, r)
apply_preconditioner!(z, M::Jacobi, r) = (z .= M.inverse_diagonal .* r)

function apply_preconditioner!(z, M::IncompleteCholesky, r)
    copyto!(z, r)
    ldiv!(M.lower, z)
    ldiv!(M.lower', z)
    return z
end

"""
    cg(A, b; M=nothing, rtol=1e-8, maxiter=5 * length(b))

CG for a symmetric positive definite A, or PCG when M is supplied.
The history starts at iteration zero. The final residual is also recomputed
from the returned iterate to check the recursive stopping criterion.
"""
function cg(A, b; M=nothing, rtol=1e-8, maxiter=5 * length(b))
    x = zeros(length(b))
    r = copy(b)
    bnorm = norm(b)
    history = Float64[iszero(bnorm) ? 0.0 : 1.0]
    if history[end] <= rtol
        return (; x, history, true_residual=history[end])
    end

    z = similar(r)
    apply_preconditioner!(z, M, r)
    p = copy(z)
    Ap = similar(p)
    rz = dot(r, z)

    for _ in 1:maxiter
        mul!(Ap, A, p)
        pAp = dot(p, Ap)
        pAp > 0 && rz > 0 || error("CG требует положительной определённости A и M")
        alpha = rz / pAp
        @. x += alpha * p
        @. r -= alpha * Ap
        push!(history, norm(r) / bnorm)
        history[end] <= rtol && break

        apply_preconditioner!(z, M, r)
        rz_next = dot(r, z)
        beta = rz_next / rz
        @. p = z + beta * p
        rz = rz_next
    end

    return (; x, history, true_residual=norm(b - A * x) / bnorm)
end

# The rows contain the retained strict lower triangle, in increasing column order.
function ic_pattern(A::Symmetric{Float64,Matrix{Float64}}, diagonal, drop)
    n = length(diagonal)
    columns = [Int[] for _ in 1:n]
    entries = [Float64[] for _ in 1:n]
    scale = sqrt.(diagonal)
    for j in 1:n, i in j+1:n
        value = A[i, j]
        if abs(value) >= drop * scale[i] * scale[j] && !iszero(value)
            push!(columns[i], j)
            push!(entries[i], value)
        end
    end
    return columns, entries
end

function ic_pattern(A::SparseMatrixCSC, diagonal, drop)
    n = length(diagonal)
    columns = [Int[] for _ in 1:n]
    entries = [Float64[] for _ in 1:n]
    row_indices = rowvals(A)
    values = nonzeros(A)
    for j in 1:n, index in nzrange(A, j)
        i = row_indices[index]
        if i > j && !iszero(values[index])
            push!(columns[i], j)
            push!(entries[i], values[index])
        end
    end
    return columns, entries
end

# Return nothing on a nonpositive pivot so the caller can retry with a shift.
function ic_factor(columns, entries, diagonal, shift)
    n = length(diagonal)
    lower = [similar(row) for row in entries]
    pivots = similar(diagonal)
    for i in 1:n
        row = columns[i]
        for (index, j) in pairs(row)
            value = entries[i][index]
            left = right = 1
            while left < index && right <= length(columns[j])
                p = row[left]
                q = columns[j][right]
                if p == q
                    value -= lower[i][left] * lower[j][right]
                end
                left += p <= q
                right += q <= p
            end
            lower[i][index] = value / pivots[j]
        end
        pivot = (1 + shift) * diagonal[i] - sum(abs2, lower[i]; init=0.0)
        pivot > eps(Float64) * diagonal[i] || return nothing
        pivots[i] = sqrt(pivot)
    end

    I = collect(1:n)
    J = copy(I)
    V = copy(pivots)
    for i in 1:n
        append!(I, Iterators.repeated(i, length(columns[i])))
        append!(J, columns[i])
        append!(V, lower[i])
    end
    return LowerTriangular(sparse(I, J, V, n, n))
end

function incomplete_cholesky(A; drop=0.05)
    diagonal = Vector(diag(A))
    columns, entries = ic_pattern(A, diagonal, drop)
    for shift in (0.0, 1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0)
        factor = ic_factor(columns, entries, diagonal, shift)
        isnothing(factor) || return IncompleteCholesky(factor, shift)
    end
    error("Не удалось построить неполное разложение Холецкого")
end
