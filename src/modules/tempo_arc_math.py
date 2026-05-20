"""Small numeric helpers for lightweight ARC TEMPO."""

from __future__ import annotations


def weighted_ridge(rows: list[list[float]], targets: list[float], weights: list[float], ridge: float) -> list[float]:
    """Small dependency-free ridge solve via Gauss-Jordan elimination."""

    x = [[1.0, *row] for row in rows]
    dim = len(x[0])
    xtwx = [[0.0 for _ in range(dim)] for _ in range(dim)]
    xtwy = [0.0 for _ in range(dim)]
    for row, y, weight in zip(x, targets, weights, strict=True):
        w = max(0.0, float(weight))
        for i in range(dim):
            xtwy[i] += w * row[i] * y
            for j in range(dim):
                xtwx[i][j] += w * row[i] * row[j]
    for i in range(dim):
        xtwx[i][i] += ridge
    return solve_linear(xtwx, xtwy)


def solve_linear(a: list[list[float]], b: list[float]) -> list[float]:
    n = len(b)
    aug = [[*row[:], b_i] for row, b_i in zip(a, b, strict=True)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) < 1e-12:
            continue
        aug[col], aug[pivot] = aug[pivot], aug[col]
        scale = aug[col][col]
        aug[col] = [value / scale for value in aug[col]]
        for row_idx in range(n):
            if row_idx == col:
                continue
            factor = aug[row_idx][col]
            aug[row_idx] = [v - factor * p for v, p in zip(aug[row_idx], aug[col], strict=True)]
    return [row[-1] for row in aug]
