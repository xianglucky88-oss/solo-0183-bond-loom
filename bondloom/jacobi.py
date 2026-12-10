"""One-sided Jacobi orthogonalization avoids squaring the condition number."""
from math import copysign, fsum, hypot, sqrt

def orthogonalize(columns, tolerance=2e-14, sweeps=96):
    count = len(columns)
    vectors = [[float(i == j) for i in range(count)] for j in range(count)]
    for _ in range(sweeps):
        changed = False
        for p in range(count):
            for q in range(p + 1, count):
                a, b = columns[p], columns[q]
                aa = fsum(x * x for x in a)
                bb = fsum(y * y for y in b)
                ab = fsum(x * y for x, y in zip(a, b))
                if ab == 0 or abs(ab) <= tolerance * sqrt(aa) * sqrt(bb):
                    continue
                tau = (bb - aa) / (2 * ab)
                tangent = copysign(1.0, tau) / (abs(tau) + hypot(1.0, tau))
                if not tangent:
                    continue
                cosine = 1 / hypot(1, tangent)
                sine = cosine * tangent
                columns[p], columns[q] = _rotate(a, b, cosine, sine)
                vectors[p], vectors[q] = _rotate(vectors[p], vectors[q], cosine, sine)
                changed = True
        if not changed:
            return columns, vectors
    raise ArithmeticError('Jacobi SVD did not converge within the sweep budget')

def _rotate(left, right, c, s):
    return ([c * a - s * b for a, b in zip(left, right)], [s * a + c * b for a, b in zip(left, right)])
