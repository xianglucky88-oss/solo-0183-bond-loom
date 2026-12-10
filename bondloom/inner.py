"""Transfer matrices contract two trains without a dense tensor."""
from .matrix import multiply, transpose

def inner(left, right):
    if left.shape != right.shape:
        raise ValueError('trains have different physical axes')
    environment = [[1.0]]
    for a, b in zip(left.cores, right.cores):
        if a.left * b.left * max(a.right, b.right) * a.size + a.right * b.left * b.right * a.size > 12_000_000:
            raise ValueError('inner-product bond workspace exceeded')
        following = [[0.0] * b.right for _ in range(a.right)]
        for k in range(a.size):
            left_block = [[a.at(i, k, j) for j in range(a.right)] for i in range(a.left)]
            right_block = [[b.at(i, k, j) for j in range(b.right)] for i in range(b.left)]
            local = multiply(multiply(transpose(left_block), environment), right_block)
            for i, row in enumerate(local):
                for j, value in enumerate(row):
                    following[i][j] += value
        environment = following
    return environment[0][0]
