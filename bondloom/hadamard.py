"""Pointwise product with Kronecker bonds and explicit allocation guard."""
from .core import Core
from .train import Train

def product_train(left, right):
    if left.shape != right.shape:
        raise ValueError('trains have different physical axes')
    cores = []
    for a, b in zip(left.cores, right.cores):
        height, width = a.left * b.left, a.right * b.right
        if height * a.size * width > 131_072:
            raise ValueError('Kronecker core exceeds storage budget')
        values = (a.at(i // b.left, k, j // b.right) * b.at(i % b.left, k, j % b.right)
                  for i in range(height) for k in range(a.size) for j in range(width))
        cores.append(Core(height, a.size, width, tuple(values)))
    return Train(tuple(cores))
