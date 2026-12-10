"""Direct sum bonds implement an exact linear combination."""
from .core import Core
from .train import Train

def combine(left, right, coefficient=1.0):
    if left.shape != right.shape:
        raise ValueError('trains have different physical axes')
    cores = []
    last = len(left.cores) - 1
    for axis, (a, b) in enumerate(zip(left.cores, right.cores)):
        first, final = axis == 0, axis == last
        height = 1 if first else a.left + b.left
        width = 1 if final else a.right + b.right
        if height * a.size * width > 131_072:
            raise ValueError('direct sum core exceeds storage budget')
        entries = []
        for i in range(height):
            for k in range(a.size):
                for j in range(width):
                    av = a.at(i, k, j) if i < a.left and j < a.right else 0.0
                    from_b = (first or i >= a.left) and (final or j >= a.right)
                    bv = b.at(0 if first else i - a.left, k, 0 if final else j - a.right) if from_b else 0.0
                    entries.append(av + (coefficient if first else 1.0) * bv)
        cores.append(Core(height, a.size, width, tuple(entries)))
    return Train(tuple(cores))
