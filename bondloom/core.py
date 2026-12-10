"""A train core is indexed as left bond, physical coordinate, right bond."""
from dataclasses import dataclass
from math import isfinite

@dataclass(frozen=True, slots=True)
class Core:
    left: int
    size: int
    right: int
    values: tuple[float, ...]

    def __post_init__(self):
        dims = self.left, self.size, self.right
        if any(type(d) is not int or d < 1 for d in dims):
            raise ValueError('invalid core dimensions')
        values = tuple(float(v) for v in self.values)
        if len(values) != self.left * self.size * self.right or len(values) > 131_072 or not all(map(isfinite, values)):
            raise ValueError('invalid train core')
        object.__setattr__(self, 'values', values)

    def at(self, a, i, b):
        return self.values[(a * self.size + i) * self.right + b]
