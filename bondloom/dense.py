"""Bounded dense input with validated, finite row-major entries."""
from dataclasses import dataclass
from math import isfinite, prod
from .axes import coordinates, shape_of, strides

DENSE_LIMIT = 65_536

@dataclass(frozen=True, slots=True)
class Dense:
    shape: tuple[int, ...]
    values: tuple[float, ...]

    def __post_init__(self):
        shape = shape_of(self.shape)
        values = tuple(float(v) for v in self.values)
        if prod(shape) != len(values) or len(values) > DENSE_LIMIT or not all(map(isfinite, values)):
            raise ValueError('invalid dense tensor')
        object.__setattr__(self, 'shape', shape)
        object.__setattr__(self, 'values', values)

    def __getitem__(self, index):
        return self.values[sum(i * step for i, step in zip(coordinates(self.shape, index), strides(self.shape)))]
