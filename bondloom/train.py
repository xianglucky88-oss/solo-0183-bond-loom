"""Validated bond adjacency with unit boundary ranks."""
from dataclasses import dataclass
from .axes import shape_of

@dataclass(frozen=True, slots=True)
class Train:
    cores: tuple

    def __post_init__(self):
        cores = tuple(self.cores)
        shape_of(tuple(core.size for core in cores))
        if cores[0].left != 1 or cores[-1].right != 1 or any(a.right != b.left for a, b in zip(cores, cores[1:])):
            raise ValueError('incompatible train bonds')
        object.__setattr__(self, 'cores', cores)

    @property
    def shape(self):
        return tuple(c.size for c in self.cores)

    @property
    def ranks(self):
        return (1, *(c.right for c in self.cores))

    @property
    def storage(self):
        return sum(len(c.values) for c in self.cores)
