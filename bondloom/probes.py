"""Evaluate sparse external coordinate sets with shared prefix contractions."""
from .axes import coordinates
from .contract import push

def probe(train, points, prefix_limit=65_536):
    cache = {(): (1.0,)}
    values = []
    for point in points:
        point = coordinates(train.shape, point)
        for i, core in enumerate(train.cores, 1):
            prefix = point[:i]
            if prefix not in cache:
                if len(cache) >= prefix_limit:
                    raise ValueError('prefix contraction budget exceeded')
                cache[prefix] = push(cache[point[:i - 1]], core, point[i - 1])
        values.append(cache[point][0])
    return tuple(values)
