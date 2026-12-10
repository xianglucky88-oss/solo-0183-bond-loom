"""Access an individual value without expanding unrelated coordinates."""
from .axes import coordinates
from .contract import push

def value_at(train, index):
    vector = (1.0,)
    for core, coordinate in zip(train.cores, coordinates(train.shape, index)):
        vector = push(vector, core, coordinate)
    return vector[0]
