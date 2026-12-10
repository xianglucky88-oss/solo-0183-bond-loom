"""Versioned interchange for core arrays with explicit bond dimensions."""
from .core import Core
from .train import Train

def encode(train):
    return {'format': 'bond-train/1', 'cores': [[c.left, c.size, c.right, list(c.values)] for c in train.cores]}

def decode(record):
    if not isinstance(record, dict) or record.get('format') != 'bond-train/1' or set(record) != {'format', 'cores'}:
        raise ValueError('unknown tensor train encoding')
    return Train(tuple(Core(*row) for row in record['cores']))
