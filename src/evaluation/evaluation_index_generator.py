from dataclasses import dataclass

@dataclass
class IndexEntry:
    context: tuple
    target: tuple[int, ...]
    extrapolation: tuple[int, ...] = None
