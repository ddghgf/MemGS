from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from .dataset import DatasetCfgCommon

@dataclass
class MemGSDatasetCfg(DatasetCfgCommon):
    name: Literal['scannet', 'scannetpp']
    roots: list[Path]
    baseline_epsilon: float
    max_fov: float
    make_baseline_1: bool
    augment: bool
    use_depth: bool = False
    near: float = 0.1
    far: float = 1000.0
    phase: int = 1
    sample_num_start: int = -1
    sample_num_end: int = -1
    cache: str = 'cache'
