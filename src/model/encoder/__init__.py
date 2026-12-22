from .encoder import Encoder
from .memgs_config import MemGSEncoderCfg
from .memgs_encoder import MemGSEncoder

ENCODERS = {"memgs": MemGSEncoder}
EncoderCfg = MemGSEncoderCfg

def get_encoder(cfg: EncoderCfg, depth_range=[0.5, 15.0]) -> Encoder:
    return ENCODERS[cfg.name](cfg, depth_range=depth_range)
