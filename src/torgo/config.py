from dataclasses import dataclass

@dataclass(frozen=True)

class Config:
    sample_rate:int=16000; n_mels:int=80; hop_length:int=320; max_frames:int=251
    max_seconds:float=5.0; d_model:int=128; num_blocks:int=2; num_heads:int=4
    dropout:float=0.4; learning_rate:float=3e-4; label_smoothing:float=0.1
    batch_size:int=16; epochs:int=40; seed:int=42
DEFAULT=Config()
