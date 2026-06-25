from dataclasses import dataclass
import torch


@dataclass
class Config:
    # Data
    data_path: str = "data/TinyShakespeare.txt"
    train_ratio: float = 0.90
    val_ratio: float = 0.05
    # remaining 5% becomes test

    # Tokenization
    block_size: int = 128
    vocab_size: int = 65  # Tiny Shakespeare char vocabulary

    # Window step between consecutive training samples.
    # = block_size -> non-overlapping windows (fast, ~128x fewer steps).
    # Lower it (e.g. 32) for more overlap / more samples at the cost of speed.
    stride: int = 128

    # Training
    batch_size: int = 64
    epochs: int = 20
    learning_rate: float = 3e-4

    # Model architecture
    n_embed: int = 256
    n_heads: int = 4
    n_layers: int = 6
    dropout: float = 0.2

    # Hardware
    device: str = (
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    # Checkpoints
    checkpoint_path: str = "checkpoints/model.pt"