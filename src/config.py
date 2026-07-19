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
    block_size: int = 256   # up from 128: model sees more context per step
    vocab_size: int = 65    # Tiny Shakespeare char vocabulary

    # Window step between consecutive training samples.
    # = block_size -> non-overlapping (fast); lower -> more overlap/samples.
    # 64 gives ~4x more windows than 256: more data diversity to fight the
    # overfitting we saw when a big model met too few (non-overlapping) windows.
    stride: int = 64

    # Training
    batch_size: int = 32    # reduced from 64 to fit bigger model + longer seqs
    epochs: int = 25        # fewer epochs needed: each epoch now has ~4x steps
    learning_rate: float = 3e-4
    weight_decay: float = 0.1
    warmup_steps: int = 100 # linear LR warmup before cosine decay kicks in
    grad_clip: float = 1.0  # gradient clipping norm

    # Model architecture — scaled up for better capacity
    n_embed: int = 384      # up from 256
    n_heads: int = 6        # up from 4  (384 / 6 = 64 per head)
    n_layers: int = 6       # depth kept at 6 to stay within ~50 min on a 3050 Ti
    dropout: float = 0.2

    # Hardware
    device: str = (
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    # Checkpoints
    checkpoint_path: str = "checkpoints/model.pt"
