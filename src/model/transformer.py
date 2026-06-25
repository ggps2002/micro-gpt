import torch.nn as nn

from src.model.attention import MultiHeadAttention
from src.model.feedforward import FeedForward

class TransformerBlock(nn.Module):

    def __init__(self, config):
        super().__init__()

        self.attn = MultiHeadAttention(config)

        self.ffwd = FeedForward(config)

        self.ln1 = nn.LayerNorm(
            config.n_embed
        )

        self.ln2 = nn.LayerNorm(
            config.n_embed
        )

    def forward(self, x):

        x = x + self.attn(
            self.ln1(x)
        )

        x = x + self.ffwd(
            self.ln2(x)
        )

        return x