import torch 
import torch.nn as nn

class Head(nn.Module):
    """
    One head od self attention
    """

    def __init__(self, config):
        super().__init__()

        head_size = config.n_embed // config.n_heads

        # Convert embeddingd into Query, Key, and Value vectors
        self.query = nn.Linear(
            config.n_embed,
            head_size,
            bias=False
        )

        self.key = nn.Linear(
            config.n_embed,
            head_size,
            bias=False
        )

        self.value = nn.Linear(
            config.n_embed,
            head_size,
            bias=False
        )

        self.register_buffer(
            "tril",
            torch.tril(
                torch.ones(
                    config.block_size,
                    config.block_size
                )
            )
        )
    
    def forward(self, x):
        B, T, C = x.shape

        q = self.query(x)
        k = self.key(x)
        v = self.value(x)

        weights = q @ k.transpose(-2, -1)

        weights = weights.masked_fill(
            self.tril[:T, :T] == 0,
            float("-inf")
        )

        weights = torch.softmax(
            weights,
            dim=-1
        )

        out = weights @ v

        return out

   
class MultiHeadAttention(nn.Module):

    def __init__(self, config):
        super().__init__()

        self.heads = nn.ModuleList(
            [
                Head(config)
                for _ in range(config.n_heads)
            ]
        )

        self.proj = nn.Linear(
            config.n_embed,
            config.n_embed
        )

        self.dropout = nn.Dropout(
            config.dropout
        )

    def forward(self, x):

        out = torch.cat(
            [head(x) for head in self.heads],
            dim=-1
        )

        out = self.proj(out)

        out = self.dropout(out)

        return out