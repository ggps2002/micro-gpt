import torch
import torch.nn as nn

from src.model.transformer import TransformerBlock


class GPT(nn.Module):

    def __init__(self, config):
        super().__init__()

        self.token_embedding_table = nn.Embedding(
            config.vocab_size,
            config.n_embed
        )

        self.position_embedding_table = nn.Embedding(
            config.block_size,
            config.n_embed
        )

        self.blocks = nn.Sequential(
            *[
                TransformerBlock(config)
                for _ in range(config.n_layers)
            ]
        )

        self.ln_f = nn.LayerNorm(
            config.n_embed
        )

        self.lm_head = nn.Linear(
            config.n_embed,
            config.vocab_size
        )

        self.dropout = nn.Dropout(
            config.dropout
        )

    def forward(self, idx, targets=None):

        B, T = idx.shape

        tok_emb = self.token_embedding_table(idx)

        pos = torch.arange(
            T,
            device=idx.device
        )

        pos_emb = self.position_embedding_table(
            pos
        )

        x = tok_emb + pos_emb

        x = self.dropout(x)

        x = self.blocks(x)

        x = self.ln_f(x)

        logits = self.lm_head(x)

        loss = None

        if targets is not None:

            B, T, C = logits.shape

            logits = logits.view(
                B * T,
                C
            )

            targets = targets.view(
                B * T
            )

            loss = nn.functional.cross_entropy(
                logits,
                targets
            )

        return logits, loss