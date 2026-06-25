import torch.nn as nn

class FeedForward(nn.Module):

    def __init__(self, config):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(
                config.n_embed,
                4 * config.n_embed
            ),

            nn.GELU(),

            nn.Linear(
                4 * config.n_embed,
                config.n_embed
            ),

            nn.Dropout(
                config.dropout
            )
        )

    def forward(self, x):
        return self.net(x)