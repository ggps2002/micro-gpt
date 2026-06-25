import torch
from torch.utils.data import Dataset


class TextDataset(Dataset):
    def __init__(self, tokens, block_size, stride=1):
        self.tokens = tokens
        self.block_size = block_size
        self.stride = stride


    def __len__(self):
        """
        Number of windows, stepping by `stride` between them.
        stride=1 -> every offset (maximum overlap);
        stride=block_size -> non-overlapping windows.
        """
        return (len(self.tokens) - self.block_size - 1) // self.stride + 1


    def __getitem__(self, index):
        """
        Returns:
            x: input tokens
            y: next-token targets (x shifted by one)
        """
        start = index * self.stride

        x = torch.tensor(
            self.tokens[start : start + self.block_size],
            dtype=torch.long
        )

        y = torch.tensor(
            self.tokens[start + 1 : start + self.block_size + 1],
            dtype=torch.long
        )

        return x, y
