import os
import torch
from torch.utils.data import DataLoader

from src.tokenizer import CharTokenizer
from src.dataset import TextDataset


def _read_and_split(config):
    """
    Reads the single source file and splits it sequentially into
    train / val / test text chunks. No shuffling, so a contiguous tail
    of the corpus is held out and never leaks into training.
    """
    with open(config.data_path, "r", encoding="utf-8") as f:
        text = f.read()

    n = len(text)
    n_train = int(n * config.train_ratio)
    n_val = int(n * config.val_ratio)

    train_text = text[:n_train]
    val_text = text[n_train : n_train + n_val]
    test_text = text[n_train + n_val :]

    return train_text, val_text, test_text


def build_tokenizer(config):
    """
    Rebuilds the exact tokenizer used during training.

    The tokenizer is derived only from the training split, so this must
    mirror the split in `_read_and_split`. Generation and evaluation call
    this to recover the same char<->id mapping the model was trained with
    (the vocab is not stored in the checkpoint).
    """
    train_text, _, _ = _read_and_split(config)
    return CharTokenizer(train_text)


def create_dataloaders(config):
    """
    Builds train / val / test DataLoaders from a single source text file
    and writes the split chunks to disk alongside it for inspection.
    """
    train_text, val_text, test_text = _read_and_split(config)

    # Write split files alongside the source file
    data_dir = os.path.dirname(config.data_path)
    for name, chunk in [
        ("train.txt", train_text),
        ("val.txt",   val_text),
        ("test.txt",  test_text),
    ]:
        with open(os.path.join(data_dir, name), "w", encoding="utf-8") as f:
            f.write(chunk)

    # Tokenizer built only from training text to prevent leakage
    tokenizer = CharTokenizer(train_text)

    # Convert to token IDs
    train_tokens = tokenizer.encode(train_text)
    val_tokens = tokenizer.encode(val_text)
    test_tokens = tokenizer.encode(test_text)

    # Create PyTorch datasets
    train_dataset = TextDataset(train_tokens, config.block_size, config.stride)
    val_dataset = TextDataset(val_tokens, config.block_size, config.stride)
    test_dataset = TextDataset(test_tokens, config.block_size, config.stride)

    # Create DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=config.batch_size,
        shuffle=False,
    )

    return train_loader, val_loader, test_loader, tokenizer
