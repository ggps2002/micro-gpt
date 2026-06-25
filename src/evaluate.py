import math
import torch

from src.config import Config
from src.model.gpt import GPT
from src.data_loader import create_dataloaders


@torch.no_grad()
def evaluate_loss(model, loader, device):
    """Average cross-entropy loss over every batch in `loader`."""
    model.eval()

    losses = []
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        _, loss = model(x, y)
        losses.append(loss.item())

    return sum(losses) / len(losses)


def main():
    config = Config()
    device = config.device

    # We only need the held-out test split here. Building all loaders also
    # rebuilds the tokenizer consistently with training.
    _, _, test_loader, _ = create_dataloaders(config)

    model = GPT(config).to(device)

    checkpoint = torch.load(
        config.checkpoint_path,
        map_location=device,
        weights_only=False,
    )
    model.load_state_dict(checkpoint["model_state_dict"])

    test_loss = evaluate_loss(model, test_loader, device)

    # Perplexity = e^loss: roughly "how many characters the model is
    # choosing between" at each step. Lower is better.
    perplexity = math.exp(test_loss)

    # Bits per character: the same loss expressed in base 2.
    bits_per_char = test_loss / math.log(2)

    print(f"Checkpoint: {config.checkpoint_path}")
    if "val_loss" in checkpoint:
        print(f"Val loss at checkpoint:    {checkpoint['val_loss']:.4f}")
    print("-" * 40)
    print(f"Test loss (cross-entropy): {test_loss:.4f}")
    print(f"Perplexity:                {perplexity:.2f}")
    print(f"Bits per character:        {bits_per_char:.4f}")


if __name__ == "__main__":
    main()
