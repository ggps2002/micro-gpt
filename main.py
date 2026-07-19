import argparse

from src.config import Config
from src.train import train
from src.generate import load_model, generate, interactive
from src.evaluate import evaluate_loss
from src.data_loader import build_tokenizer, create_dataloaders


def run_train(config, args):
    train(config)


def run_generate(config, args):
    tokenizer = build_tokenizer(config)
    model = load_model(config)

    print(f"Device: {config.device}")
    print(f"Prompt: {args.prompt!r}\n")
    print("-" * 60)

    text = generate(
        model,
        tokenizer,
        config,
        prompt=args.prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
    )

    print(text)
    print("-" * 60)


def run_chat(config, args):
    tokenizer = build_tokenizer(config)
    model = load_model(config)

    print(f"Device: {config.device}\n")

    interactive(
        model,
        tokenizer,
        config,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
    )


def run_evaluate(config, args):
    import math
    import torch

    from src.model.gpt import GPT

    device = config.device

    _, _, test_loader, _ = create_dataloaders(config)

    model = GPT(config).to(device)
    checkpoint = torch.load(
        config.checkpoint_path,
        map_location=device,
        weights_only=False,
    )
    model.load_state_dict(checkpoint["model_state_dict"])

    test_loss = evaluate_loss(model, test_loader, device)
    perplexity = math.exp(test_loss)
    bits_per_char = test_loss / math.log(2)

    print(f"Checkpoint: {config.checkpoint_path}")
    if "val_loss" in checkpoint:
        print(f"Val loss at checkpoint:    {checkpoint['val_loss']:.4f}")
    print("-" * 40)
    print(f"Test loss (cross-entropy): {test_loss:.4f}")
    print(f"Perplexity:                {perplexity:.2f}")
    print(f"Bits per character:        {bits_per_char:.4f}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train, evaluate, or generate text with the char-level GPT."
    )
    parser.add_argument(
        "--mode",
        choices=["train", "generate", "evaluate", "chat"],
        default="train",
        help="What to do (default: train). 'chat' is an interactive loop.",
    )

    # Generation-only options
    parser.add_argument(
        "--prompt",
        default="ROMEO:",
        help="Seed text for generation.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=500,
        help="Number of characters to generate.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.8,
        help="Sampling temperature: lower = safer, higher = wilder.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=50,
        help="Sample only from the k most likely characters (0 = disabled).",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    # argparse can't express "None"; treat top_k <= 0 as disabled.
    if args.top_k is not None and args.top_k <= 0:
        args.top_k = None

    config = Config()

    dispatch = {
        "train": run_train,
        "generate": run_generate,
        "evaluate": run_evaluate,
        "chat": run_chat,
    }
    dispatch[args.mode](config, args)


if __name__ == "__main__":
    main()
