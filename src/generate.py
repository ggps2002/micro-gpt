import torch
import torch.nn.functional as F

from src.config import Config
from src.model.gpt import GPT
from src.data_loader import build_tokenizer


def load_model(config):
    """Build the model and load the trained weights from the checkpoint."""
    model = GPT(config).to(config.device)

    checkpoint = torch.load(
        config.checkpoint_path,
        map_location=config.device,
        weights_only=False,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model


@torch.no_grad()
def generate(
    model,
    tokenizer,
    config,
    prompt="\n",
    max_new_tokens=500,
    temperature=1.0,
    top_k=None,
):
    """
    Generate text one character at a time.

    For each step we:
      1. Crop the context to the last `block_size` tokens (the model only has
         positional embeddings up to that length).
      2. Run a forward pass and look at the logits for the final position.
      3. Scale by `temperature` (lower = more confident/repetitive,
         higher = more random), optionally keep only the top-k choices.
      4. Turn logits into probabilities and sample the next character.
      5. Append it and repeat.
    """
    model.eval()
    device = config.device

    if len(prompt) == 0:
        prompt = "\n"

    idx = torch.tensor(
        [tokenizer.encode(prompt)],
        dtype=torch.long,
        device=device,
    )

    for _ in range(max_new_tokens):

        # Keep only the most recent block_size tokens as context
        idx_cond = idx[:, -config.block_size:]

        logits, _ = model(idx_cond)

        # Logits for the last time step, scaled by temperature
        logits = logits[:, -1, :] / temperature

        # Optional top-k filtering: mask everything outside the top k logits
        if top_k is not None:
            k = min(top_k, logits.size(-1))
            values, _ = torch.topk(logits, k)
            logits[logits < values[:, [-1]]] = -float("inf")

        probs = F.softmax(logits, dim=-1)

        next_id = torch.multinomial(probs, num_samples=1)

        idx = torch.cat((idx, next_id), dim=1)

    return tokenizer.decode(idx[0].tolist())


def interactive(
    model,
    tokenizer,
    config,
    max_new_tokens=300,
    temperature=0.8,
    top_k=50,
):
    """
    Simple REPL: read a line, let the model continue it, print the result.

    Note: this is a Shakespeare *completion* model, not a Q&A assistant.
    It continues whatever you type in Shakespeare's style; it does not
    answer questions or follow instructions.
    """
    print("Interactive generation (Shakespeare completion model).")
    print("Type some text and the model will continue it.")
    print("Commands: 'quit' / 'exit' to leave, Ctrl+C to interrupt.\n")

    while True:
        try:
            prompt = input("you> ")
        except (EOFError, KeyboardInterrupt):
            print("\nbye.")
            break

        if prompt.strip().lower() in {"quit", "exit"}:
            print("bye.")
            break

        if len(prompt) == 0:
            prompt = "\n"

        text = generate(
            model,
            tokenizer,
            config,
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
        )

        # Show only the freshly generated continuation (the prompt prefix
        # is the same characters the user just typed).
        continuation = text[len(prompt):]
        print(f"gpt>{continuation}\n")


def main():
    config = Config()

    tokenizer = build_tokenizer(config)
    model = load_model(config)

    prompt = "ROMEO:"

    print(f"Device: {config.device}")
    print(f"Prompt: {prompt!r}\n")
    print("-" * 60)

    text = generate(
        model,
        tokenizer,
        config,
        prompt=prompt,
        max_new_tokens=500,
        temperature=0.8,
        top_k=50,
    )

    print(text)
    print("-" * 60)


if __name__ == "__main__":
    main()
