import json
import math
import os
import torch
from tqdm import tqdm

from src.model.gpt import GPT
from src.data_loader import create_dataloaders


def get_lr(step, config, total_steps):
    """
    Linear warmup for the first `warmup_steps`, then cosine decay to 10% of
    peak LR. This is the standard schedule for Transformer training and gives
    a meaningful improvement over a flat learning rate.
    """
    min_lr = config.learning_rate * 0.1

    if step < config.warmup_steps:
        return config.learning_rate * (step + 1) / config.warmup_steps

    if step >= total_steps:
        return min_lr

    progress = (step - config.warmup_steps) / (total_steps - config.warmup_steps)
    return min_lr + 0.5 * (config.learning_rate - min_lr) * (
        1.0 + math.cos(math.pi * progress)
    )


@torch.no_grad()
def evaluate(model, loader, device, use_amp):

    model.eval()

    losses = []

    for x, y in loader:

        x = x.to(device)
        y = y.to(device)

        with torch.amp.autocast(device_type=device, enabled=use_amp):
            _, loss = model(x, y)

        losses.append(loss.item())

    model.train()

    return sum(losses) / len(losses)


def train(config):

    device = config.device
    use_amp = device == "cuda"

    print(f"Using device: {device}  |  Mixed precision (AMP): {use_amp}")

    train_loader, val_loader, _, tokenizer = create_dataloaders(config)

    model = GPT(config).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params / 1e6:.2f}M")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
        betas=(0.9, 0.95),
    )

    scaler = torch.amp.GradScaler(device, enabled=use_amp)

    total_steps = config.epochs * len(train_loader)
    global_step = 0
    best_val_loss = float("inf")

    # Per-epoch metrics, written to disk so we can plot real training curves.
    history = {
        "n_params": n_params,
        "config": {
            "n_embed": config.n_embed,
            "n_heads": config.n_heads,
            "n_layers": config.n_layers,
            "block_size": config.block_size,
            "stride": config.stride,
            "batch_size": config.batch_size,
            "epochs": config.epochs,
            "learning_rate": config.learning_rate,
        },
        "epoch": [],
        "train_loss": [],
        "val_loss": [],
        "lr": [],
    }

    for epoch in range(config.epochs):

        model.train()

        running_loss = 0.0

        progress_bar = tqdm(
            train_loader,
            desc=f"Epoch {epoch+1}/{config.epochs}",
            mininterval=1.0,
            ncols=100,
        )

        for step, (x, y) in enumerate(progress_bar):

            # Update learning rate every step
            lr = get_lr(global_step, config, total_steps)
            for param_group in optimizer.param_groups:
                param_group["lr"] = lr

            x = x.to(device)
            y = y.to(device)

            with torch.amp.autocast(device_type=device, enabled=use_amp):
                _, loss = model(x, y)

            optimizer.zero_grad()
            scaler.scale(loss).backward()

            # Unscale before clipping so the clip threshold is in real units
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)

            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item()
            global_step += 1

            if step % 10 == 0:
                progress_bar.set_postfix(
                    loss=f"{loss.item():.4f}",
                    lr=f"{lr:.2e}",
                )

        train_loss = running_loss / len(train_loader)

        val_loss = evaluate(model, val_loader, device, use_amp)

        print(
            f"\nEpoch {epoch+1}: "
            f"Train Loss={train_loss:.4f} "
            f"Val Loss={val_loss:.4f} "
            f"LR={lr:.2e}"
        )

        # Record and persist metrics after every epoch
        history["epoch"].append(epoch + 1)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["lr"].append(lr)

        os.makedirs(os.path.dirname(config.checkpoint_path), exist_ok=True)
        history_path = os.path.join(
            os.path.dirname(config.checkpoint_path), "history.json"
        )
        with open(history_path, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

        if val_loss < best_val_loss:

            best_val_loss = val_loss

            os.makedirs(
                os.path.dirname(config.checkpoint_path),
                exist_ok=True,
            )

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scaler_state_dict": scaler.state_dict(),
                    "val_loss": val_loss,
                    "epoch": epoch,
                    "global_step": global_step,
                },
                config.checkpoint_path,
            )

            print(f"Checkpoint saved: {config.checkpoint_path}")

    return model, tokenizer
