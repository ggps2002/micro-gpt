import os
import torch
from tqdm import tqdm

from src.model.gpt import GPT
from src.data_loader import create_dataloaders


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

    train_loader, val_loader, _, tokenizer = (
        create_dataloaders(config)
    )

    model = GPT(config).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate
    )

    scaler = torch.amp.GradScaler(device, enabled=use_amp)

    best_val_loss = float("inf")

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

            x = x.to(device)
            y = y.to(device)

            with torch.amp.autocast(device_type=device, enabled=use_amp):
                _, loss = model(x, y)

            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item()

            if step % 10 == 0:
                progress_bar.set_postfix(
                    loss=f"{loss.item():.4f}"
                )

        train_loss = (
            running_loss /
            len(train_loader)
        )

        val_loss = evaluate(model, val_loader, device, use_amp)

        print(
            f"\nEpoch {epoch+1}: "
            f"Train Loss={train_loss:.4f} "
            f"Val Loss={val_loss:.4f}"
        )

        if val_loss < best_val_loss:

            best_val_loss = val_loss

            os.makedirs(
                os.path.dirname(
                    config.checkpoint_path
                ),
                exist_ok=True
            )

            torch.save(
                {
                    "model_state_dict":
                        model.state_dict(),

                    "optimizer_state_dict":
                        optimizer.state_dict(),

                    "scaler_state_dict":
                        scaler.state_dict(),

                    "val_loss":
                        val_loss,
                },
                config.checkpoint_path
            )

            print(
                f"Checkpoint saved: "
                f"{config.checkpoint_path}"
            )

    return model, tokenizer
