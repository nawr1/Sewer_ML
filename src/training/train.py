import argparse
import json
import sys
import time
from pathlib import Path
from datetime import datetime 
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

SRC_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(SRC_DIR))
from data.image_treating import SewerDataset
from models.models import build_model, MODEL_NAMES
from metrics.metrics import evaluate_predictions


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def run_epoch(model, loader, criterion, optimizer, device, train=True, desc="train"):
    model.train() if train else model.eval()
    total_loss = 0.0
    n_batches = 0

    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        pbar = tqdm(loader, desc=desc, leave=False)
        for images, labels in pbar:
            images = images.to(device)
            labels = labels.to(device)

            if train:
                optimizer.zero_grad()

            outputs = model(images)
            if isinstance(outputs, (tuple, list)):
                outputs = outputs[0]
            loss = criterion(outputs, labels)

            if train:
                loss.backward()
                optimizer.step()

            total_loss += loss.item()
            n_batches += 1
            pbar.set_postfix(loss=total_loss / n_batches)

    return total_loss / max(n_batches, 1)


def evaluate(model, loader, criterion, device, class_names, threshold=0.5, desc="valid"):
    model.eval()
    total_loss = 0.0
    n_batches = 0
    all_scores = []
    all_true = []

    with torch.no_grad():
        pbar = tqdm(loader, desc=desc, leave=False)
        for images, labels in pbar:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            if isinstance(outputs, (tuple, list)):
                outputs = outputs[0]
            loss = criterion(outputs, labels)

            total_loss += loss.item()
            n_batches += 1
            pbar.set_postfix(loss=total_loss / n_batches)

            scores = torch.sigmoid(outputs).cpu().numpy()
            all_scores.append(scores)
            all_true.append(labels.cpu().numpy())

    y_scores = np.concatenate(all_scores, axis=0)
    y_true = np.concatenate(all_true, axis=0)

    metrics = evaluate_predictions(
        y_true, y_pred=None, class_names=class_names, threshold=threshold, y_scores=y_scores
    )
    valid_loss = total_loss / max(n_batches, 1)

    return valid_loss, metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="resnet101", choices=MODEL_NAMES, help="Model to train")
    parser.add_argument("--train_csv", type=str, default="data/filter/train_split.csv")
    parser.add_argument("--valid_csv", type=str, default="data/filter/valid_split.csv")
    parser.add_argument("--img_dir", type=str, default="data/images")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--pretrained", action="store_true", default=True)
    parser.add_argument("--threshold", type=float, default=0.5, help="Decision threshold for metrics")
    parser.add_argument("--train_sample", type=int, default=None, help="Limit training set to N rows (default: use all)")
    parser.add_argument("--valid_sample", type=int, default=None, help="Limit validation set to N rows (default: use all)")
    parser.add_argument("--patience", type=int, default=5, help="Early stopping patience (epochs without F2_CIW improvement)")
    parser.add_argument("--patience_loss", type=int, default=3, help="Early stopping patience for valid_loss exceeding tolerance")
    parser.add_argument("--loss_threshold", type=float, default=0.1, help="Valid loss increase tolerance vs best before counting as exceeded")
    parser.add_argument("--dropout", type=float, default=0.5, help="Dropout rate for the classifier head")
    parser.add_argument("--weight_decay", type=float, default=5e-4, help="Weight decay (L2 regularization) for the optimizer")
    parser.add_argument("--binary", action="store_true", help="Train Stage 1 binary defect detector (Defect vs Normal)")
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Smoke test: 1 epoch on a tiny subset (200 train / 50 valid rows), to check everything runs.",
    )
    args = parser.parse_args()

    device = get_device()
    print(f"Device: {device}")

    print(f"Loading train CSV: {args.train_csv}")
    train_dataset = SewerDataset(args.train_csv, args.img_dir, train=True, binary=args.binary)
    print(f"Loading valid CSV: {args.valid_csv}")
    valid_dataset = SewerDataset(args.valid_csv, args.img_dir, train=False, binary=args.binary)

    if args.quick:
        print("Quick mode: using a small subset (200 train / 50 valid) and 1 epoch.")
        args.train_sample = args.train_sample or 200
        args.valid_sample = args.valid_sample or 50
        args.epochs = 1

    if args.train_sample:
        n = min(args.train_sample, len(train_dataset.df))
        print(f"Using a subset of {n} training rows.")
        train_dataset.df = train_dataset.df.sample(n=n, random_state=42).reset_index(drop=True)

    if args.valid_sample:
        n = min(args.valid_sample, len(valid_dataset.df))
        print(f"Using a subset of {n} validation rows.")
        valid_dataset.df = valid_dataset.df.sample(n=n, random_state=42).reset_index(drop=True)

    num_classes = len(train_dataset.label_cols)
    print(f"Number of classes: {num_classes} -> {train_dataset.label_cols}")

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers
    )
    valid_loader = DataLoader(
        valid_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers
    )

    print(f"Building model: {args.model} (dropout={args.dropout})")
    model = build_model(args.model, num_classes=num_classes, pretrained=args.pretrained, dropout=args.dropout)
    model = model.to(device)

    pos_weight = train_dataset.class_weights().to(device)
    print("Class weights:", dict(zip(train_dataset.label_cols, pos_weight.tolist())))
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2
    )
    best_f2 = 0.0
    best_valid_loss = float("inf")
    checkpoint_dir = Path("models")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    suffix = "_binary" if args.binary else ""
    checkpoint_path = checkpoint_dir / f"{args.model}{suffix}_best.pt"

    history = []
    epochs_without_f2_improvement = 0
    epochs_loss_exceeded = 0

    for epoch in range(1, args.epochs + 1):
        start = time.time()
        train_loss = run_epoch(model, train_loader, criterion, optimizer, device, train=True, desc=f"Epoch {epoch} [train]")
        valid_loss, metrics = evaluate(
            model, valid_loader, criterion, device, train_dataset.label_cols,
            threshold=args.threshold, desc=f"Epoch {epoch} [valid]"
        )
        elapsed = time.time() - start
        scheduler.step(metrics["F2_CIW"])
        current_lr = optimizer.param_groups[0]["lr"]

        print(
            f"Epoch {epoch}/{args.epochs} | "
            f"train_loss: {train_loss:.4f} | valid_loss: {valid_loss:.4f} | "
            f"F2_CIW: {metrics['F2_CIW']:.4f} | F1_Normal: {metrics['F1_Normal']:.4f} | "
            f"lr: {current_lr:.2e} | time: {elapsed:.1f}s"
        )
        if metrics["F2_CIW"] > best_f2:
            best_f2 = metrics["F2_CIW"]
            torch.save(model.state_dict(), checkpoint_path)
            print(f"  -> New best model saved (F2_CIW: {best_f2:.4f}): {checkpoint_path}")
            epochs_without_f2_improvement = 0
        else:
            epochs_without_f2_improvement += 1

                
        if valid_loss <= best_valid_loss + args.loss_threshold:
            if valid_loss < best_valid_loss:
                best_valid_loss = valid_loss
            loss_exceeded = False
        else:
            print(f"  -> valid_loss exceeded tolerance ({valid_loss:.4f} > best {best_valid_loss:.4f} + {args.loss_threshold})")
            loss_exceeded = True

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "valid_loss": valid_loss,
            "lr": current_lr,
            **metrics,
        })

        if epochs_without_f2_improvement >= args.patience:
            print(f"\nEarly stopping: no F2_CIW improvement for {args.patience} epochs.")
            break
        if loss_exceeded:
            print(f"\nEarly stopping: valid_loss exceeded tolerance (immediate stop).")
            break
        
    print("\nTraining finished.")
    print(f"Best F2_CIW: {best_f2:.4f}")

    history_path = checkpoint_dir / f"{args.model}{suffix}_history.json"
    if history_path.exists():
        with open(history_path, "r") as f:
            all_histories = json.load(f)
    else:
        all_histories = []

    all_histories.append({
        "timestamp": datetime.now().isoformat(),
        "epochs": history,
    })

    with open(history_path, "w") as f:
        json.dump(all_histories, f, indent=2)
    print(f"History appended to: {history_path} (total runs: {len(all_histories)})")

    
    summary_path = checkpoint_dir / "all_runs_summary.json"
    run_summary = {
        "timestamp": datetime.now().isoformat(),
        "model": args.model,
        "mode": "binary" if args.binary else ("stage2_defect_only" if "defect_only" in args.train_csv else "normal"),
        "train_csv": args.train_csv,
        "epochs_run": len(history),
        "best_F2_CIW": best_f2,
        "final_F1_Normal": history[-1]["F1_Normal"] if history else None,
        "dropout": args.dropout,
        "weight_decay": args.weight_decay,
        "lr": args.lr,
        "checkpoint": str(checkpoint_path),
    }

    if summary_path.exists():
        with open(summary_path, "r") as f:
            all_summaries = json.load(f)
    else:
        all_summaries = []

    all_summaries.append(run_summary)

    with open(summary_path, "w") as f:
        json.dump(all_summaries, f, indent=2)

    print(f"Run summary added to: {summary_path}")


if __name__ == "__main__":
    main()