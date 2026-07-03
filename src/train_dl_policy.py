from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Tuple

from dl_policy import DEFAULT_FEATURE_NAMES, OperatorPolicyMLP


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_DIR = ROOT / "outputs" / "dl_dataset"
DEFAULT_MODEL_DIR = ROOT / "models"


def require_torch():
    try:
        import torch
        from torch import nn
        from torch.utils.data import DataLoader, TensorDataset
    except ImportError as exc:
        raise SystemExit("PyTorch is required for training. Activate the DeepLearning conda environment first.") from exc
    return torch, nn, DataLoader, TensorDataset


def read_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def matrix(rows: List[Dict[str, str]], feature_names: List[str]) -> Tuple[List[List[float]], List[int], List[List[float]]]:
    x = [[float(row.get(name, 0.0)) for name in feature_names] for row in rows]
    y = [int(row["label_action"]) for row in rows]
    scores = [[float(row[f"action_score_{action}"]) for action in range(7)] for row in rows]
    return x, y, scores


def feature_stats(x: List[List[float]]) -> Tuple[List[float], List[float]]:
    width = len(x[0]) if x else 0
    means: List[float] = []
    stds: List[float] = []
    for col in range(width):
        values = [row[col] for row in x]
        mean = sum(values) / len(values)
        variance = sum((value - mean) ** 2 for value in values) / len(values)
        means.append(mean)
        stds.append(variance ** 0.5 or 1.0)
    return means, stds


def normalize(x: List[List[float]], means: List[float], stds: List[float]) -> List[List[float]]:
    return [
        [(value - means[idx]) / (stds[idx] if stds[idx] else 1.0) for idx, value in enumerate(row)]
        for row in x
    ]


def evaluate(model, torch, x_tensor, y_tensor, score_rows: List[List[float]]) -> Dict[str, float]:
    model.eval()
    with torch.no_grad():
        logits = model(x_tensor)
        predicted = torch.argmax(logits, dim=1)
        top2 = torch.topk(logits, k=2, dim=1).indices
    y_values = y_tensor.tolist()
    predicted_values = predicted.tolist()
    top2_values = top2.tolist()
    correct = sum(int(pred == gold) for pred, gold in zip(predicted_values, y_values))
    top2_correct = sum(int(gold in choices) for gold, choices in zip(y_values, top2_values))
    regrets = []
    for pred, scores in zip(predicted_values, score_rows):
        regrets.append(max(scores) - scores[pred])
    count = max(1, len(y_values))
    return {
        "accuracy": correct / count,
        "top2_accuracy": top2_correct / count,
        "mean_regret": sum(regrets) / count,
    }


def class_weights(labels: List[int], action_count: int = 7) -> List[float]:
    counts = [labels.count(action) for action in range(action_count)]
    total = sum(counts)
    weights = []
    for count in counts:
        if count == 0:
            weights.append(0.0)
        else:
            weights.append(total / (action_count * count))
    positive = [weight for weight in weights if weight > 0]
    mean_positive = sum(positive) / len(positive) if positive else 1.0
    return [weight / mean_positive if weight > 0 else 0.0 for weight in weights]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the DL-VNS MLP operator policy.")
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--class-weight", choices=["none", "balanced"], default="balanced")
    args = parser.parse_args()

    torch, nn, DataLoader, TensorDataset = require_torch()
    torch.manual_seed(args.seed)

    metadata_path = args.dataset_dir / "metadata.json"
    feature_names = DEFAULT_FEATURE_NAMES
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        feature_names = list(metadata.get("feature_names", DEFAULT_FEATURE_NAMES))

    train_rows = read_rows(args.dataset_dir / "train.csv")
    valid_rows = read_rows(args.dataset_dir / "valid.csv")
    test_rows = read_rows(args.dataset_dir / "test.csv") if (args.dataset_dir / "test.csv").exists() else []
    if not train_rows or not valid_rows:
        raise SystemExit("train.csv and valid.csv must contain rows. Run generate_dl_dataset.py first.")

    x_train, y_train, train_scores = matrix(train_rows, feature_names)
    x_valid, y_valid, valid_scores = matrix(valid_rows, feature_names)
    x_test, y_test, test_scores = matrix(test_rows, feature_names) if test_rows else ([], [], [])
    means, stds = feature_stats(x_train)

    x_train_tensor = torch.tensor(normalize(x_train, means, stds), dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train, dtype=torch.long)
    x_valid_tensor = torch.tensor(normalize(x_valid, means, stds), dtype=torch.float32)
    y_valid_tensor = torch.tensor(y_valid, dtype=torch.long)
    train_loader = DataLoader(TensorDataset(x_train_tensor, y_train_tensor), batch_size=args.batch_size, shuffle=True)

    model = OperatorPolicyMLP(len(feature_names), hidden_dim=args.hidden_dim, action_count=7)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    weight_values = class_weights(y_train) if args.class_weight == "balanced" else [1.0] * 7
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weight_values, dtype=torch.float32))
    best_state = None
    best_metric = float("inf")
    best_valid = {}

    for epoch in range(1, args.epochs + 1):
        model.train()
        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            loss = loss_fn(model(batch_x), batch_y)
            loss.backward()
            optimizer.step()
        valid_metrics = evaluate(model, torch, x_valid_tensor, y_valid_tensor, valid_scores)
        metric = valid_metrics["mean_regret"] - valid_metrics["top2_accuracy"] * 0.01
        if metric < best_metric:
            best_metric = metric
            best_valid = valid_metrics
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(
                f"epoch={epoch:03d} "
                f"valid_acc={valid_metrics['accuracy']:.3f} "
                f"top2={valid_metrics['top2_accuracy']:.3f} "
                f"regret={valid_metrics['mean_regret']:.3f}"
            )

    if best_state is not None:
        model.load_state_dict(best_state)

    metrics = {"valid": best_valid}
    if x_test:
        x_test_tensor = torch.tensor(normalize(x_test, means, stds), dtype=torch.float32)
        y_test_tensor = torch.tensor(y_test, dtype=torch.long)
        metrics["test"] = evaluate(model, torch, x_test_tensor, y_test_tensor, test_scores)

    args.model_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.model_dir / "dl_operator_policy.pt"
    meta_path = args.model_dir / "dl_operator_policy_meta.json"
    torch.save(model.state_dict(), model_path)
    meta = {
        "feature_names": feature_names,
        "feature_mean": means,
        "feature_std": stds,
        "hidden_dim": args.hidden_dim,
        "action_count": 7,
        "class_weight": args.class_weight,
        "class_weight_values": weight_values,
        "metrics": metrics,
        "train_rows": len(train_rows),
        "valid_rows": len(valid_rows),
        "test_rows": len(test_rows),
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Model saved to: {model_path}")
    print(f"Metadata saved to: {meta_path}")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
