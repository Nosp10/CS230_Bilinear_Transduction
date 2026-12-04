"""Baseline using one layer of a ResNet on frozen pretrained weights (ResNet50-Imagenet)"""
import argparse
import copy
import logging
import os
import time
import numpy as np
import torch
import torch.nn as nn
import utils
from bilinear import DEVICE, SPLITS, load_data, compute_metrics, timed, save_json, set_logger
from experiments import summarize

MODEL_DIR = "experiements/baseline"

def predict_proba(model, X):
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(X).squeeze(1))

def evaluate(model, data, splits=SPLITS):
    return {split: compute_metrics(predict_proba(model, data[split][0]), data[split][1]) for split in splits}

def train_baseline(params, data, model_dir):
    os.makedirs(model_dir, exist_ok=True)
    set_logger(os.path.join(model_dir, "train.log"))
    logging.info(f"Params: {params.dict}")
    torch.manual_seed(params.seed)
    X_train, y_train = data["train"]
    model = nn.Linear(2048, 1).to(DEVICE)
    loss_function = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=params.learning_rate)
    best_val_acc = -1.0
    epoch_times = []
    for epoch in range(1, params.num_epochs + 1):
        start_time = time.time()
        model.train()
        perm = torch.randperm(len(X_train), device=DEVICE)
        for start in range(0, len(X_train), params.batch_size):
            batch_idx = perm[start:start + params.batch_size]
            loss = loss_function(model(X_train[batch_idx]).squeeze(1), y_train[batch_idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        epoch_times.append(time.time() - start_time)
        val_acc = evaluate(model, data, splits=["val"])["val"]["accuracy"]
        logging.info(f"epoch {epoch:2d} | loss {loss.item():.4f} | dev {val_acc:.4f}")
        is_best = val_acc > best_val_acc
        if is_best:
            best_val_acc = val_acc
        utils.save_checkpoint({"epoch": epoch, "state_dict": model.state_dict()}, is_best=is_best, checkpoint=model_dir)

    
    best = utils.load_checkpoint(os.path.join(model_dir, "best.pth.tar"), model)
    results = evaluate(model, data)
    _, test_seconds = timed(lambda: predict_proba(model, data["test"][0]))
    results["efficiency"] = {
        "num_parameters": sum(p.numel() for p in model.parameters()),
        "train_time_sec": sum(epoch_times),
        "sec_per_epoch": float(np.mean(epoch_times)),
        "test_inference_sec": test_seconds,
        "test_patches_per_sec": len(data["test"][0]) / test_seconds,
    }
    results["best_epoch"] = best["epoch"]
    save_json(results, os.path.join(model_dir, "metrics.json"))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()
    base = utils.Params(os.path.join(MODEL_DIR, "params.json"))
    data = load_data()
    per_seed = {}
    for seed in args.seeds:
        params = copy.deepcopy(base)
        params.seed = seed
        per_seed[seed] = train_baseline(params, data, os.path.join(MODEL_DIR, f"seed_{seed}"))
        print(f">> seed {seed}: dev {per_seed[seed]['val']['accuracy']:.4f} | test {per_seed[seed]['test']['accuracy']:.4f}")

    summary = summarize(list(per_seed.values()))
    save_json({"per_seed": {str(s): r for s, r in per_seed.items()}, "mean_std": summary}, os.path.join(MODEL_DIR, "baseline_results.json"))
    for split in SPLITS:
        acc = summary[split]["accuracy"]
        print(f"   {split:7s} acc {100 * acc['mean']:.2f} +/- {100 * acc['std']:.2f}")