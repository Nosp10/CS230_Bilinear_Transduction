import argparse
import json
import logging
import os
import time
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
import utils

FEATURES_DIR = os.path.expanduser("~/features")
SPLITS = ["train", "id_val", "val", "test"]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#   1 = any training hospital, 2 = same hospital as the patch, 3 = a different hospital (for ablations)
IN_DIST_NAMES = {1: "any", 2: "same", 3: "different"}

def load_data():
    data = {}
    for split in SPLITS:
        X = np.load(os.path.join(FEATURES_DIR, f"{split}_features.npy"))
        y = np.load(os.path.join(FEATURES_DIR, f"{split}_labels.npy"))
        data[split] = (torch.from_numpy(X).float(), torch.from_numpy(y).float())
    mean = data["train"][0].mean(dim=0)
    std = data["train"][0].std(dim=0) + 1e-6
    for split in SPLITS:
        X, y = data[split]
        data[split] = (((X - mean) / std).to(DEVICE), y.to(DEVICE))
    hospitals = np.load(os.path.join(FEATURES_DIR, "train_hospitals.npy"))
    data["train_hospitals"] = torch.from_numpy(hospitals).long().to(DEVICE)
    return data

def mlp(hidden_dim, embed_dim, dropout):
    return nn.Sequential(
        nn.Linear(2048, hidden_dim),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, embed_dim),
    )

class BilinearHead(nn.Module):
    def __init__(self, hidden_dim, embed_dim, dropout):
        super().__init__()
        # difference embedding
        self.phi = mlp(hidden_dim, embed_dim, dropout)
        # anchor embedding
        self.psi = mlp(hidden_dim, embed_dim, dropout)
    def forward(self, delta, f_anchor):
        return (self.phi(delta) * self.psi(f_anchor)).sum(dim=1)

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

# picking k random training patches based on the seed
def sample_anchors(X_train, k, seed):
    generator = torch.Generator().manual_seed(seed)
    idx = torch.randperm(len(X_train), generator=generator)[:k]
    return X_train[idx.to(X_train.device)]

# building search grid for hospotial ids
def build_anchor_pools(hospitals, in_dist):
    pools = {}
    for h in hospitals.unique().tolist():
        if in_dist == 2:
            pools[h] = torch.where(hospitals == h)[0]
        elif in_dist == 3:
            pools[h] = torch.where(hospitals != h)[0]
    return pools

# one random training anchor per patch in the batch
def sample_training_anchors(batch_idx, hospitals, pools, in_dist, num_train):
    if in_dist == 1:
        return torch.randint(0, num_train, (len(batch_idx),), device=DEVICE)
    anchor_idx = torch.empty(len(batch_idx), dtype=torch.long, device=DEVICE)
    batch_hospitals = hospitals[batch_idx]
    for h, pool in pools.items():
        mask = batch_hospitals == h
        n = int(mask.sum())
        if n > 0:
            anchor_idx[mask] = pool[torch.randint(0, len(pool), (n,), device=DEVICE)]
    return anchor_idx

# tumor probability for each patch, averaged over all anchors
def predict_proba(model, X, anchors):
    model.eval()
    with torch.no_grad():
        all_probs = []
        for a in anchors:
            scores = model(X - a, a.unsqueeze(0))
            all_probs.append(torch.sigmoid(scores))
        return torch.stack(all_probs).mean(dim=0)

def compute_metrics(probs, y):
    preds = (probs > 0.5).float()
    tp = ((preds == 1) & (y == 1)).sum().item()
    fp = ((preds == 1) & (y == 0)).sum().item()
    fn = ((preds == 0) & (y == 1)).sum().item()
    precision = tp / (tp + fp) if tp + fp > 0 else 0.0
    recall = tp / (tp + fn) if tp + fn > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    return {
        "accuracy": (preds == y).float().mean().item(),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "auc": float(roc_auc_score(y.cpu().numpy(), probs.cpu().numpy())),
    }

def evaluate(model, data, anchors, splits=SPLITS):
    return {split: compute_metrics(predict_proba(model, data[split][0], anchors), data[split][1])
            for split in splits}

# for metrics
def timed(fn):
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    start = time.time()
    result = fn()
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    return result, time.time() - start

def save_json(d, path):
    with open(path, "w") as f:
        json.dump(d, f, indent=4)

def set_logger(log_path):
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    file_handler = logging.FileHandler(log_path)
    file_handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
    logger.addHandler(file_handler)
    logger.addHandler(logging.StreamHandler())

def train_model(params, data, model_dir):
    os.makedirs(model_dir, exist_ok=True)
    set_logger(os.path.join(model_dir, "train.log"))
    params.save(os.path.join(model_dir, "params_used.json"))
    logging.info(f"Params: {params.dict} | in_dist: {IN_DIST_NAMES[params.in_dist]} | device: {DEVICE}")
    torch.manual_seed(params.seed)
    if DEVICE.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    X_train, y_train = data["train"]
    num_train = len(X_train)
    hospitals = data["train_hospitals"]
    pools = build_anchor_pools(hospitals, params.in_dist)
    anchors = sample_anchors(X_train, params.num_anchors, params.seed)
    model = BilinearHead(params.hidden_dim, params.embed_dim, params.dropout).to(DEVICE)
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=params.learning_rate)
    best_val_acc = -1.0
    epoch_times = []

    for epoch in range(1, params.num_epochs + 1):
        epoch_start = time.time()
        model.train()
        loss_avg = utils.RunningAverage()
        perm = torch.randperm(num_train, device=DEVICE)
        for start in range(0, num_train, params.batch_size):
            batch_idx = perm[start:start + params.batch_size]
            x_batch, y_batch = X_train[batch_idx], y_train[batch_idx]
            # training anchor for each patch
            anchor_idx = sample_training_anchors(batch_idx, hospitals, pools, params.in_dist, num_train)
            f_anchor = X_train[anchor_idx]
            delta = x_batch - f_anchor
            output = model(delta, f_anchor)
            loss = loss_fn(output, y_batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_avg.update(loss.item())
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        epoch_times.append(time.time() - epoch_start)
        accs = evaluate(model, data, anchors, splits=["id_val", "val"])
        logging.info(f"epoch {epoch:2d} | loss {loss_avg():.4f} | "
                     f"train-dev {accs['id_val']['accuracy']:.4f} | dev {accs['val']['accuracy']:.4f} | "
                     f"{epoch_times[-1]:.1f}s")
        is_best = accs["val"]["accuracy"] > best_val_acc
        if is_best:
            best_val_acc = accs["val"]["accuracy"]
        utils.save_checkpoint({"epoch": epoch, "state_dict": model.state_dict()},
                              is_best=is_best, checkpoint=model_dir)

    best = utils.load_checkpoint(os.path.join(model_dir, "best.pth.tar"), model)
    results = evaluate(model, data, anchors)

    X_test = data["test"][0]
    _, test_seconds = timed(lambda: predict_proba(model, X_test, anchors))
    results["efficiency"] = {
        "device": str(DEVICE),
        "num_parameters": count_parameters(model),
        "train_time_sec": sum(epoch_times),
        "sec_per_epoch": float(np.mean(epoch_times)),
        "test_inference_sec": test_seconds,
        "test_patches_per_sec": len(X_test) / test_seconds,
        "peak_gpu_memory_mb": torch.cuda.max_memory_allocated() / 2**20 if DEVICE.type == "cuda" else None,
    }
    results["best_epoch"] = best["epoch"]

    logging.info(f"Best epoch {best['epoch']} (chosen on dev):")
    for split in SPLITS:
        m = results[split]
        logging.info(f"  {split:7s} acc {m['accuracy']:.4f} | f1 {m['f1']:.4f} | auc {m['auc']:.4f}")
    logging.info(f"  efficiency: {results['efficiency']}")
    save_json(results, os.path.join(model_dir, "metrics.json"))

    return model, anchors, results

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", default="experiments/bilinear",
                        help="folder containing params.json")
    args = parser.parse_args()
    params = utils.Params(os.path.join(args.model_dir, "params.json"))
    data = load_data()
    train_model(params, data, args.model_dir)
