import argparse
import logging
import os
import numpy as np
import torch
import torch.nn as nn
import utils

FEATURES_DIR = os.path.expanduser("~/features")
SPLITS = ["train", "id_val", "val", "test"]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# loading data an standaridizng with train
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

# picking k random training patches based on the seed
def sample_anchors(X_train, k, seed):
    generator = torch.Generator().manual_seed(seed)
    idx = torch.randperm(len(X_train), generator=generator)[:k]
    return X_train[idx.to(X_train.device)]

# get accuracy over all anchors
def accuracy(model, X, y, anchors):
    model.eval()
    with torch.no_grad():
        all_probs = []
        for a in anchors:
            scores = model(X - a, a.unsqueeze(0))
            all_probs.append(torch.sigmoid(scores))
        probs = torch.stack(all_probs).mean(dim=0)
    preds = (probs > 0.5).float()
    return (preds == y).float().mean().item()

def evaluate(model, data, anchors, splits=SPLITS):
    return {split: accuracy(model, *data[split], anchors) for split in splits}

# setting up logger for experiements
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
    logging.info(f"Params: {params.dict}")
    torch.manual_seed(params.seed)
    X_train, y_train = data["train"]
    num_train = len(X_train)
    anchors = sample_anchors(X_train, params.num_anchors, params.seed)
    model = BilinearHead(params.hidden_dim, params.embed_dim, params.dropout).to(DEVICE)
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=params.learning_rate)
    best_val_acc = -1.0

    for epoch in range(1, params.num_epochs + 1):
        model.train()
        loss_avg = utils.RunningAverage()
        perm = torch.randperm(num_train, device=DEVICE)
        for start in range(0, num_train, params.batch_size):
            batch_idx = perm[start:start + params.batch_size]
            x_batch, y_batch = X_train[batch_idx], y_train[batch_idx]
            # random training anchor
            anchor_idx = torch.randint(0, num_train, (len(x_batch),), device=DEVICE)
            f_anchor = X_train[anchor_idx]
            delta = x_batch - f_anchor
            output = model(delta, f_anchor)
            loss = loss_fn(output, y_batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_avg.update(loss.item())
       # eval on train-dev
        accs = evaluate(model, data, anchors, splits=["id_val", "val"])
        logging.info(f"epoch {epoch:2d} | loss {loss_avg():.4f} | "
                     f"train-dev {accs['id_val']:.4f} | dev {accs['val']:.4f}")

        # keep epoch with best accuracy on val
        is_best = accs["val"] > best_val_acc
        if is_best:
            best_val_acc = accs["val"]
        utils.save_checkpoint({"epoch": epoch, "state_dict": model.state_dict()},
                              is_best=is_best, checkpoint=model_dir)

    best = utils.load_checkpoint(os.path.join(model_dir, "best.pth.tar"), model)
    results = evaluate(model, data, anchors)
    results["best_epoch"] = best["epoch"]
    logging.info(f"Best epoch {best['epoch']} (chosen on dev):")
    for split in SPLITS:
        logging.info(f"  {split:7s} {results[split]:.4f}")
    utils.save_dict_to_json(results, os.path.join(model_dir, "metrics_final.json"))

    return model, anchors, results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", default="experiments/bilinear",
                        help="folder containing params.json")
    args = parser.parse_args()
    params = utils.Params(os.path.join(args.model_dir, "params.json"))
    data = load_data()
    train_model(params, data, args.model_dir)