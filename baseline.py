"""Baseline using one layer of a ResNet on frozen pretrained weights (ResNet50-Imagenet)"""
import argparse
import logging
import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import utils

FEATURES_DIR = os.path.expanduser("~/features")
SPLITS = ["train", "id_val", "val", "test"]

# load each of the splits
def load_split(split):
    X = torch.from_numpy(np.load(os.path.join(FEATURES_DIR, f"{split}_features.npy"))).float()
    y = torch.from_numpy(np.load(os.path.join(FEATURES_DIR, f"{split}_labels.npy"))).float()
    return X, y

# given a model and its inputs/outputs, output the acc
def accuracy(model, X, y):
    model.eval()
    with torch.no_grad():
        probs = torch.sigmoid(model(X).squeeze(1))
    preds = (probs > 0.5).float()
    return (preds == y).float().mean().item() #one num

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", default="experiements/baseline", help="folder containing params.json; logs, checkpoints, and results go here")
    args = parser.parse_args()
    # params
    params = utils.Params(os.path.join(args.model_dir, "params.json"))
    utils.set_logger(os.path.join(args.model_dir, "train.log"))
    torch.manual_seed(params.seed) # https://docs.pytorch.org/docs/2.15/generated/torch.manual_seed.html
    logging.info(f"Params: {params.dict}")

    #get data next and normalize for training
    data = {split: load_split(split) for split in SPLITS}
    mean = data["train"][0].mean(dim=0)
    std = data["train"][0].std(dim=0) + 1e-6
    data = {split: ((X - mean) / std, y) for split, (X, y) in data.items()}

    # set sets and start training epocjh
    X_train, y_train = data["train"]
    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=params.batch_size, shuffle=True)

    model = nn.Linear(2048, 1)
    loss_function = nn.BCEWithLogitsLoss() # Binarhy cross entropy loss - apparenty more numerically stable?
    optimizer = torch.optim.Adam(model.parameters(), lr = params.learning_rate)
    best_val_acc = -1.0

    # main loop
    for epoch in range(1, params.num_epochs + 1):
        model.train()
        loss_avg = utils.RunningAverage()
        # iterate through the training back prop and forward prop for this epoch
        for x_batch, y_batch in train_loader:
            output = model(x_batch).squeeze(1)
            loss = loss_function(output, y_batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss_avg.update(loss.item()) #running avg
        accs = {split: accuracy(model, *data[split]) for split in ["train", "id_val", "val"]}
        logging.info(f"epoch {epoch:2d} | loss {loss_avg():.4f} | train {accs['train']:.4f} | train-dev {accs['id_val']:.4f} | dev {accs['val']:.4f}")
        
        is_best = accs["val"] > best_val_acc
        if is_best:
            best_val_acc = accs["val"]
            utils.save_dict_to_json({**accs, "epoch": epoch}, os.path.join(args.model_dir, "metrics_val_best.json"))
        utils.save_checkpoint({"epoch": epoch,"state_dict": model.state_dict(), "optim_dict": optimizer.state_dict()}, is_best=is_best, checkpoint=args.model_dir) #fromutils
        best = utils.load_checkpoint(os.path.join(args.model_dir, "best.pth.tar"), model)
        results = {split: accuracy(model, *data[split]) for split in SPLITS}
        results["best_epoch"] = best["epoch"]
        # logs and final metrics saved via json
        logging.info(f"Best epoch {best['epoch']} (chosen on dev):")
        for split in SPLITS:
            logging.info(f" {split:7s} {results[split]:.4f}")
        utils.save_dict_to_json(results, os.path.join(args.model_dir, "metrics_final.json"))

if __name__ == "__main__":
    main()