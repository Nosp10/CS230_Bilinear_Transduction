"""Extracting features from all of dataset from ResNet50 trained on ImageNet"""
import argparse
import logging
import os
import time
import torch
import numpy as np
import torchvision.models as models
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from wilds import get_dataset
import torch.nn as nn

SPLITS = ["train", "id_val", "val", "test"]

# eval normalization - https://pytorch.org/hub/pytorch_vision_resnet/
eval_transformer = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean = [0.485, 0.456, 0.406], std = [0.229, 0.224, 0.225])
])

# Load in saved Data from disk, and split into 4 sets
def fetch_dataloaders(root_dir, batch_size, num_workers):
    """returns dict mapping each split to its own dataloader"""
    dataset = get_dataset("camelyon17", root_dir=root_dir)
    dataloaders = {}
    for split in SPLITS:
        subset = dataset.get_subset(split, transform=eval_transformer)
        dataloaders[split] = DataLoader(
            subset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=False
        )
    return dataloaders

# Run each set through the decapitated ResNet and load in ResNet50 on ImageNet
def build_model():
    weights = models.ResNet50_Weights.DEFAULT
    model = models.resnet50(weights=weights)
    model.fc = nn.Identity()
    model.eval()
    return model
# model.eval()

# vectorize into numpy sets for each of the four splits
def extract_features_from_split(model, loader, limit=None):
    # num patches per batch
    if limit is None:
        total = len(loader.dataset)
    else:
        total = limit
    
    features, labels, hospitals = [], [], []
    seen = 0
    start = time.time()
    with torch.no_grad():
        for i, (x, y, metadata) in enumerate(loader):
            output = model(x)
            features.append(output.numpy())
            labels.append(y.numpy())
            hospitals.append(metadata[:,0].numpy())
            seen += x.shape[0]
            if (i + 1) % 50 == 0:
                rate = seen / (time.time() - start)
                eta_min = (total - seen) / rate / 60
                logging.info(f"  {seen}/{total} patches | {rate:.0f} patches/s | ~{eta_min:.1f} min left")
            if limit is not None and seen >= limit:
                break
    
    features = np.concatenate(features)[:limit]
    labels = np.concatenate(labels)[:limit]
    hospitals = np.concatenate(hospitals)[:limit]
    return features, labels, hospitals

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root_dir", default=os.path.expanduser("~/data"))
    parser.add_argument("--out_dir", default=os.path.expanduser("~/features"))
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None, help="only process N patches per split (for testing)")
    parser.add_argument("--splits", nargs="+", default=SPLITS)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(os.path.join(args.out_dir, "extract.log"))],
    )
    logging.info(f"torch threads: {torch.get_num_threads()} | args: {vars(args)}")

    model = build_model()
    dataloaders = fetch_dataloaders(args.root_dir, args.batch_size, args.num_workers)

    # save into .npy files
    for split in args.splits:
        logging.info(f"Extracting {split}...")
        t0 = time.time()
        features, labels, hospitals = extract_features_from_split(model, dataloaders[split], args.limit)

        np.save(os.path.join(args.out_dir, f"{split}_features.npy"), features)
        np.save(os.path.join(args.out_dir, f"{split}_labels.npy"), labels)
        np.save(os.path.join(args.out_dir, f"{split}_hospitals.npy"), hospitals)

        logging.info(
            f"Saved {split}: features {features.shape}, labels {labels.shape}, "
            f"tumor fraction {labels.mean():.3f}, hospitals {np.unique(hospitals)} "
            f"({(time.time() - t0) / 60:.1f} min)"
        )

if __name__ == "__main__":
    main()