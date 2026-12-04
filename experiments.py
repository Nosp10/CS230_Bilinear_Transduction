import argparse
import copy
import itertools
import os
import utils
import numpy as np
import bilinear

# tuning constantss
OUT_DIR = "experiements"
BASE_PARAMS = os.path.join(OUT_DIR, "bilinear", "params.json")
OPTIMAL_PARAMS = os.path.join(OUT_DIR, "optimal_params.json")
TUNE_GRID = {
    "learning_rate": [1e-3, 3e-4],
    "dropout": [0.1, 0.3],
    "embed_dim": [64, 128],
}
# seed testing constants
SEEDS = [0, 1, 2]
METRICS = ["accuracy", "precision", "recall", "f1", "auc"]

# ablation constants:
K_VALUES = [1, 4, 8, 16, 32]
EMBED_DIMS = [16, 32, 64, 128, 256]
IN_DISTS = [1, 2, 3]

def load_params(path, quick):
    params = utils.Params(path)
    if quick:
        # so I can sanity check
        params.num_epochs = 1
    return params

def tune(data, quick=False):
    base = load_params(BASE_PARAMS, quick)
    names = list(TUNE_GRID.keys())
    runs = []
    for values in itertools.product(*TUNE_GRID.values()):
        settings = dict(zip(names, values))
        params = copy.deepcopy(base)
        for name, value in settings.items():
            setattr(params, name, value)
        params.seed = 0
        params.in_dist = 1
        run_name = "_".join(f"{name}{value}" for name, value in settings.items())
        _, _, results = bilinear.train_model(params, data, os.path.join(OUT_DIR, "tune", run_name))
        runs.append({"run": run_name, "settings": settings, "results": results})
        print(f">> {run_name}: dev accuracy {results['val']['accuracy']:.4f}")

    best = max(runs, key=lambda run: run["results"]["val"]["accuracy"])
    optimal = load_params(BASE_PARAMS, quick=False)
    for name, value in best["settings"].items():
        setattr(optimal, name, value)
    optimal.seed = 0
    optimal.in_dist = 1
    optimal.save(OPTIMAL_PARAMS)

    bilinear.save_json({"grid": TUNE_GRID, "best_run": best["run"], "runs": runs},
                       os.path.join(OUT_DIR, "tune", "tuning_results.json"))
    print(f"\n>> Best on dev: {best['run']} (dev accuracy {best['results']['val']['accuracy']:.4f})")


def summarize(results_list):
    summary = {}
    for split in bilinear.SPLITS:
        summary[split] = {}
        for metric in METRICS:
            values = [results[split][metric] for results in results_list]
            summary[split][metric] = {"mean": float(np.mean(values)), "std": float(np.std(values))}
    summary["efficiency"] = {}
    for key, value in results_list[0]["efficiency"].items():
        if isinstance(value, (int, float)):
            values = [results["efficiency"][key] for results in results_list]
            summary["efficiency"][key] = {"mean": float(np.mean(values)), "std": float(np.std(values))}
    best_epochs = [results["best_epoch"] for results in results_list]
    summary["best_epoch"] = {"mean": float(np.mean(best_epochs)), "values": best_epochs}
    return summary


def seed_testing(data, quick=False):
    if not os.path.exists(OPTIMAL_PARAMS):
        raise FileNotFoundError(f"{OPTIMAL_PARAMS} not found. Run --stage tune first.")
    base = load_params(OPTIMAL_PARAMS, quick)
    per_seed = {}
    for seed in SEEDS:
        params = copy.deepcopy(base)
        params.seed = seed
        _, _, results = bilinear.train_model(params, data, os.path.join(OUT_DIR, "seeds", f"seed_{seed}"))
        per_seed[seed] = results
        print(f">> seed {seed}: dev accuracy {results['val']['accuracy']:.4f} | test accuracy {results['test']['accuracy']:.4f}")
    summary = summarize(list(per_seed.values()))
    bilinear.save_json({"params": base.dict, "seeds": SEEDS, "per_seed": {str(seed): results for seed, results in per_seed.items()}, "mean_std": summary}, os.path.join(OUT_DIR, "seeds", "seeds_results.json"))
    for split in bilinear.SPLITS:
        acc, f1 = summary[split]["accuracy"], summary[split]["f1"]
        print(f"   {split:7s} acc {100 * acc['mean']:.2f} +/- {100 * acc['std']:.2f} | "
              f"f1 {100 * f1['mean']:.2f} +/- {100 * f1['std']:.2f}")
    # print(f">> Saved {OUT_DIR}/seeds/seeds_results.json")

def ablate_k(data, params):
    checkpoint = os.path.join(OUT_DIR, "seeds", "seed_0", "best.pth.tar")
    if not os.path.exists(checkpoint):
        raise FileNotFoundError(f"{checkpoint} not found. Run --stage seeds first.")
    model = bilinear.BilinearHead(params.hidden_dim, params.embed_dim, params.dropout).to(bilinear.DEVICE)
    utils.load_checkpoint(checkpoint, model)
    X_train, X_test = data["train"][0], data["test"][0]
    results = {}
    for k in K_VALUES:
        anchors = bilinear.sample_anchors(X_train, k, seed=0)
        results[str(k)] = bilinear.evaluate(model, data, anchors, splits=["val", "test"])
        _, seconds = bilinear.timed(lambda: bilinear.predict_proba(model, X_test, anchors))
        results[str(k)]["test_inference_sec"] = seconds
        print(f">> k={k:2d}: dev accuracy {results[str(k)]['val']['accuracy']:.4f} | "
              f"test accuracy {results[str(k)]['test']['accuracy']:.4f} | {seconds:.2f}s")
    return results

# one function for all the ablation loops
def ablate_setting(data, params, name, values):
    results = {}
    for value in values:
        run_params = copy.deepcopy(params)
        setattr(run_params, name, value)
        run_params.seed = 0
        _, _, run_results = bilinear.train_model(run_params, data, os.path.join(OUT_DIR, "ablations", f"{name}_{value}"))
        results[str(value)] = run_results
        print(f">> {name}={value}: dev accuracy {run_results['val']['accuracy']:.4f} | "
              f"test accuracy {run_results['test']['accuracy']:.4f}")
    return results


def ablate(data, quick=False):
    params = load_params(OPTIMAL_PARAMS, quick)
    os.makedirs(os.path.join(OUT_DIR, "ablations"), exist_ok=True)
    print("\n=== Ablation: number of test-time anchors k ===")
    bilinear.save_json(ablate_k(data, params), os.path.join(OUT_DIR, "ablations", "k_anchors.json"))
    print("\n=== Ablation: embedding size ===")
    bilinear.save_json(ablate_setting(data, params, "embed_dim", EMBED_DIMS), os.path.join(OUT_DIR, "ablations", "embed_dim.json"))
    print("\n=== Ablation: training anchor hospital (in_dist) ===")
    bilinear.save_json(ablate_setting(data, params, "in_dist", IN_DISTS), os.path.join(OUT_DIR, "ablations", "in_dist.json"))
    print(f"\n>> Saved k_anchors.json, embed_dim.json, in_dist.json in {OUT_DIR}/ablations/")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", nargs="+", required=True, choices=["tune", "seeds", "ablate"], help="which stage(s) to run, in order")
    parser.add_argument("--quick", action="store_true", help="1 epoch per run (crash test)")
    args = parser.parse_args()

    data = bilinear.load_data()
    stages = {"tune": tune, "seeds": seed_testing, "ablate": ablate}
    for stage in args.stage:
        stages[stage](data, args.quick)