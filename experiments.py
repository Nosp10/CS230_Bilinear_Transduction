import argparse
import copy
import itertools
import os
import utils
import bilinear

OUT_DIR = "experiements"
BASE_PARAMS = os.path.join(OUT_DIR, "bilinear", "params.json")
OPTIMAL_PARAMS = os.path.join(OUT_DIR, "optimal_params.json")
TUNE_GRID = {
    "learning_rate": [1e-3, 3e-4],
    "dropout": [0.1, 0.3],
    "embed_dim": [64, 128],
}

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

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", nargs="+", required=True, choices=["tune"],
                        help="which stage(s) to run, in order")
    parser.add_argument("--quick", action="store_true", help="1 epoch per run (crash test)")
    args = parser.parse_args()

    data = bilinear.load_data()
    stages = {"tune": tune}
    for stage in args.stage:
        stages[stage](data, args.quick)