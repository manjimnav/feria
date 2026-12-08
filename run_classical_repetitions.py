"""Repeat fixed, validation-selected classical SAGRA models without retuning.

The dry-run path needs pandas/NumPy only. Actual fits use the common experiment
engine (and its TensorFlow dependency) but do not require a GPU.
"""
import argparse
from copy import deepcopy
import fcntl
import hashlib
import json
from pathlib import Path

import pandas as pd

from src.analysis import load_results


CLASSICAL_MODELS = ("persistence", "et0_ar_ols", "et0_ar_ridge", "weather_ridge",
                    "decisiontree", "extratrees", "rf", "xgb", "knn", "lasso")
DEFAULT_SEEDS = (123, 456, 789, 1011, 2025)
REPO = Path(__file__).resolve().parent


def build_plan(root, seeds=DEFAULT_SEEDS, models=CLASSICAL_MODELS):
    root = Path(root)
    seeds = tuple(int(seed) for seed in seeds)
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("Request distinct, nonempty initialization identifiers")
    if set(models) - set(CLASSICAL_MODELS):
        raise ValueError("Only reported classical models are supported")
    chosen = load_results(root / "analysis/best_per_fold.csv")
    chosen = chosen[chosen.model_name.isin(models) & chosen.selection_name.eq("NoSelection")]
    keys = ["dataset", "model_name", "selection_name", "dataset_params_test_year"]
    if chosen.empty or chosen.duplicated(keys).any() or not chosen.seed.eq(123).all():
        raise ValueError("Expected one reference configuration per station, model and year")
    if set(chosen.model_name) != set(models):
        raise ValueError("Some requested model configurations are missing")
    out = root / "classical_seed_runs"
    completed = pd.read_csv(out / "results.csv") if (out / "results.csv").exists() else pd.DataFrame()
    if not completed.empty and completed.code.duplicated().any():
        raise ValueError("Duplicate classical repetition codes")
    completed_codes = dict(zip(completed.get("code", []), completed.get("tuning_code", [])))
    rows = []
    for row in chosen.itertuples():
        metadata = json.loads((root / "runs" / row.code / "metadata.json").read_text())
        original = metadata["parameters"]
        if original["model"]["params"]["type"] != "sklearn":
            raise ValueError("A non-classical configuration entered the repetition plan")
        assert original["model"]["name"] == row.model_name
        assert original["dataset"]["name"] == row.dataset
        assert int(original["dataset"]["params"]["test_year"]) == row.dataset_params_test_year
        for seed in seeds:
            parameters = deepcopy(original)
            parameters["seed"] = seed
            code = hashlib.md5(json.dumps(parameters, sort_keys=True).encode()).hexdigest()
            saved = out / "runs" / code
            complete = (completed_codes.get(code) == row.code and
                        (saved / "test_predictions.csv").exists() and
                        (saved / "metadata.json").exists())
            rows.append({"dataset": row.dataset, "model_name": row.model_name,
                "selection_name": "NoSelection", "dataset_params_test_year": row.dataset_params_test_year,
                "seed": seed, "tuning_code": row.code, "code": code,
                "status": "complete" if complete else "pending", "parameters": parameters})
    return pd.DataFrame(rows)


def execute_plan(root, plan):
    # Import only when a real fit is requested, so planning works without TF.
    from src.experiment import ExperimentInstance

    out = Path(root) / "classical_seed_runs"
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        output = out / "results.csv"
        completed = pd.read_csv(output) if output.exists() else pd.DataFrame()
        hashes = {}
        for number, row in enumerate(plan.itertuples(), 1):
            if row.status == "complete":
                continue
            parameters = deepcopy(row.parameters)
            if row.dataset not in hashes:
                data = REPO / "data/processed_sagra_v1" / row.dataset / "data.csv"
                hashes[row.dataset] = hashlib.sha256(data.read_bytes()).hexdigest()
            if parameters.get("data_sha256") != hashes[row.dataset]:
                raise ValueError(f"Processed data changed for {row.dataset}; do not mix protocols")
            print(f"[{number}/{len(plan)}] {row.model_name} {row.dataset} "
                  f"test={row.dataset_params_test_year} initialization={row.seed}", flush=True)
            experiment = ExperimentInstance(parameters, out / "runs")
            metrics = experiment.run()
            if len(metrics) != 1 or experiment.code != row.code:
                raise ValueError("The executed fit does not match its fixed-configuration plan")
            metrics["tuning_code"] = row.tuning_code
            if not completed.empty:
                completed = completed[completed.code.ne(row.code)]
            completed = pd.concat([completed, metrics], ignore_index=True)
            temporary = output.with_suffix(".tmp")
            completed.to_csv(temporary, index=False)
            temporary.replace(output)
    return completed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-root", type=Path, default=Path("results/SAGRA/rolling_v1"))
    parser.add_argument("--models", nargs="+", choices=CLASSICAL_MODELS, default=CLASSICAL_MODELS)
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--dry-run", action="store_true", help="Audit the plan without importing TensorFlow or fitting")
    parser.add_argument("--plan", type=Path, help="Optional CSV copy of the audited execution plan")
    args = parser.parse_args(argv)
    plan = build_plan(args.result_root, args.seeds, args.models)
    print(plan.groupby(["model_name", "status"]).size().to_string(), flush=True)
    print(f"Total: {len(plan)} | pending: {plan.status.eq('pending').sum()} | "
          f"complete: {plan.status.eq('complete').sum()}", flush=True)
    if args.plan:
        args.plan.parent.mkdir(parents=True, exist_ok=True)
        plan.drop(columns="parameters").to_csv(args.plan, index=False)
    if not args.dry_run:
        execute_plan(args.result_root, plan)


if __name__ == "__main__":
    main()
