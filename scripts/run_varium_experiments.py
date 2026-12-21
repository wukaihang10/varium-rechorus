"""Run and summarize the VARIUM comparison using ReChorus main.py."""

import argparse
import csv
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("Grocery_LOO", "MovieLens_1M_LOO")
MODELS = {
    "BPRMF": ["--lr", "0.003", "--l2", "1e-6", "--batch_size", "2048"],
    "NeuMF": ["--lr", "0.002", "--l2", "1e-7", "--dropout", "0.2", "--batch_size", "2048"],
    "VARIUM": ["--lr", "0.001", "--batch_size", "256"],
    "VARIUM_without_memory": ["--lr", "0.001", "--batch_size", "256", "--use_memory", "0"],
}
METRICS = [f"{metric}@{k}" for k in (5, 10, 20) for metric in ("HR", "NDCG")]


def read_result(log_path, dataset, model, seed):
    raw = log_path.read_text(encoding="utf-8")
    log = "\n".join(line.removeprefix("INFO:root:") for line in raw.splitlines())
    if " END: " not in log or "Loss is Nan" in log:
        raise RuntimeError(f"Run did not finish successfully. See {log_path}")
    row = {
        "dataset": dataset,
        "model": model,
        "seed": seed,
        "device": re.search(r"^Device: (.+)$", log, re.MULTILINE)[1],
        "trained_epochs": len(re.findall(r"^Epoch +\d+ +loss=", log, re.MULTILINE)),
        "checkpoint_epoch": int(re.findall(r"^Epoch +(\d+) .+ \*$", log, re.MULTILINE)[-1]),
        "log": log_path.relative_to(ROOT).as_posix(),
    }
    for phase, label in (("dev", "Dev  After Training"), ("test", "Test After Training")):
        result = re.search(rf"^{label}: \((.+)\)$", log, re.MULTILINE)[1]
        metrics = {name: float(value) for name, value in (entry.split(":") for entry in result.split(","))}
        row.update({f"{phase}_{metric}": metrics[metric] for metric in METRICS})
    return row


def run(args, results, dataset, model, seed, child_env):
    folder = results / dataset / model / f"seed_{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    log_path = folder / "metrics.log"
    model_class = "VARIUM" if model == "VARIUM_without_memory" else model
    command = [
        sys.executable, "-u", "main.py", "--model_name", model_class,
        "--path", "../data", "--dataset", dataset,
        f"--gpu={'0' if args.device == 'cuda' else ''}", "--num_workers", "0",
        "--random_seed", str(seed), "--epoch", str(args.epochs),
        "--early_stop", str(args.patience), "--emb_size", "64",
        "--eval_batch_size", "256", "--metric", "NDCG,HR", "--topk", "5,10,20",
        "--main_metric", "NDCG@10", "--save_final_results", "0",
        "--log_file", Path(os.path.relpath(log_path, ROOT / "src")).as_posix(),
        "--model_path", Path(os.path.relpath(folder / "best.pt", ROOT / "src")).as_posix(),
        *MODELS[model],
    ]
    manifest = folder / "command.json"
    configuration = {"cwd": "src", "argv": command, "threads": args.threads}
    if (manifest.exists() and json.loads(manifest.read_text(encoding="utf-8")) == configuration
            and log_path.exists() and (folder / "best.pt").exists()):
        if " END: " in log_path.read_text(encoding="utf-8"):
            return read_result(log_path, dataset, model, seed)
    manifest.write_text(json.dumps(configuration, indent=2, ensure_ascii=False), encoding="utf-8")
    log_path.unlink(missing_ok=True)
    print(f"[{dataset}] {model}, seed {seed}, {args.device}", flush=True)
    with (folder / "console.log").open("w", encoding="utf-8") as console:
        completed = subprocess.run(command, cwd=ROOT / "src", env=child_env, stdout=console, stderr=subprocess.STDOUT)
    if completed.returncode != 0:
        raise RuntimeError(f"Run failed. See {folder / 'console.log'}")
    row = read_result(log_path, dataset, model, seed)
    if row["device"] != args.device:
        raise RuntimeError(f"Requested {args.device} but ReChorus used {row['device']}")
    print(f"  completed {row['trained_epochs']} epochs, test NDCG@10={row['test_NDCG@10']:.4f}", flush=True)
    return row


def write_csv(path, records):
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    temporary.replace(path)


def summarize(results, rows):
    write_csv(results / "runs.csv", rows)
    aggregated = []
    for dataset, model in dict.fromkeys((row["dataset"], row["model"]) for row in rows):
        matching = [row for row in rows if row["dataset"] == dataset and row["model"] == model]
        result = {"dataset": dataset, "model": model, "runs": len(matching)}
        for metric in METRICS:
            values = [row[f"test_{metric}"] for row in matching]
            result[f"{metric}_mean"] = round(statistics.mean(values), 5)
            result[f"{metric}_sd"] = round(statistics.stdev(values), 5) if len(values) > 1 else ""
        aggregated.append(result)
    write_csv(results / "summary.csv", aggregated)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="comparison", help="Result subfolder under results/.")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS)[:3])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if Path(args.name).name != args.name or args.name in (".", "..", ""):
        parser.error("--name must be a single folder name")
    results = ROOT / "results" / args.name
    child_env = os.environ.copy()
    child_env.update(OMP_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads), PYTHONIOENCODING="utf-8")
    runtime = ROOT / ".runtime"
    if args.device == "cuda" and (runtime / "torch").is_dir():
        child_env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(runtime), child_env.get("PYTHONPATH"))))
    if args.device == "cuda":
        subprocess.run(
            [sys.executable, "-c", "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"],
            env=child_env, check=True,
        )

    rows = []
    for seed in args.seeds:
        for dataset in args.datasets:
            for model in args.models:
                rows.append(run(args, results, dataset, model, seed, child_env))
                summarize(results, rows)


if __name__ == "__main__":
    main()
