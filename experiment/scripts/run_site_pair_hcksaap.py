#!/usr/bin/env python3
"""Training-only, homology-grouped hCKSAAP architecture runs.

No test FASTA, published model checkpoint, or test predictions are read here.
An outer fold is evaluated once after its checkpoint is selected on a different
inner fold. The remaining three folds are used for fitting.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiment" / "src"))
from ubipred.benchmark_sources import atomic_json, digest, load_sources, validate_rows  # noqa: E402
from ubipred.fasta import ALPHABET  # noqa: E402
from ubipred.model import MMUbiPredCompatible  # noqa: E402
from ubipred.site_pair_network import SitePairNetwork  # noqa: E402


def read_json(path: Path):
    return json.loads(path.read_text())


def normalized_aaindex(path: Path) -> torch.Tensor:
    raw = np.loadtxt(path, dtype=np.float32)
    if raw.shape != (31, 20):
        raise ValueError(f"Unexpected AAindex table shape: {raw.shape}")
    span = raw.max(axis=1, keepdims=True) - raw.min(axis=1, keepdims=True)
    if np.any(span == 0):
        raise ValueError("AAindex has a constant property")
    lookup = ((raw - raw.min(axis=1, keepdims=True)) / span).T
    return torch.tensor(np.concatenate([lookup, np.zeros((1, 31), np.float32)]))


def metrics(labels: np.ndarray, probabilities: np.ndarray) -> dict:
    labels = np.asarray(labels, dtype=np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if len(labels) != len(probabilities) or set(labels.tolist()) != {0, 1}:
        raise ValueError("Binary labels/probabilities must be aligned and contain both classes")
    predicted = probabilities >= 0.5
    tp = int(np.sum((labels == 1) & predicted))
    tn = int(np.sum((labels == 0) & ~predicted))
    fp = int(np.sum((labels == 0) & predicted))
    fn = int(np.sum((labels == 1) & ~predicted))
    denominator = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / denominator if denominator else 0.0
    order = np.argsort(probabilities, kind="mergesort")
    ranks = np.empty(len(labels), dtype=np.float64)
    cursor = 0
    while cursor < len(labels):
        stop = cursor + 1
        while stop < len(labels) and probabilities[order[stop]] == probabilities[order[cursor]]:
            stop += 1
        ranks[order[cursor:stop]] = (cursor + 1 + stop) / 2
        cursor = stop
    positives = tp + fn
    negatives = tn + fp
    auroc = (ranks[labels == 1].sum() - positives * (positives + 1) / 2) / (positives * negatives)
    descending = order[::-1]
    sorted_labels = labels[descending]
    sorted_probs = probabilities[descending]
    ap_numerator = 0.0
    seen_positive = 0
    cursor = 0
    while cursor < len(labels):
        stop = cursor + 1
        while stop < len(labels) and sorted_probs[stop] == sorted_probs[cursor]:
            stop += 1
        new_positive = int(sorted_labels[cursor:stop].sum())
        seen_positive += new_positive
        ap_numerator += new_positive * seen_positive / stop
        cursor = stop
    return {
        "mcc": float(mcc), "accuracy": (tp + tn) / len(labels),
        "sensitivity": tp / positives, "specificity": tn / negatives,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        "auroc": float(auroc), "auprc": ap_numerator / positives,
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "support": {"negative": negatives, "positive": positives, "total": len(labels)},
        "threshold": 0.5,
    }


def atomic_torch(path: Path, payload) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def predict(model, tokens, labels, indices, batch_size, device):
    model.eval()
    output = []
    with torch.no_grad():
        for batch in DataLoader(TensorDataset(tokens[indices]), batch_size=batch_size):
            output.append(torch.sigmoid(model(batch[0].to(device))).cpu().numpy())
    probabilities = np.concatenate(output)
    return probabilities, metrics(labels[indices], probabilities)


def run_one(config, fold, mode, tokens, labels, source_ids, output_dir, aaindex, device):
    outer_fold = fold
    inner_fold = (fold + 1) % 5
    fit_idx = np.flatnonzero((folds := config["record_folds"]) != outer_fold)
    fit_idx = fit_idx[folds[fit_idx] != inner_fold]
    inner_idx = np.flatnonzero(folds == inner_fold)
    outer_idx = np.flatnonzero(folds == outer_fold)
    if min(len(fit_idx), len(inner_idx), len(outer_idx)) == 0:
        raise ValueError("Empty training/validation partition")
    run_dir = output_dir / f"fold_{fold}" / mode
    run_dir.mkdir(parents=True, exist_ok=True)
    result_path = run_dir / "result.json"
    if result_path.exists():
        result = read_json(result_path)
        if result["outer_fold"] != fold or result["mode"] != mode:
            raise ValueError("Existing result belongs to a different fold/mode")
        print(f"fold={fold} mode={mode} already complete", flush=True)
        return result

    seed = config["seed"] + fold
    seed_all(seed)
    if mode == "mmubipred_compatible":
        model = MMUbiPredCompatible(
            aaindex, l1_coefficient=config["l1_coefficient"]
        ).to(device)
    else:
        model = SitePairNetwork(
            aaindex, mode=mode, hidden=config["hidden"], pair_dim=config["pair_dim"],
            dropout=config["dropout"], offsets=tuple(config["pair_distances"]),
        ).to(device)
    optimizer_class = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}[
        config.get("optimizer", "adamw")
    ]
    optimizer = optimizer_class(
        model.parameters(), lr=config["learning_rate"],
        weight_decay=config["weight_decay"],
        eps=config.get("optimizer_epsilon", 1e-8),
    )
    loss_fn = nn.BCEWithLogitsLoss()
    state_path = run_dir / "last_epoch.pt"
    best_path = run_dir / "inner_selected.pt"
    history = []
    best_mcc = float("-inf")
    best_epoch = 0
    first_epoch = 1
    if state_path.exists():
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["cpu_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        history = state["history"]
        best_mcc = state["best_mcc"]
        best_epoch = state["best_epoch"]
        first_epoch = state["epoch"] + 1
        if best_epoch and not best_path.exists():
            raise FileNotFoundError("Selected checkpoint missing during resume")
        print(f"fold={fold} mode={mode} resuming at epoch={first_epoch}", flush=True)
    print(f"fold={fold} mode={mode} fit={len(fit_idx)} inner={len(inner_idx)} "
          f"outer={len(outer_idx)} parameters={sum(p.numel() for p in model.parameters())}", flush=True)
    for epoch in range(first_epoch, config["epochs"] + 1):
        model.train()
        generator = torch.Generator().manual_seed(seed * 1000 + epoch)
        loader = DataLoader(TensorDataset(tokens[fit_idx], torch.tensor(labels[fit_idx], dtype=torch.float32)),
                            batch_size=config["batch_size"], shuffle=True, generator=generator,
                            pin_memory=device.type == "cuda", num_workers=0)
        loss_sum = 0.0
        for batch_tokens, batch_labels in loader:
            batch_tokens = batch_tokens.to(device, non_blocking=True)
            batch_labels = batch_labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(batch_tokens), batch_labels)
            if mode == "mmubipred_compatible":
                loss = loss + model.regularization_loss()
            loss.backward()
            if config.get("gradient_clip_norm") is not None:
                nn.utils.clip_grad_norm_(model.parameters(), config["gradient_clip_norm"])
            optimizer.step()
            loss_sum += float(loss.item()) * len(batch_tokens)
        _, inner_metrics = predict(model, tokens, labels, inner_idx, config["batch_size"], device)
        entry = {"epoch": epoch, "training_loss": loss_sum / len(fit_idx),
                 "inner_validation": inner_metrics}
        history.append(entry)
        if inner_metrics["mcc"] > best_mcc:
            best_mcc = inner_metrics["mcc"]
            best_epoch = epoch
            atomic_torch(best_path, {"model": model.state_dict(), "epoch": epoch,
                                     "selection_mcc": best_mcc})
        atomic_torch(state_path, {
            "epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "history": history, "best_mcc": best_mcc, "best_epoch": best_epoch,
            "cpu_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
        })
        atomic_json(run_dir / "history.json", history)
        print(f"fold={fold} mode={mode} epoch={epoch:02d} loss={entry['training_loss']:.5f} "
              f"inner_mcc={inner_metrics['mcc']:.5f} best_epoch={best_epoch}", flush=True)
    selected = torch.load(best_path, map_location="cpu", weights_only=False)
    model.load_state_dict(selected["model"])
    probabilities, outer_metrics = predict(model, tokens, labels, outer_idx,
                                           config["batch_size"], device)
    np.savez_compressed(run_dir / "outer_predictions.npz", source_ids=np.asarray(source_ids)[outer_idx],
                        labels=labels[outer_idx], probabilities=probabilities)
    result = {
        "mode": mode, "outer_fold": outer_fold, "inner_fold": inner_fold,
        "fit_records": len(fit_idx), "inner_records": len(inner_idx), "outer_records": len(outer_idx),
        "seed": seed, "epochs_completed": len(history), "best_epoch": best_epoch,
        "inner_selected_mcc": best_mcc, "outer_metrics": outer_metrics,
        "outer_predictions_sha256": digest(run_dir / "outer_predictions.npz"),
        "checkpoint_sha256": digest(best_path), "test_accessed": False,
    }
    atomic_json(result_path, result)
    print(f"fold={fold} mode={mode} outer_mcc={outer_metrics['mcc']:.5f}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--audit-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--fold", type=int, action="append")
    parser.add_argument("--preflight-only", action="store_true",
                        help="Check training data, hashes, folds, and dependencies without fitting")
    args = parser.parse_args()
    config = read_json(args.config)
    if config["modes"] not in (["unary", "pair"], ["mmubipred_compatible"]):
        raise ValueError("Expected the frozen ablation pair or MMUbiPred-compatible reference")
    if config["epochs"] != 15:
        raise ValueError("The development protocol requires 15 full epochs")
    benchmark_config_path = ROOT / config["source_benchmark_config"]
    benchmark = read_json(benchmark_config_path)
    audit_contract = read_json(args.audit_dir / "audit_contract.json")
    if audit_contract["config_sha256"] != digest(benchmark_config_path):
        raise ValueError("Benchmark protocol differs from audited protocol")
    for spec, expected in zip(benchmark["sources"]["train"], audit_contract["source_sha256"]["train"]):
        if digest(args.source_dir / spec["filename"]) != expected:
            raise ValueError(f"Training source checksum differs from audit: {spec['filename']}")
    fold_path = args.audit_dir / "homology_grouped_folds.json"
    cache_path = args.audit_dir / "uniprot_sequences.json"
    audit_report = read_json(args.audit_dir / "audit_report.json")
    if digest(cache_path) != audit_report["provenance"]["uniprot_cache_sha256"]:
        raise ValueError("Audited UniProt sequence cache changed")
    rows, preprocessing = load_sources(benchmark, "train", args.source_dir, args.source_dir)
    verified, validation = validate_rows(rows, read_json(cache_path)["sequences"],
                                         audit_report["coordinate_offset"])
    if validation != audit_report["exact_verification"]["train"]:
        raise ValueError("Verified training cohort differs from completed audit")
    manifest = read_json(fold_path)
    fold_by_id = {item["source_id"]: item for item in manifest["sites"]}
    if len(fold_by_id) != len(verified) or len(manifest["sites"]) != len(verified):
        raise ValueError("Fold manifest and verified cohort have different cardinalities")
    folds = np.empty(len(verified), dtype=np.int64)
    labels = np.empty(len(verified), dtype=np.int64)
    tokens = torch.empty((len(verified), 49), dtype=torch.long)
    source_ids = []
    token_index = {residue: index for index, residue in enumerate(ALPHABET)}
    for index, row in enumerate(verified):
        entry = fold_by_id[row["source_id"]]
        if entry["label"] != row["label"] or entry["accession"] != row["accession"]:
            raise ValueError("Fold manifest row differs from source")
        folds[index] = entry["fold"]
        labels[index] = row["label"]
        tokens[index] = torch.tensor([token_index[residue] for residue in row["window_49"]])
        source_ids.append(row["source_id"])
    if set(folds.tolist()) != set(range(5)):
        raise ValueError("Expected five nonempty homology-grouped folds")
    if not all(set(labels[folds == fold]) == {0, 1} for fold in range(5)):
        raise ValueError("A fold lacks a label class")
    aaindex_path = ROOT / "replication/MMUbiPred/aaindex31.txt"
    contract = {
        "config_sha256": digest(args.config), "benchmark_sha256": digest(benchmark_config_path),
        "train_sources_sha256": audit_contract["source_sha256"]["train"],
        "audit_report_sha256": digest(args.audit_dir / "audit_report.json"),
        "homology_fold_sha256": digest(fold_path), "aaindex_sha256": digest(aaindex_path),
        "model_sha256": digest(ROOT / "experiment/src/ubipred/site_pair_network.py"),
        "reference_model_sha256": digest(ROOT / "experiment/src/ubipred/model.py"),
        "runner_sha256": digest(Path(__file__)), "verified_training_records": len(verified),
        "preprocessed_training_records": preprocessing["preprocessed_sites"],
        "published_test_accessed": False,
    }
    contract_path = args.output_dir / "contract.json"
    if contract_path.exists() and read_json(contract_path) != contract:
        raise ValueError("Run contract changed; use a new output directory")
    chosen_folds = args.fold if args.fold is not None else config["outer_folds"]
    if len(set(chosen_folds)) != len(chosen_folds) or set(chosen_folds) - set(range(5)):
        raise ValueError("Fold selection must contain unique values in [0, 4]")
    aaindex = normalized_aaindex(aaindex_path)
    if args.preflight_only:
        print(json.dumps({"status": "preflight passed; no training", "verified_training": len(verified),
                          "fold_support": manifest["fold_support"], "chosen_folds": chosen_folds,
                          "test_accessed": False}, indent=2), flush=True)
        return
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda" or not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Training must run inside a GPU-allocated Slurm job")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    atomic_json(contract_path, contract)
    print(f"device={device} slurm_job={os.environ['SLURM_JOB_ID']} "
          f"verified_training={len(verified)} folds={chosen_folds} test_accessed=False", flush=True)
    runtime_config = {**config, "record_folds": folds}
    results = []
    for fold in chosen_folds:
        for mode in config["modes"]:
            results.append(run_one(runtime_config, fold, mode, tokens, labels, source_ids,
                                   args.output_dir, aaindex, device))
    if len(chosen_folds) == 5 and config["modes"] == ["unary", "pair"]:
        pair = {result["outer_fold"]: result for result in results if result["mode"] == "pair"}
        unary = {result["outer_fold"]: result for result in results if result["mode"] == "unary"}
        differences = [pair[f]["outer_metrics"]["mcc"] - unary[f]["outer_metrics"]["mcc"]
                       for f in range(5)]
        summary = {
            "status": "training-only grouped pilot complete", "test_accessed": False,
            "fold_results": results, "paired_mcc_differences": differences,
            "mean_pair_minus_unary_mcc": float(np.mean(differences)),
            "folds_pair_exceeds_unary": sum(value > 0 for value in differences),
            "mean_pair_mcc": float(np.mean([pair[f]["outer_metrics"]["mcc"] for f in range(5)])),
            "mean_unary_mcc": float(np.mean([unary[f]["outer_metrics"]["mcc"] for f in range(5)])),
            "interpretation": "Ablation pilot, not a comparison to the released MMUbiPred checkpoint",
        }
        atomic_json(args.output_dir / "summary.json", summary)
        print(json.dumps({key: value for key, value in summary.items() if key != "fold_results"},
                         indent=2), flush=True)
    elif len(chosen_folds) == 5 and config["modes"] == ["mmubipred_compatible"]:
        scores = [result["outer_metrics"]["mcc"] for result in results]
        summary = {
            "status": "training-only grouped reference complete", "test_accessed": False,
            "model": "mmubipred_compatible", "fold_results": results,
            "mean_outer_mcc": float(np.mean(scores)),
            "standard_deviation_outer_mcc": float(np.std(scores, ddof=1)),
            "note": "New PyTorch weights; not the released Keras checkpoint",
        }
        atomic_json(args.output_dir / "summary.json", summary)
        print(json.dumps({key: value for key, value in summary.items() if key != "fold_results"},
                         indent=2), flush=True)


if __name__ == "__main__":
    main()
