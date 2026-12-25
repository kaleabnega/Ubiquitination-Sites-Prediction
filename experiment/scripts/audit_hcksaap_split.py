#!/usr/bin/env python3
"""Audit released hCKSAAP coordinates, overlap, and grouped validation splits.

This is a data audit only. It never fits a predictor or changes the published
train/test allocation. UniProt sequences are accepted only when the released
49-mer matches exactly at the training-inferred coordinate convention.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiment" / "src"))
from ubipred.benchmark_sources import (  # noqa: E402
    UNIPROT_ACCESSION_PATTERN, atomic_json, coordinate_offset, digest,
    fetch_isoform_fasta, load_sources, matching_coordinate_offsets,
    published_isoform_candidate, validate_rows,
)
from ubipred.fasta import iter_fasta  # noqa: E402


def canonical_family(accession: str) -> str:
    candidate = published_isoform_candidate(accession)
    if candidate:
        return candidate.split("-")[0]
    return accession.split("-")[0]


class UnionFind:
    def __init__(self, keys):
        self.parent = {key: key for key in keys}

    def root(self, key):
        parent = self.parent[key]
        if parent != key:
            self.parent[key] = self.root(parent)
        return self.parent[key]

    def join(self, left, right):
        a, b = self.root(left), self.root(right)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def source_rows(config, source_dir, split):
    result = []
    for spec in config["sources"][split]:
        source_file = source_dir / spec["filename"]
        if not source_file.is_file():
            raise FileNotFoundError(source_file)
        for header, sequence in iter_fasta(source_file):
            accession, separator, position = header.rpartition("|")
            if not separator or not position.isdigit():
                raise ValueError(f"Unparseable source header: {header}")
            result.append((accession, int(position), sequence, spec["label"]))
    return result


def raw_overlap(train, test):
    accession = {row[0] for row in train}
    families = {canonical_family(row[0]) for row in train}
    sites = {(row[0], row[1]) for row in train}
    family_sites = {(canonical_family(row[0]), row[1]) for row in train}
    windows_49 = {row[2][16:65] for row in train if len(row[2]) == 81}
    windows_81 = {row[2] for row in train}
    return {
        "train_sites": len(train), "test_sites": len(test),
        "test_exact_accession_overlap": sum(row[0] in accession for row in test),
        "test_canonical_family_overlap": sum(canonical_family(row[0]) in families for row in test),
        "test_exact_accession_coordinate_overlap": sum((row[0], row[1]) in sites for row in test),
        "test_canonical_family_coordinate_overlap": sum(
            (canonical_family(row[0]), row[1]) in family_sites for row in test
        ),
        "test_exact_49mer_overlap": sum(
            len(row[2]) == 81 and row[2][16:65] in windows_49 for row in test
        ),
        "test_exact_81mer_overlap": sum(row[2] in windows_81 for row in test),
    }


def session_with_retries():
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry

    session = requests.Session()
    session.headers["User-Agent"] = "hCKSAAP-split-audit/1.0 (academic research)"
    retry = Retry(total=6, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504))
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


def fetch_sequences(rows, cache_file):
    cache = json.loads(cache_file.read_text()) if cache_file.exists() else {
        "schema_version": 1, "sequences": {}, "isoform_resolution": {}, "response_provenance": {},
    }
    if cache.get("schema_version") != 1:
        raise ValueError("Unsupported sequence-cache schema")
    sequences = cache["sequences"]
    required = sorted({row["accession"] for row in rows})
    missing = [key for key in required if key not in sequences]
    ordinary = [key for key in missing if UNIPROT_ACCESSION_PATTERN.fullmatch(key)]
    isoforms = [(key, published_isoform_candidate(key)) for key in missing
                if published_isoform_candidate(key)]
    unsupported = set(missing) - set(ordinary) - {key for key, _ in isoforms}
    if unsupported:
        raise ValueError(f"Unsupported identifiers: {sorted(unsupported)[:10]}")
    session = session_with_retries()
    for start in range(0, len(ordinary), 40):
        batch = ordinary[start:start + 40]
        query = " OR ".join(f"accession:{key}" for key in batch)
        response = session.get("https://rest.uniprot.org/uniprotkb/search", params={
            "query": f"({query})", "format": "tsv", "fields": "accession,sequence",
            "size": 500, "includeIsoform": "false",
        }, timeout=120)
        response.raise_for_status()
        for line in response.text.splitlines()[1:]:
            accession, sequence = line.split("\t", 1)
            if accession in batch:
                sequences[accession] = sequence.strip().upper()
        cache["response_provenance"] = {
            key: value for key, value in response.headers.items()
            if key.lower() in ("x-uniprot-release", "x-uniprot-release-date")
        }
        atomic_json(cache_file, cache)
        print(f"UniProt canonical {min(start + 40, len(ordinary))}/{len(ordinary)}", flush=True)
        time.sleep(0.1)
    for index, (accession, candidate) in enumerate(isoforms, 1):
        if accession in cache["isoform_resolution"]:
            continue
        sequence, provenance = fetch_isoform_fasta(session, candidate)
        offsets = matching_coordinate_offsets(rows, accession, sequence) if sequence else []
        cache["isoform_resolution"][accession] = {
            "candidate": candidate,
            "status": "validated_candidate" if offsets else (
                "not_found" if sequence is None else "published_window_mismatch"
            ),
            "matching_coordinate_offsets": offsets,
            "response_provenance": provenance,
        }
        if offsets:
            sequences[accession] = sequence
        atomic_json(cache_file, cache)
        if index % 20 == 0 or index == len(isoforms):
            print(f"UniProt isoforms {index}/{len(isoforms)}", flush=True)
        time.sleep(0.1)
    return cache, required


def write_fasta(sequences, destination):
    with destination.open("w") as handle:
        for accession in sorted(sequences):
            handle.write(f">{accession}\n{sequences[accession]}\n")


def homology_edges(alignment_file, min_identity, min_coverage):
    raw = 0
    qualifying = set()
    with alignment_file.open() as handle:
        for line in handle:
            fields = line.rstrip("\n").split("\t")
            if len(fields) != 8:
                raise ValueError(f"Unexpected MMseqs2 alignment: {line[:120]}")
            query, target, nident, qcov, tcov, qlen, tlen, _ = fields
            if query == target:
                continue
            raw += 1
            qlen, tlen = int(qlen), int(tlen)
            if not min(qlen, tlen):
                continue
            identity = int(nident) / min(qlen, tlen)
            shorter_coverage = float(qcov if qlen <= tlen else tcov)
            if identity >= min_identity and shorter_coverage >= min_coverage:
                qualifying.add(tuple(sorted((query, target))))
    return raw, sorted(qualifying)


def group_components(proteins, edges, train_rows):
    uf = UnionFind(proteins)
    families = {}
    for accession in proteins:
        family = canonical_family(accession)
        if family in families:
            uf.join(accession, families[family])
        else:
            families[family] = accession
    for left, right in edges:
        # Alignments involving an accession that failed exact coordinate
        # verification cannot define groups in the verified training cohort.
        if left in uf.parent and right in uf.parent:
            uf.join(left, right)
    # Identical local windows across proteins must not straddle validation folds.
    windows = {}
    for row in train_rows:
        accession, sequence = row["accession"], row["window_49"]
        if accession not in uf.parent:
            continue
        if sequence in windows:
            uf.join(accession, windows[sequence])
        else:
            windows[sequence] = accession
    return {accession: uf.root(accession) for accession in proteins}


def assign_folds(rows, group_by_accession, count, seed):
    group_counts = defaultdict(lambda: [0, 0])
    for row in rows:
        group_counts[group_by_accession[row["accession"]]][row["label"]] += 1
    if len(group_counts) < count:
        raise ValueError("Fewer protein groups than requested folds")
    rng = random.Random(seed)
    groups = sorted(group_counts)
    rng.shuffle(groups)
    groups.sort(key=lambda key: max(group_counts[key]), reverse=True)
    total = [sum(values[label] for values in group_counts.values()) for label in (0, 1)]
    fold_counts = [[0, 0] for _ in range(count)]
    assignment = {}
    for index, group in enumerate(groups):
        values = group_counts[group]
        options = list(range(count)) if index >= count else [index]
        def score(fold):
            # Minimize the change in the *global* squared class imbalance.
            # Scoring only the candidate fold against its target mistakenly
            # rewards already-full folds and can starve the remaining folds.
            delta = sum(
                ((fold_counts[fold][label] + values[label]) ** 2
                 - fold_counts[fold][label] ** 2) / max(1, total[label] ** 2)
                for label in (0, 1)
            )
            return (delta, sum(fold_counts[fold]), fold)
        chosen = min(options, key=score)
        assignment[group] = chosen
        for label in (0, 1):
            fold_counts[chosen][label] += values[label]
    for fold in range(count):
        if min(fold_counts[fold]) == 0:
            raise ValueError(f"Fold {fold} lacks one class: {fold_counts}")
    sites = [{"source_id": row["source_id"], "accession": row["accession"],
              "label": row["label"], "fold": assignment[group_by_accession[row["accession"]]]}
             for row in rows]
    return {"sites": sites, "fold_support": fold_counts,
            "groups": len(group_counts), "folds": count, "seed": seed}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mmseqs", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--min-global-identity", type=float, default=0.30)
    parser.add_argument("--min-shorter-coverage", type=float, default=0.80)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not (0 < args.min_global_identity <= 1 and 0 < args.min_shorter_coverage <= 1):
        parser.error("Identity and coverage thresholds must be in (0,1]")
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    config = json.loads(args.config.read_text())
    if config["benchmark"] != "hcksaap":
        raise ValueError("This audit is restricted to hCKSAAP")
    raw = {split: source_rows(config, args.source_dir, split) for split in ("train", "test")}
    train, train_prep = load_sources(config, "train", args.source_dir, args.source_dir)
    test, test_prep = load_sources(config, "test", args.source_dir, args.source_dir)
    contract = {"config_sha256": digest(args.config), "source_sha256": {
        split: [digest(args.source_dir / spec["filename"]) for spec in config["sources"][split]]
        for split in ("train", "test")},
        "min_global_identity": args.min_global_identity,
        "min_shorter_coverage": args.min_shorter_coverage,
        "folds": args.folds, "seed": args.seed}
    contract_file = out / "audit_contract.json"
    if contract_file.exists() and json.loads(contract_file.read_text()) != contract:
        raise ValueError("Audit inputs changed; use a new output directory")
    atomic_json(contract_file, contract)
    print("Loaded published sources; fetching UniProt proteins", flush=True)
    cache, required = fetch_sequences(train + test, out / "uniprot_sequences.json")
    sequences = cache["sequences"]
    offset, offset_counts = coordinate_offset(train, sequences, "infer_from_training")
    verified_train, train_validation = validate_rows(train, sequences, offset)
    verified_test, test_validation = validate_rows(test, sequences, offset)
    proteins = {key: sequences[key] for key in required if key in sequences}
    fasta = out / "retrieved_proteins.fasta"
    write_fasta(proteins, fasta)
    alignment_file = out / "mmseqs_all_vs_all.tsv"
    if not alignment_file.exists():
        subprocess.run([str(args.mmseqs), "easy-search", str(fasta), str(fasta),
                        str(alignment_file), str(out / "mmseqs_tmp"),
                        "--min-seq-id", "0.0", "-s", "7.5", "-e", "0.001",
                        "--max-seqs", "20000", "-a", "--threads", str(args.threads),
                        "--format-output", "query,target,nident,qcov,tcov,qlen,tlen,evalue"],
                       check=True)
    raw_alignments, edges = homology_edges(
        alignment_file, args.min_global_identity, args.min_shorter_coverage
    )
    train_accessions = {row["accession"] for row in train}
    test_accessions = {row["accession"] for row in test}
    protein_groups = {accession: canonical_family(accession)
                      for accession in {row["accession"] for row in verified_train}}
    verified_accessions = set(protein_groups)
    train_edges = [(left, right) for left, right in edges
                   if left in verified_accessions and right in verified_accessions]
    homology_groups = group_components(
        set(protein_groups), train_edges, verified_train
    )
    protein_folds = assign_folds(verified_train, protein_groups, args.folds, args.seed)
    homology_folds = assign_folds(verified_train, homology_groups, args.folds, args.seed)
    atomic_json(out / "protein_grouped_folds.json", protein_folds)
    atomic_json(out / "homology_grouped_folds.json", homology_folds)
    test_homologs = {test_id for left, right in edges
                     for train_id, test_id in ((left, right), (right, left))
                     if train_id in train_accessions and test_id in test_accessions}
    report = {
        "status": "audit complete; no predictor fitted; published split unchanged",
        "source": {"train": train_prep, "test": test_prep},
        "raw_published_overlap": raw_overlap(raw["train"], raw["test"]),
        "training_coordinate_match_counts": offset_counts,
        "coordinate_offset": offset,
        "exact_verification": {"train": train_validation, "test": test_validation},
        "retrieved_proteins": len(proteins),
        "homology": {"definition": "nident/min(full protein lengths) >= identity and aligned fraction of shorter protein >= coverage",
                     "min_global_identity": args.min_global_identity,
                     "min_shorter_coverage": args.min_shorter_coverage,
                     "raw_nonself_alignments": raw_alignments,
                     "qualifying_pairs": len(edges),
                     "train_test_qualifying_pairs": sum(
                         (left in train_accessions and right in test_accessions) or
                         (right in train_accessions and left in test_accessions)
                         for left, right in edges),
                     "test_sites_with_training_homolog": sum(
                         row["accession"] in test_homologs for row in test
                     ),
                     "test_proteins_with_training_homolog": len(test_homologs),
                     "unretrieved_accessions": sorted(set(required) - set(proteins)),
                     "caveat": "MMseqs2 is a local-alignment search; undetected remote homology is possible."},
        "validation_manifests": {
            "protein_grouped": {"file": "protein_grouped_folds.json",
                                "groups": protein_folds["groups"],
                                "fold_support": protein_folds["fold_support"]},
            "homology_grouped": {"file": "homology_grouped_folds.json",
                                 "groups": homology_folds["groups"],
                                 "fold_support": homology_folds["fold_support"],
                                 "verified_training_proteins": len(verified_accessions),
                                 "qualifying_pairs_within_verified_training": len(train_edges)},
        },
        "interpretation": "Fold manifests are for future training-only validation; published test results are retrospective, not new confirmation.",
        "provenance": {"uniprot_cache_sha256": digest(out / "uniprot_sequences.json"),
                       "alignment_sha256": digest(alignment_file),
                       "mmseqs_version": subprocess.check_output(
                           [str(args.mmseqs), "version"], text=True).strip()},
    }
    atomic_json(out / "audit_report.json", report)
    print(json.dumps({"report": str(out / "audit_report.json"),
                      "verified_train": train_validation["retained"],
                      "verified_test": test_validation["retained"],
                      "train_test_homologous_pairs": report["homology"]["train_test_qualifying_pairs"]},
                     indent=2), flush=True)


if __name__ == "__main__":
    main()
