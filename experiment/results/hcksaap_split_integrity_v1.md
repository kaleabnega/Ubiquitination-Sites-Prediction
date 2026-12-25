# hCKSAAP_UbSite split-integrity audit

The released human hCKSAAP_UbSite FASTA split was audited without changing
either partition or fitting a prediction model. The audit completed on the
HPC as Slurm job `4000`. Its full report and fold manifests remain under
`/share-home/sgp2_kli/kaleab/new_kaleab_2/my_work/hcksaap-split-audit/output`.
The [method](../methods/hcksaap_split_integrity_audit.md) defines the
coordinate-verification and homology criteria.

| Measure | Result |
|---|---:|
| Published training/test records | 12,199 / 6,809 |
| Preprocessed training/test records | 12,194 / 6,804 |
| Exactly coordinate-verified training/test records | 10,996 / 6,180 |
| Training/test exact accession overlap | 0 test records |
| Training/test canonical-family overlap | 18 test records |
| Training/test identical 49-residue windows | 36 test records |
| Training/test identical 81-residue windows | 29 test records |
| Qualifying cross-split protein alignment pairs | 222 |
| Test proteins with a detected training homolog | 169 |
| Test sites on those proteins | 1,000 |

The site-coordinate convention was inferred from the training data as a
one-position offset: 10,996 exact training-window matches at offset 1 versus
6 at offset 0. Exact verification retained 90.18% of preprocessed training
records and 90.83% of preprocessed test records. The main reasons for failed
verification were out-of-range published coordinates (987 training, 544
test). Nine accessions had no accepted retrieved protein sequence.

The full-protein homology screen used MMseqs2 local alignments. A pair
qualified at **at least 30% identical residues relative to the shorter full
protein** and **at least 80% aligned coverage of that shorter protein**. The
search returned 472 qualifying unique protein pairs overall, including the
222 cross-split pairs above. The cross-split counts are observations among
retrieved UniProt proteins, not evidence that every individual site was
correctly assigned to its current UniProt coordinate. Local-alignment search
can also miss remote homologs. Therefore, the published split is accession-
disjoint but **not demonstrated homology-disjoint**; neither a zero-leakage
claim nor an exact count of biologically duplicated sites is warranted.

Two five-fold manifests were generated from the 10,996 exactly verified
training records. Canonical protein-family grouping produced 2,239 groups;
homology grouping produced 2,079 groups. Both retain both classes in every
fold, with 2,198–2,200 sites per fold. The homology-fold graph uses
only verified training proteins and 184 qualifying pairs among them; it also
unites identical 49-mers. The published test data did not determine the fold
assignments.

Artifact SHA-256 hashes:

| Artifact | SHA-256 |
|---|---|
| `audit_report.json` | `3a1974a8e2d09d5f2d1a49be7ce8e7477f7e53a30f8b1b28d39453e0fc4364f5` |
| `protein_grouped_folds.json` | `e4bb7e7bbe1e25b1a2f09f5ca41ff85fbaaff995a3a51022ff699ff21fac276f` |
| `homology_grouped_folds.json` | `7c74e09cbecb694032e390f88ec6d7df4b6bb3e21fb67c2f055d82d2efcd87ce` |

These are data-audit and validation-split artifacts, **not model-performance
results**. Because the historical test set has already been inspected in this
project, subsequent model comparisons on it are retrospective rather than
fresh confirmation.
