# SitePairNet hCKSAAP architecture pilot

SitePairNet is a single-head, end-to-end 49-residue ubiquitination-site
predictor. At each position it joins a learned amino-acid embedding with the
same 31 normalized AAindex properties used in the released benchmark. Parallel
depthwise convolutions (widths 3, 5, and 9) learn local motif features. A
contextual representation of the central lysine queries the local sequence.
The proposed operation additionally forms learned, position-weighted
interactions between residues separated by one to five positions. These
features join the central and pooled motif representations before one
classifier. There is no pretrained language model, structure input, or
ensemble of separately trained predictors.

The matched unary ablation replaces the multiplicative pair features with
additive features while keeping all parameter shapes, optimization settings,
and input data unchanged. This tests whether explicit pair interactions add
value beyond local convolutions and the same readout capacity. It does not
establish that every architectural component is new to the literature.

The first experiment uses the previously audited hCKSAAP_UbSite human
training cohort: 10,996 records with exact UniProt coordinate and published
49-mer verification. The training-only homology-grouped five-fold manifest
was produced by the [split audit](hcksaap_split_integrity_audit.md). For
outer fold *f*, fold *(f+1) mod 5* selects the checkpoint by MCC at threshold
0.5; the remaining three folds fit the network. All 15 epochs run without
early stopping, and the earliest epoch wins ties. Only the selected
checkpoint predicts the untouched outer fold. Both modes use the same seed
and partitions. The job records every fold's predictions and metrics, the
paired MCC differences, artifact hashes, and epoch-level resume state.

This is an **architecture-ablation pilot**, not a head-to-head result against
the released MMUbiPred checkpoint. Its 10,996-record subset was chosen for
homology-grouped validation; the eventual dataset-specific comparison would
require a separately frozen full-training refit and an explicitly reported
comparison on the same published test rows. The historical test set has
already been examined in this project, so such a result would be
retrospective rather than fresh confirmation. The present job does not load
test FASTA files or the authors' model checkpoint.

The Slurm job uses one GPU from the `cvlab-a5000` partition, without naming a
node. The code and data audit are pinned by SHA-256 in the output contract.
Resubmission skips completed fold/mode pairs and resumes interrupted pairs
from the last completed epoch.
