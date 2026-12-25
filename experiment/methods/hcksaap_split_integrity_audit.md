# hCKSAAP_UbSite split-integrity audit

The released human hCKSAAP_UbSite train/test FASTA files are retained without
reassignment. The audit reports overlap on all published records before any
filtering. It separately verifies whether each preprocessed 49-residue window
can be reconstructed at its stated protein coordinate in a current UniProt
sequence. A coordinate offset is inferred from training records only and then
applied unchanged to the test records. Published `xN` identifiers are treated
as candidate UniProt isoforms (`-N`); an isoform is accepted only after exact
window reconstruction. Verification failures and source-file hashes are
recorded, not silently discarded.

Protein-grouped five-fold assignments use the canonical accession family, so
annotated isoforms of one protein cannot cross folds. The separate
homology-grouped assignments additionally connect training proteins with an
MMseqs2 alignment meeting both of these criteria: at least 30% identical
residues divided by the shorter full-protein length, and at least 80% aligned
coverage of that shorter protein. Identical released training 49-mers also
join groups. Connected components define non-overlapping validation groups.
Only proteins passing exact coordinate verification enter the fold graph;
alignments to unverified identifiers remain available for the published-split
audit but cannot determine a verified-cohort validation fold.
The reported class counts are site-level; protein groups are the unit of
partitioning. These are *split manifests*, not model results.

The same homology rule is applied across the published train/test proteins to
audit possible sequence leakage. It does not remove test records or alter
published performance numbers. UniProt release metadata, sequence cache,
alignment file, tool version, input hashes, and fold assignments are retained
with the report. Local-alignment search may miss remote homologs, and proteins
without an exact retrieved sequence cannot be fully audited; both limitations
must accompany any downstream leakage claim.

The audit runs on the HPC GPU-node partition through
`experiment/hpc/hcksaap_split_audit.sbatch`; it uses CPUs on a compute node and
does not reserve a GPU because no model is trained. Its output directory is
`/share-home/sgp2_kli/kaleab/new_kaleab_2/my_work/hcksaap-split-audit/output`.
The key files are `audit_report.json`, `protein_grouped_folds.json`, and
`homology_grouped_folds.json`. Historical hCKSAAP test labels have already
been inspected in this project, so any newly developed model evaluated on
that test set remains retrospective; the audit cannot restore an untouched
confirmatory test.
