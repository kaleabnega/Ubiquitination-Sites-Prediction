# hCKSAAP comparator development protocol

The five-fold homology-grouped manifest from the completed split audit fixes
the **same** 10,996-coordinate-verified hCKSAAP training records for every
development run. For outer fold *f*, fold *(f+1) mod 5* is reserved for
checkpoint selection and the remaining three folds fit the model. The
published test split is never loaded by these jobs. All models report
threshold-0.5 outer-fold MCC, accuracy, sensitivity, specificity, AUROC and
AUPRC; predictions retain source IDs for paired analyses.

The proposed SitePairNet and its matched unary ablation completed this
protocol in Slurm job `4077`. SitePairNet lost to the ablation in all five
folds. A new MMUbiPred-compatible PyTorch run uses the same input rows and
folds, with the released topology and documented training settings (Adam,
batch size 32, learning rate 0.001, epsilon 1e-7, and L1 coefficient 1e-4).
Its weights are newly fitted. It is **not** the authors' released Keras
checkpoint, which cannot be used as a held-out predictor on folds drawn from
its own training data.

DeepMVP, DeepPTMPred and Ubigo-X are named comparators, but none may be
entered in the same results table until an exact executable implementation,
required input modalities and model-training provenance are verified.
DeepMVP's public repository exposes a training command but its published
predictor is an ensemble of ten architectures selected through a genetic
search and trained on PTMAtlas. DeepPTMPred requires ESM-derived and
structure-derived inputs; its released training protocol is not a
drop-in 49-residue-window model. Ubigo-X combines two image-based ResNet34
predictors with a structural/functional XGBoost predictor and weighted
voting; its paper describes a web server, but an exact reusable training
implementation and all requisite features have not yet been verified.
Replacing any of these with an approximation or applying a checkpoint with
unresolved overlap to the hCKSAAP development folds would not constitute a
fair head-to-head comparison. Their status remains **pending provenance and
feasibility**, not zero performance or failure.

Sources: [DeepMVP code](https://github.com/bzhanglab/DeepMVP),
[DeepPTMPred code](https://github.com/kuikui-wang/DeepPTMPred),
[Ubigo-X paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC12303043/).
