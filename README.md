# CIFAR-100 class unlearning

Compare fresh retain-only retraining, SISA replay, and the Spotter CIFAR-100 adaptation after deleting one fine-label class. The default request deletes `apple`. Its index comes from torchvision’s official class mapping. Each classifier always has 100 outputs. The original single model and the original SISA ensemble are separate baselines. [Professor’s report](REPORT.md)

## Setup

Commands below use PowerShell, Python 3.13, and a compatible NVIDIA driver. Run from the repository root. The measured environment used Python 3.13.7, PyTorch 2.12.0+cu126, torchvision 0.27.0+cu126, an NVIDIA RTX 4050 Laptop GPU, and driver 610.62.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.12.0+cu126 torchvision==0.27.0+cu126 --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe experiment.py download
```

If the original host times out, use the mirror and the built-in archive verification. The archive must match torchvision’s MD5 before extraction. torchvision also verifies the extracted train, test, and metadata files. [Mirror file](https://huggingface.co/datasets/nakroy/cifar100-python/blob/main/cifar-100-python.tar.gz)

```powershell
New-Item -ItemType Directory -Force data | Out-Null
curl.exe -fL https://huggingface.co/datasets/nakroy/cifar100-python/resolve/main/cifar-100-python.tar.gz -o data/cifar-hf.tar.gz
.\.venv\Scripts\python.exe experiment.py download --archive data/cifar-hf.tar.gz
```

## Run, resume, or evaluate

```powershell
.\.venv\Scripts\python.exe experiment.py run --profile smoke
.\.venv\Scripts\python.exe experiment.py run --profile full
.\.venv\Scripts\python.exe experiment.py evaluate --profile full
```

The same `run` command resumes from the most recent saved single-model epoch or SISA stage. `train` runs the training stages without test evaluation. `evaluate` uses available final checkpoints, marks missing rows as “not measured,” and rebuilds the CSVs and figures. Use a fresh `--out` directory for a different seed, device, forget class, or configuration. Run at most one writer per output directory.

```powershell
.\.venv\Scripts\python.exe experiment.py run --profile full --forget pear --seed 43 --out runs/pear-43
.\.venv\Scripts\python.exe experiment.py run --profile smoke --device cpu --out runs/smoke-cpu
```

| Profile | Fit pool | Single-model epochs | SISA epochs per cumulative stage | Spotter epochs | Output |
| --- | ---: | ---: | ---: | ---: | --- |
| Smoke | 1,200 | 1 | 1 | 1 | `runs/smoke` |
| Full | 48,000 | 20 | 8 | 10 | `runs/full` |

Both profiles reserve 20 examples per class from the official training split and use all 10,000 official test images. In the full profile, the four cumulative SISA stages give an example budget equal to 20 epochs over the fit pool before deletion. Smoke uses a one-epoch minimum per stage to exercise every checkpoint and has a larger SISA example budget than the one-epoch baseline. Use smoke to verify the pipeline. Training uses seeded crop/flip augmentation, SGD with momentum, cosine learning-rate decay, and deterministic PyTorch algorithms. Supported CUDA devices use BF16 autocast for supervised training. Spotter and evaluation run in FP32.

## Methods and metrics

- **Naive retraining** starts a fresh model with the same initialization and supervised recipe as the original. Its fit pool contains only retained labels. All scheduled epochs count toward deletion cost.
- **SISA** assigns the fit pool to balanced random shards and slices without using class labels for those assignments. Each shard has its own optimizer and model. Each stage trains on every slice up to and including that stage. Replay starts at the earliest hit, loading the preceding checkpoint or regenerating the original seeded initialization for a first-slice hit. Each replay stage filters the requested label from its whole cumulative pool. SISA averages the four models’ softmax probabilities before taking the top-1 prediction. Shards run sequentially. [SISA §§IV–V and Appendix F](https://arxiv.org/html/1912.03817)
- **Spotter** starts from the original checkpoint and only accesses forget images from the fit pool. Its frozen teacher masks the forget output before softmax. The student minimizes masked-teacher KL on clean forget images and on their PGD neighbors, along with mean pairwise cosine similarity between distinct pooled forget embeddings. Both KL terms compare against all 100 student outputs. The neighboring examples carry the teacher’s relative retained-class predictions and the cosine term disperses the forget features. The adaptation uses pixel-space PGD with projection and clipping before normalization and ascends cross-entropy for the true forget label. The notebook helper clips normalized tensors and uses its strongest non-label prediction as the loss target. The adapted loss retains both published mechanisms. The single-class request, training recipe, checkpoint, and held-out PRA protocol differ from the paper’s main CIFAR-100 setting. [Spotter publication](https://proceedings.mlr.press/v306/ha26b.html) · [Implementation details and further sources](SOURCES.md)
- **PRA** uses the same five disjoint, reserved support images for every feature extractor. It averages penultimate embeddings, normalizes the mean, and interpolates the forget logit with the resulting linear prototype score at zero prototype bias. The fixed backbone and remaining head rows supply their usual logits. For SISA, apply the same rule to each shard and aggregate as usual. For each method use the same α grid and choose the highest validation forget accuracy within a one-percentage-point validation retain drop, breaking ties toward larger α. The validation set is drawn entirely from the reserved training split, with support removed. Test labels are used only to score the final predictions. The CSV also includes fixed α = 1 results with no retain constraint, so readers can interpret recovery when the constrained procedure selects α = 0. A low forget score before this intervention can coexist with features that make recovery possible. [Prototype helper](https://github.com/Seung-B/Spotter-Unlearning/blob/master/proto_utils.py) · [Paper §3.2 and Appendix C](https://arxiv.org/html/2506.01318#S3.SS2)

## Reading the outputs

- `results.csv` has five model rows. Retain accuracy is top-1 accuracy over all retained test images. Retain deltas in percentage points use the original ResNet-18 for naive and Spotter and the original SISA ensemble for SISA after deletion. PRA columns show the same test scores after the prototype intervention.
- `per_class.csv` records each denominator, baseline delta, and post-PRA accuracy. The two PNGs show held-out accuracy and deletion time.
- `initial_training_seconds` records work needed to build the starting model. The single-model baseline cost is shared by the naive and Spotter rows. `deletion_seconds` sums synchronized segment wall times, including optimization, checkpoint restores within those segments, and Spotter perturbation and teacher-target generation. It excludes dataset download, checkpoint writes, the initial construction of supervised models/optimizers, evaluation, and plotting. First-use CUDA overhead can matter for smoke. Optimizer steps and training-example presentations provide complementary workload counts.
- `checkpoint_bytes` is the footprint of checkpoints needed for the given branch. For after-deletion SISA this includes the active stage chain and any reused original stages. Old branches coexist on disk for comparison. Each checkpoint includes optimizer state. A first-stage rollback regenerates seeded weights, with no checkpoint file for stage zero.
- `run.json` records exact invocations, source hashes, seed, package versions, device, and settings. `assignments.csv`, `splits.json`, `sisa_plan.json`, `sisa_replay_audit.json`, and `evaluation.json` record deletion and evaluation checks. In particular, the replay audit hashes filtered cumulative indices and the evaluation audit records the common test-index hash and PRA validation scores.

The results are from one seed. Treat accuracy and timing as specific to this budget, seed, device, and request. PRA is a representation probe and provides no general guarantee of erasure.
