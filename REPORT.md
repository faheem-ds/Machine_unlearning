# What happens when a CIFAR-100 model forgets apple?

## Experiment

The experiment compares deleting the `apple` fine label from a 48,000-image CIFAR-100 fit pool. The other 2,000 official training images supply validation and prototype support. Every classifier still has 100 outputs. The methods share the official 10,000-image test split and the same top-1 scoring. The run uses seed 42 on an NVIDIA GeForce RTX 4050 Laptop GPU. SISA shards train sequentially. [Run settings and exact commands](runs/full/run.json)

**Naive retraining** starts a fresh model and runs the original ResNet-18 training recipe on retained images. **SISA** starts from its own four-model ensemble. It restores each affected shard to just before the first slice that contains apple and retrains the subsequent cumulative stages without apple. **Spotter** adapts the original ResNet-18 using apple fit images. It distills the original model’s retained-class scores on clean and perturbed apple images and disperses the corresponding student embeddings. [SISA paper](https://arxiv.org/abs/1912.03817) · [Spotter paper](https://proceedings.mlr.press/v306/ha26b.html) · [Official Spotter code](https://github.com/Seung-B/Spotter-Unlearning)

Prototypical relearning (PRA) averages the frozen model’s embeddings of five reserved training apples and uses the resulting vector to modify the apple output. Recovery on held-out apples shows that those features can support apple classification after changing the head. Recovery can draw on visual features learned from other classes, as the naive retraining result demonstrates. Zero apple accuracy before PRA only describes the current head’s decisions.

## Full-run measurements

The retained-accuracy change uses the original ResNet-18 baseline for naive and Spotter and the original ensemble baseline for SISA. PRA strength was selected on reserved validation data under a one-percentage-point retain-drop budget. Times are synchronized training wall times and exclude checkpoint writes and evaluation. [Measured results](runs/full/results.csv) · [Accuracy figure](runs/full/accuracy.png) · [Deletion time figure](runs/full/deletion_time.png)

| Model | Retained accuracy | Change vs. baseline | Apple accuracy | Apple after PRA | Initial training | Deletion | Checkpoints |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original ResNet-18 | 72.59% | 0.00 pp | 85% | 83% | 339.55 s | n/a | 85.70 MiB |
| Naive retraining | 72.63% | +0.04 pp | 0% | 28% | 339.55 s | 325.10 s | 85.70 MiB |
| SISA before deletion | 48.24% | 0.00 pp | 74% | 86% | 332.15 s | n/a | 1,371.18 MiB |
| SISA after deletion | 46.36% | −1.88 pp | 0% | 0% | 332.15 s | 329.89 s | 1,371.20 MiB |
| Spotter after deletion | 70.32% | −2.26 pp | 0% | 34% | 339.55 s | 8.66 s | 85.70 MiB |

The aggregate retain metric hid larger class-specific changes. Naive retraining lost 10 points on `streetcar`, SISA lost 16 points on `house`, and Spotter lost 18 points on `pickup_truck`, each relative to its own baseline. [Per-class results](runs/full/per_class.csv)

## Three speaking points

1. **Whole-class requests can erase SISA’s replay savings.** The first slice of every shard contained apples, so the deletion replayed all 16 stages. SISA took 329.89 seconds and processed 950,040 example presentations. Naive retraining took 325.10 seconds and processed 950,400. [Replay audit](runs/full/sisa_replay_audit.json) · [Measured costs](runs/full/results.csv)
2. **Spotter answered the request in 8.66 seconds.** It kept 70.32% retained accuracy, down 2.26 points from the original. Naive retraining kept 72.63% with a 325.10-second deletion cost. The SISA ensemble’s retained accuracy started at 48.24% and fell to 46.36%. [Measured results](runs/full/results.csv)
3. **Zero apple accuracy concealed different levels of prototype recovery.** Using five support images, PRA raised apple accuracy from 0% to 28% after naive retraining and to 34% after Spotter. It stayed at 0% after SISA at the validation-selected α of 0.6. Setting SISA’s α to 1 without the retain constraint gave 100% apple accuracy and reduced retained accuracy to 20.65%, showing how strongly the answer depends on the allowed utility loss. [PRA validation and test audit](runs/full/evaluation.json) · [Measured results](runs/full/results.csv)

The main limitation is that the results come from one forgotten class and one seed at a fixed training budget. The starting models had different retained accuracy, so compare deletion effects against each method’s own baseline. Spotter uses the published three-term loss with a pixel-space PGD adaptation and a held-out PRA evaluation. Its measured recovery is specific to that setup. The separately saved smoke profile verified the pipeline with 1,200 fit images and one supervised epoch per single model. [Method details](SOURCES.md) · [Smoke results](runs/smoke/results.csv)
