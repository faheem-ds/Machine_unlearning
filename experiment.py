"""Reproducible CIFAR-100 class unlearning experiment."""

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
from datetime import datetime, timezone
import hashlib
import platform
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
import torchvision
from torchvision.datasets import CIFAR100
from torchvision.datasets.utils import check_integrity, extract_archive

from core import digest, load_data, partition, seed_all, train_segment, train_single, write_json
from evaluation import report
from spotter import train_spotter


def parse():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["download", "run", "train", "evaluate"])
    parser.add_argument("--profile", choices=["smoke", "full"], default="smoke")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--archive", type=Path, help="Verify and extract a local CIFAR-100 archive")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--forget", default="apple")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--shards", type=int, default=4)
    parser.add_argument("--slices", type=int, default=4)
    parser.add_argument("--batch", type=int, default=128)
    args = parser.parse_args()
    args.out = args.out or Path("runs") / args.profile
    args.fit_per_class = 12 if args.profile == "smoke" else 480
    args.epochs = 1 if args.profile == "smoke" else 20
    args.slice_epochs = max(1, round(2 * args.epochs / (args.slices + 1)))
    args.spotter_epochs = 1 if args.profile == "smoke" else 10
    args.lr = .05 if args.profile == "smoke" else .1
    if min(args.shards, args.slices, args.batch) < 1 or not 0 <= args.seed < 2**31:
        parser.error("Use positive shard, slice and batch counts and a seed in [0, 2**31)")
    return args


def download(args):
    if args.archive is not None:
        if not check_integrity(args.archive, CIFAR100.tgz_md5):
            raise ValueError(f"{args.archive} does not match CIFAR-100 MD5 {CIFAR100.tgz_md5}")
        extract_archive(str(args.archive), str(args.data))
    train = CIFAR100(args.data, train=True, download=args.archive is None)
    test = CIFAR100(args.data, train=False)
    print(f"Verified official splits: {len(train)} train / {len(test)} test; apple index {train.class_to_idx['apple']}")


def run_metadata(args, device, classes, test_ids):
    settings = {key: value for key, value in vars(args).items()
                if key not in {"action", "out", "archive", "data"}}
    system = dict(python=platform.python_version(), torch=torch.__version__,
                  torchvision=torchvision.__version__, numpy=np.__version__,
                  platform=platform.platform(), logical_cpus=os.cpu_count(), cuda=torch.version.cuda)
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        system.update(gpu=properties.name, gpu_memory_bytes=properties.total_memory,
                      cudnn=torch.backends.cudnn.version(),
                      supervised_amp_bfloat16=torch.cuda.is_bf16_supported())
        query = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                               capture_output=True, text=True) if platform.system() == "Windows" else None
        if query and query.returncode == 0:
            system["gpu_driver"] = query.stdout.strip()
    fixed = dict(settings=settings, system=system, classes=classes, test_sha256=digest(test_ids),
                 test_count=len(test_ids), shard_execution="sequential",
                 recipe=dict(optimizer="SGD", momentum=.9, weight_decay=5e-4, schedule="cosine per epoch",
                             augmentation="zero-padded crop (4 px), horizontal flip (p=.5)",
                             normalization_mean=[.5071, .4867, .4408], normalization_std=[.2675, .2565, .2761],
                             spotter=dict(lr=1e-4, lambda1=.7, lambda2=1, pgd_epsilon=.03,
                                          pgd_step=.01, pgd_steps=3),
                             pra=dict(support_count=5, retain_tolerance_pp=1,
                                      alpha_grid=[0, .2, .4, .6, .8, 1])))
    path = args.out / "run.json"
    if path.exists():
        import json
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved["configuration"] != fixed:
            raise ValueError("Run configuration or hardware changed. Use a fresh --out directory.")
        invocations = saved["invocations"]
    else:
        invocations = []
    sources = ("core.py", "spotter.py", "experiment.py", "evaluation.py")
    invocations.append(dict(utc=datetime.now(timezone.utc).isoformat(),
                            command=subprocess.list2cmdline([sys.executable, *sys.argv]),
                            source_sha256={name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                                           for name in sources}))
    write_json(path, dict(configuration=fixed, invocations=invocations))


def sisa_plan(shards, labels, forget, out):
    replay = []
    for sid, parts in enumerate(shards, 1):
        counts = [int(np.sum(labels[part] == forget)) for part in parts]
        first = next((index for index, count in enumerate(counts, 1) if count), None)
        replay.append(dict(shard=sid, forget_counts=counts, first_slice=first,
                           replayed_stages=0 if first is None else len(parts) + 1 - first))
    write_json(out / "sisa_plan.json", replay)
    return replay


def sisa_paths(checkpoints, replay, slices):
    initial, after = [], []
    for row in replay:
        shard = row["shard"]
        original = [checkpoints / f"sisa_s{shard:02}_stage{stage:02}.pt"
                    for stage in range(1, slices + 1)]
        deleted = [checkpoints / f"sisa_delete_s{shard:02}_stage{stage:02}.pt"
                   for stage in range(1, slices + 1)]
        first = row["first_slice"]
        initial.append(original)
        after.append(original if first is None else original[:first - 1] + deleted[first - 1:])
    return initial, after


def train_sisa(data, shards, replay, forget, args, paths, deletion):
    audits = []
    for sid, (parts, stages, plan) in enumerate(zip(shards, paths, replay), 1):
        start = plan["first_slice"] if deletion else 1
        if start is None:
            continue
        for stage in range(start, args.slices + 1):
            ids = np.concatenate(parts[:stage])
            if deletion:
                ids = ids[data.labels[ids] != forget]
                assert not np.any(data.labels[ids] == forget)
                audits.append(dict(shard=sid, stage=stage, count=len(ids), forget_count=0,
                                   indices_sha256=digest(ids)))
            previous = stages[stage - 2] if stage > 1 else None
            train_segment(stages[stage - 1], previous, data, ids, args, args.seed + 10000 * sid,
                          (stage - 1) * args.slice_epochs, args.slice_epochs, args.slices * args.slice_epochs)
    if deletion:
        write_json(args.out / "sisa_replay_audit.json", audits)


def main():
    args = parse()
    if args.action == "download":
        download(args)
        return
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    seed_all(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Run on a supported GPU or pass --device cpu.")
    train, test, classes = load_data(args, device)
    forget = classes.index(args.forget)
    test_ids = np.arange(len(test.labels))
    checkpoints = args.out / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    run_metadata(args, device, classes, test_ids)
    fit, retain, forgotten, shards, support, validation = partition(train.labels, forget, args, args.out)
    replay = sisa_plan(shards, train.labels, forget, args.out)
    initial, after = sisa_paths(checkpoints, replay, args.slices)
    original_path = checkpoints / f"original_e{args.epochs:03}.pt"
    naive_path = checkpoints / f"naive_e{args.epochs:03}.pt"
    spotter_path = checkpoints / f"spotter_e{args.spotter_epochs:03}.pt"
    print(f"{args.profile.upper()}, seed {args.seed}, {device}, forget {args.forget} ({forget}), {len(fit)} fit images",
          flush=True)
    if args.action in {"run", "train"}:
        train_single("original", train, fit, args, checkpoints)
        train_single("naive", train, retain, args, checkpoints)
        train_spotter(original_path, train, forgotten, forget, args, checkpoints)
        train_sisa(train, shards, replay, forget, args, initial, deletion=False)
        train_sisa(train, shards, replay, forget, args, after, deletion=True)
    if args.action in {"run", "evaluate"}:
        report(args, classes, forget, train, test, test_ids, support, validation,
               original_path, naive_path, spotter_path, initial, after, replay)


if __name__ == "__main__":
    main()
