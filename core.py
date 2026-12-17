"""Data, CIFAR ResNet-18, and resumable training primitives."""

import csv
import hashlib
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torchvision.datasets import CIFAR100
from torchvision.models import resnet18


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def digest(indices):
    return hashlib.sha256(np.asarray(indices, dtype="<i8").tobytes()).hexdigest()


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


class Images:
    def __init__(self, dataset, device):
        self.raw = torch.from_numpy(dataset.data).to(device)
        self.labels = np.asarray(dataset.targets, dtype=np.int64)
        self.labels_device = torch.from_numpy(self.labels).to(device)
        self.device = device
        self.mean = torch.tensor([.5071, .4867, .4408], device=device)[None, :, None, None]
        self.std = torch.tensor([.2675, .2565, .2761], device=device)[None, :, None, None]
        self.coordinates = torch.arange(32, device=device)

    def labels_for(self, ids):
        return self.labels_device[torch.as_tensor(ids, device=self.device)]

    def pixels(self, ids, augment=False):
        images = self.raw[torch.as_tensor(ids, device=self.device)]
        if augment:
            count = len(ids)
            padded = F.pad(images.permute(0, 3, 1, 2), (4, 4, 4, 4))
            offsets = torch.randint(9, (2, count, 1), device=self.device)
            flip = torch.rand((count, 1), device=self.device) < .5
            rows = self.coordinates + offsets[0]
            cols = torch.where(flip, 31 - self.coordinates, self.coordinates) + offsets[1]
            batch = torch.arange(count, device=self.device)
            images = padded.permute(0, 2, 3, 1)[batch[:, None, None], rows[:, :, None], cols[:, None, :]]
        return images.permute(0, 3, 1, 2).float().div_(255)

    def normalize(self, pixels):
        return (pixels - self.mean) / self.std


def load_data(args, device):
    train_set = CIFAR100(args.data, train=True, download=False)
    test_set = CIFAR100(args.data, train=False, download=False)
    if train_set.class_to_idx != test_set.class_to_idx:
        raise RuntimeError("Train and test class mappings differ")
    if args.forget not in train_set.class_to_idx:
        raise ValueError(f"Unknown fine label {args.forget!r}. Choices: {train_set.classes}")
    return Images(train_set, device), Images(test_set, device), train_set.classes


def partition(labels, forget, args, out):
    rng = np.random.default_rng(args.seed)
    fit, reserve = [], []
    for label in range(100):
        ids = rng.permutation(np.flatnonzero(labels == label))
        reserve.extend(ids[:20])
        fit.extend(ids[20:20 + args.fit_per_class])
    fit = np.sort(fit)
    reserve = np.sort(reserve)
    class_reserve = rng.permutation(reserve[labels[reserve] == forget])
    support = class_reserve[:5]
    validation = np.setdiff1d(reserve, support)
    retain = fit[labels[fit] != forget]
    forgotten = fit[labels[fit] == forget]
    shards = [np.array_split(shard, args.slices)
              for shard in np.array_split(rng.permutation(fit), args.shards)]
    if min(len(stage) for shard in shards for stage in shard) < 2:
        raise ValueError("Use fewer shards/slices or a larger training pool")
    assert np.array_equal(np.sort(np.concatenate([part for shard in shards for part in shard])), fit)
    assert not np.intersect1d(fit, reserve).size
    assert not np.intersect1d(support, validation).size
    assert not np.any(labels[retain] == forget)
    assert not np.intersect1d(retain, np.flatnonzero(labels == forget)).size
    write_csv(out / "assignments.csv", [
        dict(train_index=int(idx), fine_label=int(labels[idx]), shard=shard, slice=stage)
        for shard, parts in enumerate(shards, 1)
        for stage, part in enumerate(parts, 1) for idx in part])
    write_json(out / "splits.json", {
        "support_indices": support.tolist(), "validation_indices": validation.tolist(),
        "fit_sha256": digest(fit), "retain_sha256": digest(retain),
        "excluded_forget_fit_count": len(forgotten),
        "all_forget_training_count": int(np.sum(labels == forget)),
    })
    return fit, retain, forgotten, shards, support, validation


class CifarResNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = resnet18(weights=None, num_classes=100)
        self.net.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.net.maxpool = nn.Identity()
        nn.init.kaiming_normal_(self.net.conv1.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x, with_features=False):
        net = self.net
        x = net.relu(net.bn1(net.conv1(x)))
        x = net.layer4(net.layer3(net.layer2(net.layer1(x))))
        features = net.avgpool(x).flatten(1)
        logits = net.fc(features)
        return (logits, features) if with_features else logits


def make_model(device):
    return CifarResNet().to(device=device, memory_format=torch.channels_last)


def save_checkpoint(path, model, optimizer, seconds, steps, examples):
    state = dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                 seconds=seconds, steps=steps, examples=examples)
    temp = path.with_suffix(".tmp")
    torch.save(state, temp)
    temp.replace(path)


def load_checkpoint(path, model, optimizer=None):
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])
    if optimizer is not None:
        optimizer.load_state_dict(state["optimizer"])
    return {key: state[key] for key in ("seconds", "steps", "examples")}


def batch_ids(ids, size):
    for start in range(0, len(ids), size):
        yield ids[start:start + size]


def amp(device):
    return torch.autocast(device.type, dtype=torch.bfloat16,
                          enabled=device.type == "cuda" and torch.cuda.is_bf16_supported())


def train_segment(path, previous, data, ids, args, seed, first_epoch, epochs, total_epochs,
                  cumulative_metrics=False):
    if path.exists():
        return
    print(f"Training {path.stem}: {len(ids)} examples, epochs {first_epoch + 1}–{first_epoch + epochs}",
          flush=True)
    seed_all(seed)
    model = make_model(data.device)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=.9, weight_decay=5e-4)
    sync(data.device)
    started = time.perf_counter()
    prior = dict(seconds=0, steps=0, examples=0)
    if previous is not None:
        restored = load_checkpoint(previous, model, optimizer)
        if cumulative_metrics:
            prior = restored
    model.train()
    steps = 0
    for epoch in range(first_epoch, first_epoch + epochs):
        seed_all((seed + 1009 * (epoch + 1)) % 2**32)
        optimizer.param_groups[0]["lr"] = args.lr * (1 + math.cos(math.pi * epoch / total_epochs)) / 2
        order = np.random.default_rng(seed + epoch).permutation(ids)
        for ids_batch in batch_ids(order, args.batch):
            optimizer.zero_grad(set_to_none=True)
            inputs = data.normalize(data.pixels(ids_batch, augment=True))
            with amp(data.device):
                loss = F.cross_entropy(model(inputs), data.labels_for(ids_batch))
            loss.backward()
            optimizer.step()
            steps += 1
        sync(data.device)
        print(f"  epoch {epoch + 1}/{total_epochs}, {time.perf_counter() - started:.1f}s elapsed in segment",
              flush=True)
    save_checkpoint(path, model, optimizer, time.perf_counter() - started + prior["seconds"],
                    steps + prior["steps"], epochs * len(ids) + prior["examples"])


def train_single(name, data, ids, args, checkpoints):
    paths = [checkpoints / f"{name}_e{epoch:03}.pt" for epoch in range(1, args.epochs + 1)]
    completed = max((i + 1 for i, path in enumerate(paths) if path.exists()), default=0)
    for obsolete in paths[:max(0, completed - 1)]:
        obsolete.unlink(missing_ok=True)
    for epoch in range(completed, len(paths)):
        path = paths[epoch]
        previous = paths[epoch - 1] if epoch else None
        train_segment(path, previous, data, ids, args, args.seed, epoch, 1, args.epochs,
                      cumulative_metrics=True)
        if previous is not None:
            previous.unlink()
    return paths[-1]
