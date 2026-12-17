"""The two masked KL terms and the within-class representation loss."""

import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from core import batch_ids, load_checkpoint, make_model, save_checkpoint, seed_all, sync


def teacher_targets(teacher, data, raw, forget):
    logits = teacher(data.normalize(raw))
    logits[:, forget] = -torch.inf
    targets = logits.softmax(1)
    assert targets.shape[1] == 100
    return targets


def perturb(teacher, data, raw, labels):
    radius, step_size = .03, .01
    modified = (raw + torch.empty_like(raw).uniform_(-radius, radius)).clamp(0, 1)
    for _ in range(3):
        modified.requires_grad_()
        loss = F.cross_entropy(teacher(data.normalize(modified)), labels)
        grad, = torch.autograd.grad(loss, modified)
        with torch.no_grad():
            delta = (modified + step_size * grad.sign() - raw).clamp(-radius, radius)
            modified = (raw + delta).clamp(0, 1)
    return modified


def dispersion(features, labels, forget):
    mask = labels == forget
    embeddings = F.normalize(features[mask], dim=1)
    count = len(embeddings)
    if count < 2:
        return features.sum() * 0
    similarities = embeddings @ embeddings.T
    return (similarities.sum() - similarities.diagonal().sum()) / (count * (count - 1))


def train_spotter(original, data, ids, forget, args, checkpoints):
    paths = [checkpoints / f"spotter_e{epoch:03}.pt" for epoch in range(1, args.spotter_epochs + 1)]
    completed = max((i + 1 for i, path in enumerate(paths) if path.exists()), default=0)
    for obsolete in paths[:max(0, completed - 1)]:
        obsolete.unlink(missing_ok=True)
    if completed == len(paths):
        return paths[-1]
    seed_all(args.seed + 23)
    sync(data.device)
    started = time.perf_counter()
    assert np.all(data.labels[ids] == forget)
    teacher = make_model(data.device).eval().requires_grad_(False)
    student = make_model(data.device).train()
    for module in student.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eval()
    optimizer = torch.optim.SGD(student.parameters(), lr=1e-4, momentum=.9, weight_decay=5e-4)
    load_checkpoint(original, teacher)
    if completed:
        prior = load_checkpoint(paths[completed - 1], student, optimizer)
    else:
        load_checkpoint(original, student)
        prior = dict(seconds=0, steps=0, examples=0)
    clean_batches, adversarial_batches, clean_targets, adversarial_targets = [], [], [], []
    for ids_batch in batch_ids(ids, args.batch):
        raw = data.pixels(ids_batch)
        modified = perturb(teacher, data, raw, data.labels_for(ids_batch))
        clean_batches.append(data.normalize(raw))
        adversarial_batches.append(data.normalize(modified))
        with torch.no_grad():
            clean_targets.append(teacher_targets(teacher, data, raw, forget))
            adversarial_targets.append(teacher_targets(teacher, data, modified, forget))
    clean, adversarial = torch.cat(clean_batches), torch.cat(adversarial_batches)
    clean_q, adversarial_q = torch.cat(clean_targets), torch.cat(adversarial_targets)
    for epoch in range(completed, len(paths)):
        for batch in batch_ids(np.random.default_rng(args.seed + 23 + epoch).permutation(len(ids)), args.batch):
            optimizer.zero_grad(set_to_none=True)
            logits, features = student(clean[batch], with_features=True)
            nearby_logits = student(adversarial[batch])
            clean_kl = F.kl_div(logits.log_softmax(1), clean_q[batch], reduction="batchmean")
            nearby_kl = F.kl_div(nearby_logits.log_softmax(1), adversarial_q[batch], reduction="batchmean")
            loss = .7 * clean_kl + .3 * nearby_kl + dispersion(features, data.labels_for(ids[batch]), forget)
            loss.backward()
            optimizer.step()
            prior["steps"] += 1
        sync(data.device)
        prior["seconds"] += time.perf_counter() - started
        prior["examples"] += len(ids)
        print(f"  Spotter epoch {epoch + 1}/{len(paths)}, {prior['seconds']:.2f}s total", flush=True)
        save_checkpoint(paths[epoch], student, optimizer, **prior)
        if epoch:
            paths[epoch - 1].unlink()
        started = time.perf_counter()
    return paths[-1]
