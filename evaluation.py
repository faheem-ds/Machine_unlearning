"""Shared top-1 evaluation, prototype head intervention, and artifacts."""

import torch
import torch.nn.functional as F
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from core import batch_ids, digest, load_checkpoint, make_model, write_csv, write_json


@torch.inference_mode()
def prototype(model, train, support):
    _, embeddings = model(train.normalize(train.pixels(support)), with_features=True)
    return F.normalize(embeddings.mean(0), dim=0)


@torch.inference_mode()
def predictions(models, images, indices, prototypes, forget, alphas, batch):
    chunks = {alpha: [] for alpha in alphas}
    for ids in batch_ids(indices, batch):
        inputs = images.normalize(images.pixels(ids))
        sums = {alpha: 0 for alpha in alphas}
        for model, vector in zip(models, prototypes):
            logits, features = model(inputs, with_features=True)
            replacement = features @ vector
            for alpha in alphas:
                adjusted = logits.clone()
                adjusted[:, forget] = torch.lerp(logits[:, forget], replacement, alpha)
                sums[alpha] = sums[alpha] + adjusted.softmax(1)
        for alpha in alphas:
            chunks[alpha].append(sums[alpha].argmax(1).cpu().numpy())
    return {alpha: np.concatenate(arrays) for alpha, arrays in chunks.items()}


def accuracy(predictions, labels, forget):
    correct = predictions == labels
    keep = labels != forget
    return 100 * correct[keep].mean(), 100 * correct[~keep].mean()


def evaluate(paths, train, test, test_ids, support, validation, forget, batch):
    models = []
    for path in paths:
        model = make_model(train.device).eval()
        load_checkpoint(path, model)
        models.append(model)
    prototypes = [prototype(model, train, support) for model in models]
    grid = (0., .2, .4, .6, .8, 1.)
    val_preds = predictions(models, train, validation, prototypes, forget, grid, batch)
    scores = {alpha: accuracy(pred, train.labels[validation], forget) for alpha, pred in val_preds.items()}
    minimum = scores[0.][0] - 1.0
    # Maximize recovery under the same retain constraint; prefer the largest
    # intervention on ties so a validation tie cannot silently suppress PRA.
    alpha = max((a for a in grid if scores[a][0] + 1e-9 >= minimum),
                key=lambda a: (scores[a][1], a))
    results = predictions(models, test, test_ids, prototypes, forget, sorted({0., alpha, 1.}), batch)
    return results[0.], results[alpha], results[1.], alpha, scores


def training_stats(paths):
    if not all(path.exists() for path in paths):
        return None
    totals = dict(seconds=0., steps=0, examples=0, bytes=0)
    for path in paths:
        state = torch.load(path, map_location="cpu", weights_only=True)
        for key in ("seconds", "steps", "examples"):
            totals[key] += state[key]
        totals["bytes"] += path.stat().st_size
    return totals


def figures(out, rows, profile, forget_label, seed):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False})
    label = f"CIFAR-100 {profile} · {forget_label} deletion · single seed {seed}"
    names = ["Original\nResNet-18", "Naive\nretraining", "SISA\nbefore", "SISA\nafter", "Spotter\nafter"]
    xs = np.arange(len(rows))
    legend_handles = []
    measured = []
    fig, ax = plt.subplots(figsize=(10.3, 5.4), layout="constrained")
    for key, legend, color, shift in (
            ("retain_pct", "Retained classes", "#245B78", -.25),
            ("forget_pct", f"{forget_label.title()} before PRA", "#BA513C", 0),
            ("pra_forget_pct", f"{forget_label.title()} after PRA", "#EBA74B", .25)):
        for i, row in enumerate(rows):
            value = row[key]
            if isinstance(value, (int, float)):
                measured.append(value)
                ax.bar(xs[i] + shift, value, width=.23, color=color)
                ax.annotate(f"{value:.1f}", (xs[i] + shift, value), xytext=(0, 4),
                            textcoords="offset points", ha="center", fontsize=8)
        legend_handles.append(Patch(facecolor=color, label=legend))
    top = max(5, 1.3 * max(measured, default=0)) if profile == "smoke" else 112
    for i, row in enumerate(rows):
        if row["retain_pct"] == "not measured":
            ax.text(i, .04 * top, "not\nmeasured", ha="center", color="#606773")
    ax.set(title="Retained utility and forget-class recovery\n" + label,
           ylabel="Held-out test accuracy (%)", xticks=xs, xticklabels=names, ylim=(0, top))
    ax.set_xlim(-.6, 4.6)
    ax.legend(handles=legend_handles, frameon=False, loc="upper center", ncol=3)
    ax.yaxis.grid(alpha=.2)
    ax.set_axisbelow(True)
    fig.savefig(out / "accuracy.png", dpi=210)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9.5, 4.5), layout="constrained")
    for i, row in enumerate([rows[1], rows[3], rows[4]]):
        cost = row["deletion_seconds"]
        if isinstance(cost, (int, float)):
            ax.barh(i, cost, color=["#245B78", "#508D88", "#BA513C"][i])
            ax.annotate(f"{cost:.2f} s", (cost, i), xytext=(5, 0), textcoords="offset points", va="center")
        else:
            ax.text(.02, i, "not measured", transform=ax.get_yaxis_transform(), va="center")
    ax.set(title="Time to answer one class deletion request\n" + label,
           xlabel="Synchronized wall time (seconds)", yticks=range(3),
           yticklabels=["Naive · from scratch", "SISA · checkpoint replay", "Spotter · original → adapted"])
    ax.invert_yaxis()
    ax.margins(x=.19)
    ax.xaxis.grid(alpha=.2)
    ax.set_axisbelow(True)
    fig.savefig(out / "deletion_time.png", dpi=210)
    plt.close(fig)


def report(args, classes, forget, train, test, test_ids, support, validation,
           original, naive, spotter, initial, after, replay):
    initial_paths, after_paths = [path for shard in initial for path in shard], [path for shard in after for path in shard]
    replay_paths = list(dict.fromkeys(path for path in after_paths if path not in initial_paths))
    rows, per_class, audit = [], [], {}
    baseline_stats = training_stats([original])
    sisa_stats = training_stats(initial_paths)
    specs = [
        ("Original ResNet-18", [original], baseline_stats, None, [original], 0),
        ("Naive retraining", [naive], baseline_stats, [naive], [naive], 0),
        ("SISA before deletion", [shard[-1] for shard in initial], sisa_stats, None, initial_paths, 2),
        ("SISA after deletion", [shard[-1] for shard in after], sisa_stats, replay_paths, after_paths, 2),
        ("Spotter after deletion", [spotter], baseline_stats, [spotter], [spotter], 0),
    ]
    labels = test.labels[test_ids]
    missing = "not measured"
    evaluation_complete = []
    for index, (name, models, pre, deleted, storage, baseline) in enumerate(specs):
        done = all(path.exists() for path in models)
        deletion = training_stats(deleted) if deleted is not None else None
        footprint = training_stats(storage)
        retain_acc = forget_acc = recovered = recovered_retain = alpha = missing
        full_replacement_retain = full_replacement_forget = missing
        class_correct = class_recovered = None
        if done:
            print(f"Evaluating {name}", flush=True)
            base, pra, replacement, alpha, grid = evaluate(
                models, train, test, test_ids, support, validation, forget, args.batch)
            assert len(base) == len(pra) == len(replacement) == len(test_ids)
            retain_acc, forget_acc = accuracy(base, labels, forget)
            recovered_retain, recovered = accuracy(pra, labels, forget)
            full_replacement_retain, full_replacement_forget = accuracy(replacement, labels, forget)
            class_correct = np.bincount(labels[base == labels], minlength=100)
            class_recovered = np.bincount(labels[pra == labels], minlength=100)
            audit[name] = dict(test_sha256=digest(test_ids), test_count=len(test_ids), alpha=alpha,
                               validation={str(a): dict(retain_pct=r, forget_pct=f) for a, (r, f) in grid.items()})
            evaluation_complete.append(name)
        delta = missing
        if done and index == baseline:
            delta = 0.
        elif done and isinstance(rows[baseline]["retain_pct"], (int, float)):
            delta = retain_acc - rows[baseline]["retain_pct"]
        row = dict(method=name, seed=args.seed, profile=args.profile, forget_class=classes[forget],
                   baseline=specs[baseline][0], retain_pct=retain_acc, forget_pct=forget_acc,
                   retain_delta_pp=delta, pra_forget_pct=recovered, pra_retain_pct=recovered_retain,
                   pra_alpha=alpha, pra_full_replacement_forget_pct=full_replacement_forget,
                   pra_full_replacement_retain_pct=full_replacement_retain,
                   initial_training_seconds=pre["seconds"] if pre else missing,
                   deletion_seconds=deletion["seconds"] if deletion else ("n/a" if deleted is None else missing),
                   deletion_optimizer_steps=deletion["steps"] if deletion else ("n/a" if deleted is None else missing),
                   deletion_training_examples=deletion["examples"] if deletion else ("n/a" if deleted is None else missing),
                   checkpoint_bytes=footprint["bytes"] if footprint else missing,
                   replayed_shards=(sum(item["first_slice"] is not None for item in replay) if done else missing)
                   if index == 3 else "n/a",
                   replayed_stages=(len(replay_paths) if done else missing) if index == 3 else "n/a")
        rows.append(row)
        counts = np.bincount(labels, minlength=100)
        for cid, class_name in enumerate(classes):
            value = 100 * class_correct[cid] / counts[cid] if done else missing
            pra_value = 100 * class_recovered[cid] / counts[cid] if done else missing
            class_delta = missing
            if done and baseline == index:
                class_delta = 0.
            elif done and isinstance(per_class[baseline * 100 + cid]["accuracy_pct"], (int, float)):
                class_delta = value - per_class[baseline * 100 + cid]["accuracy_pct"]
            per_class.append(dict(method=name, class_index=cid, fine_label=class_name, forget=cid == forget,
                                  n_test=int(counts[cid]), accuracy_pct=value, baseline_delta_pp=class_delta,
                                  pra_accuracy_pct=pra_value))
    assert len({entry["test_sha256"] for entry in audit.values()}) <= 1
    write_json(args.out / "evaluation.json", dict(models=audit, evaluated=evaluation_complete))
    write_csv(args.out / "results.csv", rows)
    write_csv(args.out / "per_class.csv", per_class)
    figures(args.out, rows, args.profile, classes[forget], args.seed)
