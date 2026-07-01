"""
main_pipeline.py  –  Full SimCLR → Classifier experiment orchestrator
======================================================================

Steps executed (each is idempotent / resumable via pipeline_state.json):
    1. Save initial (random-init) SimCLR weights                  → models/simclr_initial_weights.pth
    2. Train SimCLR                                               → models/best_simclr_model_lr_*.pth
    3. Linear-eval classifiers (frozen encoder)                   → 3 aug × 4 sizes = 12 runs
    3.5 Warm-started joint fine-tune from pretrained encoder and
            step-3 classifier weights                                 → 3 aug × 4 sizes = 12 runs
    4. Fine-tune classifiers from initial SimCLR weights          → 3 aug × 4 sizes = 12 runs
    5. Print & save comparison and efficiency summaries
    6. Generate plots plus thesis-ready analysis outputs

Every run is seeded.  All metadata (seed, lr, epoch losses, accuracy …)
is persisted in  models/pipeline_state.json.

Usage
-----
    python main_pipeline.py                          # default settings
    python main_pipeline.py --seed 123 --device cuda
    python main_pipeline.py --simclr-epochs 200 --cls-epochs 100
"""

import os
import json
import random
import argparse
import copy
import shutil
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
import torch
import torchvision
from torch.utils.data import DataLoader, Subset, random_split

# ── local package imports ───────────────────────────────────────────────────
BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, 'models')
DIAGRAMS_DIR = os.path.join(BASE_DIR, 'diagrams')
DEFAULT_MULTI_SEEDS = [42, 123, 999]
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(DIAGRAMS_DIR, exist_ok=True)

from models   import SimCLRModel, LinearClassifier, ClassifierModel
from data     import DataLoaderFactory, build_loader_kwargs
from trainers import SimCLRTrainer, ClassifierTrainer

# ── constants ───────────────────────────────────────────────────────────────
TRAIN_SIZES = [500, 1000, 5000, 10000]
AUG_LEVELS  = ['low', 'medium', 'high']
DATA_ROOT   = os.path.join(BASE_DIR, 'data')
STATE_PATH  = os.path.join(MODELS_DIR, 'pipeline_state.json')
CLASS_NAMES = [
    'airplane', 'automobile', 'bird', 'cat', 'deer',
    'dog', 'frog', 'horse', 'ship', 'truck',
]
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2023, 0.1994, 0.2010)
MODE_DISPLAY_NAMES = {
    'frozen': 'Frozen linear evaluation',
    'encoder_finetune_frozen_cls': 'Warm-started end-to-end fine-tuning',
    'finetune': 'Supervised training from initialization',
}


@dataclass(frozen=True)
class RunContext:
    seed: int | None
    label: str
    models_dir: str
    diagrams_dir: str
    state_path: str
    is_seed_scoped: bool = False


_CURRENT_RUN_CONTEXT = RunContext(
    seed=None,
    label='root',
    models_dir=MODELS_DIR,
    diagrams_dir=DIAGRAMS_DIR,
    state_path=STATE_PATH,
    is_seed_scoped=False,
)


# ════════════════════════════════════════════════════════════════════════════
#  Helpers
# ════════════════════════════════════════════════════════════════════════════

def set_seed(seed: int) -> None:
    """Set all relevant random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False

def get_run_context() -> RunContext:
    return _CURRENT_RUN_CONTEXT


def build_seed_run_context(seed: int) -> RunContext:
    seed_label = f'seed_{seed}'
    models_dir = os.path.join(MODELS_DIR, seed_label)
    diagrams_dir = os.path.join(DIAGRAMS_DIR, seed_label)
    return RunContext(
        seed=seed,
        label=seed_label,
        models_dir=models_dir,
        diagrams_dir=diagrams_dir,
        state_path=os.path.join(models_dir, 'pipeline_state.json'),
        is_seed_scoped=True,
    )


@contextmanager
def use_run_context(context: RunContext):
    global _CURRENT_RUN_CONTEXT

    previous_context = _CURRENT_RUN_CONTEXT
    _CURRENT_RUN_CONTEXT = context
    os.makedirs(context.models_dir, exist_ok=True)
    os.makedirs(context.diagrams_dir, exist_ok=True)
    try:
        yield context
    finally:
        _CURRENT_RUN_CONTEXT = previous_context


def load_state(state_path: str | None = None) -> dict:
    path = state_path or get_run_context().state_path
    if os.path.exists(path):
        with open(path, 'r') as fh:
            return json.load(fh)
    return {}

def save_state(state: dict, state_path: str | None = None) -> None:
    path = state_path or get_run_context().state_path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as fh:
        json.dump(state, fh, indent=2)

def _model_path(name: str) -> str:
    models_dir = get_run_context().models_dir
    os.makedirs(models_dir, exist_ok=True)
    return os.path.join(models_dir, name)

def _diagram_path(name: str) -> str:
    diagrams_dir = get_run_context().diagrams_dir
    os.makedirs(diagrams_dir, exist_ok=True)
    return os.path.join(diagrams_dir, name)

def cleanup_classifier_artifacts(state: dict | None = None) -> dict:
    """Delete stale classifier artifacts and remove their state entries."""
    state = load_state() if state is None else state
    removed_files = []
    removed_keys = []

    for mode in ('frozen', 'finetune', 'encoder_finetune_frozen_cls'):
        for aug in AUG_LEVELS:
            for size in TRAIN_SIZES:
                key = f'classifier_{mode}_{aug}_{size}'
                record = state.pop(key, None)
                if record is not None:
                    removed_keys.append(key)

                candidate_path = None
                if record:
                    candidate_path = record.get('model_path')
                if not candidate_path:
                    candidate_path = _model_path(f'classifier_{mode}_{aug}_{size}.pth')

                if candidate_path and os.path.exists(candidate_path):
                    os.remove(candidate_path)
                    removed_files.append(candidate_path)

    for name in (
        'comparison_table.txt',
        'results_summary.json',
        'per_class_accuracy.json',
        'per_class_accuracy.csv',
        'calibration_analysis.json',
        'failure_cases.json',
        'knn_analysis.json',
        'training_efficiency.csv',
        'embedding_visualization.json',
        'multi_seed_raw_results.csv',
        'multi_seed_summary.csv',
        'multi_seed_summary.json',
        'thesis_consistency_report.json',
        'thesis_consistency_report.txt',
        'multi_seed_run_manifest.json',
    ):
        path = _model_path(name)
        if os.path.exists(path):
            os.remove(path)
            removed_files.append(path)

    for name in (
        'all_classifier_losses.png',
        'comparison_table.csv',
        'comparison_table.png',
        'accuracy_vs_time.png',
        'training_time_by_mode.png',
        'pipeline_flowchart.png',
        'model_architecture.png',
        'augmentation_comparison.png',
        'accuracy_by_label_budget.png',
        'augmentation_sensitivity_matrix.png',
        'best_accuracy_per_budget.png',
        'pretraining_gain_by_budget.png',
        'winner_map_by_condition.png',
        'generalization_gap_by_condition.png',
        'epochs_to_converge_by_condition.png',
        'pareto_frontier.png',
        'calibration_reliability.png',
        'per_class_gain_vs_baselines.png',
        'failure_case_gallery.png',
        'embedding_space_comparison.png',
        'embedding_by_training_type.png',
        'embedding_by_augmentation.png',
        'embedding_by_label_budget.png',
        'confusion_matrix_frozen.png',
        'confusion_matrix_finetune.png',
        'confusion_matrix_encoder_finetune_frozen_cls.png',
    ):
        path = _diagram_path(name)
        if os.path.exists(path):
            os.remove(path)
            removed_files.append(path)

    if removed_keys:
        save_state(state)

    return {
        'removed_files': removed_files,
        'removed_keys': removed_keys,
    }


def reset_seed_run_artifacts(context: RunContext) -> None:
    """Delete all generated outputs for one seed-scoped run so it can be retrained cleanly."""
    if not context.is_seed_scoped:
        raise ValueError('Refusing to delete root pipeline artifacts from a non-seed-scoped context.')

    for path in (context.models_dir, context.diagrams_dir):
        if os.path.exists(path):
            shutil.rmtree(path)

def _build_classifier_datasets(size: int, aug_level: str, seed: int, batch_size: int, num_workers: int):
    """
    Return (train_loader, val_loader, test_loader) for a given subset size and
    augmentation level.  Subset selection and val split are seeded.
    """
    train_transform = DataLoaderFactory.get_aug_transform(aug_level)
    eval_transform  = DataLoaderFactory.get_eval_transform()

    full_train = torchvision.datasets.CIFAR10(
        root=DATA_ROOT, train=True, download=True, transform=train_transform)
    test_ds = torchvision.datasets.CIFAR10(
        root=DATA_ROOT, train=False, download=True, transform=eval_transform)

    # Seeded subset selection (same indices across aug_level for a given size)
    g = torch.Generator()
    g.manual_seed(seed)
    indices = torch.randperm(len(full_train), generator=g)[:size]
    subset  = Subset(full_train, indices.tolist())

    val_size   = max(1, size // 10)
    train_size = size - val_size
    train_sub, val_sub = random_split(subset, [train_size, val_size],
                                      generator=torch.Generator().manual_seed(seed))

    loader_kwargs = build_loader_kwargs(num_workers)
    train_loader = DataLoader(train_sub, batch_size=batch_size, shuffle=True,
                              **loader_kwargs)
    val_loader   = DataLoader(val_sub,   batch_size=batch_size, shuffle=False,
                              **loader_kwargs)
    test_loader  = DataLoader(test_ds,   batch_size=batch_size, shuffle=False,
                              **loader_kwargs)
    return train_loader, val_loader, test_loader

def _collect_classifier_records(state: dict) -> list[dict]:
    records = []
    for mode in ('frozen', 'finetune', 'encoder_finetune_frozen_cls'):
        for aug in AUG_LEVELS:
            for size in TRAIN_SIZES:
                key = f'classifier_{mode}_{aug}_{size}'
                record = state.get(key)
                if not record or not record.get('completed'):
                    continue

                training_results = record.get('training_results', {})
                records.append({
                    'key': key,
                    'mode': record.get('mode', mode),
                    'aug': record.get('aug_level', aug),
                    'size': record.get('dataset_size', size),
                    'test_acc': record.get('test_accuracy'),
                    'best_val_acc': training_results.get('best_val_acc'),
                    'epochs_trained': training_results.get('epochs_trained'),
                    'duration_seconds': training_results.get('duration_seconds'),
                    'seconds_per_epoch': training_results.get('mean_epoch_seconds'),
                    'val_losses': training_results.get('val_losses', []),
                    'val_accuracies': training_results.get('val_accuracies', []),
                    'model_path': record.get('model_path'),
                    'encoder_source': record.get('encoder_source'),
                })
    return records

def _resolve_simclr_dims(state: dict, args) -> tuple[int, int]:
    step2_state = state.get('step2_simclr_training', {})
    projection_dim = step2_state.get('projection_dim', args.projection_dim)
    hidden_dim = step2_state.get('hidden_dim', args.hidden_dim)
    return projection_dim, hidden_dim

def _load_analysis_model(record: dict, state: dict, args, device):
    projection_dim, hidden_dim = _resolve_simclr_dims(state, args)

    if record['mode'] == 'frozen':
        encoder_path = record.get('encoder_source') or state.get('step2_simclr_training', {}).get('model_path')
        if not encoder_path or not os.path.exists(encoder_path):
            raise FileNotFoundError(f'Missing encoder checkpoint for analysis: {encoder_path}')

        simclr = SimCLRModel(projection_dim, hidden_dim)
        simclr.load_state_dict(torch.load(encoder_path, map_location='cpu'))
        classifier = LinearClassifier(input_dim=64, num_classes=10)
        classifier.load_state_dict(torch.load(record['model_path'], map_location='cpu'))
        return simclr.to(device).eval(), classifier.to(device).eval()

    classifier_model = ClassifierModel(num_classes=10)
    classifier_model.load_state_dict(torch.load(record['model_path'], map_location='cpu'))
    return classifier_model.to(device).eval(), None

def _collect_prediction_details(record: dict, state: dict, args, device, test_loader) -> dict:
    model, classifier = _load_analysis_model(record, state, args, device)
    true_labels = []
    pred_labels = []
    confidence_scores = []
    probability_rows = []
    sample_indices = []
    sample_offset = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device, non_blocking=True)
            if classifier is not None:
                features, _ = model(images)
                outputs = classifier(features)
            else:
                outputs = model(images)

            probabilities = torch.softmax(outputs, dim=1).cpu().numpy()
            predictions = probabilities.argmax(axis=1)
            confidences = probabilities.max(axis=1)
            batch_size = len(predictions)

            pred_labels.extend(predictions.tolist())
            true_labels.extend(labels.numpy().tolist())
            confidence_scores.extend(confidences.tolist())
            probability_rows.append(probabilities)
            sample_indices.extend(range(sample_offset, sample_offset + batch_size))
            sample_offset += batch_size

    true_arr = np.asarray(true_labels, dtype=np.int64)
    pred_arr = np.asarray(pred_labels, dtype=np.int64)
    accuracy = float((true_arr == pred_arr).mean() * 100.0) if len(true_arr) else 0.0
    if probability_rows:
        probabilities_arr = np.concatenate(probability_rows, axis=0).astype(np.float32)
    else:
        probabilities_arr = np.empty((0, len(CLASS_NAMES)), dtype=np.float32)

    return {
        'true_labels': true_arr,
        'pred_labels': pred_arr,
        'probabilities': probabilities_arr,
        'confidences': np.asarray(confidence_scores, dtype=np.float32),
        'sample_indices': np.asarray(sample_indices, dtype=np.int64),
        'accuracy': accuracy,
    }


def _collect_predictions(record: dict, state: dict, args, device, test_loader) -> tuple[np.ndarray, np.ndarray, float]:
    details = _collect_prediction_details(record, state, args, device, test_loader)
    return details['true_labels'], details['pred_labels'], details['accuracy']

def _compute_confusion_matrix(true_labels: np.ndarray, pred_labels: np.ndarray, num_classes: int = 10) -> np.ndarray:
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    for truth, pred in zip(true_labels, pred_labels):
        matrix[int(truth), int(pred)] += 1
    return matrix


def _compute_top_confusions(confusion_matrix: np.ndarray, top_k: int = 5) -> list[dict]:
    pairs = []
    for truth in range(confusion_matrix.shape[0]):
        for pred in range(confusion_matrix.shape[1]):
            if truth == pred:
                continue
            count = int(confusion_matrix[truth, pred])
            if count <= 0:
                continue
            pairs.append({
                'true_class': truth,
                'pred_class': pred,
                'count': count,
            })
    return sorted(pairs, key=lambda item: item['count'], reverse=True)[:top_k]


def _compute_calibration_metrics(true_labels: np.ndarray, probabilities: np.ndarray, num_bins: int = 10) -> dict:
    if len(true_labels) == 0 or probabilities.size == 0:
        return {
            'ece': 0.0,
            'ece_percent': 0.0,
            'brier': 0.0,
            'bin_edges': np.linspace(0.0, 1.0, num_bins + 1).tolist(),
            'bins': [],
        }

    confidences = probabilities.max(axis=1)
    predictions = probabilities.argmax(axis=1)
    correctness = (predictions == true_labels).astype(np.float32)
    bin_edges = np.linspace(0.0, 1.0, num_bins + 1)
    bins = []
    ece = 0.0

    for index in range(num_bins):
        left = float(bin_edges[index])
        right = float(bin_edges[index + 1])
        if index == num_bins - 1:
            mask = (confidences >= left) & (confidences <= right)
        else:
            mask = (confidences >= left) & (confidences < right)

        count = int(mask.sum())
        if count > 0:
            avg_confidence = float(confidences[mask].mean())
            accuracy = float(correctness[mask].mean())
            gap = abs(accuracy - avg_confidence)
            ece += (count / len(true_labels)) * gap
        else:
            avg_confidence = 0.0
            accuracy = 0.0
            gap = 0.0

        bins.append({
            'left': round(left, 4),
            'right': round(right, 4),
            'count': count,
            'avg_confidence': round(avg_confidence, 6),
            'accuracy': round(accuracy, 6),
            'gap': round(gap, 6),
        })

    one_hot = np.eye(probabilities.shape[1], dtype=np.float32)[true_labels]
    brier = float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1)))
    return {
        'ece': round(float(ece), 6),
        'ece_percent': round(float(ece * 100.0), 3),
        'brier': round(brier, 6),
        'bin_edges': bin_edges.tolist(),
        'bins': bins,
    }


def _compute_embedding_quality_metrics(embeddings: np.ndarray, labels: np.ndarray) -> dict:
    from sklearn.metrics import silhouette_score

    unique_labels = sorted(int(label) for label in np.unique(labels))
    if len(unique_labels) < 2:
        return {}

    centroids = {}
    per_class_compactness = {}
    compactness_values = []
    for class_idx in unique_labels:
        class_embeddings = embeddings[labels == class_idx]
        centroid = class_embeddings.mean(axis=0)
        distances = np.linalg.norm(class_embeddings - centroid, axis=1)
        compactness = float(distances.mean()) if len(distances) else 0.0
        centroids[class_idx] = centroid
        per_class_compactness[CLASS_NAMES[class_idx]] = round(compactness, 6)
        compactness_values.append(compactness)

    center_pairs = []
    for left_idx in range(len(unique_labels)):
        for right_idx in range(left_idx + 1, len(unique_labels)):
            left_label = unique_labels[left_idx]
            right_label = unique_labels[right_idx]
            distance = float(np.linalg.norm(centroids[left_label] - centroids[right_label]))
            center_pairs.append((left_label, right_label, distance))

    center_distances = [pair[2] for pair in center_pairs]
    nearest_pair = min(center_pairs, key=lambda item: item[2]) if center_pairs else None
    compactness_mean = float(np.mean(compactness_values)) if compactness_values else 0.0
    center_separation_mean = float(np.mean(center_distances)) if center_distances else 0.0
    center_separation_min = float(np.min(center_distances)) if center_distances else 0.0

    silhouette = None
    min_class_size = min(int((labels == class_idx).sum()) for class_idx in unique_labels)
    if min_class_size >= 2:
        silhouette = float(silhouette_score(embeddings, labels))

    metrics = {
        'compactness_mean': round(compactness_mean, 6),
        'center_separation_mean': round(center_separation_mean, 6),
        'center_separation_min': round(center_separation_min, 6),
        'separation_compactness_ratio': round(center_separation_mean / max(compactness_mean, 1e-12), 6),
        'per_class_compactness': per_class_compactness,
    }
    if silhouette is not None:
        metrics['silhouette_score'] = round(silhouette, 6)
    if nearest_pair is not None:
        metrics['nearest_center_pair'] = {
            'left_class': CLASS_NAMES[nearest_pair[0]],
            'right_class': CLASS_NAMES[nearest_pair[1]],
            'distance': round(nearest_pair[2], 6),
        }
    return metrics


def _generate_calibration_report(calibration_summary: dict) -> None:
    import matplotlib.pyplot as plt

    mode_order = ['frozen', 'encoder_finetune_frozen_cls', 'finetune']
    fig, axes = plt.subplots(1, len(mode_order), figsize=(17, 5.5), sharey=True)
    mode_colors = {
        'frozen': '#1f77b4',
        'encoder_finetune_frozen_cls': '#2ca02c',
        'finetune': '#d62728',
    }

    for index, mode in enumerate(mode_order):
        ax = axes[index]
        summary = calibration_summary.get(mode)
        if not summary:
            ax.axis('off')
            continue

        bins = summary['bins']
        centers = [0.5 * (entry['left'] + entry['right']) for entry in bins]
        accuracies = [entry['accuracy'] for entry in bins]
        confidences = [entry['avg_confidence'] for entry in bins]
        width = 1.0 / max(1, len(bins))

        ax.bar(centers, accuracies, width=width * 0.9, color=mode_colors[mode], alpha=0.65, label='Bin accuracy')
        ax.plot([0.0, 1.0], [0.0, 1.0], linestyle='--', color='#444444', linewidth=1.1, label='Perfect calibration')
        ax.plot(centers, confidences, marker='o', color='#111111', linewidth=1.5, label='Mean confidence')
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.02)
        ax.set_xlabel('Confidence')
        ax.set_title(
            f"{MODE_DISPLAY_NAMES[mode]}\nECE={summary['ece_percent']:.2f}% | Brier={summary['brier']:.4f}",
            fontsize=11,
        )
        ax.grid(True, alpha=0.22)
        if index == 0:
            ax.set_ylabel('Observed accuracy')

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.01))
    fig.suptitle('Reliability diagrams for the selected best models', fontsize=15, fontweight='bold')
    plt.tight_layout(rect=[0, 0.08, 1, 0.93])
    plt.savefig(_diagram_path('calibration_reliability.png'), dpi=180, bbox_inches='tight')
    plt.close()


def _generate_failure_case_gallery(failure_case_summary: dict) -> None:
    import matplotlib.pyplot as plt

    if not failure_case_summary:
        return

    dataset = torchvision.datasets.CIFAR10(root=DATA_ROOT, train=False, download=True, transform=None)
    mode_order = ['frozen', 'encoder_finetune_frozen_cls', 'finetune']
    selected_modes = [mode for mode in mode_order if mode in failure_case_summary and failure_case_summary[mode]['samples']]
    if not selected_modes:
        return

    max_samples = max(len(failure_case_summary[mode]['samples']) for mode in selected_modes)
    fig, axes = plt.subplots(len(selected_modes), max_samples, figsize=(3.2 * max_samples, 3.4 * len(selected_modes)), squeeze=False)

    for row_idx, mode in enumerate(selected_modes):
        summary = failure_case_summary[mode]
        row_label = (
            f"{MODE_DISPLAY_NAMES[mode]}\n"
            f"{summary['dominant_confusion']['true_class_name']} -> {summary['dominant_confusion']['pred_class_name']}\n"
            f"count={summary['dominant_confusion']['count']}"
        )
        for col_idx in range(max_samples):
            ax = axes[row_idx][col_idx]
            if col_idx >= len(summary['samples']):
                ax.axis('off')
                continue
            sample = summary['samples'][col_idx]
            image, _ = dataset[sample['sample_index']]
            ax.imshow(image)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(
                f"conf={sample['confidence_percent']:.1f}%\nidx={sample['sample_index']}",
                fontsize=9,
            )
            if col_idx == 0:
                ax.set_ylabel(row_label, rotation=90, fontsize=10, labelpad=12)

    fig.suptitle('Failure-case gallery for the dominant confusion pair of each selected best model', fontsize=15, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(_diagram_path('failure_case_gallery.png'), dpi=180, bbox_inches='tight')
    plt.close()

def _set_visual_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def _draw_box(ax, x: float, y: float, width: float, height: float, text: str, facecolor: str, fontsize: int = 10):
    from matplotlib.patches import FancyBboxPatch

    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle='round,pad=0.02,rounding_size=0.05',
        facecolor=facecolor,
        edgecolor='#2f2f2f',
        linewidth=1.5,
    )
    ax.add_patch(patch)
    ax.text(x + width / 2, y + height / 2, text, ha='center', va='center', fontsize=fontsize)
    return patch

def _draw_arrow(ax, start: tuple[float, float], end: tuple[float, float], *, linestyle: str = '-', color: str = '#2f2f2f'):
    from matplotlib.patches import FancyArrowPatch

    arrow = FancyArrowPatch(
        start,
        end,
        arrowstyle='-|>',
        mutation_scale=14,
        linewidth=1.5,
        linestyle=linestyle,
        color=color,
    )
    ax.add_patch(arrow)

def _denormalize_image(image: torch.Tensor) -> np.ndarray:
    tensor = image.detach().cpu().clone()
    for channel, (mean, std) in enumerate(zip(CIFAR10_MEAN, CIFAR10_STD)):
        tensor[channel] = tensor[channel] * std + mean
    tensor = torch.clamp(tensor, 0.0, 1.0)
    return tensor.permute(1, 2, 0).numpy()

def _save_simclr_training_artifacts(training_results: dict, args, model_path: str) -> None:
    import matplotlib.pyplot as plt

    losses = training_results.get('losses', [])
    if losses:
        plt.figure(figsize=(10, 6))
        plt.plot(range(1, len(losses) + 1), losses, color='#1f77b4', linewidth=2)
        plt.xlabel('Epoch')
        plt.ylabel('NT-Xent loss')
        plt.title('SimCLR Pretraining Loss')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(_model_path('simclr_loss.png'), dpi=150, bbox_inches='tight')
        plt.close()

    artifact = {
        'experiment': 'simclr_pipeline_training',
        'config': {
            'batch_size': args.batch_size,
            'epochs': args.simclr_epochs,
            'learning_rate': args.simclr_lr,
            'temperature': args.temperature,
            'projection_dim': args.projection_dim,
            'hidden_dim': args.hidden_dim,
            'num_workers': args.num_workers,
            'seed': args.seed,
        },
        'model_path': model_path,
        'training_results': training_results,
    }
    with open(_model_path('simclr_training_results.json'), 'w') as fh:
        json.dump(artifact, fh, indent=2)

def _generate_pipeline_flowchart() -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(12, 9))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis('off')

    stages = [
        (1.2, 8.35, 'Step 1\nSave initial weights\nsimclr_initial_weights.pth', '#d9edf7'),
        (1.2, 6.95, 'Step 2\nSimCLR pretraining\nbest_simclr_model_*.pth\nsimclr_loss.png', '#d9edf7'),
        (1.2, 5.45, 'Step 3\nFrozen linear evaluation\n3 augmentations x 4 label budgets', '#dff0d8'),
        (1.2, 3.95, 'Step 3.5\nWarm-started end-to-end fine-tune\npretrained encoder + Step 3 head', '#dff0d8'),
        (1.2, 2.45, 'Step 4\nSupervised from initialization\nsame budgets and augmentations', '#dff0d8'),
        (1.2, 0.95, 'Steps 5-6\nSummaries, plots, confusion matrices,\nk-NN, embeddings, thesis figures', '#fce5cd'),
    ]

    box_width = 4.7
    box_height = 0.95
    centers = []
    for x, y, label, color in stages:
        _draw_box(ax, x, y, box_width, box_height, label, color)
        centers.append((x + box_width / 2, y + box_height / 2))

    for idx in range(len(centers) - 1):
        _draw_arrow(ax, (centers[idx][0], stages[idx][1]), (centers[idx + 1][0], stages[idx + 1][1] + box_height))

    _draw_box(
        ax,
        6.55,
        4.1,
        2.55,
        1.65,
        'pipeline_state.json\n\nResume ledger for:\nseed, configs, metrics,\ncheckpoint paths',
        '#fff2cc',
        fontsize=10,
    )
    for idx in range(1, 6):
        _draw_arrow(ax, (6.55, 4.9), (5.95, stages[idx][1] + box_height / 2), linestyle='--', color='#8a6d3b')

    ax.text(7.8, 7.25, '--skip-simclr or --simclr-ckpt\ncan bypass Step 2', ha='center', va='center', fontsize=10)
    _draw_arrow(ax, (6.0, 7.25), (6.0, 5.95), linestyle='--', color='#4a86e8')
    _draw_arrow(ax, (6.0, 5.95), (5.9, 5.95), linestyle='--', color='#4a86e8')

    ax.text(
        5.0,
        9.55,
        'SimCLR Thesis Experiment Pipeline',
        ha='center',
        va='center',
        fontsize=16,
        fontweight='bold',
    )
    ax.text(
        5.0,
        9.1,
        'Each stage is resumable and produces named artifacts for the thesis reporting layer.',
        ha='center',
        va='center',
        fontsize=10,
    )

    plt.tight_layout()
    plt.savefig(_diagram_path('pipeline_flowchart.png'), dpi=180, bbox_inches='tight')
    plt.close()

def _generate_model_architecture_diagram() -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(13, 8))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 10)
    ax.axis('off')

    _draw_box(ax, 0.8, 6.8, 1.8, 1.0, 'Input\n32 x 32 RGB', '#d9edf7')
    _draw_box(ax, 3.0, 6.35, 3.2, 1.9, 'ResNet-32 encoder\nConv stem -> 3 residual stages\nAdaptive average pooling\n64-d feature vector h', '#dff0d8')
    _draw_box(ax, 7.0, 7.0, 2.4, 0.9, 'Projection head\n64 -> 512 -> 128', '#fce5cd')
    _draw_box(ax, 7.0, 5.7, 2.4, 0.9, 'Classifier head\n64 -> 10 logits', '#f4cccc')
    _draw_box(ax, 10.2, 7.0, 2.5, 0.9, 'SimCLR objective\ncontrastive z space', '#fff2cc')
    _draw_box(ax, 10.2, 5.7, 2.5, 0.9, 'Downstream outputs\nCIFAR-10 classes', '#fff2cc')

    _draw_arrow(ax, (2.6, 7.3), (3.0, 7.3))
    _draw_arrow(ax, (6.2, 7.6), (7.0, 7.45))
    _draw_arrow(ax, (6.2, 6.85), (7.0, 6.15))
    _draw_arrow(ax, (9.4, 7.45), (10.2, 7.45))
    _draw_arrow(ax, (9.4, 6.15), (10.2, 6.15))

    _draw_box(ax, 1.2, 2.9, 3.5, 1.15, 'Frozen linear evaluation\nload pretrained encoder\ntrain only linear head', '#d9edf7')
    _draw_box(ax, 5.2, 2.9, 3.5, 1.15, 'Warm-started fine-tuning\npretrained encoder + Step 3 head\ntrain encoder and head jointly', '#dff0d8')
    _draw_box(ax, 9.2, 2.9, 3.5, 1.15, 'Supervised from initialization\nload saved random encoder state\ntrain encoder and head jointly', '#f4cccc')

    _draw_arrow(ax, (4.4, 6.35), (2.95, 4.05), linestyle='--', color='#1f77b4')
    _draw_arrow(ax, (4.8, 6.35), (6.95, 4.05), linestyle='--', color='#2e8b57')
    _draw_arrow(ax, (5.2, 6.35), (10.95, 4.05), linestyle='--', color='#c0504d')
    _draw_arrow(ax, (8.2, 5.7), (6.95, 4.05), linestyle='--', color='#2e8b57')
    _draw_arrow(ax, (8.2, 5.7), (2.95, 4.05), linestyle='--', color='#1f77b4')
    _draw_arrow(ax, (8.2, 5.7), (10.95, 4.05), linestyle='--', color='#c0504d')

    ax.text(7.0, 9.2, 'Model Components and Downstream Reuse Modes', ha='center', fontsize=16, fontweight='bold')
    ax.text(
        7.0,
        8.65,
        'The encoder is shared across all modes, while the projection head is used only during SimCLR pretraining.',
        ha='center',
        fontsize=10,
    )

    plt.tight_layout()
    plt.savefig(_diagram_path('model_architecture.png'), dpi=180, bbox_inches='tight')
    plt.close()

def _generate_augmentation_illustration(seed: int) -> None:
    import matplotlib.pyplot as plt
    import torchvision.transforms as transforms

    dataset = torchvision.datasets.CIFAR10(root=DATA_ROOT, train=True, download=True, transform=None)
    generator = torch.Generator().manual_seed(seed)
    sample_indices = torch.randperm(len(dataset), generator=generator)[:4].tolist()

    column_specs = [
        ('Original', None, 'raw image'),
        ('Low', DataLoaderFactory.get_aug_transform('low'), 'normalize only'),
        ('Medium', DataLoaderFactory.get_aug_transform('medium'), 'crop + flip'),
        ('High', DataLoaderFactory.get_aug_transform('high'), 'SimCLR-style'),
    ]

    fig, axes = plt.subplots(len(sample_indices), len(column_specs), figsize=(12, 10))
    to_tensor = transforms.ToTensor()

    for row_idx, dataset_idx in enumerate(sample_indices):
        image, label = dataset[dataset_idx]
        for col_idx, (title, transform, subtitle) in enumerate(column_specs):
            ax = axes[row_idx][col_idx]
            if transform is None:
                display = to_tensor(image).permute(1, 2, 0).numpy()
            else:
                cell_seed = seed + row_idx * 10 + col_idx
                _set_visual_seed(cell_seed)
                display = _denormalize_image(transform(image))
            ax.imshow(display)
            ax.set_xticks([])
            ax.set_yticks([])
            if row_idx == 0:
                ax.set_title(f'{title}\n{subtitle}', fontsize=10)
            if col_idx == 0:
                ax.set_ylabel(CLASS_NAMES[label], rotation=90, fontsize=10, labelpad=10)

    fig.suptitle('Examples of the downstream augmentation levels used in the thesis experiment', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(_diagram_path('augmentation_comparison.png'), dpi=180, bbox_inches='tight')
    plt.close()

def _generate_additional_comparison_charts(comp_df) -> None:
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    import pandas as pd
    import seaborn as sns

    if comp_df.empty:
        return

    mode_order = ['frozen', 'encoder_finetune_frozen_cls', 'finetune']
    chart_df = comp_df.copy()
    chart_df['mode_label'] = chart_df['mode'].map(MODE_DISPLAY_NAMES)

    budget_df = (
        chart_df.groupby(['mode', 'mode_label', 'size'], as_index=False)
        .agg(
            mean_test_acc=('test_acc', 'mean'),
            min_test_acc=('test_acc', 'min'),
            max_test_acc=('test_acc', 'max'),
        )
    )

    plt.figure(figsize=(10, 6))
    palette = {
        'Frozen linear evaluation': '#1f77b4',
        'Warm-started end-to-end fine-tuning': '#2ca02c',
        'Supervised training from initialization': '#d62728',
    }
    for mode in mode_order:
        subset = budget_df[budget_df['mode'] == mode].sort_values('size')
        label = MODE_DISPLAY_NAMES[mode]
        x_values = subset['size'].to_numpy(dtype=float)
        mean_acc = subset['mean_test_acc'].to_numpy(dtype=float)
        min_acc = subset['min_test_acc'].to_numpy(dtype=float)
        max_acc = subset['max_test_acc'].to_numpy(dtype=float)
        color = palette[label]
        plt.plot(x_values, mean_acc, marker='o', linewidth=2.2, label=label, color=color)
        plt.fill_between(x_values, min_acc, max_acc, alpha=0.16, color=color)
    plt.xlabel('Label budget')
    plt.ylabel('Test accuracy (%)')
    plt.title('Accuracy by label budget across downstream modes')
    plt.xticks(sorted(chart_df['size'].unique()))
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(_diagram_path('accuracy_by_label_budget.png'), dpi=180, bbox_inches='tight')
    plt.close()

    heatmap_rows = []
    for mode in mode_order:
        for size in sorted(chart_df['size'].unique()):
            subset = chart_df[(chart_df['mode'] == mode) & (chart_df['size'] == size)].set_index('aug')
            mean_acc = subset['test_acc'].mean()
            high_minus_low = None
            if 'high' in subset.index and 'low' in subset.index:
                high_minus_low = subset.at['high', 'test_acc'] - subset.at['low', 'test_acc']
            heatmap_rows.append({
                'mode_label': MODE_DISPLAY_NAMES[mode],
                'size': size,
                'mean_acc': mean_acc,
                'high_minus_low': high_minus_low,
            })

    heatmap_df = (
        np.array([
            [
                next(row['mean_acc'] for row in heatmap_rows if row['mode_label'] == MODE_DISPLAY_NAMES[mode] and row['size'] == size)
                for size in sorted(chart_df['size'].unique())
            ]
            for mode in mode_order
        ])
    )
    heatmap_ann = np.array([
        [
            f"{next(row['mean_acc'] for row in heatmap_rows if row['mode_label'] == MODE_DISPLAY_NAMES[mode] and row['size'] == size):.2f}\nΔH-L={next(row['high_minus_low'] for row in heatmap_rows if row['mode_label'] == MODE_DISPLAY_NAMES[mode] and row['size'] == size):+.2f}"
            for size in sorted(chart_df['size'].unique())
        ]
        for mode in mode_order
    ])

    plt.figure(figsize=(10, 4.8))
    sns.heatmap(
        heatmap_df,
        annot=heatmap_ann,
        fmt='',
        cmap='viridis',
        xticklabels=sorted(chart_df['size'].unique()),
        yticklabels=[MODE_DISPLAY_NAMES[mode] for mode in mode_order],
        cbar_kws={'label': 'Mean test accuracy (%)'},
    )
    plt.xlabel('Label budget')
    plt.ylabel('Downstream mode')
    plt.title('Mean accuracy and augmentation sensitivity')
    plt.tight_layout()
    plt.savefig(_diagram_path('augmentation_sensitivity_matrix.png'), dpi=180, bbox_inches='tight')
    plt.close()

    best_df = (
        chart_df.groupby(['mode', 'mode_label', 'size'], as_index=False)
        .agg(best_test_acc=('test_acc', 'max'))
        .sort_values(['size', 'mode'])
    )
    plt.figure(figsize=(10, 6))
    ax = sns.barplot(
        data=best_df,
        x='size',
        y='best_test_acc',
        hue='mode_label',
        hue_order=[MODE_DISPLAY_NAMES[mode] for mode in mode_order],
        errorbar=None,
        palette=palette,
    )
    for size in sorted(chart_df['size'].unique()):
        warm_value = best_df[(best_df['size'] == size) & (best_df['mode'] == 'encoder_finetune_frozen_cls')]['best_test_acc'].iloc[0]
        baseline_value = best_df[(best_df['size'] == size) & (best_df['mode'] == 'finetune')]['best_test_acc'].iloc[0]
        x_position = sorted(chart_df['size'].unique()).index(size)
        ax.text(x_position, warm_value + 0.45, f'+{warm_value - baseline_value:.2f} pp', ha='center', va='bottom', fontsize=9)
    plt.xlabel('Label budget')
    plt.ylabel('Best test accuracy (%)')
    plt.title('Best downstream accuracy at each label budget')
    plt.legend(title='Mode')
    plt.grid(True, axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(_diagram_path('best_accuracy_per_budget.png'), dpi=180, bbox_inches='tight')
    plt.close()

    gain_df = (
        chart_df.groupby(['size', 'mode'], as_index=False)
        .agg(best_test_acc=('test_acc', 'max'))
        .pivot(index='size', columns='mode', values='best_test_acc')
        .sort_index()
    )
    if {'frozen', 'encoder_finetune_frozen_cls', 'finetune'}.issubset(gain_df.columns):
        plt.figure(figsize=(10, 6))
        x_values = gain_df.index.to_numpy(dtype=float)
        frozen_gain = gain_df['frozen'] - gain_df['finetune']
        warm_gain = gain_df['encoder_finetune_frozen_cls'] - gain_df['finetune']
        warm_vs_frozen = gain_df['encoder_finetune_frozen_cls'] - gain_df['frozen']

        plt.plot(x_values, frozen_gain, marker='o', linewidth=2.2, color='#1f77b4', label='Frozen vs initialization')
        plt.plot(x_values, warm_gain, marker='o', linewidth=2.2, color='#2ca02c', label='Warm-started vs initialization')
        plt.plot(x_values, warm_vs_frozen, marker='o', linewidth=2.2, color='#9467bd', label='Warm-started vs frozen')
        plt.axhline(0.0, color='#2f2f2f', linewidth=1.0, linestyle='--')
        plt.xlabel('Label budget')
        plt.ylabel('Accuracy gain (percentage points)')
        plt.title('Accuracy gain from pretraining and warm-starting by label budget')
        plt.xticks(gain_df.index.tolist())
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(_diagram_path('pretraining_gain_by_budget.png'), dpi=180, bbox_inches='tight')
        plt.close()

    aug_order = ['low', 'medium', 'high']
    row_labels = [f'{MODE_DISPLAY_NAMES[mode]}\n{aug}' for mode in mode_order for aug in aug_order]
    row_order = [(mode, aug) for mode in mode_order for aug in aug_order]
    chart_df['row_label'] = chart_df.apply(lambda row: f'{row["mode_label"]}\n{row["aug"]}', axis=1)

    gap_df = chart_df.copy()
    gap_df['generalization_gap'] = gap_df['best_val_acc'] - gap_df['test_acc']
    gap_pivot = gap_df.pivot(index='row_label', columns='size', values='generalization_gap')
    gap_pivot = gap_pivot.reindex(row_labels)
    if not gap_pivot.empty:
        gap_annotations = gap_pivot.apply(lambda column: column.map(lambda value: f'{value:.2f}' if pd.notna(value) else ''))
        plt.figure(figsize=(10.5, 6.2))
        sns.heatmap(
            gap_pivot,
            annot=gap_annotations,
            fmt='',
            cmap='coolwarm',
            center=0.0,
            cbar_kws={'label': 'Best validation accuracy minus test accuracy (pp)'},
        )
        plt.xlabel('Label budget')
        plt.ylabel('Mode and augmentation')
        plt.title('Generalization gap across downstream conditions')
        plt.tight_layout()
        plt.savefig(_diagram_path('generalization_gap_by_condition.png'), dpi=180, bbox_inches='tight')
        plt.close()

    epoch_pivot = chart_df.pivot(index='row_label', columns='size', values='epochs_trained')
    epoch_pivot = epoch_pivot.reindex(row_labels)
    if not epoch_pivot.empty:
        epoch_annotations = epoch_pivot.apply(lambda column: column.map(lambda value: f'{int(value)}' if pd.notna(value) else ''))
        plt.figure(figsize=(10.5, 6.2))
        sns.heatmap(
            epoch_pivot,
            annot=epoch_annotations,
            fmt='',
            cmap='YlGnBu',
            cbar_kws={'label': 'Epochs trained before stopping'},
        )
        plt.xlabel('Label budget')
        plt.ylabel('Mode and augmentation')
        plt.title('Epochs trained before convergence across downstream conditions')
        plt.tight_layout()
        plt.savefig(_diagram_path('epochs_to_converge_by_condition.png'), dpi=180, bbox_inches='tight')
        plt.close()

    size_order = sorted(chart_df['size'].unique())
    winner_codes = {'frozen': 0, 'encoder_finetune_frozen_cls': 1, 'finetune': 2}
    short_labels = {
        'frozen': 'Frozen',
        'encoder_finetune_frozen_cls': 'Warm',
        'finetune': 'Init',
    }
    winner_matrix = np.full((len(aug_order), len(size_order)), np.nan, dtype=float)
    winner_annotations = np.full((len(aug_order), len(size_order)), '', dtype=object)
    for row_idx, aug in enumerate(aug_order):
        for col_idx, size in enumerate(size_order):
            subset = chart_df[(chart_df['aug'] == aug) & (chart_df['size'] == size)].sort_values(
                ['test_acc', 'best_val_acc', 'mode'],
                ascending=[False, False, True],
            )
            if subset.empty:
                continue
            winner = subset.iloc[0]
            runner_up = subset.iloc[1] if len(subset) > 1 else subset.iloc[0]
            margin = winner['test_acc'] - runner_up['test_acc'] if len(subset) > 1 else 0.0
            winner_matrix[row_idx, col_idx] = winner_codes[winner['mode']]
            winner_annotations[row_idx, col_idx] = f"{short_labels[winner['mode']]}\n+{margin:.2f}"

    plt.figure(figsize=(10.2, 4.8))
    cmap = sns.color_palette(['#1f77b4', '#2ca02c', '#d62728'], as_cmap=True)
    sns.heatmap(
        winner_matrix,
        annot=winner_annotations,
        fmt='',
        cmap=cmap,
        cbar=False,
        xticklabels=size_order,
        yticklabels=[aug.title() for aug in aug_order],
        linewidths=1.0,
        linecolor='white',
        vmin=-0.5,
        vmax=2.5,
    )
    legend_handles = [
        mpatches.Patch(color='#1f77b4', label='Frozen linear evaluation'),
        mpatches.Patch(color='#2ca02c', label='Warm-started end-to-end fine-tuning'),
        mpatches.Patch(color='#d62728', label='Supervised from initialization'),
    ]
    plt.xlabel('Label budget')
    plt.ylabel('Augmentation level')
    plt.title('Winner map by label budget and augmentation\n(cell annotation shows winner and margin over the runner-up)')
    plt.legend(handles=legend_handles, loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=3, frameon=False)
    plt.tight_layout()
    plt.savefig(_diagram_path('winner_map_by_condition.png'), dpi=180, bbox_inches='tight')
    plt.close()


def _generate_pareto_frontier_chart(efficiency_df) -> None:
    import matplotlib.pyplot as plt
    import pandas as pd
    import seaborn as sns

    if efficiency_df.empty:
        return

    short_mode = {
        'frozen': 'F',
        'encoder_finetune_frozen_cls': 'W',
        'finetune': 'I',
    }
    sorted_df = efficiency_df.sort_values(
        ['duration_seconds', 'test_acc', 'mode', 'aug', 'size'],
        ascending=[True, False, True, True, True],
    ).reset_index(drop=True)

    frontier_rows = []
    best_accuracy = -np.inf
    for _, row in sorted_df.iterrows():
        if row['test_acc'] > best_accuracy + 1e-9:
            frontier_rows.append(row.to_dict())
            best_accuracy = row['test_acc']

    frontier_df = pd.DataFrame(frontier_rows)
    plt.figure(figsize=(10.8, 6.4))
    sns.scatterplot(
        data=efficiency_df,
        x='duration_seconds',
        y='test_acc',
        hue='mode',
        style='aug',
        size='size',
        sizes=(80, 220),
        alpha=0.35,
    )
    plt.plot(
        frontier_df['duration_seconds'],
        frontier_df['test_acc'],
        color='#111111',
        linewidth=2.2,
        marker='o',
        markersize=6,
        label='Pareto frontier',
    )
    for _, row in frontier_df.iterrows():
        label = f"{short_mode[row['mode']]}-{row['aug'][0].upper()}-{int(row['size'])}"
        plt.annotate(
            label,
            (row['duration_seconds'], row['test_acc']),
            xytext=(6, 4),
            textcoords='offset points',
            fontsize=8,
        )

    plt.xlabel('Training time (s)')
    plt.ylabel('Test accuracy (%)')
    plt.title('Pareto frontier of downstream accuracy versus training cost')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(_diagram_path('pareto_frontier.png'), dpi=180, bbox_inches='tight')
    plt.close()


def _generate_per_class_gain_chart(per_class_summary: dict) -> None:
    import matplotlib.pyplot as plt

    required_modes = {'frozen', 'encoder_finetune_frozen_cls', 'finetune'}
    if not required_modes.issubset(per_class_summary):
        return

    warm = per_class_summary['encoder_finetune_frozen_cls']['per_class_accuracy']
    frozen = per_class_summary['frozen']['per_class_accuracy']
    scratch = per_class_summary['finetune']['per_class_accuracy']

    classes = list(CLASS_NAMES)
    warm_minus_frozen = [warm[class_name] - frozen[class_name] for class_name in classes]
    warm_minus_scratch = [warm[class_name] - scratch[class_name] for class_name in classes]

    fig, axes = plt.subplots(1, 2, figsize=(15, 6), sharey=True)
    plot_specs = [
        (axes[0], warm_minus_frozen, 'Warm-started minus frozen'),
        (axes[1], warm_minus_scratch, 'Warm-started minus initialization'),
    ]

    for ax, values, title in plot_specs:
        colors = ['#2ca02c' if value >= 0 else '#d62728' for value in values]
        ax.barh(classes, values, color=colors, alpha=0.88)
        ax.axvline(0.0, color='#2f2f2f', linewidth=1.0)
        ax.set_title(title)
        ax.set_xlabel('Accuracy difference (percentage points)')
        ax.grid(True, axis='x', alpha=0.3)
        for index, value in enumerate(values):
            x_offset = 0.18 if value >= 0 else -0.18
            align = 'left' if value >= 0 else 'right'
            ax.text(value + x_offset, index, f'{value:+.1f}', va='center', ha=align, fontsize=9)

    axes[0].set_ylabel('Class')
    fig.suptitle('Per-class gains of warm-started end-to-end fine-tuning', fontsize=14, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(_diagram_path('per_class_gain_vs_baselines.png'), dpi=180, bbox_inches='tight')
    plt.close()

def _extract_encoder_embeddings(encoder, dataloader, device, max_per_class: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    features_by_class = {class_idx: [] for class_idx in range(len(CLASS_NAMES))}
    counts = {class_idx: 0 for class_idx in range(len(CLASS_NAMES))}
    collected = 0
    target_total = max_per_class * len(CLASS_NAMES)

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device, non_blocking=True)
            batch_features = encoder(images)
            batch_features = torch.nn.functional.normalize(batch_features, dim=1).cpu()
            batch_labels = labels.cpu()
            for feature, label in zip(batch_features, batch_labels):
                label_int = int(label.item())
                if counts[label_int] >= max_per_class:
                    continue
                features_by_class[label_int].append(feature.numpy())
                counts[label_int] += 1
                collected += 1
            if collected >= target_total:
                break

    _set_visual_seed(seed)
    embeddings = []
    labels = []
    for class_idx in range(len(CLASS_NAMES)):
        class_features = features_by_class[class_idx]
        embeddings.extend(class_features)
        labels.extend([class_idx] * len(class_features))

    return np.asarray(embeddings, dtype=np.float32), np.asarray(labels, dtype=np.int64)

def _reduce_embeddings(
    embeddings: np.ndarray,
    seed: int,
    methods: tuple[str, ...] = ('PCA', 't-SNE', 'UMAP'),
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    import umap

    projections = {}
    metadata = {}

    if 'PCA' in methods:
        pca_model = PCA(n_components=2)
        projections['PCA'] = pca_model.fit_transform(embeddings)
        metadata['pca_variance_sum'] = float(pca_model.explained_variance_ratio_.sum())

    reduced_features = embeddings
    if 't-SNE' in methods or 'UMAP' in methods:
        base_dim = min(30, embeddings.shape[1], embeddings.shape[0] - 1)
        reducer = PCA(n_components=max(2, base_dim))
        reduced_features = reducer.fit_transform(embeddings)

    if 't-SNE' in methods:
        perplexity = min(30, max(5, embeddings.shape[0] // 40))
        projections['t-SNE'] = TSNE(
            n_components=2,
            init='pca',
            learning_rate='auto',
            perplexity=perplexity,
            random_state=seed,
        ).fit_transform(reduced_features)
        metadata['tsne_perplexity'] = float(perplexity)

    if 'UMAP' in methods:
        projections['UMAP'] = umap.UMAP(
            n_components=2,
            n_neighbors=20,
            min_dist=0.15,
            random_state=seed,
        ).fit_transform(reduced_features)
        metadata['umap_neighbors'] = 20.0
        metadata['umap_min_dist'] = 0.15

    return projections, metadata


def _plot_embedding_projection_grid(
    projections_by_name: dict[str, dict[str, np.ndarray | dict[str, np.ndarray]]],
    title: str,
    output_name: str,
    methods: list[str],
) -> None:
    import matplotlib.lines as mlines
    import matplotlib.pyplot as plt

    colors = plt.get_cmap('tab10', len(CLASS_NAMES))
    figure_labels = list(projections_by_name.keys())
    fig, axes = plt.subplots(
        len(methods),
        len(figure_labels),
        figsize=(4.8 * len(figure_labels), 4.6 * len(methods)),
        squeeze=False,
    )

    for row_idx, method in enumerate(methods):
        for col_idx, label in enumerate(figure_labels):
            ax = axes[row_idx][col_idx]
            labels = projections_by_name[label]['labels']
            coords = projections_by_name[label]['projections'][method]
            for class_idx, class_name in enumerate(CLASS_NAMES):
                class_mask = labels == class_idx
                ax.scatter(
                    coords[class_mask, 0],
                    coords[class_mask, 1],
                    s=11,
                    alpha=0.72,
                    color=colors(class_idx),
                    label=class_name if row_idx == 0 and col_idx == 0 else None,
                )
            if row_idx == 0:
                ax.set_title(label, fontsize=11, fontweight='bold')
            if col_idx == 0:
                ax.set_ylabel(method, fontsize=11, fontweight='bold')
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(True, alpha=0.12)

    handles = [
        mlines.Line2D([], [], color=colors(class_idx), marker='o', linestyle='None', markersize=6, label=class_name)
        for class_idx, class_name in enumerate(CLASS_NAMES)
    ]
    fig.legend(handles=handles, loc='lower center', ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.02))
    fig.suptitle(title, fontsize=16, fontweight='bold')
    plt.tight_layout(rect=[0, 0.06, 1, 0.97])
    plt.savefig(_diagram_path(output_name), dpi=180, bbox_inches='tight')
    plt.close()


def _select_embedding_record(records: list[dict], mode: str, aug: str, size: int) -> dict | None:
    candidates = [
        record for record in records
        if record['mode'] == mode
        and record['aug'] == aug
        and record['size'] == size
        and record.get('model_path')
        and os.path.exists(record['model_path'])
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda item: ((item['test_acc'] is not None), item['test_acc'] or -1.0))


def _load_encoder_for_embedding_record(record: dict, state: dict, args, device, trained_simclr_path: str | None):
    projection_dim, hidden_dim = _resolve_simclr_dims(state, args)

    if record['mode'] == 'frozen':
        encoder_path = (
            record.get('encoder_source')
            or trained_simclr_path
            or state.get('step2_simclr_training', {}).get('model_path')
        )
        if not encoder_path or not os.path.exists(encoder_path):
            raise FileNotFoundError(f'Missing pretrained encoder checkpoint for embedding comparison: {encoder_path}')
        simclr = SimCLRModel(projection_dim, hidden_dim)
        simclr.load_state_dict(torch.load(encoder_path, map_location='cpu'))
        return simclr.encoder.to(device).eval(), encoder_path

    classifier_model = ClassifierModel(num_classes=len(CLASS_NAMES))
    classifier_model.load_state_dict(torch.load(record['model_path'], map_location='cpu'))
    return classifier_model.encoder.to(device).eval(), record['model_path']


def _generate_downstream_embedding_comparisons(
    records: list[dict],
    state: dict,
    args,
    device,
    trained_simclr_path: str | None,
) -> None:
    if not records:
        return

    eval_loader = DataLoaderFactory.create_eval_loader(
        train=False,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        root=DATA_ROOT,
    )

    sample_per_class = 120
    reference_size = max(TRAIN_SIZES)
    reference_aug = 'low'
    methods = ['UMAP']

    comparison_groups = {
        'training_type': {
            'output_name': 'embedding_by_training_type.png',
            'title': 'Embedding-space comparison by training type\n(fixed condition: low augmentation, 10000 labels)',
            'specs': [
                ('Frozen / pretrained\nlow aug, 10000 labels', ('frozen', reference_aug, reference_size)),
                ('Warm-started\nlow aug, 10000 labels', ('encoder_finetune_frozen_cls', reference_aug, reference_size)),
                ('Initialization baseline\nlow aug, 10000 labels', ('finetune', reference_aug, reference_size)),
            ],
        },
        'augmentation': {
            'output_name': 'embedding_by_augmentation.png',
            'title': 'Embedding-space comparison by augmentation\n(fixed model: warm-started fine-tuning, fixed size: 10000 labels)',
            'specs': [
                ('Low augmentation', ('encoder_finetune_frozen_cls', 'low', reference_size)),
                ('Medium augmentation', ('encoder_finetune_frozen_cls', 'medium', reference_size)),
                ('High augmentation', ('encoder_finetune_frozen_cls', 'high', reference_size)),
            ],
        },
        'label_budget': {
            'output_name': 'embedding_by_label_budget.png',
            'title': 'Embedding-space comparison by label budget\n(fixed model: warm-started fine-tuning, fixed augmentation: low)',
            'specs': [
                (f'{size} labels', ('encoder_finetune_frozen_cls', reference_aug, size))
                for size in TRAIN_SIZES
            ],
        },
    }

    visualization_path = _model_path('embedding_visualization.json')
    metadata = {}
    if os.path.exists(visualization_path):
        with open(visualization_path, 'r') as fh:
            metadata = json.load(fh)

    downstream_metadata = {
        'sampled_per_class': sample_per_class,
        'methods': methods,
        'groups': {},
    }

    for group_key, group in comparison_groups.items():
        projections_by_name = {}
        group_meta = {}
        for label, (mode, aug, size) in group['specs']:
            record = _select_embedding_record(records, mode, aug, size)
            if record is None:
                print(f'[WARN] Skipping embedding panel {label!r} because the checkpoint is missing.')
                continue

            encoder, source_path = _load_encoder_for_embedding_record(record, state, args, device, trained_simclr_path)
            embeddings, labels = _extract_encoder_embeddings(
                encoder,
                eval_loader,
                device,
                max_per_class=sample_per_class,
                seed=args.seed,
            )
            quality_metrics = _compute_embedding_quality_metrics(embeddings, labels)
            projections, reduction_meta = _reduce_embeddings(embeddings, args.seed, methods=('UMAP',))
            projections_by_name[label] = {
                'labels': labels,
                'projections': projections,
            }
            group_meta[label] = {
                'record_key': record['key'],
                'mode': record['mode'],
                'aug_level': record['aug'],
                'dataset_size': record['size'],
                'test_accuracy': record['test_acc'],
                'encoder_source': source_path,
                'num_samples': int(len(labels)),
                **quality_metrics,
                **reduction_meta,
            }

        if len(projections_by_name) < 2:
            print(f'[WARN] Skipping {group_key} embedding comparison because fewer than two panels were available.')
            continue

        _plot_embedding_projection_grid(
            projections_by_name,
            title=group['title'],
            output_name=group['output_name'],
            methods=methods,
        )
        downstream_metadata['groups'][group_key] = group_meta

    if downstream_metadata['groups']:
        metadata['downstream_comparisons'] = downstream_metadata
        with open(visualization_path, 'w') as fh:
            json.dump(metadata, fh, indent=2)

def _generate_embedding_comparison(state: dict, args, device, trained_simclr_path: str | None) -> None:
    initial_path = state.get('step1_initial_weights', {}).get('path')
    if not trained_simclr_path or not initial_path:
        print('[WARN] Skipping embedding comparison because required encoder checkpoints are missing.')
        return
    if not os.path.exists(trained_simclr_path) or not os.path.exists(initial_path):
        print('[WARN] Skipping embedding comparison because required encoder checkpoints are missing on disk.')
        return

    projection_dim, hidden_dim = _resolve_simclr_dims(state, args)
    eval_loader = DataLoaderFactory.create_eval_loader(
        train=False,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        root=DATA_ROOT,
    )

    checkpoint_specs = [
        ('Random initialization', initial_path),
        ('SimCLR pretrained', trained_simclr_path),
    ]
    projections_by_name = {}
    metadata = {
        'sampled_per_class': 250,
        'checkpoints': {},
    }

    for label, checkpoint_path in checkpoint_specs:
        model = SimCLRModel(projection_dim, hidden_dim)
        model.load_state_dict(torch.load(checkpoint_path, map_location='cpu'))
        encoder = model.encoder.to(device).eval()
        embeddings, labels = _extract_encoder_embeddings(encoder, eval_loader, device, max_per_class=250, seed=args.seed)
        quality_metrics = _compute_embedding_quality_metrics(embeddings, labels)
        projections, reduction_meta = _reduce_embeddings(embeddings, args.seed)
        projections_by_name[label] = {
            'labels': labels,
            'projections': projections,
        }
        metadata['checkpoints'][label] = {
            'path': checkpoint_path,
            'num_samples': int(len(labels)),
            **quality_metrics,
            **reduction_meta,
        }

    _plot_embedding_projection_grid(
        projections_by_name,
        title='Embedding-space comparison before and after SimCLR pretraining',
        output_name='embedding_space_comparison.png',
        methods=['PCA', 't-SNE', 'UMAP'],
    )

    with open(_model_path('embedding_visualization.json'), 'w') as fh:
        json.dump(metadata, fh, indent=2)

def _run_knn_analysis(state: dict, args, device, trained_simclr_path: str | None) -> dict | None:
    if not trained_simclr_path or not os.path.exists(trained_simclr_path):
        print('[WARN] Skipping k-NN analysis because the SimCLR checkpoint is missing.')
        return None

    projection_dim, hidden_dim = _resolve_simclr_dims(state, args)
    simclr = SimCLRModel(projection_dim, hidden_dim)
    simclr.load_state_dict(torch.load(trained_simclr_path, map_location='cpu'))
    encoder = simclr.encoder.to(device).eval()

    train_loader = DataLoaderFactory.create_eval_loader(
        train=True,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        root=DATA_ROOT,
    )
    test_loader = DataLoaderFactory.create_eval_loader(
        train=False,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        root=DATA_ROOT,
    )

    bank_features = []
    bank_labels = []
    with torch.no_grad():
        for images, labels in train_loader:
            features = encoder(images.to(device, non_blocking=True))
            features = torch.nn.functional.normalize(features, dim=1)
            bank_features.append(features.cpu())
            bank_labels.append(labels.clone())

    feature_bank = torch.cat(bank_features, dim=0).to(device)
    label_bank = torch.cat(bank_labels, dim=0).to(device)

    total = 0
    correct_top1 = 0
    correct_top5 = 0
    num_classes = len(CLASS_NAMES)

    with torch.no_grad():
        for images, labels in test_loader:
            labels = labels.to(device, non_blocking=True)
            query_features = encoder(images.to(device, non_blocking=True))
            query_features = torch.nn.functional.normalize(query_features, dim=1)
            similarities = query_features @ feature_bank.T

            top1_indices = similarities.argmax(dim=1)
            top1_predictions = label_bank[top1_indices]

            top5_indices = similarities.topk(k=5, dim=1).indices
            top5_labels = label_bank[top5_indices]
            vote_counts = torch.zeros((query_features.size(0), num_classes), device=device)
            vote_counts.scatter_add_(1, top5_labels, torch.ones_like(top5_labels, dtype=query_features.dtype))
            top5_predictions = vote_counts.argmax(dim=1)

            total += labels.size(0)
            correct_top1 += (top1_predictions == labels).sum().item()
            correct_top5 += (top5_predictions == labels).sum().item()

    return {
        'encoder_checkpoint': trained_simclr_path,
        'feature_bank_size': int(label_bank.shape[0]),
        'top1_accuracy': round(100.0 * correct_top1 / max(1, total), 3),
        'top5_accuracy': round(100.0 * correct_top5 / max(1, total), 3),
    }

# ════════════════════════════════════════════════════════════════════════════
#  Step 1 – Save initial SimCLR weights
# ════════════════════════════════════════════════════════════════════════════

def step1_save_initial_weights(state: dict, args) -> str:
    """
    Instantiate a randomly-initialised SimCLRModel with the pipeline seed and
    save its weights.  Skipped on subsequent runs.
    Returns the path to the saved file.
    """
    key  = 'step1_initial_weights'
    path = _model_path('simclr_initial_weights.pth')

    if state.get(key, {}).get('completed'):
        print(f'[SKIP]  Step 1 - initial weights already at {path}')
        return state[key]['path']

    print('\n' + '='*60)
    print('Step 1 - Saving initial (random-init) SimCLR weights')
    print('='*60)

    set_seed(args.seed)
    model = SimCLRModel(args.projection_dim, args.hidden_dim)
    torch.save(model.state_dict(), path)

    state[key] = {
        'completed'     : True,
        'path'          : path,
        'seed'          : args.seed,
        'projection_dim': args.projection_dim,
        'hidden_dim'    : args.hidden_dim,
    }
    save_state(state)
    print(f'[DONE]  Saved to {path}')
    return path

# ════════════════════════════════════════════════════════════════════════════
#  Step 2 – Train SimCLR
# ════════════════════════════════════════════════════════════════════════════

def step2_train_simclr(state: dict, args, device) -> str:
    """
    Train SimCLR pre-training.  Skipped if already completed.
    Returns path to the best checkpoint.
    """
    key          = 'step2_simclr_training'
    best_name    = f'best_simclr_model_lr_{args.simclr_lr}_epochs_{args.simclr_epochs}.pth'
    best_path    = _model_path(best_name)

    if state.get(key, {}).get('completed'):
        actual = state[key].get('model_path', best_path)
        if not os.path.exists(actual):
            actual = os.path.join(MODELS_DIR, f'seed_{args.seed}', os.path.basename(actual))
        stored_results = state[key].get('training_results')
        if stored_results:
            _save_simclr_training_artifacts(stored_results, args, actual)
        print(f'[SKIP]  Step 2 - SimCLR already trained, model at {actual}')
        return actual

    print('\n' + '='*60)
    print('Step 2 - Training SimCLR')
    print('='*60)

    set_seed(args.seed)

    train_loader = DataLoaderFactory.create_simclr_loader_full(
        batch_size=args.batch_size, num_workers=args.num_workers)

    model   = SimCLRModel(args.projection_dim, args.hidden_dim)
    trainer = SimCLRTrainer(
        model,
        learning_rate=args.simclr_lr,
        temperature=args.temperature,
        epochs=args.simclr_epochs,
        device=device,
        best_model_path=best_path,
    )

    results = trainer.train(train_loader)

    # trainer already saved best_path via its internal logic
    state[key] = {
        'completed'      : True,
        'model_path'     : best_path,
        'seed'           : args.seed,
        'lr'             : args.simclr_lr,
        'epochs_config'  : args.simclr_epochs,
        'temperature'    : args.temperature,
        'projection_dim' : args.projection_dim,
        'hidden_dim'     : args.hidden_dim,
        'batch_size'     : args.batch_size,
        'training_results': results,
    }
    save_state(state)
    _save_simclr_training_artifacts(results, args, best_path)
    print(f'[DONE]  SimCLR best checkpoint -> {best_path}')
    return best_path

# ════════════════════════════════════════════════════════════════════════════
#  Steps 3 & 4 – Train all classifiers
# ════════════════════════════════════════════════════════════════════════════

def _run_one_classifier(
    state       : dict,
    args,
    device,
    mode        : str,   # 'frozen' | 'finetune'
    aug_level   : str,
    size        : int,
    encoder_path: str,   # path to SimCLR .pth to load encoder from
) -> dict:
    """
    Train one classifier variant.  Returns the result dict.
     - mode='frozen'  : load TRAINED SimCLR, freeze encoder, train LinearClassifier
         - mode='encoder_finetune_frozen_cls': warm-start a ClassifierModel from the
             trained SimCLR encoder and the step-3 linear head, then jointly fine-tune
             encoder and classifier
         - mode='finetune': load INITIAL SimCLR, do NOT freeze encoder, train ClassifierModel
    """
    key = f'classifier_{mode}_{aug_level}_{size}'

    completed = state.get(key, {}).get('completed')
    model_path = state.get(key, {}).get('model_path')
    pth_exists = model_path and os.path.exists(model_path)
    if completed and pth_exists:
        print(f'[SKIP]  {key}  (acc={state[key].get("test_accuracy","?"):.2f}%)')
        return state[key]
    elif completed and not pth_exists:
        print(f'[RETRAIN]  {key}  - checkpoint missing, retraining...')

    print(f'\n--- {key} ---')
    set_seed(args.seed)

    # ── data ──────────────────────────────────────────────────────────────
    train_loader, val_loader, test_loader = _build_classifier_datasets(
        size, aug_level, args.seed, args.batch_size, args.num_workers)

    # ── model setup ───────────────────────────────────────────────────────
    if mode == 'frozen':
        # Load trained SimCLR encoder, freeze it, train only linear head
        simclr = SimCLRModel(args.projection_dim, args.hidden_dim)
        simclr.load_state_dict(torch.load(encoder_path, map_location='cpu'))
        classifier = LinearClassifier(input_dim=64, num_classes=10)
        trainer = ClassifierTrainer(
            simclr, classifier,
            learning_rate=args.cls_lr,
            epochs=args.cls_epochs,
            device=device,
            freeze_encoder=True,
        )
    elif mode == 'encoder_finetune_frozen_cls':
        # Warm-start end-to-end classifier training from the trained encoder and
        # the step-3 linear-eval head.
        simclr = SimCLRModel(args.projection_dim, args.hidden_dim)
        simclr.load_state_dict(torch.load(encoder_path, map_location='cpu'))
        frozen_key = f'classifier_frozen_{aug_level}_{size}'
        frozen_record = state.get(frozen_key, {})
        classifier_pth = frozen_record.get('model_path') or _model_path(f'classifier_frozen_{aug_level}_{size}.pth')
        cls_model = ClassifierModel(num_classes=10)
        cls_model.encoder.load_state_dict(copy.deepcopy(simclr.encoder.state_dict()))
        if os.path.exists(classifier_pth):
            cls_model.classifier_head.load_state_dict(torch.load(classifier_pth, map_location='cpu'))
            print(f'[INFO] Loaded classifier weights from {classifier_pth}')
        else:
            print(f'[WARN] Classifier weights not found at {classifier_pth}, using random init.')
        trainer = ClassifierTrainer(
            cls_model, classifier=None,
            learning_rate=args.cls_lr,
            epochs=args.cls_epochs,
            device=device,
            freeze_encoder=False,
        )
    else:  # 'finetune'
        # Load INITIAL SimCLR encoder weights into a ClassifierModel (fully trainable)
        simclr_init = SimCLRModel(args.projection_dim, args.hidden_dim)
        simclr_init.load_state_dict(torch.load(encoder_path, map_location='cpu'))
        cls_model = ClassifierModel(num_classes=10)
        cls_model.encoder.load_state_dict(
            copy.deepcopy(simclr_init.encoder.state_dict()))
        trainer = ClassifierTrainer(
            cls_model, classifier=None,
            learning_rate=args.cls_lr,
            epochs=args.cls_epochs,
            device=device,
            freeze_encoder=False,
        )

    # ── initial test accuracy before training ─────────────────────────────
    initial_acc = trainer.evaluate(test_loader)
    print(f'[INFO] Initial test accuracy before training: {initial_acc:.2f}%')
    # ── train ─────────────────────────────────────────────────────────────
    train_results = trainer.train(train_loader, val_loader)
    test_acc      = trainer.evaluate(test_loader)

    # ── save best weights with a proper name ──────────────────────────────
    save_name = f'classifier_{mode}_{aug_level}_{size}.pth'
    save_path = _model_path(save_name)
    if mode == 'frozen':
        torch.save(trainer.classifier.state_dict(), save_path)
    else:
        torch.save(trainer.model.state_dict(), save_path)

    # ── persist ───────────────────────────────────────────────────────────
    record = {
        'completed'       : True,
        'mode'            : mode,
        'aug_level'       : aug_level,
        'dataset_size'    : size,
        'seed'            : args.seed,
        'lr'              : args.cls_lr,
        'epochs_config'   : args.cls_epochs,
        'encoder_source'  : encoder_path,
        'model_path'      : save_path,
        'test_accuracy'   : test_acc,
        'training_results': train_results,
    }
    state[key] = record
    save_state(state)
    print(f'[DONE]  {key}  ->  test acc = {test_acc:.2f}%')
    return record

def step3_frozen_classifiers(state: dict, args, device, trained_simclr_path: str) -> None:
    """Step 3 – linear evaluation (frozen encoder) from trained SimCLR."""
    print('\n' + '='*60)
    print('Step 3 - Frozen-encoder linear classifiers (trained SimCLR)')
    print('='*60)
    for aug in AUG_LEVELS:
        for size in TRAIN_SIZES:
            _run_one_classifier(state, args, device,
                                mode='frozen',
                                aug_level=aug,
                                size=size,
                                encoder_path=trained_simclr_path)

def step3_5_encoder_finetune_with_frozen_classifier(state: dict, args, device, trained_simclr_path: str) -> None:
    """Step 3.5 – Fine-tune encoder with classifier frozen, using pretrained encoder and classifier weights from step 3."""
    print('\n' + '='*60)
    print('Step 3.5 - Encoder finetune (classifier frozen, pretrained encoder)')
    print('='*60)
    for aug in AUG_LEVELS:
        for size in TRAIN_SIZES:
            _run_one_classifier(state, args, device,
                              mode='encoder_finetune_frozen_cls',
                              aug_level=aug,
                              size=size,
                              encoder_path=trained_simclr_path)

def step4_finetune_classifiers(state: dict, args, device, initial_weights_path: str) -> None:
    """Step 4 – full fine-tune (unfrozen) from initial SimCLR weights."""
    print('\n' + '='*60)
    print('Step 4 - Fine-tune classifiers (initial SimCLR, no frozen encoder)')
    print('='*60)
    for aug in AUG_LEVELS:
        for size in TRAIN_SIZES:
            _run_one_classifier(state, args, device,
                                mode='finetune',
                                aug_level=aug,
                                size=size,
                                encoder_path=initial_weights_path)

# ════════════════════════════════════════════════════════════════════════════
#  Step 5 – Comparison table
# ════════════════════════════════════════════════════════════════════════════

def step5_comparison_table(state: dict) -> None:
    """Print a formatted comparison table of all classifier results."""
    print('\n' + '='*60)
    print('Step 5 - Results comparison table')
    print('='*60)

    # Collect rows
    rows = []
    for mode in ('finetune', 'frozen', 'encoder_finetune_frozen_cls'):
        for aug in AUG_LEVELS:
            for size in TRAIN_SIZES:
                key = f'classifier_{mode}_{aug}_{size}'
                rec = state.get(key, {})
                acc = rec.get('test_accuracy', None)
                acc_str = f'{acc:.2f}' if acc is not None else 'N/A'
                ep      = rec.get('training_results', {}).get('epochs_trained', 'N/A')
                bv      = rec.get('training_results', {}).get('best_val_acc', None)
                bv_str  = f'{bv:.2f}' if bv is not None else 'N/A'
                dur     = rec.get('training_results', {}).get('duration_seconds', None)
                dur_str = f'{dur:.1f}' if dur is not None else 'N/A'
                rows.append((mode, aug, size, acc_str, bv_str, ep, dur_str))

    # Try tabulate, fall back to manual formatting
    try:
        from tabulate import tabulate as _tabulate
        header = ['Mode', 'Aug', 'Train size', 'Test acc (%)', 'Best val acc (%)', 'Epochs trained', 'Time (s)']
        table  = _tabulate(rows, headers=header, tablefmt='grid')
    except ImportError:
        col_w = [28, 8, 12, 14, 18, 15, 10]
        header = ['Mode', 'Aug', 'Train size', 'Test acc %', 'Best val acc %', 'Epochs', 'Time (s)']
        sep    = '+' + '+'.join('-' * (w + 2) for w in col_w) + '+'
        def fmt_row(r):
            return '| ' + ' | '.join(str(v).ljust(col_w[i]) for i, v in enumerate(r)) + ' |'
        lines = [sep, fmt_row(header), sep]
        for r in rows:
            lines.append(fmt_row(r))
        lines.append(sep)
        table = '\n'.join(lines)

    print(table)

    # Save table to file
    table_path = _model_path('comparison_table.txt')
    with open(table_path, 'w') as fh:
        fh.write(table + '\n')
    print(f'\nTable saved -> {table_path}')

    # Also dump a compact JSON summary
    summary = {key: {
        'mode'          : state[key]['mode'],
        'aug_level'     : state[key]['aug_level'],
        'dataset_size'  : state[key]['dataset_size'],
        'test_accuracy' : state[key].get('test_accuracy'),
        'best_val_acc'  : state[key].get('training_results', {}).get('best_val_acc'),
        'epochs_trained': state[key].get('training_results', {}).get('epochs_trained'),
        'duration_seconds': state[key].get('training_results', {}).get('duration_seconds'),
        'mean_epoch_seconds': state[key].get('training_results', {}).get('mean_epoch_seconds'),
    } for key in state if key.startswith('classifier_')}

    summary_path = _model_path('results_summary.json')
    with open(summary_path, 'w') as fh:
        json.dump(summary, fh, indent=2)
    print(f'JSON summary saved -> {summary_path}')

# ════════════════════════════════════════════════════════════════════════════
#  Step 6 – Generate diagrams and thesis analysis outputs
# ════════════════════════════════════════════════════════════════════════════
def step6_generate_diagrams(state: dict, args, device, trained_simclr_path: str | None) -> None:
    import math
    import matplotlib.pyplot as plt
    import seaborn as sns
    import pandas as pd

    diagrams_dir = os.path.join(BASE_DIR, 'diagrams')
    os.makedirs(diagrams_dir, exist_ok=True)
    _generate_pipeline_flowchart()
    _generate_model_architecture_diagram()
    _generate_augmentation_illustration(args.seed)

    records = _collect_classifier_records(state)
    if not records:
        print('[WARN] No classifier results found; skipping Step 6 outputs.')
        return

    losses_data = [record for record in records if record['val_losses']]
    if losses_data:
        subplot_keys = sorted({(record['mode'], record['aug']) for record in losses_data})
        n_subplots = len(subplot_keys)
        ncols = 3
        nrows = math.ceil(n_subplots / ncols)
        fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 5 * nrows), squeeze=False)
        size_vals = sorted({record['size'] for record in losses_data})
        contrast_colors = ['#e41a1c', '#377eb8', '#4daf4a', '#ff7f00']
        size_colors = {size: contrast_colors[i % len(contrast_colors)] for i, size in enumerate(size_vals)}

        for idx, (mode, aug) in enumerate(subplot_keys):
            row = idx // ncols
            col = idx % ncols
            ax_loss = axes[row][col]
            ax_acc = ax_loss.twinx()
            entries = [record for record in losses_data if record['mode'] == mode and record['aug'] == aug]

            for entry in entries:
                color = size_colors[entry['size']]
                losses = entry['val_losses']
                accuracies = entry['val_accuracies']
                ax_loss.plot(range(1, len(losses) + 1), losses, color=color, label=f'Loss size={entry["size"]}')

                if accuracies:
                    ax_acc.plot(
                        range(1, len(accuracies) + 1),
                        accuracies,
                        color=color,
                        linestyle='--',
                        label=f'Acc size={entry["size"]}',
                    )

            ax_loss.set_title(f'{mode} | {aug}')
            ax_loss.set_xlabel('Epoch')
            ax_loss.set_ylabel('Validation loss')
            ax_acc.set_ylabel('Validation accuracy (%)')
            ax_acc.set_ylim(0, 100)
            ax_loss.grid(True)
            lines1, labels1 = ax_loss.get_legend_handles_labels()
            lines2, labels2 = ax_acc.get_legend_handles_labels()
            ax_loss.legend(lines1 + lines2, labels1 + labels2, fontsize=8)

        for idx in range(n_subplots, nrows * ncols):
            fig.delaxes(axes[idx // ncols][idx % ncols])

        plt.tight_layout()
        plt.savefig(_diagram_path('all_classifier_losses.png'))
        plt.close()

    data = [{
        'mode': record['mode'],
        'aug': record['aug'],
        'size': record['size'],
        'test_acc': record['test_acc'],
        'best_val_acc': record['best_val_acc'],
        'epochs_trained': record['epochs_trained'],
        'duration_seconds': record['duration_seconds'],
        'seconds_per_epoch': record['seconds_per_epoch'],
    } for record in records]

    comp_df = pd.DataFrame(data).sort_values(['mode', 'aug', 'size']).reset_index(drop=True)
    comp_df.to_csv(_diagram_path('comparison_table.csv'), index=False)
    display_df = comp_df.copy()
    for column in ('test_acc', 'best_val_acc', 'duration_seconds', 'seconds_per_epoch'):
        if column in display_df:
            display_df[column] = display_df[column].map(lambda value: round(value, 3) if pd.notna(value) else value)
    plt.figure(figsize=(14, 8))
    table = plt.table(cellText=display_df.values, colLabels=display_df.columns, loc='center', cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.5)
    plt.axis('off')
    plt.title('Classifier Results Comparison Table')
    plt.savefig(_diagram_path('comparison_table.png'), bbox_inches='tight')
    plt.close()
    _generate_additional_comparison_charts(comp_df)

    efficiency_df = comp_df.dropna(subset=['duration_seconds']).copy()
    if not efficiency_df.empty:
        efficiency_df.to_csv(_model_path('training_efficiency.csv'), index=False)

        plt.figure(figsize=(10, 6))
        sns.scatterplot(
            data=efficiency_df,
            x='duration_seconds',
            y='test_acc',
            hue='mode',
            style='aug',
            size='size',
            sizes=(80, 220),
        )
        plt.xlabel('Training time (s)')
        plt.ylabel('Test accuracy (%)')
        plt.title('Accuracy vs Training Time')
        plt.grid(True, alpha=0.3)
        plt.savefig(_diagram_path('accuracy_vs_time.png'), bbox_inches='tight')
        plt.close()

        plt.figure(figsize=(12, 6))
        sns.barplot(data=efficiency_df, x='mode', y='duration_seconds', hue='aug', errorbar=None)
        plt.xlabel('Mode')
        plt.ylabel('Training time (s)')
        plt.title('Training Time by Mode and Augmentation')
        plt.grid(True, axis='y', alpha=0.3)
        plt.savefig(_diagram_path('training_time_by_mode.png'), bbox_inches='tight')
        plt.close()

        _generate_pareto_frontier_chart(efficiency_df)

    test_loader = DataLoaderFactory.create_eval_loader(
        train=False,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        root=DATA_ROOT,
    )
    per_class_rows = []
    per_class_summary = {}
    calibration_summary = {}
    failure_case_summary = {}

    for mode in ('frozen', 'finetune', 'encoder_finetune_frozen_cls'):
        mode_records = [
            record for record in records
            if record['mode'] == mode and record['model_path'] and os.path.exists(record['model_path'])
        ]
        if not mode_records:
            continue

        best_record = max(
            mode_records,
            key=lambda item: ((item['test_acc'] is not None), item['test_acc'] or -1.0, item['size']),
        )
        prediction_details = _collect_prediction_details(best_record, state, args, device, test_loader)
        true_labels = prediction_details['true_labels']
        pred_labels = prediction_details['pred_labels']
        recomputed_acc = prediction_details['accuracy']
        confusion_matrix = _compute_confusion_matrix(true_labels, pred_labels, num_classes=len(CLASS_NAMES))
        supports = confusion_matrix.sum(axis=1)
        per_class_accuracy = [
            round(100.0 * confusion_matrix[idx, idx] / max(1, supports[idx]), 3)
            for idx in range(len(CLASS_NAMES))
        ]

        plt.figure(figsize=(10, 8))
        sns.heatmap(
            confusion_matrix,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=CLASS_NAMES,
            yticklabels=CLASS_NAMES,
        )
        plt.xlabel('Predicted label')
        plt.ylabel('True label')
        plt.title(f'Confusion Matrix: {mode} | {best_record["aug"]} | size={best_record["size"]}')
        plt.tight_layout()
        plt.savefig(_diagram_path(f'confusion_matrix_{mode}.png'))
        plt.close()

        per_class_summary[mode] = {
            'selected_key': best_record['key'],
            'model_path': best_record['model_path'],
            'stored_test_accuracy': best_record['test_acc'],
            'recomputed_test_accuracy': round(recomputed_acc, 3),
            'aug_level': best_record['aug'],
            'dataset_size': best_record['size'],
            'per_class_accuracy': {
                class_name: accuracy for class_name, accuracy in zip(CLASS_NAMES, per_class_accuracy)
            },
            'support': {
                class_name: int(support) for class_name, support in zip(CLASS_NAMES, supports)
            },
            'confusion_matrix': confusion_matrix.tolist(),
        }

        calibration_metrics = _compute_calibration_metrics(true_labels, prediction_details['probabilities'])
        calibration_summary[mode] = {
            'selected_key': best_record['key'],
            'model_path': best_record['model_path'],
            'stored_test_accuracy': best_record['test_acc'],
            'recomputed_test_accuracy': round(recomputed_acc, 3),
            'aug_level': best_record['aug'],
            'dataset_size': best_record['size'],
            **calibration_metrics,
        }

        top_confusions = _compute_top_confusions(confusion_matrix, top_k=3)
        if top_confusions:
            dominant = top_confusions[0]
            dominant_mask = (
                (true_labels == dominant['true_class'])
                & (pred_labels == dominant['pred_class'])
            )
            dominant_positions = np.where(dominant_mask)[0]
            confidence_order = dominant_positions[np.argsort(prediction_details['confidences'][dominant_positions])[::-1]]
            selected_positions = confidence_order[:4]
            failure_case_summary[mode] = {
                'selected_key': best_record['key'],
                'mode': mode,
                'dominant_confusion': {
                    'true_class': int(dominant['true_class']),
                    'pred_class': int(dominant['pred_class']),
                    'true_class_name': CLASS_NAMES[dominant['true_class']],
                    'pred_class_name': CLASS_NAMES[dominant['pred_class']],
                    'count': int(dominant['count']),
                },
                'samples': [
                    {
                        'sample_index': int(prediction_details['sample_indices'][position]),
                        'confidence': round(float(prediction_details['confidences'][position]), 6),
                        'confidence_percent': round(float(prediction_details['confidences'][position] * 100.0), 2),
                    }
                    for position in selected_positions.tolist()
                ],
            }

        for class_name, accuracy, support in zip(CLASS_NAMES, per_class_accuracy, supports):
            per_class_rows.append({
                'mode': mode,
                'aug': best_record['aug'],
                'size': best_record['size'],
                'class_name': class_name,
                'per_class_accuracy': accuracy,
                'support': int(support),
            })

    if per_class_summary:
        with open(_model_path('per_class_accuracy.json'), 'w') as fh:
            json.dump(per_class_summary, fh, indent=2)
        pd.DataFrame(per_class_rows).to_csv(_model_path('per_class_accuracy.csv'), index=False)
        _generate_per_class_gain_chart(per_class_summary)

    if calibration_summary:
        with open(_model_path('calibration_analysis.json'), 'w') as fh:
            json.dump(calibration_summary, fh, indent=2)
        _generate_calibration_report(calibration_summary)

    if failure_case_summary:
        with open(_model_path('failure_cases.json'), 'w') as fh:
            json.dump(failure_case_summary, fh, indent=2)
        _generate_failure_case_gallery(failure_case_summary)

    knn_result = _run_knn_analysis(state, args, device, trained_simclr_path)
    if knn_result is not None:
        with open(_model_path('knn_analysis.json'), 'w') as fh:
            json.dump(knn_result, fh, indent=2)

    _generate_embedding_comparison(state, args, device, trained_simclr_path)
    _generate_downstream_embedding_comparisons(records, state, args, device, trained_simclr_path)

    print('All diagrams and analysis outputs saved.')

# ════════════════════════════════════════════════════════════════════════════
#  Entry point
# ════════════════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(
        description='Full SimCLR pipeline: pre-train → linear-eval → fine-tune')

    # Reproducibility
    p.add_argument('--seed', type=int, default=42,
                   help='Global random seed (default: 42)')
    p.add_argument('--seeds', type=int, nargs='+', default=None,
                   help='Optional multi-seed schedule. Each seed runs in models/seed_<seed>/ and diagrams/seed_<seed>/.')
    p.add_argument('--resume-seed-runs', action='store_true',
                   help='When used with --seeds, resume any existing per-seed runs instead of deleting and retraining them.')
    p.add_argument('--confidence-level', type=float, default=0.95,
                   help='Confidence level for multi-seed aggregate intervals and thesis-consistency reporting.')
    # Hardware
    p.add_argument('--device', type=str, default=None,
                   help='Device string, e.g. "cuda" or "cuda:0" (default: auto)')
    # For best performance, set num_workers to the number of CPU cores (e.g., 6 or 8)
    p.add_argument('--num-workers', type=int, default=0,
                   help='Number of DataLoader workers (recommend: number of CPU cores, e.g., 6 or 8)')
    p.add_argument('--batch-size', type=int, default=256)

    # SimCLR architecture
    p.add_argument('--projection-dim', type=int, default=128)
    p.add_argument('--hidden-dim',     type=int, default=512)

    # SimCLR training
    p.add_argument('--simclr-lr',     type=float, default=0.005)
    p.add_argument('--simclr-epochs', type=int,   default=400)
    p.add_argument('--temperature',   type=float, default=0.5)

    # Classifier training
    p.add_argument('--cls-lr',     type=float, default=0.001)
    p.add_argument('--cls-epochs', type=int,   default=100)

    # Skip flags (useful for quick partial runs)
    p.add_argument('--skip-simclr',   action='store_true',
                   help='Skip SimCLR training (use existing checkpoint)')
    p.add_argument('--simclr-ckpt', type=str, default=None,
                   help='Explicit path to a pretrained SimCLR checkpoint '
                        '(implies --skip-simclr if provided)')

    return p.parse_args()


def run_single_seed_pipeline(args, device) -> dict:
    context = get_run_context()
    print(f'Run context : {context.label}')
    print(f'State path  : {context.state_path}')
    print(f'Seed        : {args.seed}')

    state = load_state()

    # ── Step 1 ──────────────────────────────────────────────────────────
    initial_weights_path = step1_save_initial_weights(state, args)

    # ── Step 2 ──────────────────────────────────────────────────────────
    if args.simclr_ckpt:
        trained_simclr_path = args.simclr_ckpt
        print(f'[INFO]  Using provided SimCLR checkpoint: {trained_simclr_path}')
    elif args.skip_simclr:
        # Try to read from state
        trained_simclr_path = state.get('step2_simclr_training', {}).get('model_path')
        if not trained_simclr_path or not os.path.exists(trained_simclr_path):
            raise FileNotFoundError(
                '--skip-simclr was set but no trained SimCLR checkpoint found in '
                f'pipeline_state.json or at expected path. '
                'Run without --skip-simclr first.')
        print(f'[INFO]  Skipping SimCLR training, using {trained_simclr_path}')
    else:
        trained_simclr_path = step2_train_simclr(state, args, device)

    step2_state = state.get('step2_simclr_training', {})
    stored_simclr_results = step2_state.get('training_results')
    stored_simclr_model_path = step2_state.get('model_path')
    if (
        stored_simclr_results
        and stored_simclr_model_path
        and os.path.abspath(stored_simclr_model_path) == os.path.abspath(trained_simclr_path)
    ):
        _save_simclr_training_artifacts(stored_simclr_results, args, trained_simclr_path)

    # ── Step 3 ──────────────────────────────────────────────────────────
    # Linear evaluation: encoder frozen, classifier trainable
    step3_frozen_classifiers(state, args, device, trained_simclr_path)

    # ── Step 3.5 ──────────────────────────────────────────────────────────
    # Encoder finetune: encoder trainable, classifier frozen
    step3_5_encoder_finetune_with_frozen_classifier(state, args, device, trained_simclr_path)

    # ── Step 4 ──────────────────────────────────────────────────────────
    # Full finetune: encoder and classifier both trainable
    step4_finetune_classifiers(state, args, device, initial_weights_path)

    # ── Step 5 ──────────────────────────────────────────────────────────
    # Results summary
    step5_comparison_table(state)

    # ── Step 6 ──────────────────────────────────────────────────────────
    # Generate diagrams and analysis outputs
    step6_generate_diagrams(state, args, device, trained_simclr_path)

    print('\n[OK] Pipeline complete.')
    return {
        'seed': args.seed,
        'label': context.label,
        'state_path': context.state_path,
        'models_dir': context.models_dir,
        'diagrams_dir': context.diagrams_dir,
        'trained_simclr_path': trained_simclr_path,
        'initial_weights_path': initial_weights_path,
    }


def run_multi_seed_experiment(args, device) -> dict:
    import aggregate_multi_seed_results as multi_seed_results

    seeds = args.seeds or DEFAULT_MULTI_SEEDS
    ordered_seeds = list(dict.fromkeys(seeds))
    if not ordered_seeds:
        raise ValueError('At least one seed is required for a multi-seed run.')
    if args.skip_simclr and not args.simclr_ckpt and not args.resume_seed_runs:
        raise ValueError(
            'Multi-seed retraining cannot use --skip-simclr without existing per-seed state. '
            'Pass --resume-seed-runs or provide --simclr-ckpt.'
        )

    print(f'Device          : {device}')
    print(f'Multi-seed run  : {ordered_seeds}')

    seed_runs = []
    for index, seed in enumerate(ordered_seeds, start=1):
        context = build_seed_run_context(seed)

        seed_args = copy.deepcopy(args)
        seed_args.seed = seed
        seed_args.seeds = None

        print('\n' + '=' * 72)
        print(f'Seed run {index}/{len(ordered_seeds)}')
        print('=' * 72)
        with use_run_context(context):
            seed_runs.append(run_single_seed_pipeline(seed_args, device))

    aggregate_result = multi_seed_results.aggregate_state_paths(
        [run['state_path'] for run in seed_runs],
        confidence_level=args.confidence_level,
        output_dir=MODELS_DIR,
    )
    manifest = {
        'mode': 'multi_seed',
        'seeds': ordered_seeds,
        'confidence_level': args.confidence_level,
        'resume_seed_runs': bool(args.resume_seed_runs),
        'state_paths': [run['state_path'] for run in seed_runs],
        'seed_runs': seed_runs,
        'aggregate_outputs': aggregate_result.get('output_paths', {}),
        'thesis_consistency': aggregate_result.get('thesis_consistency', {}),
    }
    manifest_path = os.path.join(MODELS_DIR, 'multi_seed_run_manifest.json')
    with open(manifest_path, 'w') as fh:
        json.dump(manifest, fh, indent=2)

    print(f'[DONE]  Wrote multi-seed manifest -> {manifest_path}')
    return manifest


def main():
    args = parse_args()
    device = torch.device(
        args.device if args.device
        else ('cuda' if torch.cuda.is_available() else 'cpu'))

    if args.seeds is None:
        args.seeds = DEFAULT_MULTI_SEEDS
    run_multi_seed_experiment(args, device)


if __name__ == '__main__':
    main()
