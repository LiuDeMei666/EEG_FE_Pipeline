"""
Utility functions: metrics calculation and summary visualizations.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, cohen_kappa_score, confusion_matrix


DATASET_CLASS_NAMES = {
    'a': ['Left Hand', 'Right Hand', 'Feet', 'Tongue'],
    'dataset_a': ['Left Hand', 'Right Hand', 'Feet', 'Tongue'],
    'bcic2a': ['Left Hand', 'Right Hand', 'Feet', 'Tongue'],
    'b': ['Left Hand', 'Right Hand'],
    'dataset_b': ['Left Hand', 'Right Hand'],
    'bcic2b': ['Left Hand', 'Right Hand'],
}


def cal_metrics(y_true, y_pred):
    """Calculate accuracy, precision, recall, f1, kappa.

    Returns:
        Tuple of (accuracy, precision, recall, f1, kappa) all as floats in [0, 1].
    """
    n_classes = max(max(y_true), max(y_pred))
    mode = 'binary' if n_classes == 2 else 'macro'

    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average=mode)
    recall = recall_score(y_true, y_pred, average=mode)
    f1 = f1_score(y_true, y_pred, average=mode)
    kappa = cohen_kappa_score(y_true, y_pred)
    return accuracy, precision, recall, f1, kappa


def get_confusion_class_names(dataset_type, labels=None):
    dataset_key = str(dataset_type).strip().lower()
    class_names = DATASET_CLASS_NAMES.get(dataset_key)
    if class_names is not None:
        return class_names

    if labels is None:
        return []
    return [str(label) for label in labels]


def save_overall_confusion_matrix(dataset_type, prediction_csv_paths, image_path, count_csv_path, normalized_csv_path=None):
    """Aggregate prediction CSVs and save a single overall confusion matrix figure.

    Each prediction CSV is expected to contain `true` and `pred` columns.
    Missing or malformed files are skipped so partially completed experiments do not crash.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    all_true = []
    all_pred = []

    for csv_path in prediction_csv_paths:
        try:
            df = pd.read_csv(csv_path)
        except Exception:
            continue

        if df.empty or 'true' not in df.columns or 'pred' not in df.columns:
            continue

        all_true.append(df['true'].astype(int).to_numpy())
        all_pred.append(df['pred'].astype(int).to_numpy())

    if not all_true:
        return None

    y_true = np.concatenate(all_true, axis=0)
    y_pred = np.concatenate(all_pred, axis=0)

    class_names = get_confusion_class_names(dataset_type)
    if class_names:
        labels = list(range(len(class_names)))
    else:
        labels = sorted({int(x) for x in np.concatenate((y_true, y_pred), axis=0).tolist()})
        class_names = get_confusion_class_names(dataset_type, labels=labels)

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums > 0)

    df_counts = pd.DataFrame(cm, index=class_names, columns=class_names)
    df_counts.to_csv(count_csv_path, index=True)

    if normalized_csv_path:
        df_norm = pd.DataFrame(cm_norm, index=class_names, columns=class_names)
        df_norm.to_csv(normalized_csv_path, index=True)

    fig_size = max(6.0, 1.8 * len(class_names))
    fig, ax = plt.subplots(figsize=(fig_size, fig_size))
    image = ax.imshow(cm_norm, cmap='Blues', vmin=0.0, vmax=1.0)
    cbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('Row-normalized ratio')

    ax.set_title(f'Overall Confusion Matrix ({dataset_type})')
    ax.set_xlabel('Predicted label')
    ax.set_ylabel('True label')
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=25, ha='right')
    ax.set_yticklabels(class_names)

    threshold = 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            count = int(cm[i, j])
            ratio = cm_norm[i, j] * 100.0
            color = 'white' if cm_norm[i, j] > threshold else 'black'
            ax.text(
                j,
                i,
                f'{count}\n{ratio:.1f}%',
                ha='center',
                va='center',
                color=color,
                fontsize=10,
            )

    fig.tight_layout()
    fig.savefig(image_path, dpi=220, bbox_inches='tight')
    plt.close(fig)

    return {
        'num_samples': int(y_true.shape[0]),
        'labels': labels,
        'class_names': class_names,
        'count_csv_path': count_csv_path,
        'normalized_csv_path': normalized_csv_path,
        'image_path': image_path,
    }
