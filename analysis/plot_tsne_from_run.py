import argparse
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
import numpy as np
import torch
import yaml
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

from data.loader import build_fold_dataloaders

SUPPORTED_AUTO_TSNE_DATASETS = {"a", "b", "dataset_a", "dataset_b", "bcic2a", "bcic2b"}
CLASS_COLOR_PALETTE = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]


def _parse_bool(value):
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    value = str(value).strip().lower()
    if value in {"1", "true", "yes", "y", "on"}:
        return True
    if value in {"0", "false", "no", "n", "off"}:
        return False
    raise ValueError(f"Cannot parse boolean value from: {value}")


def _load_cfg(run_dir: Path, config_path: str | None):
    candidate = run_dir / "meta" / "config_used.yaml"
    if candidate.exists():
        with open(candidate, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    if config_path is None:
        raise FileNotFoundError(f"No config snapshot found in {run_dir}, and no --config was provided.")
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _apply_overrides(cfg, args):
    if args.model_name:
        cfg["model_name"] = args.model_name
    if args.evaluate_mode:
        cfg.setdefault("data", {})["evaluate_mode"] = args.evaluate_mode
    if args.use_transformer is not None:
        cfg.setdefault("model", {})["use_transformer"] = _parse_bool(args.use_transformer)
    if args.pool1 is not None:
        cfg.setdefault("model", {})["eegnet1_pool_size1"] = int(args.pool1)
    if args.pool2 is not None:
        cfg.setdefault("model", {})["eegnet1_pool_size2"] = int(args.pool2)
    if args.flatten is not None:
        cfg.setdefault("model", {})["flatten_eegnet1"] = int(args.flatten)
    return cfg


def _locate_model_path(run_dir: Path, subject_idx_1based: int) -> Path:
    for candidate in [run_dir / "models" / f"model_nsub_{subject_idx_1based}.pth", run_dir / f"model_nsub_{subject_idx_1based}.pth"]:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Missing model checkpoint for subject {subject_idx_1based} in {run_dir}")


def _get_tsne_perplexity(num_samples: int, requested: float) -> float:
    if num_samples <= 3:
        return 2.0
    upper = max(2.0, float(num_samples - 1) / 3.0)
    return min(float(requested), upper)


def _forward_with_features(model, batch_x):
    output = model(batch_x, return_features=True)
    if isinstance(output, dict):
        features = output["features"]
    elif isinstance(output, tuple) and len(output) >= 2:
        features = output[0]
    else:
        raise ValueError("Unsupported model output format for feature extraction.")
    if features.ndim > 2:
        features = features.reshape(features.size(0), -1)
    return features


def _collect_features_for_run(run_dir: Path, cfg, batch_size_override: int | None = None):
    dataset_type = cfg["data"]["dataset_type"]
    data_dir = cfg["data"]["dir"]
    evaluate_mode = cfg["data"]["evaluate_mode"]
    n_subject = int(cfg["data"].get("n_subject", 9))

    p = cfg.get("preprocessing", {})
    batch_size = int(batch_size_override or cfg.get("training", {}).get("batch_size", 128))

    all_features = []
    all_subject_ids = []
    all_class_ids = []
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for subject_idx in range(1, n_subject + 1):
        try:
            model_path = _locate_model_path(run_dir, subject_idx)
        except FileNotFoundError:
            continue

        bundle = build_fold_dataloaders(
            dir_path=data_dir,
            dataset_type=dataset_type,
            n_sub=subject_idx,
            mode_evaluate=evaluate_mode,
            n_total=n_subject,
            batch_size=batch_size,
            validate_ratio=float(cfg.get("training", {}).get("validate_ratio", 0.3)),
            target_batch_size=int(cfg.get("target_batch_size", 0) or batch_size),
            use_ea=bool(p.get("use_ea", cfg.get("use_ea", False))),
            ea_mode=str(p.get("ea_mode", cfg.get("ea_mode", "per_fold"))),
            use_ea_cache=bool(p.get("use_ea_cache", True)),
            ea_cache_dir=p.get("ea_cache_dir", "") or None,
            use_ra=bool(p.get("use_ra", cfg.get("use_ra", False))),
            ra_mode=str(p.get("ra_mode", cfg.get("ra_mode", "per_fold"))),
            use_ra_cache=bool(p.get("use_ra_cache", True)),
            ra_cache_dir=p.get("ra_cache_dir", "") or None,
            ra_max_iter=int(p.get("ra_max_iter", 50)),
            ra_tol=float(p.get("ra_tol", 1e-6)),
            use_bandpass_filter=bool(p.get("use_bandpass_filter", False)),
            bandpass_low_hz=float(p.get("bandpass_low_hz", 4.0)),
            bandpass_high_hz=float(p.get("bandpass_high_hz", 40.0)),
            sampling_rate=float(p.get("sampling_rate", 0) or 0) or None,
            bandpass_order=int(p.get("bandpass_order", 5)),
            bandpass_filter_type=str(p.get("bandpass_filter_type", "butter")),
            bandpass_filt_mode=str(p.get("bandpass_filt_mode", "filtfilt")),
            bandpass_filt_allowance=float(p.get("bandpass_filt_allowance", 2.0)),
            use_coral=False,
            coral_mode=str(cfg.get("coral_mode", "target_unlabeled")),
            use_dann=False,
            dann_mode=str(cfg.get("dann_mode", "source_source")),
            return_info=True,
        )

        try:
            model = torch.load(model_path, map_location=device)
            model.to(device)
            model.eval()

            with torch.no_grad():
                for batch_x, batch_y in bundle["test_loader"]:
                    batch_x = batch_x.to(device=device, dtype=torch.float32)
                    features = _forward_with_features(model, batch_x)
                    all_features.append(features.detach().cpu().numpy())
                    all_subject_ids.append(np.full((features.size(0),), subject_idx, dtype=np.int32))
                    all_class_ids.append(batch_y.numpy().astype(np.int32) + 1)
        except Exception as exc:
            print(f"[t-SNE] Skip subject {subject_idx}: failed to load/extract features from {model_path} ({exc})")
            continue

    if not all_features:
        raise RuntimeError(f"No valid checkpoints/features found under {run_dir}")

    features = np.concatenate(all_features, axis=0).astype(np.float32)
    subject_ids = np.concatenate(all_subject_ids, axis=0).astype(np.int32)
    class_ids = np.concatenate(all_class_ids, axis=0).astype(np.int32)
    return features, subject_ids, class_ids


def _save_scatter(points, labels, title, label_name, out_path, palette):
    unique_labels = sorted(np.unique(labels).tolist())
    plt.figure(figsize=(10, 8), dpi=220)
    for idx, label in enumerate(unique_labels):
        mask = labels == label
        color = palette[idx % len(palette)]
        plt.scatter(points[mask, 0], points[mask, 1], s=9, alpha=0.72, c=[color], label=f"{label_name} {label}", edgecolors="none")
    plt.title(title)
    plt.xlabel("t-SNE 1")
    plt.ylabel("t-SNE 2")
    plt.legend(loc="best", fontsize=8, markerscale=1.6, frameon=False)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()


def _save_scatter_3d(points, labels, title, label_name, out_path, palette):
    unique_labels = sorted(np.unique(labels).tolist())
    fig = plt.figure(figsize=(10, 8), dpi=220)
    ax = fig.add_subplot(111, projection='3d')
    for idx, label in enumerate(unique_labels):
        mask = labels == label
        color = palette[idx % len(palette)]
        ax.scatter(points[mask, 0], points[mask, 1], points[mask, 2], s=9, alpha=0.72, c=[color], label=f"{label_name} {label}", depthshade=False)
    ax.set_title(title)
    ax.set_xlabel('t-SNE 1')
    ax.set_ylabel('t-SNE 2')
    ax.set_zlabel('t-SNE 3')
    ax.view_init(elev=22, azim=38)
    ax.legend(loc='best', fontsize=8, markerscale=1.6, frameon=False)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches='tight')
    plt.close()


def _save_subject_specific_tsne(points, class_ids, subject_id, out_dir: Path):
    out_path = out_dir / f"tsne_subject_{subject_id:02d}_by_class.png"
    _save_scatter(
        points,
        class_ids,
        f"t-SNE by Class | Subject {subject_id}",
        "Class",
        out_path,
        CLASS_COLOR_PALETTE,
    )
    csv_path = out_dir / f"tsne_subject_{subject_id:02d}_points.csv"
    np.savetxt(
        csv_path,
        np.column_stack([points, class_ids]),
        delimiter=",",
        header="tsne_x,tsne_y,class_id",
        comments="",
    )
    return out_path, csv_path


def generate_tsne_visuals_for_run(
    run_dir: Path,
    cfg,
    output_dir: Path | None = None,
    perplexity: float = 30.0,
    batch_size_override: int | None = None,
    include_3d: bool = False,
):
    dataset_key = str(cfg["data"]["dataset_type"]).strip().lower()
    if dataset_key not in SUPPORTED_AUTO_TSNE_DATASETS:
        raise ValueError(f"Automatic t-SNE is currently only supported for BCIC2a/BCIC2b style runs, got {cfg['data']['dataset_type']}")

    out_dir = (output_dir or (run_dir / "tsne")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    features, subject_ids, class_ids = _collect_features_for_run(
        run_dir=run_dir,
        cfg=cfg,
        batch_size_override=batch_size_override,
    )
    features_scaled = StandardScaler().fit_transform(features)

    perplexity_global = _get_tsne_perplexity(features_scaled.shape[0], perplexity)
    tsne2 = TSNE(
        n_components=2,
        init="pca",
        learning_rate="auto",
        perplexity=perplexity_global,
        random_state=42,
    )
    points2 = tsne2.fit_transform(features_scaled)

    outputs = []
    global_points_path = out_dir / "tsne_points.csv"
    np.savetxt(
        global_points_path,
        np.column_stack([points2, subject_ids, class_ids]),
        delimiter=",",
        header="tsne_x,tsne_y,subject_id,class_id",
        comments="",
    )
    outputs.append(global_points_path)

    global_subject_path = out_dir / "tsne_subject_9colors.png"
    _save_scatter(
        points2,
        subject_ids,
        f"t-SNE by Subject | {run_dir.name}",
        "Subject",
        global_subject_path,
        list(plt.cm.tab10.colors),
    )
    outputs.append(global_subject_path)

    global_class_path = out_dir / "tsne_class_colors.png"
    _save_scatter(
        points2,
        class_ids,
        f"t-SNE by Class | {run_dir.name}",
        "Class",
        global_class_path,
        CLASS_COLOR_PALETTE,
    )
    outputs.append(global_class_path)

    unique_subject_ids = sorted(np.unique(subject_ids).tolist())
    for subject_id in unique_subject_ids:
        mask = subject_ids == subject_id
        subject_features = features_scaled[mask]
        subject_classes = class_ids[mask]
        if subject_features.shape[0] < 3:
            continue

        perplexity_subject = _get_tsne_perplexity(subject_features.shape[0], perplexity)
        subject_points = TSNE(
            n_components=2,
            init="pca",
            learning_rate="auto",
            perplexity=perplexity_subject,
            random_state=42,
        ).fit_transform(subject_features)
        subject_png_path, subject_csv_path = _save_subject_specific_tsne(
            subject_points,
            subject_classes,
            int(subject_id),
            out_dir,
        )
        outputs.extend([subject_png_path, subject_csv_path])

    if include_3d:
        perplexity_3d = _get_tsne_perplexity(features_scaled.shape[0], perplexity)
        tsne3 = TSNE(
            n_components=3,
            init="pca",
            learning_rate="auto",
            perplexity=perplexity_3d,
            random_state=42,
        )
        points3 = tsne3.fit_transform(features_scaled)

        points3_path = out_dir / "tsne_points_3d.csv"
        np.savetxt(
            points3_path,
            np.column_stack([points3, subject_ids, class_ids]),
            delimiter=",",
            header="tsne_x,tsne_y,tsne_z,subject_id,class_id",
            comments="",
        )
        outputs.append(points3_path)

        subject3d_path = out_dir / "tsne_subject_9colors_3d.png"
        _save_scatter_3d(
            points3,
            subject_ids,
            f"3D t-SNE by Subject | {run_dir.name}",
            "Subject",
            subject3d_path,
            list(plt.cm.tab10.colors),
        )
        outputs.append(subject3d_path)

        class3d_path = out_dir / "tsne_class_colors_3d.png"
        _save_scatter_3d(
            points3,
            class_ids,
            f"3D t-SNE by Class | {run_dir.name}",
            "Class",
            class3d_path,
            CLASS_COLOR_PALETTE,
        )
        outputs.append(class3d_path)

    return outputs


def main():
    parser = argparse.ArgumentParser(description="Generate t-SNE plots from an existing result directory.")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--config", default=None)
    parser.add_argument("--model-name", default=None)
    parser.add_argument("--evaluate-mode", default=None)
    parser.add_argument("--use-transformer", default=None)
    parser.add_argument("--pool1", type=int, default=None)
    parser.add_argument("--pool2", type=int, default=None)
    parser.add_argument("--flatten", type=int, default=None)
    parser.add_argument("--perplexity", type=float, default=30.0)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--include-3d", action="store_true")
    args = parser.parse_args()

    run_dir = Path(args.run_dir).resolve()
    cfg = _load_cfg(run_dir, args.config)
    cfg = _apply_overrides(cfg, args)
    output_dir = Path(args.output_dir).resolve() if args.output_dir else None
    outputs = generate_tsne_visuals_for_run(
        run_dir=run_dir,
        cfg=cfg,
        output_dir=output_dir,
        perplexity=args.perplexity,
        batch_size_override=args.batch_size,
        include_3d=args.include_3d,
    )
    for output in outputs:
        print(output)


if __name__ == "__main__":
    main()
