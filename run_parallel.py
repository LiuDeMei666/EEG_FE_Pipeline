"""
run_parallel.py - Dynamic task-pool multi-GPU dispatcher for CTNet_Pipeline.

Usage:
    python run_parallel.py --config configs/dataset_A.yaml --gpu1_capacity 3 --gpu2_capacity 6
    python run_parallel.py --config configs/dataset_B.yaml --gpu1_capacity 0 --gpu2_capacity 9 --gpu2_id 1
    python run_parallel.py --config configs/dataset_A.yaml --gpu1_capacity 3 --gpu2_capacity 6
"""
import subprocess
import time
import argparse
import os
import datetime
import threading
import sys
import queue
import yaml

from utils import save_overall_confusion_matrix


def ensure_result_structure(out_dir):
    paths = {
        'root': out_dir,
        'logs': os.path.join(out_dir, 'logs'),
        'models': os.path.join(out_dir, 'models'),
        'predictions': os.path.join(out_dir, 'predictions'),
        'curves': os.path.join(out_dir, 'curves'),
        'metrics': os.path.join(out_dir, 'metrics'),
        'summary': os.path.join(out_dir, 'summary'),
        'tsne': os.path.join(out_dir, 'tsne'),
        'meta': os.path.join(out_dir, 'meta'),
    }
    for path in paths.values():
        os.makedirs(path, exist_ok=True)
    return paths


def worker(gpu_id, task_queue, out_dir, artifact_dirs, status_dict, finished_dict, lock, config_path, epochs_override, model_override):
    while True:
        try:
            subject_idx = task_queue.get_nowait()
        except queue.Empty:
            break

        with lock:
            status_dict[subject_idx] = f"Starting on GPU {gpu_id}..."

        cmd = [
            sys.executable, "-u", "train.py",
            "--config", config_path,
            "--subject", str(subject_idx),
            "--gpu", str(gpu_id),
            "--out_dir", out_dir
        ]
        if model_override:
            cmd += ["--model", model_override]
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)

        log_file_path = os.path.join(artifact_dirs['logs'], f"subject_{subject_idx}_run.log")
        with open(log_file_path, "w", encoding='utf-8') as log_file:
            for line in iter(p.stdout.readline, ''):
                log_file.write(line)
                log_file.flush()

                if "train_acc:" in line and "val_acc:" in line:
                    try:
                        parts = line.strip().split()
                        epoch_str = parts[0].split('_')[1]
                        idx = line.find("train_acc:")
                        metrics_str = line[idx:].strip()
                        with lock:
                            status_dict[subject_idx] = f"[GPU {gpu_id}] epoch: {epoch_str:<4} | {metrics_str}"
                    except Exception:
                        pass
                elif "The test accuracy is" in line:
                    with lock:
                        status_dict[subject_idx] = f"[GPU {gpu_id}] Finished - " + line.strip()

        p.wait()

        with lock:
            finished_dict[subject_idx] = True
            if "Finished" not in status_dict[subject_idx]:
                status_dict[subject_idx] = f"[GPU {gpu_id}] Stopped/Exited."

        task_queue.task_done()



def main():
    parser = argparse.ArgumentParser(description="CTNet parallel training dispatcher.")
    parser.add_argument('--config', type=str, default='/home/quanyj/LIUDEMEI/projects/EEG/CTNet_Pipeline/configs2aloso/a_loso_axisasym_e01c_2coral_lc10_100ep copy.yaml', help='YAML config file')
    parser.add_argument('--subjects', type=int, nargs='+', default=None, help='List of subjects (0-indexed)')
    parser.add_argument('--gpu1_capacity', type=int, default=9, help='Workers on GPU 1')
    parser.add_argument('--gpu2_capacity', type=int, default=0, help='Workers on GPU 2')
    parser.add_argument('--gpu1_id', type=str, default='0', help='GPU 1 ID')
    parser.add_argument('--gpu2_id', type=str, default='1', help='GPU 2 ID')
    parser.add_argument('--model', type=str, default='', help='Override model_name in config (empty uses config file value)')
    parser.add_argument('--out_dir', type=str, default='', help='Existing directory to append into')
    parser.add_argument('--epochs_override', type=int, default=0, help='Deprecated; config training.epochs now has priority and this flag is ignored')
    args = parser.parse_args()

    with open(args.config, 'r') as f:
        cfg = yaml.safe_load(f)

    if args.epochs_override and args.epochs_override > 0:
        print(
            f"epochs_override={args.epochs_override} was provided but is ignored; "
            f"using config training.epochs={cfg['training']['epochs']}"
        )

    dataset_type = cfg['data']['dataset_type']
    n_subject = cfg['data']['n_subject']
    preprocessing_cfg = cfg.get('preprocessing', {})
    use_ea = preprocessing_cfg.get('use_ea', cfg.get('use_ea', False))
    use_ra = preprocessing_cfg.get('use_ra', cfg.get('use_ra', False))
    use_dann = bool(cfg.get('use_dann', False))
    dataset_key = str(dataset_type).strip().lower()
    should_auto_plot_tsne = dataset_key in {'a', 'b', 'dataset_a', 'dataset_b', 'bcic2a', 'bcic2b'}

    subjects_list = args.subjects if args.subjects else list(range(n_subject))

    if args.out_dir:
        out_dir = args.out_dir
    else:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        model_name = args.model if args.model else cfg.get('model_name', 'UnknownModel')
        evaluate_mode = cfg['data'].get('evaluate_mode', 'UnknownMode')
        out_dir = os.path.join("results", dataset_type, model_name, evaluate_mode, timestamp)

    artifact_dirs = ensure_result_structure(out_dir)
    config_snapshot_path = os.path.join(artifact_dirs['meta'], 'config_used.yaml')
    if not os.path.exists(config_snapshot_path):
        with open(config_snapshot_path, 'w', encoding='utf-8') as f:
            yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)

    total_subjects = len(subjects_list)
    status_dict = {s: "Waiting in pool..." for s in subjects_list}
    finished_dict = {s: False for s in subjects_list}
    lock = threading.Lock()

    task_queue = queue.Queue()
    for s in subjects_list:
        task_queue.put(s)

    print(f"Dynamic Dispatch: {args.gpu1_capacity} workers on GPU {args.gpu1_id}, "
          f"{args.gpu2_capacity} workers on GPU {args.gpu2_id}")
    print(f"Config: {args.config} | Dataset: {dataset_type} | use_ea: {use_ea} | use_ra: {use_ra} | use_dann: {use_dann}")
    print(f"Results and logs will be saved to: {out_dir}")
    print("\n" * total_subjects)

    threads = []
    for _ in range(args.gpu1_capacity):
        t = threading.Thread(target=worker, args=(
            args.gpu1_id, task_queue, out_dir, artifact_dirs, status_dict, finished_dict, lock,
            args.config, 0, args.model))
        t.daemon = True
        t.start()
        threads.append(t)
        time.sleep(1)

    for _ in range(args.gpu2_capacity):
        t = threading.Thread(target=worker, args=(
            args.gpu2_id, task_queue, out_dir, artifact_dirs, status_dict, finished_dict, lock,
            args.config, 0, args.model))
        t.daemon = True
        t.start()
        threads.append(t)
        time.sleep(1)

    try:
        while True:
            all_done = True
            with lock:
                sys.stdout.write(f"\033[{total_subjects}A")
                for subject_idx in subjects_list:
                    is_finished = finished_dict[subject_idx]
                    if not is_finished:
                        all_done = False
                    status = "DONE" if is_finished else ("WAIT" if "Waiting" in status_dict[subject_idx] else "RUN ")
                    line_content = f"Subject {subject_idx} [{status}]: {status_dict[subject_idx]}"
                    sys.stdout.write(f"\033[K{line_content}\n")
                sys.stdout.flush()
            if all_done:
                break
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\nInterrupted by user. Waiting for threads to exit...")
        sys.exit(1)

    for t in threads:
        t.join(timeout=1.0)

    print(f"\nAll parallel training jobs completed. Check {out_dir} for results.")

    try:
        import pandas as pd
        records = []
        metric_rows = []
        history_frames = []
        prediction_paths = []
        for s in subjects_list:
            metric_path = os.path.join(artifact_dirs['metrics'], f"result_metric_subject_{s}.csv")
            curve_path = os.path.join(artifact_dirs['curves'], f"process_train_subject_{s}.csv")
            prediction_path = os.path.join(artifact_dirs['predictions'], f"pred_true_subject_{s}.csv")

            if os.path.exists(metric_path):
                try:
                    df = pd.read_csv(metric_path)
                    if len(df) > 0:
                        row = df.iloc[0]
                        metric_rows.append(df)
                        records.append({
                            'subject_id': s + 1,
                            'accuracy_mean': row.get('accuracy', 0),
                            'accuracy_std': 0.0,
                            'kappa_mean': row.get('kappa', 0) / 100.0,
                            'kappa_std': 0.0,
                            'f1_score_mean': row.get('f1', 0) / 100.0,
                            'f1_score_std': 0.0,
                            'precision_mean': row.get('precision', 0),
                            'precision_std': 0.0,
                            'recall_mean': row.get('recall', 0),
                            'recall_std': 0.0
                        })
                except Exception as e:
                    print(f"Failed to parse {metric_path}: {e}")

            if os.path.exists(curve_path):
                try:
                    df_curve = pd.read_csv(curve_path)
                    df_curve.insert(0, 'subject_id', s + 1)
                    history_frames.append(df_curve)
                except Exception as e:
                    print(f"Failed to parse {curve_path}: {e}")

            if os.path.exists(prediction_path):
                prediction_paths.append(prediction_path)

        if records:
            df_all = pd.DataFrame(records)
            df_all.set_index('subject_id', inplace=True)
            mean_row = df_all.mean(axis=0)
            mean_row.name = 'MEAN'
            df_all = pd.concat([df_all, pd.DataFrame(mean_row).T])
            csv_path = os.path.join(out_dir, "subject_summary_stats.csv")
            df_all.to_csv(csv_path, index=True)
            df_all.to_csv(os.path.join(artifact_dirs['summary'], "subject_summary_stats.csv"), index=True)
            print(f"Summary CSV generated at: {csv_path}")
            print(f"MEAN accuracy: {df_all.loc['MEAN', 'accuracy_mean']:.2f}%")
            print(f"MEAN kappa: {df_all.loc['MEAN', 'kappa_mean']:.4f}")

        if metric_rows:
            df_metrics = pd.concat(metric_rows, ignore_index=True)
            df_metrics.to_csv(os.path.join(artifact_dirs['summary'], 'per_subject_metrics.csv'), index=False)

        if history_frames:
            df_history = pd.concat(history_frames, ignore_index=True)
            df_history.to_csv(os.path.join(artifact_dirs['summary'], 'train_history_all.csv'), index=False)

        if prediction_paths:
            summary_png_path = os.path.join(artifact_dirs['summary'], 'overall_confusion_matrix.png')
            summary_count_csv_path = os.path.join(artifact_dirs['summary'], 'overall_confusion_matrix_counts.csv')
            summary_norm_csv_path = os.path.join(artifact_dirs['summary'], 'overall_confusion_matrix_normalized.csv')
            root_png_path = os.path.join(out_dir, 'overall_confusion_matrix.png')

            cm_info = save_overall_confusion_matrix(
                dataset_type=dataset_type,
                prediction_csv_paths=prediction_paths,
                image_path=summary_png_path,
                count_csv_path=summary_count_csv_path,
                normalized_csv_path=summary_norm_csv_path,
            )
            if cm_info is not None:
                try:
                    import shutil
                    shutil.copyfile(summary_png_path, root_png_path)
                except Exception as e:
                    print(f"Failed to copy confusion matrix image to root result dir: {e}")

                print(f"Overall confusion matrix generated at: {summary_png_path}")
                print(f"Overall confusion matrix counts saved at: {summary_count_csv_path}")

        if should_auto_plot_tsne:
            tsne_cmd = [
                sys.executable,
                "analysis/plot_tsne_from_run.py",
                "--run-dir",
                out_dir,
                "--output-dir",
                artifact_dirs['tsne'],
                "--batch-size",
                "256",
            ]
            try:
                completed = subprocess.run(
                    tsne_cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    check=False,
                )
                if completed.returncode == 0:
                    print("Automatic t-SNE generation completed.")
                    for line in completed.stdout.strip().splitlines():
                        if line.strip():
                            print(line.strip())
                else:
                    print("Automatic t-SNE generation failed.")
                    if completed.stdout:
                        print(completed.stdout.strip())
            except Exception as e:
                print(f"Automatic t-SNE generation failed with exception: {e}")
    except ImportError:
        print("Pandas not found. Skipping CSV generation.")


if __name__ == '__main__':
    main()
