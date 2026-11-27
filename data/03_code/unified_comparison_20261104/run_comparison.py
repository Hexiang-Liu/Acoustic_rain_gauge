"""Unified data protocol around the existing models; original files remain intact.

Run with the bundled Python through run_all.ps1. All outputs are task-local.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE / 'dependencies'))
os.environ.setdefault('MPLBACKEND', 'Agg')
os.environ.setdefault('PYTHONHASHSEED', '42')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
os.environ.setdefault('TF_ENABLE_ONEDNN_OPTS', '0')
os.environ.setdefault('NUMBA_NUM_THREADS', '4')

import numpy as np
import pandas as pd

CONFIG = json.loads((HERE / 'config.json').read_text(encoding='utf-8'))
LABELS = ['Light rain', 'Moderate rain', 'Heavy rain']
SURFACES = {'steel': '304 Stainless Steel', 'Cu': 'Pure Copper',
            'Al': '5052 Aluminum', 'plastic': 'Acrylic Sheet'}


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def original_functions():
    """Extract exact original function ASTs without executing top-level training."""
    namespace = {'np': np, 'FS': CONFIG['sampling_hz']}
    provenance = []
    for filename, functions in [
        ('task1_random_forest.py', ['extract_time_domain_features']),
        ('task2_svm.py', []),
        ('task3_1dcnn.py', ['format_1d_input', 'build_1d_resnet']),
        ('task3_resnet.py', ['extract_mel_spectrograms', 'build_mini_resnet']),
        ('hyperparameter_search/common/tuning_utils.py', []),
    ]:
        src_path = ROOT / filename
        snap = HERE / 'source_snapshot' / filename
        snap.parent.mkdir(parents=True, exist_ok=True)
        if not snap.exists():
            shutil.copy2(src_path, snap)
        if sha(src_path) != sha(snap):
            raise RuntimeError(f'Original source changed since snapshot: {filename}')
        tree = ast.parse(snap.read_text(encoding='utf-8-sig'))
        nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in functions]
        assert {n.name for n in nodes} == set(functions)
        for n in nodes:
            exec(compile(ast.Module(body=[n], type_ignores=[]), str(snap), 'exec'), namespace)
        provenance.append({'source': filename, 'sha256': sha(src_path), 'exact_functions': functions})
    save_json(HERE / 'audit' / 'source_provenance.json', provenance)
    return namespace


def prepare_data():
    """Validate timestamps and cut RAW time intervals before any window allocation."""
    previous_protocol = HERE / 'audit' / 'protocol.json'
    if previous_protocol.exists() and json.loads(previous_protocol.read_text(encoding='utf-8')) != CONFIG:
        raise RuntimeError('Protocol differs from cached run. Use a new output directory.')
    fs = CONFIG['sampling_hz']
    width = int(fs * CONFIG['window_seconds'])
    hop = int(fs * CONFIG['step_seconds'])
    all_rows, audits, excluded = [], [], []
    for material in CONFIG['materials']:
        cache_path = HERE / 'data' / f'{material}.npz'
        manifest_path = HERE / 'data' / f'{material}_manifest.csv'
        if cache_path.exists():
            existing = json.loads((HERE / 'data' / f'{material}_sources.json').read_text(encoding='utf-8'))
            for a in existing:
                if sha(ROOT / a['source_file']) != a['file_sha256']:
                    raise RuntimeError('Raw source differs from cached data')
            all_rows.extend(pd.read_csv(manifest_path).to_dict('records'))
            audits.extend(existing)
            excluded.extend(pd.read_csv(HERE / 'data' / f'{material}_excluded.csv').to_dict('records'))
            continue
        xs, rows, material_audit, dropped = [], [], [], []
        for label, rain in enumerate(['light', 'moderate', 'heavy']):
            path = ROOT / f'data_{material}' / f'{rain}_{material}.xlsx'
            print(f'Reading {path.name}', flush=True)
            frame = pd.read_excel(path)
            if len(frame.columns) != 2:
                raise ValueError(f'Expected time and voltage columns: {path}')
            v = pd.to_numeric(frame.iloc[:, 1], errors='raise').to_numpy(dtype=np.float64)
            if not np.all(np.isfinite(v)):
                raise ValueError(f'Invalid voltage values in {path}')
            t = pd.to_datetime(frame.iloc[:, 0], errors='raise')
            elapsed = (t - t.iloc[0]).dt.total_seconds().to_numpy()
            timestamp_error = float(np.max(np.abs(elapsed - np.arange(len(v)) / fs)))
            # Excel's date serialization produces occasional 1-ms quantization errors.
            if not np.all(np.diff(elapsed) > 0) or timestamp_error > 0.0011:
                raise ValueError(f'Timestamps are not continuous {fs} Hz in {path}')
            n = len(v)
            b1 = int(n * CONFIG['train_fraction'])
            b2 = int(n * (CONFIG['train_fraction'] + CONFIG['validation_fraction']))
            intervals = [('train', 0, b1), ('validation', b1, b2), ('test', b2, n)]
            # Original demeaning retained, with fitted mean restricted to training time.
            baseline = float(v[:b1].mean())
            centered = v - baseline
            source = path.relative_to(ROOT).as_posix()
            counts = {s: 0 for s, _, _ in intervals}
            for start in range(0, n - width + 1, hop):
                end = start + width
                split = next((s for s, lo, hi in intervals if lo <= start and end <= hi), None)
                sid = f'{material}/{rain}/{start:07d}:{end:07d}'
                if split is None:
                    dropped.append({'sample_id': sid, 'source_file': source,
                                    'start_sample': start, 'end_sample_exclusive': end,
                                    'reason': 'crosses raw train/validation/test boundary'})
                    continue
                counts[split] += 1
                segment = centered[start:end]
                rows.append({'sample_id': sid, 'material': material, 'source_file': source,
                             'label': label, 'rainfall': LABELS[label], 'split': split,
                             'start_sample': start, 'end_sample_exclusive': end,
                             'start_seconds': start / fs, 'end_seconds_exclusive': end / fs,
                             'start_timestamp': t.iloc[start].isoformat(),
                             'end_timestamp_exclusive': (t.iloc[0] + pd.Timedelta(seconds=end / fs)).isoformat(),
                             'window_sha256': hashlib.sha256(segment.astype('<f8').tobytes()).hexdigest()})
                xs.append(segment)
            material_audit.append({'material': material, 'rainfall': LABELS[label],
                'source_file': source, 'file_sha256': sha(path), 'samples': n,
                'sampling_hz': fs, 'duration_seconds': n / fs,
                'max_timestamp_grid_error_seconds': timestamp_error,
                'start_timestamp': t.iloc[0].isoformat(), 'last_timestamp': t.iloc[-1].isoformat(),
                'train_end_seconds': b1 / fs, 'validation_end_seconds': b2 / fs,
                'train_mean_mv': baseline, 'counts': counts})
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        mf = pd.DataFrame(rows)
        # Input row order is identical for every representation and model.
        np.savez_compressed(cache_path, X=np.array(xs), y=mf.label.to_numpy(),
                            split=mf.split.to_numpy(dtype=str), sample_id=mf.sample_id.to_numpy(dtype=str))
        mf.to_csv(manifest_path, index=False, encoding='utf-8-sig')
        pd.DataFrame(dropped).to_csv(HERE / 'data' / f'{material}_excluded.csv', index=False, encoding='utf-8-sig')
        save_json(HERE / 'data' / f'{material}_sources.json', material_audit)
        all_rows.extend(rows)
        audits.extend(material_audit)
        excluded.extend(dropped)
    pd.DataFrame(all_rows).to_csv(HERE / 'data' / 'all_samples.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(excluded).to_csv(HERE / 'data' / 'excluded_boundary_windows.csv', index=False, encoding='utf-8-sig')
    save_json(HERE / 'audit' / 'raw_sources.json', audits)
    save_json(HERE / 'audit' / 'protocol.json', CONFIG)
    assert_integrity()


def assert_integrity():
    checks = []
    for material in CONFIG['materials']:
        frame = pd.read_csv(HERE / 'data' / f'{material}_manifest.csv')
        assert frame.sample_id.is_unique
        for source, group in frame.groupby('source_file', sort=False):
            chunks = [group[group.split == s] for s in ['train', 'validation', 'test']]
            assert all(len(g) for g in chunks)
            assert chunks[0].end_sample_exclusive.max() <= chunks[1].start_sample.min()
            assert chunks[1].end_sample_exclusive.max() <= chunks[2].start_sample.min()
            assert (group.end_sample_exclusive - group.start_sample == 1000).all()
            assert (group.start_sample % 500 == 0).all()
            checks.append({'source_file': source, 'no_raw_sample_overlap_across_splits': True,
                           'unique_sample_ids': True, 'window_points': 1000, 'step_points': 500})
    save_json(HERE / 'audit' / 'data_integrity.json', checks)


def metrics(y, pred):
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
    report = classification_report(y, pred, labels=[0, 1, 2], target_names=LABELS,
                                   output_dict=True, zero_division=0)
    return {'accuracy': float(accuracy_score(y, pred)), 'report': report,
            'confusion_matrix': confusion_matrix(y, pred, labels=[0, 1, 2]).tolist()}


def plot_results(material, model, y, pred, history=None):
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.metrics import confusion_matrix
    plt.rcParams.update({'font.family': 'Times New Roman', 'axes.unicode_minus': False,
                         'xtick.labelsize': 12, 'ytick.labelsize': 12})
    out = HERE / 'figures' / model / material
    out.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 3))
    sns.heatmap(confusion_matrix(y, pred, labels=[0, 1, 2]), annot=True, fmt='d', cmap='Blues',
                ax=ax, xticklabels=LABELS, yticklabels=LABELS, vmin=0,
                vmax=int(np.bincount(y, minlength=3).max()))
    ax.set(title='Confusion Matrix', xlabel='Predicted', ylabel='Actual')
    fig.tight_layout()
    fig.savefig(out / 'confusion_matrix.jpg', dpi=300)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.scatter(np.arange(len(y)), y, color='blue', label='Actual', alpha=0.5, s=30)
    ax.scatter(np.arange(len(y)), pred, color='red', marker='x', label='Predicted', s=30)
    ax.set_yticks([0, 1, 2], LABELS)
    ax.set(title='Actual vs. Predicted', xlabel='Test Sample Index')
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / 'actual_vs_predicted.jpg', dpi=300)
    plt.close(fig)
    if history:
        for key, ylabel in [('loss', 'Loss'), ('accuracy', 'Accuracy')]:
            fig, ax = plt.subplots(figsize=(5, 3))
            ax.plot(np.arange(1, 21), history[key], label='Training')
            ax.plot(np.arange(1, 21), history['val_' + key], label='Validation')
            ax.set(xlabel='Epoch', ylabel=ylabel, title=f'Training and Validation {ylabel}')
            ax.legend()
            fig.tight_layout()
            fig.savefig(out / f'{key}_curve.jpg', dpi=300)
            plt.close(fig)


def train_one(material, key, funcs):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import ParameterGrid
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    import joblib
    result_path = HERE / 'results' / f'{key}_{material}.json'
    if result_path.exists():
        print(f'Existing completed run: {key} {material}', flush=True)
        return
    dataset = np.load(HERE / 'data' / f'{material}.npz')
    x, y, splits = dataset['X'], dataset['y'], dataset['split']
    masks = {s: splits == s for s in ['train', 'validation', 'test']}
    started = time.perf_counter()
    print(f'TRAIN {key} {material}', flush=True)
    history = None
    model_dir = HERE / 'models' / key / material
    model_dir.mkdir(parents=True, exist_ok=True)
    if key in ['rf', 'svm']:
        feats = funcs['extract_time_domain_features'](x)
        xt, xv, xe = [feats[masks[s]] for s in ['train', 'validation', 'test']]
        scaler = None
        if key == 'svm':
            scaler = StandardScaler().fit(xt)
            xt, xv, xe = [scaler.transform(z) for z in [xt, xv, xe]]
        # Exact grids/fixed parameters from the existing search; no old test metrics reused.
        src = (HERE / 'source_snapshot/hyperparameter_search/common/tuning_utils.py').read_text(encoding='utf-8-sig')
        definitions = [n for n in ast.parse(src).body if isinstance(n, ast.Assign)
                       and any(isinstance(t, ast.Name) and t.id in
                               ['RF_PARAM_GRID', 'RF_FIXED_PARAMS', 'SVM_PARAM_GRID', 'SVM_FIXED_PARAMS'] for t in n.targets)]
        params_ns = {}
        exec(compile(ast.Module(body=definitions, type_ignores=[]), '<original parameter grids>', 'exec'), params_ns)
        prefix = key.upper()
        fixed = params_ns[f'{prefix}_FIXED_PARAMS']
        candidates = []
        from sklearn.metrics import f1_score, accuracy_score
        factory = RandomForestClassifier if key == 'rf' else SVC
        for i, params in enumerate(ParameterGrid(params_ns[f'{prefix}_PARAM_GRID'])):
            candidate = factory(**params, **fixed).fit(xt, y[masks['train']])
            vp = candidate.predict(xv)
            score = (float(f1_score(y[masks['validation']], vp, labels=[0, 1, 2], average='macro', zero_division=0)),
                     float(accuracy_score(y[masks['validation']], vp)))
            candidates.append({'params': params, 'validation_macro_f1': score[0], 'validation_accuracy': score[1]})
            if i == 0 or score > best_score:
                best_score, model, best_params = score, candidate, params
            if i % 36 == 0:
                print(f'  {key} {material} grid {i + 1}', flush=True)
        pd.DataFrame([{'params': json.dumps(r['params']), **{k: v for k, v in r.items() if k != 'params'}}
                      for r in candidates]).to_csv(model_dir / 'validation_search.csv', index=False)
        pred = model.predict(xe)
        val_pred = model.predict(xv)
        joblib.dump({'model': model, 'scaler': scaler, 'protocol': CONFIG}, model_dir / 'model.joblib')
        model_params = {**best_params, **fixed}
    else:
        import tensorflow as tf
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(CONFIG['seed'])
        tf.config.experimental.enable_op_determinism()
        funcs.update({'layers': tf.keras.layers, 'models': tf.keras.models, 'Input': tf.keras.Input})
        if key == '1d_resnet':
            inputs = funcs['format_1d_input'](x).astype(np.float32)
            builder = funcs['build_1d_resnet']
        else:
            import librosa
            funcs['librosa'] = librosa
            inputs = funcs['extract_mel_spectrograms'](x).astype(np.float32)
            builder = funcs['build_mini_resnet']
        model = builder(inputs.shape[1:], num_classes=3)
        model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
        (model_dir / 'architecture.json').write_text(model.to_json(), encoding='utf-8')
        class Progress(tf.keras.callbacks.Callback):
            def on_epoch_end(self, epoch, logs=None):
                print(f'  {key} {material} epoch {epoch + 1}/20 loss={logs["loss"]:.4f} val_acc={logs["val_accuracy"]:.4f}', flush=True)
        fitted = model.fit(inputs[masks['train']], y[masks['train']],
                           epochs=CONFIG['epochs'], batch_size=CONFIG['batch_size'],
                           validation_data=(inputs[masks['validation']], y[masks['validation']]),
                           verbose=0, callbacks=[Progress()])
        history = {k: [float(z) for z in v] for k, v in fitted.history.items()}
        pd.DataFrame({'epoch': range(1, 21), **history}).to_csv(model_dir / 'training_history.csv', index=False)
        probabilities = model.predict(inputs[masks['test']], verbose=0)
        pred = probabilities.argmax(axis=1)
        val_pred = model.predict(inputs[masks['validation']], verbose=0).argmax(axis=1)
        np.save(model_dir / 'test_probabilities.npy', probabilities)
        model.save(model_dir / 'model.keras')
        model_params = {'optimizer': 'adam', 'loss': 'sparse_categorical_crossentropy',
                        'epochs': 20, 'batch_size': 32, 'seed': 42,
                        'selection': 'final epoch', 'input_shape': list(inputs.shape[1:])}
    manifest = pd.read_csv(HERE / 'data' / f'{material}_manifest.csv')
    outputs = manifest.loc[masks['test']].copy()
    outputs.insert(0, 'test_index', np.arange(len(outputs)))
    outputs['prediction'] = pred
    outputs['prediction_name'] = [LABELS[i] for i in pred]
    pred_dir = HERE / 'predictions' / key
    pred_dir.mkdir(parents=True, exist_ok=True)
    outputs.to_csv(pred_dir / f'{material}.csv', index=False, encoding='utf-8-sig')
    test_metrics = metrics(y[masks['test']], pred)
    payload = {'model': key, 'material': material, 'parameters': model_params,
               'protocol_sha256': sha(HERE / 'config.json'),
               'test_sample_ids_sha256': hashlib.sha256('\n'.join(outputs.sample_id).encode()).hexdigest(),
               'sizes': {s: int(m.sum()) for s, m in masks.items()},
               'validation': metrics(y[masks['validation']], val_pred), 'test': test_metrics,
               'seconds_including_preprocessing_and_search': time.perf_counter() - started,
               'history': history}
    plot_results(material, key, y[masks['test']], pred, history)
    save_json(result_path, payload)
    print(f'DONE {key} {material} accuracy={test_metrics["accuracy"]:.6f}', flush=True)


def aggregate():
    overall, classes, equality = [], [], []
    for key in CONFIG['models']:
        for material in CONFIG['materials']:
            p = HERE / 'results' / f'{key}_{material}.json'
            if not p.exists():
                continue
            r = json.loads(p.read_text(encoding='utf-8'))
            report = r['test']['report']
            overall.append({'Model': key, 'Material': SURFACES[material],
                'Accuracy_pct': 100 * r['test']['accuracy'],
                'Macro_precision_pct': 100 * report['macro avg']['precision'],
                'Macro_recall_pct': 100 * report['macro avg']['recall'],
                'Macro_F1_pct': 100 * report['macro avg']['f1-score'],
                'Weighted_F1_pct': 100 * report['weighted avg']['f1-score'],
                'Train_N': r['sizes']['train'], 'Validation_N': r['sizes']['validation'], 'Test_N': r['sizes']['test']})
            for label in LABELS:
                v = report[label]
                classes.append({'Model': key, 'Material': SURFACES[material], 'Rainfall intensity': label,
                    'Precision_pct': 100 * v['precision'], 'Recall_pct': 100 * v['recall'],
                    'F1_pct': 100 * v['f1-score'], 'Support': int(v['support']),
                    'Overall_accuracy_pct': 100 * r['test']['accuracy']})
    (HERE / 'tables').mkdir(exist_ok=True)
    pd.DataFrame(overall).to_csv(HERE / 'tables' / 'overall_metrics.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(classes).to_csv(HERE / 'tables' / 'class_metrics.csv', index=False, encoding='utf-8-sig')
    for material in CONFIG['materials']:
        reference = None
        checked = []
        for key in CONFIG['models']:
            p = HERE / 'predictions' / key / f'{material}.csv'
            if not p.exists():
                continue
            f = pd.read_csv(p)
            identity = f[['sample_id', 'label', 'window_sha256', 'start_sample', 'end_sample_exclusive']]
            if reference is None:
                reference = identity
            else:
                pd.testing.assert_frame_equal(reference, identity)
            checked.append(key)
        equality.append({'material': material, 'models_checked': checked,
                         'identical_ordered_raw_test_windows_and_labels': len(checked) == 4,
                         'test_samples': len(reference) if reference is not None else 0})
    save_json(HERE / 'audit' / 'identical_test_samples.json', equality)
    if len(overall) == 16:
        assert all(r['identical_ordered_raw_test_windows_and_labels'] for r in equality)
        import importlib.metadata
        versions = {p: importlib.metadata.version(p) for p in ['numpy', 'pandas', 'scikit-learn', 'tensorflow', 'librosa', 'matplotlib', 'seaborn']}
        save_json(HERE / 'audit' / 'environment.json', {'python': sys.version, 'packages': versions})
        save_json(HERE / 'audit' / 'completion.json', {'completed_runs': 16, 'identity_checks_passed': True,
                  'source_files_unchanged': all(sha(ROOT / r['source']) == r['sha256']
                     for r in json.loads((HERE / 'audit/source_provenance.json').read_text(encoding='utf-8')))})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--aggregate-only', action='store_true')
    parser.add_argument('--model', nargs='+', default=CONFIG['models'], choices=CONFIG['models'])
    parser.add_argument('--material', nargs='+', default=CONFIG['materials'], choices=CONFIG['materials'])
    args = parser.parse_args()
    funcs = original_functions()
    if args.aggregate_only:
        aggregate()
        return
    prepare_data()
    if args.prepare_only:
        return
    for material in args.material:
        for key in args.model:
            train_one(material, key, funcs)
            aggregate()


if __name__ == '__main__':
    main()
