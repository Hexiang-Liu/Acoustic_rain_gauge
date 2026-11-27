"""Redraw Fig. 4 with 16-band Mel power spectrograms, using aiagent."""
from pathlib import Path
import argparse
import hashlib
import json
import os
os.environ['MPLBACKEND'] = 'Agg'
import librosa
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OLD = ROOT / 'unified_comparison_20261104'
FS, NFFT, HOP, NMELS = 100, 64, 16, 16
ORDER = [('heavy', 'Heavy rain', 2), ('moderate', 'Moderate rain', 1), ('light', 'Light rain', 0)]
plt.rcParams.update({'font.family': 'Times New Roman', 'font.size': 12,
                     'axes.titlesize': 17, 'axes.titleweight': 'bold',
                     'axes.labelsize': 13, 'xtick.labelsize': 11, 'ytick.labelsize': 11,
                     'axes.unicode_minus': False, 'pdf.fonttype': 42, 'ps.fonttype': 42})


def spectra(voltage):
    stft = librosa.stft(voltage, n_fft=NFFT, hop_length=HOP, win_length=NFFT,
                        window='hann', center=True, pad_mode='constant')
    mel = librosa.feature.melspectrogram(
        y=voltage, sr=FS, n_fft=NFFT, hop_length=HOP, win_length=NFFT,
        window='hann', center=True, pad_mode='constant', power=2.0,
        n_mels=NMELS, fmin=0, fmax=FS/2, htk=False, norm='slaney')
    db = librosa.power_to_db(mel, ref=np.max, amin=1e-10, top_db=80)
    return np.abs(stft), db


def draw(data, name, duration, stft_reference):
    fig, axes = plt.subplots(3, 2, figsize=(12.4, 9.6), layout='constrained')
    for row, (rain, label, _) in enumerate(ORDER):
        magnitude, mel_db = data[rain]
        stft_db = librosa.amplitude_to_db(magnitude, ref=stft_reference, amin=1e-10, top_db=None)
        # Both columns use the same displayed -80..0 dB range across all three rows.
        # Mel pixel centers exactly correspond to band indices 1..16.
        dt, df = HOP/FS, FS/NFFT
        for col, values, yrange, title, ylabel, cmap in [
            (0, stft_db, [-df/2, FS/2+df/2], 'STFT', 'Frequency (Hz)', 'magma'),
            (1, mel_db, [.5, NMELS+.5], 'Mel power spectrogram', 'Mel band index', 'viridis')]:
            ax = axes[row, col]
            # Frame/bin coordinates are centers, so extend by half a pixel.
            extent = [-dt/2, (values.shape[1]-.5)*dt, *yrange]
            im = ax.imshow(values, origin='lower', aspect='auto', interpolation='nearest',
                           extent=extent, cmap=cmap, vmin=-80, vmax=0, rasterized=True)
            ax.set_title(f'{label} - {title}', pad=9)
            ax.set_ylabel(ylabel)
            ax.set_xlabel('Time (s)')
            ax.set_xlim(0, duration)
            ax.set_ylim(0, FS/2) if col == 0 else ax.set_ylim(.5, NMELS+.5)
            ax.xaxis.set_major_locator(MultipleLocator(300 if duration > 10 else 2))
            ax.set_yticks([0, 10, 20, 30, 40, 50] if col == 0 else [1, 4, 8, 12, 16])
            cbar = fig.colorbar(im, ax=ax, fraction=.042, pad=.025, ticks=[-80, -60, -40, -20, 0])
            cbar.ax.tick_params(labelsize=10)
            cbar.set_label('Relative level (dB)', fontsize=11)
    for suffix in ['png', 'tif']:
        kwargs = {'pil_kwargs': {'compression': 'tiff_lzw'}} if suffix == 'tif' else {}
        fig.savefig(HERE / f'{name}.{suffix}', dpi=300, **kwargs)
    fig.savefig(HERE / f'{name}.pdf', dpi=300)
    fig.savefig(HERE / f'{name}_preview.png', dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--skip-full', action='store_true', help='Regenerate the exact-input panel from cached original windows only')
    args = parser.parse_args()
    provenance = json.loads((OLD / 'data/steel_sources.json').read_text(encoding='utf-8'))
    records = {row['source_file']: row for row in provenance}
    audits = {'sampling_hz': FS, 'n_fft': NFFT, 'hop_length': HOP, 'n_mels': NMELS,
              'mel_norm': 'slaney', 'htk': False, 'dct_applied': False, 'sources': [], 'windows': []}
    if not args.skip_full:
        full_data = {}
        for rain, _, _ in ORDER:
            rel = f'data_steel/{rain}_steel.xlsx'
            path = ROOT / rel
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            record = records[rel]
            assert digest == record['file_sha256']
            frame = pd.read_excel(path)
            v = frame.iloc[:, 1].to_numpy(dtype=np.float64)
            assert len(v) == 180000 and np.isfinite(v).all()
            baseline = float(v[:115200].mean())
            assert baseline == record['train_mean_mv']
            full_data[rain] = spectra(v-baseline)
            audits['sources'].append({'file': rel, 'sha256': digest, 'points': len(v),
                                      'training_interval_mean': baseline})
        ref = max(v[0].max() for v in full_data.values())
        draw(full_data, 'Fig4_STFT_Mel_full_record', 1800, ref)
    frame = pd.read_csv(OLD / 'data/steel_manifest.csv')
    exact = {}
    with np.load(OLD / 'data/steel.npz') as raw, np.load(ROOT / 'mfcc_mel_comparison_20261116/features/steel.npz') as features:
        for rain, _, label in ORDER:
            # Same elapsed time for all classes; this is an actual retained training window.
            indices = np.flatnonzero((raw['y'] == label) & (frame.start_sample.to_numpy() == 90000))
            assert len(indices) == 1
            index = int(indices[0])
            assert raw['split'][index] == 'train'
            magnitude, mel = spectra(raw['X'][index])
            np.testing.assert_array_equal(mel.astype(np.float32), features['mel'][index, ..., 0])
            assert mel.shape == (16, 63)
            exact[rain] = (magnitude, features['mel'][index, ..., 0])
            audits['windows'].append({'rainfall': rain, 'sample_id': str(raw['sample_id'][index]),
                                     'start_seconds': 900, 'end_seconds': 910,
                                     'split': 'train', 'shape': [16, 63, 1],
                                     'exactly_matches_saved_network_input': True})
    draw(exact, 'Fig4_STFT_Mel_exact_10s_input', 10, max(v[0].max() for v in exact.values()))
    (HERE / 'verification.json').write_text(json.dumps(audits, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Saved full-record overview and exact 10-second network inputs: PNG/TIFF/PDF.', flush=True)


if __name__ == '__main__':
    main()
