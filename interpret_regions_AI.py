"""Which scalp regions and frequency bands push EEGminer towards which class?

Works on finished cross-validation runs of train_AI.py (models mag, corr, vmag, vcorr) and uses all
folds, not one checkpoint. The model's logit is a plain sum,  logit = bias + sum_k w_k * z_k,
with z_k the batch-normalised magnitude (per electrode) or |correlation| (per electrode pair) after
a learned filter. Each term is split over delta..gamma by the share of the filtered signal's power
in that band, which makes features comparable across folds whose filters differ.

Two maps per task:
  direction  Haufe et al. (2014) activation pattern cov(z_k, logit) / sd(logit), training subjects,
             averaged over folds. Positive: a larger value goes with class 1. (Raw weights are NOT
             used for direction: a weight can be large only to cancel noise in another electrode.)
  evidence   w_k * z_k on HELD-OUT subjects, class 1 minus class 0, averaged per subject. Positive:
             this region / band really helped to separate the classes in people the model never saw.
             The values add up to the held-out logit separation.
Significance of the evidence: permutation over subjects (sign flips if every subject has both
classes, otherwise label shuffles), one-sided, max-statistic corrected over all electrodes (or pairs).
Each electrode / pair is tested ONCE, on its evidence summed over bands: a broad filter spreads one
feature over several bands, so separate band tests would repeat the same finding. The band columns
describe where that feature gets its signal; they are not separate discoveries.

These are scalp electrodes, not brain sources, and associations, not causes.

Usage
  python interpret_regions_AI.py                                  # default tasks, mag and corr
  python interpret_regions_AI.py --tasks ad_cn --models mag
Output: results/interpretability/<task>_<model>.{png,csv} and summary.csv
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Circle

from eeg_data_AI import eval_window_starts, fold_indices, load_prepared, read_json, standardize
from montage_AI import VIRTUAL, positions
from train_AI import build_model

TASKS = ['ad_cn', 'therapy_pre_during', 'therapy_during_post', 'therapy_pre_post', 'music_rest_ds002721']
BANDS = [('delta', 1, 4), ('theta', 4, 8), ('alpha', 8, 13), ('beta', 13, 30), ('gamma', 30, 45)]
BAND_SPLIT = [0, 4, 8, 13, 30, 65]      # edges used for the split, so that the shares add up to 1
NICE = {'pre': 'before therapy', 'during': 'during therapy', 'post': 'after therapy',
        'CN': 'healthy', 'AD': "Alzheimer's", 'music': 'music', 'rest': 'rest'}
INK, INK2, GRID, SURFACE = '#0b0b0b', '#52514e', '#c3c2b7', '#fcfcfb'
CMAP = LinearSegmentedColormap.from_list('div', ['#2a78d6', '#f0efec', '#e34948'])


def region(name):
    n = name.lower()
    n = {'t3': 't7', 't4': 't8', 't5': 'p7', 't6': 'p8'}.get(n, n)
    side = 'midline' if n.endswith('z') else ('left' if int(n[-1]) % 2 else 'right')
    lobe = ('frontal' if n[0] == 'f' else 'temporal' if n[:2] in ('t7', 't8', 'p7', 'p8') else
            'central' if n[0] == 'c' else 'parietal' if n[0] == 'p' else 'occipital')
    return f'{side} {lobe}'


def recording_features(model, data, idx, w, batch=128):
    """Batch-normalised features and model probability per recording (mean over windows)."""
    grab = {}
    h = model.fc_out.register_forward_pre_hook(lambda m, inp: grab.update(z=inp[0]))
    jobs = [(k, s) for k, i in enumerate(idx) for s in eval_window_starts(data[i].shape[-1], w)]
    Z, P, n = np.zeros((len(idx), model.fc_out.in_features)), np.zeros(len(idx)), np.zeros(len(idx))
    with torch.no_grad():
        for b in range(0, len(jobs), batch):
            ch = jobs[b:b + batch]
            p = model(standardize(torch.stack([data[idx[k]][:, s:s + w] for k, s in ch]))).squeeze(-1)
            for (k, _), zk, pk in zip(ch, grab['z'].numpy(), p.numpy()):
                Z[k] += zk
                P[k] += pk
                n[k] += 1
    h.remove()
    return Z / n[:, None], P / n


def mean_psd(data, w, per_rec=4):
    """Average power spectrum per electrode of standardised windows (no labels used)."""
    S, n = 0., 0
    for x in data:
        for s in eval_window_starts(x.shape[-1], w)[:per_rec]:
            S = S + torch.fft.rfft(standardize(x[:, s:s + w]), dim=-1).abs().double() ** 2
            n += 1
    return (S / n).numpy()


def band_shares(model, psd, fs, pairs):
    """(n_features, n_bands): where in the spectrum each feature gets its signal from."""
    H2 = (model.filter.construct_filters().detach() ** 2).sum(-1).numpy()      # (sites * F, freq)
    F = H2.shape[0] // psd.shape[0]
    P = H2 * np.repeat(psd, F, axis=0)
    f = np.linspace(0, fs / 2, P.shape[1])
    S = np.stack([P[:, (f >= a) & (f < b)].sum(1) for a, b in zip(BAND_SPLIT[:-1], BAND_SPLIT[1:])], 1)
    S = (S / S.sum(1, keepdims=True)).reshape(psd.shape[0], F, -1)             # (sites, F, bands)
    if pairs is not None:
        S = (S[pairs[0]] + S[pairs[1]]) / 2
    return S, F


def subject_effects(E, y, subj):
    """E (recordings, ...) -> per-subject values for the permutation test."""
    subs = np.unique(subj)
    paired = all(len(np.unique(y[subj == s])) == 2 for s in subs)
    if paired:
        return np.array([E[(subj == s) & (y == 1)].mean(0) - E[(subj == s) & (y == 0)].mean(0)
                         for s in subs]), None, True
    if any(len(np.unique(y[subj == s])) == 2 for s in subs):
        raise ValueError('some subjects have one class and some have both; no valid permutation here')
    return np.array([E[subj == s].mean(0) for s in subs]), np.array([y[subj == s][0] for s in subs]), False


def permutation_p(D, g, paired, n_perm, rng):
    """One-sided (evidence > 0), max-t corrected over every cell. Returns observed effect, p."""
    flat = D.reshape(len(D), -1)

    def tstat(x, lab):
        if paired:
            m, se = x.mean(0), x.std(0, ddof=1) / np.sqrt(len(x))
        else:
            a, b = x[lab == 1], x[lab == 0]
            m = a.mean(0) - b.mean(0)
            se = np.sqrt(a.var(0, ddof=1) / len(a) + b.var(0, ddof=1) / len(b))
        return m, np.where(se > 1e-9, m / np.maximum(se, 1e-9), 0.)

    obs, t = tstat(flat, g)
    if paired and 2 ** len(flat) <= n_perm:            # few subjects: every sign pattern, exactly
        signs = np.array(np.meshgrid(*[[1, -1]] * len(flat))).reshape(len(flat), -1).T
        null = np.array([tstat(flat * s[:, None], None)[1].max() for s in signs])
        p = (null[None] >= t[:, None] - 1e-9).mean(1)
    else:
        null = np.array([tstat(flat * rng.choice([1, -1], len(flat))[:, None], None)[1].max() if paired
                         else tstat(flat, rng.permutation(g))[1].max() for _ in range(n_perm)])
        p = (1 + (null[None] >= t[:, None] - 1e-9).sum(1)) / (1 + n_perm)
    return obs.reshape(D.shape[1:]), p.reshape(D.shape[1:])


def analyse(task, name, args):
    run = Path(args.runs) / f'{task}_{name}'
    ds = load_prepared(Path(args.prepared) / f'{task}.pkl')
    folds = read_json(run / 'folds.json')
    folds = folds['folds'] if isinstance(folds, dict) else folds
    data = [torch.as_tensor(x).float() for x in ds['data']]
    y, subj = ds['label'], ds['subject']
    sites = VIRTUAL if name[0] == 'v' else list(ds['ch_names'])
    kind = name.lstrip('v')
    pairs = np.triu_indices(len(sites), 1) if kind == 'corr' else None
    n_item = len(sites) if pairs is None else len(pairs[0])

    E = np.full((len(y), n_item, len(BANDS)), np.nan)
    patterns, psd, worst = [], None, 0.
    for k, val_subj in enumerate(folds, 1):
        mfile = run / f'fold{k}' / 'metrics.json'
        if not mfile.exists():
            raise FileNotFoundError(f'{mfile}: fold not finished')
        met = read_json(mfile)
        w = met['window_samples']
        model = build_model(name, [data[0].shape[0], w], ds['task'], ds['fs'], ds['ch_names'])
        model.load_state_dict(torch.load(run / f'fold{k}' / met['checkpoint'], map_location='cpu'))
        model.eval()
        if psd is None:
            psd = mean_psd(data, w)
            if name[0] == 'v':
                W = model.W.numpy().astype(float)
                psd = (W ** 2) @ psd + 1e-12           # approximation: ignores cross-spectra
        S, F = band_shares(model, psd, ds['fs'], pairs)
        wt = model.fc_out.weight.detach().numpy()[0].astype(float)
        tr, va = fold_indices(subj, val_subj)

        Zv, pv = recording_features(model, data, va, w)
        with open(run / f'fold{k}' / 'predictions.csv') as fh:      # must reproduce the saved run
            saved = np.array([float(r['prob']) for r in csv.DictReader(fh)])
        worst = max(worst, np.abs(saved - pv).max())
        E[va] = np.einsum('rif,ifb->rib', (Zv * wt).reshape(len(va), n_item, F), S)

        Zt, _ = recording_features(model, data, tr, w)
        logit = Zt @ wt
        cov = ((Zt - Zt.mean(0)) * (logit - logit.mean())[:, None]).mean(0) / (logit.std() + 1e-12)
        patterns.append(np.einsum('if,ifb->ib', cov.reshape(n_item, F), S))
    if worst > 0.01:
        raise RuntimeError(f'{run}: predictions differ from the saved run by up to {worst:.3f}')

    A = np.array(patterns)
    direction = A.mean(0)
    agree = (np.sign(A) == np.sign(direction)).mean(0)
    D, g, paired = subject_effects(E, y, subj)
    total, p = permutation_p(D.sum(-1), g, paired, args.n_perm, np.random.default_rng(0))
    evid = D.mean(0) if paired else D[g == 1].mean(0) - D[g == 0].mean(0)
    uar = np.mean([read_json(run / f'fold{k}' / 'metrics.json')['val']['uar'] for k in range(1, len(folds) + 1)])
    labels = sites if pairs is None else [f'{sites[i]}-{sites[j]}' for i, j in zip(*pairs)]
    return dict(task=task, name=name, kind=kind, sites=sites, pairs=pairs, labels=labels, direction=direction,
                agree=agree, evid=evid, total=total, p=p, uar=uar, n_subj=len(D), paired=paired, classes=ds['classes'],
                worst=worst)


def head(ax):
    ax.add_patch(Circle((0, 0), 1.0, fill=False, ec=GRID, lw=1.2))
    ax.plot([-.1, 0, .1], [.995, 1.1, .995], color=GRID, lw=1.2)
    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(-1.2, 1.2)
    ax.set_aspect('equal')
    ax.axis('off')


def flat_positions(sites):
    P = positions(sites)
    th = np.arccos(np.clip(P[:, 2], -1, 1))
    xy = P[:, :2] / np.maximum(np.linalg.norm(P[:, :2], axis=1, keepdims=True), 1e-9)
    r = th / th.max() * .88 if th.max() > 0 else th
    return xy * r[:, None]


def plot(r, out):
    xy = flat_positions(r['sites'])
    c0, c1 = (NICE.get(c, c) for c in r['classes'])
    fig, axs = plt.subplots(2, len(BANDS), figsize=(13, 6.4), facecolor=SURFACE)
    fig.subplots_adjust(left=.02, right=.86, top=.80, bottom=.07, wspace=.05, hspace=.16)
    what = 'signal strength' if r['kind'] == 'mag' else 'correlation between electrode pairs'
    fig.text(.02, .955, f'{c0} vs {c1}: where the model looks', fontsize=15, weight='bold', color=INK)
    fig.text(.02, .905, f'EEGminer {r["name"]} ({what}), {r["n_subj"]} people, held-out balanced accuracy '
                        f'{100 * r["uar"]:.0f}% (chance 50%)', fontsize=10.5, color=INK2)
    for row, (M, title) in enumerate([
            (r['direction'], f'Direction: red = stronger goes with {c1}, blue = stronger goes with {c0}'),
            (r['evid'], 'Evidence in held-out people: red = helped, blue = misled. '
                        f'Black outline = {"electrode" if r["kind"] == "mag" else "pair"} with corrected p < 0.05, '
                        'drawn in its strongest band')]):
        norm = Normalize(-np.abs(M).max(), np.abs(M).max())
        fig.text(.02, [.845, .412][row], title, fontsize=11, color=INK)
        for b, (bn, lo, hi) in enumerate(BANDS):
            ax = axs[row, b]
            head(ax)
            ax.text(0, -1.17, f'{bn} {lo}-{hi} Hz', ha='center', va='top', fontsize=9, color=INK2)
            v = M[:, b]
            sig = (r['p'] < .05) & (M.argmax(1) == b) if row else np.zeros(len(v), bool)
            if r['kind'] == 'mag':
                ax.scatter(*xy.T, c=v, cmap=CMAP, norm=norm, s=330, zorder=3, linewidths=np.where(sig, 2, .6),
                           edgecolors=[INK if s else GRID for s in sig])
                for q, s in zip(xy, r['sites']):
                    ax.text(*q, s, ha='center', va='center', fontsize=6.5, zorder=4, color=INK)
            else:
                for e in np.argsort(np.abs(v))[-15:]:
                    i, j = r['pairs'][0][e], r['pairs'][1][e]
                    a = abs(v[e]) / norm.vmax
                    if sig[e]:
                        ax.plot(*xy[[i, j]].T, color=INK, lw=2 + 5 * a, zorder=1.5 + a, solid_capstyle='round')
                    ax.plot(*xy[[i, j]].T, color=CMAP(norm(v[e])), lw=.5 + 4.5 * a, zorder=1.6 + a)
                ax.scatter(*xy.T, s=150, c=SURFACE, edgecolors=GRID, linewidths=.8, zorder=3)
                for q, s in zip(xy, r['sites']):
                    ax.text(*q, s, ha='center', va='center', fontsize=6, zorder=4, color=INK)
        cax = fig.add_axes([.885, [.53, .11][row], .012, .25])
        cb = fig.colorbar(plt.cm.ScalarMappable(norm, CMAP), cax=cax)
        cb.outline.set_visible(False)
        cb.ax.tick_params(labelsize=8, colors=INK2, length=0)
        cb.set_label(['pattern (sd units)', 'logit separation'][row], fontsize=8.5, color=INK2)
    foot = 'Scalp electrodes, not brain sources.'
    if r['kind'] == 'corr':
        foot += ' 15 strongest pairs per band shown.'
    fig.text(.02, .015, foot, fontsize=8.5, color=INK2)
    fig.savefig(out, dpi=170, facecolor=SURFACE)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tasks', nargs='+', default=TASKS)
    ap.add_argument('--models', nargs='+', default=['mag', 'corr'], choices=['mag', 'corr', 'vmag', 'vcorr'])
    ap.add_argument('--runs', default='runs')
    ap.add_argument('--prepared', default='prepared')
    ap.add_argument('--out', default='results/interpretability')
    ap.add_argument('--n-perm', type=int, default=5000)
    ap.add_argument('--threads', type=int, default=6)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for task in args.tasks:
        for name in args.models:
            try:
                r = analyse(task, name, args)
            except (FileNotFoundError, ValueError, RuntimeError) as e:
                print(f'SKIP {task} {name}: {e}', flush=True)
                continue
            plot(r, out / f'{task}_{name}.png')
            rows = []
            for i, lab in enumerate(r['labels']):
                ends = lab.split('-')
                for b, (bn, lo, hi) in enumerate(BANDS):
                    d = r['direction'][i, b]
                    rows.append(dict(task=task, model=name, site=lab, region=' - '.join(region(e) for e in ends),
                                     band=bn, stronger_goes_with=r['classes'][int(d > 0)],
                                     direction=round(d, 4), folds_agree=round(r['agree'][i, b], 2),
                                     heldout_evidence=round(r['evid'][i, b], 4),
                                     site_evidence=round(r['total'][i], 4),
                                     site_p_corrected=round(r['p'][i], 4)))
            rows.sort(key=lambda q: (-q['site_evidence'], q['site'], -q['heldout_evidence']))
            with open(out / f'{task}_{name}.csv', 'w', newline='') as f:
                wr = csv.DictWriter(f, fieldnames=list(rows[0]))
                wr.writeheader()
                wr.writerows(rows)
            top = rows[::len(BANDS)][:8]        # strongest band of the 8 strongest electrodes / pairs
            print(f'\n{task} {name}: UAR {r["uar"]:.3f}, {r["n_subj"]} subjects, paired={r["paired"]}, '
                  f'total held-out separation {r["evid"].sum():.2f}, max prediction mismatch {r["worst"]:.1e}, '
                  f'electrodes/pairs p<.05: {(r["p"] < .05).sum()} of {r["p"].size}')
            for q in top:
                print(f'   {q["site"]:9s} {q["region"]:34s} {q["band"]:6s} -> {q["stronger_goes_with"]:7s} '
                      f'folds {q["folds_agree"]:.2f}  evidence {q["site_evidence"]:+.3f}  p {q["site_p_corrected"]:.4f}',
                      flush=True)
    summary = []                                   # rebuilt from every table in the folder
    for f in sorted(q for q in out.glob('*.csv') if q.name != 'summary.csv'):
        with open(f) as fh:
            summary += list(csv.DictReader(fh))[::len(BANDS)][:8]
    if summary:
        with open(out / 'summary.csv', 'w', newline='') as f:
            wr = csv.DictWriter(f, fieldnames=list(summary[0]))
            wr.writeheader()
            wr.writerows(summary)


if __name__ == '__main__':
    main()
