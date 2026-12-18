"""Pretrain the montage-agnostic EEGminer filters on several datasets at once.

One set of learnable filters on the 19 virtual 10-20 sites is shared by all source datasets; each
source has its own BatchNorm + linear head (its own task). Every step draws an oversampled batch of
random windows from each source, sums the losses (MSE + L1 on each head, as in EEGminer) and takes
one SGD step. All subjects of the sources are used (no held-out data needed: the target dataset is
never among the sources). The saved checkpoint is loaded with train_AI.py --init (filters only).

Example (healthy music -> fine-tune on ICU music therapy)
    python pretrain_AI.py --model vcorr --out runs/pretrain_music_vcorr \
        --sources prepared/music_rest_ds002721.pkl prepared/music_rest_physionet.pkl \
                  prepared/music_valence_met.pkl prepared/music_enjoyment_musing.pkl \
                  prepared/music_familiarity_interoception.pkl
    python train_AI.py --data prepared/therapy_pre_during.pkl --model vcorr \
        --init runs/pretrain_music_vcorr/pretrained.pt --folds-from runs/therapy_pre_during_svm_mag \
        --out runs/therapy_pre_during_vcorr_pre
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn, optim

from eeg_data_AI import classification_metrics, load_prepared, oversample, standardize, write_json
from eegminer_plus_AI import EEGminerPlus

L1 = {'mag': 2e-3, 'corr': 3e-3, 'plv': 3e-3}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--sources', nargs='+', required=True, help='prepared .pkl datasets')
    ap.add_argument('--model', required=True, choices=['vmag', 'vcorr', 'vplv'])
    ap.add_argument('--out', required=True, help='output directory')
    ap.add_argument('--window-sec', type=float, default=12., help='window length (shortest source trial 12.8 s)')
    ap.add_argument('--steps', type=int, default=2000)
    ap.add_argument('--batch-size', type=int, default=128, help='windows per source per step')
    ap.add_argument('--lr', type=float, default=2e-3)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--log-every', type=int, default=100)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = ap.parse_args()
    kind = a.model[1:]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    torch.manual_seed(a.seed)

    sources = []
    for path in a.sources:
        ds = load_prepared(path)
        if ds['fs'] != 128:
            raise ValueError(f'{path}: EEGminer needs 128 Hz data')
        w = int(round(a.window_sec * ds['fs']))
        data = [torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)) for x in ds['data']]
        if min(x.shape[-1] for x in data) < w:
            raise ValueError(f'{path}: recordings shorter than the {a.window_sec} s window')
        sources.append(dict(name=Path(path).stem, task=ds['task'], data=data, labels=ds['label'],
                            idx=np.arange(len(data)), ch=list(ds['ch_names'])))
        print(f'{Path(path).stem}: {len(data)} recordings, {len(np.unique(ds["subject"]))} subjects, '
              f'{len(ds["ch_names"])} channels, labels {np.bincount(ds["label"].astype(int)).tolist()}', flush=True)

    # One model per source; all share the SAME filter module
    # .float(): the filter module builds float64 tensors from numpy (same cast as train_AI.build_model)
    models = nn.ModuleList([EEGminerPlus(kind, [len(s['ch']), w], 1, s['ch']) for s in sources]).float().to(a.device)
    shared = models[0].filter
    for m in models[1:]:
        m.filter = shared
    filt = [shared.f_mean, shared.bandwidth, shared.shape, shared.group_delay]
    heads = [p for m in models for n, p in m.named_parameters() if not n.startswith('filter.')]
    opt = optim.SGD([{'params': filt, 'lr': a.lr, 'momentum': 0.99, 'nesterov': True},
                     {'params': heads, 'lr': a.lr, 'momentum': 0.9, 'nesterov': True}])
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.steps, eta_min=0)
    mse = nn.MSELoss()
    ys = [torch.tensor(s['labels'], dtype=torch.float32) for s in sources]

    def batch(s, n):
        ids = rng.choice(oversample(s['idx'], s['labels'], rng), n)
        crops = []
        for i in ids:
            x = s['data'][i]
            st = int(rng.integers(0, x.shape[-1] - w + 1))
            crops.append(x[:, st:st + w])
        return ids, standardize(torch.stack(crops).to(a.device))

    t0, log = time.time(), []
    for step in range(1, a.steps + 1):
        for m in models:
            m.train()
        loss_total, parts = 0., []
        for s, m, y in zip(sources, models, ys):
            ids, x = batch(s, a.batch_size)
            loss = mse(m(x).squeeze(-1), y[ids].to(a.device)) + L1[kind] * m.fc_out.weight.abs().sum()
            loss_total = loss_total + loss
            parts.append(loss.item())
        opt.zero_grad(set_to_none=True)
        loss_total.backward()
        opt.step()
        sched.step()
        if step % a.log_every == 0 or step == 1 or step == a.steps:
            # quick train-set check on fresh random windows
            accs = []
            with torch.no_grad():
                for s, m, y in zip(sources, models, ys):
                    m.eval()
                    ids, x = batch(s, 256)
                    accs.append(classification_metrics(s['labels'][ids], m(x).squeeze(-1).cpu().numpy())['uar'])
            bands = (shared.f_mean.detach().cpu().numpy() * 64).round(1)
            log.append(dict(step=step, loss=float(sum(parts)), train_uar=dict(zip([s['name'] for s in sources], accs))))
            print(f'step {step}/{a.steps} loss {sum(parts):.4f} train UAR ' +
                  ' '.join(f'{s["name"]}={u:.2f}' for s, u in zip(sources, accs)) +
                  f' | filter centres (Hz) {bands[:6].tolist()}... ({time.time() - t0:.0f} s)', flush=True)

    torch.save({k: v.cpu() for k, v in models[0].state_dict().items()}, out / 'pretrained.pt')
    for s, m in zip(sources, models):
        torch.save({k: v.cpu() for k, v in m.state_dict().items()}, out / f'head_{s["name"]}.pt')
    write_json(out / 'pretrain.json', dict(sources=a.sources, model=a.model, window_sec=a.window_sec,
                                           steps=a.steps, batch_size=a.batch_size, lr=a.lr, seed=a.seed, log=log))
    print('Saved', out / 'pretrained.pt')


if __name__ == '__main__':
    main()
