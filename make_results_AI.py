"""Collect the STEW workload runs into an Excel workbook next to the paper's Table 1.

Usage:
    python make_results_AI.py [--runs runs] [--out results/stew_workload_results.xlsx]

Reads runs/workload_<model>/config.json and fold*/metrics.json. Missing folds stay blank,
so the script can also be run while training is still in progress.
"""
import argparse
import json
from pathlib import Path

from openpyxl import Workbook
from openpyxl.comments import Comment
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

# (run name, display name, family, paper params, paper val UAR mean, paper std)
# Paper: Ludwig et al. 2024, J. Neural Eng. 21 036010, Table 1, "Workload vs Rest" column.
MODELS = [
    ('mag',        'EEGminer mag.',  'EEGminer',      113,   0.82, 0.11),
    ('corr',       'EEGminer corr.', 'EEGminer',      267,   0.80, 0.13),
    ('plv',        'EEGminer PLV',   'EEGminer',      189,   0.85, 0.06),
    ('svm_mag',    'SVM mag.',       'SVM',           84,    0.71, 0.12),
    ('svm_corr',   'SVM corr.',      'SVM',           3486,  0.83, 0.16),
    ('shallownet', 'ShallowNet',     'Deep learning', 35601, 0.85, 0.12),
    ('eegnet',     'EEGNet',         'Deep learning', 1253,  0.86, 0.10),
    ('syncnet',    'SyncNet',        'Deep learning', 941,   0.84, 0.11),
    ('spdnet',     'SPDNet',         'Deep learning', 785,   0.73, 0.11),
]
N_FOLDS = 10
PAPER_SRC = ('Source: Ludwig et al. 2024, J. Neural Eng. 21 036010, Table 1, '
             '"Workload vs Rest" column (mean ± std over 10 folds).')

FONT = 'Arial'
F_BODY = Font(name=FONT, size=10)
F_BOLD = Font(name=FONT, size=10, bold=True)
F_INPUT = Font(name=FONT, size=10, color='0000FF')       # hardcoded numbers
F_LINK = Font(name=FONT, size=10, color='008000')        # pulled from another sheet
F_TITLE = Font(name=FONT, size=13, bold=True)
F_NOTE = Font(name=FONT, size=9, italic=True, color='595959')
HEAD_FILL = PatternFill('solid', start_color='D9E1F2')
THIN = Side(style='thin', color='BFBFBF')
BOX = Border(top=THIN, bottom=THIN, left=THIN, right=THIN)


def load_run(run_dir):
    folds = {}
    for k in range(1, N_FOLDS + 1):
        f = run_dir / f'fold{k}' / 'metrics.json'
        if f.exists():
            folds[k] = json.loads(f.read_text())
    cfg = json.loads((run_dir / 'config.json').read_text()) if (run_dir / 'config.json').exists() else {}
    return folds, cfg


def count_params(name, cfg):
    """Trainable parameters of our model (for SVMs: number of input features)."""
    if name.startswith('svm'):
        return None
    try:
        from train_AI import build_model
        n_ch = 14
        n_time = int(round(cfg.get('window_sec', 20.) * cfg.get('fs', 128.)))
        model = build_model(name, [n_ch, n_time], 'workload', cfg.get('fs', 128.))
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    except Exception:
        return None


def header(ws, row, labels, widths=None):
    for j, lab in enumerate(labels, start=1):
        c = ws.cell(row=row, column=j, value=lab)
        c.font, c.fill, c.border = F_BOLD, HEAD_FILL, BOX
        c.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)
    if widths:
        for j, w in enumerate(widths, start=1):
            ws.column_dimensions[get_column_letter(j)].width = w


def per_fold_sheet(wb, title, runs, metric, split):
    ws = wb.create_sheet(title)
    header(ws, 1, ['Model'] + [f'Fold {k}' for k in range(1, N_FOLDS + 1)], [16] + [9] * N_FOLDS)
    for i, (name, disp, *_ ) in enumerate(MODELS, start=2):
        ws.cell(row=i, column=1, value=disp).font = F_BOLD
        folds = runs[name][0]
        for k in range(1, N_FOLDS + 1):
            c = ws.cell(row=i, column=k + 1)
            v = folds.get(k, {}).get(split, {}).get(metric)
            if v is not None:
                c.value = round(float(v), 4)
            c.font, c.number_format, c.border = F_INPUT, '0.000', BOX
    ws.freeze_panes = 'B2'
    note = ws.cell(row=len(MODELS) + 3, column=1,
                   value=f'{split} {metric.upper()} per fold, read from runs/workload_<model>/fold<k>/metrics.json. '
                         'Blank = fold not finished.')
    note.font = F_NOTE
    return ws


def build(runs_root, out_path):
    runs = {}
    for name, *_ in MODELS:
        d = runs_root / f'workload_{name}'
        runs[name] = load_run(d) if d.exists() else ({}, {})

    wb = Workbook()
    ws = wb.active
    ws.title = 'Summary'

    # Per-fold sheets first (the summary formulas point at them)
    val_ws = per_fold_sheet(wb, 'Val UAR per fold', runs, 'uar', 'val')
    tr_ws = per_fold_sheet(wb, 'Train UAR per fold', runs, 'uar', 'train')
    auc_ws = per_fold_sheet(wb, 'Val AUC per fold', runs, 'auc', 'val')

    ws['A1'] = 'EEGminer on STEW (workload vs rest): our results vs the paper'
    ws['A1'].font = F_TITLE
    ws['A2'] = ('Validation UAR = balanced accuracy on held-out subjects (0.5 = chance). '
                'Mean ± std over 10 subject-held-out folds; all models use the same folds.')
    ws['A2'].font = F_NOTE

    cols = ['Model', 'Type', 'Folds done', 'Our val UAR', 'Our std', 'Paper val UAR', 'Paper std',
            'Ours − paper', 'Within paper ± std?', 'Our train UAR', 'Our val AUC',
            'Our params', 'Paper params']
    header(ws, 4, cols, [16, 14, 10, 11, 9, 11, 9, 11, 12, 11, 11, 11, 11])
    ws.row_dimensions[4].height = 30

    first = 5
    for i, (name, disp, fam, p_params, p_mean, p_std) in enumerate(MODELS):
        r = first + i
        src = i + 2  # row on per-fold sheets
        rng = lambda sh: f"'{sh.title}'!B{src}:{get_column_letter(N_FOLDS + 1)}{src}"
        folds, cfg = runs[name]

        ws.cell(row=r, column=1, value=disp).font = F_BOLD
        ws.cell(row=r, column=2, value=fam).font = F_BODY
        ws.cell(row=r, column=3, value=f'=COUNT({rng(val_ws)})').font = F_LINK
        ws.cell(row=r, column=4, value=f'=IF(C{r}=0,"",AVERAGE({rng(val_ws)}))').font = F_LINK
        ws.cell(row=r, column=5, value=f'=IF(C{r}=0,"",STDEVP({rng(val_ws)}))').font = F_LINK
        ws.cell(row=r, column=6, value=p_mean).font = F_INPUT
        ws.cell(row=r, column=7, value=p_std).font = F_INPUT
        ws.cell(row=r, column=8, value=f'=IF(C{r}=0,"",D{r}-F{r})').font = F_BODY
        ws.cell(row=r, column=9, value=f'=IF(C{r}=0,"",IF(ABS(H{r})<=G{r},"yes","no"))').font = F_BODY
        ws.cell(row=r, column=10, value=f'=IF(COUNT({rng(tr_ws)})=0,"",AVERAGE({rng(tr_ws)}))').font = F_LINK
        ws.cell(row=r, column=11, value=f'=IF(COUNT({rng(auc_ws)})=0,"",AVERAGE({rng(auc_ws)}))').font = F_LINK

        n_feat = next((m.get('n_features') for m in folds.values() if m.get('n_features')), None)
        ours = n_feat if name.startswith('svm') else count_params(name, cfg)
        ws.cell(row=r, column=12, value=ours).font = F_INPUT
        ws.cell(row=r, column=13, value=p_params).font = F_INPUT

        for j in range(1, len(cols) + 1):
            c = ws.cell(row=r, column=j)
            c.border = BOX
            if j in (4, 5, 6, 7, 10, 11):
                c.number_format = '0.000'
            elif j == 8:
                c.number_format = '+0.000;-0.000;0.000'
            elif j in (12, 13):
                c.number_format = '#,##0'
            if j >= 3:
                c.alignment = Alignment(horizontal='center')

    last = first + len(MODELS) - 1
    ws.cell(row=first, column=6).comment = Comment(PAPER_SRC, 'EEGminer')
    ws.cell(row=first, column=12).comment = Comment(
        'Neural nets: trainable parameters of our model for 14 ch × 20 s input. '
        'SVMs: number of input features (as in the paper).', 'EEGminer')

    n = last + 2
    notes = [
        'Legend: blue = numbers typed in (per-fold results, paper values, parameter counts); '
        'green = pulled from the per-fold sheets; black = calculated here.',
        PAPER_SRC,
        '"Within paper ± std?" = our mean is within one paper standard deviation of the paper mean.',
        'Train UAR much higher than val UAR means the model fits training subjects better than new ones.',
        'Data: STEW (48 subjects, 14-ch Emotiv, rest vs SIMKAP workload, 2.5 min each), 1–45 Hz Butterworth, '
        'wICA, common average reference, 128 Hz. 20 s windows; validation averages predictions over all '
        'consecutive windows of each recording.',
        'Training: EEGminer 5000 epochs, SGD Nesterov, lr 2e-3 cosine, batch 256, MSE + L1; deep baselines '
        '100 epochs Adam + BCE; SVM = linear SVM on 6-band magnitude / correlation features.',
        'Folds: see sheet "Folds" (seed 0). Raw run outputs: EEGminer/runs/workload_<model>/.',
    ]
    for k, t in enumerate(notes):
        c = ws.cell(row=n + k, column=1, value=t)
        c.font = F_NOTE
    ws.freeze_panes = 'C5'

    # Folds sheet: which subjects were held out in each fold
    fws = wb.create_sheet('Folds')
    folds_file = next((runs_root / f'workload_{m[0]}' / 'folds.json' for m in MODELS
                       if (runs_root / f'workload_{m[0]}' / 'folds.json').exists()), None)
    header(fws, 1, ['Fold', 'Held-out (validation) subjects'], [8, 60])
    if folds_file:
        fd = json.loads(folds_file.read_text())
        for k, subs in enumerate(fd['folds'], start=1):
            fws.cell(row=k + 1, column=1, value=k).font = F_BODY
            fws.cell(row=k + 1, column=2, value=', '.join(subs)).font = F_BODY

    out_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out_path)
    return out_path


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--runs', default='runs')
    ap.add_argument('--out', default='results/stew_workload_results.xlsx')
    a = ap.parse_args()
    print('Saved', build(Path(a.runs), Path(a.out)))
