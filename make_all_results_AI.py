"""Collect every task x model run into one Excel workbook (results/all_results.xlsx).

Usage:
    python make_all_results_AI.py [--runs runs] [--out results/all_results.xlsx]

Reads runs/<task>_<model>/fold<k>/metrics.json. Missing folds stay blank, so it can be run while
training is still going. Summary cells are formulas over the per-fold sheets.
(STEW vs the paper's Table 1 is in the separate make_results_AI.py workbook.)
"""
import argparse
import json
import re
from pathlib import Path

from openpyxl import Workbook
from openpyxl.formatting.rule import ColorScaleRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

# (run prefix, group, dataset, contrast (negative vs positive class), default info if no log)
TASKS = [
    ('workload',                        'Benchmark',        'STEW',                    'rest vs mental workload (SIMKAP)'),
    ('ad_cn',                           'Clinical',         'ds004504',                'healthy (CN) vs Alzheimer\'s (AD)'),
    ('therapy_pre_during',              'Clinical music',   'ds004840 (ICU)',          'before vs during music therapy'),
    ('therapy_pre_post',                'Clinical music',   'ds004840 (ICU)',          'before vs after music therapy'),
    ('therapy_during_post',             'Clinical music',   'ds004840 (ICU)',          'during vs after music therapy'),
    ('music_rest_ds002721',             'Healthy music',    'ds002721',                'rest vs music listening'),
    ('music_rest_physionet',            'Healthy music',    'PhysioNet auditory-eeg',  'rest vs music listening'),
    ('music_valence_met',               'Healthy music',    'MET (ds008701)',          'negative vs positive music'),
    ('music_enjoyment_musing',          'Healthy music',    'MUSIN-G (ds003774)',      'less vs more enjoyed song'),
    ('music_familiarity_interoception', 'Healthy music',    'Zenodo 15086711',         'unfamiliar vs familiar song'),
    ('phmd_phone',                      'Healthy music',    'Zenodo 2617085 (PHMD)',   'phone off vs on (pretraining only)'),
]
FALLBACK_INFO = {'workload': (96, 48, 14)}   # recordings, subjects, channels when no train log exists

MODELS = [  # (run suffix, display, family)
    ('mag', 'EEGminer mag.', 'EEGminer'), ('corr', 'EEGminer corr.', 'EEGminer'),
    ('plv', 'EEGminer PLV', 'EEGminer'),
    ('svm_mag', 'SVM mag.', 'SVM'), ('svm_corr', 'SVM corr.', 'SVM'),
    ('shallownet', 'ShallowNet', 'Deep'), ('eegnet', 'EEGNet', 'Deep'),
    ('syncnet', 'SyncNet', 'Deep'), ('spdnet', 'SPDNet', 'Deep'),
]
N_FOLDS = 10

F_BODY = Font(name='Arial', size=10)
F_BOLD = Font(name='Arial', size=10, bold=True)
F_INPUT = Font(name='Arial', size=10, color='0000FF')
F_LINK = Font(name='Arial', size=10, color='008000')
F_TITLE = Font(name='Arial', size=13, bold=True)
F_NOTE = Font(name='Arial', size=9, italic=True, color='595959')
HEAD_FILL = PatternFill('solid', start_color='D9E1F2')
GROUP_FILL = PatternFill('solid', start_color='F2F2F2')
THIN = Side(style='thin', color='BFBFBF')
BOX = Border(top=THIN, bottom=THIN, left=THIN, right=THIN)
CENTER = Alignment(horizontal='center', vertical='center', wrap_text=True)


def load_folds(run_dir):
    out = {}
    for k in range(1, N_FOLDS + 1):
        f = run_dir / f'fold{k}' / 'metrics.json'
        if f.exists():
            out[k] = json.loads(f.read_text())
    return out


def task_info(task, logs):
    for f in sorted(logs.glob(f'{task}_*.log')):
        m = re.search(r'\| (\d+) recordings, (\d+) subjects, (\d+) channels', f.read_text(errors='ignore'))
        if m:
            return tuple(int(v) for v in m.groups())
    return FALLBACK_INFO.get(task, (None, None, None))


def header(ws, row, labels, widths=None, start=1):
    for j, lab in enumerate(labels, start=start):
        c = ws.cell(row=row, column=j, value=lab)
        c.font, c.fill, c.border, c.alignment = F_BOLD, HEAD_FILL, BOX, CENTER
    if widths:
        for j, w in enumerate(widths, start=start):
            ws.column_dimensions[get_column_letter(j)].width = w


def per_fold_sheet(wb, title, runs, split, metric):
    """Rows: task x model. Returns {(task, model): row}."""
    ws = wb.create_sheet(title)
    header(ws, 1, ['Task', 'Model'] + [f'Fold {k}' for k in range(1, N_FOLDS + 1)], [32, 15] + [8] * N_FOLDS)
    rows, r = {}, 2
    for task, *_ in TASKS:
        for name, disp, _ in MODELS:
            ws.cell(row=r, column=1, value=task).font = F_BODY
            ws.cell(row=r, column=2, value=disp).font = F_BODY
            folds = runs[(task, name)]
            for k in range(1, N_FOLDS + 1):
                c = ws.cell(row=r, column=k + 2)
                v = folds.get(k, {}).get(split, {}).get(metric)
                if v is not None:
                    c.value = round(float(v), 4)
                c.font, c.number_format, c.border = F_INPUT, '0.000', BOX
            rows[(task, name)] = r
            r += 1
    ws.freeze_panes = 'C2'
    ws.cell(row=r + 1, column=1, value=f'{split} {metric.upper()} per fold from runs/<task>_<model>/fold<k>/metrics.json; '
                                       'blank = not run / not finished. ICU therapy tasks have 9 folds (9 patients).'
            ).font = F_NOTE
    return ws, rows


def matrix_block(ws, top, title, sheet, rows, func, fmt, scale=False):
    """Task x model matrix of formulas over a per-fold sheet. Returns last row used."""
    ws.cell(row=top, column=1, value=title).font = F_BOLD
    header(ws, top + 1, ['Task', 'Group', 'Contrast'] + [m[1] for m in MODELS], start=1)
    ws.row_dimensions[top + 1].height = 30
    last_col = get_column_letter(3 + len(MODELS))
    for i, (task, group, _, contrast) in enumerate(TASKS):
        r = top + 2 + i
        ws.cell(row=r, column=1, value=task).font = F_BOLD
        ws.cell(row=r, column=2, value=group).font = F_BODY
        ws.cell(row=r, column=3, value=contrast).font = F_BODY
        for j, (name, *_ ) in enumerate(MODELS):
            src = rows[(task, name)]
            rng = f"'{sheet.title}'!C{src}:{get_column_letter(N_FOLDS + 2)}{src}"
            if func == 'COUNT':
                f = f'=COUNT({rng})'
            else:
                f = f'=IF(COUNT({rng})=0,"",{func}({rng}))'
            c = ws.cell(row=r, column=4 + j, value=f)
            c.font, c.number_format, c.border, c.alignment = F_LINK, fmt, BOX, CENTER
        for j in range(1, 4):
            ws.cell(row=r, column=j).border = BOX
    first, last = top + 2, top + 1 + len(TASKS)
    if scale:
        ws.conditional_formatting.add(
            f'D{first}:{last_col}{last}',
            ColorScaleRule(start_type='num', start_value=0.5, start_color='F8696B',
                           mid_type='num', mid_value=0.7, mid_color='FFEB84',
                           end_type='num', end_value=0.9, end_color='63BE7B'))
    return last


def build(runs_root, out_path):
    runs = {(t, m): (load_folds(runs_root / f'{t}_{m}') if (runs_root / f'{t}_{m}').exists() else {})
            for t, *_ in TASKS for m, *_ in MODELS}
    wb = Workbook()
    ws = wb.active
    ws.title = 'Summary'
    val_ws, rows = per_fold_sheet(wb, 'Val UAR per fold', runs, 'val', 'uar')
    tr_ws, _ = per_fold_sheet(wb, 'Train UAR per fold', runs, 'train', 'uar')

    ws['A1'] = 'EEGminer and baselines on all tasks'
    ws['A1'].font = F_TITLE
    ws['A2'] = ('Validation UAR = balanced accuracy on held-out subjects (0.5 = chance), mean over subject-held-out '
                'folds; all models of a task use the same folds.')
    ws['A2'].font = F_NOTE
    ws.column_dimensions['A'].width = 32
    ws.column_dimensions['B'].width = 15
    ws.column_dimensions['C'].width = 32
    for j in range(len(MODELS)):
        ws.column_dimensions[get_column_letter(4 + j)].width = 11

    r = matrix_block(ws, 4, 'Validation UAR (mean over folds)', val_ws, rows, 'AVERAGE', '0.000', scale=True)
    # Best model per task (among the 9 models)
    bc = 4 + len(MODELS)
    header(ws, 5, ['Best model', 'Best UAR'], [15, 10], start=bc)
    for i in range(len(TASKS)):
        rr = 6 + i
        rng = f'D{rr}:{get_column_letter(bc - 1)}{rr}'
        ws.cell(row=rr, column=bc + 1, value=f'=IF(COUNT({rng})=0,"",MAX({rng}))').number_format = '0.000'
        ws.cell(row=rr, column=bc, value=f'=IF(COUNT({rng})=0,"",INDEX($D$5:${get_column_letter(bc - 1)}$5,'
                                         f'MATCH(MAX({rng}),{rng},0)))')
        for c in (ws.cell(row=rr, column=bc), ws.cell(row=rr, column=bc + 1)):
            c.font, c.border, c.alignment = F_BODY, BOX, CENTER
    r = matrix_block(ws, r + 2, 'Validation UAR std over folds', val_ws, rows, 'STDEVP', '0.000')
    r = matrix_block(ws, r + 2, 'Train UAR (mean over folds)', tr_ws, rows, 'AVERAGE', '0.000')
    r = matrix_block(ws, r + 2, 'Folds finished', val_ws, rows, 'COUNT', '0')

    notes = [
        'Legend: blue = numbers typed in (per-fold results); green = pulled from the per-fold sheets; '
        'black = calculated here. Colour scale: red 0.5 (chance) -> yellow 0.7 -> green 0.9.',
        'Train UAR much higher than validation UAR = the model fits training subjects but does not transfer.',
        'Preprocessing: 1-45 Hz band-pass, wICA (not for ds004504 / Zenodo 15086711, already cleaned), common average '
        'reference, 128 Hz. Training as in the EEGminer paper (EEGminer 5000 or 1200 epochs SGD; deep 100 epochs Adam; '
        'linear SVM on 6-band magnitude / correlation features).',
        'phmd_phone is a control (all trials contain music); it is meant for pretraining, not as a result.',
        'STEW compared with the paper\'s Table 1: results/stew_workload_results.xlsx.',
    ]
    for k, t in enumerate(notes):
        ws.cell(row=r + 2 + k, column=1, value=t).font = F_NOTE
    ws.freeze_panes = 'D6'

    # Datasets sheet
    ds = wb.create_sheet('Datasets', 1)
    header(ds, 1, ['Task', 'Group', 'Dataset', 'Contrast (class 0 vs class 1)', 'Recordings', 'Subjects',
                   'Channels', 'Folds'], [32, 15, 24, 36, 11, 10, 10, 8])
    logs = runs_root / 'logs'
    for i, (task, group, dset, contrast) in enumerate(TASKS, start=2):
        n_rec, n_sub, n_ch = task_info(task, logs)
        ff = next((runs_root / f'{task}_{m}' / 'folds.json' for m, *_ in MODELS
                   if (runs_root / f'{task}_{m}' / 'folds.json').exists()), None)
        n_f = json.loads(ff.read_text())['n_folds'] if ff else None
        for j, v in enumerate([task, group, dset, contrast, n_rec, n_sub, n_ch, n_f], start=1):
            c = ds.cell(row=i, column=j, value=v)
            c.font, c.border = (F_INPUT if j >= 5 else F_BODY), BOX
            if j >= 5:
                c.alignment = CENTER
    ds.freeze_panes = 'B2'

    out_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out_path)
    return out_path


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--runs', default='runs')
    ap.add_argument('--out', default='results/all_results.xlsx')
    a = ap.parse_args()
    print('Saved', build(Path(a.runs), Path(a.out)))
