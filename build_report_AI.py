import csv, glob, json, statistics as st, sys
from pathlib import Path
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

R = Path('/autofs/space/vangelis_001/users/Anees/EEGminer')
OUT = sys.argv[1]
TXT = json.load(open(sys.argv[2])) if len(sys.argv) > 2 else {}
NF = {'ad_cn': 10, 'music_rest_ds002721': 10}

def uar(task, m, need=None):
    v = [json.load(open(f))['val']['uar'] for f in glob.glob(str(R / f'runs/{task}_{m}/fold*/metrics.json'))]
    need = need or (9 if task.startswith('therapy') else 10)
    return (st.mean(v), len(v) >= need) if v else (None, False)

d = Document()
sec = d.sections[0]
sec.page_width, sec.page_height = Inches(8.5), Inches(11)
for s in ('left_margin', 'right_margin', 'top_margin', 'bottom_margin'):
    setattr(sec, s, Inches(1))
for name, size, b, a in (('Normal', 11, 0, 6), ('Title', 22, 0, 4), ('Heading 1', 15, 16, 6), ('Heading 2', 12, 10, 4), ('List Bullet', 11, 0, 3), ('List Number', 11, 0, 3)):
    x = d.styles[name]
    x.font.name, x.font.size = 'Arial', Pt(size)
    rf = x.element.get_or_add_rPr().get_or_add_rFonts()
    for k in list(rf.attrib):
        if 'Theme' in k: del rf.attrib[k]
    rf.set(qn('w:eastAsia'), 'Arial'); rf.set(qn('w:hAnsi'), 'Arial'); rf.set(qn('w:cs'), 'Arial')
    x.paragraph_format.space_before, x.paragraph_format.space_after = Pt(b), Pt(a)
    if name.startswith(('Head', 'Title')):
        x.font.color.rgb = RGBColor(0x1F, 0x2A, 0x44); x.font.bold = True; x.paragraph_format.keep_with_next = True

def P(t, style=None, size=None, italic=False, keep=False):
    p = d.add_paragraph(style=style)
    for i, part in enumerate(t.split('**')):
        r = p.add_run(part); r.bold = bool(i % 2); r.italic = italic
        if size: r.font.size = Pt(size)
    p.paragraph_format.keep_with_next = keep
    return p
H = lambda t, l=1: d.add_heading(t, l)
def B(items, style='List Bullet'):
    for t in items: P(t, style)

def T(head, rows, widths, size=9, bold_max=False):
    t = d.add_table(rows=1, cols=len(head)); t.style = 'Table Grid'; t.autofit = False
    def cell(c, txt, b=False, fill=None, center=False):
        p = c.paragraphs[0]; p.paragraph_format.space_after = Pt(1); p.paragraph_format.space_before = Pt(1)
        if center: p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(str(txt)); r.font.size = Pt(size); r.bold = b
        if fill:
            s = OxmlElement('w:shd'); s.set(qn('w:val'), 'clear'); s.set(qn('w:color'), 'auto'); s.set(qn('w:fill'), fill)
            c._tc.get_or_add_tcPr().append(s)
    for c, h in zip(t.rows[0].cells, head): cell(c, h, True, 'DCE4F0')
    h = OxmlElement('w:tblHeader'); h.set(qn('w:val'), 'true'); t.rows[0]._tr.get_or_add_trPr().append(h)
    for r in rows:
        tr = t.add_row(); k = OxmlElement('w:cantSplit'); tr._tr.get_or_add_trPr().append(k)
        nums = [float(v[:-1]) for v in r if isinstance(v, str) and v.endswith('%') and v[:-1].isdigit()]
        for c, v in zip(tr.cells, r):
            best = bold_max and nums and str(v).endswith('%') and v[:-1].isdigit() and float(v[:-1]) == max(nums)
            cell(c, v, best)
    for row in t.rows:
        for c, w in zip(row.cells, widths): c.width = Inches(w)
    for g, w in zip(t._tbl.tblGrid.findall(qn('w:gridCol')), widths): g.set(qn('w:w'), str(int(w * 1440)))
    for row in t.rows[:-1]:
        for c in row.cells: c.paragraphs[0].paragraph_format.keep_with_next = len(rows) < 13
    d.add_paragraph().paragraph_format.space_after = Pt(2)

def FIG(name, cap):
    p = d.add_paragraph(); p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(R / 'results/interpretability' / name), width=Inches(6.5))
    P(cap, size=9, italic=True)

d.add_heading('EEGminer: which scalp regions drive each class', 0)
P('Project report, 15 December 2026. Updated 16 December 2026.', size=10)

H('Summary')
B(TXT.get('summary', ['PENDING']))

if 'update' in TXT:
    H('Project update, 16 December 2026')
    for k, v in TXT['update'].items(): H(k, 2); B(v)

H('Data and tasks')
P('All datasets are public. Each task is a two-class problem, and the models are always tested on people they were not trained on.', keep=True)
T(['Task', 'Dataset', 'People', 'Recordings or trials', 'Channels'], [
    ["Alzheimer's vs healthy", 'ds004504', '65', '65', '19'],
    ['Before, during, after music therapy in intensive care (three pairwise tasks)', 'ds004840', '9', '32 per task', '8'],
    ['Music vs rest', 'ds002721', '31', '2,338', '19'],
    ['Music vs rest', 'PhysioNet auditory-eeg', '20', '1,269', '4'],
    ['Positive vs negative music', 'ds008701', '20', '318', '66'],
    ['More vs less enjoyed music', 'ds003774', '20', '169', '129'],
    ['Familiar vs unfamiliar music', 'Zenodo 15086711', '22', '2,560', '62'],
    ['Mental workload vs rest', 'STEW', '48', '96', '14']], [2.6, 1.5, .65, 1.0, .75])

H('Methods')
H('Preprocessing', 2)
P('Signals were band-pass filtered at 1-45 Hz, cleaned of artifacts with wavelet-enhanced ICA, re-referenced to the average of all electrodes and resampled to 128 Hz. The Alzheimer\'s and music familiarity datasets had already been cleaned by their authors, so the ICA step was skipped for them.')
H('Models and evaluation', 2)
P('EEGminer (Ludwig et al., 2024) learns two frequency filters per electrode (two shared ones in the phase-locking version) and feeds simple features to a linear classifier. The features are signal strength per electrode ("mag"), correlation between electrode pairs ("corr") or phase locking between pairs ("plv"). It is compared with linear support vector machines and four deep networks.')
P('Evaluation is 10-fold cross-validation split by person. For the therapy tasks each fold holds out one of the nine patients. The score is balanced accuracy, where 50% is chance.')
H('Finding the regions behind each class', 2)
P('EEGminer\'s decision is a sum of one term per electrode (or pair) and filter, so each part of the decision can be traced to a place on the scalp. Two questions are answered from all folds together:')
B(['**Direction: which class does a stronger signal point to?** This uses activation patterns (Haufe et al., 2014) rather than raw classifier weights, because a weight can be large only to cancel noise from another electrode.',
   '**Evidence: did this electrode really help on new people?** This is its contribution to separating the two classes in held-out people.'])
P('Evidence is tested by permutation across people, with correction for testing many electrodes or pairs within a map. It is not corrected across the different tasks and models. Each electrode is tested once. The frequency bands only describe where its signal comes from, because many learned filters are wide.')

H('Classification results')
P('Mean balanced accuracy on held-out people. The best score in each row is in bold. A dash means the run had not finished when this report was written.', keep=True)
M = ['mag', 'corr', 'plv', 'svm_mag', 'svm_corr', 'shallownet', 'eegnet', 'syncnet', 'spdnet']
rows = []
for t, n in [('workload', 'Workload (STEW)'), ('ad_cn', "Alzheimer's vs healthy"), ('therapy_pre_during', 'Before vs during therapy'), ('therapy_during_post', 'During vs after therapy'), ('therapy_pre_post', 'Before vs after therapy'), ('music_rest_ds002721', 'Music vs rest (ds002721)'), ('music_rest_physionet', 'Music vs rest (PhysioNet)'), ('music_valence_met', 'Positive vs negative music'), ('music_enjoyment_musing', 'Enjoyment'), ('music_familiarity_interoception', 'Familiarity')]:
    rows.append([n] + [f'{100 * u:.0f}%' if ok else '-' for u, ok in (uar(t, m) for m in M)])
T(['Task', 'EEGm. mag', 'EEGm. corr', 'EEGm. plv', 'SVM mag', 'SVM corr', 'Shall. Net', 'EEG Net', 'Sync Net', 'SPD Net'], rows, [1.55] + [.55] * 9, size=8, bold_max=True)
P('EEGminer is not consistently better than the standard models. Its advantage is that its decisions can be traced to electrodes. Music preference, enjoyment and familiarity are close to chance for most models, so they were left out of the region analysis.')

H('Which regions point to which class')
P('Electrodes that passed the test in the signal-strength model (corrected p < 0.05). The band is the one that contributes most.', keep=True)
NICE = {'CN': 'Healthy', 'AD': "Alzheimer's", 'pre': 'Before', 'during': 'During', 'post': 'After', 'music': 'Music', 'rest': 'Rest'}
def passed(task, m='mag'):
    q = list(csv.DictReader(open(R / f'results/interpretability/{task}_{m}.csv')))[::5]
    return [x for x in q if float(x['site_p_corrected']) < .05]
def pf(p): return '< 0.001' if float(p) < .001 else f'{float(p):.3f}'
rows = []
for t, n in [('ad_cn', "Alzheimer's vs healthy"), ('therapy_pre_during', 'Before vs during therapy'), ('therapy_during_post', 'During vs after therapy'), ('therapy_pre_post', 'Before vs after therapy'), ('music_rest_ds002721', 'Music vs rest (ds002721)')]:
    q = passed(t)
    rows += [[n if i == 0 else '', f"{x['site']} ({x['region']})", x['band'], NICE[x['stronger_goes_with']], pf(x['site_p_corrected'])] for i, x in enumerate(q)] or [[n, 'None', '', '', '']]
T(['Task', 'Electrode', 'Main band', 'Stronger signal points to', 'p'], rows, [1.9, 1.9, .8, 1.2, .7])
FIG('ad_cn_mag.png', "Figure 1. Alzheimer's vs healthy, signal-strength model.")
P("**Alzheimer's.** Healthy people show stronger alpha at the back of the head, and Alzheimer's patients show more theta over the left temporal electrodes. This slowing is a well-known feature of Alzheimer's disease, which supports the method.")
FIG('therapy_during_post_mag.png', 'Figure 2. During vs after music therapy, all eight electrodes, signal-strength model.')
P('**Therapy.** With all eight electrodes, occipital and central electrodes point to "during". Slow activity at the forehead (Fp1, Fp2) is strong before and after therapy, which could be brain activity or eye movement. The next section checks this.')

H('Check for eye movements')
P('Fp1 and Fp2 sit just above the eyes and pick up blinks. Both were removed from the therapy data. The remaining six electrodes were re-referenced to their own average, because the original average reference spreads a blink to every electrode. The models were then retrained from scratch on the same patient splits.')
nf = all(uar(f'{t}_noFp', m)[1] for t in ('therapy_pre_during', 'therapy_during_post', 'therapy_pre_post') for m in ('mag', 'corr'))
if nf:
    P('As a comparison, the same was done with T3 and T4 (left and right temporal) removed instead. This shows how much is lost simply by having six electrodes rather than eight.')
    P('Balanced accuracy on held-out patients.', keep=True)
    rows = [[n, *[f"{100 * uar(t + s, m)[0]:.0f}%" for m in ('mag', 'corr') for s in ('', '_noFp', '_noT34')]] for t, n in [('therapy_pre_during', 'Before vs during'), ('therapy_during_post', 'During vs after'), ('therapy_pre_post', 'Before vs after')]]
    T(['Task', 'Strength, all 8', 'Strength, no Fp1/Fp2', 'Strength, no T3/T4', 'Correlation, all 8', 'Correlation, no Fp1/Fp2', 'Correlation, no T3/T4'], rows, [1.16, .89, .89, .89, .89, .89, .89], size=8)
    P('Electrodes and pairs that passed the test without Fp1 and Fp2 (corrected p < 0.05).', keep=True)
    rows = []
    for t, n in [('therapy_pre_during', 'Before vs during'), ('therapy_during_post', 'During vs after'), ('therapy_pre_post', 'Before vs after')]:
        for m, mn in (('mag', 'Strength'), ('corr', 'Correlation')):
            q = passed(t + '_noFp', m)
            rows.append([n, mn, '; '.join(f"{x['site']} ({NICE[x['stronger_goes_with']].lower()}, p {pf(x['site_p_corrected']) if '<' in pf(x['site_p_corrected']) else '= ' + pf(x['site_p_corrected'])})" for x in q) or 'None'])
    T(['Task', 'Model', 'Passed, with the class a stronger value points to'], rows, [1.5, 1.0, 4.0])
    FIG('therapy_during_post_noFp_mag.png', 'Figure 3. During vs after music therapy without Fp1 and Fp2, signal-strength model.')
for t in TXT.get('eye', ['PENDING']): P(t)

H('Does pretraining on healthy listeners help?')
P('The version of EEGminer that maps different EEG caps to the same 19 positions was trained two ways on the same patient splits: from scratch, and starting from filters learned on healthy music listeners. Balanced accuracy on held-out patients:', keep=True)
def vu(t, m): return f"{100 * st.mean(json.load(open(f))['val']['uar'] for f in glob.glob(str(R / f'runs/{t}_{m}/fold*/metrics.json'))):.0f}%"
rows = [[n, *[vu(t, m + x) for m in ('vmag', 'vcorr', 'vplv') for x in ('', '_pre')]] for t, n in [('therapy_pre_during', 'Before vs during'), ('therapy_during_post', 'During vs after'), ('therapy_pre_post', 'Before vs after')]]
T(['Task', 'Strength, scratch', 'Strength, pretrained', 'Correlation, scratch', 'Correlation, pretrained', 'Phase locking, scratch', 'Phase locking, pretrained'], rows, [1.16, .89, .89, .89, .89, .89, .89], size=8)
P('Three scores rose, four fell and two did not change, and the average change was zero. Area under the ROC curve rose in three comparisons and fell in six. These models use all eight electrodes, so they share the forehead problem described above. With nine patients, a small benefit could still be missed.')

H('Limits')
B(['**Nine therapy patients.** One or two recordings can change these scores, so the therapy results are exploratory.',
   '**Other explanations.** Sedation, time since admission, sound equipment and movement may differ between therapy phases and have not been ruled out.',
   '**Electrodes are not brain regions.** "Left temporal electrodes" is accurate; "left temporal lobe" would need source localization.',
   '**Association only.** The maps show what separates the classes, not what causes them.',
   '**One random seed.** Every result here comes from a single training seed. Two more are being trained for the therapy models.'])

H('What a MICCAI paper would still need')
P('The method itself is published, so applying it to these datasets is not new enough on its own. The most original part is the version that maps different EEG caps to the same 19 positions, so that it can learn from healthy listeners and be adapted to patients. In its current form this did not improve the therapy results, so a paper would need a different main contribution or clear evidence of a benefit on more patients. It would also need to:', keep=True)
B(['Settle the eye-movement question by checking the forehead signal for blinks.',
   'Repeat the therapy results with several seeds and show that the maps stay stable (training in progress).',
   'Test differences between models statistically, by patient.', 'Confirm the results on a second, larger clinical dataset.'], 'List Number')

H('Files and how to rerun')
P('Everything is in /autofs/space/vangelis_001/users/Anees/EEGminer.', keep=True)
T(['File', 'Purpose'], [
    ['interpret_regions_AI.py', 'Makes the region maps and tables'],
    ['drop_channels_AI.py', 'Removes electrodes and re-references the rest'],
    ['results/interpretability/', 'A figure and table per task and model, plus summary.csv'],
    ['prepared/therapy_*_noFp.pkl', 'Therapy data without Fp1 and Fp2'],
    ['runs/therapy_*_noFp_mag, _corr', 'Models trained without Fp1 and Fp2'],
    ['runs/therapy_*_noT34_mag, _corr', 'Models trained without T3 and T4'],
    ['runs/therapy_*_v*_pre', 'Models started from pretrained filters'],
    ['runs/.redo_and_seeds.sh', 'Queue for the three reruns and the repeat seeds']], [2.6, 3.9])
for c in ['python drop_channels_AI.py prepared/therapy_pre_during.pkl prepared/therapy_pre_during_noFp.pkl --drop Fp1 Fp2',
          'python train_AI.py --data prepared/therapy_pre_during_noFp.pkl --model mag --folds-from runs/therapy_pre_during_svm_mag --out runs/therapy_pre_during_noFp_mag',
          'python interpret_regions_AI.py --tasks therapy_pre_during_noFp --models mag']:
    p = d.add_paragraph(); r = p.add_run(c); r.font.name = 'Courier New'; r.font.size = Pt(8.5)
H('References', 2)
P('Ludwig S, et al. EEGminer: discovering interpretable features of brain activity with learnable filters. J Neural Eng. 2024;21:036010.', size=9.5)
P('Haufe S, et al. On the interpretation of weight vectors of linear models in multivariate neuroimaging. NeuroImage. 2014;87:96-110.', size=9.5)
d.core_properties.title = 'EEGminer: which scalp regions drive each class'; d.core_properties.author = ''
d.save(OUT)
