"""Copy a prepared dataset without some electrodes, re-referenced to the average of those left.

Prepared data are common-average referenced, so a blink picked up at Fp1 / Fp2 is also present (with
opposite sign) in every other electrode. Subtracting the mean of the remaining electrodes removes
that shared part; only dropping the channels would not.

  python drop_channels_AI.py prepared/therapy_pre_during.pkl prepared/therapy_pre_during_noFp.pkl --drop Fp1 Fp2
"""
import argparse

from eeg_data_AI import load_prepared, save_prepared

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('src')
ap.add_argument('dst')
ap.add_argument('--drop', nargs='+', required=True)
a = ap.parse_args()
ds = load_prepared(a.src)
drop = {c.lower() for c in a.drop}
missing = drop - {c.lower() for c in ds['ch_names']}
if missing:
    raise SystemExit(f'not in the dataset: {sorted(missing)}')
keep = [i for i, c in enumerate(ds['ch_names']) if c.lower() not in drop]
ds['data'] = [x[keep] - x[keep].mean(axis=0, keepdims=True) for x in ds['data']]
ds['ch_names'] = [ds['ch_names'][i] for i in keep]
ds['meta'] = dict(ds['meta'], dropped_channels=a.drop, rereferenced='average of remaining channels')
save_prepared(a.dst, ds)
print(a.dst, ds['ch_names'], 'max |mean over channels|', max(float(abs(x.mean(0)).max()) for x in ds['data']))
