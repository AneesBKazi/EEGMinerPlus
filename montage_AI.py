"""Virtual 10-20 montage: map any electrode set onto the same 19 standard positions.

x_virtual = W @ x, with W (19, C) from Gaussian distance weights between the real electrodes and the 19
standard 10-20 sites (positions from MNE's standard_1005 / GSN-HydroCel-129 montages, unit sphere).
A virtual site is 'covered' only if a real electrode lies within max_dist of it; uncovered sites get a
zero row in W and are masked out of the features, so the model never sees invented channels.

Example
    W, mask = virtual_projection(ds['ch_names'])
"""
import numpy as np

VIRTUAL = ['Fp1', 'Fp2', 'F7', 'F3', 'Fz', 'F4', 'F8', 'T7', 'C3', 'Cz', 'C4', 'T8',
           'P7', 'P3', 'Pz', 'P4', 'P8', 'O1', 'O2']
ALIAS = {'t3': 't7', 't4': 't8', 't5': 'p7', 't6': 'p8',   # old 10-20 names
         'e129': 'cz'}                                          # EGI 129 reference = vertex
HEAD_RADIUS_CM = 9.0      # to express distances in cm on the unit sphere

_POS = None


def _fit_sphere_center(P):
    """Least-squares sphere centre of points P (n, 3)."""
    A = np.c_[2 * P, np.ones(len(P))]
    b = (P ** 2).sum(1)
    sol = np.linalg.lstsq(A, b, rcond=None)[0]
    return sol[:3]


def _positions():
    """name(lower) -> unit vector from the montage's own fitted head-sphere centre.
    Uses standard_1005 and the EGI GSN-HydroCel-129 net (1005 wins for shared names, e.g. Cz)."""
    global _POS
    if _POS is None:
        import mne
        _POS = {}
        for name in ['GSN-HydroCel-129', 'standard_1005']:
            ch_pos = mne.channels.make_standard_montage(name).get_positions()['ch_pos']
            names = list(ch_pos)
            P = np.array([ch_pos[c] for c in names], float)
            P = P - _fit_sphere_center(P)
            P = P / np.linalg.norm(P, axis=1, keepdims=True)
            _POS.update({c.lower(): p for c, p in zip(names, P)})
    return _POS


def positions(ch_names):
    pos = _positions()
    out = []
    for c in ch_names:
        k = ALIAS.get(c.lower(), c.lower())
        if k not in pos:
            raise KeyError(f'No standard position for channel {c!r}')
        out.append(pos[k])
    return np.array(out)


def virtual_projection(ch_names, sigma_cm=2.5, max_dist_cm=4.0):
    """Return W (19, C) float32 (rows sum to 1, zero rows for uncovered sites) and mask (19,) bool."""
    P = positions(ch_names)
    V = positions(VIRTUAL)
    # geodesic distance on the head (cm)
    d = np.arccos(np.clip(V @ P.T, -1, 1)) * HEAD_RADIUS_CM
    W = np.exp(-0.5 * (d / sigma_cm) ** 2)
    W[d > max_dist_cm] = 0.
    mask = W.sum(1) > 0
    W[mask] /= W[mask].sum(1, keepdims=True)
    return W.astype(np.float32), mask


def pair_mask(mask):
    """Upper-triangle pair mask (n_pairs,) for 19 virtual sites: both sites covered."""
    iu = np.triu_indices(len(mask), 1)
    return mask[iu[0]] & mask[iu[1]]
