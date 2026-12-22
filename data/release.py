"""
Access to the RadioMapSeer-Deployment 2Tx release on IEEE DataPort (https://doi.org/10.21227/wjwa-th03).

Unpack the three archives into one folder (the release root) and the city maps (buildings.zip of the same
page) into another:

    <root>/maps.csv  objectives.csv
    <root>/Joint2Tx/reference_pairs.csv     <objective>/<id>_tx1_PL.png  _tx2_PL.png  _combined_PL.png  _sinr.png | _capacity.png
    <root>/Fixed1Tx/landscapes.csv  Tx1/<id>_tx1_PL.png  <objective>/<id>_scoremap.png  _tx2_PL.png
    <root>/ValueMaps/rows.csv  maps/<id>.npz  anchor_fields/<objective>/<id>_anchor_PL.png
    <buildings>/<id>.png

The code refers to the objectives by the names of the search that generated the data (objectives.csv,
column generator_metric); the folders carry the names of the paper. Both are accepted on the command line.
Splits, reference sites and score-map ranges are read from the tables; they are the values the paper's runs
used (the split is the 80/10/10 split with seed 42 over the map ids 0-59,999).
"""
import csv
import os

import numpy as np

# (paper name = folder, generator metric name), in the order of the paper
JOINT = (('SNR-Cov', 'constr_cov_gc0.2'), ('SINR-Cov', 'sinr_cov_N-84.0_G0.0'),
         ('SINR-Sum', 'sinr_sum_N-84.0'), ('SINR-Cap', 'cap_sinr_N-84.0'))
FIXED = (('SNR-Cov', 'constr_cov_gc-84.0'), ('SINR-Cov0', 'sinr_cov_N-84.0_G0.0'),
         ('SINR-Cov5', 'sinr_cov_N-84.0_G5.0'), ('SINR-Cov10', 'sinr_cov_N-84.0_G10.0'),
         ('SINR-Sum', 'sinr_sum_N-84.0'), ('SNR-Cap', 'cap_constr_N-84.0'), ('SINR-Cap', 'cap_sinr_N-84.0'))
# the -88 dBm SNR-Cov partner data: value-map row 0 in the form of the Fixed-1Tx data
PARTNER_METRIC = 'constr_cov_gc-88.0'
VALUE_ROWS = tuple(name for name, _ in JOINT)          # row k of a value map belongs to objective JOINT[k]

JOINT_BY_METRIC = {m: n for n, m in JOINT}
FIXED_BY_METRIC = {m: n for n, m in FIXED}
N_MAPS = 60000
SPLIT_SEED = 42
SPLIT_NAMES = {'train': 'train', 'val': 'val', 'test': 'test'}


def joint_metric(name):
    """Generator metric name of a Joint-2Tx objective given by either name."""
    for paper, metric in JOINT:
        if name in (paper, metric):
            return metric
    raise ValueError('unknown Joint-2Tx objective %r; one of %s' % (name, [p for p, _ in JOINT]))


def fixed_metric(name):
    """Generator metric name of a Fixed-1Tx objective (or the -88 dBm partner) given by either name."""
    if name in (PARTNER_METRIC, 'SNR-Cov-88'):
        return PARTNER_METRIC
    for paper, metric in FIXED:
        if name in (paper, metric):
            return metric
    raise ValueError('unknown Fixed-1Tx objective %r; one of %s or SNR-Cov-88' % (name, [p for p, _ in FIXED]))


def _read_csv(path):
    with open(path, newline='') as f:
        return list(csv.DictReader(f))


class Release:
    """The release root and the city maps, with the tables loaded on first use."""

    def __init__(self, root, buildings_dir):
        self.root = os.path.abspath(root)
        self.buildings_dir = os.path.abspath(buildings_dir)
        for p in (os.path.join(self.root, 'maps.csv'), self.buildings_dir):
            if not os.path.exists(p):
                raise FileNotFoundError('not found: %s (see data/release.py for the expected layout)' % p)
        self._maps = None
        self._pairs = None
        self._landscapes = None
        self._rows = None
        self._vcache = {}

    # ------------------------------------------------------------------ files
    def building_path(self, city):
        return os.path.join(self.buildings_dir, '%s.png' % city)

    def joint_dir(self, metric):
        return os.path.join(self.root, 'Joint2Tx', JOINT_BY_METRIC[metric])

    def fixed_tx1_path(self, city):
        return os.path.join(self.root, 'Fixed1Tx', 'Tx1', '%s_tx1_PL.png' % city)

    def fixed_dir(self, metric):
        return os.path.join(self.root, 'Fixed1Tx', FIXED_BY_METRIC[metric])

    def value_map_path(self, city):
        return os.path.join(self.root, 'ValueMaps', 'maps', '%s.npz' % city)

    def anchor_field_path(self, city, row):
        """Field of the anchor of value-map row `row` (0-3 or the objective's paper name)."""
        name = VALUE_ROWS[row] if isinstance(row, int) else row
        return os.path.join(self.root, 'ValueMaps', 'anchor_fields', name, '%s_anchor_PL.png' % city)

    # ------------------------------------------------------------------ maps and split
    def maps(self):
        if self._maps is None:
            self._maps = {r['map_id']: r for r in _read_csv(os.path.join(self.root, 'maps.csv'))}
        return self._maps

    def split_ids(self, ordering='sorted', max_building_id=N_MAPS - 1):
        """Training, validation and test ids (strings) in the order of the paper's code.

        The split is the seed-42 permutation of the ids 0..max_building_id, cut 80/10/10. Joint-2Tx code sorts
        each part (as strings); Fixed-1Tx code keeps the permutation order ('shuffled'), so that "the first
        1,000 validation maps" are the same maps as in the paper's runs. The result is checked against the
        split column of maps.csv.
        """
        if ordering not in ('sorted', 'shuffled'):
            raise ValueError("ordering must be 'sorted' or 'shuffled'")
        maps = self.maps()
        ids = [str(i) for i in range(max_building_id + 1) if str(i) in maps]
        rng = np.random.RandomState(SPLIT_SEED)
        rng.shuffle(ids)
        n = len(ids)
        n_train, n_val = int(n * 0.8), int(n * 0.1)
        parts = [ids[:n_train], ids[n_train:n_train + n_val], ids[n_train + n_val:]]
        if max_building_id == N_MAPS - 1:
            for name, part in zip(('train', 'val', 'test'), parts):
                bad = [c for c in part if maps[c]['split'] != name]
                if bad:
                    raise ValueError('maps.csv: %d %s maps have another split, e.g. %s' % (len(bad), name, bad[:3]))
        if ordering == 'sorted':
            parts = [sorted(p) for p in parts]
        return parts

    def n_sites(self, city):
        return int(self.maps()[str(city)]['n_sites'])

    # ------------------------------------------------------------------ Joint-2Tx
    def _pair_table(self):
        if self._pairs is None:
            self._pairs = {(r['map_id'], r['objective']): r
                           for r in _read_csv(os.path.join(self.root, 'Joint2Tx', 'reference_pairs.csv'))}
        return self._pairs

    def has_reference_pair(self, city, metric):
        return (str(city), JOINT_BY_METRIC[metric]) in self._pair_table()

    def reference_pair(self, city, metric):
        """Reference pair (y, x) of the two transmitters in the 256x256 image: rank 0 of the search."""
        r = self._pair_table()[(str(city), JOINT_BY_METRIC[metric])]
        tx1 = np.array([float(r['tx1_y']), float(r['tx1_x'])], dtype=np.float32)
        tx2 = np.array([float(r['tx2_y']), float(r['tx2_x'])], dtype=np.float32)
        return tx1, tx2

    def reference_row(self, city, metric):
        """The whole row of reference_pairs.csv (scores of the search and of the FP32 recomputation)."""
        return dict(self._pair_table()[(str(city), JOINT_BY_METRIC[metric])])

    # ------------------------------------------------------------------ Fixed-1Tx
    def _landscape_table(self):
        if self._landscapes is None:
            self._landscapes = {(r['map_id'], r['objective']): r
                                for r in _read_csv(os.path.join(self.root, 'Fixed1Tx', 'landscapes.csv'))}
        return self._landscapes

    def landscape_meta(self, city, metric):
        """Tx1 site, best Tx2 site and range of the stored score map (as the search's meta file)."""
        if metric == PARTNER_METRIC:
            return self.partner_meta(city)
        r = self._landscape_table()[(str(city), FIXED_BY_METRIC[metric])]
        return dict(tx1_y=int(r['tx1_y']), tx1_x=int(r['tx1_x']), best_tx2_y=int(r['best_tx2_y']),
                    best_tx2_x=int(r['best_tx2_x']), score_min=float(r['score_min']),
                    score_max=float(r['score_max']), best_score=float(r['score_max']),
                    constant=bool(int(r['constant'])))

    def landscape(self, city, metric):
        """Stored score map: uint16 array (256, 256) of codes; J = min + code / 65535 * (max - min)."""
        if metric == PARTNER_METRIC:
            return self.partner_landscape(city)
        from PIL import Image
        with Image.open(os.path.join(self.fixed_dir(metric), '%s_scoremap.png' % city)) as im:
            return np.array(im)

    def landscape_values(self, city, metric):
        """Objective of every Tx2 site (float64, 256x256) and its maximum, the reference value. Off the candidate
        sites the code is 0, which decodes to score_min; a constant landscape decodes to score_max everywhere."""
        meta = self.landscape_meta(city, metric)
        code = self.landscape(city, metric).astype(np.float64)
        return code / 65535.0 * (meta['score_max'] - meta['score_min']) + meta['score_min'], meta['score_max']

    # ------------------------------------------------------------------ value maps
    def value_map(self, city):
        """All arrays of maps/<id>.npz (the last few maps are kept in memory)."""
        key = str(city)
        if key not in self._vcache:
            if len(self._vcache) >= 4:
                self._vcache.pop(next(iter(self._vcache)))
            with np.load(self.value_map_path(key), allow_pickle=False) as z:
                self._vcache[key] = {k: z[k] for k in z.files}
        return self._vcache[key]

    def _row_table(self):
        if self._rows is None:
            self._rows = {(r['map_id'], r['objective']): r
                          for r in _read_csv(os.path.join(self.root, 'ValueMaps', 'rows.csv'))}
        return self._rows

    def partner_constant(self, city):
        """True if value-map row 0 of the map is constant (the partner data have no score map then)."""
        return bool(int(self._row_table()[(str(city), VALUE_ROWS[0])]['constant_row']))

    def partner_meta(self, city):
        """Value-map row 0 (SNR-Cov, -88 dBm) as Fixed-1Tx data: Tx1 is the anchor and the row its landscape.

        As the partner data of the paper: score_min/max are the row's range, the best Tx2 site is the first
        partner with the largest code in candidate order, and constant rows (no landscape) are flagged.
        """
        r = self._row_table()[(str(city), VALUE_ROWS[0])]
        constant = bool(int(r['constant_row']))
        v = self.value_map(city)
        a = int(r['anchor_index'])
        code = v['row'][0].astype(np.int64)
        if constant:
            best = int(v['P'][0, a])
        else:
            valid = np.arange(len(code)) != a
            best = int(np.flatnonzero(valid & (code == 65535))[0])
        by, bx = (int(t) for t in v['cand_yx'][best])
        return dict(tx1_y=int(r['anchor_y']), tx1_x=int(r['anchor_x']), best_tx2_y=by, best_tx2_x=bx,
                    score_min=float(r['row_min']), score_max=float(r['row_max']), best_score=float(r['row_max']),
                    constant=constant, anchor_index=a)

    def partner_landscape(self, city):
        v = self.value_map(city)
        grid = np.zeros((256, 256), np.uint16)
        cand = v['cand_yx'].astype(np.int64)
        grid[cand[:, 0], cand[:, 1]] = v['row'][0]
        a = int(v['row_anchor'][0])
        grid[cand[a, 0], cand[a, 1]] = 0
        return grid
