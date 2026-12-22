"""The timing protocol of the paper (Section 8 and Appendix "Timing"), shared by all timed methods.

A request receives the decoded and normalized city map (256 x 256, float32 in [0, 1]) in CPU memory; Fixed-1Tx
requests also receive the Tx1 site and its full FP32 radio map. It ends when the coordinates are on the CPU. Every
SAIPP-Net call the method needs to produce its answer is inside the request; calls used only to assess placement
quality are not. Models are loaded and resident before timing.

Per configuration (method, objective, budget) and map: one untimed warm-up request, then REPS timed requests. The
timed requests of all configurations and maps run in a random order (seed SEED). Before every request, outside the
timer: garbage collection, the CUDA cache emptied, the GPU idle. The timer is GPU-synchronized at both ends. Per
configuration: the median over the repetitions of each map, then the mean of the three map medians.

The maps, the repetitions, the seed, the precision settings and the runner are those of the paper's timing run.
"""
import gc
import hashlib
import json
import os
import random
import socket
import sys
import time

import numpy as np

MAPS = (34584, 5808, 9569)          # test maps whose numbers of feasible sites match the test-set mean and median
REPS = 3                            # timed requests per configuration and map, after one untimed warm-up
SEED = 20261218                     # order of the timed requests
OFF, CS = 53, 150
CROP = slice(OFF, OFF + CS)


class Stop(Exception):
    """A failed check; printed as one error line."""


def require(ok, msg):
    if not ok:
        raise Stop(msg)


def log(*a):
    print(*a, flush=True)


def save_json(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + '.part'
    with open(tmp, 'w') as f:
        json.dump(obj, f, indent=1, default=lambda x: x.tolist() if hasattr(x, 'tolist') else str(x))
    os.replace(tmp, path)


def environment(torch):
    env = dict(host=socket.gethostname(), time=time.strftime('%Y-%m-%d %H:%M:%S'),
               slurm_job=os.environ.get('SLURM_JOB_ID'), torch=torch.__version__, numpy=np.__version__,
               python=sys.version.split()[0], NVIDIA_TF32_OVERRIDE=os.environ.get('NVIDIA_TF32_OVERRIDE'),
               matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32, cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
               cudnn_benchmark=torch.backends.cudnn.benchmark, cudnn_deterministic=torch.backends.cudnn.deterministic,
               threads=torch.get_num_threads(), interop_threads=torch.get_num_interop_threads())
    if torch.cuda.is_available():
        env.update(gpu=torch.cuda.get_device_name(0), cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version())
    return env


def fp32(torch):
    """FP32 as in the evaluations (no TF32); cuDNN with PyTorch's defaults."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = False
    torch.use_deterministic_algorithms(False)


def threads(torch, n=4):
    """four CPU threads, as in the paper's timing jobs (four allocated cores)"""
    if torch.get_num_threads() != n:
        torch.set_num_threads(n)
    try:
        if torch.get_num_interop_threads() != n:
            torch.set_num_interop_threads(n)
    except RuntimeError:                                            # only settable before the first parallel work
        pass


def sync(torch):
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def fresh(torch):
    """before every request, outside the timer: garbage collection, the CUDA cache emptied, the GPU idle"""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    sync(torch)


# ---------------------------------------------------------------------------------------------------- inputs

def read_building(path):
    """the decoded and normalized city map (256 x 256, float32 in [0, 1]), as the evaluations read it"""
    from PIL import Image
    with Image.open(path) as im:
        a = np.asarray(im.convert('L'), dtype=np.float32) / 255.0
    require(a.shape == (256, 256), 'unexpected size of %s' % path)
    return a


def read_u8(path):
    from PIL import Image
    with Image.open(path) as im:
        return np.asarray(im.convert('L'))


def hash_array(a):
    """SHA-256 of an array's bytes (with dtype and shape), to show that all methods start from the same inputs"""
    a = np.ascontiguousarray(a)
    return hashlib.sha256(('%s|%s|' % (a.dtype, a.shape)).encode() + a.tobytes()).hexdigest()


def encode_pl(field):
    """the 8-bit encoding of the stored Tx1 radio maps (clip(255 f) as uint8), in memory, as the model input"""
    return np.clip(field * 255., 0, 255).astype(np.uint8).astype(np.float32) / 255.


# ---------------------------------------------------------------------------------------------------- runner

def run_timed(cases, request, torch, reps=REPS, seed=SEED, tag='', before=None):
    """cases: list of dicts with a unique 'key'. request(case) returns a dict with 'placement' (JSON-able) and
    optional 'info' and 'seconds'. One untimed warm-up per case in the listed order, then `reps` timed requests per
    case in a seeded random order over all cases. Before each request, outside the timer: fresh() and before(case)
    (e.g. clearing a call recorder). The timer is GPU-synchronized at both ends."""
    rec = {}
    t_all = time.time()
    for c in cases:
        fresh(torch)
        if before is not None:
            before(c)
        out = request(c)
        sync(torch)
        rec[c['key']] = dict(case=c, warmup=out['placement'], warmup_info=out.get('info'), times=[],
                             outer_times=[], placements=[], infos=[])
    log('%s: %d warm-up requests, %.0f s' % (tag, len(cases), time.time() - t_all))
    order = [(c['key'], r) for c in cases for r in range(reps)]
    random.Random(seed).shuffle(order)
    by_key = {c['key']: c for c in cases}
    for n, (key, _r) in enumerate(order, 1):
        fresh(torch)
        if before is not None:
            before(by_key[key])
        t0 = time.perf_counter()
        out = request(by_key[key])
        sync(torch)
        dt = time.perf_counter() - t0
        # a request that times itself (the grid search starts its timer before choosing the candidate sites)
        # reports 'seconds'; the outer time is kept as well
        rec[key]['outer_times'].append(dt)
        rec[key]['times'].append(float(out['seconds']) if out.get('seconds') is not None else dt)
        rec[key]['placements'].append(out['placement'])
        rec[key]['infos'].append(out.get('info'))
        if n % max(1, len(order) // 10) == 0:
            log('%s: %d/%d timed requests, %.0f s' % (tag, n, len(order), time.time() - t_all))
    for r in rec.values():
        r['same_as_warmup'] = all(p == r['warmup'] for p in r['placements'])
        r['median_s'] = float(np.median(r['times'])) if r['times'] else None
    return rec
