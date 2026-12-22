"""Training hooks of the paper's runs ([paper runs] in the trainers): resume state, selection of the best
checkpoint during training (SumField/ObjField), final weights, live history.

The trainers make two calls:

  start(save_dir, model, optimizer, scheduler, device) -> (first_epoch, best, history)
      If save_dir/full_state.pth exists, the run continues from it: model, optimizer and LR-scheduler
      state, the random-number states, the script's best-so-far values, the selection state and the
      history. A state written by another command line or another version of the script is refused.
      best_*.pth files that the interrupted job wrote after the saved epoch are moved to save_dir/orphans/,
      so the best files always belong to the trajectory that continues. Without a state: (1, None, []).

  end_epoch(save_dir, epoch, num_epochs, model, optimizer, scheduler, history, best, extra=None, evaluate=None)
      evaluate (SumField/ObjField): every R4_EVAL_EVERY epochs and at the last epoch, evaluate(model)
                     returns the placement quality on the validation maps ({'value': ..., ...}); if the
                     value is higher than every earlier one, the weights replace best_select_model.pth
                     (ties keep the earlier epoch). The random-number states are restored afterwards, so
                     evaluating does not change the training.
      Every epoch:   history_live.json (the script's history row, plus `extra`, e.g. TwinField's radio
                     validation, which the original script prints but does not keep, plus the evaluation).
      Last epoch:    weights/epoch_NNN.pth, the final weights (R4_SAVE_LAST=0: not written).
      Every R4_FULL_EVERY epochs and at the last epoch: full_state.pth (written to a temporary file, then
                     renamed, so an interrupted write never leaves a broken state). The job deletes it when
                     the run has completed.
      R4_SNAP_EVERY=k (default 0, off): also weights/epoch_NNN.pth every k epochs (tests).

Model, data, loss, optimizer, schedule and the scripts' own validation are unchanged.
TF32 is switched off here (the paper's jobs also set NVIDIA_TF32_OVERRIDE=0), so that training runs in FP32
on every GPU generation.
R4_TEST_STOP_AFTER=k (tests only) ends the process after epoch k, as a time limit would.
"""
import gc
import hashlib
import json
import os
import random
import shutil
import socket
import sys
import time

import numpy as np
import torch

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

SNAP_EVERY = int(os.environ.get('R4_SNAP_EVERY', '0'))
SAVE_LAST = os.environ.get('R4_SAVE_LAST', '1') != '0'
FULL_EVERY = int(os.environ.get('R4_FULL_EVERY', '10'))
EVAL_EVERY = int(os.environ.get('R4_EVAL_EVERY', '10'))
STATE = 'full_state.pth'
SELECTED = 'best_select_model.pth'
ARGV = [os.path.basename(sys.argv[0])] + sys.argv[1:]


def _sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


SCRIPT_SHA256 = _sha256(sys.argv[0]) if os.path.isfile(sys.argv[0]) else None
_live = []
_select = {}                     # best evaluation so far: {'epoch', 'value', ...} (empty before the first)


def _save_torch(obj, path):
    tmp = path + '.tmp'
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _save_json(obj, path):
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(obj, f, indent=1, default=float)
    os.replace(tmp, path)


def _rng_state():
    state = dict(torch=torch.get_rng_state(), numpy=np.random.get_state(), python=random.getstate())
    if torch.cuda.is_available():
        state['cuda'] = torch.cuda.get_rng_state_all()
    return state


def _set_rng_state(state):
    torch.set_rng_state(state['torch'].cpu())
    np.random.set_state(state['numpy'])
    random.setstate(state['python'])
    if 'cuda' in state and torch.cuda.is_available():
        cuda = [s.cpu() for s in state['cuda']]
        torch.cuda.set_rng_state_all(cuda[:torch.cuda.device_count()])


def _environment():
    env = dict(time=time.strftime('%Y-%m-%d %H:%M:%S %Z'), host=socket.gethostname(),
               slurm_job=os.environ.get('SLURM_JOB_ID'), slurm_array_job=os.environ.get('SLURM_ARRAY_JOB_ID'),
               slurm_array_task=os.environ.get('SLURM_ARRAY_TASK_ID'), argv=ARGV, script_sha256=SCRIPT_SHA256,
               torch=torch.__version__, numpy=np.__version__, python=sys.version.split()[0],
               NVIDIA_TF32_OVERRIDE=os.environ.get('NVIDIA_TF32_OVERRIDE'),
               cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
               matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
               snapshot_every=SNAP_EVERY, save_last=SAVE_LAST, full_state_every=FULL_EVERY, eval_every=EVAL_EVERY)
    if torch.cuda.is_available():
        env.update(gpu=torch.cuda.get_device_name(0), capability=list(torch.cuda.get_device_capability(0)),
                   cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version())
    return env


def _move_orphans(save_dir, epoch):
    """best_*.pth written after `epoch` by the interrupted job go to orphans/ (kept, not used)."""
    for name in sorted(os.listdir(save_dir)):
        if not (name.startswith('best_') and name.endswith('.pth')):
            continue
        path = os.path.join(save_dir, name)
        try:
            saved = torch.load(path, map_location='cpu', weights_only=False).get('epoch')
        except Exception:                                          # unreadable: half-written by the killed job
            saved = None
        if saved is None or int(saved) > epoch:
            os.makedirs(os.path.join(save_dir, 'orphans'), exist_ok=True)
            target = os.path.join(save_dir, 'orphans', '%s.after_epoch%03d_%s' % (
                name, epoch, os.environ.get('SLURM_JOB_ID', 'local')))
            shutil.move(path, target)
            print('[paper runs] %s (epoch %s) is newer than the saved state; moved to %s'
                  % (name, saved, target), flush=True)


def start(save_dir, model, optimizer, scheduler, device=None):
    """Returns (first_epoch, best, history); see the module docstring."""
    global _live, _select
    os.makedirs(save_dir, exist_ok=True)
    _save_json(_environment(), os.path.join(save_dir, 'environment_%s.json' % os.environ.get('SLURM_JOB_ID', 'local')))
    path = os.path.join(save_dir, STATE)
    if not os.path.isfile(path):
        _live, _select = [], {}
        print('[paper runs] fresh start in %s; resume state every %d epochs' % (save_dir, FULL_EVERY), flush=True)
        return 1, None, []
    state = torch.load(path, map_location='cpu', weights_only=False)
    if state['argv'] != ARGV:
        raise SystemExit('[paper runs] ERROR: %s was written by another command line:\n  saved: %s\n  now:   %s'
                         % (path, ' '.join(state['argv']), ' '.join(ARGV)))
    if state['script_sha256'] != SCRIPT_SHA256:
        raise SystemExit('[paper runs] ERROR: %s was written by another version of %s' % (path, ARGV[0]))
    model.load_state_dict(state['model_state_dict'])
    optimizer.load_state_dict(state['optimizer_state_dict'])
    scheduler.load_state_dict(state['scheduler_state_dict'])
    _move_orphans(save_dir, state['epoch'])
    _set_rng_state(state['rng'])
    _live, _select = list(state['live']), dict(state['select'])
    epoch, best, history = state['epoch'], state['best'], list(state['history'])
    print('[paper runs] resumed in %s after epoch %d of %d (lr now %.4e)'
          % (save_dir, epoch, state['num_epochs'], optimizer.param_groups[0]['lr']), flush=True)
    del state                                   # free the CPU copy before the loader workers start
    gc.collect()
    return epoch + 1, best, history


def _evaluate(save_dir, epoch, model, evaluate):
    """Runs evaluate(model) with the random states restored afterwards; keeps the best weights."""
    global _select
    rng = _rng_state()
    result = dict(evaluate(model))
    _set_rng_state(rng)
    value = float(result['value'])
    improved = np.isfinite(value) and (not _select or value > _select['value'])
    if improved:
        _save_torch({'epoch': epoch, 'model_state_dict': model.state_dict(), 'select_value': value,
                     'select': {k: v for k, v in result.items() if not isinstance(v, np.ndarray)}},
                    os.path.join(save_dir, SELECTED))
        _select = dict(epoch=epoch, value=value)
        _save_json(dict(_select, result=result), os.path.join(save_dir, 'best_select.json'))
    if improved:
        note = '  * new best'
    elif _select:
        note = '  (best %.4f%% at epoch %d)' % (_select['value'], _select['epoch'])
    else:
        note = '  (no valid value yet)'
    print('[paper runs] epoch %d: validation placement quality %.4f%% (%s)%s'
          % (epoch, value, ', '.join('%s %s' % (k, v) for k, v in result.items() if k != 'value'), note), flush=True)
    return dict({'select_' + k: v for k, v in result.items()}, select_best_epoch=_select.get('epoch'),
                select_best_value=_select.get('value'))


def end_epoch(save_dir, epoch, num_epochs, model, optimizer, scheduler, history, best, extra=None, evaluate=None):
    """Evaluation, live history, final weights and resume state; see the module docstring."""
    last = epoch == num_epochs
    record = dict(history[-1]) if history else {}
    if extra:
        record.update(extra)
    if evaluate is not None and EVAL_EVERY > 0 and (epoch % EVAL_EVERY == 0 or last):
        record.update(_evaluate(save_dir, epoch, model, evaluate))
    record.update(epoch=epoch, num_epochs=num_epochs, lr_after=optimizer.param_groups[0]['lr'],
                  wall_time=time.time(), slurm_job=os.environ.get('SLURM_JOB_ID'))
    _live.append(record)
    _save_json(_live, os.path.join(save_dir, 'history_live.json'))
    if (SNAP_EVERY > 0 and epoch % SNAP_EVERY == 0) or (SAVE_LAST and last):
        folder = os.path.join(save_dir, 'weights')
        os.makedirs(folder, exist_ok=True)
        _save_torch({'epoch': epoch, 'model_state_dict': model.state_dict()},
                    os.path.join(folder, 'epoch_%03d.pth' % epoch))
    if FULL_EVERY > 0 and (epoch % FULL_EVERY == 0 or last):
        _save_torch(dict(epoch=epoch, num_epochs=num_epochs, argv=ARGV, script_sha256=SCRIPT_SHA256,
                         model_state_dict=model.state_dict(), optimizer_state_dict=optimizer.state_dict(),
                         scheduler_state_dict=scheduler.state_dict(), rng=_rng_state(), best=best,
                         select=_select, history=history, live=_live, saved=time.strftime('%Y-%m-%d %H:%M:%S')),
                    os.path.join(save_dir, STATE))
    if os.environ.get('R4_TEST_STOP_AFTER') and epoch == int(os.environ['R4_TEST_STOP_AFTER']):
        print('[paper runs] test stop after epoch %d' % epoch, flush=True)
        os._exit(99)
