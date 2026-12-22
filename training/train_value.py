#!/usr/bin/env python3
"""Value networks of ValueField (Section 6.5 of the paper): DC-Net with the city map as input and a sigmoid output,
trained on V/J* with the weighted Huber loss; the checkpoint with the highest mean V(a1)/J* on the 6,000 validation
maps is kept (best_select.pt). One network per objective (SNR-Cov, SINR-Cov, SINR-Sum, SINR-Cap) and the
four-output network 'all'.

  python -m training.train_value --prepare --data_root RadioMapSeerDeployment2Tx --buildings_dir buildings --run runs/value
  python -m training.train_value --worker SINR-Sum --run runs/value            (400 epochs, the paper's setting)

--prepare writes the cache (about 21 GB) once; the workers of the five networks share it. A worker resumes from
networks/<name>/last.pt if the run was interrupted.
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.release import Release  # noqa: E402
from data.dataset_value import prepare_cache  # noqa: E402
from training.value_learning import EPOCHS, NETWORKS, train  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument('--prepare', action='store_true')
    action.add_argument('--worker', choices=list(NETWORKS))
    p.add_argument('--run', required=True, help='run folder (cache, ids.json, networks/)')
    p.add_argument('--data_root', help='release root (for --prepare)')
    p.add_argument('--buildings_dir', help='city maps (for --prepare)')
    p.add_argument('--epochs', type=int, default=EPOCHS)
    p.add_argument('--device', default='cuda')
    p.add_argument('--workers', type=int, default=3)
    a = p.parse_args()
    if a.prepare:
        if not (a.data_root and a.buildings_dir):
            p.error('--prepare needs --data_root and --buildings_dir')
        ids, zeros = prepare_cache(Release(a.data_root, a.buildings_dir), a.run)
        print('cache written: %d training and %d validation maps (%d objective rows with J* = 0)'
              % (len(ids['train']), len(ids['val']), zeros))
        return 0
    print('Network', a.worker, '->', train(Path(a.run).resolve(), a.worker, device=a.device, epochs=a.epochs,
                                           workers=a.workers), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
