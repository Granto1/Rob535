#!/usr/bin/env python3
"""Evaluate EFH on the FAOD repackaging of PKU-DAVIS-SOD, without conversion.
Run from the EFH repository in its installed conda environment.
"""
import argparse
import os
import pprint
from collections import Counter
from pathlib import Path

import cv2
import h5py
import hdf5plugin  # register HDF5 compression filters
import numpy as np
import torch
from yolox.data import PKUSODDetection
from yolox.data.datasets.pkusod import DTYPE
from detection.utils.config import Config
import configs.yolox_exp.RsHN_PKUSOD as exp_module

CONDITIONS = ('normal', 'motion_blur', 'low_light')
CHECKPOINT = ('YOLOX_outputs/RsHN_PKUSOD/RsHNet/resnet34t/'
              'TS8_RSR_CDFNFPN_hwMosaic_kk975/best_ckpt.pth')


def event_offsets(dataset, starts, ends, block_size=1_000_000):
    """Lower-bound indices of requested timestamps, with bounded RAM.

    Mirror FAOD's cumulative-max correction for nonmonotonic raw times.
    Scan once per sequence, not once per frame.
    """
    n = len(starts)
    queries, inverse = np.unique(np.r_[starts, ends], return_inverse=True)
    result = np.full(len(queries), len(dataset), dtype=np.int64)
    k, previous = 0, 0
    for base in range(0, len(dataset), block_size):
        t = np.asarray(dataset[base:base + block_size], dtype=np.int64)
        if not len(t):
            continue
        t[0] = max(t[0], previous)
        np.maximum.accumulate(t, out=t)
        previous = int(t[-1])
        j = int(np.searchsorted(queries, previous, side='right'))
        if j > k:
            result[k:j] = base + np.searchsorted(t, queries[k:j], side='left')
            k = j
        if k == len(queries):
            break
    offsets = result[inverse]
    return offsets[:n], offsets[n:]


class PKUSODH5Detection(PKUSODDetection):
    # Set by the CLI before the experiment creates its dataset.
    limit_per_condition = 0
    image_order = 'bgr'

    def __init__(self, *args, **kwargs):
        self._h5 = None
        self._active_path = None
        self._sequences = {}
        super().__init__(*args, **kwargs)
        if self.enable_mosaic or self.random_us or not self.use_event:
            raise ValueError('This adapter is for fixed-window EFH evaluation only.')

    def load_annotations(self):
        root = Path(self.root) / self.split
        samples = []
        totals = Counter()
        empty = Counter()
        ids = Counter()
        for condition in CONDITIONS:
            paths = sorted((root / condition).glob('*.aedat4.h5'))
            if not paths:
                raise FileNotFoundError(root / condition)
            for path in paths:
                key = str(path)
                label_path = path.with_name(path.name.replace('.aedat4.h5', '_bbox.npy'))
                with h5py.File(path, 'r') as f:
                    ts = np.asarray(f['frames/timestamp'][:], dtype=np.int64)
                    if f['frames/image'].shape != (len(ts), 260, 346, 3):
                        raise ValueError('Unexpected frame shape: ' + key)
                if len(ts) < 2 or np.any(np.diff(ts) <= 0):
                    raise ValueError('Invalid frame timestamps: ' + key)
                labels = np.load(label_path, allow_pickle=False)
                if not set(('t', 'x', 'y', 'w', 'h', 'class_id')).issubset(labels.dtype.names or ()):
                    raise ValueError('Unexpected labels: ' + str(label_path))
                labels = labels[np.argsort(labels['t'], kind='stable')]
                if np.any(~np.isin(labels['t'], ts)):
                    raise ValueError('Annotation timestamps do not match frames: ' + key)
                if np.any(~np.isin(labels['class_id'], [0, 1, 2])):
                    raise ValueError('Unexpected class IDs: ' + key + ' ' + str(np.unique(labels['class_id'])))
                ids.update(map(int, labels['class_id']))
                l = np.searchsorted(labels['t'], ts, side='left')
                r = np.searchsorted(labels['t'], ts, side='right')
                empty[condition] += int(np.count_nonzero(l == r))
                self._sequences[key] = (ts, labels, l, r)
                for i in range(len(ts)-1):
                    if self.limit_per_condition and totals[condition] >= self.limit_per_condition:
                        break
                    samples.append(dict(path=key, frame=i, condition=condition,
                                        image_ts_0=int(ts[i]), image_ts_1=int(ts[i+1])))
                    totals[condition] += 1
                if self.limit_per_condition and totals[condition] >= self.limit_per_condition:
                    break
        print('Frame pairs:', dict(totals), flush=True)
        print('Empty-label frames in inspected recordings:', dict(empty), flush=True)
        print('Raw class counts in inspected recordings:', dict(ids), flush=True)
        return [s['path'] for s in samples], samples

    def close(self):
        if self._h5 is not None:
            self._h5.close()
        self._h5 = None
        self._active_path = None
        self._left = self._right = None

    def _open(self, key):
        if self._active_path != key:
            self.close()
            print('Opening', Path(key).name, flush=True)
            self._h5 = h5py.File(key, 'r')
            self._active_path = key
        return self._h5

    def read_img(self, index):
        sample = self.annotations[index]
        image = self._open(sample['path'])['frames/image'][sample['frame']]
        if self.image_order == 'rgb':
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        return image

    def read_img_ncache(self, index):
        return self.read_img(index)

    def get_s_type(self, index):
        return self.annotations[index]['condition']

    def _label_rows(self, index, num_us):
        sample = self.annotations[index]
        ts, labels, left, right = self._sequences[sample['path']]
        i = sample['frame'] + int(num_us > 0)
        return labels[left[i]:right[i]], int(ts[i])

    def pull_target(self, index, num_us=-1):
        rows, _ = self._label_rows(index, num_us)
        # Keep native xywh geometry and convert to the EFH evaluator's xyxy/class.
        # Match its JSON parser's integer-corner conversion.
        boxes = np.column_stack((rows['x'], rows['y'], rows['x'] + rows['w'],
                                 rows['y'] + rows['h'], rows['class_id'])).astype(np.float32)
        boxes[:, :4] = np.trunc(boxes[:, :4])
        return boxes

    def load_anno(self, index):
        rows, t = self._label_rows(index, self.num_us)
        boxes = self.pull_target(index, self.num_us)
        out = np.zeros(len(rows), dtype=DTYPE)
        out['t'] = t
        out['x'], out['y'] = boxes[:, 0], boxes[:, 1]
        out['w'], out['h'] = boxes[:, 2]-boxes[:, 0], boxes[:, 3]-boxes[:, 1]
        out['class_id'] = rows['class_id']
        out['class_confidence'] = 0.99
        out['track_id'] = np.arange(len(rows))
        return out

    def pull_events(self, index):
        sample = self.annotations[index]
        key, i = sample['path'], sample['frame']
        f = self._open(key)
        if self._left is None:
            ts = self._sequences[key][0]
            ends = np.minimum(ts[1:], ts[:-1] + self.num_us)
            self._left, self._right = event_offsets(f['events/t'], ts[:-1], ends)
        lo, hi = int(self._left[i]), int(self._right[i])
        t = np.asarray(f['events/t'][lo:hi], dtype=np.int64)
        if len(t):
            np.maximum.accumulate(t, out=t)
        x = np.asarray(f['events/x'][lo:hi], dtype=np.int64)
        y = np.asarray(f['events/y'][lo:hi], dtype=np.int64)
        p = np.asarray(f['events/p'][lo:hi], dtype=np.int64)
        if np.any(~np.isin(p, [-1, 0, 1])):
            raise ValueError('Unexpected event polarity: ' + key)
        # FAOD's raw HDF5 uses -1/+1; EFH indexes channels with 0/1.
        p = (p > 0).astype(np.int64)
        t0 = sample['image_ts_0']
        t1 = min(sample['image_ts_1'], t0 + self.num_us)
        keep = ((x >= 0) & (x < self.rez_w) & (y >= 0) & (y < self.height)
                & (t >= t0) & (t < t1))
        raw = dict(t=t[keep], x=x[keep], y=y[keep], p=p[keep],
                   ts_start=t0, ts_end=t0 + self.num_us)
        encoded = self.event_encoder({'events': raw})['events']
        return np.clip(encoded, 0, self.count_cutoff)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', default=os.environ.get('PKU_ROOT'))
    parser.add_argument('--limit-per-condition', type=int, default=0,
                        help='0 = all pairs; positive value = smoke-test subset')
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--steps', type=int, nargs='+', default=[0, 8], choices=[0, 8])
    parser.add_argument('--smoke-only', action='store_true',
                        help='Run real-data forward passes, without computing mAP')
    parser.add_argument('--image-order', choices=['bgr', 'rgb'], default='bgr',
                        help='Channel order of frames stored in HDF5; not yet independently verified')
    args = parser.parse_args()
    if not args.root or not Path(args.root, 'test').is_dir():
        parser.error('Set PKU_ROOT or pass --root to the directory containing test/.')
    if args.batch_size < 1 or args.limit_per_condition < 0:
        parser.error('Invalid batch size or sample limit')
    PKUSODH5Detection.limit_per_condition = args.limit_per_condition
    PKUSODH5Detection.image_order = args.image_order
    # Replace only the experiment's dataset reference, in this Python process.
    exp_module.PKUSODDetection = PKUSODH5Detection
    cfg = Config.fromfile('./configs/PKUSOD/cfg_RsHN.py')
    cfg.data_root = str(Path(args.root).resolve())
    exp = exp_module.RsHN_Exp(cfg)
    exp.data_num_workers = 0  # one open HDF5 recording at a time, no forked handles
    net = exp.get_model()
    net.load_state_dict(torch.load(CHECKPOINT, map_location='cpu')['model'], strict=True)
    net.cuda().eval()
    print('EFH ready:', cfg.ts, 'steps;', cfg.evt_dt, 'us per step', flush=True)
    print('Subset limit:', args.limit_per_condition, '(0 = full test split)', flush=True)
    results = {}
    for step in args.steps:
        print('\n===== Evaluating step', step, '=====', flush=True)
        evaluator = exp.get_evaluator(batch_size=args.batch_size, is_distributed=False,
                                      split='test', ts=step)
        dataset = evaluator.dataloader.dataset
        try:
            example = dataset[0]
            e = np.asarray(example['event'])
            print('First sample:', dataset.annotations[0], flush=True)
            print('Image:', np.shape(example['image']), 'Events:', e.shape,
                  'Nonzero pixels per polarity:', np.count_nonzero(e[0]), np.count_nonzero(e[1]),
                  'seq_length:', example['seq_length'], flush=True)
            assert e.shape == (2, 256, 352, cfg.ts), e.shape
            assert int(example['seq_length']) == step
            if args.smoke_only:
                # First sample of each condition: exercise both modalities on real data.
                seen = set()
                for i, sample in enumerate(dataset.annotations):
                    condition = sample['condition']
                    if condition in seen:
                        continue
                    seen.add(condition)
                    item = dataset[i]
                    inputs = dict(image=torch.as_tensor(item['image'], device='cuda').float().unsqueeze(0),
                                  event=torch.as_tensor(item['event'], device='cuda').float().unsqueeze(0),
                                  seq_length=torch.tensor([int(item['seq_length'])], device='cuda'))
                    with torch.no_grad():
                        out = net(inputs)
                    print(condition, 'output:', tuple(out.shape),
                          'finite:', bool(torch.isfinite(out).all()), flush=True)
                    if not torch.isfinite(out).all():
                        raise RuntimeError('Non-finite output: ' + condition)
                continue
            with torch.no_grad():
                res = evaluator.evaluate(net, False, False, return_outputs=True)
            results[step] = res[0][3]
            pprint.pprint(results[step])
        finally:
            dataset.close()
    if args.smoke_only:
        print('Real-data smoke test completed.')
    else:
        print('\n===== FINAL METRICS =====')
        pprint.pprint(results)


if __name__ == '__main__':
    main()
