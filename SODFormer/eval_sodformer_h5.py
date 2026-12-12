#!/usr/bin/env python3
"""Synchronous SODFormer evaluation on FAOD's raw PKU-H5 release.
Run from the SODFormer repo root, after the smoke test succeeds.
Uses repository transforms, event rendering and PostProcess, COCO bbox AP.
"""
import argparse
import copy
import hashlib
import json
import time
from pathlib import Path

import h5py
import hdf5plugin  # register HDF5 filters
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from main import get_args_parser
from models import build_fusion
import models.backbone as backbone
from models.deformable_detr import PostProcess
from datasets.input import make_color_histo, make_transforms
from util.misc import NestedTensor

CONDITIONS = ('normal', 'motion_blur', 'low_light')
H, W = 260, 346
CATEGORIES = [{'id': i + 1, 'name': name} for i, name in
              enumerate(('car', 'person', 'two-wh'))]


def file_hash(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def json_save(path, obj):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(path)


def load_model(path):
    backbone.is_main_process = lambda: False
    # Only use this on the trusted checkpoint already inspected in the smoke test.
    ckpt = torch.load(str(path), map_location='cpu', weights_only=False)
    args = get_args_parser().parse_args([])
    args.__dict__.update(vars(ckpt['args']) if isinstance(ckpt['args'], argparse.Namespace)
                         else ckpt['args'])
    args.device = 'cuda'
    args.eval = True
    args.distributed = False
    args.batch_size = 1
    args.num_workers = 0
    for key in ('spatial_aps_model', 'spatial_dvs_model', 'temporal_aps_model', 'temporal_dvs_model'):
        setattr(args, key, '')
    args.no_frame = args.no_event = args.no_temporal = False
    if args.event_repre != 'image':
        raise ValueError('Expected an event-image checkpoint, got ' + str(args.event_repre))
    model = build_fusion(args)
    print('Checkpoint:', model.load_state_dict(ckpt['model'], strict=True))
    del ckpt
    model = model.cuda().eval()
    print('Parameters:', sum(p.numel() for p in model.parameters()))
    print('Reference frames:', args.n_frames, 'event representation:', args.event_repre)
    return model


def event_end_indices(ds, frame_ts, chunk=1_000_000):
    """Bounded-memory timestamp scan, equivalent to searchsorted after monotonic correction."""
    if len(frame_ts) > 1 and np.any(frame_ts[1:] < frame_ts[:-1]):
        raise ValueError('Frame timestamps are not sorted')
    ends = np.full(len(frame_ts), len(ds), dtype=np.int64)
    k = 0
    previous = 0
    for start in range(0, len(ds), chunk):
        t = np.asarray(ds[start:start + chunk], dtype=np.int64)
        if not len(t):
            break
        t[0] = max(previous, t[0])
        np.maximum.accumulate(t, out=t)
        previous = int(t[-1])
        stop = int(np.searchsorted(frame_ts, previous, side='right'))
        if stop > k:
            ends[k:stop] = start + np.searchsorted(t, frame_ts[k:stop], side='left')
            k = stop
        if k == len(frame_ts):
            break
    return ends


def label_path(h5_path):
    return h5_path.with_name(h5_path.name.replace('.aedat4.h5', '_bbox.npy'))


def labels_for_frames(path, timestamps):
    labels = np.load(label_path(path), allow_pickle=False)
    if not set(np.unique(labels['class_id']).tolist()).issubset({0, 1, 2}):
        raise ValueError(f'Unexpected raw class IDs: {path}')
    labels = labels[np.argsort(labels['t'], kind='stable')]
    t = labels['t'].astype(np.int64)
    left = np.searchsorted(t, timestamps, side='left')
    right = np.searchsorted(t, timestamps, side='right')
    return labels, left, right


def make_nested(t):
    t = t.unsqueeze(0).cuda()
    mask = torch.zeros((1, *t.shape[-2:]), dtype=torch.bool, device=t.device)
    return NestedTensor(t, mask)


@torch.no_grad()
def predict_sequence(model, path, video_id, n, frame_order, out_file):
    transform = make_transforms('test')
    post = PostProcess()
    times = []
    pred = np.empty((n, 100, 6), dtype=np.float32)
    loop_start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    with h5py.File(path, 'r') as f:
        ts = np.asarray(f['frames/timestamp'][:n], dtype=np.int64)
        ends = event_end_indices(f['events/t'], ts)
        ev = f['events']
        start = 0
        for i in tqdm(range(n), desc=path.name, leave=False):
            end = int(ends[i])
            x = np.asarray(ev['x'][start:end])
            y = np.asarray(ev['y'][start:end])
            p = np.asarray(ev['p'][start:end])
            if not np.all(np.isin(p, [-1, 0, 1])):
                raise ValueError(f'Unexpected polarity values in {path}, frame {i}')
            events = np.empty(len(x), dtype=[('x', 'i4'), ('y', 'i4'), ('polarity', 'u1')])
            events['x'], events['y'], events['polarity'] = x, y, (p > 0)
            # Exactly the model loader's channel values and negative-event overwrite order.
            event_image = make_color_histo(events, width=W, height=H)
            frame = np.asarray(f['frames/image'][i], dtype=np.uint8)
            if frame.shape != (H, W, 3):
                raise ValueError(f'Unexpected frame shape: {frame.shape}')
            if frame_order == 'bgr':
                frame = frame[..., ::-1].copy()
            aps, dvs, _ = transform(Image.fromarray(frame), Image.fromarray(event_image), {})
            aps, dvs = make_nested(aps), make_nested(dvs)
            if i == 0:
                print('Input shape:', tuple(aps.tensors.shape), 'first timestamp:', int(ts[i]), 'first events:', len(x))
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            output = model(aps, dvs, video_id=video_id)
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
            if i == 0 and not all(torch.isfinite(output[k]).all().item() for k in ('pred_logits', 'pred_boxes')):
                raise RuntimeError('Nonfinite model output')
            result = post(output, torch.tensor([[H, W]], device='cuda'), 'test')[0]
            pred[i, :, :4] = result['boxes'].cpu().numpy()
            pred[i, :, 4] = result['scores'].cpu().numpy()
            pred[i, :, 5] = result['labels'].cpu().numpy()
            start = end
    if not np.isfinite(pred).all():
        raise RuntimeError(f'Nonfinite predictions in {path}')
    elapsed = time.perf_counter() - loop_start
    peak = torch.cuda.max_memory_allocated() / 2**20
    # Atomic per-recording cache. Never save partial predictions.
    tmp = out_file.with_suffix('.tmp.npz')
    np.savez_compressed(tmp, pred=pred, timestamps=ts, forward_seconds=np.asarray(times),
                        loop_seconds=elapsed, peak_mib=peak)
    tmp.replace(out_file)
    print(f'Completed {path.name}: {n} frames, {n/elapsed:.2f} FPS, peak {peak:.1f} MiB')


def evaluate_sequence(path, cache, offset, skip_first):
    with np.load(cache, allow_pickle=False) as data:
        ts = data['timestamps']
        preds = data['pred']
        timings = data['forward_seconds']
        elapsed = float(data['loop_seconds'])
        peak = float(data['peak_mib'])
    with h5py.File(path, 'r') as f:
        if not np.array_equal(ts, f['frames/timestamp'][:len(ts)]):
            raise ValueError(f'Cached timestamps do not match {path}')
    labels, left, right = labels_for_frames(path, ts)
    images, anns, results = [], [], []
    for i in range(int(skip_first), len(ts)):
        image_id = offset + i
        images.append({'id': image_id, 'height': H, 'width': W})
        for row in labels[left[i]:right[i]]:
            x, y, w, h = (float(row[k]) for k in ('x', 'y', 'w', 'h'))
            x0, x1 = np.clip([x, x + w], 0, W)
            y0, y1 = np.clip([y, y + h], 0, H)
            w, h = float(x1-x0), float(y1-y0)
            if w <= 0 or h <= 0:
                continue
            anns.append({'id': len(anns)+1, 'image_id': image_id,
                         'category_id': int(row['class_id'])+1,
                         'bbox': [float(x0), float(y0), w, h],
                         'area': w*h, 'iscrowd': 0})
        # Top-100 comes from the unmodified official postprocessor, including any unused class slot.
        for x0, y0, x1, y1, score, label in preds[i]:
            if int(label) not in (0, 1, 2):
                continue
            results.append({'image_id': image_id, 'category_id': int(label)+1,
                            'bbox': [float(x0), float(y0), float(x1-x0), float(y1-y0)],
                            'score': float(score)})
    if not images:
        raise ValueError('No scored images in recording; increase the frame limit')
    gt = COCO()
    gt.dataset = {'info': {}, 'licenses': [], 'images': images,
                  'annotations': anns, 'categories': CATEGORIES}
    gt.createIndex()
    if results:
        dt = gt.loadRes(results)
    else:
        dt = COCO()
        dt.dataset = {'images': images, 'annotations': [], 'categories': CATEGORIES}
        dt.createIndex()
    evaluator = COCOeval(gt, dt, 'bbox')
    evaluator.evaluate()
    # Keep per-image matching, not per-sequence AP. This preserves dataset-level AP.
    matches = np.asarray(evaluator.evalImgs, dtype=object).reshape(3, 4, len(images))
    ids = list(evaluator.params.imgIds)
    stats = {'processed': len(ts), 'scored': len(images), 'gt_boxes': len(anns),
             'loop_seconds': elapsed, 'forward_seconds': timings[8:].tolist(),
             'peak_mib': peak}
    return matches, ids, copy.deepcopy(evaluator._paramsEval), stats


def aggregate(parts, name):
    matches = np.concatenate([p[0] for p in parts], axis=2)
    ids = [i for p in parts for i in p[1]]
    evaluator = COCOeval(iouType='bbox')
    evaluator.params = copy.deepcopy(parts[0][2])
    evaluator.params.imgIds = ids
    evaluator._paramsEval = copy.deepcopy(evaluator.params)
    evaluator.evalImgs = list(matches.flatten())
    print('\n===== COCO evaluation:', name, '=====')
    evaluator.accumulate()
    evaluator.summarize()
    metrics = dict(zip(('mAP', 'AP50', 'AP75', 'AP_S', 'AP_M', 'AP_L'),
                       map(float, evaluator.stats[:6])))
    stats = [p[3] for p in parts]
    n = sum(s['processed'] for s in stats)
    seconds = sum(s['loop_seconds'] for s in stats)
    forward = np.asarray([t for s in stats for t in s['forward_seconds']])
    metrics.update(processed_frames=n, scored_frames=sum(s['scored'] for s in stats),
                   gt_boxes=sum(s['gt_boxes'] for s in stats),
                   pipeline_fps=n/seconds, pipeline_ms=1000*seconds/n,
                   model_ms=float(forward.mean()*1000) if len(forward) else None,
                   model_p95_ms=float(np.percentile(forward,95)*1000) if len(forward) else None,
                   peak_allocated_mib=max(s['peak_mib'] for s in stats))
    return metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True, help='PKU-H5 directory containing test/')
    p.add_argument('--checkpoint', type=Path, default=Path('checkpoints/sodformer.pth'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--limit-per-sequence', type=int, default=0, help='0 = full recordings')
    p.add_argument('--frame-order', choices=('bgr', 'rgb'), default='bgr')
    p.add_argument('--skip-first', action='store_true', help='Score frames 1..end, like EFH T8 targets; still process frame 0')
    a = p.parse_args()
    if a.limit_per_sequence < 0 or a.limit_per_sequence == 1 and a.skip_first:
        p.error('Invalid frame limit')
    if not a.checkpoint.is_file():
        p.error('Missing checkpoint')
    jobs = []
    for condition in CONDITIONS:
        paths = sorted((a.root / 'test' / condition).glob('*.aedat4.h5'))
        if not paths:
            raise FileNotFoundError(f'No recordings under {a.root}/test/{condition}')
        for path in paths:
            if not label_path(path).is_file():
                raise FileNotFoundError(label_path(path))
            with h5py.File(path, 'r') as f:
                n = len(f['frames/timestamp'])
            if a.limit_per_sequence:
                n = min(n, a.limit_per_sequence)
            jobs.append((condition, path, n))
    a.out.mkdir(parents=True, exist_ok=True)
    manifest = {'root': str(a.root.resolve()), 'sha256': file_hash(a.checkpoint),
                'frame_order': a.frame_order, 'limit': a.limit_per_sequence, 'skip_first': a.skip_first,
                'jobs': [[c, str(f.resolve()), n] for c, f, n in jobs]}
    config = a.out/'run_config.json'
    if config.exists():
        if json.loads(config.read_text()) != manifest:
            raise ValueError('Output directory belongs to different settings; choose another --out')
    else:
        json_save(config, manifest)
    print('Recordings:', len(jobs), 'Frames:', sum(n for _, _, n in jobs))
    print('Frame order:', a.frame_order, 'Skip first target:', a.skip_first)
    model = None
    for video_id, (condition, path, n) in enumerate(jobs, start=1):
        cache = a.out / (path.name + '.npz')
        if cache.exists():
            print('Reusing', cache.name)
            continue
        if model is None:
            model = load_model(a.checkpoint)
        predict_sequence(model, path, video_id, n, a.frame_order, cache)
    del model
    torch.cuda.empty_cache()
    groups = {c: [] for c in CONDITIONS}
    offset = 1
    for condition, path, n in jobs:
        part = evaluate_sequence(path, a.out/(path.name + '.npz'), offset, a.skip_first)
        groups[condition].append(part)
        offset += n
    final = {c: aggregate(groups[c], c) for c in CONDITIONS}
    final['overall'] = aggregate([p for c in CONDITIONS for p in groups[c]], 'overall')
    json_save(a.out/'metrics.json', final)
    print('\n===== FINAL METRICS =====')
    print(json.dumps(final, indent=2))


if __name__ == '__main__':
    main()
