#!/usr/bin/env python3
"""Render EFH predictions from PKU-H5 using the existing eval_pku_h5.py.
Run from the EFH repository root in the working efh Conda environment.
"""
import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np

# Display coordinates are the native crop used by the evaluation adapter:
# the sensor is 346x260; EFH crops 4 bottom rows and pads 6 columns on right.
H, W = 256, 346
COLORS = [(70, 220, 75), (30, 210, 250), (240, 130, 55)]  # BGR
CLASS_NAMES = ('car', 'pedestrian', 'two-wheeler')
CONDITIONS = ('normal', 'motion_blur', 'low_light')


def event_image(events):
    """Display a projection of the *actual* two-polarity EFH input tensor."""
    a = np.asarray(events)
    if a.ndim != 4 or a.shape[:3] != (2, H, 352):
        raise ValueError(f'Unexpected EFH event tensor shape: {a.shape}')
    counts = np.maximum(a[:, :, :W, :], 0).sum(axis=-1)
    # Fixed logarithmic display scale across clips; not fed back into EFH.
    brightness = np.uint8(255 * np.clip(np.log1p(counts) / np.log1p(12), 0, 1))
    img = np.zeros((H, W, 3), dtype=np.uint8)
    img[:, :, 0] = brightness[0]  # negative events, blue
    img[:, :, 2] = brightness[1]  # positive events, red
    return img


def draw_boxes(image, boxes, labels, scores=None):
    out = image.copy()
    count = 0
    for j, (coords, label) in enumerate(zip(boxes, labels)):
        if not np.isfinite(coords).all():
            continue
        x1, y1, x2, y2 = map(float, coords)
        if x2 <= x1 or y2 <= y1 or x2 <= 0 or y2 <= 0 or x1 >= W or y1 >= H:
            continue
        x1, x2 = np.rint(np.clip([x1, x2], 0, W - 1)).astype(int)
        y1, y2 = np.rint(np.clip([y1, y2], 0, H - 1)).astype(int)
        if x2 <= x1 or y2 <= y1:
            continue
        cid = int(label)
        name = CLASS_NAMES[cid] if 0 <= cid < len(CLASS_NAMES) else str(cid)
        color = COLORS[cid] if 0 <= cid < len(COLORS) else (220, 220, 220)
        text = name if scores is None else f'{name} {float(scores[j]):.2f}'
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)
        font = cv2.FONT_HERSHEY_SIMPLEX
        (tw, th), base = cv2.getTextSize(text, font, 0.34, 1)
        tx = min(x1, max(0, W - tw - 4))
        ty = y1 - 2 if y1 >= th + base + 4 else min(H - base - 2, y1 + th + base + 3)
        cv2.rectangle(out, (tx, max(0, ty-th-2)), (min(W-1, tx+tw+3), min(H-1, ty+base)), (18, 18, 18), -1)
        cv2.putText(out, text, (tx+1, ty), font, 0.34, color, 1, cv2.LINE_AA)
        count += 1
    return out, count


def title_strip(img, text):
    height = 24
    out = np.full((img.shape[0]+height, img.shape[1], 3), (35, 29, 22), dtype=np.uint8)
    out[height:] = img
    cv2.putText(out, text, (7, 16), cv2.FONT_HERSHEY_SIMPLEX, .43, (238, 238, 238), 1, cv2.LINE_AA)
    return out


def compose(source, target, events, gt, pred, header, layout, step, conf):
    gt_image, n_gt = draw_boxes(target, gt[:, :4], gt[:, 4])
    # YOLOX postprocess output: x1,y1,x2,y2,obj_conf,class_conf,class_id.
    scores = pred[:, 4] * pred[:, 5]
    det_image, n_pred = draw_boxes(target, pred[:, :4], pred[:, 6], scores)
    det_panel = title_strip(det_image, f'EFH T={step} | {n_pred} detections | conf >= {conf:.2f}')
    if layout == 'detection':
        return title_strip(det_panel, header), n_pred, n_gt
    event_title = 'Events | blue - / red +' if step else 'Events | not used at T=0'
    top = np.hstack((title_strip(source, 'APS input (t0)'), title_strip(event_image(events), event_title)))
    target_time = 't1' if step else 't0'
    bottom = np.hstack((title_strip(gt_image, f'Ground truth ({target_time}) | {n_gt} boxes'), det_panel))
    return title_strip(np.vstack((top, bottom)), header), n_pred, n_gt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', default=os.environ.get('PKU_ROOT'))
    parser.add_argument('--condition', choices=(*CONDITIONS, 'all'), default='all')
    parser.add_argument('--sequence', type=int, default=1, help='1-based sorted recording number within each selected condition')
    parser.add_argument('--start', type=int, default=0, help='First input-frame index (zero-based)')
    parser.add_argument('--frames', type=int, default=300, help='0 = all remaining frame pairs in selected recording')
    parser.add_argument('--step', type=int, choices=(0, 8), default=8)
    parser.add_argument('--conf', type=float, default=.30, help='Visualization confidence threshold, not the AP evaluation threshold')
    parser.add_argument('--nms', type=float, default=None, help='Override NMS IoU threshold; defaults to experiment setting')
    parser.add_argument('--image-order', choices=('bgr', 'rgb'), default='bgr')
    parser.add_argument('--layout', choices=('comparison', 'detection'), default='comparison')
    parser.add_argument('--scale', type=int, default=2, choices=(1, 2, 3))
    parser.add_argument('--fps', type=float, default=None, help='Playback FPS; defaults to median recorded frame rate')
    parser.add_argument('--save-every', type=int, default=0, help='Save PNG snapshots every N frames; 0 = disabled')
    parser.add_argument('--out', type=Path, default=Path('videos/efh'))
    parser.add_argument('--checkpoint', type=Path, default=None)
    args = parser.parse_args()
    if not args.root or not Path(args.root, 'test').is_dir():
        parser.error('Set PKU_ROOT or use --root pointing to PKU-H5 (contains test/).')
    if args.sequence < 1 or args.start < 0 or args.frames < 0 or args.save_every < 0:
        parser.error('Invalid sequence/start/frame count/snapshot interval.')
    if not 0 <= args.conf <= 1 or (args.nms is not None and not 0 <= args.nms <= 1):
        parser.error('Confidence and NMS thresholds must lie in [0,1].')
    if args.fps is not None and (not np.isfinite(args.fps) or args.fps <= 0):
        parser.error('Playback FPS must be positive.')

    # Import the exact adapter that passed the full EFH evaluation.
    import torch
    from tqdm import tqdm
    from yolox.utils import postprocess
    from eval_pku_h5 import PKUSODH5Detection, CHECKPOINT, Config, exp_module

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable; activate the working efh environment.')
    checkpoint = args.checkpoint or Path(CHECKPOINT)
    PKUSODH5Detection.limit_per_condition = 0
    PKUSODH5Detection.image_order = args.image_order
    exp_module.PKUSODDetection = PKUSODH5Detection
    cfg = Config.fromfile('./configs/PKUSOD/cfg_RsHN.py')
    cfg.data_root = str(Path(args.root).resolve())
    exp = exp_module.RsHN_Exp(cfg)
    exp.data_num_workers = 0
    net = exp.get_model()
    print('Checkpoint:', net.load_state_dict(torch.load(str(checkpoint), map_location='cpu')['model'], strict=True), flush=True)
    net.cuda().eval()
    evaluator = exp.get_evaluator(batch_size=1, is_distributed=False, split='test', ts=args.step)
    dataset = evaluator.dataloader.dataset
    nms = float(exp.nmsthre if args.nms is None else args.nms)
    args.out.mkdir(parents=True, exist_ok=True)
    conditions = CONDITIONS if args.condition == 'all' else (args.condition,)
    print('Display confidence:', args.conf, 'NMS IoU:', nms, flush=True)
    try:
        for condition in conditions:
            indices_by_path = {}
            for i, sample in enumerate(dataset.annotations):
                if sample['condition'] == condition:
                    indices_by_path.setdefault(sample['path'], []).append(i)
            paths = sorted(indices_by_path)
            if args.sequence > len(paths):
                raise ValueError(f'{condition}: only {len(paths)} sequences')
            path = paths[args.sequence - 1]
            indices = indices_by_path[path][args.start:]
            if args.frames:
                indices = indices[:args.frames]
            if not indices:
                raise ValueError(f'No frames selected in {path} at start={args.start}')
            timestamps = dataset._sequences[path][0]
            fps = float(args.fps if args.fps is not None else 1e6 / np.median(np.diff(timestamps)))
            sequence_name = Path(path).name.split('.')[0]
            stem = f'efh_{sequence_name}_T{args.step}_start{args.start}_{args.layout}'
            output = args.out / (stem + '.mp4')
            partial = args.out / (stem + '.partial.mp4')
            writer = None
            total_preds = 0
            total_gt = 0
            written = 0
            try:
                with torch.no_grad():
                    for j, index in enumerate(tqdm(indices, desc=sequence_name)):
                        sample = dataset.annotations[index]
                        item = dataset[index]
                        if int(item['seq_length']) != args.step:
                            raise ValueError('Unexpected step setting in EFH dataset')
                        events = np.asarray(item['event'])
                        inputs = {
                            'image': torch.as_tensor(item['image'], device='cuda').float().unsqueeze(0),
                            'event': torch.as_tensor(events, device='cuda').float().unsqueeze(0),
                            'seq_length': torch.tensor([int(item['seq_length'])], device='cuda'),
                        }
                        raw = net(inputs)
                        if not torch.isfinite(raw).all().item():
                            raise RuntimeError(f'Non-finite predictions at {path}:{sample["frame"]}')
                        result = postprocess(raw, exp.num_classes, args.conf, nms)[0]
                        pred = np.empty((0, 7), np.float32) if result is None else result.detach().cpu().numpy()
                        if pred.ndim != 2 or pred.shape[1] != 7:
                            raise ValueError(f'Unexpected YOLOX postprocess output: {pred.shape}')
                        # Align predictions and GT to the SAME target as eval_pku_h5.py.
                        f = dataset._open(path)
                        source_id = sample['frame']
                        target_id = source_id + int(args.step > 0)
                        source = np.asarray(f['frames/image'][source_id])[:H, :W]
                        target = np.asarray(f['frames/image'][target_id])[:H, :W]
                        if args.image_order == 'rgb':
                            source = cv2.cvtColor(source, cv2.COLOR_RGB2BGR)
                            target = cv2.cvtColor(target, cv2.COLOR_RGB2BGR)
                        gt = dataset.pull_target(index, args.step * cfg.evt_dt)
                        relative_s = (int(timestamps[target_id]) - int(timestamps[0])) / 1e6
                        # Shorter text for the single-panel layout.
                        header = f'{condition.replace("_", " ")} | #{args.sequence:02d} | f{target_id} | {relative_s:.2f}s'
                        frame, n_pred, n_gt = compose(source, target, events, gt, pred, header, args.layout, args.step, args.conf)
                        frame = cv2.resize(frame, None, fx=args.scale, fy=args.scale, interpolation=cv2.INTER_NEAREST)
                        if writer is None:
                            height, width = frame.shape[:2]
                            writer = cv2.VideoWriter(str(partial), cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
                            if not writer.isOpened():
                                raise RuntimeError('OpenCV could not create the MP4 writer.')
                        writer.write(frame)
                        written += 1
                        total_preds += n_pred
                        total_gt += n_gt
                        if args.save_every and j % args.save_every == 0:
                            if not cv2.imwrite(str(args.out / f'{stem}_frame{target_id:06d}.png'), frame):
                                raise RuntimeError('Failed to write PNG snapshot')
            finally:
                if writer is not None:
                    writer.release()
            if written != len(indices) or not partial.is_file() or partial.stat().st_size == 0:
                raise RuntimeError(f'Incomplete output: {partial}')
            partial.replace(output)
            metadata = dict(recording=path, checkpoint=str(checkpoint), step=args.step,
                            event_window_us=int(args.step * cfg.evt_dt),
                            first_input_frame=args.start, processed_pairs=written,
                            first_target_frame=args.start+int(args.step>0), playback_fps=fps,
                            display_confidence=args.conf, nms_iou=nms, image_order=args.image_order,
                            layout=args.layout, display_crop=[W, H],
                            drawn_predictions=total_preds, drawn_ground_truth=total_gt)
            output.with_suffix('.json').write_text(json.dumps(metadata, indent=2))
            print(f'Saved {output} ({written} frames, {written/fps:.1f} seconds, {total_preds} drawn detections)', flush=True)
    finally:
        dataset.close()


if __name__ == '__main__':
    main()
