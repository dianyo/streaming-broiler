"""Real training-crop FP32 batch tuning; all five calibration heads validate parity."""
import argparse
import time
from collections import defaultdict
from pathlib import Path
import cv2
import numpy as np
import torch
from poultry.common import digest, load_config, read_json, write_json
from poultry.data.store import load_manifest, load_sequence
from poultry.evaluation.inference import load_checkpoint, predict_sequence
from poultry.feature_extraction.encoders import FrozenEncoder, crop_rgb

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--output', default='artifacts/environment/encoder_batch_tuning.json')
a = p.parse_args()
torch.set_num_threads(1)
cv2.setNumThreads(1)
cache = Path('data/remote/features_research_dinov2_bf16')
manifest = load_manifest('data/remote/prepared_annotations')
state = read_json(cache / 'extraction_state.json')
stem, rows = next((stem, rows) for stem, rows in state['completed_videos'].items()
                  if all(row['split'] == 'train' for row in rows))
arrays, jobs = {}, defaultdict(list)
for row in rows:
    sid = row['sequence_id']
    arrays[sid] = load_sequence(cache, row, features=False)
    for index, frame in enumerate(arrays[sid]['frame_indices']):
        if arrays[sid]['crop_valid'][index]:
            jobs[int(frame) - manifest['data_config']['frame_index_base']].append((sid, index))
cap = cv2.VideoCapture(str(Path('data/remote/full_raw/big-broiler') / rows[0]['video_file']),
                      cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
crops, locations = [], []
try:
    if not cap.isOpened():
        raise RuntimeError('Cannot open training video')
    for frame in range(max(jobs) + 1):
        if not cap.grab():
            raise RuntimeError('Video ended early')
        if frame not in jobs:
            continue
        ok, bgr = cap.retrieve()
        if not ok:
            raise RuntimeError('Decode failed')
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        for sid, index in jobs[frame]:
            crops.append(crop_rgb(rgb, arrays[sid]['bboxes'][index],
                                  manifest['data_config']['crop_margin']))
            locations.append((sid, index))
            if len(crops) == 1024:
                break
        if len(crops) == 1024:
            break
finally:
    cap.release()
if len(crops) != 1024:
    raise ValueError('Not enough real training crops')
print('Collected 1024 real training crops', stem, flush=True)
encoder = FrozenEncoder(load_config('configs/encoders/dinov2_fp32.json'),
                        'checkpoints/dinov2-small', 'cuda')
measurements, candidates = [], {}
for size in (192, 384, 768, 1024):
    encoder(crops[:size])
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(3):
        start = time.perf_counter()
        encoder(crops[:size])
        torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
    peak = torch.cuda.max_memory_allocated()
    reserved = torch.cuda.max_memory_reserved()
    free, total = torch.cuda.mem_get_info()
    candidates[size] = np.concatenate([encoder(crops[i:i + size]).cpu().numpy()
                                      for i in range(0, len(crops), size)])
    row = dict(batch_size=size, warm_seconds=times,
               crops_per_second=size / float(np.median(times)),
               peak_gpu_allocated_bytes=peak, peak_gpu_reserved_bytes=reserved,
               contemporaneous_free_gpu_bytes=free, total_gpu_bytes=total,
               estimated_four_worker_peak_reserved_bytes=4 * reserved)
    measurements.append(row)
    print(row, flush=True)
    write_json(a.output, dict(purpose='Shared-GPU real training-crop tuning diagnostic',
               status='running_probability_parity_not_yet_checked', video_stem=stem,
               encoder=encoder.config, measurements=measurements))
print('Singleton reference encoding', flush=True)
single = np.stack([encoder([crop])[0].cpu().numpy() for crop in crops])
by_sid = defaultdict(dict)
for position, (sid, index) in enumerate(locations):
    by_sid[sid][index] = position
checks = []
for family in ('frame', 'tcn', 'transformer', 'mamba2', 'gated_delta'):
    checkpoint_path = Path('runs/calibration') / family / 'best.pt'
    model, checkpoint = load_checkpoint(checkpoint_path, 'cuda', backend='reference')
    if checkpoint['input_dim'] != single.shape[1]:
        raise ValueError('Calibration dimension mismatch')
    provisional = checkpoint['feature_contract']['weights_sha256'] == 'CALIBRATION_VERIFIED_PARTIAL_IDENTITY'
    if not provisional:
        raise ValueError('This isolated diagnostic requires explicitly provisional calibration checkpoints')
    for sid, indices in by_sid.items():
        length = max(indices) + 1
        if set(np.flatnonzero(arrays[sid]['crop_valid'][:length])) != set(indices):
            raise AssertionError('Uncollected training-prefix observation')
        outputs = {}
        for size, vectors in [(1, single), *candidates.items()]:
            features = np.zeros((length, single.shape[1]), dtype='float32')
            for index, position in indices.items():
                features[index] = vectors[position]
            sequence = dict(features=features, timestamps=arrays[sid]['timestamps'][:length],
                            labels=arrays[sid]['labels'][:length])
            outputs[size] = predict_sequence(model, sequence, manifest['sample_fps'], chunk_size=256)
        for size in candidates:
            for head in outputs[1]:
                expected, actual = outputs[1][head], outputs[size][head]
                error = float(np.max(np.abs(actual - expected)))
                checks.append(dict(family=family, batch_size=size, sequence_id=sid, head=head,
                              frames=length, max_probability_error=error,
                              label_agreement=float(np.mean(actual.argmax(-1) == expected.argmax(-1))),
                              passed=error <= .001, provisional_calibration_checkpoint=True))
    print('Checked calibration', family, flush=True)
payload = dict(purpose='Shared-GPU real training-crop tuning diagnostic; not a published systems result',
               status='complete', video_stem=stem, split='train', real_crops=len(crops),
               encoder=encoder.config, weights_sha256=encoder.weight_fingerprint,
               reference='fresh FP32 singleton; existing BF16 cache equivalence not asserted',
               probability_tolerance=.001, measurements=measurements, checks=checks,
               feature_max_abs_error_vs_single={str(size): float(np.max(np.abs(vectors - single)))
                                                 for size, vectors in candidates.items()},
               decision_equivalent=all(row['label_agreement'] == 1 for row in checks),
               source_sha256={path: digest(path) for path in (
                   'src/poultry/feature_extraction/extract.py',
                   'src/poultry/feature_extraction/encoders.py', 'src/poultry/data/store.py',
                   'src/poultry/common.py', 'src/poultry/cli.py')},
               raw_video=str(Path('data/remote/full_raw/big-broiler') / rows[0]['video_file']),
               raw_video_sha256=digest(Path('data/remote/full_raw/big-broiler') / rows[0]['video_file']),
               passed=all(row['passed'] for row in checks))
write_json(a.output, payload)
print('PASSED', payload['passed'], 'max probability error',
      max(row['max_probability_error'] for row in checks), flush=True)
if not payload['passed']:
    raise AssertionError('Encoder batches exceed unchanged probability tolerance')
