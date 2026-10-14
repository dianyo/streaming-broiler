"""Bounded real-video decoder tuning; selected-pixel equality is mandatory."""
import argparse
import hashlib
import time
from pathlib import Path
import cv2
from poultry.common import digest, read_json, write_json

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--frames', type=int, default=500)
p.add_argument('--output', default='artifacts/environment/decoder_thread_tuning.json')
a = p.parse_args()
state = read_json('data/remote/features_research_dinov2_bf16/extraction_state.json')
stem, rows = next((stem, rows) for stem, rows in state['completed_videos'].items()
                  if all(row['split'] == 'train' for row in rows))
video = Path('data/remote/full_raw/big-broiler') / rows[0]['video_file']
cv2.setNumThreads(1)
results = []
for threads in (1, 2, 4, 16, 1):
    cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG,
                          [cv2.CAP_PROP_N_THREADS, threads])
    if not cap.isOpened():
        raise RuntimeError('Explicit FFmpeg thread selection failed')
    native_fps = cap.get(cv2.CAP_PROP_FPS)
    stride = int(native_fps / 5)
    hashes = []
    actual_threads = cap.get(cv2.CAP_PROP_N_THREADS)
    start, cpu = time.perf_counter(), time.process_time()
    try:
        for i in range(a.frames):
            if not cap.grab():
                raise RuntimeError('Video ended before bounded prefix')
            if i % stride == 0:
                ok, frame = cap.retrieve()
                if not ok:
                    raise RuntimeError('Selected frame decode failed')
                hashes.append(hashlib.sha256(frame.tobytes()).hexdigest())
    finally:
        cap.release()
    seconds, cpu_seconds = time.perf_counter() - start, time.process_time() - cpu
    row = dict(requested_threads=threads, actual_threads=actual_threads, native_frames=a.frames,
               selected_frames=len(hashes), elapsed_seconds=seconds, cpu_seconds=cpu_seconds,
               cpu_cores_equivalent=cpu_seconds / seconds, native_frames_per_second=a.frames / seconds,
               selected_frame_hashes=hashes, selected_pixels_equal=not results or
               hashes == results[0]['selected_frame_hashes'], repeat=len(results) == 4)
    results.append(row)
    write_json(a.output, dict(purpose='Shared-host real training-video decode tuning diagnostic',
               video_stem=stem, video=str(video), sample_fps=5, opencv_threads=1,
               measurement_includes='grab/retrieve, selected-frame byte conversion and SHA256',
               first_run_may_include_cold_filesystem_cache=True, measurements=results,
               passed=all(r['selected_pixels_equal'] for r in results)))
    print({k: v for k, v in row.items() if k != 'selected_frame_hashes'}, flush=True)
    if not row['selected_pixels_equal']:
        raise AssertionError('Thread count changed selected decoded pixels')

# The original production defaults remain an explicit numerical baseline.
cv2.setNumThreads(22)
cap = cv2.VideoCapture(str(video))
if not cap.isOpened():
    raise RuntimeError('Legacy default decoder open failed')
actual_threads = cap.get(cv2.CAP_PROP_N_THREADS)
hashes = []
start, cpu = time.perf_counter(), time.process_time()
try:
    for i in range(a.frames):
        if not cap.grab():
            raise RuntimeError('Legacy decoder ended early')
        if i % stride == 0:
            ok, frame = cap.retrieve()
            if not ok:
                raise RuntimeError('Legacy retrieve failed')
            hashes.append(hashlib.sha256(frame.tobytes()).hexdigest())
finally:
    cap.release()
seconds, cpu_seconds = time.perf_counter() - start, time.process_time() - cpu
payload = read_json(a.output)
payload['legacy_baseline'] = dict(
    requested_decoder_threads=None, actual_decoder_threads=actual_threads, opencv_threads=22,
    native_frames=a.frames, selected_frame_hashes=hashes,
    selected_pixels_equal=hashes == results[0]['selected_frame_hashes'],
    elapsed_seconds=seconds, cpu_seconds=cpu_seconds, cpu_cores_equivalent=cpu_seconds / seconds,
    native_frames_per_second=a.frames / seconds)
payload['source_sha256'] = {path: digest(path) for path in (
    'src/poultry/feature_extraction/extract.py', 'src/poultry/feature_extraction/encoders.py',
    'src/poultry/data/store.py', 'src/poultry/common.py', 'src/poultry/cli.py')}
payload['raw_video'] = str(video)
payload['raw_video_sha256'] = digest(video)
payload['passed'] = payload['passed'] and payload['legacy_baseline']['selected_pixels_equal']
write_json(a.output, payload)
if not payload['passed']:
    raise AssertionError('Legacy decoder sampled pixels differ')
