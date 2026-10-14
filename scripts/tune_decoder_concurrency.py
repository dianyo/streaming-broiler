"""Fixed real training-video workload: aggregate decoder/RGB throughput tuning."""
import hashlib
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2
from poultry.common import digest, read_json, write_json
state = read_json('data/remote/features_research_dinov2_bf16/extraction_state.json')
videos = [dict(stem=stem, path=str(Path('data/remote/full_raw/big-broiler') / rows[0]['video_file']))
          for stem, rows in state['completed_videos'].items()
          if all(row['split'] == 'train' for row in rows)][:8]
if not videos:
    raise ValueError('Real training-only videos required')
unique_videos = list(videos)
videos = [videos[index % len(videos)] for index in range(8)]
results, expected = [], None
for workers, decoder_threads, cv_threads in ((4, 16, 22), (4, 16, 1), (8, 4, 1), (8, 2, 1)):
    cv2.setNumThreads(cv_threads)
    def decode(video):
        cap = cv2.VideoCapture(video['path'], cv2.CAP_FFMPEG,
                              [cv2.CAP_PROP_N_THREADS, decoder_threads])
        if not cap.isOpened():
            raise RuntimeError('Cannot open diagnostic video')
        hashes = []
        stride = int(cap.get(cv2.CAP_PROP_FPS) / 5)
        try:
            for i in range(250):
                if not cap.grab():
                    raise RuntimeError('Video ended early')
                if i % stride == 0:
                    ok, bgr = cap.retrieve()
                    if not ok:
                        raise RuntimeError('Selected frame decode failed')
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    hashes.append(hashlib.sha256(rgb.tobytes()).hexdigest())
        finally:
            cap.release()
        return dict(video_stem=video['stem'], selected_rgb_sha256=hashes)
    start, cpu = time.perf_counter(), time.process_time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        decoded = list(pool.map(decode, videos))
    elapsed, cpu_seconds = time.perf_counter() - start, time.process_time() - cpu
    if expected is None:
        expected = decoded
    row = dict(workers=workers, decoder_threads=decoder_threads, opencv_threads=cv_threads,
               native_frames=250 * len(videos), elapsed_seconds=elapsed, cpu_seconds=cpu_seconds,
               cpu_cores_equivalent=cpu_seconds / elapsed,
               aggregate_native_frames_per_second=250 * len(videos) / elapsed,
               selected_frames=sum(len(r['selected_rgb_sha256']) for r in decoded),
               selected_rgb_pixels_equal=decoded == expected, decoded=decoded)
    results.append(row)
    write_json('artifacts/environment/decoder_concurrency_tuning.json', dict(
        purpose='Shared-host fixed eight decode jobs on real train-video-prefixes tuning diagnostic',
        workload='250 native frames per video, 5Hz RGB retrieval+SHA256; excludes encoder and writes',
        caveats='Thread pool isolates decoding; independent extraction processes add encoder/preprocessing overhead. First run may include filesystem cold reads.',
        unique_videos=unique_videos, videos=videos, measurements=results,
        passed=all(r['selected_rgb_pixels_equal'] for r in results)))
    print({k:v for k,v in row.items() if k!='decoded'}, flush=True)
    if decoded != expected:
        raise AssertionError('Concurrency/settings changed selected RGB pixels')
