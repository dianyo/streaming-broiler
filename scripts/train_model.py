#!/usr/bin/env python3
"""Run seed-0 temporal models sequentially with explicit batch size and durable logs."""
from __future__ import annotations

import argparse
import codecs
import copy
import fcntl
import json
import os
import shlex
import signal
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / 'src'))
from poultry.common import digest, load_config, read_json, write_json

MODELS = {
    'frame': 'configs/models/frame.json',
    'tcn': 'configs/models/tcn.json',
    'transformer': 'configs/models/transformer.json',
    'mamba2': 'configs/models/mamba2_cuda.json',
    'gated_delta': 'configs/models/gated_delta_cuda.json',
}


def utc():
    return datetime.now(timezone.utc).isoformat()


def parser():
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument('--model', required=True, choices=[*MODELS, 'all'],
                       help='Choose one model; explicit all runs all five in this order, sequentially')
    value.add_argument('--batch-size', type=int, required=True,
                       help='Number of complete sequences per training minibatch; no automatic resizing')
    value.add_argument('--features', type=Path)
    outputs = value.add_mutually_exclusive_group()
    outputs.add_argument('--output', type=Path, help='One model run directory (contains fit/, train.log, config and metadata)')
    outputs.add_argument('--output-root', type=Path, help='Parent for MODEL/ run directories; default runs/manual')
    value.add_argument('--tensorboard-dir', type=Path, default=PROJECT / 'artifacts/training/tensorboard')
    value.add_argument('--resume', action='store_true', help='Resume each selected run from its original fit/last.pt')
    value.add_argument('--epochs', type=int, help='Default 50 for fresh runs; existing budget retained on resume')
    value.add_argument('--patience', type=int, help='Default 10 for fresh runs; 0 disables early stopping')
    value.add_argument('--device', default='cuda', help='Torch device, such as cuda, cuda:0 or cpu')
    value.add_argument('--dry-run', action='store_true', help='Print resolved plans only; create no files and launch no process')
    return value


def default_features():
    local = PROJECT / 'data/research_features_local_fp32'
    return local if (local / 'manifest.json').is_file() else PROJECT / 'data/remote/features_research_dinov2_fp32'


def make_plan(args, model):
    run = (args.output or (args.output_root or PROJECT / 'runs/manual') / model).resolve()
    features = (args.features or default_features()).resolve()
    metadata_path, config_path = run / 'run_metadata.json', run / 'resolved_config.json'
    if args.resume:
        if not (run / 'fit/last.pt').is_file() or not metadata_path.is_file() or not config_path.is_file():
            raise ValueError(f'Resume needs this entrypoint\'s metadata/config and original fit/last.pt: {run}')
        metadata = read_json(metadata_path)
        config = read_json(config_path)
        if metadata['model'] != model or metadata['seed'] != 0 or metadata['features'] != str(features):
            raise ValueError('Resume model/seed/features differ from the existing run')
        if config['model']['family'] != model or config['training']['seed'] != 0:
            raise ValueError('Resume resolved config disagrees with model/seed')
        identity = metadata['run_identity']
        tensorboard = Path(metadata['tensorboard_directory'])
        config = copy.deepcopy(config)
    else:
        if run.exists() and any(run.iterdir()):
            raise FileExistsError(f'Existing run is preserved; use --resume or a fresh --output: {run}')
        config = load_config(PROJECT / MODELS[model])
        config['training'].update(epochs=50, patience=10, amp=args.device.startswith('cuda'),
                                  validation_chunk_size=256)
        identity = f'{model}-seed0-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:8]}'
        tensorboard = args.tensorboard_dir.resolve() / identity
    config['training'].update(seed=0, batch_size=args.batch_size)
    if args.epochs is not None:
        config['training']['epochs'] = args.epochs
    if args.patience is not None:
        config['training']['patience'] = args.patience
    config.setdefault('observability', {}).update(run_name=tensorboard.name,
                                                 tensorboard_dir=str(tensorboard.parent))
    command = [sys.executable, '-u', '-m', 'poultry', 'train', '--features', str(features),
               '--config', str(config_path), '--output', str(run / 'fit'), '--device', args.device]
    if args.resume:
        command += ['--resume', str(run / 'fit/last.pt')]
    return {'model': model, 'seed': 0, 'features': str(features), 'run': str(run),
            'fit': str(run / 'fit'), 'log': str(run / 'train.log'),
            'resolved_config': str(config_path), 'run_identity': identity,
            'tensorboard_directory': str(tensorboard), 'config': config, 'command': command}


def run_one(plan, resume=False, interrupt_state=None):
    interrupt_state = interrupt_state if interrupt_state is not None else {'signum': None, 'process': None}
    run = Path(plan['run'])
    features = Path(plan['features'])
    if not (features / 'manifest.json').is_file():
        raise FileNotFoundError(f'Feature manifest not found: {features / "manifest.json"}')
    manifest_hash = digest(features / 'manifest.json')
    metadata_path = run / 'run_metadata.json'
    if resume:
        metadata = read_json(metadata_path)
        if metadata['feature_manifest_sha256'] != manifest_hash:
            raise ValueError('Resume feature manifest bytes changed')
    else:
        run.mkdir(parents=True, exist_ok=True)
        metadata = {'format_version': 1, 'model': plan['model'], 'seed': 0,
                    'features': plan['features'], 'feature_manifest_sha256': manifest_hash,
                    'run_identity': plan['run_identity'], 'tensorboard_directory': plan['tensorboard_directory'],
                    'created_at': utc(), 'attempts': []}
    write_json(plan['resolved_config'], plan['config'])
    attempt = {'started_at': utc(), 'resumed': resume, 'device': plan['command'][plan['command'].index('--device') + 1],
               'batch_size': plan['config']['training']['batch_size'],
               'epochs': plan['config']['training']['epochs'], 'patience': plan['config']['training']['patience'],
               'command': plan['command'], 'log': plan['log'], 'state': 'running'}
    metadata['attempts'].append(attempt)
    metadata['state'] = 'running'
    write_json(metadata_path, metadata)
    env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               PYTHONUNBUFFERED='1', POULTRY_TENSORBOARD_DIR=str(Path(plan['tensorboard_directory']).parent))
    # The manual workflow has no adaptive resize, retry or legacy protocol bridge.
    for key in ('POULTRY_BATCH_RETRY_SIZE', 'POULTRY_INITIAL_BATCH_SIZE',
                'POULTRY_BATCH_PROTOCOL_BRIDGE', 'POULTRY_ALLOW_BATCH_PROTOCOL_BRIDGE'):
        env.pop(key, None)
    process = None
    previous_handlers = {}

    def forward(signum, _frame):
        if interrupt_state['signum'] is None:
            interrupt_state['signum'] = signum
        if process is not None and process.poll() is None:
            try:
                os.killpg(process.pid, signum)
            except ProcessLookupError:
                pass

    try:
        for signum in (signal.SIGINT, signal.SIGTERM):
            previous_handlers[signum] = signal.signal(signum, forward)
        with Path(plan['log']).open('a' if resume else 'w', buffering=1) as logfile:
            def tee(message):
                sys.stdout.write(message)
                sys.stdout.flush()
                # Preserve tqdm's in-place terminal updates, but give tail -f
                # ordinary newline-delimited progress snapshots in train.log.
                logfile.write(message.replace('\r\n', '\n').replace('\r', '\n'))
                logfile.flush()
            tee(f'\n=== {"RESUME" if resume else "START"} {utc()} | {plan["model"]} | seed 0 | batch {attempt["batch_size"]} ===\n')
            tee(f'Run: {run}\nLog: {plan["log"]}\nTensorBoard: {plan["tensorboard_directory"]}\n')
            tee(shlex.join(plan['command']) + '\n')
            if interrupt_state['signum'] is not None:
                tee(f'Launch canceled by signal {interrupt_state["signum"]}\n')
                code = -interrupt_state['signum']
            else:
                process = subprocess.Popen(plan['command'], cwd=PROJECT, env=env,
                                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                           bufsize=0,
                                           start_new_session=True)
                interrupt_state['process'] = process
                # Catch a signal received between the prelaunch check and Popen.
                if interrupt_state['signum'] is not None:
                    forward(interrupt_state['signum'], None)
                decoder = codecs.getincrementaldecoder('utf-8')(errors='replace')
                while True:
                    block = os.read(process.stdout.fileno(), 65536)
                    if not block:
                        break
                    tee(decoder.decode(block))
                tee(decoder.decode(b'', final=True))
                process.stdout.close()
                code = process.wait()
            tee(f'=== EXIT {code} | {utc()} ===\n')
        attempt.update(ended_at=utc(), returncode=code,
                       signal=interrupt_state['signum'],
                       state='interrupted' if interrupt_state['signum'] is not None else ('completed' if code == 0 else 'failed'))
        metadata['state'] = attempt['state']
        write_json(metadata_path, metadata)
        return 128 + interrupt_state['signum'] if interrupt_state['signum'] is not None else (code if code >= 0 else 128 - code)
    except BaseException as error:
        if process is not None and process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            process.wait()
        attempt.update(state='failed', ended_at=utc(), error=f'{type(error).__name__}: {error}')
        metadata['state'] = 'failed'
        write_json(metadata_path, metadata)
        raise
    finally:
        interrupt_state['process'] = None
        for signum, handler in previous_handlers.items():
            signal.signal(signum, handler)


def execute(args):
    if args.batch_size < 1 or (args.epochs is not None and args.epochs < 1) or (args.patience is not None and args.patience < 0):
        raise ValueError('Batch size/epochs must be positive; patience must be nonnegative')
    if args.model == 'all' and args.output:
        raise ValueError('--output selects one model directory; use --output-root with --model all')
    models = list(MODELS) if args.model == 'all' else [args.model]
    if args.dry_run:
        plans = [make_plan(args, model) for model in models]
        print(json.dumps({'dry_run': True, 'experiments_parallel': False, 'plans': plans}, indent=2))
        return 0
    # The lock inode remains in place after release, avoiding unlink/recreate races.
    lock_path = PROJECT / 'artifacts/train_model.lock'
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open('a+') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f'Another manual training entrypoint owns the global workspace lock: {lock_path}') from error
        lock.seek(0); lock.truncate(); lock.write(f'pid={os.getpid()} models={models}\n'); lock.flush()
        state = {'signum': None, 'process': None}
        previous = {}

        def interrupted(signum, _frame):
            if state['signum'] is None:
                state['signum'] = signum
            process = state['process']
            if process is not None and process.poll() is None:
                try:
                    os.killpg(process.pid, signum)
                except ProcessLookupError:
                    pass

        try:
            for signum in (signal.SIGINT, signal.SIGTERM):
                previous[signum] = signal.signal(signum, interrupted)
            plans = [make_plan(args, model) for model in models]
            for plan in plans:
                if state['signum'] is not None:
                    return 128 + state['signum']
                code = run_one(plan, args.resume, state)
                if state['signum'] is not None:
                    return 128 + state['signum']
                if code:
                    return code
        finally:
            for signum, handler in previous.items():
                signal.signal(signum, handler)
            if state['signum'] is not None:
                lock.seek(0); lock.truncate()
                lock.write(f'pid={os.getpid()} models={models} interrupted_signal={state["signum"]}\n')
                lock.flush()
                # Also retain a signal arriving after successful child exit, before
                # another model could be launched, without rewriting its exit code.
                for plan in locals().get('plans', []):
                    if not plan.get('run'):
                        continue
                    metadata_path = Path(plan['run']) / 'run_metadata.json'
                    if metadata_path.is_file():
                        metadata = read_json(metadata_path)
                        metadata['entrypoint_interrupt'] = {'signal': state['signum'], 'recorded_at': utc(),
                                                            'entrypoint_returncode': 128 + state['signum']}
                        write_json(metadata_path, metadata)
    return 0


def main():
    args = parser().parse_args()
    raise SystemExit(execute(args))


if __name__ == '__main__':
    main()
