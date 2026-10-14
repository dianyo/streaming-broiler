"""Manual training must expose logs, preserve resumable runs and enforce serialization."""
import contextlib
import fcntl
import importlib.util
import io
import json
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from poultry.common import read_json
from poultry.data.synthetic import synthetic_cache

SPEC = importlib.util.spec_from_file_location('train_model', 'scripts/train_model.py')
entrypoint = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(entrypoint)
SCRIPT = entrypoint.PROJECT / 'scripts/train_model.py'


class TrainingEntrypointTests(unittest.TestCase):
    def command(self, *args):
        return [sys.executable, str(SCRIPT), *map(str, args)]

    def test_model_required_and_all_dry_run_has_five_fixed_seed_native_plans_no_writes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / 'uncreated'
            missing = subprocess.run(self.command('--batch-size', 4), capture_output=True, text=True)
            self.assertNotEqual(missing.returncode, 0)
            self.assertIn('--model', missing.stderr)
            result = subprocess.run(self.command('--model', 'all', '--batch-size', 4,
                                                 '--output-root', root, '--dry-run'),
                                    capture_output=True, text=True, check=True)
            plans = json.loads(result.stdout)['plans']
            self.assertEqual([p['model'] for p in plans], list(entrypoint.MODELS))
            self.assertFalse(root.exists())
            for plan in plans:
                config = plan['config']
                self.assertEqual(config['training']['seed'], 0)
                self.assertEqual(config['training']['batch_size'], 4)
                self.assertEqual(config['training']['epochs'], 50)
                self.assertEqual(config['training']['patience'], 10)
                self.assertEqual(config['training']['validation_chunk_size'], 256)
                self.assertTrue(config['training']['amp'])
                self.assertEqual(plan['command'][0], sys.executable)
                self.assertEqual(Path(plan['fit']), root / plan['model'] / 'fit')
            self.assertEqual(plans[3]['config']['model']['backend'], 'mamba_ssm')
            self.assertEqual(plans[4]['config']['model']['backend'], 'fla')
            self.assertEqual(len({p['tensorboard_directory'] for p in plans}), 5)

    def test_real_cpu_training_logs_tensorboard_and_resumes_original_run(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            features = synthetic_cache(root / 'fixture')
            output, events = root / 'frame_run', root / 'tensorboard'
            common = ('--model', 'frame', '--features', features, '--output', output,
                      '--tensorboard-dir', events, '--device', 'cpu', '--patience', 0)
            first = subprocess.run(self.command(*common, '--batch-size', 1, '--epochs', 1),
                                   capture_output=True, text=True, check=True)
            log = (output / 'train.log').read_text()
            self.assertIn('Epoch 1', log)
            self.assertIn('TensorBoard:', log)
            self.assertIn('Epoch 1', first.stdout)
            metadata = read_json(output / 'run_metadata.json')
            directory = Path(metadata['tensorboard_directory'])
            self.assertTrue(list(directory.glob('events.out.tfevents.*')))
            self.assertTrue((output / 'fit/last.pt').is_file())
            blocked = subprocess.run(self.command(*common, '--batch-size', 1), capture_output=True, text=True)
            self.assertNotEqual(blocked.returncode, 0)
            self.assertIn('Existing run is preserved', blocked.stderr)
            self.assertEqual((output / 'train.log').read_text(), log)
            resumed = subprocess.run(self.command(*common, '--batch-size', 2, '--epochs', 2, '--resume'),
                                     capture_output=True, text=True, check=True)
            new_log = (output / 'train.log').read_text()
            self.assertTrue(new_log.startswith(log))
            self.assertIn('RESUME', new_log)
            self.assertIn('Epoch 2', resumed.stdout)
            after = read_json(output / 'run_metadata.json')
            self.assertEqual(after['run_identity'], metadata['run_identity'])
            self.assertEqual(after['tensorboard_directory'], str(directory))
            self.assertEqual([a['batch_size'] for a in after['attempts']], [1, 2])
            self.assertEqual(after['state'], 'completed')
            config = read_json(output / 'resolved_config.json')
            self.assertEqual(config['training']['seed'], 0)
            self.assertEqual(config['training']['batch_size'], 2)
            history = read_json(output / 'fit/history.json')
            self.assertEqual(len(history), 2)
            import torch
            checkpoint = torch.load(output / 'fit/last.pt', map_location='cpu', weights_only=True)
            self.assertEqual(checkpoint['config']['training']['batch_size'], 2)

    def test_global_lock_blocks_a_different_output_without_creating_the_run(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            features = synthetic_cache(root / 'fixture')
            lock_path = entrypoint.PROJECT / 'artifacts/train_model.lock'
            lock_path.parent.mkdir(exist_ok=True)
            with lock_path.open('a+') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                result = subprocess.run(self.command('--model', 'frame', '--batch-size', 1,
                                                    '--features', features, '--output', root / 'other',
                                                    '--device', 'cpu'), capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('global workspace lock', result.stderr)
            self.assertFalse((root / 'other').exists())

    def test_child_stdout_stderr_and_exitcode_are_preserved(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            features = synthetic_cache(root / 'fixture')
            args = entrypoint.parser().parse_args(['--model', 'frame', '--batch-size', '1',
                                                   '--features', str(features), '--output', str(root / 'failed'),
                                                   '--device', 'cpu'])
            plan = entrypoint.make_plan(args, 'frame')
            plan['command'] = [sys.executable, '-u', '-c',
                               "import sys; print('STDOUT witness'); print('STDERR witness', file=sys.stderr); sys.exit(7)",
                               '--device', 'cpu']
            console = io.StringIO()
            with contextlib.redirect_stdout(console):
                code = entrypoint.run_one(plan)
            self.assertEqual(code, 7)
            for witness in ('STDOUT witness', 'STDERR witness', 'EXIT 7'):
                self.assertIn(witness, console.getvalue())
                self.assertIn(witness, Path(plan['log']).read_text())
            metadata = read_json(Path(plan['run']) / 'run_metadata.json')
            self.assertEqual(metadata['state'], 'failed')
            self.assertEqual(metadata['attempts'][0]['returncode'], 7)

    def test_ctrl_c_is_forwarded_to_isolated_child_and_logged(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            features = synthetic_cache(root / 'fixture')
            output = root / 'interrupted'
            script = f'''import importlib.util,sys
spec=importlib.util.spec_from_file_location('train_model',{str(SCRIPT)!r})
entry=importlib.util.module_from_spec(spec);spec.loader.exec_module(entry)
args=entry.parser().parse_args(['--model','frame','--batch-size','1','--features',{str(features)!r},'--output',{str(output)!r},'--device','cpu'])
plan=entry.make_plan(args,'frame')
plan['command']=[sys.executable,'-u','-c',"import time; print('SIGNAL CHILD READY',flush=True); time.sleep(30)",'--device','cpu']
raise SystemExit(entry.run_one(plan))
'''
            console_path = root / 'console.txt'
            with console_path.open('w') as console:
                process = subprocess.Popen([sys.executable, '-u', '-c', script],
                                           stdout=console, stderr=subprocess.STDOUT)
                try:
                    deadline = time.monotonic() + 15
                    while 'SIGNAL CHILD READY\n' not in console_path.read_text():
                        self.assertIsNone(process.poll())
                        self.assertLess(time.monotonic(), deadline)
                        time.sleep(.02)
                    process.send_signal(signal.SIGINT)
                    self.assertEqual(process.wait(timeout=10), 130)
                finally:
                    if process.poll() is None:
                        process.terminate()
                        process.wait(timeout=10)
            self.assertIn('KeyboardInterrupt', (output / 'train.log').read_text())
            metadata = read_json(output / 'run_metadata.json')
            self.assertEqual(metadata['state'], 'interrupted')
            self.assertEqual(metadata['attempts'][0]['returncode'], -signal.SIGINT)

    def test_normal_planning_holds_global_lock_and_all_stops_on_failure_or_signal(self):
        args = entrypoint.parser().parse_args(['--model', 'all', '--batch-size', '16'])

        def planned(_args, model):
            with (entrypoint.PROJECT / 'artifacts/train_model.lock').open('a+') as contender:
                with self.assertRaises(BlockingIOError):
                    fcntl.flock(contender, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return {'model': model}

        with patch.object(entrypoint, 'make_plan', side_effect=planned), \
                patch.object(entrypoint, 'run_one', return_value=7) as launched:
            self.assertEqual(entrypoint.execute(args), 7)
            self.assertEqual(launched.call_count, 1)

        def completed_then_signaled(_plan, _resume, state):
            state['signum'] = signal.SIGTERM
            return 0  # A successful child does not clear an invocation interruption.

        with patch.object(entrypoint, 'make_plan', side_effect=planned), \
                patch.object(entrypoint, 'run_one', side_effect=completed_then_signaled) as launched:
            self.assertEqual(entrypoint.execute(args), 143)
            self.assertEqual(launched.call_count, 1)

    def test_signal_before_popen_records_interruption_and_launches_no_child(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            features = synthetic_cache(root / 'fixture')
            args = entrypoint.parser().parse_args(['--model', 'frame', '--batch-size', '1',
                                                   '--features', str(features), '--output', str(root / 'canceled'),
                                                   '--device', 'cpu'])
            plan = entrypoint.make_plan(args, 'frame')
            with contextlib.redirect_stdout(io.StringIO()), patch.object(entrypoint.subprocess, 'Popen') as launched:
                self.assertEqual(entrypoint.run_one(plan, interrupt_state={'signum': signal.SIGINT, 'process': None}), 130)
            launched.assert_not_called()
            metadata = read_json(Path(plan['run']) / 'run_metadata.json')
            self.assertEqual(metadata['state'], 'interrupted')
            self.assertEqual(metadata['attempts'][0]['signal'], signal.SIGINT)


if __name__ == '__main__':
    unittest.main()
