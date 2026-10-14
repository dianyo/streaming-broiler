# Manual seed-0 training

Run from the project directory with the existing environment. Choose the model and batch size explicitly:

```bash
.venv/bin/python scripts/train_model.py --model mamba2 --batch-size 16
```

You can also use the installed uv launcher with the existing environment:

```bash
.tools/uv run --no-sync python scripts/train_model.py --model mamba2 --batch-size 16
```

`--model` accepts `frame`, `tcn`, `transformer`, `mamba2`, or `gated_delta`. All use seed **0**, the original main model settings, 50 epochs and early-stopping patience 10. CUDA uses AMP. Mamba-2 uses `mamba_ssm`; Gated DeltaNet uses `fla`. Batch size counts complete bird sequences; the trainer keeps each sequence's temporal state separate and uses chunks for gradient truncation.

Fresh runs use the correctness-checked 256-observation validation chunks to reduce validation time. Every validation sequence is retained. Resume keeps the saved validation setting.

The default features are the SHA-verified local mirror `data/research_features_local_fp32`. When its manifest is absent, the script selects the canonical `data/remote/features_research_dinov2_fp32`. Set `--features PATH` to select another prepared feature cache.

Preview the resolved configuration, command and paths before launching:

```bash
.venv/bin/python scripts/train_model.py --model transformer --batch-size 16 --dry-run
```

A dry run prints JSON and creates no files. For all five models in one invocation, choose `all` explicitly:

```bash
.venv/bin/python scripts/train_model.py --model all --batch-size 16
```

The order is frame, TCN, Transformer, Mamba-2, Gated DeltaNet. Each subprocess finishes before the next starts; a failure stops the invocation. A global Linux `flock` at `artifacts/train_model.lock` also prevents two entrypoint invocations from training concurrently, even with different output directories. The lock file remains after release; the operating system's lock determines whether it is held.

## Outputs and live logs

Each model has its own directory:

```text
runs/manual/MODEL/
  resolved_config.json
  run_metadata.json
  train.log
  fit/
    best.pt
    last.pt
    history.json
    training_summary.json
    status.json
    events.jsonl
```

The script prints the absolute run, log and TensorBoard paths at startup. It combines child stdout and stderr, writes every line to `train.log`, and displays the same output in the console. Logging is built in: you do not need to add `2>&1` or `>train.log`. Resume appends a clearly marked attempt to that log. Follow it from another terminal:

```bash
tail -f runs/manual/mamba2/train.log
```

`run_metadata.json` records the command, batch size, attempts and exit codes; `fit/status.json` contains live epoch/chunk progress. `best.pt` is selected by validation; `last.pt` preserves the latest durable epoch for resume.

Tqdm bars show initial label loading, each training epoch's chunk progress (current batch, batch size, CE, rate and ETA), and validation/evaluation sequence progress. They refresh about every two seconds. The terminal displays updating bars; `train.log` stores newline-delimited snapshots so `tail -f` remains readable. No extra flags or redirection are needed.

TensorBoard event directories are unique per run under `artifacts/training/tensorboard/MODEL-seed0-TIMESTAMP-ID`; resume keeps the original identity and event directory. Start a viewer separately:

```bash
.venv/bin/python -m tensorboard.main \
  --logdir artifacts/training/tensorboard --host 127.0.0.1 --port 6007
```

Forward that port from your computer and open the local address:

```bash
ssh -N -L 6007:127.0.0.1:6007 root@86.38.238.51
```

Open `http://localhost:6007`. Training/validation curves and the trainer's memory/progress metrics appear as events are written.

## Resume and change the batch size

Use the same model and output directory. The trainer resumes `fit/last.pt` and retains the model, optimizer and completed-epoch history:

```bash
.venv/bin/python scripts/train_model.py --model mamba2 --batch-size 32 --resume
```

The batch remains at the requested value during each invocation. To change it, stop at a durable checkpoint and resume with another `--batch-size`. Ctrl+C forwards the signal to the child; completed epoch checkpoints remain available. Work in the currently unfinished epoch resumes from the last durable epoch. When the first epoch has not produced `last.pt`, choose a fresh output directory for another attempt.

Fresh training refuses an existing nonempty run directory. Choose another directory when starting a new run:

```bash
.venv/bin/python scripts/train_model.py --model tcn --batch-size 16 \
  --output runs/manual/tcn_trial2
```

For explicit `all`, `--output-root runs/manual/trial2` creates one subdirectory per model. Optional `--epochs`, `--patience` and `--device` override those settings. On resume, omitted epoch/patience flags retain the existing budget. A small CPU fixture can use `--model frame --features FIXTURE --batch-size 2 --epochs 2 --patience 0 --device cpu`.

Child errors and tracebacks are retained in the console/log, and the entrypoint returns the child's failure status. Inspect `train.log` before retrying a failed run.

## Overnight depth and recurrent-state sweep

The validation-only overnight sweep compares the current temporal configurations with eight-layer models near a shared 870k-parameter budget. It also varies Mamba-2 state dimension and Gated DeltaNet head geometry at roughly fixed model capacity. The core sweep uses batch size 16, seeds 0/1/2, 50 epochs and early-stopping patience 10. A seed-0 interval ablation adds stride-2 and stride-3 phase views for the four matched models, for 44 training runs in total:

```bash
nohup scripts/run_overnight_sweep.sh \
  > artifacts/overnight_capacity.nohup.log 2>&1 &
echo $!
```

Preview all configurations and parameter/state sizes without creating files or requiring a GPU:

```bash
scripts/run_overnight_sweep.sh --dry-run
```

Follow the launcher and inspect the continuously updated summary:

```bash
tail -f artifacts/overnight_capacity.nohup.log
column -s, -t < runs/overnight_capacity/summary.csv | less -S
```

The launcher verifies the feature cache and optimized recurrent kernels before training. Each run has its own `train.log`, resolved config, checkpoints and TensorBoard directory. Repeating the same command skips completed runs and resumes an interrupted run from `last.pt`. A recurrent shape that fails kernel parity is skipped. Other failed independent configurations are also recorded while the launcher continues; `sweep_status.json` gives the final status.

Use a fresh output path when changing any sweep argument. For a one-seed trial:

```bash
scripts/run_overnight_sweep.sh --seeds 0 \
  --output runs/overnight_capacity_seed0
```

This sweep never computes test metrics: model fitting uses the training split and checkpoint selection uses validation only. Because its default batch size is 16, compare depth-8 results with the `*_current` controls in the same sweep rather than the earlier batch-128 checkpoints.

The interval views implement the phases explicitly: stride 2 trains on `(x1,x3,x5,...)` and `(x2,x4,x6,...)`; stride 3 trains on all three offsets `(x1,x4,x7,...)`, `(x2,x5,x8,...)`, and `(x3,x6,x9,...)`. They reference the original feature files without copying them. Batch size is multiplied by the stride and `chunk_steps` is divided by the stride, keeping optimizer updates and the TBPTT horizon in seconds approximately aligned with the 5 FPS control. The default interval stage is exploratory seed 0; rerun it with all seeds in a fresh output only after choosing which interval warrants confirmation:

```bash
scripts/run_overnight_sweep.sh --interval-seeds 0 1 2 \
  --stages interval \
  --output runs/overnight_capacity_all_interval_seeds
```

Pooling all offsets preserves every labelled observation while testing a larger time gap inside each state stream. It does not reduce the total observations processed. A deployment that emits at the original 5 FPS would maintain one state per phase; a true lower-compute 2.5/1.67 FPS experiment would predeclare and evaluate one offset instead.
