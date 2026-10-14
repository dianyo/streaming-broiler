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
