"""Separate cold autotuning/JIT costs from warm recurrent forward/backward runtime."""
import argparse
import time

import torch

from poultry.common import provenance, tree_map, write_json
from poultry.evaluation.inference import load_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="runs/calibration/mamba2/best.pt")
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--output", default="artifacts/environment/mamba_warm_training_profile.json")
    args = parser.parse_args()
    torch.set_num_threads(1)
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model, checkpoint = load_checkpoint(args.checkpoint, "cuda",
                                        backend=saved["model_config"]["backend"])
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003, weight_decay=0.01)
    state = None
    durations = []

    def iteration(length, reset):
        nonlocal state
        if reset:
            state = None
        x = torch.randn(1, length, checkpoint["input_dim"], device="cuda")
        target = torch.randint(len(checkpoint["label_schema"]["actions"]), (length,), device="cuda")
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.profiler.record_function("diagnostic_forward"):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                output, state = model(x, state, return_state=True)
                loss = torch.nn.functional.cross_entropy(output["actions"][0], target)
        with torch.profiler.record_function("diagnostic_backward"):
            loss.backward()
        state = tree_map(lambda tensor: tensor.detach(), state)
        with torch.profiler.record_function("diagnostic_optimizer"):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
        torch.cuda.synchronize()
        return time.perf_counter() - start

    for index in range(args.iterations):
        duration = iteration(256, index in (0, 10))
        durations.append(duration)
        print("mamba train iteration", index, duration, flush=True)
    tails = []
    for length in (20, 38, 79, 46, 244):
        for repeat in range(2):
            duration = iteration(length, True)
            tails.append({"length": length, "repeat": repeat, "seconds": duration})
            print("tail", length, repeat, duration, flush=True)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                           torch.profiler.ProfilerActivity.CUDA],
                                record_shapes=True) as profile:
        for _ in range(5):
            iteration(256, False)
    trace = args.output.removesuffix(".json") + ".trace.json"
    profile.export_chrome_trace(trace)
    events = []
    for event in profile.key_averages():
        events.append({"name": event.key, "calls": event.count,
                       "self_cpu_us": event.self_cpu_time_total,
                       "cpu_us": event.cpu_time_total,
                       "self_device_us": event.self_device_time_total,
                       "device_us": event.device_time_total})
    payload = {"purpose": "Synthetic train-step diagnostic with real calibration architecture",
               "contention_note": "Shared GPU with decoder extraction/other diagnostics; not isolated systems timing",
               "model": model.description(), "input_dim": checkpoint["input_dim"],
               "batch_size": 1, "chunk_steps": 256, "amp": "bfloat16",
               "optimizer_note": "AdamW step per diagnostic chunk; research optimizer updates per full sequence",
               "iteration_seconds": durations, "tail_measurements": tails,
               "warm_frames_per_second": 256 / (sum(durations[-5:]) / 5),
               "cpu_events": sorted(events, key=lambda row: row["self_cpu_us"], reverse=True)[:30],
               "device_events": sorted(events, key=lambda row: row["self_device_us"], reverse=True)[:30],
               "trace_file": trace, "provenance": provenance()}
    write_json(args.output, payload)
    print("warm diagnostic FPS", payload["warm_frames_per_second"], flush=True)


if __name__ == "__main__":
    main()
