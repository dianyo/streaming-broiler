#!/usr/bin/env python3
"""Run a profiling command while capturing timestamped tegrastats board power."""

import argparse
import json
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--rail",
        default="VDD_IN",
        help="Explicit tegrastats rail; VDD_IN is total board input when available",
    )
    p.add_argument("--interval-ms", type=int, default=100)
    p.add_argument("command", nargs=argparse.REMAINDER)
    args = p.parse_args()
    command = args.command[1:] if args.command and args.command[0] == "--" else args.command
    if not command or not shutil.which("tegrastats"):
        p.error("A profiling command and installed tegrastats are required")
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    process = subprocess.Popen(
        ["tegrastats", "--interval", str(args.interval_ms)], stdout=subprocess.PIPE, text=True
    )
    pattern = re.compile(r"\b" + re.escape(args.rail) + r"\s+(\d+(?:\.\d+)?)(mW|W)?/")

    def record():
        with args.output.open("w") as f:
            for line in process.stdout:
                match = pattern.search(line)
                if match:
                    value = float(match[1]) / (1000 if match[2] in (None, "mW") else 1)
                    f.write(
                        json.dumps({"timestamp": time.time(), "watts": value, "rail": args.rail})
                        + "\n"
                    )
                    f.flush()

    thread = threading.Thread(target=record, daemon=True)
    thread.start()
    try:
        time.sleep(args.interval_ms / 1000 * 2)
        result = subprocess.run(command)
        time.sleep(args.interval_ms / 1000 * 2)
    finally:
        process.terminate()
        process.wait(timeout=10)
        thread.join(timeout=10)
    raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
