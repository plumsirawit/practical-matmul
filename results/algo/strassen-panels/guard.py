"""Run a research command with a wall-clock deadline and laptop headroom."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import time


def available_mib():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) // 1024
    raise RuntimeError("MemAvailable is unavailable")


def readable(path):
    try:
        return path.read_text().strip()
    except OSError:
        return None


def sample_paths():
    gpu = Path("/sys/class/drm/renderD128/device/tile0/gt0/freq0")
    cpu_temperature = next((p / "temp" for p in Path("/sys/class/thermal").glob("thermal_zone*")
                            if readable(p / "type") == "x86_pkg_temp"), None)
    paths = {"gpu_actual_mhz": gpu / "act_freq", "gpu_requested_mhz": gpu / "cur_freq",
             "gpu_throttle_reasons": gpu / "throttle" / "reasons"}
    if cpu_temperature:
        paths["cpu_package_millicelsius"] = cpu_temperature
    return paths


def terminate(job):
    try:
        os.killpg(job.pid, signal.SIGTERM)
        job.wait(timeout=3)
    except subprocess.TimeoutExpired:
        os.killpg(job.pid, signal.SIGKILL)
        job.wait()
    except ProcessLookupError:
        job.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deadline", required=True, type=int, help="absolute Unix timestamp")
    parser.add_argument("--admit-mib", required=True, type=int, help="expected upper bound for this command")
    parser.add_argument("--telemetry", type=Path, help="append sampled GPU frequency and CPU temperature")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command or args.admit_mib < 0:
        parser.error("a command and a nonnegative memory reservation are required")
    cpus = sorted(os.sched_getaffinity(0))
    if len(cpus) < 2:
        parser.error("the guard needs at least two CPUs in its initial affinity")
    reserve_mib = 2048
    margin_mib = 256
    minimum = available_mib()
    print(f"guard admit_mib={args.admit_mib} available_mib={minimum} "
          f"deadline_epoch={args.deadline} allowed_cpus={cpus[:-1]} spare_cpu={cpus[-1]}", flush=True)
    if minimum < reserve_mib + margin_mib + args.admit_mib or time.time() >= args.deadline:
        print("guard refused admission", flush=True)
        return 75
    os.sched_setaffinity(0, cpus[:-1])
    os.nice(5)
    paths = sample_paths() if args.telemetry else {}
    reason = ""

    def stop(signum, _frame):
        nonlocal reason
        reason = signal.Signals(signum).name

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    next_sample = 0
    job = subprocess.Popen(command, start_new_session=True)
    try:
        while job.poll() is None:
            current = available_mib()
            minimum = min(minimum, current)
            now = time.time()
            if args.telemetry and now >= next_sample:
                with args.telemetry.open("a") as output:
                    output.write(json.dumps({"epoch": now, "available_mib": current,
                                             **{name: readable(path) for name, path in paths.items()}}) + "\n")
                next_sample = now + 1
            if not reason and minimum < reserve_mib + margin_mib:
                reason = "memory headroom"
            if not reason and now >= args.deadline:
                reason = "deadline"
            if reason:
                print(f"guard stopping for {reason}", flush=True)
                break
            time.sleep(0.5)
    finally:
        if job.poll() is None:
            terminate(job)
    print(f"guard min_available_mib={min(minimum, available_mib())} exit={job.returncode}", flush=True)
    return 75 if reason else job.returncode


if __name__ == "__main__":
    raise SystemExit(main())
