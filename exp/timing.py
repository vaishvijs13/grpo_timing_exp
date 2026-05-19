import subprocess
import threading
import time
import math
import torch


class GPUUtilPoller:
    def __init__(self, interval: float = 0.1):
        self.interval = interval
        self._samples: list[float] = []
        self._running = False
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._samples = []
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> float:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if not self._samples:
            return math.nan
        valid = [s for s in self._samples if not math.isnan(s)]
        return sum(valid) / len(valid) if valid else math.nan

    def _run(self) -> None:
        while self._running:
            try:
                raw = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                    stderr=subprocess.DEVNULL,
                    timeout=0.5,
                )
                val = float(raw.decode().strip().split("\n")[0])
                self._samples.append(val)
            except Exception:
                self._samples.append(math.nan)
            time.sleep(self.interval)


class PhaseTimer:
    def __init__(self, poll_gpu: bool = True):
        self._poll_gpu = poll_gpu
        self._poller = GPUUtilPoller() if poll_gpu else None
        self.elapsed: float = math.nan
        self.gpu_util: float = math.nan

    def __enter__(self) -> "PhaseTimer":
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        if self._poller is not None:
            self._poller.start()
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *_) -> None:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.elapsed = time.perf_counter() - self._t0
        if self._poller is not None:
            self.gpu_util = self._poller.stop()
