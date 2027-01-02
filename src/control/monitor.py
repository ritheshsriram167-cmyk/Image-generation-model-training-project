"""Hardware monitor: GPU %, GPU mem, CPU %, disk free, and Kaggle session countdown."""
import os
import subprocess
import threading
import time
from pathlib import Path

from src.config import core_plan, cpu_quota, free_disk_gb, is_kaggle


class HardwareMonitor:
    def __init__(self, scratch_dir: Path, max_hours: float = 0.0, stop_margin_minutes: float = 15.0):
        self.scratch_dir = scratch_dir
        self.started_at = time.monotonic()
        self.max_seconds = max(0.0, max_hours * 3600.0)
        self.margin_seconds = max(0.0, stop_margin_minutes * 60.0)
        self._last_poll = 0.0
        self._lock = threading.Lock()
        self._sampling = threading.Lock()
        self._gpu_util: list[int] | None = None
        self._gpu_mem: list[float] = [0.0, 0.0]
        self._gpu_mem_util: list[int] = []
        self._gpu_power_w: list[float] = []
        self._gpu_clock_mhz: list[int] = []
        self._gpu_clock_max_mhz: list[int] = []
        self._gpu_throttle: list[str] = []
        self._cpu_pct: float = 0.0
        self._prev_cpu: tuple[int, int] | None = None
        self._prev_usage: tuple[float, float] | None = None

    def _sample_gpu(self) -> None:
        ext_fields = "utilization.gpu,utilization.memory,memory.used,power.draw,clocks.sm,clocks.max.sm,clocks_event_reasons.active"
        try:
            raw = subprocess.check_output(
                ["nvidia-smi", f"--query-gpu={ext_fields}", "--format=csv,noheader,nounits"],
                timeout=2,
                text=True,
                stderr=subprocess.DEVNULL,
            )
            utils, mems, mem_utils, powers, clocks, clocks_max, throttles = [], [], [], [], [], [], []
            for line in raw.strip().splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) < 7:
                    continue
                utils.append(int(float(parts[0])))
                mem_utils.append(int(float(parts[1])) if parts[1] not in ("", "N/A", "[N/A]") else 0)
                mems.append(round(float(parts[2]) / 1024.0, 2))
                powers.append(round(float(parts[3]), 1) if parts[3] not in ("", "N/A", "[N/A]") else 0.0)
                clocks.append(int(float(parts[4])) if parts[4] not in ("", "N/A", "[N/A]") else 0)
                clocks_max.append(int(float(parts[5])) if parts[5] not in ("", "N/A", "[N/A]") else 0)
                throttles.append(parts[6] if parts[6] not in ("", "N/A", "[N/A]", "0x0000000000000000", "None") else "")
            if utils:
                with self._lock:
                    self._gpu_util = utils
                    self._gpu_mem = mems
                    self._gpu_mem_util = mem_utils
                    self._gpu_power_w = powers
                    self._gpu_clock_mhz = clocks
                    self._gpu_clock_max_mhz = clocks_max
                    self._gpu_throttle = throttles
                return
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
        try:
            raw = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                timeout=2,
                text=True,
                stderr=subprocess.DEVNULL,
            )
            utils, mems = [], []
            for line in raw.strip().splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 2:
                    utils.append(int(float(parts[0])))
                    mems.append(round(float(parts[1]) / 1024.0, 2))
            if utils:
                with self._lock:
                    self._gpu_util = utils
                    self._gpu_mem = mems
                    self._gpu_mem_util = []
                    self._gpu_power_w = []
                    self._gpu_clock_mhz = []
                    self._gpu_clock_max_mhz = []
                    self._gpu_throttle = []
        except (OSError, ValueError, subprocess.SubprocessError):
            with self._lock:
                self._gpu_util = None

    def _sample_container_cpu(self) -> bool:
        # /proc/stat may cover the entire host rather than the notebook's CPU allocation.
        quota = cpu_quota()
        if quota is None and not is_kaggle():
            return False
        root = Path("/sys/fs/cgroup")
        try:
            stats = dict(line.split() for line in (root / "cpu.stat").read_text().splitlines())
            seconds = int(stats["usage_usec"]) / 1_000_000
        except (OSError, KeyError, ValueError):
            try:
                seconds = int((root / "cpuacct/cpuacct.usage").read_text()) / 1_000_000_000
            except (OSError, ValueError):
                return False
        now = time.monotonic()
        previous = self._prev_usage
        self._prev_usage = now, seconds
        if previous and now > previous[0] and seconds >= previous[1]:
            available = core_plan()["total"]
            capacity = min(available, quota or available)
            usage = (seconds - previous[1]) / ((now - previous[0]) * capacity)
            with self._lock:
                self._cpu_pct = round(min(100.0, 100.0 * usage), 1)
        return True

    def _sample_cpu(self) -> None:
        if os.name == "posix" and self._sample_container_cpu():
            return
        if os.name == "nt":
            import ctypes
            idle, kernel, user = (ctypes.c_ulonglong() for _ in range(3))
            if ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle),ctypes.byref(kernel),ctypes.byref(user)):
                total = kernel.value + user.value
                if self._prev_cpu is not None:
                    delta = total - self._prev_cpu[0]
                    if delta > 0:
                        with self._lock:
                            self._cpu_pct = round(100 * (1-(idle.value-self._prev_cpu[1])/delta),1)
                self._prev_cpu = total,idle.value
                return
        stat_file = Path("/proc/stat")
        if stat_file.is_file():
            try:
                first = stat_file.read_text(encoding="utf8").splitlines()[0].split()[1:]
                nums = [int(v) for v in first[:8]]
                idle = nums[3] + (nums[4] if len(nums) > 4 else 0)
                total = sum(nums)
                if self._prev_cpu is not None:
                    d_total = total - self._prev_cpu[0]
                    d_idle = idle - self._prev_cpu[1]
                    if d_total > 0:
                        with self._lock:
                            self._cpu_pct = round(100.0 * (d_total - d_idle) / d_total, 1)
                self._prev_cpu = (total, idle)
                return
            except (OSError, ValueError, IndexError):
                pass
        try:
            load = os.getloadavg()[0]
            with self._lock:
                self._cpu_pct = round(min(100.0, 100.0 * load / max(1, core_plan()["total"])), 1)
        except (AttributeError, OSError):
            with self._lock:
                self._cpu_pct = 0.0

    def _refresh(self):
        try:
            self._sample_cpu()
            self._sample_gpu()
        finally:
            self._sampling.release()

    def snapshot(self) -> dict:
        now = time.monotonic()
        with self._lock:
            due = (now - self._last_poll >= 3.0 or not self._last_poll)
        if due and self._sampling.acquire(False):
            with self._lock:
                self._last_poll = now
            try:
                threading.Thread(target=self._refresh, daemon=True).start()
            except BaseException:
                self._sampling.release()
                raise
        elapsed = now - self.started_at
        remaining = max(0.0, self.max_seconds - self.margin_seconds - elapsed) if self.max_seconds > 0 else None
        free_gb = round(free_disk_gb(self.scratch_dir), 2)
        with self._lock:
            gpu_util = list(self._gpu_util) if self._gpu_util is not None else None
            gpu_mem = list(self._gpu_mem)
            gpu_mem_util = list(self._gpu_mem_util)
            gpu_power_w = list(self._gpu_power_w)
            gpu_clock_mhz = list(self._gpu_clock_mhz)
            gpu_clock_max_mhz = list(self._gpu_clock_max_mhz)
            gpu_throttle = list(self._gpu_throttle)
            cpu_pct = self._cpu_pct
        return {
            "gpu": gpu_util,
            "gpu_mem": gpu_mem,
            "gpu_mem_util": gpu_mem_util,
            "gpu_power_w": gpu_power_w,
            "gpu_clock_mhz": gpu_clock_mhz,
            "gpu_clock_max_mhz": gpu_clock_max_mhz,
            "gpu_throttle": gpu_throttle,
            "cpu_pct": cpu_pct,
            "free_gb": free_gb,
            "session_elapsed_s": round(elapsed),
            "session_remaining_s": round(remaining) if remaining is not None else None,
            "session_ending": (remaining is not None and remaining <= 0),
        }

    @staticmethod
    def bottleneck(
        gpu: list[int] | None,
        data_wait_pct: float,
        cpu_pct: float,
        free_gb: float,
        stage: str,
        *,
        gpu_mem_util: list[int] | None = None,
        gpu_power_w: list[float] | None = None,
        gpu_throttle: list[str] | None = None,
    ) -> str:
        if free_gb < 2.0:
            return "low disk (<2 GiB)"
        if stage in ("processing", "training") and data_wait_pct >= 15.0:
            return "data loading / CPU I/O"
        if stage in ("processing", "training") and gpu_throttle and any(t and t not in ("0x0000000000000000", "None") for t in gpu_throttle):
            if any("Thermal" in t or "Power" in t or "SW_Power" in t for t in gpu_throttle):
                return "GPU power / thermal throttle"
        if stage in ("processing", "training") and gpu and min(gpu) < 50:
            return "GPU under-utilized" if cpu_pct < 80 else "CPU-bound preprocessing"
        if stage in ("processing", "training") and gpu and min(gpu) >= 80:
            low_bw = bool(gpu_mem_util) and max(gpu_mem_util) < 20
            low_pwr = bool(gpu_power_w) and max(gpu_power_w) < 35.0
            if low_bw and low_pwr:
                return "low Tensor/BW intensity (small batch or FP32 launch-bound)"
        return ""
