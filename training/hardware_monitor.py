"""Hardware, memory, thermal, and safety monitoring utilities (Windows + CUDA).

Uses standard-library Win32 APIs via ctypes and ``nvidia-smi`` without adding
external package dependencies.
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch


def parse_proc_stat_cpu_totals(stat_text: str) -> tuple[int, int] | None:
    """Parse Linux ``/proc/stat`` aggregate CPU jiffies into ``(idle, total)``."""
    for line in stat_text.splitlines():
        if line.startswith("cpu "):
            vals = [int(tok) for tok in line.split()[1:] if tok.isdigit()]
            if len(vals) >= 4:
                idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
                return idle, sum(vals)
    return None


def parse_proc_meminfo(meminfo_text: str) -> dict[str, float]:
    """Parse Linux ``/proc/meminfo`` into ``ram_total_mb``, ``ram_used_mb``, ``ram_pct``."""
    kb: dict[str, int] = {}
    for line in meminfo_text.splitlines():
        parts = line.split(":")
        if len(parts) != 2:
            continue
        toks = parts[1].strip().split()
        if toks and toks[0].isdigit():
            kb[parts[0].strip()] = int(toks[0])
    total_kb = kb.get("MemTotal", 0)
    avail_kb = kb.get("MemAvailable", kb.get("MemFree", 0))
    if total_kb <= 0:
        return {"ram_used_mb": 0.0, "ram_total_mb": 0.0, "ram_pct": 0.0}
    used_kb = max(0, total_kb - avail_kb)
    return {
        "ram_total_mb": round(total_kb / 1024.0, 1),
        "ram_used_mb": round(used_kb / 1024.0, 1),
        "ram_pct": round((used_kb / total_kb) * 100.0, 1),
    }


def parse_proc_status_rss_mb(status_text: str) -> float:
    """Parse ``VmRSS`` from Linux ``/proc/self/status`` in MB."""
    for line in status_text.splitlines():
        if line.startswith("VmRSS:"):
            toks = line.split()
            if len(toks) >= 2 and toks[1].isdigit():
                return round(int(toks[1]) / 1024.0, 1)
    return 0.0


class _FILETIME(ctypes.Structure):
    _fields_ = [("dwLowDateTime", wt.DWORD), ("dwHighDateTime", wt.DWORD)]


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", wt.DWORD),
        ("dwMemoryLoad", wt.DWORD),
        ("ullTotalPhys", ctypes.c_uint64),
        ("ullAvailPhys", ctypes.c_uint64),
        ("ullTotalPageFile", ctypes.c_uint64),
        ("ullAvailPageFile", ctypes.c_uint64),
        ("ullTotalVirtual", ctypes.c_uint64),
        ("ullAvailVirtual", ctypes.c_uint64),
        ("ullAvailExtendedVirtual", ctypes.c_uint64),
    ]


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", wt.DWORD),
        ("PageFaultCount", wt.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def _ft_to_int(ft: _FILETIME) -> int:
    return (int(ft.dwHighDateTime) << 32) | int(ft.dwLowDateTime)


@dataclass(frozen=True)
class SafetyLimits:
    """Configurable hardware safety cutoffs for unattended runs."""

    max_gpu_temp_c: float = 88.0
    max_ram_pct: float = 92.0
    max_vram_mb: float = 7600.0
    max_consecutive_errors: int = 3


class HardwareMonitor:
    """Polls CPU%, RAM MB/%, process RSS MB, GPU%, GPU temp, and VRAM."""

    def __init__(self, limits: SafetyLimits | None = None) -> None:
        self.limits = limits or SafetyLimits()
        self._prev_sys_idle: int | None = None
        self._prev_sys_kern: int | None = None
        self._prev_sys_user: int | None = None
        self._prev_proc_idle: int | None = None
        self._prev_proc_total: int | None = None
        self._kernel32 = getattr(ctypes, "windll", None)
        self._kernel32 = self._kernel32.kernel32 if self._kernel32 is not None else None
        self._psapi = getattr(ctypes, "windll", None)
        self._psapi = self._psapi.psapi if self._psapi is not None else None
        # Prime baseline CPU counter
        self._sample_cpu_pct()

    def _sample_cpu_pct(self) -> float:
        if self._kernel32 is None:
            proc_stat = Path("/proc/stat")
            if not proc_stat.is_file():
                return 0.0
            parsed = parse_proc_stat_cpu_totals(proc_stat.read_text(encoding="utf-8", errors="replace"))
            if parsed is None:
                return 0.0
            cur_idle, cur_total = parsed
            if self._prev_proc_idle is None or self._prev_proc_total is None:
                self._prev_proc_idle, self._prev_proc_total = cur_idle, cur_total
                return 0.0
            d_idle = max(0, cur_idle - self._prev_proc_idle)
            d_total = max(0, cur_total - self._prev_proc_total)
            self._prev_proc_idle, self._prev_proc_total = cur_idle, cur_total
            if d_total <= 0:
                return 0.0
            return round(min(100.0, max(0.0, ((d_total - d_idle) / d_total) * 100.0)), 1)
        idle, kern, user = _FILETIME(), _FILETIME(), _FILETIME()
        ok = self._kernel32.GetSystemTimes(
            ctypes.byref(idle), ctypes.byref(kern), ctypes.byref(user),
        )
        if not ok:
            return 0.0
        cur_idle = _ft_to_int(idle)
        cur_kern = _ft_to_int(kern)
        cur_user = _ft_to_int(user)
        if self._prev_sys_idle is None:
            self._prev_sys_idle, self._prev_sys_kern, self._prev_sys_user = (
                cur_idle,
                cur_kern,
                cur_user,
            )
            return 0.0
        d_idle = max(0, cur_idle - self._prev_sys_idle)
        d_kern = max(0, cur_kern - (self._prev_sys_kern or cur_kern))
        d_user = max(0, cur_user - (self._prev_sys_user or cur_user))
        self._prev_sys_idle, self._prev_sys_kern, self._prev_sys_user = (
            cur_idle,
            cur_kern,
            cur_user,
        )
        total = d_kern + d_user
        if total <= 0:
            return 0.0
        busy = max(0, total - d_idle)
        return round(min(100.0, (busy / total) * 100.0), 1)

    def _sample_ram(self) -> dict[str, float]:
        out = {
            "ram_used_mb": 0.0,
            "ram_total_mb": 0.0,
            "ram_pct": 0.0,
            "process_rss_mb": 0.0,
        }
        if self._kernel32 is not None:
            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if self._kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                total_mb = stat.ullTotalPhys / (1024.0 * 1024.0)
                avail_mb = stat.ullAvailPhys / (1024.0 * 1024.0)
                out["ram_total_mb"] = round(total_mb, 1)
                out["ram_used_mb"] = round(total_mb - avail_mb, 1)
                out["ram_pct"] = round(float(stat.dwMemoryLoad), 1)

            if self._psapi is not None:
                self._kernel32.GetCurrentProcess.restype = wt.HANDLE
                self._psapi.GetProcessMemoryInfo.argtypes = [
                    wt.HANDLE,
                    ctypes.POINTER(_PROCESS_MEMORY_COUNTERS),
                    wt.DWORD,
                ]
                self._psapi.GetProcessMemoryInfo.restype = wt.BOOL
                pmc = _PROCESS_MEMORY_COUNTERS()
                pmc.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
                proc = self._kernel32.GetCurrentProcess()
                if self._psapi.GetProcessMemoryInfo(proc, ctypes.byref(pmc), pmc.cb):
                    out["process_rss_mb"] = round(pmc.WorkingSetSize / (1024.0 * 1024.0), 1)
        else:
            meminfo = Path("/proc/meminfo")
            if meminfo.is_file():
                out.update(parse_proc_meminfo(meminfo.read_text(encoding="utf-8", errors="replace")))
            proc_status = Path("/proc/self/status")
            if proc_status.is_file():
                out["process_rss_mb"] = parse_proc_status_rss_mb(
                    proc_status.read_text(encoding="utf-8", errors="replace")
                )
        return out

    @staticmethod
    def _sample_gpu() -> dict[str, float]:
        out: dict[str, float] = {
            "gpu_util_pct": 0.0,
            "gpu_temp_c": 0.0,
            "vram_used_mb": 0.0,
            "vram_total_mb": 0.0,
            "torch_alloc_mb": 0.0,
            "torch_peak_mb": 0.0,
        }
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            out["torch_alloc_mb"] = round(torch.cuda.memory_allocated() / 1024**2, 1)
            out["torch_peak_mb"] = round(torch.cuda.max_memory_allocated() / 1024**2, 1)
        try:
            proc = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=utilization.gpu,temperature.gpu,memory.used,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=3,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                first_line = proc.stdout.strip().splitlines()[0]
                parts = [p.strip() for p in first_line.split(",")]
                if len(parts) >= 4:
                    out["gpu_util_pct"] = float(parts[0])
                    out["gpu_temp_c"] = float(parts[1])
                    out["vram_used_mb"] = float(parts[2])
                    out["vram_total_mb"] = float(parts[3])
        except (OSError, subprocess.TimeoutExpired, ValueError):
            pass
        return out

    def sample(self) -> dict[str, float]:
        """Collect one complete system + GPU telemetry snapshot."""
        snap = {"timestamp_s": round(time.time(), 3), "cpu_pct": self._sample_cpu_pct()}
        snap.update(self._sample_ram())
        snap.update(self._sample_gpu())
        return snap

    def check_safety(self, snap: dict[str, float]) -> str | None:
        """Return a descriptive warning string if any configured limit is exceeded."""
        lim = self.limits
        if snap["gpu_temp_c"] > 0.0 and snap["gpu_temp_c"] >= lim.max_gpu_temp_c:
            return (
                f"GPU temperature {snap['gpu_temp_c']:.1f}C reached safety limit "
                f"({lim.max_gpu_temp_c:.1f}C)"
            )
        if snap["ram_pct"] > 0.0 and snap["ram_pct"] >= lim.max_ram_pct:
            return f"System RAM load {snap['ram_pct']:.1f}% reached safety limit ({lim.max_ram_pct:.1f}%)"
        if snap["vram_used_mb"] > 0.0 and snap["vram_used_mb"] >= lim.max_vram_mb:
            return (
                f"GPU VRAM used {snap['vram_used_mb']:.1f} MB reached safety limit "
                f"({lim.max_vram_mb:.1f} MB)"
            )
        return None

    def metadata(self) -> dict:
        return {"safety_limits": asdict(self.limits)}
