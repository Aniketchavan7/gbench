# -*- coding: utf-8 -*-
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Cross-platform process-group and PID liveness helpers (POSIX + Windows)."""

from __future__ import annotations

import ctypes
import os
import signal
import subprocess
from typing import Any, Dict

_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_STILL_ACTIVE = 259
_ERROR_ACCESS_DENIED = 5


def new_process_group_kwargs() -> Dict[str, Any]:
    """Subprocess kwargs that place a child in its own process group/session."""
    if os.name == "nt":
        return {"creationflags": getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)}
    return {"start_new_session": True}


def get_process_group(pid: int) -> int:
    """Return the POSIX process group id for *pid*, or *pid* on Windows."""
    if hasattr(os, "getpgid"):
        try:
            return os.getpgid(pid)
        except (ProcessLookupError, PermissionError, OSError):
            return pid
    return pid


def pid_alive(pid: int) -> bool:
    """Return True if *pid* refers to a live process without crashing on Windows."""
    if pid <= 0:
        return False
    if os.name == "nt":
        kernel32 = getattr(ctypes, "windll", None)
        if kernel32 is None:
            return False
        k32 = kernel32.kernel32
        handle = k32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not handle:
            return ctypes.GetLastError() == _ERROR_ACCESS_DENIED
        try:
            exit_code = ctypes.c_ulong(0)
            if not k32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return False
            return exit_code.value == _STILL_ACTIVE
        finally:
            k32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def terminate_process_group(
    pgid: int,
    *,
    force: bool = False,
    proc: Any = None,
) -> None:
    """Send graceful termination or forceful kill to a child process tree/group."""
    if hasattr(os, "killpg"):
        sig = getattr(signal, "SIGKILL", signal.SIGTERM) if force else signal.SIGTERM
        try:
            os.killpg(int(pgid), sig)
            return
        except ProcessLookupError:
            return
        except OSError:
            pass

    if os.name == "nt":
        cmd = ["taskkill", "/T", "/PID", str(int(pgid))]
        if force:
            cmd.insert(1, "/F")
        try:
            subprocess.run(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10,
                check=False,
            )
            return
        except OSError:
            pass

    if proc is not None:
        sig = getattr(signal, "SIGKILL", signal.SIGTERM) if force else signal.SIGTERM
        try:
            if os.name != "nt" and hasattr(proc, "send_signal"):
                proc.send_signal(sig)
            elif force and hasattr(proc, "kill"):
                proc.kill()
            elif hasattr(proc, "terminate"):
                proc.terminate()
            elif hasattr(proc, "send_signal"):
                proc.send_signal(sig)
        except (ProcessLookupError, OSError, AttributeError):
            pass
