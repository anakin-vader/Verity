"""Bounded evidence reads and atomic replacements compatible with Windows.

Status readers share deletion so they do not prevent another process atomically
publishing the next snapshot. Bounded opening retries tolerate transient Windows
sharing/lock violations; other read errors surface immediately. Replacement
retries tolerate short-lived readers outside our control.
These helpers never truncate or remove the last committed status document.
"""
from __future__ import annotations

from contextlib import contextmanager
import math
import os
from pathlib import Path
import time


def _open_shared_read_once(path):
    """Open one snapshot; the caller owns and closes the returned stream."""
    path=Path(path)
    if os.name!='nt':
        return path.open('rb')
    import ctypes
    from ctypes import wintypes
    import msvcrt
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.CreateFileW.argtypes=(wintypes.LPCWSTR,wintypes.DWORD,wintypes.DWORD,
        wintypes.LPVOID,wintypes.DWORD,wintypes.DWORD,wintypes.HANDLE)
    kernel.CreateFileW.restype=wintypes.HANDLE
    kernel.CloseHandle.argtypes=(wintypes.HANDLE,)
    kernel.CloseHandle.restype=wintypes.BOOL
    # GENERIC_READ; all sharing rights; OPEN_EXISTING; FILE_ATTRIBUTE_NORMAL.
    handle=kernel.CreateFileW(str(path.resolve()),0x80000000,0x1|0x2|0x4,None,3,0x80,None)
    if handle==ctypes.c_void_p(-1).value:
        error=ctypes.WinError(ctypes.get_last_error())
        error.filename=str(path)
        raise error
    try:
        descriptor=msvcrt.open_osfhandle(handle,os.O_RDONLY|os.O_BINARY)
    except BaseException:
        kernel.CloseHandle(handle)
        raise
    try:
        return os.fdopen(descriptor,'rb')
    except BaseException:
        os.close(descriptor)
        raise


@contextmanager
def shared_read_stream(path, *, timeout_seconds=5., retry_seconds=.05):
    """Open with Windows read/write/delete sharing and bounded open retries.

    Only Windows sharing (32) and lock (33) violations are transient. Missing
    files, access denials and consumer/read errors are never hidden or retried.
    A successfully opened snapshot is yielded exactly once.
    """
    if not all(math.isfinite(value) for value in (timeout_seconds,retry_seconds)) or timeout_seconds<0 or retry_seconds<=0:
        raise ValueError('Read retry bounds must be nonnegative/positive')
    deadline=time.monotonic()+timeout_seconds
    while True:
        try:
            stream=_open_shared_read_once(path)
            break
        except OSError as exc:
            if getattr(exc,'winerror',None) not in (32,33):
                raise
            remaining=deadline-time.monotonic()
            if remaining<=0:
                raise
            time.sleep(min(retry_seconds,remaining))
    with stream:
        yield stream


def read_bounded_bytes(path, *, max_bytes):
    if not isinstance(max_bytes,int) or isinstance(max_bytes,bool) or max_bytes<0:
        raise ValueError('Evidence read limit must be a nonnegative integer')
    if Path(path).stat().st_size>max_bytes:
        raise ValueError('Evidence file exceeds its bounded input limit')
    with shared_read_stream(path) as stream:
        if os.fstat(stream.fileno()).st_size>max_bytes:
            raise ValueError('Evidence file exceeds its bounded input limit')
        payload=stream.read(max_bytes+1)
    if len(payload)>max_bytes:
        raise ValueError('Evidence file exceeds its bounded input limit')
    return payload


def _replace_once(source, target):
    if os.name=='nt' and target.exists():
        import ctypes
        from ctypes import wintypes
        kernel=ctypes.WinDLL('kernel32',use_last_error=True)
        kernel.ReplaceFileW.argtypes=(wintypes.LPCWSTR,wintypes.LPCWSTR,wintypes.LPCWSTR,
            wintypes.DWORD,wintypes.LPVOID,wintypes.LPVOID)
        kernel.ReplaceFileW.restype=wintypes.BOOL
        # ReplaceFileW preserves the replaced file's metadata and, unlike
        # MoveFileExW/os.replace, accepts a shared-delete destination reader.
        # No backup, copy fallback, truncation or deletion is performed here.
        if not kernel.ReplaceFileW(str(target.resolve()),str(source.resolve()),None,0,None,None):
            raise ctypes.WinError(ctypes.get_last_error())
    else:
        source.replace(target)


def replace_with_retry(source, target, *, timeout_seconds=5., retry_seconds=.05):
    """Atomically replace a snapshot; leave old/pending files intact on failure."""
    source,target=Path(source),Path(target)
    if not all(math.isfinite(value) for value in (timeout_seconds,retry_seconds)) or timeout_seconds<0 or retry_seconds<=0:
        raise ValueError('Replacement retry bounds must be nonnegative/positive')
    deadline=time.monotonic()+timeout_seconds
    while True:
        try:
            _replace_once(source,target)
            return
        except PermissionError:
            remaining=deadline-time.monotonic()
            if remaining<=0:
                raise
            time.sleep(min(retry_seconds,remaining))
