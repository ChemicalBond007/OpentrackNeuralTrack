#!/usr/bin/env python3
"""Subprocess Windows ML 2.x Execution Provider resolver and ORT registration helper.

Why this runs in a separate subprocess:
1. Microsoft and AMD Windows ML 2.x Python documentation note that importing
   `winrt.runtime` / `winui3.*` in the same process as `onnxruntime` can break
   execution provider registration.
2. Calling `ExecutionProvider.try_register()` or `ExecutionProviderCatalog.register_certified_async()`
   in Python registers providers into the native C++ WinML ORT environment rather
   than Python's `onnxruntime` module environment. Instead, Python callers must
   resolve `(provider.name, provider.library_path)` in a worker process and call
   `ort.register_execution_provider_library(name, path)` in the ORT process.

CLI JSON contract (stdout):
Prints a JSON object mapping each matched EP name to its metadata dictionary:
{
  "VitisAIExecutionProvider": {
    "name": "VitisAIExecutionProvider",
    "path": "C:\\Program Files\\WindowsApps\\...\\onnxruntime_vitisai_ep.dll",
    "library_path": "C:\\Program Files\\WindowsApps\\...\\onnxruntime_vitisai_ep.dll",
    "state": "Ready",
    "raw_ready_state": "READY",
    "initial_state": "NotReady",
    "ready": true,
    "certification": "Certified",
    "ensure_status": "Success",
    "extended_error": 0,
    "diagnostic_text": "",
    "version": "2.1000.81.0",
    "package_full_name": "...",
    "package_family_name": "..."
  }
}
All diagnostic messages are written strictly to stderr so stdout remains valid JSON.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
import ctypes
from ctypes import wintypes
import json
import os
import stat
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence

CERTIFIED_NPU_PROVIDERS: tuple[str, ...] = (
    "VitisAIExecutionProvider",
    "OpenVINOExecutionProvider",
    "QNNExecutionProvider",
)

_READY_STATE_LABELS: dict[str, str] = {
    "READY": "Ready",
    "NOT_READY": "NotReady",
    "NOT_PRESENT": "NotPresent",
}

_CERTIFICATION_LABELS: dict[str, str] = {
    "CERTIFIED": "Certified",
    "UNCERTIFIED": "Uncertified",
    "UNKNOWN": "Unknown",
}

_ENSURE_STATUS_LABELS: dict[str, str] = {
    "SUCCESS": "Success",
    "FAILURE": "Failure",
    "IN_PROGRESS": "InProgress",
}

# Track registered EP libraries in the parent ORT process for idempotency.
_REGISTERED_EP_LIBRARIES: dict[str, str] = {}

_MOUNT_POINT = 0xA0000003
_GET_REPARSE_POINT = 0x000900A8
_SET_REPARSE_POINT = 0x000900A4
_NT_PREFIX = "\\??\\"
_REPARSE_HEADER = struct.Struct("<IHHHHHH")


class _JunctionApi:
    def __init__(self):
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)

        def bind(name, result, *args):
            function = getattr(kernel, name)
            function.restype, function.argtypes = result, args
            return function

        dword, string, handle = wintypes.DWORD, wintypes.LPWSTR, wintypes.HANDLE
        boolean, pointer = wintypes.BOOL, wintypes.LPVOID
        self.short_path = bind("GetShortPathNameW", dword, string, string, dword)
        self.open_file = bind("CreateFileW", handle, string, dword, dword, pointer,
                              dword, dword, handle)
        self.close = bind("CloseHandle", boolean, handle)
        self.remove_dir = bind("RemoveDirectoryW", boolean, string)
        self.ioctl = bind("DeviceIoControl", boolean, handle, dword, pointer, dword,
                          pointer, dword, ctypes.POINTER(dword), pointer)

    def has_short_path(self, path):
        buffer = ctypes.create_unicode_buffer(32768)
        size = self.short_path(str(path), buffer, len(buffer))
        return 0 < size < len(buffer) and " " not in buffer.value

    @contextmanager
    def open(self, path, *, access=0, share=7, disposition=3, flags=0x02200000):
        handle = self.open_file(str(path), access, share, None, disposition, flags, None)
        if handle == ctypes.c_void_p(-1).value:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            yield handle
        finally:
            self.close(handle)

    def read_target(self, link):
        data, size = ctypes.create_string_buffer(16384), wintypes.DWORD()
        with self.open(link) as handle:
            if not self.ioctl(handle, _GET_REPARSE_POINT, None, 0, data, len(data),
                              ctypes.byref(size), None):
                raise ctypes.WinError(ctypes.get_last_error())
        if size.value < _REPARSE_HEADER.size:
            raise OSError("Truncated junction data")
        tag, length, _, offset, count, _, _ = _REPARSE_HEADER.unpack_from(data)
        start = _REPARSE_HEADER.size + offset
        if (tag != _MOUNT_POINT or length + 8 > size.value or
                start + count > length + 8 or offset % 2 or count % 2):
            raise OSError("Invalid junction data")
        substitute = data.raw[start:start + count].decode("utf-16-le")
        if not substitute.startswith(_NT_PREFIX):
            raise OSError("Unexpected junction target format")
        return substitute[len(_NT_PREFIX):]

    def set_target(self, link, target):
        substitute = (_NT_PREFIX + str(target)).encode("utf-16-le")
        display = str(target).encode("utf-16-le")
        paths = substitute + b"\0\0" + display + b"\0\0"
        if _REPARSE_HEADER.size + len(paths) > 16384:
            raise OSError("Junction target is too long")
        payload = _REPARSE_HEADER.pack(
            _MOUNT_POINT, 8 + len(paths), 0, 0, len(substitute), len(substitute) + 2, len(display)
        ) + paths
        size = wintypes.DWORD()
        with self.open(link, access=0x40000000) as handle:  # GENERIC_WRITE
            if not self.ioctl(handle, _SET_REPARSE_POINT, payload, len(payload),
                              None, 0, ctypes.byref(size), None):
                raise ctypes.WinError(ctypes.get_last_error())

    def unlink(self, path):
        if not self.remove_dir(str(path)):
            raise ctypes.WinError(ctypes.get_last_error())


@contextmanager
def _bridge_lock(api, path):
    deadline = time.monotonic() + 5
    with ExitStack() as stack:
        while True:
            try:
                # OPEN_ALWAYS, exclusive sharing. The OS releases the lock even on a crash.
                stack.enter_context(api.open(path, access=0x40000000, share=0, disposition=4,
                                             flags=0x00200000))
                break
            except OSError as error:
                if error.winerror != 32 or time.monotonic() >= deadline:
                    raise
                time.sleep(.05)
        yield


def _sync_junction(api, link: Path, target: Path):
    try:
        entry = link.lstat()
    except FileNotFoundError:
        pass
    else:
        if entry.st_reparse_tag == _MOUNT_POINT:
            if os.path.normcase(api.read_target(link)) == os.path.normcase(str(target)):
                return
        elif entry.st_reparse_tag or not stat.S_ISDIR(entry.st_mode):
            raise OSError(f"Refusing to replace unrelated entry at {link}")
        # RemoveDirectoryW unlinks the junction or fails on a non-empty regular directory.
        api.unlink(link)
    link.mkdir()
    try:
        api.set_target(link, target)
    except OSError:
        api.unlink(link)
        raise


def resolve_accessible_ep_library(provider: str, library_path: str, link_roots: Sequence[Path]) -> str:
    """Give AMD's embedded Peano compiler a usable path to the provider DLL."""
    if sys.platform != "win32" or provider != "VitisAIExecutionProvider" or not library_path:
        return library_path
    api = _JunctionApi()
    if api.has_short_path(library_path):
        return library_path
    # Don't canonicalize: resolving the junction would put WindowsApps back in the path.
    library = Path(os.path.abspath(library_path))
    for candidate in link_roots:
        root = Path(os.path.abspath(candidate))
        try:
            root.mkdir(parents=True, exist_ok=True)
            if not api.has_short_path(root):
                raise OSError("No space-free short path for junction root")
            link = root / "vitisai-ep-link"
            with _bridge_lock(api, root / "vitisai-ep-link.python.lock"):
                _sync_junction(api, link, library.parent)
                linked_library = link / library.name
                if api.has_short_path(linked_library):
                    return str(linked_library)
                raise OSError("No space-free short path for bridged DLL")
        except (OSError, UnicodeError) as error:
            print(f"[winml_ep_worker] VitisAI junction unavailable at {root}: {error}", file=sys.stderr)
    print("[winml_ep_worker] Using the original VitisAI library path", file=sys.stderr)
    return library_path


def _format_ready_state(state_obj: Any) -> tuple[str, str]:
    raw = getattr(state_obj, "name", None) or str(state_obj)
    return _READY_STATE_LABELS.get(raw, raw), raw


def _format_certification(cert_obj: Any) -> tuple[str, str]:
    raw = getattr(cert_obj, "name", None) or str(cert_obj)
    return _CERTIFICATION_LABELS.get(raw, raw), raw


def _extract_hresult(err_obj: Any) -> int | str | None:
    if err_obj is None:
        return None
    val = getattr(err_obj, "value", None)
    if isinstance(val, int):
        return val
    try:
        return int(err_obj)
    except Exception:
        return str(err_obj)


def _extract_package_metadata(pkg_id: Any) -> dict[str, str | None]:
    if pkg_id is None:
        return {
            "version": None,
            "package_full_name": None,
            "package_family_name": None,
        }
    ver = getattr(pkg_id, "version", None)
    ver_str: str | None = None
    if ver is not None:
        ver_str = f"{ver.major}.{ver.minor}.{ver.build}.{ver.revision}"
    return {
        "version": ver_str,
        "package_full_name": getattr(pkg_id, "full_name", None),
        "package_family_name": getattr(pkg_id, "family_name", None),
    }


def _check_winrt_msvcp_conflict_readonly() -> str | None:
    """Read-only check for winrt-runtime bundled msvcp140.dll conflict note."""
    try:
        from importlib import metadata

        dist = metadata.distribution("winrt-runtime")
        root = Path(str(dist.locate_file("")))
        conflict_dll = root / "winrt" / "msvcp140.dll"
        if conflict_dll.is_file():
            return (
                f"Detected {conflict_dll}; Microsoft Windows ML Python docs note this bundled "
                "DLL can conflict with WinRT/ORT runtime loading."
            )
    except Exception:
        pass
    return None


def _discover_and_prepare_in_subprocess(
    *,
    providers: Sequence[str] = CERTIFIED_NPU_PROVIDERS,
    mode: str = "ensure",
    allow_download: bool = True,
    include_uncertified: bool = False,
    all_catalog: bool = False,
    show_ui: bool = False,
    verbose: bool = False,
) -> dict[str, dict[str, Any]]:
    """Execute inside the isolated worker process using pywinrt Windows ML bindings."""
    if mode not in ("ensure", "discover"):
        raise ValueError(f"Unsupported mode: {mode!r}; expected 'ensure' or 'discover'")

    conflict_note = _check_winrt_msvcp_conflict_readonly()
    if conflict_note and verbose:
        print(f"[winml_ep_worker] WARNING: {conflict_note}", file=sys.stderr)

    try:
        from winui3.microsoft.windows.applicationmodel.dynamicdependency.bootstrap import (
            InitializeOptions,
            initialize,
        )
        import winui3.microsoft.windows.ai.machinelearning as winml
    except Exception as exc:
        hint = f" ({conflict_note})" if conflict_note else ""
        raise RuntimeError(
            f"Failed to import Windows ML Python projections (`wasdk-*` packages): {exc}{hint}"
        ) from exc

    init_options = (
        InitializeOptions.ON_NO_MATCH_SHOW_UI if show_ui else InitializeOptions(0)
    )
    target_set = set(providers)
    results: dict[str, dict[str, Any]] = {}

    try:
        bootstrap_ctx = initialize(options=init_options)
    except Exception as exc:
        raise RuntimeError(
            "Failed to initialize Windows App SDK DynamicDependency bootstrap "
            f"(options={init_options!r}): {exc}"
        ) from exc

    with bootstrap_ctx:
        catalog = winml.ExecutionProviderCatalog.get_default()
        catalog_providers = list(catalog.find_all_providers())

        if verbose:
            print(
                f"[winml_ep_worker] Catalog returned {len(catalog_providers)} provider(s).",
                file=sys.stderr,
            )

        for provider in catalog_providers:
            name = str(provider.name)
            cert_label, cert_raw = _format_certification(provider.certification)
            init_state_label, init_state_raw = _format_ready_state(provider.ready_state)

            is_certified = (
                provider.certification == winml.ExecutionProviderCertification.CERTIFIED
            )
            in_target = True if all_catalog else (name in target_set)

            if not in_target:
                continue
            if not include_uncertified and not is_certified:
                if verbose:
                    print(
                        f"[winml_ep_worker] Skipping uncertified provider {name} ({cert_raw}).",
                        file=sys.stderr,
                    )
                continue

            ensure_status_label: str | None = None
            extended_error: int | str | None = None
            diagnostic_text: str = ""

            should_ensure = False
            if mode == "ensure" and (name in target_set) and (is_certified or include_uncertified):
                if init_state_raw == "NOT_PRESENT":
                    should_ensure = bool(allow_download)
                    if not should_ensure and verbose:
                        print(
                            f"[winml_ep_worker] Skipping download for NotPresent provider {name} (--no-download).",
                            file=sys.stderr,
                        )
                else:
                    # NOT_READY (installed on system, needs package graph registration to expose library_path)
                    # or READY (idempotent check to ensure library_path is populated).
                    should_ensure = True

            if should_ensure:
                try:
                    ready_res = provider.ensure_ready_async().get()
                    if ready_res is not None:
                        status_raw = getattr(ready_res.status, "name", str(ready_res.status))
                        ensure_status_label = _ENSURE_STATUS_LABELS.get(status_raw, status_raw)
                        extended_error = _extract_hresult(
                            getattr(ready_res, "extended_error", None)
                        )
                        diagnostic_text = str(getattr(ready_res, "diagnostic_text", "") or "")
                except Exception as exc:
                    ensure_status_label = "Failure"
                    diagnostic_text = f"{type(exc).__name__}: {exc}"
                    if verbose:
                        print(
                            f"[winml_ep_worker] ensure_ready_async failed for {name}: {diagnostic_text}",
                            file=sys.stderr,
                        )

            final_state_label, final_state_raw = _format_ready_state(provider.ready_state)
            lib_path = str(provider.library_path or "")
            pkg_meta = _extract_package_metadata(getattr(provider, "package_id", None))
            is_ready = final_state_raw == "READY" and bool(lib_path)

            results[name] = {
                "name": name,
                "path": lib_path,
                "library_path": lib_path,
                "state": final_state_label,
                "raw_ready_state": final_state_raw,
                "initial_state": init_state_label,
                "ready": is_ready,
                "certification": cert_label,
                "raw_certification": cert_raw,
                "ensure_status": ensure_status_label,
                "extended_error": extended_error,
                "diagnostic_text": diagnostic_text,
                **pkg_meta,
            }

    return results


def resolve_npu_providers(
    *,
    providers: Sequence[str] = CERTIFIED_NPU_PROVIDERS,
    mode: str = "ensure",
    allow_download: bool = True,
    show_ui: bool = False,
    verbose: bool = False,
    python_executable: str | Path | None = None,
    timeout_sec: float = 300.0,
) -> dict[str, dict[str, Any]]:
    """Spawn `winml_ep_worker.py` in a child process and return its parsed EP JSON map."""
    py_exe = str(python_executable or sys.executable)
    worker_script = str(Path(__file__).resolve())

    cmd: list[str] = [py_exe, worker_script, "--mode", mode]
    if providers:
        cmd.extend(["--providers", *providers])
    if not allow_download:
        cmd.append("--no-download")
    if show_ui:
        cmd.append("--show-ui")
    if verbose:
        cmd.append("--verbose")

    completed = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout_sec,
        check=False,
    )
    if verbose and completed.stderr:
        sys.stderr.write(completed.stderr)

    if completed.returncode != 0:
        err_msg = (completed.stderr or completed.stdout or "").strip()
        raise RuntimeError(
            f"winml_ep_worker subprocess failed (exit={completed.returncode}): {err_msg}"
        )

    raw_stdout = completed.stdout.strip()
    if not raw_stdout:
        return {}
    try:
        parsed = json.loads(raw_stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"winml_ep_worker emitted invalid JSON: {raw_stdout[:400]!r} "
            f"(stderr={completed.stderr.strip()[:400]!r})"
        ) from exc

    if not isinstance(parsed, dict):
        raise RuntimeError(f"Expected dict from winml_ep_worker, got {type(parsed).__name__}")
    return parsed


def get_ep_hardware_device(ep_device: Any) -> Any:
    """Return the OrtHardwareDevice from an OrtEpDevice across ORT 1.22–1.25+ bindings."""
    hw = getattr(ep_device, "device", None)
    if hw is not None:
        return hw
    return getattr(ep_device, "hardware_device", None)


def select_npu_ep_devices(
    ort_module: Any = None,
    provider: str | None = None,
    allowed_providers: Sequence[str] = CERTIFIED_NPU_PROVIDERS,
) -> list[Any]:
    """Return registered OrtEpDevice instances strictly matching OrtHardwareDeviceType.NPU.

    Never returns CPU or GPU/DirectML devices. Ordered by `allowed_providers` priority.
    """
    if ort_module is None:
        import onnxruntime as ort_module  # type: ignore[no-redef]

    npu_type = ort_module.OrtHardwareDeviceType.NPU
    allowed_list = list(allowed_providers)
    allowed_set = set(allowed_list)

    requested_ep: str | None = None
    if provider is not None:
        norm = provider.strip()
        if norm and norm.lower() not in ("auto", "npu", "prefer_npu", "auto_npu"):
            requested_ep = norm

    matched: list[Any] = []
    for dev in ort_module.get_ep_devices():
        hw = get_ep_hardware_device(dev)
        if hw is None or getattr(hw, "type", None) != npu_type:
            continue
        ep_name = str(getattr(dev, "ep_name", ""))
        if requested_ep is not None:
            if ep_name.lower() != requested_ep.lower():
                continue
        elif ep_name not in allowed_set:
            continue
        matched.append(dev)

    priority_map = {name: idx for idx, name in enumerate(allowed_list)}
    matched.sort(key=lambda d: priority_map.get(str(getattr(d, "ep_name", "")), len(allowed_list)))
    return matched


def register_npu_providers_with_ort(
    ort_module: Any = None,
    *,
    providers: Sequence[str] = CERTIFIED_NPU_PROVIDERS,
    allow_download: bool = True,
    show_ui: bool = False,
    verbose: bool = False,
    timeout_sec: float = 300.0,
    link_roots: Sequence[Path] | None = None,
) -> dict[str, dict[str, Any]]:
    """Resolve certified NPU EPs via subprocess and idempotently register Ready ones with ORT."""
    if ort_module is None:
        import onnxruntime as ort_module  # type: ignore[no-redef]

    resolved = resolve_npu_providers(
        providers=providers,
        mode="ensure",
        allow_download=allow_download,
        show_ui=show_ui,
        verbose=verbose,
        timeout_sec=timeout_sec,
    )

    for ep_name, info in resolved.items():
        lib_path = str(info.get("path") or info.get("library_path") or "")
        is_ready = bool(info.get("ready")) or (
            str(info.get("state", "")).lower() == "ready" and bool(lib_path)
        )
        info["registered_in_ort"] = False
        info["ort_registration_error"] = None
        if not is_ready or not lib_path:
            continue

        if _REGISTERED_EP_LIBRARIES.get(ep_name) == lib_path:
            info["registered_in_ort"] = True
            continue

        already_present = any(
            str(getattr(d, "ep_name", "")) == ep_name for d in ort_module.get_ep_devices()
        )
        if already_present:
            _REGISTERED_EP_LIBRARIES[ep_name] = lib_path
            info["registered_in_ort"] = True
            continue

        try:
            roots = (Path(__file__).absolute().parent / ".npu_cache", Path(tempfile.gettempdir()))
            registration_path = resolve_accessible_ep_library(
                ep_name, lib_path, roots if link_roots is None else link_roots
            )
            ort_module.register_execution_provider_library(ep_name, registration_path)
            _REGISTERED_EP_LIBRARIES[ep_name] = lib_path
            info["registered_in_ort"] = True
        except Exception as exc:
            msg = str(exc)
            if "already registered" in msg.lower():
                _REGISTERED_EP_LIBRARIES[ep_name] = lib_path
                info["registered_in_ort"] = True
            else:
                info["ort_registration_error"] = f"{type(exc).__name__}: {exc}"

    return resolved


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Subprocess Windows ML 2.x certified NPU Execution Provider catalog resolver. "
            "Outputs pure JSON on stdout."
        )
    )
    parser.add_argument(
        "--providers",
        nargs="+",
        default=list(CERTIFIED_NPU_PROVIDERS),
        help="Certified NPU EP names to query/prepare (default: %(default)s)",
    )
    parser.add_argument(
        "--mode",
        choices=("ensure", "discover"),
        default="ensure",
        help=(
            "'ensure' calls ensure_ready_async() on matching certified EPs; "
            "'discover' only inspects catalog state without preparing."
        ),
    )
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="Do not download NotPresent EPs; still prepares already-installed NotReady/Ready EPs.",
    )
    parser.add_argument(
        "--all-catalog",
        action="store_true",
        help="Include non-NPU catalog providers in output (only --providers are prepared).",
    )
    parser.add_argument(
        "--include-uncertified",
        action="store_true",
        help="Include uncertified providers in discovery output (diagnostic only).",
    )
    parser.add_argument(
        "--show-ui",
        action="store_true",
        help="Allow Windows App SDK bootstrap UI prompt if runtime is missing.",
    )
    parser.add_argument(
        "--pretty",
        action="store_true",
        help="Pretty-print JSON output.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Emit diagnostic logs to stderr.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        payload = _discover_and_prepare_in_subprocess(
            providers=args.providers,
            mode=args.mode,
            allow_download=not args.no_download,
            include_uncertified=args.include_uncertified,
            all_catalog=args.all_catalog,
            show_ui=args.show_ui,
            verbose=args.verbose,
        )
    except Exception as exc:
        print(f"[winml_ep_worker] ERROR: {exc}", file=sys.stderr)
        return 1

    indent = 2 if args.pretty else None
    sys.stdout.write(json.dumps(payload, indent=indent) + "\n")
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
