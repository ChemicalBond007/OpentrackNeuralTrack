"""Audit and benchmark the unmodified OpenTrack pose models."""

import argparse
from collections import Counter
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import time

import cv2
import h5py
import numpy as np
import onnx
import onnxruntime as ort

from live_npu_tracker import Rect2f, normalize_brightness
from winml_ep_worker import resolve_accessible_ep_library

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
CACHE = HERE / ".npu_cache"
AMD = "VitisAIExecutionProvider"
CPU = "CPUExecutionProvider"
REGISTERED = {}


def options(threads=2, device=None, profile=None):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    for kind in ("intra", "inter"):
        opts.add_session_config_entry(f"session.{kind}_op.allow_spinning", "0")
    if device is not None:
        opts.add_provider_for_devices([device], {})
        opts.add_session_config_entry("session.record_ep_graph_assignment_info", "1")
    if profile is not None:
        opts.enable_profiling = True
        opts.profile_file_prefix = str(profile)
    return opts


def cpu_session(model, threads=2):
    return ort.InferenceSession(str(model), sess_options=options(threads), providers=[CPU])


def resolve(provider):
    result = subprocess.run(
        [sys.executable, str(HERE / "winml_ep_worker.py"), "--providers", provider, "--no-download"],
        capture_output=True, text=True, timeout=90, check=True,
    )
    info = json.loads(result.stdout).get(provider, {})
    if info.get("state") != "Ready" or not info.get("path"):
        raise RuntimeError(f"{provider} is not ready; run winml_ep_worker.py to prepare it")
    return info


def register(provider, library, *, catalog_path=None):
    identity = (library, library if catalog_path is None else catalog_path)
    if provider not in REGISTERED:
        ort.register_execution_provider_library(provider, library)
        REGISTERED[provider] = identity
    elif REGISTERED[provider] != identity:
        raise RuntimeError("Execution provider updated; restart the process")
    return next(
        (device for device in ort.get_ep_devices()
         if device.ep_name == provider and device.device.type == ort.OrtHardwareDeviceType.NPU),
        None,
    )


def compiler(model, output, provider, path):
    device = register(provider, path)
    if device is None:
        raise RuntimeError(f"{provider} registered no NPU device in ORT {ort.__version__}")
    compilation = ort.ModelCompiler(
        options(device=device), str(model), embed_compiled_data_into_model=True,
        graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
    )
    compilation.compile_to_file(str(output))
    print("OpenTrack compile complete", flush=True)


def fingerprint(model, provider, info, device, bridged):
    driver = subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
         "Get-PnpDevice -PresentOnly -Class ComputeAccelerator | ForEach-Object "
         "{ Get-PnpDeviceProperty -InstanceId $_.InstanceId -KeyName DEVPKEY_Device_DriverVersion } "
         "| Sort-Object InstanceId | ForEach-Object { \"$($_.InstanceId)=$($_.Data)\" }"],
        capture_output=True, text=True, timeout=20, check=True,
    ).stdout.strip()
    if not driver or not info.get("version"):
        raise RuntimeError("Could not fingerprint the NPU driver or provider version")
    with model.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256")
    digest.update(repr((provider, info["version"], device.device.device_id, driver, ort.__version__,
                        bridged)).encode())
    return digest.hexdigest()


def npu_session(model, cache_dir, provider, *, profile=None, cold=False):
    info = resolve(provider)
    # The junction filename is stable across package updates, but the DLL
    # registered in this process is not. Do not retarget it before restarting.
    if provider in REGISTERED and REGISTERED[provider][1] != info["path"]:
        raise RuntimeError("Execution provider updated; restart the process")
    library = resolve_accessible_ep_library(provider, info["path"], (cache_dir, Path(tempfile.gettempdir())))
    device = register(provider, library, catalog_path=info["path"])
    if device is None:
        raise RuntimeError(f"{provider} registered no NPU device in ORT {ort.__version__}")
    cache_dir.mkdir(parents=True, exist_ok=True)
    artifact = cache_dir / f"{fingerprint(model, provider, info, device, library != info['path'])}.compiled.onnx"
    audit_path = cache_dir / f"{model.stem}.compiler.log"
    compile_ms = None
    for attempt in range(2):
        if not artifact.is_file() or (cold and attempt == 0):
            with tempfile.TemporaryDirectory(dir=cache_dir) as temporary:
                output = Path(temporary) / "pose.compiled.onnx"
                start = time.perf_counter()
                try:
                    with audit_path.open("wb") as log:
                        result = subprocess.run(
                            [sys.executable, str(Path(__file__).resolve()), "--compile-worker",
                             str(model), str(output), provider, library],
                            cwd=temporary, stdout=log, stderr=subprocess.STDOUT, timeout=600,
                        )
                except subprocess.TimeoutExpired as error:
                    raise RuntimeError(f"NPU compilation exceeded {error.timeout:g} s; see {audit_path}") from error
                compile_ms = (time.perf_counter() - start) * 1000
                with audit_path.open("rb") as log:
                    log.seek(max(0, audit_path.stat().st_size - 8192))
                    completed = b"OpenTrack compile complete" in log.read()
                if result.returncode or not completed or not output.is_file():
                    raise RuntimeError(f"NPU compilation failed (exit {result.returncode}); see {audit_path}")
                graph = onnx.load(str(output), load_external_data=False).graph
                if not any(node.op_type == "EPContext" for node in graph.node):
                    raise RuntimeError(f"Compiler produced no EPContext; see {audit_path}")
                os.replace(output, artifact)
        try:
            start = time.perf_counter()
            session = ort.InferenceSession(str(artifact), sess_options=options(device=device, profile=profile))
            session.disable_fallback()
            if not any(part.ep_name == provider and part.get_nodes()
                       for part in session.get_provider_graph_assignment_info()):
                raise RuntimeError(f"ORT assigned no nodes in {artifact.name} to {provider}")
            return session, artifact, compile_ms, (time.perf_counter() - start) * 1000
        except Exception:
            if attempt:
                raise
            artifact.unlink(missing_ok=True)
    raise AssertionError("unreachable")


def create_pose_session(model: Path, cache_dir: Path, *, provider: str | None = None):
    """Return (session, actual backend). Default/Auto falls back to CPU."""
    model, cache_dir = Path(model).resolve(), Path(cache_dir).resolve()
    if provider and provider.lower() in ("cpu", CPU.lower()):
        return cpu_session(model), CPU
    try:
        session, _, _, _ = npu_session(model, cache_dir, provider or AMD)
        return session, provider or AMD
    except (RuntimeError, OSError, ValueError, subprocess.SubprocessError) as error:
        if provider:
            raise
        print(f"Pose NPU unavailable, using CPU: {error}", file=sys.stderr)
        return cpu_session(model), CPU


def inputs(dataset, shape):
    _, _, height, width = shape
    with h5py.File(dataset, "r") as data:
        for encoded, (x0, y0, x1, y1) in zip(data["images"], data["rois"], strict=True):
            image = cv2.imdecode(np.asarray(encoded, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError("Could not decode dataset frame")
            frame = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            x, y, w, h = Rect2f(x0, y0, x1 - x0, y1 - y0).to_cv_rect()
            size = max(w, h)
            if size <= 0:
                raise ValueError("Dataset contains an empty pose ROI")
            cx = min(frame.shape[1], max(0, x + w * .5))
            cy = min(frame.shape[0], max(0, y + h * .5))
            crop = cv2.getRectSubPix(frame, (size, size), (cx, cy))
            yield normalize_brightness(cv2.resize(crop, (width, height), interpolation=cv2.INTER_AREA)).reshape(shape)


def infer(session, tensor):
    return dict(zip((output.name for output in session.get_outputs()),
                    session.run(None, {session.get_inputs()[0].name: tensor}), strict=True))


def accuracy(reference, candidate, samples):
    angles, position, box = [], 0.0, 0.0
    finite, triangular = True, True
    for data in samples:
        a, b = infer(reference, data), infer(candidate, data)
        finite &= all(np.isfinite(value).all() for outputs in (a, b) for value in outputs.values())
        triangular &= bool(np.all(np.triu(b["rotaxis_scales_tril"].reshape(3, 3), 1) == 0))
        q, r = (outputs["quat"].astype(np.float64).reshape(4) for outputs in (a, b))
        norm = np.linalg.norm(q) * np.linalg.norm(r)
        dot = abs(q @ r) / norm if norm > 0 else float("nan")
        angles.append(float(np.degrees(2 * np.arccos(np.clip(dot, 0, 1)))))
        position = max(position, float(np.max(np.abs(a["pos_size"] - b["pos_size"]))))
        box = max(box, float(np.max(np.abs(a["box"] - b["box"]))))
    mean, worst = float(np.mean(angles)), float(np.max(angles))
    return dict(samples=len(samples), mean_deg=mean, max_deg=worst, pos_size_max=position, box_max=box,
                finite=finite, triangular=triangular,
                passed=finite and triangular and mean < .5 and worst < 1.5 and position < .02 and box < .02)


def benchmark(session, tensor, iterations):
    feed = {session.get_inputs()[0].name: tensor}
    for _ in range(20):
        session.run(None, feed)
    times = []
    for _ in range(iterations):
        start = time.perf_counter()
        session.run(None, feed)
        times.append((time.perf_counter() - start) * 1000)
    start, cpu = time.perf_counter(), time.process_time()
    for frame in range(120):
        remaining = start + frame / 60 - time.perf_counter()
        if remaining > 0:
            time.sleep(remaining)
        session.run(None, feed)
    elapsed = time.perf_counter() - start
    p50, p95, p99 = np.percentile(times, (50, 95, 99)).tolist()
    return dict(mean_ms=float(np.mean(times)), p50_ms=p50, p95_ms=p95, p99_ms=p99,
                process_cpu_percent=100 * (time.process_time() - cpu) / elapsed, paced_fps=120 / elapsed)


def vitisai_partition_outputs(context):
    """Recover original tensor names explicitly listed in the embedded HW partition."""
    attrs = {attr.name: attr for attr in context.attribute}
    if (attrs.get("source") is None or attrs["source"].s != AMD.encode() or
            attrs.get("embed_mode") is None or attrs["embed_mode"].i != 1 or
            attrs.get("ep_cache_context") is None):
        return set()
    try:
        groups = []
        with tarfile.open(fileobj=io.BytesIO(attrs["ep_cache_context"].s), mode="r:") as archive:
            for member in archive.getmembers():
                if member.name.rsplit("/", 1)[-1] != "context.json":
                    continue
                # VAIP puts blob names in its links relative to the archive root.
                if (member.issym() or member.islnk()) and member.linkname.startswith("_data/"):
                    member = archive.getmember(member.linkname)
                if not member.isfile() or member.size > 8 * 1024 * 1024:
                    return set()
                with archive.extractfile(member) as manifest:
                    partitions = json.load(manifest)["metaDef"]
                matches = []
                for part in partitions:
                    if (part.get("device") == "VAIML" and part.get("vaimlParam", {}).get("runnerType") == "hw"
                            and sorted(part["inputs"]) == sorted(context.input)
                            and sorted(part["outputs"]) == sorted(context.output)):
                        nodes = part.get("nodes")
                        if isinstance(nodes, list) and all(isinstance(name, str) for name in nodes):
                            matches.append(set(nodes))
                if len(matches) != 1:
                    return set()
                groups.append(matches[0])
        return set.intersection(*groups) if groups else set()
    except (OSError, ValueError, KeyError, TypeError, AttributeError, tarfile.TarError):
        # Unsupported vendor archive/schema. Leave placement unproven.
        return set()


def convolution_macs(model):
    """Count MACs per original Conv output, including the 0.2 models' tiled weights."""
    graph = onnx.shape_inference.infer_shapes(model).graph
    shapes = {value.name: tuple(d.dim_value for d in value.type.tensor_type.shape.dim)
              for value in (*graph.input, *graph.value_info, *graph.output)}
    shapes.update((value.name, value.dims) for value in graph.initializer)
    conv = [node for node in graph.node if node.op_type == "Conv"]
    missing = {name for node in conv for name in (node.input[1], node.output[0])
               if not shapes.get(name) or not all(shapes[name])}
    # ONNX shape inference cannot evaluate some Tile repeats in the 0.2 graph.
    # Ask CPU ORT for the dimensions on a separate, in-memory copy of the graph.
    input_shape = shapes[graph.input[0].name] if len(graph.input) == 1 else ()
    if missing and input_shape and all(input_shape):
        probe = onnx.ModelProto()
        probe.CopyFrom(model)
        names = sorted(missing)
        outputs = []
        for i, name in enumerate(names):
            output = f"opentrack_shape_probe_{i}"
            probe.graph.node.append(onnx.helper.make_node("Shape", [name], [output]))
            probe.graph.output.append(onnx.helper.make_tensor_value_info(output, onnx.TensorProto.INT64, [None]))
            outputs.append(output)
        tensor = graph.input[0]
        dtype = onnx.helper.tensor_dtype_to_np_dtype(tensor.type.tensor_type.elem_type)
        session = ort.InferenceSession(probe.SerializeToString(), sess_options=options(1), providers=[CPU])
        shapes.update(zip(names, session.run(outputs, {tensor.name: np.zeros(input_shape, dtype=dtype)}),
                          strict=True))

    costs = {}
    for node in conv:
        name = node.output[0]
        output, weight = shapes.get(name, ()), shapes.get(node.input[1], ())
        costs[name] = (
            int(np.prod(output, dtype=np.int64) * np.prod(weight[1:], dtype=np.int64))
            if len(output) and len(weight) and all(output) and all(weight) else 0
        )
    return costs


def delegation(model, artifact, profile, provider, assignments=()):
    with profile.open(encoding="utf-8") as log:
        events = json.load(log)
    kernels = [event for event in events if event.get("cat") == "Node"
               and event.get("name", "").endswith("_kernel_time") and event.get("args", {}).get("provider")]
    kernel_calls = Counter(event["args"]["provider"] for event in kernels)
    npu_kernels = [event for event in kernels if event["args"]["provider"] == provider]
    npu_convs = {event["name"].removesuffix("_kernel_time") for event in npu_kernels
                 if event["args"].get("op_name") == "Conv"}
    costs = convolution_macs(model)
    conv = [node for node in model.graph.node if node.op_type == "Conv"]
    compiled = onnx.load(str(artifact), load_external_data=False).graph
    compiled_ops = Counter(f"{node.domain or 'ai.onnx'}::{node.op_type}" for node in compiled.node)
    assigned_ops = {}
    runtime_contexts = set()
    for partition in assignments:
        counts = assigned_ops.setdefault(partition.ep_name, Counter())
        for node in partition.get_nodes():
            counts[f"{node.domain or 'ai.onnx'}::{node.op_type}"] += 1
            if partition.ep_name == provider and node.domain == "com.microsoft" and node.op_type == "EPContext":
                runtime_contexts.add(node.name)
    cpu_outputs = {name for node in compiled.node if node.op_type in ("Conv", "FusedConv") for name in node.output}
    contexts = [node for node in compiled.node if node.domain == "com.microsoft" and node.op_type == "EPContext"]
    partition_outputs = set()
    # The assignment API retains the context's name, but ORT profiles a
    # renamed kernel. Only infer the pairing when the EP has exactly one of each.
    if (provider == AMD and len(contexts) == len(npu_kernels) == 1 and
            runtime_contexts == {contexts[0].name} and sum(assigned_ops[provider].values()) == 1):
        partition_outputs = vitisai_partition_outputs(contexts[0])
    npu_nodes = [node for node in conv if node.output[0] not in cpu_outputs
                 and (node.name in npu_convs or node.output[0] in partition_outputs)]
    npu_macs = sum(costs[node.output[0]] for node in npu_nodes)
    cpu_macs = sum(costs[name] for name in cpu_outputs if name in costs)
    total = sum(costs.values())
    complete = bool(total and all(costs.values()))
    fraction = npu_macs / total if complete else None
    passed = bool(fraction is not None and fraction >= .7)
    return dict(kernel_calls=dict(kernel_calls), profile=str(profile),
                compiled_ops=dict(compiled_ops), assigned_ops=assigned_ops,
                verified_conv_nodes=len(npu_nodes), source_conv_nodes=len(conv),
                conv_mac_upper_bound=(total - cpu_macs) / total if complete else None,
                verified_backbone_lower_bound=fraction, passed=passed,
                note=None if passed else "The profile did not prove at least 70% of original Conv MACs on the NPU")


def main():
    if len(sys.argv) == 6 and sys.argv[1] == "--compile-worker":
        compiler(Path(sys.argv[2]), Path(sys.argv[3]), *sys.argv[4:])
        return 0
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--models", type=Path, nargs="+", default=sorted((ROOT / "models").glob("head-pose-*.onnx")))
    arg.add_argument("--dataset", type=Path, default=ROOT / "external/neuralnet-tracker-traincode/aflw2kmini.h5")
    arg.add_argument("--cache-dir", type=Path, default=CACHE)
    arg.add_argument("--provider", default=AMD)
    arg.add_argument("--iterations", type=int, default=500)
    arg.add_argument("--cold", action="store_true", help="Recompile even if a cached artifact exists")
    arg.add_argument("--cpu-only", action="store_true")
    args = arg.parse_args()
    if args.iterations < 1 or not args.models:
        arg.error("Provide at least one model and one iteration")
    cache = args.cache_dir.resolve()
    cache.mkdir(parents=True, exist_ok=True)
    ok = True
    # Check the default production pose model first, then the remaining stock models.
    for path in sorted(args.models, key=lambda item: (item.name != "head-pose-0.5-small.onnx", item.name)):
        path = path.resolve()
        source = onnx.load(str(path), load_external_data=False)
        record = {"model": path.name, "ir": source.ir_version, "version": source.model_version,
                  "opsets": {op.domain or "ai.onnx": op.version for op in source.opset_import},
                  "ops": dict(Counter(node.op_type for node in source.graph.node)),
                  "inputs": {value.name: str(value.type.tensor_type) for value in source.graph.input},
                  "outputs": {value.name: str(value.type.tensor_type) for value in source.graph.output}}
        reference = cpu_session(path, 1)
        samples = list(inputs(args.dataset, tuple(reference.get_inputs()[0].shape)))
        record["cpu"] = {threads: benchmark(cpu_session(path, threads), samples[0], args.iterations)
                         for threads in (1, 2, 4)}
        if not args.cpu_only:
            try:
                npu, artifact, compile_ms, load_ms = npu_session(
                    path, cache, args.provider, profile=cache / path.stem, cold=args.cold)
                infer(npu, samples[0])
                profile = Path(npu.end_profiling())
                compiled_version = onnx.load(str(artifact), load_external_data=False).model_version
                record.update(compile_ms=compile_ms, load_ms=load_ms, compiled_version=compiled_version,
                              model_version_preserved=compiled_version == source.model_version,
                              delegation=delegation(source, artifact, profile, args.provider,
                                                    npu.get_provider_graph_assignment_info()))
                # Open again without profiling overhead; report a real cached load.
                npu, _, rebuilt, cached_load_ms = npu_session(path, cache, args.provider)
                if rebuilt is not None:
                    raise RuntimeError("The purported warm load recompiled the model")
                record.update(cached_load_ms=cached_load_ms, npu=benchmark(npu, samples[0], args.iterations),
                              accuracy=accuracy(reference, npu, samples))
                ok &= record["accuracy"]["passed"] and record["delegation"]["passed"]
            except Exception as error:
                record["npu_error"] = str(error)
                ok = False
        print(json.dumps(record), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
