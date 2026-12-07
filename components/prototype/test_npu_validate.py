import io
import json
from pathlib import Path
import sys
import tarfile
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import onnx
from onnx import TensorProto, helper

import npu_validate as validate
import winml_ep_worker as winml


@unittest.skipUnless(sys.platform == "win32", "Requires Windows NTFS junctions")
class JunctionTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.link = self.root / "vitisai-ep-link"
        self.api = winml._JunctionApi()
        self.dlls = []
        for version in ("1", "2"):
            folder = self.root / f"Package {version}" / "ExecutionProvider"
            folder.mkdir(parents=True)
            dll = folder / "onnxruntime_vitisai_ep.dll"
            dll.write_text(version, encoding="ascii")
            self.dlls.append(dll)

    def test_create_reuse_repoint_and_unlink(self):
        first, second = self.dlls
        winml._sync_junction(self.api, self.link, first.parent)
        self.assertEqual(self.api.read_target(self.link), str(first.parent))
        self.assertEqual((self.link / first.name).read_text(encoding="ascii"), "1")
        with patch.object(self.api, "unlink", side_effect=AssertionError("existing junction replaced")):
            winml._sync_junction(self.api, self.link, first.parent)
        winml._sync_junction(self.api, self.link, second.parent)
        self.assertEqual(self.api.read_target(self.link), str(second.parent))
        self.assertEqual((self.link / second.name).read_text(encoding="ascii"), "2")
        self.api.unlink(self.link)
        self.assertFalse(self.link.exists())
        self.assertEqual([dll.read_text(encoding="ascii") for dll in self.dlls], ["1", "2"])

    def test_nonempty_directory_is_not_replaced(self):
        self.link.mkdir()
        sentinel = self.link / "keep"
        sentinel.touch()
        with self.assertRaises(OSError):
            winml._sync_junction(self.api, self.link, self.dlls[0].parent)
        self.assertTrue(sentinel.is_file())
        self.assertEqual(self.link.lstat().st_reparse_tag, 0)

    def test_resolver_uses_fallback_root_and_leaves_other_providers_alone(self):
        dll = self.dlls[0]
        self.link.mkdir()
        (self.link / "keep").touch()
        fallback = self.root / "fallback"
        with patch.object(winml._JunctionApi, "has_short_path", lambda _, path: str(path) != str(dll)):
            self.assertEqual(winml.resolve_accessible_ep_library(validate.CPU, str(dll), (self.root,)),
                             str(dll))
            resolved = winml.resolve_accessible_ep_library(validate.AMD, str(dll), (self.root, fallback))
        self.assertEqual(Path(resolved), fallback / self.link.name / dll.name)
        self.assertEqual(Path(resolved).read_text(encoding="ascii"), "1")
        self.assertTrue((self.link / "keep").is_file())


class ValidationTests(unittest.TestCase):
    def test_stock_02_counts_tiled_depthwise_convolution(self):
        model = onnx.load(validate.ROOT / "models/head-pose-0.2-small.onnx")
        costs = validate.convolution_macs(model)
        tiled = next(node for node in model.graph.node if node.name == "Conv_52")
        # 64 depthwise channels, 33 × 33 output, and a 3 × 3 kernel per channel.
        self.assertEqual(costs[tiled.output[0]], 64 * 33 * 33 * 3 * 3)
        self.assertEqual(len(costs), 31)
        self.assertTrue(all(costs.values()))

    def test_all_dataset_inputs_and_accuracy_gates(self):
        model = validate.ROOT / "models/head-pose-0.5-small.onnx"
        dataset = validate.ROOT / "external/neuralnet-tracker-traincode/aflw2kmini.h5"
        reference = validate.cpu_session(model, 1)
        samples = list(validate.inputs(dataset, tuple(reference.get_inputs()[0].shape)))
        self.assertEqual(len(samples), 16)
        self.assertTrue(validate.accuracy(reference, reference, samples)["passed"])

        class Perturbed:
            get_inputs = reference.get_inputs
            get_outputs = reference.get_outputs

            def run(self, outputs, feed):
                result = reference.run(outputs, feed)
                indexes = {output.name: i for i, output in enumerate(reference.get_outputs())}
                result[indexes["pos_size"]] += np.float32(.03)
                result[indexes["rotaxis_scales_tril"]][0, 0, 1] = np.float32(.00001)
                return result

        evidence = validate.accuracy(reference, Perturbed(), samples)
        self.assertFalse(evidence["passed"])
        self.assertFalse(evidence["triangular"])
        self.assertGreater(evidence["pos_size_max"], .02)

    def test_opaque_npu_kernel_is_not_attributed_to_original_convolution(self):
        image = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1, 3, 3])
        output = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 1, 3, 3])
        weight = helper.make_tensor("w", TensorProto.FLOAT, [1, 1, 1, 1], [1])
        source = helper.make_model(helper.make_graph(
            [helper.make_node("Conv", ["x", "w"], ["y"], name="backbone_conv")],
            "original", [image], [output], [weight]))
        compiled = helper.make_model(helper.make_graph(
            [helper.make_node("EPContext", ["x"], ["y"], domain="com.microsoft", name="context")],
            "compiled", [image], [output]))
        with TemporaryDirectory() as directory:
            artifact = Path(directory) / "compiled.onnx"
            profile = Path(directory) / "profile.json"
            onnx.save(compiled, artifact)
            event = {"cat": "Node", "args": {"provider": validate.AMD, "op_name": "fused"}}
            profile.write_text(json.dumps([dict(event, name="fused_kernel_time")]), encoding="utf-8")
            unknown = validate.delegation(source, artifact, profile, validate.AMD)
            self.assertEqual(unknown["kernel_calls"], {validate.AMD: 1})
            self.assertFalse(unknown["passed"])
            profile.write_text(json.dumps([dict(event, name="backbone_conv_kernel_time",
                                                args=dict(event["args"], op_name="Conv"))]), encoding="utf-8")
            attributable = validate.delegation(source, artifact, profile, validate.AMD)
            self.assertEqual(attributable["verified_backbone_lower_bound"], 1)
            self.assertTrue(attributable["passed"])

            runtime_node = SimpleNamespace(domain="com.microsoft", op_type="EPContext", name="context")
            assignment = SimpleNamespace(ep_name=validate.AMD, get_nodes=lambda: [runtime_node])
            for runner, output_name, expected in (("hw", "y", True), ("sim", "y", False),
                                                   ("hw", "unrelated", False)):
                with self.subTest(runner=runner, output=output_name):
                    archive_bytes = io.BytesIO()
                    payload = json.dumps({"metaDef": [{"inputs": ["x"], "outputs": [output_name],
                                                       "nodes": ["y"], "device": "VAIML",
                                                       "vaimlParam": {"runnerType": runner}}]}).encode()
                    with tarfile.open(fileobj=archive_bytes, mode="w") as archive:
                        blob = tarfile.TarInfo("_data/blob")
                        blob.size = len(payload)
                        archive.addfile(blob, io.BytesIO(payload))
                        manifest = tarfile.TarInfo("fingerprint/context.json")
                        manifest.type, manifest.linkname = tarfile.SYMTYPE, blob.name
                        archive.addfile(manifest)
                    compiled.graph.node[0].ClearField("attribute")
                    compiled.graph.node[0].attribute.extend(
                        helper.make_attribute(name, value) for name, value in
                        dict(source=validate.AMD, embed_mode=1, ep_cache_context=archive_bytes.getvalue()).items())
                    onnx.save(compiled, artifact)
                    profile.write_text(json.dumps([dict(event, name="fused_kernel_time")]), encoding="utf-8")
                    self.assertFalse(validate.delegation(source, artifact, profile, validate.AMD)["passed"])
                    evidence = validate.delegation(source, artifact, profile, validate.AMD, [assignment])
                    self.assertEqual(evidence["passed"], expected)


if __name__ == "__main__":
    unittest.main()
