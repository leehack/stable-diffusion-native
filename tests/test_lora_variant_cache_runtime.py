"""Count cached LoRA variants using the small synthetic PixArt model.

SD_LORA_VARIANT_TARGET selects the built runtime, SD_LORA_VARIANT_LIBRARY
overrides its path, and SD_LORA_VARIANT_SANITIZER instruments the probes.
SD_LORA_VARIANT_BACKEND defaults to CPU. SD_REQUIRE_RUNTIME disallows skips.
"""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tests import test_fp8_runtime as fixtures

PROBE = fixtures.REPO_ROOT / "tests" / "native" / "lora_variant_cache_runtime_test.cpp"
APPLIED = "LoRA tensors have been applied"


class LoraVariantCacheRuntimeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        build = fixtures.build
        target_name = os.environ.get("SD_LORA_VARIANT_TARGET", "")
        if not target_name and sys.platform == "darwin":
            target_name = "macos-arm64" if platform.machine() == "arm64" else "macos-x64"
        library = os.environ.get("SD_LORA_VARIANT_LIBRARY")
        if not library and target_name:
            target = build.TARGETS[target_name]
            library = str(build.BIN_ROOT / target.name / "lib" / target.library)
        if not library or not Path(library).is_file() or not fixtures.COMPILER:
            reason = f"no built runtime for {target_name or 'this host'} or no C++ compiler"
            if os.environ.get("SD_REQUIRE_RUNTIME"):
                raise AssertionError(reason)
            raise unittest.SkipTest(reason)

        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.work = Path(directory.name)
        flags = []
        if sanitizer := os.environ.get("SD_LORA_VARIANT_SANITIZER"):
            flags = [f"-fsanitize={sanitizer}"]
        for source in (fixtures.MODEL_WRITER, PROBE):
            subprocess.run(
                [fixtures.COMPILER, "-std=c++17", "-O1", "-pthread", *flags,
                 f"-I{fixtures.REPO_ROOT / 'src'}", f"-I{build.HEADER.parent}",
                 str(source), library, f"-Wl,-rpath,{Path(library).parent}", "-o",
                 str(cls.work / source.stem)], check=True)
        source_model = cls.work / "model.safetensors"
        subprocess.run([str(cls.work / fixtures.MODEL_WRITER.stem), "make-model", str(source_model)],
                       check=True, timeout=600, capture_output=True)
        cls.model = cls.work / "f16.safetensors"
        cls.replacement = cls.work / "replacement.safetensors"
        fixtures.write_weight_copies(source_model, {"F16": cls.model})
        shutil.copyfile(cls.model, cls.replacement)
        weights, _ = fixtures.read_safetensors(cls.model)
        entries, blobs = {}, {}
        for index, target in enumerate((fixtures.TE_TARGET, fixtures.LINEAR_TARGET)):
            path = cls.work / f"part-{index}.safetensors"
            fixtures.write_lora(path, target, weights[f"{target}.weight"]["shape"], "F16")
            header, data = fixtures.read_safetensors(path)
            for name, tensor in header.items():
                start, end = tensor["data_offsets"]
                entries[name] = tensor
                blobs[name] = data[start:end]
        cls.loras = [cls.work / f"adapter-{name}.safetensors" for name in ("a", "b")]
        for path in cls.loras:
            fixtures.write_safetensors(path, entries, blobs)

    def run_sequence(self, *calls: str, loras: list[Path] | None = None) -> tuple[int, list[str], list[list[bytes]]]:
        with tempfile.TemporaryDirectory(dir=self.work) as directory:
            output = Path(directory) / "image"
            command = [str(self.work / PROBE.stem), str(self.model), str(self.replacement),
                       os.environ.get("SD_LORA_VARIANT_BACKEND", "CPU"), str(output),
                       *map(str, loras or self.loras), *calls]
            result = subprocess.run(command, capture_output=True, text=True, timeout=600)
            report = f"{result.stdout[-5000:]}\n{result.stderr[-5000:]}"
            self.assertEqual(0, result.returncode, report)
            counts = re.findall(r"DGL unloaded (\d+) cached model components", result.stdout)
            self.assertEqual(1, len(counts), report)
            logs = re.split(r"^begin \d+\n", result.stdout, flags=re.MULTILINE)[1:]
            self.assertEqual(len(calls), len(logs), report)
            for i, (call, log) in enumerate(zip(calls, logs)):
                expected = "cancelled" if call.startswith(("!", "~")) else "replaced" if call == "replace" else "ok"
                self.assertIn(f"end {i} {expected}\n", log, report)
            images = [[path.read_bytes() for path in sorted(output.parent.glob(f"image.{i}.*"))]
                      for i in range(len(calls))]
            return int(counts[0]), logs, images

    def test_scale_sweep_evicts_before_building_the_next_variant(self) -> None:
        base, _, _ = self.run_sequence("plain")
        count, logs, images = self.run_sequence("1", ".9", ".8", ".7", ".6", ".5", ".4", ".3", ".3")
        self.assertEqual(base + 2, count)
        for log in logs[1:-1]:
            self.assertRegex(log, r"DGL unloaded 2 idle LoRA variants before image generation")
            self.assertLess(log.index("before image generation"), log.index(APPLIED))
        self.assertNotIn(APPLIED, logs[-1])
        self.assertEqual(images[-2], images[-1])

    def test_multi_adapter_batches_reuse_the_complete_variant(self) -> None:
        base, _, _ = self.run_sequence("plain")
        count, logs, images = self.run_sequence("*.5+.8", "*.5+.8")
        self.assertEqual(base + 2, count)
        self.assertEqual(4, logs[0].count(APPLIED))
        self.assertNotIn(APPLIED, logs[1])
        self.assertEqual(images[0], images[1])

    def test_subset_and_plain_match_fresh_contexts(self) -> None:
        base, _, plain = self.run_sequence("plain")
        _, _, subset = self.run_sequence(".5")
        count, _, images = self.run_sequence(".5+.8", ".5")
        self.assertEqual(base + 2, count)
        self.assertEqual(subset[0], images[1])
        count, _, images = self.run_sequence(".5+.8", ".5", "plain")
        self.assertEqual(base, count)
        self.assertEqual(plain[0], images[-1])

    def test_model_replacement_drops_the_old_sources(self) -> None:
        base, _, plain = self.run_sequence("plain", "replace", "plain")
        count, _, images = self.run_sequence("1", "replace", "plain")
        self.assertEqual(base, count)
        self.assertEqual(plain[-1], images[-1])
        # Even an unchanged request has a different model source after replacement.
        count, logs, _ = self.run_sequence("1", "replace", "1")
        self.assertEqual(base + 2, count)
        self.assertIn("DGL unloaded 2 idle LoRA variants before image generation", logs[2])
        count, _, _ = self.run_sequence("1", "replace", ".5+.8")
        self.assertEqual(base + 2, count)

    def test_subsets_with_separate_component_targets(self) -> None:
        loras = [self.work / "part-0.safetensors", self.work / "part-1.safetensors"]
        base, _, _ = self.run_sequence("plain")
        _, _, first = self.run_sequence(".5", loras=loras)
        count, _, images = self.run_sequence(".5+.8", ".5", loras=loras)
        self.assertEqual(base + 1, count)
        self.assertEqual(first[0], images[1])

    def test_cancel_during_merge_then_generate(self) -> None:
        base, _, plain = self.run_sequence("plain")
        for next_call, retained in (("plain", 0), ("1", 2)):
            with self.subTest(next_call=next_call):
                count, logs, images = self.run_sequence("1", "!.5+.8", next_call)
                before, after = logs[1].split("cancel during merge", 1)
                self.assertIn(APPLIED, before)
                self.assertIn(APPLIED, after)
                self.assertEqual(base + retained, count)
                self.assertEqual(plain[0] if next_call == "plain" else images[0], images[-1])

    def test_retry_discards_variants_touched_by_a_cancelled_request(self) -> None:
        base, _, _ = self.run_sequence("plain")
        count, logs, images = self.run_sequence("1", "~1", "1", "1")
        self.assertEqual(base + 2, count)
        self.assertIn("cancel at sampling", logs[1])
        self.assertNotIn(APPLIED, logs[1])
        self.assertIn("DGL unloaded 2 idle LoRA variants before image generation", logs[2])
        self.assertEqual(2, logs[2].count(APPLIED))
        self.assertNotIn(APPLIED, logs[3])
        self.assertEqual(images[0], images[2])
        self.assertEqual(images[0], images[3])


if __name__ == "__main__":
    unittest.main()
