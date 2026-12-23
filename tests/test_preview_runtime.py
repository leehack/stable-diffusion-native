"""Run opt-in sampling previews against cached SD Turbo and SDXS models."""

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from test_exit_teardown_runtime import (
    LINUX_TARGET, PREVIEW_MODEL, REPO_ROOT, SANITIZER, TARGET, build, build_test, sanitized_library,
)


MODELS = ("sd_turbo-f16-q8_0.gguf", PREVIEW_MODEL)


@unittest.skipUnless(os.environ.get("SD_PREVIEW_MODEL_DIR"), "set SD_PREVIEW_MODEL_DIR")
class PreviewRuntimeTest(unittest.TestCase):
    def test_cached_models(self):
        model_dir = Path(os.environ["SD_PREVIEW_MODEL_DIR"])
        target = build.TARGETS[LINUX_TARGET] if LINUX_TARGET else TARGET
        library = (sanitized_library(SANITIZER, target) if SANITIZER else
                   build.BIN_ROOT / target.name / "lib" / target.library)
        self.assertTrue(library.is_file(), f"build {target.name} first")
        backends = ("cpu", "Vulkan0") if LINUX_TARGET and "vulkan" in target.accelerators else (
            ("cpu",) if LINUX_TARGET else ("MTL0", "cpu")
        )
        with tempfile.TemporaryDirectory(prefix="sd-preview-runtime-") as directory:
            probe = Path(directory) / "preview_runtime_test"
            flags = [f"-fsanitize={SANITIZER}"] if SANITIZER else []
            build_test(library, probe, *flags, source=REPO_ROOT / "tests/native/preview_runtime_test.cpp")
            for model in MODELS:
                for backend in backends:
                    for mode in ("compare", "0", "1", "2"):
                        with self.subTest(model=model, backend=backend, mode=mode):
                            self.assertTrue((model_dir / model).is_file(), f"missing {model}")
                            result = subprocess.run([str(probe), str(model_dir / model), backend, mode],
                                                    capture_output=True, text=True, timeout=1200)
                            self.assertEqual(0, result.returncode, result.stdout + result.stderr)
                            for line in result.stdout.splitlines():
                                if line.startswith(("model=", "interval=", "ordinary_repeat=")):
                                    print(line, flush=True)
