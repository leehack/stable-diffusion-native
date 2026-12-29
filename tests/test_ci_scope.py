import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from ci_scope import changed_paths, docs_only


class ScopeTests(unittest.TestCase):
    def test_docs_only(self):
        self.assertTrue(docs_only([
            "README.md", "AGENTS.md", "patches/README.md", "docs/sub dir/record.md",
        ]))

    def test_any_other_change_requires_full_validation(self):
        for path in (
            "src/wrapper.cpp",
            "third_party/stable-diffusion.cpp",
            "unknown.lock",
            "docs/input.json",
            "tests/fixtures/vulkan/README.md",
            "LICENSE",  # Input to tools/package_release.py.
            ".github/workflows/validate.yml",
        ):
            with self.subTest(path=path):
                self.assertFalse(docs_only(["README.md", path]))

    def test_empty_diff_requires_full_validation(self):
        self.assertFalse(docs_only([]))

    def test_renames_in_both_directions_and_doc_deletion(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            def git(*args):
                return subprocess.check_output(["git", "-C", directory, *args], text=True).strip()

            git("init", "-q")
            git("config", "diff.renames", "true")
            doc = root / "docs/qualification record.md"
            doc.parent.mkdir()
            doc.write_text("Qualification record\n")
            git("add", ".")
            docs = git("write-tree")
            git("mv", str(doc.relative_to(root)), "native.cpp")
            native = git("write-tree")
            (root / "native.cpp").unlink()
            git("add", "-u")
            empty = git("write-tree")

            for base, head in ((native, docs), (docs, native)):
                paths = changed_paths(base, head, cwd=root)
                self.assertCountEqual(paths, ["docs/qualification record.md", "native.cpp"])
                self.assertFalse(docs_only(paths))

            paths = changed_paths(docs, empty, cwd=root)
            self.assertEqual(paths, ["docs/qualification record.md"])
            self.assertTrue(docs_only(paths))

    def test_missing_diff_never_emits_docs_only(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "output"
            result = subprocess.run(
                [sys.executable, ROOT / "tools/ci_scope.py"],
                cwd=ROOT,
                env={**os.environ, "BASE_SHA": "missing-ci-scope-base", "GITHUB_OUTPUT": str(output)},
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(output.read_text(), "docs_only=false\n")


class WorkflowTests(unittest.TestCase):
    def test_validation_jobs_follow_scope_and_keep_artifact_dependencies(self):
        workflow = (ROOT / ".github/workflows/validate.yml").read_text()
        blocks = re.split(r"^  ([a-z][a-z-]*):\n", workflow.split("\njobs:\n", 1)[1], flags=re.M)
        jobs = dict(zip(blocks[1::2], blocks[2::2]))
        self.assertIn("  workflow_dispatch:\n", workflow.split("\njobs:\n", 1)[0])
        full_jobs = {
            "tools", "dart-vm", "macos-tools", "exit-teardown", "linux-asan-native",
            "build", "build-apple",
        }
        self.assertEqual(set(jobs), full_jobs | {
            "scope", "docs-tools", "metal-os-floor", "apple-xcframework",
        })
        full_condition = (
            "!cancelled() && (needs.scope.result != 'success' || "
            "needs.scope.outputs.docs_only != 'true')"
        )
        for job in sorted(full_jobs):
            with self.subTest(job=job):
                self.assertIn("    needs: scope\n", jobs[job])
                self.assertIn("    if: ${{ " + full_condition + " }}\n", jobs[job])
        self.assertIn("    needs: scope\n", jobs["docs-tools"])
        self.assertIn("    if: needs.scope.outputs.docs_only == 'true'\n", jobs["docs-tools"])
        self.assertIn("-p test_ci_scope.py", jobs["docs-tools"])
        self.assertIn("if: github.event_name == 'pull_request'", jobs["scope"])
        self.assertIn("fetch-depth: 0", jobs["scope"])
        self.assertIn("BASE_SHA: ${{ github.event.pull_request.base.sha }}", jobs["scope"])
        self.assertIn("python3 tools/ci_scope.py", jobs["scope"])
        self.assertIn("steps.classify.outcome == 'success'", jobs["scope"])
        for job, needs in (("metal-os-floor", "build-apple"), ("apple-xcframework", "[build, build-apple]")):
            with self.subTest(job=job):
                self.assertIn(f"    needs: {needs}\n", jobs[job])
                self.assertNotIn("\n    if:", jobs[job])


if __name__ == "__main__":
    unittest.main()
