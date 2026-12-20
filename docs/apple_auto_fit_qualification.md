# Apple auto-fit disk fallback qualification

On every upstream bump that retains `auto_fit_disk_fallback.patch`, run these
checks on a physical Mac with working Metal generation. Hosted macOS CI
compiles the carry and skips the Metal cases when its device cannot generate.
The suite creates its own weights.

## Run the guarded context suite

In a clean scratch checkout of the candidate, run the following on Apple
Silicon. Use `macos-x64` in both commands on an Intel Metal Mac.

```bash
git submodule update --init --recursive
python3 tools/build.py build --target macos-arm64 --jobs 4
SD_RUNTIME_API_TARGET=macos-arm64 SD_REQUIRE_RUNTIME=1 SD_REQUIRE_METAL_GENERATION=1 \
  python3 -m unittest -v tests.test_context_create_runtime
```

Require all tests to pass without skips. The two environment flags make a
missing runtime or unusable Metal device fail the suite. Record the owner and
upstream commits, Mac model, macOS and Xcode versions, dylib SHA-256 and
verbose test output in the bump's qualification record.

| Case | What the suite checks |
| --- | --- |
| H1 | An over-budget Metal plan moves all three components to disk, reuses them at generation and matches explicit-disk output. |
| H2 | An intermediate budget moves only the decoder. |
| H3 | A plan that fits in GPU memory or RAM keeps its weights resident. |
| H4 | A tight RAM budget preserves CPU placement. |
| H5 | Automatic disk placement suppresses model read-ahead and matches explicit-disk output. |
| H6 | A fitting lazy Metal plan still queues model read-ahead. |

## Check the mutation controls

In the scratch checkout, change one condition at a time in the generated
`build/<target>/patched/auto_fit_disk_fallback/src/dgl/run_plan.cpp` from the
positive build. Leave the submodule untouched. Rebuild each variant with
`cmake --build build/<target> --config Release -j 4`, check that CMake kept
the edited source, and copy the resulting `build/<target>/bin/libstable-diffusion.dylib`
to `bin/<target>/lib/` before rerunning the suite above. Treat those staged
libraries as test fixtures. Start each variant from the original generated
source.

| Mutation | Expected result |
| --- | --- |
| M1 | Disable the Apple disk placement loop. H1 and H2 fail on placement. |
| M2 | Remove the disk loop's GPU-budget guard. H4 fails on CPU placement. |
| M3 | Walk placement priorities in forward order. H2 fails on decoder placement. |
| M4 | Omit the `entry.memory` refresh after disk placement. H2 fails on placement. |
| M5 | Remove the disk loop's `!entry.automatic` guard. Record the expected survivor. Guarded creation rejects explicit `params_backend` with `max_vram`, so this suite cannot isolate that guard. |
| M6 | Remove the read-ahead suppression hunk. H5 fails on queued model read-ahead. |

Record which assertions caught each mutation. Restore the positive source
and rerun `tools/build.py` with the same target and job count to restage the
unmodified runtime. Verify the restored dylib SHA-256 and rerun the positive
suite. The [master-1236 qualification](upstream_1236_qualification.md#mutation-checks)
records the original controls.
