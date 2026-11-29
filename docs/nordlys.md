# Nordlys: why we vendored our own router

The plan was to use [Nordlys](https://github.com/Nordlys-Labs/nordlys) as the routing
layer — it implements the same cluster-based routing as UniRoute (arXiv 2502.08773),
which is exactly what we need, just applied to responder models rather than judges.

We hit installation and API problems on the dev machine (Intel mac, x86_64) and moved to
our own ~180-line implementation in [`src/moj/routing/router.py`](../src/moj/routing/router.py).
Nordlys remains an optional extra (`uv sync --extra nordlys`) so it can be benchmarked as a
baseline on Linux/Modal.

## What blocked us

**1. `numba` is a hard dependency, and it makes Nordlys uninstallable on Intel macs.**
`nordlys` requires `numba>=0.56`, which resolves to a `llvmlite` that ships **arm64-only**
macOS wheels from 0.46 onward. On x86_64 macOS pip falls back to building llvmlite from
source, which needs a matching LLVM toolchain and fails:

```
subprocess.CalledProcessError: Command '[.../python', '.../llvmlite/0.48.0/src/ffi/build.py']'
    returned non-zero exit status 1.
hint: `llvmlite` (v0.48.0) was included because `moj` depends on `nordlys` (v0.8.0)
      which depends on `numba` (v0.66.0) which depends on `llvmlite`
```

Workaround (what we used to get it installed): constrain `llvmlite<0.46` and `numba<0.62`
on darwin/x86_64. `numba` appears to be needed only by `umap-learn`/`hdbscan`, i.e. by
optional clustering backends — so it would be better as an extra than a core dependency.

**2. The `cpu` extra pulls a torch version with no Intel-mac wheels.**
`nordlys[cpu]` → `sentence-transformers>=5.2` → `torch>=2.4`, and torch dropped x86_64
macOS wheels after 2.2.x. Pinning `torch<2.3` then breaks `sentence-transformers` and
`transformers` (both require ≥2.4), and torch 2.2.2 additionally fails against numpy 2:

```
NameError: name 'torch' is not defined   # transformers disabled torch, then used it
UserWarning: Failed to initialize NumPy: _ARRAY_API not found
```

This is upstream-of-Nordlys ecosystem drift, but it means the documented install path has
no working configuration on Intel macs.

**3. The documented API doesn't match the code.**
`Trainer`'s class docstring and the `nordlys/README.md` advertise:

```python
fitted = trainer.fit_clusters(train_ds)
scored = trainer.score_clusters(fitted, val_ds)
router = trainer.build(fitted, scored)
```

None of those three methods exist. The real methods are `fit_structure`, `calibrate`,
`compile` (plus the convenience `fit_router`). The private validators are named
`_validate_fit_clusters` / `_validate_score_clusters`, so the rename looks like a leftover.

**4. `calibrate()` hard-fails on any empty (cluster, judge) cell.**

```python
raise ValueError(f"No training data for {zero_count} cluster-model combination(s). ...")
```

Our setting has this happen routinely: with K clusters and N judges you need every judge
evaluated in every cluster, so one sparse cluster kills the whole fit. Our implementation
falls back to the judge's global error rate for empty cells instead, which keeps large-K
sweeps usable. A `min_samples`/fallback policy would make Nordlys much more robust here.

**5. Targets are restricted to `0|1`.**
`validate_targets` rejects anything else. Graded judge quality (agreement fraction,
mean score) has to be binarized before it can be used, which throws away signal. Since
`_calc_scores` just averages the values into a 0–1 per-cluster score, accepting floats in
`[0, 1]` would work with no other changes.

## What we built instead

`JudgeRouter` follows UniRoute §5.1 directly: K-means over prompt embeddings, per-cluster
per-judge error vectors, and cost-adjusted `argmin` routing. It is torch-optional (the
embedding backend is pluggable, with a hashing vectorizer for machines that can't run
sentence-transformers), accepts sparse calibration data, and persists to a plain
npz + json checkpoint. Tests: [`tests/test_router.py`](../tests/test_router.py).
