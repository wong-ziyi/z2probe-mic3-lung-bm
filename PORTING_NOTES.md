# Porting notes

`z2probe-mic3-lung-bm` was exported file by file from an explicit list and audited before it was written.

- v2.0.0 is a new commit on top of the public v1.0.0 history; `LICENSE` and `artifacts/manifest.json` are the v1.0.0 files, unchanged. Never push or merge commits, branches or tags of another repository.
- The Viewer Pages workflow is started by hand and serves only the viewer files pinned in it. Re-stage to change any of them.
- Keep weights, datasets and run outputs out of Git. Pin them in `artifacts/manifest.json`.
- Check the licence of every figure and dashboard image before it is committed.
- Versions follow Semantic Versioning 2.0.0. `pyproject.toml` starts at `2.0.0`. Each release is an annotated tag, `git tag -a vX.Y.Z -m "..."`, on a commit whose `pyproject.toml` declares `X.Y.Z` (`1.0.0rc1` for `v1.0.0-rc.1`). A published tag is never moved or deleted.
- `src/mic_agent/tasks.py` lists tasks for twin adapters that are not included here (dtm_afm, dtm_stem, sparse). Using one raises an ImportError that says so.

Repository topics: `microscopy`, `electron-microscopy`, `basement-membrane`, `positive-unlabelled`, `morphometry`, `reproducibility`, `mic-hackathon-3`.
