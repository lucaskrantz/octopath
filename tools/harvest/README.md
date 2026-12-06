# Harvest tooling

Bulk collection of octopus footage for the manifest in [configs/sources.yaml](../../configs/sources.yaml).
Publisher archives do not always expose a filename-suffixed URL or a checksum the acquirer can verify,
so files are staged under `data/staging/<source_id>/` and registered as `access: local` assets.

```bash
uv run --no-sync python tools/harvest/plan.py    # rebuild plan.json from the cached searches
uv run --no-sync python tools/harvest/stage.py commons figshare inat
uv run --no-sync python tools/harvest/attribution.py   # per-photograph credit for the iNaturalist stills
uv run --no-sync python tools/harvest/emit.py    # append staged assets to configs/sources.yaml
uv run --no-sync octopus data acquire --sources configs/sources.yaml --output data
uv run --no-sync octopus data validate --dataset data --pre-split
```

| File | Role |
| --- | --- |
| `plan.py` | Source grouping, licence text, relevance filtering, asset IDs |
| `stage.py` | Downloads, publisher hash checks, SHA-256, one decode probe per video |
| `emit.py` | Renders staged assets into `configs/sources.yaml` |
| `commons*.py`, `cw.py` | Cached, rate-limit-aware Wikimedia Commons searches |
| `inat_sel.py` | iNaturalist Octopoda sampling (selection only; staging is `stage.py inat`) |
| `attribution.py` | Photograph-level credits for the iNaturalist set in `data/manifests/attribution.json` |
| `*.json` | Cached API results and the current plan |

`stage.py` skips files already staged, so a rerun resumes. Wikimedia limits bulk downloads; its clips are
fetched one at a time with `Retry-After` backoff.

## Continue here

The corpus holds 73 videos from 27 sources and 1,600 iNaturalist photographs from 5 sources, in 1,392
recording groups (4.61 GB of video, 44.1 minutes, plus 0.81 GB of stills) and
`octopus data validate --dataset data --pre-split` exits 0. The harvest and emission steps below are done;
nothing is staged but unemitted.

1. **Wikimedia is complete.** All 47 planned clips are staged (3.34 GB), 46 of them acquired: the
   striped-octopus s001 clip has non-monotonic presentation timestamps and stays out. Includes the four
   `commons-kora27-red-sea` clips and the two pairs in `commons-plos-puzzle-octopus` and
   `commons-plos-sucker-morphology`. On a fresh machine rerun `stage.py commons`, then `emit.py`, then
   `data acquire`; several `429` retries and truncated-packet retries are normal and the backoff is
   intentional.
2. **The iNaturalist photographs are in.** `stage.py inat` fetched all 1,600 `large.jpg` files, and
   `attribution.py` wrote `data/manifests/attribution.json` mapping each `inat-<obs_id>` to its photographer,
   licence, observation URL and taxon. The five `inat-octopoda-<licence>` sources reference that manifest in
   their `attribution` field. Those photos are mostly CC BY-NC, which is why the NC and SA sources are not
   permitted for `demo`.
3. **Widening is next, if wanted.** Roboflow workspaces, UVOT400, FathomNet CLEF and the MBARI Davidson
   Seamount release stay quarantined in `configs/sources.yaml`: each needs registration or per-file rights
   review, and MBARI ships multi-terabyte split archives rather than clip files.

Things that will bite:

- `emit.py` is additive and idempotent — it skips a source whose `source_id` is already in the YAML. To
  change an existing entry, edit it by hand instead of rerunning the emitter.
- Staged entries use `access: local` with references into `data/staging/`, which is gitignored. On another
  machine, rerun `stage.py` first; `plan.json` retains every publisher URL, so nothing is lost.
- Validation decodes every frame of every unannotated video. A failing decode aborts the whole run, so trim
  broken files from `configs/sources.yaml` and `data/manifests/media.json` (and delete the staged and raw
  copies) rather than leaving them for the next agent. Check with `ffmpeg -v error -i <file> -f null -`
  first: Ogg/Theora files built from empty packets decode fine here, so a PyAV-only failure is a decoder
  bug, not a corrupt download.
- Assets are still `unannotated`; `data prepare` and detector training keep failing until reviewed CVAT
  exports land in `data/annotations/incoming` (ticket `T-001`).
