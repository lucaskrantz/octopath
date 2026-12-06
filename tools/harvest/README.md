# Harvest tooling

Bulk collection of octopus footage for the manifest in [configs/sources.yaml](../../configs/sources.yaml).
Publisher archives do not always expose a filename-suffixed URL or a checksum the acquirer can verify,
so files are staged under `data/staging/<source_id>/` and registered as `access: local` assets.

```bash
uv run --no-sync python tools/harvest/plan.py    # rebuild plan.json from the cached searches
uv run --no-sync python tools/harvest/stage.py commons figshare inat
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
| `*.json` | Cached API results and the current plan |

`stage.py` skips files already staged, so a rerun resumes. Wikimedia limits bulk downloads; its clips are
fetched one at a time with `Retry-After` backoff. The iNaturalist photograph set still needs a generated
`data/manifests/attribution.json` for per-observer credits before it is emitted.

## Continue here

The corpus holds 63 videos from 24 sources in 46 recording groups (2.15 GB, 39.3 minutes) and
`octopus data validate --dataset data --pre-split` exits 0. Pick up in this order.

1. **Finish Wikimedia.** Eight clips never downloaded before rate limiting: the four
   `commons-kora27-red-sea` clips (2.4 GB, the best field footage still missing) and the two pairs in
   `commons-plos-puzzle-octopus` and `commons-plos-sucker-morphology`. Run
   `uv run --no-sync python tools/harvest/stage.py commons`, then `emit.py`, then `data acquire`. Expect
   several `429` retries; the backoff is intentional and a rerun resumes at the first missing file.
2. **Add the iNaturalist photographs.** `plan.json` already lists 1,600 observations, one `large.jpg` per
   observation, grouped by observer, date and place. Before emitting, write
   `data/manifests/attribution.json` mapping each `inat-<obs_id>` to its photographer, licence, observation
   URL and taxon, and reference it from the five `inat-octopoda-<licence>` sources. Those photos are mostly
   CC BY-NC, which is why the manifest keeps them out of `demo`.
3. **Only then widen.** Roboflow workspaces, UVOT400, FathomNet CLEF and the MBARI Davidson Seamount release
   stay quarantined in `configs/sources.yaml`: each needs registration or per-file rights review, and MBARI
   ships multi-terabyte split archives rather than clip files.

Things that will bite:

- `emit.py` is additive and idempotent — it skips a source whose `source_id` is already in the YAML. To
  change an existing entry, edit it by hand instead of rerunning the emitter.
- Staged entries use `access: local` with references into `data/staging/`, which is gitignored. On another
  machine, rerun `stage.py` first; `plan.json` retains every publisher URL, so nothing is lost.
- Validation decodes every frame of every unannotated video. A failing decode aborts the whole run, so trim
  broken files from `configs/sources.yaml` and `data/manifests/media.json` (and delete the staged and raw
  copies) rather than leaving them for the next agent.
- Assets are still `unannotated`; `data prepare` and detector training keep failing until reviewed CVAT
  exports land in `data/annotations/incoming` (ticket `T-001`).
