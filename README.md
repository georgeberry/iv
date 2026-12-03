# iv

![Four agents happily working in separate colorful lanes](assets/iv-agents-in-lanes.jpeg)

**Keep agents focused and do replicable data science work.**

`iv` forces code to follow a set of strict guidelines that prevents agents from doing things like constructing dependency cycles, sideloading data, and building on top of stale data.

`iv` is designed for local and bespoke data science work that values correctness and legibility. 

`iv` loudly complains when code does not follow its rules, and its rules are designed to help agents focus on specific parts of the overall process without getting sidetracked or confused.

## Install

```bash
uv add "iv @ git+https://github.com/georgeberry/iv"
# or
pip install "iv @ git+https://github.com/georgeberry/iv"
```

## Quick start

```python
import polars as pl
from iv import Pipeline

iv = Pipeline(tree="data", project=".", code=["pipeline.py"])

@iv.data(
    dataset="raw/scores/",
    part="season",
    universe=["2024", "2025"],
    why="official season exports",
)
def scores(season):
    return pl.DataFrame({"season": [season], "points": [100]})

@iv.data(
    dataset="processed/features/",
    part="season",
    universe=["2024", "2025"],
    why="score features by season",
)
def features(
    season,
    scores=iv.same_part(scores, why="scores for this season"),
):
    return scores.with_columns((pl.col("points") * 2).alias("points_x2"))
```

Configure the CLI in `pyproject.toml`:

```toml
[tool.iv]
instance = "pipeline:iv"
```

Then run:

```bash
iv preflight
iv run
iv status
```

## Declarations

- `iv.source(...)` declares a dataset supplied outside the pipeline.
- `@iv.data(...)` declares a stage producing one dataset.
- `iv.dataset(...)` gives a dataset a reusable name or shared schema.
- `@iv.step(output={...})` declares a multi-output stage. With no output, it is an action
  and runs whenever called.

Stage parameters declare reads:

| Selector | Shards selected |
| --- | --- |
| `iv.all_of(data, why=...)` | Every shard |
| `iv.same_part(data, why=...)` | The current output partition |
| `iv.before_part(data, why=..., inclusive=False)` | Earlier partitions |
| `iv.after_part(data, why=..., inclusive=False)` | Later partitions |
| `iv.between(data, why=..., ge=..., lt=...)` | A bounded range |
| `iv.parts(data, why=..., season=[...])` | Explicit partition values |
| `iv.own_last_copy(why=...)` | The stage's previous output for append/update workflows |

For a `(season, cutoff)` stage reading season-only history, use
`iv.before_part(data, key="season", preserve=(), inclusive=True, why=...)`.
By default range selectors preserve the other dimensions of the consumer;
`preserve=()` explicitly selects only the range dimension.

Use `optional=True` when no matching shard is valid and `as_paths=True` when the function
needs paths instead of loaded values. `iv.PART` is available inside range bounds.

Set `part="season"` for one shard per call, a tuple for composite partitions, or a mapping
such as `part={"source": "ncaa"}` for a literal shard. `universe=` tells `iv run` which
dynamic partitions to enumerate. `split=True` means one call returns all partitions as a
mapping.

For permanent audit history, use `append=True` with one timestamp partition key:

```python
@iv.data(dataset="dq/", ext=".json", part="audit", append=True,
         why="retain a quality report for every run")
def dq(audit, rows=iv.all_of(comparisons, why="source comparisons")):
    return {"audit_id": audit, "rows": rows.to_dicts()}
```

Every call or selected `iv run` generates a fresh UTC timestamp plus a UUID and
commits a new partition through the normal staged writer. The generated value is
available as the parameter named by `part=`; an `out` parameter works as usual.
The graph records the output, unchanged inputs do not skip it, and `iv gc` retains
all historical partitions. Explicitly rebuilding an old partition is rejected.
This also works with `@iv.step(output={...})`, sharing one timestamp across outputs.
Do not combine it with `universe=`, `once=True`, fixed partitions, or `split=True`.
Determinism checks skip append-only stages because each run intentionally differs.

Optionally declare the pipeline's complete partition vocabulary and value contracts:

```python
from iv import Partition

iv = Pipeline(..., partitions={
    "season": Partition(type=int),
    "league": Partition(type=str, choices={"nba", "wnba"}),
})
```

Values remain strings inside stages and shard names, with the existing natural string
ordering. The declared type validates and canonicalizes them (`"02026"` becomes `"2026"`),
and undeclared keys are refused. Give an external dataset a layout with
`iv.source("raw/feed/", why="...", part="season")`; reads then reject old incompatible
shards and `iv gc raw/feed/` can remove them automatically.

Every dynamic stage run through `iv run` needs its own `universe=`. Direct calls and an
explicit `for_each([...])` already name the shards to build and do not need one.

Use `version=` to invalidate a stage deliberately. Use `schema=` on sources or datasets
to enforce an exact ordered Polars schema. Supported stored values are DataFrames
(`.parquet`), JSON-compatible dictionaries/lists (`.json`), picklable values (`.pkl`), and
strings (`.html`). A stage may accept `out` and write its staged file directly.

## CLI

| Command | Purpose |
| --- | --- |
| `iv --instance module:attr COMMAND` | Use a pipeline other than the configured default |
| `iv run` | Run in dependency order and stream each stage's stdout and stderr |
| `iv run --up-to STAGE` | Run a stage and its prerequisites |
| `iv run --up-to-excluding STAGE` | Run only a stage's prerequisites |
| `iv run --from STAGE` | Run a stage and descendants; require current upstreams |
| `iv run --only STAGE` | Run one stage; require current upstreams (including `on_demand=True` stages) |
| `iv run --only STAGE --force` | Run despite stale upstreams; does not rebuild them |
| `iv run [selection] --dev PATH --force` | Clone remote state into PATH, then run the selected work locally without publishing |
| `iv run --part season=2025` | Filter partitioned work; repeat for composite keys |
| `iv run --log run.log` | Save merged stdout, stderr, and outcomes incrementally |
| `iv fetch PATH` | Download remote production state into a new local directory |
| `iv fetch PATH --replace` | Atomically replace an existing local snapshot |
| `iv determinism --only STAGE` | Run a stage twice in isolated temporary output trees and compare content |
| `iv determinism --only STAGE --part season=2025` | Audit one partition of a stage |
| `iv determinism --sample` | Audit every stage at its last declared partition |
| `iv status` | Show current, maybe, and stale shards |
| `iv plan` | Show rebuilds and conditional downstream work |
| `iv why DATASET` | Show shard fingerprints, keys, inputs, and status |
| `iv graph [--focus STAGE]` | Print every declared edge, optionally limited to one stage's cone |
| `iv stage NAME` | Show a stage's reads and writes |
| `iv impact STAGE` | Show what may run if a stage changes |
| `iv impact STAGE --tick` | Show possible impact if all output shards change |
| `iv impact STAGE --tick --tick-part season=2025` | Tick one existing output partition |
| `iv preflight` | Check undefined names, missing modules, and cycles |
| `iv check [--trace FILE]` | Validate declarations and optionally compare a trace |
| `iv drift [--trace FILE]` | Compare code with a recorded run |
| `iv verify [DATASET]` | Re-fingerprint shards and verify their filenames |
| `iv gc [DATASET]` | Remove superseded shards and partitions outside declared universes |
| `iv gc DATASET --partition-key season` | Drop shards outside an explicitly named layout |
| `iv viz --out dag.png [--plain]` | Render every declared edge as an image |
| `iv viz --out dag.html --html` | Render an interactive DAG with every declared edge |

## Safety

Within an active stage, reads and writes under the data tree must go through declared
`iv` inputs and outputs. `iv` rejects undeclared I/O, conflicting writers, invalid
partition selectors, missing required shards, schema mismatches, and nested stage calls.

Runtime files outside the data tree can be approved on the pipeline:

```python
iv = Pipeline(
    tree="data",
    allow_reads=["/etc/ssl/", "~/.netrc", "/dev/nvidia0", "/sys/"],
    allow_writes=["tmp/runtime/"],
)
```

`allow_reads` covers reads and directory/existence probes; `allow_writes` covers
writes and removals. Both default to empty. Read/write handles require both.
Existing directories allow descendants; files allow only that exact path. End a
string with `/` to declare a directory that does not exist yet. Paths expand `~`
and resolve relative to `project` (or the construction working directory).
Permissions are normalized at construction; symlinks cannot escape an approved
directory. Cloud URLs are not accepted here; use declared sources or `external=`.

These lists replace built-in hardware, credential, certificate, and timezone
exceptions. Python implementation resources and IV's declared inputs and staged
outputs remain supported automatically. Local side writes now require explicit
approval too. Runtime permissions never override data-tree declarations, and are
not fingerprinted inputs: data that should trigger rebuilds belongs in the graph.

## Development

```bash
uv sync
uv run pytest
uv run python example.py
```

MIT licensed.


Remote `iv run` snapshots omit historical files for append-only output datasets
with no declared readers. New audit outputs are still published; omitted remote
history is preserved, including when completed stages are published after a later
failure. Append-only datasets read by any declared stage (including on-demand
stages) are retained. `iv fetch` downloads the complete tree except explicitly excluded prefixes. Snapshot
logs report the number of skipped files; the remote listing still covers the tree.


### Local-only dataset prefixes

Set `Pipeline(..., remote_exclude=("experiments/",))` to omit these relative dataset prefixes from remote snapshots, `iv fetch`, and uploads (including failure checkpoints). Matching is directory-boundary aware; `experiments_other/` is unaffected. Excluded remote objects are not automatically deleted. Local pipeline runs can read and write excluded datasets normally. Attempting to build an excluded dataset during a remote run raises an error; use a local tree or `--dev PATH`. This setting does not change `on_demand` scheduling semantics.

### Scoped remote runs

`iv run --from STAGE` selects the stage and its descendants before transferring
remote data. IV downloads their declared input datasets (including boundary
parents) and existing output datasets needed for cache checks and safe publication.
It does not download the payloads of more distant ancestors or unrelated branches.
Upstream freshness is checked against remote shard metadata before creating the
partial local snapshot; stale ancestors still cause an error unless `--force` is
explicitly passed. Omitted remote files are never treated as deletions.

The same dataset scoping applies to `--only`, `--up-to`, and `--up-to-excluding`,
including development runs. This scopes whole datasets, not individual partitions;
`--part` still filters execution. Plain `iv run` and `iv fetch` retain full-tree
behavior (subject to configured exclusions).

## Remote writer coordination

GCS state trees have one writer lock per exact output-root URI. `iv run`,
`iv determinism`, and `iv gc` acquire it before inspecting/downloading mutable
state, and hold it until publication or cleanup finishes. Local commands using
that same GCS root coordinate with cloud jobs. Different league roots can run
independently. All writers must use this IV version; older writers ignore locks.
Use non-overlapping state roots (a parent root and its child are not independent
safe write namespaces).

Contention exits with status **75**, before downloading or changing data. Set
`IV_LOCK_WAIT_SECONDS=300` to wait up to five minutes, then fail if still busy.
An hourly caller may explicitly treat status 75 as deferred work; other errors
must remain failures. Read-only inspection and `iv fetch` do not acquire locks.
This coordinates GCS state writes, not separate local-only trees or direct SDK
writes outside IV's managed run lifecycle.

`iv lock-status` shows the owner ID, host/PID, Cloud Run execution (if available),
and Unix timestamps for acquisition and the latest heartbeat. Heartbeats renew
every 30 seconds. Ownership/heartbeat failures prevent publishing. Lock records
live under the bucket's `.iv-locks/` prefix, outside normal state datasets.

A stale heartbeat **does not automatically unlock the tree**. IV's multi-object
publisher cannot fence a paused process's in-flight writes, so automatic lease
stealing would reintroduce the race. After a crash, first verify that the owner
process (and outstanding uploads) has stopped, then recover explicitly:

```bash
iv lock-status
iv unlock --owner OWNER_UUID --confirm-owner-stopped
```

Unlocking checks both the owner UUID and GCS object generation. Never unlock a
running or paused process. A successful normal run releases its lock; a network
failure can deliberately leave a lock requiring inspection. If an earlier
uncoordinated run left duplicate shards, repair them with the now-locked `iv gc`
and rebuild from retained sources before resuming refreshes.
