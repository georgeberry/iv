"""The id, end to end on a three-node pipeline, through the `@iv.step` decorator.

    raw/games.parquet ──► processed/team_stats.parquet ──► processed/ratings.parquet

Every test here is a property of the rule, not of an implementation detail. If one of
these fails the package is not doing its job, whatever else passes.
"""
from __future__ import annotations

import polars as pl
import pytest

from conftest import write_stage
from iv import Invalidator

GAMES = pl.DataFrame({
    "game_id": [1, 2, 3],
    "team": ["A", "B", "A"],
    "pts": [90, 85, 100],
})

STATS = '''
    import polars as pl
    from conftest_pipeline import iv

    @iv.step("processed/team_stats.parquet",
             why="season points by team; the rating denominator", code=False)
    def build(out):
        games = pl.read_parquet(iv.reads(
            "raw/games.parquet", why="one row per team per game"))
        games.group_by("team", maintain_order=True).agg(
            pl.col("pts").sum()).write_parquet(out)
'''

RATINGS = '''
    import polars as pl
    from conftest_pipeline import iv

    @iv.step("processed/ratings.parquet",
             why="team ratings the app renders", terminal=True, code=False)
    def build(out):
        stats = pl.read_parquet(iv.reads(
            "processed/team_stats.parquet", why="season points by team"))
        stats.with_columns((pl.col("pts") / 100).alias("rating")).write_parquet(out)
'''


@pytest.fixture
def pipe(project, iv):
    """The two stage files on disk, plus the in-process functions that mirror them.

    The files exist because the static scan needs real source to read; the callables are
    what the tests invoke, so a test is one process rather than four.
    """
    write_stage(project, "stages/build_stats.py", STATS)
    write_stage(project, "stages/build_ratings.py", RATINGS)
    write_root(project)

    @iv.step("processed/team_stats.parquet",
             why="season points by team; the rating denominator", code=False)
    def stats(out):
        games = pl.read_parquet(iv.reads(
            "raw/games.parquet", why="one row per team per game"))
        games.group_by("team", maintain_order=True).agg(
            pl.col("pts").sum()).write_parquet(out)

    @iv.step("processed/ratings.parquet",
             why="team ratings the app renders", terminal=True, code=False)
    def ratings(out):
        stats_df = pl.read_parquet(iv.reads(
            "processed/team_stats.parquet", why="season points by team"))
        stats_df.with_columns((pl.col("pts") / 100).alias("rating")).write_parquet(out)

    def run():
        iv.state.reset()
        return [stats(), ratings()]

    return run


def write_root(project, frame=GAMES, **kw):
    p = project / "data" / "raw" / "games.parquet"
    p.parent.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(p, **kw)


# ── the tests ─────────────────────────────────────────────────────────────────

def test_cold_build_then_a_no_op_run(pipe):
    assert pipe() == [True, True]
    assert pipe() == [False, False], "a second run with no change must do nothing"


def test_moved_root_propagates_the_whole_way_down(project, iv, pipe):
    pipe()
    write_root(project, GAMES.vstack(pl.DataFrame(
        {"game_id": [4], "team": ["B"], "pts": [77]})))

    iv.state.reset()
    assert iv.why_stale("processed/team_stats.parquet").startswith(
        "input moved: raw/games.parquet")
    assert pipe() == [True, True], "both stages must rebuild"


def test_identical_rows_different_bytes_move_nothing(project, pipe):
    """The property the whole design rests on: a fetcher that rewrites its output every
    run must not invalidate the world."""
    write_root(project, compression="zstd")
    pipe()
    write_root(project, compression="snappy")          # same rows, different bytes
    assert pipe() == [False, False]


def test_touching_mtime_moves_nothing(project, pipe):
    pipe()
    (project / "data" / "raw" / "games.parquet").touch()
    assert pipe() == [False, False]


def test_reordered_root_rows_move_nothing_by_default(project, pipe):
    pipe()
    write_root(project, GAMES.reverse())
    assert pipe() == [False, False]


def test_data_version_bump_rebuilds_everything(project, pipe, iv):
    pipe()
    bumped = Invalidator(data_root=iv.data_root, data_version="v2",
                         source_dirs=["stages"], project_root=iv.project_root)
    assert bumped.why_stale("processed/team_stats.parquet") == \
        "data_version bumped: v1 -> v2"
    assert bumped.why_stale("processed/ratings.parquet") == \
        "data_version bumped: v1 -> v2"


def test_a_current_check_reads_no_derived_artifact_off_disk(pipe, monkeypatch, iv):
    """A derived input's id is a dict lookup. Only the roots are fingerprinted."""
    pipe()
    from iv import fingerprint
    seen = []
    real = fingerprint.compute
    monkeypatch.setattr(fingerprint, "compute",
                        lambda p, how="data": (seen.append(str(p)), real(p, how))[1])
    iv.state.reset()
    assert iv.is_current("processed/ratings.parquet")
    assert not any("processed/" in s for s in seen), seen


def test_a_raise_inside_a_step_stamps_nothing(project, iv):
    write_root(project)
    write_stage(project, "stages/broken.py", '''
        import polars as pl
        from conftest_pipeline import iv

        @iv.step("processed/team_stats.parquet", why="never finished", code=False)
        def build(out):
            pl.read_parquet(iv.reads("raw/games.parquet", why="the source"))
            out.write_bytes(b"partial")
            raise RuntimeError("the fit diverged")
    ''')

    @iv.step("processed/team_stats.parquet", why="never finished", code=False)
    def build(out):
        pl.read_parquet(iv.reads("raw/games.parquet", why="the source"))
        out.write_bytes(b"partial")
        raise RuntimeError("the fit diverged")

    with pytest.raises(RuntimeError, match="diverged"):
        build()
    iv.state.reset()
    assert iv.why_stale("processed/team_stats.parquet") == "never stamped"
    assert (project / "data" / "processed" / "team_stats.parquet").exists(), \
        "the partial file is on disk — which is exactly why the stamp must not be"


def test_a_step_returns_whether_it_ran(pipe):
    assert pipe() == [True, True]
    assert pipe() == [False, False]


def test_force_overrides_the_guard(project, iv, pipe):
    pipe()
    iv.force = True
    assert pipe() == [True, True]


def test_two_ivs_are_independent(project, iv):
    """No globals: a second pipeline over the same tree has its own state and version."""
    other = Invalidator(data_root=project / "data2", data_version="other-1",
                        source_dirs=["stages"], project_root=project)
    assert other.data_root != iv.data_root
    assert other.state.dir != iv.state.dir
    assert iv.data_version == "v1" and other.data_version == "other-1"


def test_data_version_is_required():
    from iv import ConfigError
    with pytest.raises(ConfigError, match="data_version is required"):
        Invalidator(data_root="/tmp/x", data_version="")


def test_bookkeeping_suppresses_the_input_too_not_just_the_trace(project, iv, pipe):
    """`bookkeeping()` marks I/O as the pipeline inspecting ITSELF.

    Suppressing only the trace while still registering the input is worse than not
    suppressing at all: the artifact silently gains a dependency on a file it never used,
    and the trace no longer shows where that dependency came from. That is exactly what
    happened when a migrated stage also stamped an older manifest, whose fingerprint
    reads a raw feed — the raw feed became an input of the stage.
    """
    pipe()
    write_root(project)

    @iv.step("processed/self_inspecting.parquet", why="reads under bookkeeping",
             terminal=True, code=False)
    def build(out):
        pl.read_parquet(iv.reads("raw/games.parquet", why="a real input")).write_parquet(out)
        with iv.bookkeeping():
            iv.reads("processed/team_stats.parquet", why="inspected, not consumed")

    build()
    iv.state.reset()
    assert list(iv.record_of("processed/self_inspecting.parquet")["in"]) == \
        ["raw/games.parquet"]


def test_a_module_level_read_is_every_steps_input(project, iv):
    """`SRC = iv.reads(...)` at module scope executes before any step and feeds all of
    them. Clearing the read set on step entry dropped it — an UNDER-declaration, the
    unsafe direction: the artifact would not rebuild when that input moved.

    Found on a real dump whose source parquet was resolved once at import.
    """
    write_root(project)
    module_level = iv.reads("raw/games.parquet", why="resolved once, at import")
    assert module_level.exists()

    @iv.step("processed/from_module_scope.parquet", why="reads nothing of its own",
             terminal=True, code=False)
    def build(out):
        pl.read_parquet(module_level).write_parquet(out)

    build()
    iv.state.reset()
    assert list(iv.record_of("processed/from_module_scope.parquet")["in"]) == \
        ["raw/games.parquet"]


def test_one_steps_reads_are_not_inherited_by_the_next(project, iv):
    """Module scope is shared; a step's own reads are not. Capturing the inherited set
    once is what keeps step B from picking up step A's inputs."""
    write_root(project)

    @iv.step("processed/first.parquet", why="reads the root", code=False)
    def first(out):
        pl.read_parquet(iv.reads("raw/games.parquet", why="only first reads this")) \
          .write_parquet(out)

    @iv.step("processed/second.parquet", why="reads nothing", terminal=True, code=False)
    def second(out):
        pl.DataFrame({"a": [1]}).write_parquet(out)

    first()
    second()
    iv.state.reset()
    assert list(iv.record_of("processed/second.parquet")["in"]) == []


def test_an_input_that_became_declared_says_so(project, iv):
    """An input the pipeline WRITES contributes its stamped id; before anything stamped
    it, it was read as a root and contributed its fingerprint. Same bytes, different
    term. Reported as `input moved` it reads as "your data changed" and sends someone
    looking for a change that never happened — which is exactly what it did."""
    import polars as pl
    from conftest import write_stage
    from tests.test_partition import run

    (project / "pipeline.py").write_text(
        'from iv import Invalidator\n'
        'iv = Invalidator(data_root="data", data_version="v1", source_dirs=["stages"])\n')
    (project / "data" / "raw").mkdir(parents=True)
    pl.DataFrame({"x": [1]}).write_parquet(project / "data" / "raw" / "seed.parquet")

    # Built while `raw/seed.parquet` is an unstamped root.
    write_stage(project, "stages/uses.py", '''
        import polars as pl
        from pipeline import iv

        @iv.step("processed/out.parquet", why="the output")
        def build(out):
            pl.read_parquet(iv.reads("raw/seed.parquet", why="the seed")).write_parquet(out)
        build()
    ''')
    run(project, "stages/uses.py")

    # Now a stage claims it — same bytes, rewritten identically.
    write_stage(project, "stages/makes.py", '''
        import polars as pl
        from pipeline import iv

        with iv.writes("raw/seed.parquet", why="the seed") as p:
            pl.DataFrame({"x": [1]}).write_parquet(p)
    ''')
    run(project, "stages/makes.py")

    why = iv.why_stale("processed/out.parquet")
    assert why is not None and "became declared" in why, why
    assert "unchanged" in why


def test_a_clock_artifact_does_not_answer_to_the_global_version(project):
    """A fetched feed is not a function of the code that consumes it.

    Folding the global version into a `clock` artifact reported every raw file as behind
    after every bump, permanently: the fetcher is conditional and correctly will not
    re-download bytes that have not changed, so nothing ever cleared it. sampleproject's
    `raw/pbp/pbp_2026.parquet` sat at `v=wnba-w-v3.124` while the code said v3.126, with
    no action available that would fix it. A staleness no action can resolve is the one
    kind that must not exist.
    """
    import polars as pl
    from iv import Invalidator

    def make(version):
        return Invalidator(data_root=project / "data", data_version=version,
                           source_dirs=["stages"], project_root=project)

    iv = make("v1")
    with iv.writes("raw/feed.parquet", why="one day of the feed", policy="clock") as p:
        pl.DataFrame({"x": [1]}).write_parquet(p)
    assert iv.why_stale("raw/feed.parquet") is None

    # The consuming pipeline's version moves. The bytes upstream sent did not.
    assert make("v2").why_stale("raw/feed.parquet") is None

    # A TRACKED artifact still answers to it — that is what the version is for.
    with iv.writes("processed/derived.parquet", why="something we compute") as p:
        pl.DataFrame({"x": [1]}).write_parquet(p)
    assert make("v2").why_stale("processed/derived.parquet") is not None


def test_a_new_day_re_runs_the_fetcher_and_moves_nothing_below_it(project, monkeypatch):
    """The date is a fact about the FETCH, not about the data.

    It used to sit in the `clock` artifact's metadata term, which is folded into its id —
    and the id is what every dependant records as the identity of its input. So the whole
    graph below a fetched feed went stale at midnight, every night, on a string. In sampleproject
    both leagues rebuilt themselves end to end every morning, the NBA one in an off-season
    with no game played: `raw/nba/schedule/schedule_2027.parquet` held fingerprint
    `5092d47d4dd814ae` for days while its id moved daily.

    Both halves are the contract. A new day makes the FETCHER stale, and it leaves
    everything downstream of unchanged bytes current.
    """
    import datetime as _dt

    import polars as pl
    from iv import state as _state
    from iv import Invalidator

    def on(day: str):
        class _Date(_dt.date):
            @classmethod
            def today(cls):
                return _dt.date.fromisoformat(day)
        return monkeypatch.setattr(_state._dt, "date", _Date)

    iv = Invalidator(data_root=project / "data", data_version="v1",
                     source_dirs=["stages"], project_root=project)

    on("2026-08-20")
    with iv.writes("raw/feed.parquet", why="one day of the feed", policy="clock") as p:
        pl.DataFrame({"x": [1]}).write_parquet(p)
    with iv.writes("processed/derived.parquet", why="what we compute from it") as p:
        feed = pl.read_parquet(iv.reads("raw/feed.parquet", why="the feed"))
        feed.select(pl.col("x") * 2).write_parquet(p)
    feed_id = iv.state.record_of("raw/feed.parquet")["id"]
    assert iv.why_stale("raw/feed.parquet") is None
    assert iv.why_stale("processed/derived.parquet") is None

    on("2026-08-21")
    # The fetcher runs again — that is what `clock` is for.
    why = iv.why_stale("raw/feed.parquet")
    assert why is not None and "a new day" in why, why
    # And nothing below it moved, because the date was never in the id.
    assert iv.state.record_of("raw/feed.parquet")["id"] == feed_id
    assert iv.why_stale("processed/derived.parquet") is None
