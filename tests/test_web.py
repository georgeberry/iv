"""The clickable graph: what the page is handed, checked as a dict.

The page itself is a template with a JSON blob in it, so everything worth asserting is in
the blob. These run against a pipeline built here — never a real tree, which moves while
the assertions are being made.
"""
from __future__ import annotations

import json

import polars as pl
import pytest

from iv import Invalidator
from iv import graph as _graph
from iv import shards as _sh
from iv import web as _web
from iv.cli import _downstream_of, _staleness

_viz = pytest.importorskip("iv.viz", reason="needs the viz extra: networkx")


@pytest.fixture
def iv(tmp_path, monkeypatch):
    for var in ("IV_TRACE", "IV_FORCE", "IV_STAGE"):
        monkeypatch.delenv(var, raising=False)
    return Invalidator(tree=tmp_path / "data", stage_dir=tmp_path / "stage",
                       project=tmp_path)


def frame():
    return pl.DataFrame({"a": [1, 2]})


@pytest.fixture
def built(iv):
    """A source, a partitioned dataset, and one dataset TWO stages write — the shape the
    per-partition node exists for."""
    feed = iv.source("raw/feed/", why="a fetcher drops it here")

    @iv.data(dataset="processed/box/", why="one season", part="season")
    def box(season, f=iv.all_of(feed, why="the feed")):
        return frame()

    @iv.data(dataset="processed/preds/", part={"completed": "true"},
             why="games already played")
    def played(b=iv.all_of(box, why="the box")):
        return frame()

    @iv.data(dataset="processed/preds/", part={"completed": "false"},
             why="games not yet played")
    def upcoming(b=iv.all_of(box, why="the box")):
        return frame()

    @iv.data(dataset="dump/site/", why="the app reads it")
    def site(p=iv.all_of(played, why="both halves")):
        return frame()

    with iv.writes("raw/feed/", why="out of band") as out:
        frame().write_parquet(out)
    box.for_each(["2023", "2024"])
    played(); upcoming(); site()
    return iv


def load(iv):
    g = _graph.build(iv)
    with _sh.snapshot():
        state = _staleness(iv, g)
        maybe = _downstream_of(g, state)
    return g, state, maybe, _web.payload(g, _viz.states(state, maybe), state, maybe)


# ── the page and `iv status` count the same shards ────────────────────────────

def test_the_page_counts_the_shards_iv_status_counts(built):
    """One number, computed once. Two derivations of one fact is how they drift."""
    g, state, maybe, p = load(built)
    assert sum(len(n["shards"]) for n in p["nodes"]) == sum(len(v) for v in state.values())


def test_a_dataset_two_stages_write_is_two_nodes_with_a_shard_each(built):
    """Each node owns the shard IT writes. Handed the whole dataset's shards, the played
    half would report the unplayed half's staleness as its own — and the total would count
    every shared shard once per writer."""
    _, _, _, p = load(built)
    halves = [n for n in p["nodes"] if n["dataset"] == "processed/preds/"]
    assert len(halves) == 2
    for h in halves:
        assert [s["part"] for s in h["shards"]] == [f"completed={h['part']['completed']}"]


def test_a_partitioned_dataset_is_one_node_holding_every_shard(built):
    """The split is for a dataset several STAGES write, not for one stage's partitions —
    otherwise a twenty-season table would be twenty nodes."""
    _, _, _, p = load(built)
    box = [n for n in p["nodes"] if n["dataset"] == "processed/box/"]
    assert len(box) == 1
    assert sorted(s["part"] for s in box[0]["shards"]) == ["season=2023", "season=2024"]


# ── what a click has to answer ────────────────────────────────────────────────

def test_every_node_carries_what_the_panel_shows(built):
    _, _, _, p = load(built)
    for n in p["nodes"]:
        assert n["why"], f"{n['dataset']} has no why= to show"
        assert n["status"] in _viz.STATUS
        assert n["kind"] in _viz.SHAPE
        assert isinstance(n["writers"], list)


def test_a_source_says_nothing_here_writes_it(built):
    _, _, _, p = load(built)
    feed, = [n for n in p["nodes"] if n["dataset"] == "raw/feed/"]
    assert feed["writers"] == [] and feed["kind"] == "root"
    assert feed["status"] == "source", "no stage to ask, so not an answer"
    assert feed["why"] == "a fetcher drops it here", "the source's own why, not a stage's"


def test_the_reason_a_shard_is_stale_is_carried_verbatim(built):
    """The panel shows what `iv status` prints, not a paraphrase of it."""
    with built.writes("raw/feed/", why="the feed moves") as out:
        pl.DataFrame({"a": [9, 9, 9]}).write_parquet(out)
    g, state, _, p = load(built)
    shown = {(n["dataset"], s["part"]): s["reason"] for n in p["nodes"] for s in n["shards"]}
    assert any(v for v in shown.values()), "something has to be stale for this to mean much"
    for ds, shards in state.items():
        for part, reason in shards.items():
            assert shown[(ds, part or "(one shard)")] == reason


def test_upstream_and_downstream_are_reachable_from_the_edges(built):
    """The page walks edges for the cone, so the edges have to BE the graph."""
    g, _, _, p = load(built)
    ids = {n["id"] for n in p["nodes"]}
    for e in p["edges"]:
        assert e["source"] in ids and e["target"] in ids
    assert len(p["nodes"]) == _viz.to_networkx(g).number_of_nodes()


def test_every_declared_edge_is_drawn_and_reduce_drops_the_implied_ones(iv):
    """Every edge is a read someone wrote down, so the page draws all of them. The PNG
    drops the ones a longer path implies, which is right for a still picture and wrong
    where the point is seeing what a stage reads. `--reduce` puts that behaviour back."""
    feed = iv.source("raw/feed/", why="a fetcher drops it here")

    @iv.data(dataset="processed/mid/", why="the middle")
    def mid(f=iv.all_of(feed, why="the feed")):
        return frame()

    @iv.data(dataset="processed/end/", why="reads both, so feed->end is implied")
    def end(f=iv.all_of(feed, why="the feed"), m=iv.all_of(mid, why="the middle")):
        return frame()

    g = _graph.build(iv)
    assert _viz.to_networkx(g).number_of_edges() == 3
    assert len(_web.payload(g)["edges"]) == 3, "every declared read is drawn"
    assert len(_web.payload(g, reduce=True)["edges"]) == 2, "feed -> end is implied"


def test_a_cone_is_unchanged_by_the_reduction(built):
    """Reachability is what the highlight is, and a reduction preserves it exactly — so
    dropping the implied edges cannot change which nodes light up."""
    import networkx as nx
    g, _, _, _ = load(built)
    d = _viz.to_networkx(g)
    r = _web._reduced(d)
    for n in d:
        assert nx.descendants(d, n) == nx.descendants(r, n)
        assert nx.ancestors(d, n) == nx.ancestors(r, n)


def test_the_counts_add_up_to_the_nodes(built):
    _, _, _, p = load(built)
    assert sum(p["counts"].values()) == len(p["nodes"])


# ── it writes a page ──────────────────────────────────────────────────────────

def test_the_written_page_carries_the_payload(built, tmp_path):
    g, state, maybe, p = load(built)
    out = _web.write(g, tmp_path / "dag.html", status=_viz.states(state, maybe),
                     state=state, maybe=maybe)
    text = out.read_text()
    assert text.startswith("<!doctype html>") and "__DATA__" not in text
    assert "__TITLE__" not in text and "__COLOURS__" not in text
    for n in p["nodes"]:
        assert json.dumps(n["dataset"])[1:-1] in text


def test_the_page_is_one_file(built, tmp_path):
    """No sidecar, no server. `iv viz --html` writes a thing you can open or send."""
    g, _, _, _ = load(built)
    _web.write(g, tmp_path / "dag.html")
    assert [f.name for f in tmp_path.iterdir() if f.is_file()] == ["dag.html"]


# ── the layout ────────────────────────────────────────────────────────────────

def test_every_edge_points_right(built):
    """The one thing that makes a layered graph readable: a column is how deep in the
    pipeline a thing is, so an edge pointing left would be a lie about the order.

    dagre cannot give this. Its longest-path ranker is as-LATE-as-possible, so a terminal
    output gets pushed to the last column while its sibling from the same stage stays where
    it was; its default ranker minimises edge length and puts nothing anywhere in
    particular.
    """
    g, _, _, p = load(built)
    at = {n["id"]: n["position"] for n in p["nodes"]}
    for e in p["edges"]:
        assert at[e["source"]]["x"] < at[e["target"]]["x"], \
            f"{e['source']} -> {e['target']} does not point right"


def test_outputs_of_one_stage_share_a_column(iv):
    """They are written by one body from one set of inputs, so they are the same depth.
    Split across columns, the edges between their shared upstream and each of them cross
    everything in between — which is what the ALAP ranker did."""
    feed = iv.source("raw/feed/", why="a fetcher drops it here")

    @iv.step(output={"a": "processed/a/", "b": "processed/b/", "c": "processed/c/"},
             why="one fit, three tables")
    def fit(f=iv.all_of(feed, why="the feed")):
        return {"a": frame(), "b": frame(), "c": frame()}

    p = _web.payload(_graph.build(iv))
    xs = {n["position"]["x"] for n in p["nodes"] if n["dataset"] != "raw/feed/"}
    assert len(xs) == 1, "three outputs of one stage, three columns"


def test_a_column_is_as_wide_as_its_own_longest_label(iv):
    """Sizing every column for the longest label in the graph is most of a page of white
    space, because one dataset called possessions_with_lineups should not set the gap
    between two called xpm and sampleproject."""
    feed = iv.source("raw/x/", why="short name")

    @iv.data(dataset="processed/a_very_long_dataset_name_indeed/", why="long")
    def long_one(f=iv.all_of(feed, why="the feed")):
        return frame()

    @iv.data(dataset="processed/b/", why="short")
    def short_one(f=iv.all_of(long_one, why="the long one")):
        return frame()

    at = {n["dataset"]: n["position"]["x"] for n in _web.payload(_graph.build(iv))["nodes"]}
    wide = at["processed/b/"] - at["processed/a_very_long_dataset_name_indeed/"]
    narrow = at["processed/a_very_long_dataset_name_indeed/"] - at["raw/x/"]
    assert wide > narrow, "the long name's own column pays for it, not the one before"


def test_the_page_needs_only_a_renderer(built, tmp_path):
    """The layout is computed in Python, so the page pulls one script rather than three."""
    g, _, _, _ = load(built)
    text = _web.write(g, tmp_path / "dag.html").read_text()
    assert text.count("<script src=") == 1
    assert "dagre" not in text


def test_the_panel_lists_the_reads_the_code_declares_not_the_drawn_ones(iv):
    """The reduction drops an edge a longer path implies. That is right for drawing and
    wrong for the panel: `end` declares a read of `feed`, and saying otherwise because
    `feed` also reaches it through `mid` misdescribes the code."""
    feed = iv.source("raw/feed/", why="a fetcher drops it here")

    @iv.data(dataset="processed/mid/", why="the middle")
    def mid(f=iv.all_of(feed, why="the feed")):
        return frame()

    @iv.data(dataset="processed/end/", why="reads both")
    def end(f=iv.all_of(feed, why="the feed"), m=iv.all_of(mid, why="the middle")):
        return frame()

    p = _web.payload(_graph.build(iv))
    node, = [n for n in p["nodes"] if n["dataset"] == "processed/end/"]
    assert node["reads"] == ["processed/mid/", "raw/feed/"]
    r = _web.payload(_graph.build(iv), reduce=True)
    assert len(r["edges"]) == 2, "the drawn edge is dropped under --reduce"
    assert [n for n in r["nodes"] if n["dataset"] == "processed/end/"][0]["reads"] == \
        ["processed/mid/", "raw/feed/"], "but the panel still says what the code declares"
    src, = [n for n in p["nodes"] if n["dataset"] == "raw/feed/"]
    assert src["readBy"] == ["processed/end/", "processed/mid/"]


def test_the_columns_are_the_same_with_and_without_the_reduction(built):
    """An implied edge cannot lengthen the longest path to its own target, so dropping it
    cannot move a node's column. Drawing every edge costs the layout nothing."""
    g, _, _, _ = load(built)
    full = {n["id"]: n["position"]["x"] for n in _web.payload(g)["nodes"]}
    cut = {n["id"]: n["position"]["x"] for n in _web.payload(g, reduce=True)["nodes"]}
    assert full == cut


def test_the_layout_constants_match_the_css_they_are_meant_to_describe():
    """`_positions` reserves space from FONT and MARKER; the page draws from `font-size`
    and `width`. They are two statements of one number, and moving one without the other
    is silent: the labels run into the next column, or two markers land on one line."""
    import re
    css = _web._PAGE
    assert f"'font-size':{_web.FONT}," in css
    assert f"'width':{int(_web.MARKER)},'height':{int(_web.MARKER)}," in css
    assert _web.ROW > _web.MARKER, "a row has to be taller than the marker in it"
    assert _web.CHAR > _web.FONT * 0.5, "labels need most of the font size per character"
    assert re.search(r"const FLOOR = 0\.\d+;", css), "the zoom floor keeps the type legible"
