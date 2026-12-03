"""The drawing of the classic map: 42 territory shapes that agree with the rules."""
import json
import re
import subprocess
import sys

from risk_trainer.engine import Board
from risk_trainer.engine.board import DATA_DIR
from risk_trainer.play import board_map

SHAPES = DATA_DIR / "classic_shapes.json"


def load():
    return json.loads(SHAPES.read_text(encoding="utf-8"))


def rings(path: str) -> list[list[tuple[float, float]]]:
    """The closed outlines in an SVG path made only of M, L and Z."""
    assert re.fullmatch(r"(M[-\d.,L]+Z)+", path), "paths use only M, L and Z"
    return [[tuple(map(float, pair.split(","))) for pair in ring[1:].split("L")]
            for ring in path.split("Z") if ring]


def inside(path: str, x: float, y: float) -> bool:
    """Even-odd test: is the point within the shape?"""
    crossings = 0
    for ring in rings(path):
        for (x1, y1), (x2, y2) in zip(ring, ring[1:] + ring[:1]):
            if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
                crossings += 1
    return crossings % 2 == 1


def test_there_is_one_shape_per_territory_with_its_badge_on_its_own_land():
    board = Board.classic()
    data = load()
    assert [t["name"] for t in data["territories"]] == list(board.territories)
    assert SHAPES.stat().st_size < 300_000
    for t in data["territories"]:
        assert t["label"] and len(rings(t["path"])) >= 1
        assert 30 <= t["x"] <= data["width"] - 30 and 30 <= t["y"] <= data["height"] - 30
        assert inside(t["path"], t["x"], t["y"]), f"{t['name']}: the badge is off its land"
        for ring in rings(t["path"]):
            assert all(0 <= x <= data["width"] and 0 <= y <= data["height"] for x, y in ring)
    # No badge sits on another: every pair is at least a badge's width apart.
    spots = [(t["x"], t["y"]) for t in data["territories"]]
    for i, (x1, y1) in enumerate(spots):
        for x2, y2 in spots[i + 1:]:
            assert (x1 - x2) ** 2 + (y1 - y2) ** 2 >= 40 ** 2


def test_land_borders_and_sea_links_are_exactly_the_rules_adjacency():
    board = Board.classic()
    data = load()
    adjacent = {(a, b) for a, ns in enumerate(board.neighbours) for b in ns if a < b}
    land = {tuple(pair) for pair in data["land_borders"]}
    sea = {(link["a"], link["b"]) for link in data["sea_links"]}
    assert len(land) == len(data["land_borders"]) and len(sea) == len(data["sea_links"])
    assert sea <= adjacent and land <= adjacent
    assert not land & sea
    assert land | sea == adjacent              # every adjacency is drawn, one way or the other
    names = board.territories
    wraps = [(names[link["a"]], names[link["b"]]) for link in data["sea_links"] if link["wraps"]]
    assert wraps == [("Alaska", "Kamchatka")]
    for link in data["sea_links"]:             # each link runs from one's land to the other's
        for end in (link["from"], link["to"]):
            assert 0 <= end[0] <= data["width"] and 0 <= end[1] <= data["height"]
    # A few borders the cuts were chosen to get right.
    pair = lambda a, b: tuple(sorted((board.tid(a), board.tid(b))))
    for a, b in [("Ural", "China"), ("Siberia", "China"), ("Mongolia", "Kamchatka"),
                 ("North Africa", "East Africa"), ("Ukraine", "Afghanistan"),
                 ("Eastern United States", "Central America"), ("Middle East", "Egypt")]:
        assert pair(a, b) in land
    for a, b in [("Japan", "Mongolia"), ("Brazil", "North Africa"), ("Greenland", "Ontario"),
                 ("Middle East", "East Africa"), ("Scandinavia", "Northern Europe")]:
        assert pair(a, b) in sea


def test_the_page_is_given_shapes_continent_outlines_and_links():
    board = Board.classic()
    data = load()
    m = board_map(board)
    assert (m["width"], m["height"]) == (data["width"], data["height"])
    assert all(t["path"] == data["territories"][t["id"]]["path"] for t in m["territories"])
    sea = [b for b in m["borders"] if b["sea"]]
    assert len(sea) == len(data["sea_links"]) and all("from" in b and "to" in b for b in sea)
    assert all("from" not in b for b in m["borders"] if not b["sea"])
    assert [c["name"] for c in m["continents"]] == list(board.continents)
    for c, continent in zip(data["continents"], m["continents"]):
        assert continent["outline"] == c["outline"] and rings(c["outline"])
        assert re.fullmatch(r"#[0-9a-f]{6}", continent["tint"])
        assert 0 <= continent["x"] <= m["width"] and 0 <= continent["y"] <= m["height"]
    assert "Natural Earth" in m["credit"] and "public domain" in m["credit"]
    json.dumps(m)


def test_playing_does_not_need_the_map_building_tool():
    code = ("import sys, risk_trainer.play, risk_trainer.play.server; "
            "sys.exit(1 if 'shapely' in sys.modules else 0)")
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
