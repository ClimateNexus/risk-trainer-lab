"""Draw the classic map's 42 territories as real-geography shapes.

    python -I -m risk_trainer.scripts.build_map            # writes data/classic_shapes.json
    python -I -m risk_trainer.scripts.build_map --fetch    # downloads the source data first
    python -I -m risk_trainer.scripts.build_map --preview out.svg

This is a build step, run only when the map drawing is changed.  The board
itself reads the finished file and needs nothing from here.  It needs the
`shapely` package (`pip install -e .[map]`) and two public-domain files from
Natural Earth (naturalearthdata.com), kept outside the project's tracked
files in `map_source/`:

    ne_50m_admin_0_countries.geojson         country outlines
    ne_50m_admin_1_states_provinces.geojson  provinces of the largest countries

Each territory is a union of countries and provinces, cut with a few
hand-chosen lines.  The territories are only loosely geographic (as on any
such board): what matters is that two shapes share a land border exactly when
the rules say the territories are adjacent.  The script checks that and
refuses to write the file otherwise.  Adjacent territories with water between
them get a dashed sea link instead.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import urllib.request
from pathlib import Path

import shapely
from shapely import affinity
from shapely.geometry import MultiPolygon, Polygon, box, shape
from shapely.ops import nearest_points, polygonize, unary_union

from risk_trainer.engine import Board

ROOT = Path(__file__).resolve().parents[2]
SOURCE_DIR = ROOT / "map_source"
OUT = ROOT / "risk_trainer" / "data" / "classic_shapes.json"
SOURCE_URL = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/"
COUNTRIES = "ne_50m_admin_0_countries.geojson"
PROVINCES = "ne_50m_admin_1_states_provinces.geojson"
CREDIT = ("Shapes made from Natural Earth 1:50m country and province outlines "
          "(naturalearthdata.com), which are in the public domain.")

# --- the canvas --------------------------------------------------------------

WIDTH = 1500
MARGIN_X = 34            # sea left at each side
TOP, BOTTOM = 26, 30
NORTH, SOUTH = 83.7, -55.5
CUT = -168.9             # the map is cut through the Bering Strait
STRETCH = 1.25           # taller than a true Miller map, to use the page
SPECK = 22.0             # islands smaller than this many square pixels are left out
SIMPLIFY = 1.1           # how far, in pixels, a simplified outline may stray
MIN_BORDER = 7.0         # a land border shorter than this many pixels is a mistake

# The map is a Miller projection, bent on purpose.  Sideways scale by
# longitude: Europe and Africa a little wider than life, the open Atlantic
# narrower.  Upright scale by latitude: the far north squeezed (so Greenland
# and the Arctic islands fit), the band Europe sits in a little taller.
X_SCALE = [(-169, 0.94), (-58, 0.94), (-44, 0.66), (-28, 0.66), (-14, 1.3), (45, 1.3),
           (60, 1.0), (150, 0.93), (192, 0.93)]
Y_SCALE = [(-56, 0.92), (-30, 0.92), (20, 1.0), (36, 1.14), (60, 1.14), (68, 0.9),
           (74, 0.5), (84, 0.4)]
# Then two crowded places are magnified as if under a lens: (longitude,
# latitude, how much larger at the middle, how many pixels it fades out over).
LENSES = [(13.0, 49.5, 0.62, 118.0),       # Europe
          (127.0, -5.0, 0.34, 100.0)]      # Indonesia and New Guinea


def _miller(lat: float) -> float:
    return 1.25 * math.log(math.tan(math.pi / 4 + 0.4 * math.radians(lat)))


def _table(scales, start, stop, step, measure):
    """Running total of scale x measure from start to stop, as (value, total) pairs."""
    table, total, at = [(start, 0.0)], 0.0, start
    while at < stop - 1e-9:
        nxt = min(at + step, stop)
        mid = (at + nxt) / 2
        scale = scales[0][1] if mid <= scales[0][0] else scales[-1][1]
        for (v0, s0), (v1, s1) in zip(scales, scales[1:]):
            if v0 <= mid <= v1:
                scale = s0 + (s1 - s0) * (mid - v0) / (v1 - v0)
                break
        total += scale * (measure(nxt) - measure(at))
        table.append((nxt, total))
        at = nxt
    return table


def _look_up(table, value, step):
    value = min(max(value, table[0][0]), table[-1][0])
    k = min(int((value - table[0][0]) / step), len(table) - 2)
    (v0, t0), (v1, t1) = table[k], table[k + 1]
    return t0 + (t1 - t0) * (value - v0) / (v1 - v0)


_XT = _table(X_SCALE, CUT, CUT + 360, 0.5, lambda lon: lon)
_YT = _table(Y_SCALE, SOUTH, NORTH, 0.25, _miller)
_PX_X = (WIDTH - 2 * MARGIN_X) / _XT[-1][1]
_PX_Y = (WIDTH - 2 * MARGIN_X) / (2 * math.pi) * STRETCH
HEIGHT = int(round(TOP + BOTTOM + _YT[-1][1] * _PX_Y))


def _flat(lon: float, lat: float) -> tuple[float, float]:
    return (MARGIN_X + _PX_X * _look_up(_XT, lon, 0.5),
            HEIGHT - BOTTOM - _PX_Y * _look_up(_YT, lat, 0.25))


_LENS_AT = [(*_flat(lon, lat), more, reach) for lon, lat, more, reach in LENSES]


def project(coords):
    """Longitude/latitude pairs (already shifted past the cut) to canvas pixels."""
    out = coords.copy()
    for i, (lon, lat) in enumerate(coords):
        x, y = _flat(lon, lat)
        for cx, cy, more, reach in _LENS_AT:
            dx, dy = x - cx, y - cy
            grow = 1 + more * math.exp(-(dx * dx + dy * dy) / (2 * reach * reach))
            x, y = cx + dx * grow, cy + dy * grow
        out[i, 0], out[i, 1] = x, y
    return out


def shift(coords):
    """Move everything west of the cut to the far right of the map."""
    out = coords.copy()
    out[:, 0] = [lon + 360 if lon < CUT else lon for lon in coords[:, 0]]
    return out


# --- which land makes which territory -----------------------------------------
# A source is a country code ("FRA"), a country code with a box to pick some
# of its parts ("FRA", (west, south, east, north)), or "Country:Province".

EUROPE_BOX = (-12, 35, 45, 72)
RUSSIA = {
    "Ural": ["Sverdlovsk", "Chelyabinsk", "Kurgan", "Tyumen'", "Khanty-Mansiy", "Yamal-Nenets",
             "Omsk", "Novosibirsk", "Tomsk", "Altay", "Gorno-Altay", "Kemerovo"],
    "Siberia": ["Krasnoyarsk", "Khakass", "Tuva"],
    "Irkutsk": ["Irkutsk", "Buryat", "Chita"],
    "Yakutsk": ["Sakha (Yakutia)"],
    "Kamchatka": ["Chukchi Autonomous Okrug", "Maga Buryatdan", "Kamchatka", "Khabarovsk",
                  "Amur", "Yevrey", "Primor'ye", "Sakhalin"],
}                                   # every other part of Russia is in "Ukraine"
CANADA = {
    "Northwest Territory": ["Yukon", "Northwest Territories", "Nunavut"],
    "Alberta": ["British Columbia", "Alberta", "Saskatchewan"],
    "Ontario": ["Manitoba", "Ontario"],
    "Quebec": ["Québec", "Newfoundland and Labrador", "New Brunswick", "Nova Scotia",
               "Prince Edward Island"],
}
WESTERN_US = ["Washington", "Oregon", "California", "Nevada", "Idaho", "Montana", "Wyoming",
              "Utah", "Colorado", "Arizona", "New Mexico", "North Dakota", "South Dakota",
              "Nebraska"]
AUSTRALIA = {
    "Western Australia": ["Western Australia", "Northern Territory", "South Australia"],
    "Eastern Australia": ["Queensland", "New South Wales", "Victoria", "Tasmania",
                          "Australian Capital Territory", "Jervis Bay Territory"],
}
MANCHURIA = ["Heilongjiang", "Jilin", "Liaoning"]

COUNTRY_SETS = {
    "Greenland": ["GRL"],
    "Central America": ["MEX", "GTM", "BLZ", "SLV", "HND", "NIC", "CRI", "PAN", "CUB", "HTI",
                        "DOM", "JAM", "PRI", "BHS"],
    "Venezuela": ["VEN", "COL", "GUY", "SUR", ("FRA", (-56, 1, -50, 7))],
    "Peru": ["PER", "ECU", "BOL"],
    "Brazil": ["BRA"],
    "Argentina": ["ARG", "CHL", "URY", "PRY", "FLK"],
    "Iceland": ["ISL"],
    "Scandinavia": [("NOR", (3, 57, 33, 72)), "SWE", "FIN", "ALD"],
    "Great Britain": ["GBR", "IRL", "IMN"],
    "Northern Europe": ["DEU", "POL", "CZE", "SVK", "AUT", "HUN", "CHE", "LIE", "BEL", "LUX",
                        ("NLD", EUROPE_BOX), ("DNK", EUROPE_BOX)],
    "Western Europe": [("FRA", EUROPE_BOX), ("ESP", EUROPE_BOX), ("PRT", (-10, 36, -6, 43)),
                       "AND", "MCO"],
    "Southern Europe": ["ITA", "SVN", "HRV", "BIH", "SRB", "KOS", "MNE", "MKD", "ALB", "GRC",
                        "BGR", "ROU", "MLT", "SMR", "VAT"],
    "Ukraine": ["BLR", "UKR", "MDA", "EST", "LVA", "LTU"],
    "North Africa": ["MAR", "SAH", "DZA", "TUN", "MRT", "MLI", "NER", "TCD", "SEN", "GMB",
                     "GNB", "GIN", "SLE", "LBR", "CIV", "GHA", "TGO", "BEN", "BFA", "NGA"],
    "Egypt": ["EGY", "LBY"],
    "East Africa": ["SDN", "SDS", "ERI", "DJI", "ETH", "SOM", "SOL", "KEN", "UGA", "TZA",
                    "RWA", "BDI"],
    "Congo": ["CMR", "CAF", "GNQ", "GAB", "COG", "COD"],
    "South Africa": ["AGO", "ZMB", "MWI", "MOZ", "ZWE", "BWA", "NAM", "ZAF", "LSO", "SWZ"],
    "Madagascar": ["MDG"],
    "Afghanistan": ["KAZ", "UZB", "TKM", "KGZ", "TJK", "AFG"],
    "Middle East": ["TUR", "CYP", "CYN", "SYR", "LBN", "ISR", "PSX", "JOR", "IRQ", "IRN", "KWT",
                    "SAU", "YEM", "OMN", "ARE", "QAT", "BHR", "GEO", "ARM", "AZE"],
    "India": ["PAK", "IND", "NPL", "BTN", "BGD", "LKA", "KAS"],
    "Siam": ["MMR", "THA", "LAO", "KHM", "VNM", "SGP", ("MYS", (99, 0, 105, 8))],
    "Japan": ["JPN"],
    "Mongolia": ["PRK", "KOR"],
    "China": ["TWN", "HKG", "MAC"],
    "Indonesia": ["BRN", "TLS", "PHL", ("MYS", (108, 0, 120, 8))],
    "New Guinea": ["PNG"],
}

# Hand-chosen cuts, as boxes or polygons of longitude and latitude.
MONGOLIA_SPLIT = 95.0              # Mongolia west of this is drawn as part of China
# The part of Inner Mongolia that goes with Manchuria: north-east of this line.
INNER_MONGOLIA_EAST = [(111.0, 46.5), (117.2, 41.2), (135, 41.2), (135, 55), (111.0, 55)]
# The part of Nunavut that goes with Ontario: the west shore of Hudson Bay,
# the islands in the bay and Baffin Island, so that Ontario faces Greenland.
NUNAVUT_EAST = [(-96.5, 59), (-96.5, 66.2), (-91.5, 68.6), (-91.5, 70.4), (-88.5, 71.0),
                (-88.5, 74.3), (-60, 74.3), (-60, 59)]

LABELS = {"Northwest Territory": "NW Territory", "Western United States": "Western US",
          "Eastern United States": "Eastern US", "Western Australia": "W Australia",
          "Eastern Australia": "E Australia"}
# Small islands drawn larger than life, and moved a little, so a number fits:
# (scale, shift right, shift down).
ENLARGE = {"Iceland": (1.5, 0, 0), "Great Britain": (1.12, -5, -2), "Japan": (1.4, 16, 12),
           "Madagascar": (1.2, 8, 0), "New Guinea": (1.2, 6, -2)}
# Where each continent's name is written (in the sea beside it), and its tint.
CONTINENTS = {
    "North America": {"at": (36, 470), "tint": "#dfe6cb"},
    "South America": {"at": (112, 652), "tint": "#f3d9b1"},
    "Europe": {"at": (696, 44), "tint": "#cfdfee"},
    "Africa": {"at": (540, 668), "tint": "#f0d2c4"},
    "Asia": {"at": (1312, 432), "tint": "#ddd4e8"},
    "Australia": {"at": (1118, 818), "tint": "#cfe6dc"},
}
# Sea links are drawn between the two nearest shores unless given here as
# ((x, y) on the first, (x, y) on the second) in canvas pixels.
LINK_ENDS: dict[tuple[str, str], tuple[tuple[float, float], tuple[float, float]]] = {}
# Where the number sits, when the automatic spot (the roomiest point of the
# shape) is not the natural one.
BADGE_AT: dict[str, tuple[float, float]] = {}


# --- reading the source ------------------------------------------------------

def fetch() -> None:
    SOURCE_DIR.mkdir(exist_ok=True)
    for name in (COUNTRIES, PROVINCES):
        target = SOURCE_DIR / name
        if not target.exists():
            print("downloading", name)
            with urllib.request.urlopen(SOURCE_URL + name, timeout=120) as reply:
                target.write_bytes(reply.read())


def load():
    countries, provinces = {}, {}
    for f in json.loads((SOURCE_DIR / COUNTRIES).read_text(encoding="utf-8"))["features"]:
        countries[f["properties"]["ADM0_A3"]] = shape(f["geometry"])
    for f in json.loads((SOURCE_DIR / PROVINCES).read_text(encoding="utf-8"))["features"]:
        p = f["properties"]
        provinces[f"{p['admin']}:{p['name']}"] = shape(f["geometry"])
    return countries, provinces


def parts(geom) -> list[Polygon]:
    if geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom]
    return [g for g in getattr(geom, "geoms", []) for g in parts(g)]


def within_box(geom, bounds):
    w, s, e, n = bounds
    return unary_union([p for p in parts(geom) if box(w, s, e, n).contains(p.representative_point())])


def split_country(country, groups: dict):
    """Share a country's land among groups of its provinces.  The country
    outline is kept (so borders with neighbouring countries stay exact); any
    scrap of it that no province covers goes to the group it lies against."""
    pieces = {name: country.intersection(geom) for name, geom in groups.items()}
    covered = unary_union(list(groups.values()))
    for scrap in parts(country.difference(covered)):
        near = scrap.buffer(0.08)
        best = max(pieces, key=lambda name: near.intersection(pieces[name]).area)
        if near.intersection(pieces[best]).area > 0:
            pieces[best] = pieces[best].union(scrap)
        else:
            best = min(pieces, key=lambda name: pieces[name].distance(scrap))
            pieces[best] = pieces[best].union(scrap)
    return pieces


def territories_lonlat(board: Board) -> dict:
    countries, provinces = load()
    land: dict[str, list] = {name: [] for name in board.territories}

    for name, sources in COUNTRY_SETS.items():
        for source in sources:
            if isinstance(source, tuple):
                land[name].append(within_box(countries[source[0]], source[1]))
            else:
                land[name].append(countries[source])

    def group(country, names):
        return unary_union([provinces[f"{country}:{n}"] for n in names])

    # Russia: the named regions, and everything else is "Ukraine".
    russia = {name: group("Russia", regions) for name, regions in RUSSIA.items()}
    listed = {r for regions in RUSSIA.values() for r in regions}
    russia["Ukraine"] = unary_union([g for key, g in provinces.items()
                                     if key.startswith("Russia:") and key[7:] not in listed])
    for name, piece in split_country(countries["RUS"], russia).items():
        land[name].append(piece)

    # Canada, with Nunavut shared between the north-west and Ontario.
    canada = {name: group("Canada", regions) for name, regions in CANADA.items()}
    east = provinces["Canada:Nunavut"].intersection(Polygon(NUNAVUT_EAST))
    canada["Northwest Territory"] = canada["Northwest Territory"].difference(east)
    canada["Ontario"] = canada["Ontario"].union(east)
    for name, piece in split_country(countries["CAN"], canada).items():
        land[name].append(piece)

    # The United States: Alaska, west, east.  Hawaii is left off the map.
    states = [key[25:] for key in provinces if key.startswith("United States of America:")]
    usa = {
        "Alaska": group("United States of America", ["Alaska"]),
        "Western United States": group("United States of America", WESTERN_US),
        "Eastern United States": group("United States of America", [
            s for s in states if s not in WESTERN_US and s not in ("Alaska", "Hawaii")]),
    }
    mainland = within_box(countries["USA"], (-170, 24, -60, 72))
    for name, piece in split_country(mainland, usa).items():
        land[name].append(piece)

    australia = {name: group("Australia", regions) for name, regions in AUSTRALIA.items()}
    for name, piece in split_country(within_box(countries["AUS"], (110, -45, 155, -9)),
                                     australia).items():
        land[name].append(piece)

    # China: Manchuria and eastern Inner Mongolia go with "Mongolia".
    north_east = group("China", MANCHURIA).union(
        provinces["China:Inner Mongol"].intersection(Polygon(INNER_MONGOLIA_EAST)))
    china = {"Mongolia": north_east,
             "China": unary_union([g for key, g in provinces.items()
                                   if key.startswith("China:")]).difference(north_east)}
    for name, piece in split_country(countries["CHN"], china).items():
        land[name].append(piece)
    mongolia = countries["MNG"]
    land["China"].append(mongolia.intersection(box(60, 30, MONGOLIA_SPLIT, 60)))
    land["Mongolia"].append(mongolia.intersection(box(MONGOLIA_SPLIT, 30, 130, 60)))

    # Indonesia: its half of New Guinea goes with "New Guinea".
    papua = group("Indonesia", ["Papua", "Papua Barat"])
    rest = unary_union([g for key, g in provinces.items() if key.startswith("Indonesia:")
                        and key[10:] not in ("Papua", "Papua Barat")])
    for name, piece in split_country(countries["IDN"], {"New Guinea": papua,
                                                        "Indonesia": rest}).items():
        land[name].append(piece)

    out = {}
    for name, pieces in land.items():
        geom = unary_union([p for p in pieces if not p.is_empty])
        if name == "Alaska":       # islands beyond the cut would land on the wrong edge
            geom = geom.intersection(box(CUT, 0, 0, 90))
        out[name] = geom
    return out


# --- from land to clean shapes ------------------------------------------------

def to_canvas(geom):
    geom = geom.buffer(0)
    west = geom.intersection(box(-180, SOUTH, CUT, NORTH))      # ends up on the far right
    east = geom.intersection(box(CUT, SOUTH, 180, NORTH))
    geom = unary_union([shapely.transform(west, shift), east])
    geom = shapely.segmentize(geom, 1.0)          # so straight cuts bend with the map
    return shapely.transform(geom, project)


def clean_coverage(shapes: dict) -> dict:
    """Make the shapes fit together exactly: no gaps or overlaps, and the same
    points along every shared border."""
    names = list(shapes)
    snapped = [shapely.set_precision(shapes[n].buffer(0), 0.01) for n in names]
    lines = unary_union([g.boundary for g in snapped])
    faces = list(polygonize(lines))
    tree = shapely.STRtree(snapped)
    owned: dict[str, list] = {n: [] for n in names}
    for face in faces:
        spot = face.representative_point()
        for i in tree.query(spot, predicate="within"):
            owned[names[int(i)]].append(face)
            break
    return {n: unary_union(owned[n]) for n in names}


def drop_specks(geom):
    keep = [p for p in parts(geom) if p.area >= SPECK]
    if not keep:
        keep = [max(parts(geom), key=lambda p: p.area)]
    # Small lakes and inlets inside a shape only add clutter.
    keep = [Polygon(p.exterior, [h for h in p.interiors if Polygon(h).area >= 3 * SPECK])
            for p in keep]
    return unary_union(keep)


def shared_border(a, b) -> float:
    if not a.intersects(b):
        return 0.0
    return a.boundary.intersection(b.boundary).length


def check_borders(board: Board, shapes: dict) -> tuple[list, list]:
    """Land borders and sea links, or SystemExit if the map disagrees with the rules."""
    names = list(board.territories)
    adjacent = {(a, b) for a, ns in enumerate(board.neighbours) for b in ns if a < b}
    land, sea, wrong = [], [], []
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            ga, gb = shapes[names[a]], shapes[names[b]]
            length = shared_border(ga, gb)
            touching = ga.intersects(gb)
            if (a, b) in adjacent:
                if length >= MIN_BORDER:
                    land.append((a, b, round(length, 1)))
                elif touching:
                    wrong.append(f"{names[a]} and {names[b]} barely touch ({length:.1f} px): "
                                 "make it a clear border or a clear gap")
                else:
                    sea.append((a, b))
            elif touching:
                wrong.append(f"{names[a]} and {names[b]} touch ({length:.1f} px) "
                             "but are not adjacent in the rules")
    if wrong:
        raise SystemExit("The map does not match the rules:\n  " + "\n  ".join(wrong))
    return land, sea


def path(geom) -> str:
    """An SVG path (fill-rule evenodd) for a polygon or several."""
    out = []
    for p in sorted(parts(geom), key=lambda p: -p.area):
        for ring in [p.exterior, *p.interiors]:
            pts = list(ring.coords)[:-1]
            out.append("M" + "L".join(f"{x:.1f},{y:.1f}" for x, y in pts) + "Z")
    return "".join(out)


def badge_spot(geom) -> tuple[float, float, float]:
    """The roomiest point of a shape and how much room it has there."""
    main = max(parts(geom), key=lambda p: p.area)
    line = shapely.maximum_inscribed_circle(main, tolerance=0.5)
    (x, y), edge = line.coords[0], line.coords[1]
    return x, y, math.hypot(x - edge[0], y - edge[1])


def build(board: Board) -> dict:
    lonlat = territories_lonlat(board)
    shapes = {name: to_canvas(geom) for name, geom in lonlat.items()}
    shapes = clean_coverage(shapes)
    shapes = {name: drop_specks(geom) for name, geom in shapes.items()}
    names = list(shapes)
    simple = shapely.coverage_simplify([shapes[n] for n in names], SIMPLIFY)
    shapes = {n: drop_specks(shapely.make_valid(g)) for n, g in zip(names, simple)}
    for name, (factor, right, down) in ENLARGE.items():
        grown = affinity.scale(shapes[name], factor, factor, origin="centroid")
        shapes[name] = affinity.translate(grown, right, down)

    land, sea = check_borders(board, shapes)

    territories = []
    for t, name in enumerate(board.territories):
        geom = shapes[name]
        x, y, room = badge_spot(geom)
        if name in BADGE_AT:
            x, y = BADGE_AT[name]
            room = geom.boundary.distance(shapely.Point(x, y))
        territories.append({
            "name": name, "label": LABELS.get(name, name), "x": round(x, 1), "y": round(y, 1),
            "room": round(room, 1), "path": path(geom),
        })

    links = []
    for a, b in sea:
        na, nb = board.territories[a], board.territories[b]
        if {na, nb} == {"Alaska", "Kamchatka"}:
            pa = nearest_points(shapes[na], shapely.Point(0, territories[a]["y"]))[0]
            pb = nearest_points(shapes[nb], shapely.Point(WIDTH, territories[b]["y"]))[0]
            links.append({"a": a, "b": b, "wraps": True,
                          "from": [round(pa.x, 1), round(pa.y, 1)],
                          "to": [round(pb.x, 1), round(pb.y, 1)]})
            continue
        if (na, nb) in LINK_ENDS:
            (x1, y1), (x2, y2) = LINK_ENDS[na, nb]
        else:
            pa, pb = nearest_points(shapes[na], shapes[nb])
            x1, y1, x2, y2 = pa.x, pa.y, pb.x, pb.y
        links.append({"a": a, "b": b, "wraps": False,
                      "from": [round(x1, 1), round(y1, 1)], "to": [round(x2, 1), round(y2, 1)]})

    continents = []
    for c, name in enumerate(board.continents):
        whole = unary_union([shapes[board.territories[t]] for t in board.continent_members[c]])
        whole = unary_union([Polygon(p.exterior) for p in parts(whole)])
        continents.append({"name": name, "x": CONTINENTS[name]["at"][0],
                           "y": CONTINENTS[name]["at"][1], "tint": CONTINENTS[name]["tint"],
                           "outline": path(whole)})

    return {
        "description": "How to draw the classic map: one outline per territory, where its "
                       "army count sits, continent outlines and sea links.  Display only; "
                       "the rules live in classic_map.json.  Made by scripts/build_map.py.",
        "credit": CREDIT,
        "width": WIDTH, "height": HEIGHT,
        "territories": territories,
        "continents": continents,
        "land_borders": [[a, b] for a, b, _ in land],
        "sea_links": links,
    }


def preview(data: dict, target: Path) -> None:
    """A rough picture of the result, for checking the cuts by eye."""
    colours = ["#7fa7d9", "#e08e84", "#86c5a4", "#edcf7a", "#b79bd8", "#9aa3ad",
               "#d9a57f", "#84c9d0"]
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {data["width"]} '
           f'{data["height"]}" font-family="Arial Narrow, sans-serif" font-size="11">',
           f'<rect width="{data["width"]}" height="{data["height"]}" fill="#eaf0f3"/>']
    for i, t in enumerate(data["territories"]):
        out.append(f'<path d="{t["path"]}" fill="{colours[i % len(colours)]}" stroke="#fff" '
                   'stroke-width="1" fill-rule="evenodd"/>')
    for c in data["continents"]:
        out.append(f'<path d="{c["outline"]}" fill="none" stroke="#1b2430" stroke-width="2"/>')
        out.append(f'<text x="{c["x"]}" y="{c["y"]}" font-size="15">{c["name"]}</text>')
    for link in data["sea_links"]:
        (x1, y1), (x2, y2) = link["from"], link["to"]
        if link["wraps"]:
            out.append(f'<line x1="{x1}" y1="{y1}" x2="0" y2="{y1}" stroke="#333" '
                       'stroke-dasharray="5 4"/>')
            out.append(f'<line x1="{x2}" y1="{y2}" x2="{data["width"]}" y2="{y2}" stroke="#333" '
                       'stroke-dasharray="5 4"/>')
        else:
            out.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#333" '
                       'stroke-dasharray="5 4"/>')
    for t in data["territories"]:
        out.append(f'<circle cx="{t["x"]}" cy="{t["y"]}" r="13" fill="#fff" stroke="#1b2430"/>')
        out.append(f'<text x="{t["x"]}" y="{t["y"] + 26}" text-anchor="middle">{t["label"]}</text>')
    out.append("</svg>")
    target.write_text("\n".join(out), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fetch", action="store_true", help="download the source data if missing")
    ap.add_argument("--preview", type=Path, help="also write a rough SVG picture here")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    if args.fetch:
        fetch()
    if not (SOURCE_DIR / COUNTRIES).exists():
        sys.exit(f"The source data is not in {SOURCE_DIR}; run again with --fetch.")
    board = Board.classic()
    data = build(board)
    args.out.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    if args.preview:
        preview(data, args.preview)
    tight = [t["name"] for t in data["territories"] if t["room"] < 15]
    print(f"wrote {args.out} ({args.out.stat().st_size / 1024:.0f} KB): "
          f"{len(data['land_borders'])} land borders, {len(data['sea_links'])} sea links, "
          f"canvas {data['width']} x {data['height']}")
    if tight:
        print("little room for the number on:", ", ".join(tight))


if __name__ == "__main__":
    main()
