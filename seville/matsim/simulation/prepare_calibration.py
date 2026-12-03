# @Leopold new file: the calibration scenario: eqasim's preparation, then the network
# edited.
"""Seville's prepared scenario, its network with rural speeds and traffic light waits."""

import gzip
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import osmium
import pandas as pd
import shapely
from pyproj import Transformer

from seville.matsim.simulation import prepare

# The constants of the rural speed rule and the traffic light wait.
RADIUS_M = 200
MIN_CANDIDATES = 5
RURAL_KMH = 90
DEFAULT_KMH = 30
KMH = 3.6
SIGNAL_RADIUS_M = 30
CYCLE_S = 90
GREEN_SHARE = 0.5
# A car arriving at a random time meets red with the red share's probability, then
# waits half the red on average: 0.5 x 45 s / 2 = 11.25 s at a 90 s cycle.
WAIT_S =CYCLE_S * (1 - GREEN_SHARE) ** 2 / 2
WAIT = ("crossingPenalty", "java.lang.Double", repr(WAIT_S))
CANDIDATES = [
    "synthesis.locations.home.locations",
    "synthesis.locations.work",
    "synthesis.locations.secondary",
    "synthesis.locations.education",
]
LINK_START = re.compile(r'^(\s*<link id=")([^"]+)(".*? freespeed=")([^"]+)(")')
NODE = re.compile(r'<node id="([^"]+)" x="([^"]+)" y="([^"]+)"')
LINK = re.compile(r'<link id="([^"]+)" from="([^"]+)" to="([^"]+)".*?modes="([^"]+)"')
LINK_ID = re.compile(r'^\s*<link id="([^"]+)"')


# Runs seville.matsim.simulation.prepare, then edits the network it writes.
def configure(context):
    """Ask for what the prepare stage asks for, the OSM extract and the candidates."""
    prepare.configure(context)
    context.config("data_path")
    context.config("osm_path_seville", "osm/andalucia-latest.osm.pbf")
    context.stage("data.spatial.iris")
    for stage in CANDIDATES:
        context.stage(stage)


# The network is edited after eqasim's preparation.
def execute(context):
    """Prepare the scenario as the prepare stage does, then edit its network."""
    name = prepare.execute(context)
    network = Path(context.path()) / f"{context.config('output_prefix')}network.xml.gz"
    osm = Path(context.config("data_path")).resolve() / context.config(
        "osm_path_seville"
    )
    crs = context.stage("data.spatial.iris").crs

    untagged, signals = _read_osm(osm, crs)
    rural = _rural_links(
        _read_links(network), untagged, _candidate_points(context, crs)
    )
    raised = network.with_name("raised_" + network.name)
    _write_speeds(network, rural, raised)
    lit = _signalised_links(raised, signals)
    _write_attribute(raised, lit, network, WAIT)
    raised.unlink()
    return name


# The untagged secondary ways and the traffic signals, read in one pass.
class _Osm(osmium.SimpleHandler):
    def __init__(self):
        super().__init__()
        self.untagged = set()
        self.signals = []

    def way(self, way):
        if way.tags.get("highway") == "secondary" and "maxspeed" not in way.tags:
            self.untagged.add(str(way.id))

    def node(self, node):
        if node.tags.get("highway") == "traffic_signals":
            self.signals.append((node.location.lon, node.location.lat))


def _read_osm(path, crs):
    reader = _Osm()
    reader.apply_file(str(path))
    to_network = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    signals = shapely.points(
        [to_network.transform(lon, lat) for lon, lat in reader.signals]
    )
    print(f"secondary ways without a speed tag: {len(reader.untagged)}")
    print(f"{path.name}: {len(reader.signals)} traffic signals")
    return reader.untagged, signals


# Synpp's location candidates as points, without the fake work places.
def _candidate_points(context, crs):
    points = []
    for stage in CANDIDATES:
        frame = context.stage(stage)
        if "fake" in frame.columns:
            n_before = len(frame)
            frame = frame[~frame["fake"].astype(bool)]
            print(f"{stage}: {n_before - len(frame)} of {n_before} dropped, fake")
        points.append(frame.to_crs(crs).geometry.centroid.to_numpy())
        print(f"{stage}: {len(frame)} candidates")
    return np.concatenate(points)


# The car links with their OSM way, road class, speed, length and middle point.
def _read_links(network):
    nodes, rows = {}, []
    with gzip.open(network) as file:
        for _, el in ET.iterparse(file):
            if el.tag == "node":
                nodes[el.get("id")] = (float(el.get("x")), float(el.get("y")))
            elif el.tag == "link":
                if "car" in el.get("modes", "").split(","):
                    tags = {a.get("name"): a.text for a in el.iter("attribute")}
                    rows.append(
                        {
                            "id": el.get("id"),
                            "from": el.get("from"),
                            "to": el.get("to"),
                            "way": tags.get("osm:way:id"),
                            "highway": tags.get("osm:way:highway"),
                            "kmh": float(el.get("freespeed")) * KMH,
                            "length_m": float(el.get("length")),
                        }
                    )
                el.clear()
    links = pd.DataFrame(rows).set_index("id")
    links["middle"] = shapely.points(
        [
            ((nodes[a][0] + nodes[b][0]) / 2, (nodes[a][1] + nodes[b][1]) / 2)
            for a, b in zip(links["from"], links["to"], strict=True)
        ]
    )
    return links


# Untagged secondary links at 30 km/h with fewer than 5 candidates within 200 m.
def _rural_links(links, untagged, candidates):
    secondary = links[(links["highway"] == "secondary") & links["way"].isin(untagged)]
    print(f"untagged secondary links: {len(secondary)}")
    n_before = len(secondary)
    secondary = secondary[secondary["kmh"].round(6) == DEFAULT_KMH]
    print(
        f"untagged secondary links: {n_before - len(secondary)} of {n_before} "
        f"dropped, not at {DEFAULT_KMH} km/h"
    )
    tree = shapely.STRtree(candidates)
    pairs = tree.query(
        shapely.buffer(secondary["middle"].to_numpy(), RADIUS_M), predicate="intersects"
    )
    near = np.bincount(pairs[0], minlength=len(secondary))
    n_before = len(secondary)
    rural = secondary[near < MIN_CANDIDATES]
    print(
        f"untagged secondary links: {n_before - len(rural)} of {n_before} dropped, "
        f"{MIN_CANDIDATES} or more candidates within {RADIUS_M} m; {len(rural)} "
        f"raised to {RURAL_KMH} km/h, {rural['length_m'].sum() / 1000:.0f} km"
    )
    return rural


# The raised links' free speed rewritten, line by line.
def _write_speeds(network, rural, path):
    wanted, done = set(rural.index), 0
    speed = repr(RURAL_KMH / KMH)
    with gzip.open(network, "rt") as source, gzip.open(path, "wt") as target:
        for line in source:
            match = LINK_START.match(line)
            if match and match.group(2) in wanted:
                line = LINK_START.sub(rf"\g<1>\g<2>\g<3>{speed}\g<5>", line, count=1)
                done += 1
            target.write(line)
    if done != len(wanted):
        message = f"{path.name}: {done} of {len(wanted)} links found"
        raise RuntimeError(message)


# Every car link into a junction with a traffic signal within 30 m.
def _signalised_links(network, signals):
    nodes, into, out_of = {}, {}, {}
    with gzip.open(network, "rt") as file:
        for line in file:
            node = NODE.search(line)
            if node:
                nodes[node.group(1)] = (float(node.group(2)), float(node.group(3)))
                continue
            link = LINK.search(line)
            if link and "car" in link.group(4).split(","):
                into.setdefault(link.group(3), []).append(link.group(1))
                out_of.setdefault(link.group(2), []).append(link.group(1))
    junctions = [
        n for n in nodes if len(into.get(n, [])) > 1 or len(out_of.get(n, [])) > 1
    ]
    tree = shapely.STRtree(signals)
    hits = tree.query(
        shapely.buffer(shapely.points([nodes[n] for n in junctions]), SIGNAL_RADIUS_M),
        predicate="intersects",
    )
    lit = [junctions[i] for i in np.unique(hits[0])]
    links = {link for n in lit for link in into.get(n, [])}
    n_car = sum(len(v) for v in into.values())
    print(
        f"junctions: {len(lit)} of {len(junctions)} with a traffic light within "
        f"{SIGNAL_RADIUS_M} m; {len(links)} of {n_car} car links into them, "
        f"{WAIT_S} s each"
    )
    return links


# The crossing penalty written into each listed link's attributes, line by line.
def _write_attribute(network, links, path, attribute):
    name, java_class, value = attribute
    line_out = (
        f'\t\t\t\t<attribute name="{name}" class="{java_class}">{value}</attribute>\n'
    )
    done, inside = 0, False
    with gzip.open(network, "rt") as source, gzip.open(path, "wt") as target:
        for line in source:
            start = LINK_ID.match(line)
            if start:
                inside = start.group(1) in links
            elif inside and line.strip() == "</attributes>":
                target.write(line_out)
                done += 1
                inside = False
            elif inside and line.strip() == "</link>":
                target.write(f"\t\t\t<attributes>\n{line_out}\t\t\t</attributes>\n")
                done += 1
                inside = False
            target.write(line)
    if done != len(links):
        message = f"{path.name}: {done} of {len(links)} links found"
        raise RuntimeError(message)
