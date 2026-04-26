# -*- coding: utf-8 -*-
"""
Created on Sun Apr 26 20:59:46 2026

@author: maram
"""

from skyfield.api import Loader, wgs84
import math
import networkx as nx
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.io as pio
import csv
import os
import urllib.request

pio.renderers.default = "browser"

# ================================
# Configuration
# ================================

load = Loader('.')
ts = load.timescale()

TLE_FILE = "starlink.tle"
TLE_URL  = "https://celestrak.org/NORAD/elements/gp.php?GROUP=starlink&FORMAT=tle"

EARTH_RADIUS = 6378
C = 299792.458

MAX_SATS = 600

TIME_STEP_MIN = 5
SIM_HOURS = 24

GROUND_STATIONS = [
    {"name": "Tel-Hai",  "lat": 33.235, "lon": 35.579},
    {"name": "New-York", "lat": 40.7128, "lon": -74.006}
]

START_GS = "Tel-Hai"
END_GS   = "New-York"

CSV_FILE = "simulation_results.csv"


# ================================
# Vector math
# ================================

def norm(v):
    return math.sqrt(v[0]**2 + v[1]**2 + v[2]**2)

def sub(a, b):
    return (a[0]-b[0], a[1]-b[1], a[2]-b[2])

def dot(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]


# ================================
# LOS
# ================================

def has_los_sat_sat(r1, r2):
    dx = r2[0]-r1[0]
    dy = r2[1]-r1[1]
    dz = r2[2]-r1[2]

    t = -(r1[0]*dx + r1[1]*dy + r1[2]*dz) / (dx*dx + dy*dy + dz*dz + 1e-9)
    t = max(0.0, min(1.0, t))

    cx = r1[0] + t*dx
    cy = r1[1] + t*dy
    cz = r1[2] + t*dz

    return math.sqrt(cx*cx + cy*cy + cz*cz) >= EARTH_RADIUS


def has_los_ground(gs, sat):
    v = sub(sat, gs)
    return dot(v, gs) > 0


# ================================
# Load satellites
# ================================

def load_sats():
    if os.path.exists(TLE_FILE):
        print(f"טוען לווינים מקובץ מקומי: {TLE_FILE}")
        sats = load.tle_file(TLE_FILE)
    else:
        print("קובץ מקומי לא נמצא — מוריד מ-Celestrak...")
        urllib.request.urlretrieve(TLE_URL, TLE_FILE)
        sats = load.tle_file(TLE_FILE)
        print(f"נשמר: {TLE_FILE}")
    return sats[:MAX_SATS]


# ================================
# Positions
# ================================

def satellite_positions(sats, t):
    data = []
    for s in sats:
        pos = tuple(s.at(t).position.km)
        data.append({"id": int(s.model.satnum), "eci": pos})
    return data


def ground_positions(t):
    data = []
    for g in GROUND_STATIONS:
        topo = wgs84.latlon(g["lat"], g["lon"])
        pos  = tuple(topo.at(t).position.km)
        data.append({"name": g["name"], "eci": pos})
    return data


# ================================
# LOS table — עם חיתוך מרחק מראש
# ================================

MAX_ISL_KM = 5000

def build_los_table(sats):
    los = {s["id"]: set() for s in sats}

    for i in range(len(sats)):
        for j in range(i+1, len(sats)):
            d = norm(sub(sats[i]["eci"], sats[j]["eci"]))
            if d > MAX_ISL_KM:
                continue

            if has_los_sat_sat(sats[i]["eci"], sats[j]["eci"]):
                los[sats[i]["id"]].add(sats[j]["id"])
                los[sats[j]["id"]].add(sats[i]["id"])

    return los


# ================================
# Graph
# ================================

def build_graph(sats, gs, los):
    G = nx.Graph()
    sat_map = {s["id"]: s for s in sats}

    for s in sats:
        G.add_node(f"SAT:{s['id']}")
    for g in gs:
        G.add_node(f"GS:{g['name']}")

    for sid, neighbors in los.items():
        for nb in neighbors:
            if sid < nb:
                d = norm(sub(sat_map[sid]["eci"], sat_map[nb]["eci"]))
                G.add_edge(f"SAT:{sid}", f"SAT:{nb}",
                           distance_km=d, latency_sec=d/C)

    for g in gs:
        for s in sats:
            if has_los_ground(g["eci"], s["eci"]):
                d = norm(sub(g["eci"], s["eci"]))
                G.add_edge(f"GS:{g['name']}", f"SAT:{s['id']}",
                           distance_km=d, latency_sec=d/C)
    return G


# ================================
# Shortest path
# ================================

def shortest_path(G):
    try:
        path = nx.shortest_path(G, f"GS:{START_GS}", f"GS:{END_GS}",
                                weight="latency_sec")
        latency = nx.shortest_path_length(G, f"GS:{START_GS}", f"GS:{END_GS}",
                                          weight="latency_sec")
        distance = sum(G[a][b]["distance_km"] for a, b in zip(path, path[1:]))
        return path, distance, latency
    except:
        return None, None, None


# ================================
# Earth sphere
# ================================

def earth_sphere():
    N = 60

    phi   = [i * math.pi   / N for i in range(N)]
    theta = [i * 2*math.pi / N for i in range(N)]

    x = []
    y = []
    z = []

    for p in phi:
        rowx = []
        rowy = []
        rowz = []
        for t in theta:
            rowx.append(EARTH_RADIUS * math.sin(p) * math.cos(t))
            rowy.append(EARTH_RADIUS * math.sin(p) * math.sin(t))
            rowz.append(EARTH_RADIUS * math.cos(p))
        x.append(rowx)
        y.append(rowy)
        z.append(rowz)

    return go.Surface(
        x=x, y=y, z=z,
        colorscale=[
            [0.0, "#0a2a6e"],
            [0.5, "#1a5fb4"],
            [1.0, "#3584e4"],
        ],
        showscale=False,
        opacity=0.85
    )


# ================================
# שמירה ל-CSV
# ================================

def save_to_csv(rows):
    with open(CSV_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["step", "time_utc", "distance_km", "latency_ms", "hops"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nנשמר קובץ: {CSV_FILE}")


# ================================
# Simulation + animation
# ================================

def main():
    print("טוען לווינים...")
    sats_obj = load_sats()
    print(f"נטענו {len(sats_obj)} לווינים")

    t0        = ts.now()
    latencies = []
    steps     = int((SIM_HOURS * 60) / TIME_STEP_MIN)
    frames    = []
    csv_rows  = []

    for i in range(steps):

        t = t0 + i * TIME_STEP_MIN / (24 * 60)

        sats = satellite_positions(sats_obj, t)
        gs   = ground_positions(t)
        los  = build_los_table(sats)
        G    = build_graph(sats, gs, los)

        path, dist, lat = shortest_path(G)

        print("\n============================")
        print(f"Time step {i+1}/{steps} | UTC:", t.utc_iso())

        if path:
            print("Path:")
            for p in path:
                print(" ->", p)
            print("Total distance:", round(dist, 1), "km")
            print("Latency:", round(lat*1000, 2), "ms")

            latencies.append(lat * 1000)

            csv_rows.append({
                "step":        i + 1,
                "time_utc":    t.utc_iso(),
                "distance_km": round(dist, 1),
                "latency_ms":  round(lat * 1000, 2),
                "hops":        len(path) - 1
            })

        # ---- Traces ----
        sat_trace = go.Scatter3d(
            x=[s["eci"][0] for s in sats],
            y=[s["eci"][1] for s in sats],
            z=[s["eci"][2] for s in sats],
            mode="markers",
            marker=dict(size=2, color="white")
        )

        gs_trace = go.Scatter3d(
            x=[g["eci"][0] for g in gs],
            y=[g["eci"][1] for g in gs],
            z=[g["eci"][2] for g in gs],
            mode="markers+text",
            marker=dict(size=6, color="red"),
            text=[g["name"] for g in gs]
        )

        traces = [earth_sphere(), sat_trace, gs_trace]

        if path:
            coords = []
            for node in path:
                if node.startswith("SAT"):
                    sid = int(node.split(":")[1])
                    for s in sats:
                        if s["id"] == sid:
                            coords.append(s["eci"])
                else:
                    name = node.split(":")[1]
                    for g in gs:
                        if g["name"] == name:
                            coords.append(g["eci"])

            traces.append(go.Scatter3d(
                x=[c[0] for c in coords],
                y=[c[1] for c in coords],
                z=[c[2] for c in coords],
                mode="lines",
                line=dict(color="green", width=6)
            ))

        frames.append(go.Frame(data=traces, name=str(i)))

    save_to_csv(csv_rows)

    # ================================
    # סיכום סטטיסטי — MAX / MIN / AVG
    # ================================
    if latencies:
        print("\n==============================")
        print("      סיכום ה-Latency         ")
        print("==============================")
        print(f"  MAX latency : {round(max(latencies), 2)} ms")
        print(f"  MIN latency : {round(min(latencies), 2)} ms")
        print(f"  AVG latency : {round(sum(latencies)/len(latencies), 2)} ms")
        print("==============================\n")

    # ---- Figure ----
    fig = go.Figure(data=frames[0].data, frames=frames)

    fig.update_layout(
        title=dict(
            text="Starlink Network Simulation",
            font=dict(color="white", size=16)
        ),
        paper_bgcolor="black",
        scene=dict(
            bgcolor="black",
            aspectmode="data",
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            zaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        ),
        legend=dict(font=dict(color="white")),
        updatemenus=[{
            "type": "buttons",
            "showactive": False,
            "y": 0,
            "x": 0.5,
            "xanchor": "center",
            "buttons": [
                {
                    "label": "Play",
                    "method": "animate",
                    "args": [None, {
                        "frame": {"duration": 400, "redraw": True},
                        "fromcurrent": True,
                        "transition": {"duration": 200}
                    }]
                },
                {
                    "label": "Pause",
                    "method": "animate",
                    "args": [[None], {
                        "frame": {"duration": 0, "redraw": False},
                        "mode": "immediate",
                        "transition": {"duration": 0}
                    }]
                }
            ]
        }],
        sliders=[{
            "steps": [
                {"args": [[f.name], {"frame": {"duration": 0, "redraw": True},
                                     "mode": "immediate"}],
                 "label": f.name,
                 "method": "animate"}
                for f in frames
            ],
            "transition": {"duration": 0},
            "x": 0.05, "len": 0.9,
            "currentvalue": {
                "prefix": "Step: ",
                "font": {"color": "white"}
            },
            "font": {"color": "white"}
        }]
    )

    fig.show()

    # ================================
    # היסטוגרמה
    # ================================
    plt.hist(latencies, bins=30)
    plt.xlabel("Latency ms")
    plt.ylabel("Frequency")
    plt.title("Latency distribution Tel-Hai -> New-York")
    plt.show()


if __name__ == "__main__":
    main()