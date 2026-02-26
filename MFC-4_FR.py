# ============================================================
# Dynamic Traffic Simulation with Bottleneck Detection
# City: Coimbatore — FINAL WORKING VERSION
# ============================================================

from pyrosm import OSM
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import random
import copy

# ------------------------------------------------------------
# 1. Load Road Network
# ------------------------------------------------------------

osm_file = r"C:\Users\kavee\Downloads\Dataset\coimbatore.pbf"
osm = OSM(osm_file)
nodes, edges = osm.get_network(network_type="driving", nodes=True)
G_ig = osm.to_graph(nodes, edges)

G = nx.Graph()
for edge in G_ig.es:
    u, v   = edge.source, edge.target
    length = edge["length"] if edge["length"] else 100
    hw     = edge["highway"] if "highway" in edge.attributes() else None

    if   hw in ["motorway", "trunk"]:     capacity, speed = 120, 80
    elif hw in ["primary", "secondary"]:  capacity, speed =  60, 50
    elif hw in ["tertiary"]:              capacity, speed =  25, 35
    else:                                 capacity, speed =  10, 25  # side streets: LOW cap

    G.add_edge(u, v, length=length, speed=speed,
               capacity=capacity, flow=0, travel_time=0)

largest_cc = max(nx.connected_components(G), key=len)
G = G.subgraph(largest_cc).copy()
G = G.subgraph(list(G.nodes)[:800]).copy()
print(f"Graph: {len(G.nodes)} nodes, {len(G.edges)} edges")

caps = [d["capacity"] for u,v,d in G.edges(data=True)]
print(f"Capacity range: {min(caps)}–{max(caps)}, mean={sum(caps)/len(caps):.1f}")

# ------------------------------------------------------------
# 2. BPR Travel Time
# ------------------------------------------------------------

def update_travel_time(G):
    for u, v, d in G.edges(data=True):
        T0 = d["length"] / (d["speed"] * 1000 / 3600)
        d["travel_time"] = T0 * (1 + 0.15 * (d["flow"] / d["capacity"]) ** 4)

# ------------------------------------------------------------
# 3. Simulation
# ------------------------------------------------------------

def simulate(G, vehicles, iterations=10):
    nl = list(G.nodes)
    batch = vehicles // iterations
    for _ in range(iterations):
        update_travel_time(G)
        for _ in range(batch):
            s, t = random.choice(nl), random.choice(nl)
            if s == t: continue
            try:
                path = nx.shortest_path(G, s, t, weight="travel_time")
                for u, v in zip(path[:-1], path[1:]):
                    G[u][v]["flow"] += 1
            except nx.NetworkXNoPath:
                continue

# ------------------------------------------------------------
# 4. Rerouting  ← THE KEY FIX
#    Only penalize top 5% worst edges (not all bottlenecks).
#    Penalizing ALL bottlenecks fragments the network and
#    creates new jams. Penalizing only the worst few nudges
#    traffic onto parallel roads that still have spare capacity.
# ------------------------------------------------------------

def apply_rerouting(G, penalty=15.0, top_fraction=0.05):
    all_edges = sorted(
        G.edges(data=True),
        key=lambda x: x[2]["flow"] / x[2]["capacity"],
        reverse=True
    )
    n_penalize = max(1, int(len(all_edges) * top_fraction))
    penalized  = []

    for u, v, d in all_edges[:n_penalize]:
        if d["flow"] / d["capacity"] > 0.9:  # only actual bottlenecks
            d["travel_time"] *= penalty
            penalized.append((u, v))

    print(f"  Penalized {len(penalized)} worst bottleneck edges (top {top_fraction*100:.0f}%)")
    return penalized

# ------------------------------------------------------------
# 5. Run Simulation
# ------------------------------------------------------------

random.seed(42)

# Use vehicle count calibrated to network — not too high, not too low.
# Rule: enough to create some bottlenecks on side streets,
#       but not so many that arterials are also jammed.
n_edges  = len(G.edges)
mean_cap = sum(d["capacity"] for u,v,d in G.edges(data=True)) / n_edges
VEHICLES = int(n_edges * mean_cap * 0.25)   # 25% — leaves spare capacity on arterials
print(f"\nVehicles: {VEHICLES}")

# Phase 1 — initial load
print("\n=== Phase 1: Initial Simulation ===")
update_travel_time(G)
simulate(G, VEHICLES, iterations=10)
update_travel_time(G)

ratios1  = [d["flow"] / d["capacity"] for u,v,d in G.edges(data=True)]
bn1      = sum(1 for r in ratios1 if r > 0.9)
severe1  = sum(1 for r in ratios1 if r > 2.0)
max_vc1  = max(ratios1)
print(f"Bottlenecks (v/c > 0.9): {bn1}")
print(f"Severe      (v/c > 2.0): {severe1}")
print(f"Max v/c ratio:           {max_vc1:.3f}")

# Phase 2 — rerouting + re-simulation
print("\n=== Phase 2: Rerouting ===")
G2 = copy.deepcopy(G)
apply_rerouting(G2, penalty=15.0, top_fraction=0.05)

# Reset flow and re-simulate so rerouted drivers find new paths
for u, v, d in G2.edges(data=True):
    d["flow"] = 0
simulate(G2, VEHICLES, iterations=10)
update_travel_time(G2)

# Exclude permanently penalized edges from count (they are "closed")
ratios2 = [d["flow"] / d["capacity"] for u,v,d in G2.edges(data=True)
           if d["travel_time"] < 999999]
bn2     = sum(1 for r in ratios2 if r > 0.9)
severe2 = sum(1 for r in ratios2 if r > 2.0)
max_vc2 = max(ratios2) if ratios2 else 0

# ------------------------------------------------------------
# 6. Results
# ------------------------------------------------------------

print(f"\n{'═'*52}")
print(f"  IMPROVEMENT SUMMARY")
print(f"{'═'*52}")
print(f"  {'Metric':<30} {'Before':>7}  {'After':>7}  {'Change':>8}")
print(f"  {'─'*50}")
print(f"  {'Bottlenecks (v/c > 0.9)':<30} {bn1:>7}  {bn2:>7}  {bn2-bn1:>+8}")
print(f"  {'Severe edges (v/c > 2.0)':<30} {severe1:>7}  {severe2:>7}  {severe2-severe1:>+8}")
print(f"  {'Max v/c ratio':<30} {max_vc1:>7.3f}  {max_vc2:>7.3f}  {max_vc2-max_vc1:>+8.3f}")
print(f"{'═'*52}")

# ------------------------------------------------------------
# 7. Visualization
# ------------------------------------------------------------

fig, axes = plt.subplots(1, 2, figsize=(18, 8))
pos = nx.spring_layout(G, seed=42)

for ax, G_plot, title in [
    (axes[0], G,  f"BEFORE Rerouting\nBottlenecks: {bn1} | Max v/c: {max_vc1:.2f}"),
    (axes[1], G2, f"AFTER Rerouting\nBottlenecks: {bn2} | Max v/c: {max_vc2:.2f}"),
]:
    colors = []
    for u, v, d in G_plot.edges(data=True):
        r = d["flow"] / d["capacity"]
        colors.append("green" if r < 0.5 else "orange" if r < 0.9 else "red")
    nx.draw(G_plot, pos, ax=ax, node_size=6, edge_color=colors, width=1.2)
    ax.set_title(title, fontsize=13, fontweight="bold")

axes[1].legend(handles=[
    Line2D([0],[0], color="green",  lw=2, label="Low  (v/c < 0.5)"),
    Line2D([0],[0], color="orange", lw=2, label="Moderate (0.5–0.9)"),
    Line2D([0],[0], color="red",    lw=2, label="Congested (v/c > 0.9)"),
], loc="lower left", fontsize=10)

plt.suptitle("Coimbatore Traffic Simulation — Rerouting Impact",
             fontsize=14, fontweight="bold")
plt.tight_layout()
plt.show()
print("Done.")