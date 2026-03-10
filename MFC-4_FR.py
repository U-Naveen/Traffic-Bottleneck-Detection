

from pyrosm import OSM
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import random
import copy

osm_file = r"C:\Users\kavee\Downloads\Dataset\coimbatore.pbf"
osm = OSM(osm_file)

nodes, edges = osm.get_network(network_type="driving", nodes=True)
G_ig = osm.to_graph(nodes, edges)

G = nx.Graph()

for edge in G_ig.es:
    u, v   = edge.source, edge.target
    length = edge["length"] if edge["length"] else 100
    hw     = edge["highway"] if "highway" in edge.attributes() else None

    if   hw in ["motorway", "trunk"]:
        capacity, speed = 120, 80
    elif hw in ["primary", "secondary"]:
        capacity, speed = 60, 50
    elif hw in ["tertiary"]:
        capacity, speed = 25, 35
    else:
        capacity, speed = 10, 25

    G.add_edge(u, v,
               length=length,
               speed=speed,
               capacity=capacity,
               flow=0,
               travel_time=0,
               cost=0)

largest_cc = max(nx.connected_components(G), key=len)
G = G.subgraph(largest_cc).copy()
G = G.subgraph(list(G.nodes)[:800]).copy()

print(f"Graph: {len(G.nodes)} nodes, {len(G.edges)} edges")
caps = [d["capacity"] for u,v,d in G.edges(data=True)]
print(f"Capacity range: {min(caps)}–{max(caps)}, mean={sum(caps)/len(caps):.1f}")


def update_travel_time(G):
    for u, v, d in G.edges(data=True):
        T0 = d["length"] / (d["speed"] * 1000 / 3600)
        d["travel_time"] = T0 * (1 + 0.15 * (d["flow"] / d["capacity"]) ** 4)


def simulate(G, vehicles, iterations=10, seed=42):
    random.seed(seed)
    nodes_list = list(G.nodes)
    batch = vehicles // iterations

    for _ in range(iterations):
        update_travel_time(G)
        for u, v, d in G.edges(data=True):
            d["cost"] = d["travel_time"]

        for _ in range(batch):
            s = random.choice(nodes_list)
            t = random.choice(nodes_list)
            if s == t:
                continue
            try:
                path = nx.shortest_path(G, s, t, weight="cost")
                for u, v in zip(path[:-1], path[1:]):
                    G[u][v]["flow"] += 1
            except nx.NetworkXNoPath:
                continue

def reroute_and_simulate(G_phase1, vehicles, iterations=10,
                          threshold=0.9, seed=99):

    G2 = copy.deepcopy(G_phase1)

    bottlenecks = [(u, v, d["flow"]/d["capacity"])
                   for u, v, d in G2.edges(data=True)
                   if d["flow"]/d["capacity"] > threshold]
    bottlenecks.sort(key=lambda x: -x[2])

    removed = 0
    bridges = []

    for u, v, vc in bottlenecks:
        if not G2.has_edge(u, v):
            continue
        edge_data = G2[u][v].copy()
        G2.remove_edge(u, v)
        if nx.is_connected(G2):
            removed += 1
        else:
            G2.add_edge(u, v, **edge_data)
            bridges.append((u, v, vc))

    print(f"  Pass 1 — Removed {removed} non-bridge bottlenecks")
    print(f"  Pass 1 — {len(bridges)} bridge bottlenecks remain")

    boosted_pairs = set()
    for u, v, vc in bridges:
        for endpoint in [u, v]:
            for nbr in G2.neighbors(endpoint):
                if (endpoint, nbr) not in boosted_pairs and \
                   (nbr, endpoint) not in boosted_pairs and \
                   (endpoint, nbr) != (u, v) and \
                   (nbr, endpoint) != (u, v):
                    G2[endpoint][nbr]["capacity"] *= 3
                    boosted_pairs.add((endpoint, nbr))

    print(f"  Pass 2 — Boosted capacity on {len(boosted_pairs)} neighbour edges")

    # Reset flows
    for u, v, d in G2.edges(data=True):
        d["flow"]        = 0
        d["travel_time"] = 0
        d["cost"]        = 0

    random.seed(seed)
    nodes_list = list(G2.nodes)
    sub_batch  = vehicles // (iterations * 3)   

    total_iters = iterations * 3
    for i in range(total_iters):
        update_travel_time(G2)
        for u, v, d in G2.edges(data=True):
            d["cost"] = d["travel_time"]

        routed = 0
        for _ in range(sub_batch):
            s = random.choice(nodes_list)
            t = random.choice(nodes_list)
            if s == t:
                continue
            try:
                path = nx.shortest_path(G2, s, t, weight="cost")
                for u, v in zip(path[:-1], path[1:]):
                    G2[u][v]["flow"] += 1
                routed += 1
            except nx.NetworkXNoPath:
                continue

        if (i+1) % 5 == 0:
            vcs = [d["flow"]/d["capacity"] for _,_,d in G2.edges(data=True)]
            bn  = sum(1 for r in vcs if r > 0.9)
            print(f"    Iter {i+1:2d}/{total_iters}: routed={routed} | "
                  f"bottlenecks={bn} | max_vc={max(vcs):.3f}")

    update_travel_time(G2)
    return G2

random.seed(42)
n_edges  = len(G.edges)
mean_cap = sum(d["capacity"] for u,v,d in G.edges(data=True)) / n_edges
VEHICLES = int(n_edges * mean_cap * 0.25)

print(f"\nVehicles: {VEHICLES}")

print("\n=== Phase 1: Base Simulation ===")
update_travel_time(G)
simulate(G, VEHICLES, iterations=10, seed=42)
update_travel_time(G)

ratios1 = [d["flow"] / d["capacity"] for u,v,d in G.edges(data=True)]
bn1     = sum(1 for r in ratios1 if r > 0.9)
severe1 = sum(1 for r in ratios1 if r > 2.0)
max_vc1 = max(ratios1)
avg_vc1 = sum(ratios1) / len(ratios1)
print(f"Bottlenecks: {bn1} | Severe: {severe1} | Max: {max_vc1:.3f} | Avg: {avg_vc1:.3f}")

print("\n=== Phase 2: Smart Rerouting ===")
G2 = reroute_and_simulate(G, VEHICLES, iterations=10, threshold=0.9, seed=99)

ratios2 = [d["flow"] / d["capacity"] for u,v,d in G2.edges(data=True)]
bn2     = sum(1 for r in ratios2 if r > 0.9)
severe2 = sum(1 for r in ratios2 if r > 2.0)
max_vc2 = max(ratios2)
avg_vc2 = sum(ratios2) / len(ratios2)

pct_bn = 100*(bn1-bn2)/max(bn1,1)
pct_sv = 100*(severe1-severe2)/max(severe1,1)

print(f"\n{'═'*54}")
print(f"  IMPROVEMENT SUMMARY")
print(f"{'═'*54}")
print(f"  {'Metric':<32} {'Before':>7}  {'After':>7}  {'Δ':>7}")
print(f"  {'─'*52}")
print(f"  {'Bottlenecks (v/c > 0.9)':<32} {bn1:>7}  {bn2:>7}  {bn2-bn1:>+7}")
print(f"  {'Severe      (v/c > 2.0)':<32} {severe1:>7}  {severe2:>7}  {severe2-severe1:>+7}")
print(f"  {'Max v/c':<32} {max_vc1:>7.3f}  {max_vc2:>7.3f}  {max_vc2-max_vc1:>+7.3f}")
print(f"  {'Avg v/c':<32} {avg_vc1:>7.3f}  {avg_vc2:>7.3f}  {avg_vc2-avg_vc1:>+7.3f}")
print(f"  {'Bottleneck reduction':<32} {pct_bn:>6.1f}%")
print(f"  {'Severe reduction':<32} {pct_sv:>6.1f}%")
print(f"{'═'*54}")

fig, axes = plt.subplots(1, 2, figsize=(20, 9))
pos = nx.spring_layout(G, seed=42)

for ax, G_plot, title in [
    (axes[0], G,
     f"BEFORE Rerouting\nBottlenecks: {bn1} | Max v/c: {max_vc1:.2f} | Avg: {avg_vc1:.3f}"),
    (axes[1], G2,
     f"AFTER Rerouting\nBottlenecks: {bn2} | Max v/c: {max_vc2:.2f} | Avg: {avg_vc2:.3f}")
]:
    colors, widths = [], []
    for u, v, d in G_plot.edges(data=True):
        r = d["flow"] / d["capacity"]
        if   r < 0.5: colors.append("green");  widths.append(0.8)
        elif r < 0.9: colors.append("orange"); widths.append(1.4)
        else:         colors.append("red");    widths.append(2.2)

    nx.draw(G_plot, pos, ax=ax,
            node_size=6, node_color="steelblue",
            edge_color=colors, width=widths)
    ax.set_title(title, fontsize=12, fontweight="bold")

axes[1].legend(handles=[
    Line2D([0],[0], color="green",  lw=2, label="Free flow  (v/c < 0.5)"),
    Line2D([0],[0], color="orange", lw=2, label="Moderate   (0.5–0.9)"),
    Line2D([0],[0], color="red",    lw=2, label="Congested  (v/c > 0.9)"),
], loc="lower left", fontsize=10)
    
plt.suptitle("Coimbatore Traffic Simulation — Smart Rerouting",
             fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("coimbatore_smart_rerouting.png", dpi=150, bbox_inches="tight")
plt.show()
