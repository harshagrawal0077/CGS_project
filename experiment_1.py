"""
Empirical Properties of Directed Acyclic Graphs in Natural Language
=====================================================================
Compares structural properties of human dependency trees (from CoNLL-U files)
against randomly generated trees with the same number of nodes.

Metrics:
  - Tree Arity (out-degree distribution of each node)
  - Tree Depth (longest path from root to any leaf)
  - Graph Density (edges / max possible edges)

Usage:
  python analyze_dependency_graphs.py [path_to_conllu_or_dir]

  If a directory is given, all *.conllu files inside are processed together.
  Defaults to the SUD_French-Sequoia directory if no argument is supplied.
"""

import os
import sys
import glob
import random
import math
import collections
import statistics

import matplotlib
          # headless – no display needed
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np


# ──────────────────────────────────────────────────────────────────────────────
# 1.  CoNLL-U PARSER
# ──────────────────────────────────────────────────────────────────────────────

def parse_conllu(path):
    """
    Yield one sentence at a time as a list of (token_id, head_id) pairs.
    Skips multi-word tokens (e.g. "6-7") and empty nodes (e.g. "1.1").
    Only integer IDs are included.
    """
    sentence = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if line.startswith("#"):
                continue
            if line == "":
                if sentence:
                    yield sentence
                    sentence = []
                continue
            cols = line.split("\t")
            if len(cols) < 8:
                continue
            tok_id_str = cols[0]
            # skip multi-word tokens and empty nodes
            if "-" in tok_id_str or "." in tok_id_str:
                continue
            tok_id  = int(tok_id_str)
            head_id = int(cols[6]) if cols[6] != "_" else 0
            sentence.append((tok_id, head_id))
    if sentence:
        yield sentence


def load_all_conllu(source):
    """
    Accept either a single .conllu file or a directory containing them.
    Returns a list of sentences, where each sentence is a list of
    (token_id, head_id) pairs.
    """
    if os.path.isdir(source):
        files = glob.glob(os.path.join(source, "*.conllu"))
    else:
        files = [source]

    all_sentences = []
    for f in sorted(files):
        all_sentences.extend(parse_conllu(f))
    return all_sentences


# ──────────────────────────────────────────────────────────────────────────────
# 2.  GRAPH METRICS  (work on an adjacency list / children dict)
# ──────────────────────────────────────────────────────────────────────────────

def build_children(sentence):
    """
    Build {node: [children]} from (token_id, head_id) pairs.
    Node 0 is the virtual root.
    """
    children = collections.defaultdict(list)
    for tok_id, head_id in sentence:
        children[head_id].append(tok_id)
    return children


def tree_depth(children, root=0):
    """BFS depth from root (longest root→leaf path length in edges)."""
    depth = 0
    frontier = [root]
    while frontier:
        next_frontier = []
        for node in frontier:
            next_frontier.extend(children.get(node, []))
        if next_frontier:
            depth += 1
        frontier = next_frontier
    return depth


def max_arity(children, nodes):
    """Maximum out-degree (number of children) across all real nodes."""
    return max((len(children.get(n, [])) for n in nodes), default=0)


def all_arities(children, nodes):
    """Out-degree of every real node."""
    return [len(children.get(n, [])) for n in nodes]


def graph_density(n_nodes, n_edges):
    """
    Directed graph density = E / (N*(N-1)).
    For a tree E = N-1, so density ≈ 1/(N-1) for large N.
    """
    if n_nodes <= 1:
        return 0.0
    return n_edges / (n_nodes * (n_nodes - 1))


# ──────────────────────────────────────────────────────────────────────────────
# 3.  RANDOM TREE GENERATOR
# ──────────────────────────────────────────────────────────────────────────────

def random_prufer_tree(n):
    """
    Generate a uniformly random labelled tree on n nodes (labels 1..n)
    using the Prüfer sequence algorithm, then root it at node 1 and
    orient all edges away from the root (as in a dependency tree).

    Returns a list of (child, parent) pairs (analogous to CoNLL-U arcs).
    """
    if n == 1:
        return [(1, 0)]   # single node attached to virtual root

    # Step 1: random Prüfer sequence of length n-2
    prufer = [random.randint(1, n) for _ in range(n - 2)]

    # Step 2: decode into an edge list
    degree = [1] * (n + 1)   # index 0 unused; nodes 1..n
    for v in prufer:
        degree[v] += 1

    edges = []
    for v in prufer:
        for u in range(1, n + 1):
            if degree[u] == 1:
                edges.append((u, v))
                degree[u] -= 1
                degree[v] -= 1
                break
    # last edge
    last = [u for u in range(1, n + 1) if degree[u] == 1]
    edges.append((last[0], last[1]))

    # Step 3: root the undirected tree at node 1 via BFS
    adj = collections.defaultdict(list)
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)

    parent = {1: 0}
    queue  = [1]
    visited = {1}
    result_arcs = [(1, 0)]      # root → virtual root 0
    while queue:
        node = queue.pop(0)
        for nb in adj[node]:
            if nb not in visited:
                visited.add(nb)
                parent[nb] = node
                result_arcs.append((nb, node))
                queue.append(nb)

    return result_arcs


# ──────────────────────────────────────────────────────────────────────────────
# 4.  COMPUTE METRICS FOR A LIST OF SENTENCES
# ──────────────────────────────────────────────────────────────────────────────

def compute_metrics(sentences):
    depths    = []
    arities   = []   # per-node out-degrees
    densities = []

    for sent in sentences:
        nodes = [tok_id for tok_id, _ in sent]
        n     = len(nodes)
        if n == 0:
            continue

        ch   = build_children(sent)
        d    = tree_depth(ch, root=0)
        ar   = all_arities(ch, nodes)
        dens = graph_density(n, n - 1)   # a tree always has n-1 edges

        depths.append(d)
        arities.extend(ar)
        densities.append(dens)

    return depths, arities, densities


# ──────────────────────────────────────────────────────────────────────────────
# 5.  MAIN ANALYSIS ROUTINE
# ──────────────────────────────────────────────────────────────────────────────

def main():
    # ── 5a. Load data ──────────────────────────────────────────────────────────
    source = sys.argv[1] if len(sys.argv) > 1 else "SUD_French-Sequoia"
    if not os.path.exists(source):
        # fallback: look for the uploaded single file
        source = "/mnt/user-data/uploads/emea-fr-dev.conllu"

    print(f"Loading CoNLL-U data from: {source}")
    human_sents = load_all_conllu(source)
    print(f"  → {len(human_sents)} sentences loaded.")

    # Filter trivially short sentences (< 2 tokens) to reduce noise
    human_sents = [s for s in human_sents if len(s) >= 2]
    print(f"  → {len(human_sents)} sentences after filtering (≥2 tokens).")

    # ── 5b. Generate matching random trees ─────────────────────────────────────
    print("Generating random trees (Prüfer algorithm) …")
    random.seed(42)
    random_sents = [random_prufer_tree(len(s)) for s in human_sents]
    print("  → Done.")

    # ── 5c. Compute metrics ────────────────────────────────────────────────────
    h_depths, h_arities, h_densities = compute_metrics(human_sents)
    r_depths, r_arities, r_densities = compute_metrics(random_sents)

    # ── 5d. Summary statistics ─────────────────────────────────────────────────
    def summarise(label, depths, arities, densities):
        print(f"\n{'='*60}")
        print(f"  {label}")
        print(f"{'='*60}")
        print(f"  Depth    — mean={statistics.mean(depths):.2f}  "
              f"median={statistics.median(depths):.1f}  "
              f"max={max(depths)}")
        print(f"  Arity    — mean={statistics.mean(arities):.2f}  "
              f"median={statistics.median(arities):.1f}  "
              f"max={max(arities)}")
        print(f"  Density  — mean={statistics.mean(densities):.5f}  "
              f"median={statistics.median(densities):.5f}")

    summarise("HUMAN LANGUAGE TREES (SUD French-Sequoia)", h_depths, h_arities, h_densities)
    summarise("RANDOM TREES (Prüfer)",                     r_depths, r_arities, r_densities)

    # ── 5e. Arity distribution table ──────────────────────────────────────────
    print("\n--- Arity distribution (fraction of nodes with out-degree k) ---")
    h_counter = collections.Counter(h_arities)
    r_counter = collections.Counter(r_arities)
    h_total   = sum(h_counter.values())
    r_total   = sum(r_counter.values())
    max_k     = max(max(h_counter), max(r_counter))
    print(f"{'k':>4}  {'Human':>8}  {'Random':>8}")
    for k in range(0, min(max_k + 1, 20)):
        h_frac = h_counter.get(k, 0) / h_total
        r_frac = r_counter.get(k, 0) / r_total
        print(f"{k:>4}  {h_frac:>8.4f}  {r_frac:>8.4f}")

    # ── 5f. Plot ───────────────────────────────────────────────────────────────
    plt.rcParams.update({
        "font.family":      "DejaVu Sans",
        "axes.spines.top":  False,
        "axes.spines.right":False,
        "axes.grid":        True,
        "grid.alpha":       0.3,
        "grid.linestyle":   "--",
        "axes.titlesize":   13,
        "axes.titleweight": "bold",
        "axes.labelsize":   11,
        "xtick.labelsize":  10,
        "ytick.labelsize":  10,
        "legend.fontsize":  10,
        "legend.framealpha":0.8,
    })

    H_COL  = "#3A86FF"   # vivid blue  – human
    R_COL  = "#FF6B6B"   # coral red   – random
    H_DARK = "#1B4FCC"
    R_DARK = "#CC2222"

    fig = plt.figure(figsize=(18, 12))
    fig.patch.set_facecolor("#F8F9FA")
    fig.suptitle(
        "Empirical Properties of Dependency Trees\n"
        "Human Language  vs  Random Trees (Prüfer)",
        fontsize=16, fontweight="bold", y=0.98, color="#1a1a2e"
    )
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.50, wspace=0.38)

    h_lengths = [len(s) for s in human_sents]
    r_lengths = [len(s) for s in random_sents]
    h_max_ar  = [max(all_arities(build_children(s), [t for t, _ in s])) for s in human_sents]
    r_max_ar  = [max(all_arities(build_children(s), [t for t, _ in s])) for s in random_sents]

    # ── Panel 1: Depth — side-by-side bar chart ────────────────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_facecolor("#FFFFFF")
    max_d  = max(max(h_depths), max(r_depths))
    d_vals = list(range(0, max_d + 1))
    h_d_counts = [h_depths.count(d) / len(h_depths) for d in d_vals]
    r_d_counts = [r_depths.count(d) / len(r_depths) for d in d_vals]
    w = 0.38
    x = np.array(d_vals)
    ax1.bar(x - w/2, h_d_counts, width=w, color=H_COL, label="Human",  zorder=3)
    ax1.bar(x + w/2, r_d_counts, width=w, color=R_COL, label="Random", zorder=3)
    ax1.set_title("Tree Depth Distribution")
    ax1.set_xlabel("Depth (edges from root)")
    ax1.set_ylabel("Fraction of sentences")
    ax1.legend()
    # annotate means
    ax1.axvline(statistics.mean(h_depths), color=H_DARK, linewidth=1.5,
                linestyle=":", label=f"Human mean={statistics.mean(h_depths):.1f}")
    ax1.axvline(statistics.mean(r_depths), color=R_DARK, linewidth=1.5,
                linestyle=":", label=f"Random mean={statistics.mean(r_depths):.1f}")
    ax1.legend(fontsize=8)

    # ── Panel 2: Arity — grouped bar with linear scale ────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_facecolor("#FFFFFF")
    max_k_plot = min(max(max(h_arities), max(r_arities)), 10)
    k_vals  = list(range(0, max_k_plot + 1))
    h_k_fr  = [h_counter.get(k, 0) / h_total for k in k_vals]
    r_k_fr  = [r_counter.get(k, 0) / r_total for k in k_vals]
    x2 = np.array(k_vals)
    ax2.bar(x2 - w/2, h_k_fr, width=w, color=H_COL, label="Human",  zorder=3)
    ax2.bar(x2 + w/2, r_k_fr, width=w, color=R_COL, label="Random", zorder=3)
    ax2.set_title("Node Arity (Out-Degree) Distribution")
    ax2.set_xlabel("Arity  k  (number of dependents)")
    ax2.set_ylabel("Fraction of nodes")
    ax2.legend()
    # annotate heavy tail visually
    ax2.annotate("Human\nheavy tail →", xy=(4.8, max(h_k_fr[4] if len(h_k_fr)>4 else 0, 0.001)),
                 fontsize=8, color=H_DARK, ha="center")

    # ── Panel 3: Depth box plot ────────────────────────────────────────────────
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.set_facecolor("#FFFFFF")
    bp = ax3.boxplot(
        [h_depths, r_depths],
        labels=["Human", "Random"],
        patch_artist=True,
        widths=0.5,
        medianprops=dict(color="white", linewidth=2.5),
        whiskerprops=dict(linewidth=1.5),
        capprops=dict(linewidth=1.5),
        flierprops=dict(marker="o", markersize=4, alpha=0.5),
        zorder=3
    )
    bp["boxes"][0].set_facecolor(H_COL)
    bp["boxes"][1].set_facecolor(R_COL)
    bp["fliers"][0].set_markerfacecolor(H_DARK)
    bp["fliers"][1].set_markerfacecolor(R_DARK)
    ax3.set_title("Tree Depth — Box Plot")
    ax3.set_ylabel("Tree depth (edges)")
    # add mean dots
    for i, data in enumerate([h_depths, r_depths], 1):
        ax3.scatter(i, statistics.mean(data), color="white",
                    s=60, zorder=5, marker="D", edgecolors="black", linewidths=0.8)

    # ── Panel 4: Depth vs sentence length — scatter + trend ───────────────────
    ax4 = fig.add_subplot(gs[1, 0])
    ax4.set_facecolor("#FFFFFF")
    ax4.scatter(h_lengths, h_depths, color=H_COL, alpha=0.55, s=25,
                label="Human", edgecolors=H_DARK, linewidths=0.3, zorder=3)
    ax4.scatter(r_lengths, r_depths, color=R_COL, alpha=0.55, s=25,
                label="Random", edgecolors=R_DARK, linewidths=0.3, zorder=3)
    # trend lines
    for lengths, depths, col in [(h_lengths, h_depths, H_DARK),
                                  (r_lengths, r_depths, R_DARK)]:
        z = np.polyfit(lengths, depths, 1)
        p = np.poly1d(z)
        xs = np.linspace(min(lengths), max(lengths), 100)
        ax4.plot(xs, p(xs), color=col, linewidth=2, linestyle="--", zorder=4)
    ax4.set_title("Tree Depth  vs  Sentence Length")
    ax4.set_xlabel("Sentence length (tokens)")
    ax4.set_ylabel("Tree depth")
    ax4.legend()

    # ── Panel 5: Max arity vs sentence length ─────────────────────────────────
    ax5 = fig.add_subplot(gs[1, 1])
    ax5.set_facecolor("#FFFFFF")
    ax5.scatter(h_lengths, h_max_ar, color=H_COL, alpha=0.55, s=25,
                label="Human", edgecolors=H_DARK, linewidths=0.3, zorder=3)
    ax5.scatter(r_lengths, r_max_ar, color=R_COL, alpha=0.55, s=25,
                label="Random", edgecolors=R_DARK, linewidths=0.3, zorder=3)
    for lengths, max_ar, col in [(h_lengths, h_max_ar, H_DARK),
                                   (r_lengths, r_max_ar, R_DARK)]:
        z = np.polyfit(lengths, max_ar, 1)
        p = np.poly1d(z)
        xs = np.linspace(min(lengths), max(lengths), 100)
        ax5.plot(xs, p(xs), color=col, linewidth=2, linestyle="--", zorder=4)
    ax5.set_title("Max Node Arity  vs  Sentence Length")
    ax5.set_xlabel("Sentence length (tokens)")
    ax5.set_ylabel("Max arity in sentence")
    ax5.legend()

    # ── Panel 6: Summary stats bar chart ──────────────────────────────────────
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.set_facecolor("#FFFFFF")
    metrics    = ["Mean\nDepth", "Median\nDepth", "Max\nArity\n(norm)"]
    h_vals_bar = [
        statistics.mean(h_depths),
        statistics.median(h_depths),
        max(h_arities) / 2,          # halved so it fits the same scale
    ]
    r_vals_bar = [
        statistics.mean(r_depths),
        statistics.median(r_depths),
        max(r_arities) / 2,
    ]
    x6 = np.arange(len(metrics))
    ax6.bar(x6 - w/2, h_vals_bar, width=w, color=H_COL, label="Human",  zorder=3)
    ax6.bar(x6 + w/2, r_vals_bar, width=w, color=R_COL, label="Random", zorder=3)
    # value labels on bars
    for xpos, val in zip(x6 - w/2, h_vals_bar):
        ax6.text(xpos, val + 0.1, f"{val:.1f}", ha="center", fontsize=9, color=H_DARK)
    for xpos, val in zip(x6 + w/2, r_vals_bar):
        ax6.text(xpos, val + 0.1, f"{val:.1f}", ha="center", fontsize=9, color=R_DARK)
    ax6.set_xticks(x6)
    ax6.set_xticklabels(metrics)
    ax6.set_title("Summary Statistics Comparison")
    ax6.set_ylabel("Value")
    ax6.legend()

    # ── Legend note at bottom ──────────────────────────────────────────────────
    fig.text(0.5, 0.01,
             "Diamond (◆) in box plot = mean  |  Dashed lines in scatter = linear trend  |  "
             "Max Arity normalised ÷2 in summary panel",
             ha="center", fontsize=8, color="#555555")

    out_path = "dependency_graph_analysis.png"
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"\nPlot saved → {out_path}")

    # ── 5g. Persist CSV summaries ──────────────────────────────────────────────
    import csv

    csv_path = "metrics_summary.csv"
    rows = []
    for i, (hs, rs) in enumerate(zip(human_sents, random_sents)):
        hn = len(hs)
        rn = len(rs)
        hch = build_children(hs)
        rch = build_children(rs)
        h_nodes = [t for t, _ in hs]
        r_nodes = [t for t, _ in rs]
        rows.append({
            "sent_idx":       i,
            "n_tokens":       hn,
            "human_depth":    tree_depth(hch),
            "random_depth":   tree_depth(rch),
            "human_max_arity":  max(all_arities(hch, h_nodes)),
            "random_max_arity": max(all_arities(rch, r_nodes)),
            "human_density":  graph_density(hn, hn - 1),
            "random_density": graph_density(rn, rn - 1),
        })

    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"CSV saved  → {csv_path}")

    print("\nAll done.")


if __name__ == "__main__":
    main()
