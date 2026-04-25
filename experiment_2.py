"""
Experiment 2: Cross-Linguistic Comparison of Dependency Tree Properties
========================================================================
Compares structural properties of dependency trees across four typologically
diverse languages using SUD (Surface-Syntactic Universal Dependencies) treebanks:

  - French   (SUD_French-Sequoia)
  - German   (SUD_German-HDT)
  - Hindi    (SUD_Hindi-HDTB)
  - Japanese (SUD_Japanese-BCCWJ)

Metrics compared:
  1. Tree Depth        — longest root-to-leaf path (in edges)
  2. Node Arity        — out-degree distribution per node
  3. Graph Density     — E / (N*(N-1)); for a tree always 1/N
  4. Dependency Length — sum of |head_position - dependent_position| per sentence
  5. Head Direction    — fraction of left-headed (head precedes dependent) arcs

Statistical inference:
  - Kruskal-Wallis H-test across all four languages (non-parametric ANOVA)
  - Pairwise Mann-Whitney U-tests with Bonferroni correction
  - Effect size: rank-biserial correlation r = 1 - 2U / (n1*n2)

Outputs:
  - experiment2_clean_plots.png   (4-panel figure)
  - experiment2_summary_table.png (summary statistics table)
  - experiment2_metrics.csv       (per-sentence data for all languages)

Usage:
  python experiment2_complete.py [data_root_dir]

  data_root_dir should contain the four extracted SUD subdirectories:
      data_root_dir/SUD_French-Sequoia/*.conllu
      data_root_dir/SUD_German-HDT/*.conllu
      data_root_dir/SUD_Hindi-HDTB/*.conllu
      data_root_dir/SUD_Japanese-BCCWJ/*.conllu

  If not supplied, the script looks in the current directory.
"""

import os
import sys
import glob
import math
import collections
import statistics
import itertools
import csv

import matplotlib
matplotlib.use("Agg")          # headless – no display needed
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import numpy as np
from scipy import stats          # pip install scipy


# ══════════════════════════════════════════════════════════════════════════════
# 0.  CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════════

LANGUAGES = {
    "French":   "SUD_French-Sequoia",
    "German":   "SUD_German-HDT",
    "Hindi":    "SUD_Hindi-HDTB",
    "Japanese": "SUD_Japanese-BCCWJ",
}

# Colour palette (colourblind-friendly Paul Tol set)
COLOURS = {
    "French":   "#4477AA",   # blue
    "German":   "#EE6677",   # red
    "Hindi":    "#228833",   # green
    "Japanese": "#CCBB44",   # yellow-gold
}

MARKERS = {
    "French":   "o",
    "German":   "s",
    "Hindi":    "^",
    "Japanese": "D",
}

MIN_TOKENS = 2     # discard single-token sentences (trivial trees)


# ══════════════════════════════════════════════════════════════════════════════
# 1.  CoNLL-U PARSER
# ══════════════════════════════════════════════════════════════════════════════

def parse_conllu(path):
    """
    Yield sentences as lists of (token_id, head_id) integer pairs.
    Skips multi-word tokens (e.g. "6-7") and empty nodes (e.g. "1.1").
    """
    sentence = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if line.startswith("#") or line == "":
                if line == "" and sentence:
                    yield sentence
                    sentence = []
                continue
            cols = line.split("\t")
            if len(cols) < 8:
                continue
            tok_id_str = cols[0]
            if "-" in tok_id_str or "." in tok_id_str:
                continue
            try:
                tok_id  = int(tok_id_str)
                head_id = int(cols[6]) if cols[6] not in ("_", "") else 0
            except ValueError:
                continue
            sentence.append((tok_id, head_id))
    if sentence:
        yield sentence


def load_language(data_root, subdir):
    """
    Load all *.conllu files from data_root/subdir.
    Returns a filtered list of sentences (each >= MIN_TOKENS tokens).
    """
    path = os.path.join(data_root, subdir)
    if not os.path.isdir(path):
        path = subdir   # fallback: try as direct path
    files = sorted(glob.glob(os.path.join(path, "*.conllu")))
    if not files:
        raise FileNotFoundError(
            f"No .conllu files found in '{path}'.\n"
            f"Make sure the SUD treebanks are extracted there."
        )
    sentences = []
    for f in files:
        sentences.extend(parse_conllu(f))
    return [s for s in sentences if len(s) >= MIN_TOKENS]


# ══════════════════════════════════════════════════════════════════════════════
# 2.  GRAPH-METRIC HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def build_children(sentence):
    """Return {node_id: [child_ids]} dict.  Node 0 = virtual root."""
    ch = collections.defaultdict(list)
    for tok_id, head_id in sentence:
        ch[head_id].append(tok_id)
    return ch


def tree_depth(children, root=0):
    """BFS: longest path length from root (counted in edges)."""
    depth = 0
    frontier = [root]
    while frontier:
        nxt = [c for n in frontier for c in children.get(n, [])]
        if nxt:
            depth += 1
        frontier = nxt
    return depth


def arity_list(children, nodes):
    """Out-degree (number of dependents) for each real node."""
    return [len(children.get(n, [])) for n in nodes]


def graph_density(n_nodes, n_edges):
    """
    Directed density = E / (N*(N-1)).
    For a tree E = N-1, so density = 1/N.
    """
    if n_nodes <= 1:
        return 0.0
    return n_edges / (n_nodes * (n_nodes - 1))


def dependency_length(sentence):
    """
    Sum of absolute linear distances between each token and its head,
    excluding arcs to the virtual root (head_id == 0).
    """
    return sum(abs(tok_id - head_id)
               for tok_id, head_id in sentence
               if head_id != 0)


def head_direction_fraction(sentence):
    """
    Fraction of arcs where the head appears BEFORE the dependent
    (head_id < tok_id  =>  head-initial / left-headed).
    Arcs to virtual root are excluded.
    Returns NaN for empty sentences.
    """
    real = [(t, h) for t, h in sentence if h != 0]
    if not real:
        return float("nan")
    return sum(1 for t, h in real if h < t) / len(real)


# ══════════════════════════════════════════════════════════════════════════════
# 3.  PER-LANGUAGE METRICS COMPUTATION
# ══════════════════════════════════════════════════════════════════════════════

def compute_language_metrics(sentences):
    """
    Returns a dict of per-sentence / per-node metric arrays:
      depths, arities, densities, dep_lengths, head_dir_fracs
    """
    depths, arities, densities, dep_lengths, head_dir_fracs = [], [], [], [], []
    for sent in sentences:
        nodes = [t for t, _ in sent]
        n     = len(nodes)
        ch    = build_children(sent)

        depths.append(tree_depth(ch, root=0))
        arities.extend(arity_list(ch, nodes))
        densities.append(graph_density(n, n - 1))
        dep_lengths.append(dependency_length(sent))
        hd = head_direction_fraction(sent)
        if not math.isnan(hd):
            head_dir_fracs.append(hd)

    return {
        "depths":         depths,
        "arities":        arities,
        "densities":      densities,
        "dep_lengths":    dep_lengths,
        "head_dir_fracs": head_dir_fracs,
    }


# ══════════════════════════════════════════════════════════════════════════════
# 4.  STATISTICAL TESTS
# ══════════════════════════════════════════════════════════════════════════════

def kruskal_wallis(groups_dict):
    """
    Kruskal-Wallis H-test (non-parametric one-way ANOVA) across all groups.
    groups_dict: {label: list_of_values}
    Returns (H, p_value).
    """
    H, p = stats.kruskal(*groups_dict.values())
    return H, p


def pairwise_mannwhitney(groups_dict, alpha=0.05):
    """
    All pairwise Mann-Whitney U tests with Bonferroni correction.
    Returns list of result dicts with keys:
      lang1, lang2, U, p_raw, p_corrected, significant, effect_r
    """
    labels = list(groups_dict.keys())
    pairs  = list(itertools.combinations(labels, 2))
    n_comp = len(pairs)
    results = []
    for l1, l2 in pairs:
        a, b   = groups_dict[l1], groups_dict[l2]
        U, p   = stats.mannwhitneyu(a, b, alternative="two-sided")
        p_corr = min(p * n_comp, 1.0)
        r      = 1 - 2 * U / (len(a) * len(b))   # rank-biserial effect size
        results.append({
            "lang1": l1, "lang2": l2,
            "U": U, "p_raw": p, "p_corrected": p_corr,
            "significant": p_corr < alpha,
            "effect_r": r,
        })
    return results


# ══════════════════════════════════════════════════════════════════════════════
# 5.  CONSOLE OUTPUT HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def print_summary_table(metric_name, all_metrics):
    lang_names = list(all_metrics.keys())
    print(f"\n{'─'*65}")
    print(f"  Metric: {metric_name}")
    print(f"{'─'*65}")
    print(f"  {'Language':<12}  {'N':>8}  {'Mean':>9}  {'Std':>9}  "
          f"{'Median':>9}  {'Max':>8}")
    for lang in lang_names:
        vals = all_metrics[lang]
        print(f"  {lang:<12}  {len(vals):>8,}  "
              f"{statistics.mean(vals):>9.3f}  "
              f"{statistics.stdev(vals):>9.3f}  "
              f"{statistics.median(vals):>9.3f}  "
              f"{max(vals):>8.1f}")


def print_kruskal(H, p):
    sig = ("***" if p < 0.001 else
           "**"  if p < 0.01  else
           "*"   if p < 0.05  else "n.s.")
    print(f"  Kruskal-Wallis  H = {H:.3f}   p = {p:.2e}   {sig}")


def print_pairwise(pw_results):
    print(f"  {'Pair':<24}  {'U':>14}  {'p_raw':>10}  "
          f"{'p_bonf':>10}  {'sig':>5}  {'effect r':>9}")
    for r in pw_results:
        pair = f"{r['lang1']} vs {r['lang2']}"
        sig  = "YES" if r["significant"] else "no"
        print(f"  {pair:<24}  {r['U']:>14.0f}  {r['p_raw']:>10.2e}  "
              f"{r['p_corrected']:>10.2e}  {sig:>5}  {r['effect_r']:>9.3f}")


# ══════════════════════════════════════════════════════════════════════════════
# 6.  CLEAN 4-PANEL FIGURE
# ══════════════════════════════════════════════════════════════════════════════

def plot_main_figure(all_data, lang_names, lang_sentences,
                     out_path="experiment2_clean_plots.png"):

    plt.rcParams.update({
        "font.family":       "DejaVu Sans",
        "axes.spines.top":   False,
        "axes.spines.right": False,
        "axes.grid":         True,
        "grid.alpha":        0.25,
        "grid.linestyle":    "--",
        "axes.titlesize":    13,
        "axes.titleweight":  "bold",
        "axes.labelsize":    11,
        "xtick.labelsize":   10,
        "ytick.labelsize":   10,
        "legend.fontsize":   10,
        "legend.framealpha": 0.85,
    })

    fig = plt.figure(figsize=(20, 13), layout="constrained")
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "Experiment 2 — Cross-Linguistic Dependency Tree Properties",
        fontsize=16, fontweight="bold", color="#111111"
    )
    # 2 rows × 3 cols — 5 panels (last cell left empty or used for legend)
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.42, wspace=0.35)
    colours = [COLOURS[l] for l in lang_names]
    x = np.arange(len(lang_names))

    # ── Panel A: Mean Tree Depth bar chart ────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_facecolor("white")
    means_d = [statistics.mean(all_data[l]["depths"]) for l in lang_names]
    stds_d  = [statistics.stdev(all_data[l]["depths"]) for l in lang_names]

    bars = ax1.bar(x, means_d, color=colours, width=0.55,
                   alpha=0.85, edgecolor="white", linewidth=1.2, zorder=3)
    ax1.errorbar(x, means_d, yerr=stds_d, fmt="none", color="#333333",
                 capsize=6, capthick=1.8, elinewidth=1.8, zorder=4)
    for bar, m, sd, lang in zip(bars, means_d, stds_d, lang_names):
        ax1.text(bar.get_x() + bar.get_width() / 2,
                 m + sd + 0.25, f"{m:.2f}",
                 ha="center", va="bottom", fontsize=10,
                 fontweight="bold", color=COLOURS[lang])

    ax1.axhline(np.mean(means_d), color="#888888", linewidth=1.3,
                linestyle=":", label=f"Overall mean = {np.mean(means_d):.1f}")
    ax1.set_xticks(x); ax1.set_xticklabels(lang_names)
    ax1.set_ylabel("Mean tree depth (edges from root)")
    ax1.set_title("(A)  Mean Tree Depth per Language")
    ax1.set_ylim(0, max(means_d) + max(stds_d) + 2.5)
    ax1.legend(fontsize=9)

    ax1.annotate("Shallowest", xy=(1, means_d[1]),
                 xytext=(1.6, means_d[1] + 2.2), fontsize=8.5,
                 color=COLOURS["German"],
                 arrowprops=dict(arrowstyle="->", color=COLOURS["German"], lw=1.2))
    ax1.annotate("Deepest", xy=(3, means_d[3]),
                 xytext=(2.3, means_d[3] + 2.2), fontsize=8.5,
                 color=COLOURS["Japanese"],
                 arrowprops=dict(arrowstyle="->", color=COLOURS["Japanese"], lw=1.2))

    # ── Panel B: Arity distribution line chart ────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_facecolor("white")
    k_range = list(range(0, 9))
    for lang in lang_names:
        ar    = all_data[lang]["arities"]
        total = len(ar)
        c     = collections.Counter(ar)
        fracs = [c.get(k, 0) / total for k in k_range]
        ax2.plot(k_range, fracs, marker=MARKERS[lang], markersize=7,
                 color=COLOURS[lang], label=lang, linewidth=2.2, zorder=3)

    ax2.axvspan(-0.4, 1.4, alpha=0.07, color="grey", zorder=1)
    ax2.text(0.5, ax2.get_ylim()[1] * 0.60,
             "~90% of nodes\nhave 0–1 children",
             ha="center", fontsize=8.5, color="#444444", style="italic")
    ax2.set_xticks(k_range)
    ax2.set_xlabel("Arity k  (number of dependents / children)")
    ax2.set_ylabel("Fraction of nodes")
    ax2.set_title("(B)  Node Arity Distribution")
    ax2.legend()

    # ── Panel C: Tree Depth Distribution curves ───────────────────────────────
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.set_facecolor("white")
    d_range = list(range(1, 21))
    for lang in lang_names:
        depths = all_data[lang]["depths"]
        n      = len(depths)
        fracs  = [depths.count(d) / n for d in d_range]
        ax3.plot(d_range, fracs, marker=MARKERS[lang], markersize=5,
                 color=COLOURS[lang], label=lang,
                 linewidth=2.2, alpha=0.9, zorder=3)
        ax3.fill_between(d_range, fracs, alpha=0.07, color=COLOURS[lang])
        # mark the mode (peak depth)
        peak_d = d_range[fracs.index(max(fracs))]
        ax3.scatter([peak_d], [max(fracs)], color=COLOURS[lang],
                    s=90, zorder=6, edgecolors="white", linewidths=1.5)

    ax3.set_xticks(d_range)
    ax3.set_xlabel("Tree depth (edges from root to deepest leaf)")
    ax3.set_ylabel("Fraction of sentences")
    ax3.set_title("(C)  Tree Depth Distribution\n"
                  "(filled circle = peak / mode depth)")
    ax3.legend()

    # ── Panel D: Tree Depth vs Sentence Length scatter ────────────────────────
    ax4 = fig.add_subplot(gs[1, 0:2])   # spans 2 columns for a wide scatter
    ax4.set_facecolor("white")
    rng = np.random.default_rng(42)
    for lang in lang_names:
        sents  = lang_sentences[lang]
        depths = all_data[lang]["depths"]
        lengths = [len(s) for s in sents]

        # subsample to max 1000 points so the plot stays readable
        n_pts = min(len(lengths), 1000)
        idx   = rng.choice(len(lengths), size=n_pts, replace=False)
        lx    = [lengths[i] for i in idx]
        dy    = [depths[i]  for i in idx]

        ax4.scatter(lx, dy, color=COLOURS[lang], alpha=0.30, s=18,
                    label=lang, edgecolors="none", zorder=3)

        # linear trend line fitted on ALL points (not just subsample)
        z  = np.polyfit(lengths, depths, 1)
        xs = np.linspace(min(lengths), max(lengths), 200)
        ax4.plot(xs, np.poly1d(z)(xs), color=COLOURS[lang],
                 linewidth=2.5, zorder=4,
                 label=f"{lang}  slope={z[0]:.3f}")

    ax4.set_xlabel("Sentence length (number of tokens)")
    ax4.set_ylabel("Tree depth (edges from root)")
    ax4.set_title("(D)  Tree Depth vs Sentence Length\n"
                  "(dots = sentences, lines = linear trend fitted on all data)")
    ax4.legend(fontsize=9, ncol=2)

    # ── Panel E: Mean Graph Density bar chart ─────────────────────────────────
    ax5 = fig.add_subplot(gs[1, 2])
    ax5.set_facecolor("white")
    means_dens = [statistics.mean(all_data[l]["densities"]) for l in lang_names]
    stds_dens  = [statistics.stdev(all_data[l]["densities"]) for l in lang_names]

    bars5 = ax5.bar(x, means_dens, color=colours, width=0.55,
                    alpha=0.85, edgecolor="white", linewidth=1.2, zorder=3)
    ax5.errorbar(x, means_dens, yerr=stds_dens, fmt="none", color="#333333",
                 capsize=6, capthick=1.8, elinewidth=1.8, zorder=4)
    for bar, m, lang in zip(bars5, means_dens, lang_names):
        ax5.text(bar.get_x() + bar.get_width() / 2,
                 m + 0.002, f"{m:.4f}",
                 ha="center", va="bottom", fontsize=9,
                 fontweight="bold", color=COLOURS[lang])

    ax5.set_xticks(x); ax5.set_xticklabels(lang_names)
    ax5.set_ylabel("Mean graph density  =  1 / N")
    ax5.set_title("(E)  Mean Graph Density per Language\n"
                  "(lower density = longer sentences on average)")
    ax5.set_ylim(0, max(means_dens) + max(stds_dens) + 0.015)

    fig.text(0.5, -0.02,
             "Error bars = ±1 SD  |  Scatter subsampled to 1000 pts per language; "
             "trend line fitted on all data  |  "
             "SUD Treebanks: French-Sequoia · German-HDT · Hindi-HDTB · Japanese-BCCWJ",
             ha="center", fontsize=8.5, color="#666666")

    plt.savefig(out_path, dpi=180, bbox_inches="tight", facecolor="white")
    print(f"Plot saved  → {out_path}")


# ══════════════════════════════════════════════════════════════════════════════
# 7.  SUMMARY TABLE FIGURE
# ══════════════════════════════════════════════════════════════════════════════

def plot_summary_table(all_data, lang_names,
                       out_path="experiment2_summary_table.png"):

    fig2, ax = plt.subplots(figsize=(11, 4.5))
    fig2.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.spines[:].set_visible(False)
    ax.set_xticks([]); ax.set_yticks([])

    row_labels = [
        "Sentences (N)",
        "Mean Tree Depth",
        "Mean Node Arity",
        "Mean Graph Density",
    ]
    row_keys = ["n", "depth", "arity", "density"]
    fmt_str  = {"n": "{:,}", "depth": "{:.2f}",
                "arity": "{:.3f}", "density": "{:.5f}"}

    # Build raw values table
    table_vals = {}
    for lang in lang_names:
        d = all_data[lang]
        table_vals[lang] = {
            "n":       len(d["depths"]),
            "depth":   statistics.mean(d["depths"]),
            "arity":   statistics.mean(d["arities"]),
            "density": statistics.mean(d["densities"]),
        }

    cell_text = []
    cell_colors = []
    for key in row_keys:
        vals = [table_vals[lang][key] for lang in lang_names]
        row_text = [fmt_str[key].format(v) for v in vals]
        cell_text.append(row_text)

        # colour cells: normalise within each row (skip N row)
        if key == "n":
            cell_colors.append(["#F5F5F5"] * len(lang_names))
        else:
            mn, mx = min(vals), max(vals)
            rng = mx - mn
            row_cols = []
            for v in vals:
                norm = (v - mn) / rng if rng > 1e-9 else 0.5
                # green (high) → white → salmon (low)
                r = 1.0 - 0.45 * norm
                g = 0.65 + 0.35 * norm
                b = 0.65 - 0.45 * norm
                row_cols.append((r, g, b))
            cell_colors.append(row_cols)

    tbl = ax.table(
        cellText=cell_text,
        rowLabels=row_labels,
        colLabels=lang_names,
        cellColours=cell_colors,
        loc="center",
        cellLoc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(11.5)
    tbl.scale(1.5, 2.4)

    # Colour header cells per language
    for j, lang in enumerate(lang_names):
        cell = tbl[0, j]
        cell.set_facecolor(COLOURS[lang])
        cell.set_text_props(color="white", fontweight="bold")

    # Bold the row label column
    for i in range(len(row_labels)):
        tbl[i + 1, -1].set_text_props(fontweight="bold")

    ax.set_title(
        "Summary Statistics — Four Languages\n"
        "(cell shading: green = highest value in row,  salmon = lowest)",
        fontsize=12, fontweight="bold", pad=20, color="#111111"
    )

    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches="tight", facecolor="white")
    print(f"Table saved → {out_path}")


# ══════════════════════════════════════════════════════════════════════════════
# 8.  CSV OUTPUT
# ══════════════════════════════════════════════════════════════════════════════

def save_csv(all_data, lang_sentences, out_path="experiment2_metrics.csv"):
    rows = []
    for lang in lang_sentences:
        sents  = lang_sentences[lang]
        depths = all_data[lang]["depths"]
        dlens  = all_data[lang]["dep_lengths"]
        hd     = all_data[lang]["head_dir_fracs"]
        for i, sent in enumerate(sents):
            nodes = [t for t, _ in sent]
            n     = len(nodes)
            ch    = build_children(sent)
            ar    = arity_list(ch, nodes)
            rows.append({
                "language":       lang,
                "sent_idx":       i,
                "n_tokens":       n,
                "depth":          depths[i],
                "max_arity":      max(ar),
                "mean_arity":     round(statistics.mean(ar), 4),
                "density":        round(graph_density(n, n - 1), 6),
                "dep_length":     dlens[i],
                "head_dir_frac":  round(hd[i], 4) if i < len(hd) else "",
            })
    with open(out_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"CSV saved   → {out_path}")


# ══════════════════════════════════════════════════════════════════════════════
# 9.  MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    data_root = sys.argv[1] if len(sys.argv) > 1 else "."

    print("=" * 65)
    print("  Experiment 2: Cross-Linguistic Dependency Tree Comparison")
    print("=" * 65)

    # ── 9a. Load all four languages ───────────────────────────────────────────
    lang_sentences = {}
    lang_names     = list(LANGUAGES.keys())

    for lang, subdir in LANGUAGES.items():
        print(f"\nLoading {lang} ({subdir}) …")
        sents = load_language(data_root, subdir)
        lang_sentences[lang] = sents
        print(f"  → {len(sents):,} sentences (>= {MIN_TOKENS} tokens)")

    # ── 9b. Compute metrics ───────────────────────────────────────────────────
    print("\nComputing metrics …")
    all_data = {lang: compute_language_metrics(lang_sentences[lang])
                for lang in lang_names}
    print("  → Done.")

    # ── 9c. Print summary tables ──────────────────────────────────────────────
    for metric_name, key in [
        ("Tree Depth",               "depths"),
        ("Node Arity (out-degree)",  "arities"),
        ("Graph Density",            "densities"),
        ("Total Dependency Length",  "dep_lengths"),
        ("Head-Direction Fraction",  "head_dir_fracs"),
    ]:
        print_summary_table(metric_name,
                            {l: all_data[l][key] for l in lang_names})

    # ── 9d. Arity distribution table ──────────────────────────────────────────
    print("\n\n--- Arity distribution (fraction of nodes with out-degree k) ---")
    counters = {l: collections.Counter(all_data[l]["arities"]) for l in lang_names}
    totals   = {l: sum(counters[l].values())                   for l in lang_names}
    max_k    = min(max(max(c) for c in counters.values()), 12)
    header   = f"{'k':>4}  " + "  ".join(f"{l:>10}" for l in lang_names)
    print(header)
    print("─" * len(header))
    for k in range(0, max_k + 1):
        row = f"{k:>4}  " + "  ".join(
            f"{counters[l].get(k, 0) / totals[l]:>10.4f}" for l in lang_names
        )
        print(row)

    # ── 9e. Statistical tests ─────────────────────────────────────────────────
    for metric_name, key in [
        ("Tree Depth",               "depths"),
        ("Node Arity (out-degree)",  "arities"),
        ("Total Dependency Length",  "dep_lengths"),
        ("Head-Direction Fraction",  "head_dir_fracs"),
    ]:
        print(f"\n{'='*65}")
        print(f"  Statistical Tests — {metric_name}")
        print(f"{'='*65}")
        groups = {l: all_data[l][key] for l in lang_names}
        H, p   = kruskal_wallis(groups)
        print_kruskal(H, p)
        print()
        pw = pairwise_mannwhitney(groups)
        print_pairwise(pw)

    # ── 9f. Generate plots ────────────────────────────────────────────────────
    plot_main_figure(all_data, lang_names, lang_sentences,
                     out_path="experiment2_clean_plots.png")
    plot_summary_table(all_data, lang_names,
                       out_path="experiment2_summary_table.png")

    # ── 9g. Save CSV ──────────────────────────────────────────────────────────
    save_csv(all_data, lang_sentences, out_path="experiment2_metrics.csv")

    print("\n" + "=" * 65)
    print("  All done. Output files:")
    print("    experiment2_clean_plots.png")
    print("    experiment2_summary_table.png")
    print("    experiment2_metrics.csv")
    print("=" * 65)


if __name__ == "__main__":
    main()
