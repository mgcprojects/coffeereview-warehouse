# Name:         Mauricio Gonzalez
# Class:        CS 7050 Data Warehouse and Mining
# Term:         Fall 2026
# Instructor:   Ferosh Jacob
# Assignment:   Final Project - basic and bisecting K-means on the coffee reviews
#
# How I clustered the reviews:
# - The features come from analysis.v_review, which is the star schema flattened into one view.
# - The main run uses the five component scores, the log of the price per 100 g and both Agtron readings. I made a second run on the five scores only, to check whether flavor alone follows roast level without Agtron, the roast color, deciding it.
# - To prepare the data, the rows missing a feature are left out, the price goes through a log, the outliers more than 3 standard deviations out on log price or either Agtron reading are left out, and every feature is z-scored.
# - I ran both basic K-means and bisecting K-means for every k from 1 to 10, and k is chosen from WSS and BSS.
# - The chosen clusters are saved to analysis.review_cluster, so that analysis/sql/FP_DM_3_1_cluster_olap.sql can drill down through them.


# 1. IMPORT LIBRARIES AND SETTINGS

import sys # sys to find the analysis folder's own modules
from pathlib import Path # Path to build the file locations

import matplotlib
matplotlib.use("Agg") # Draws the figures straight to files
import matplotlib.pyplot as plt # matplotlib for the figures
from matplotlib.colors import LinearSegmentedColormap # A diverging color scale for the centroid chart
import numpy as np # NumPy for the arithmetic
import pandas as pd # pandas for the tables

sys.path.insert(0, str(Path(__file__).resolve().parent))
import clustering as cl # The hand-written K-means, bisecting K-means, WSS and BSS
from analysis_common import RESULTS, COLORS, GREY, INK, MIN_PT, FIGURE_SIZE, connect, read_sql, save_table, style_axes, save_figure

OUT = RESULTS / "clustering"
K_VALUES = list(range(1, 11)) # k = 1 is the whole data as one cluster, which is the starting point for WSS and BSS
N_RESTARTS = 10 # How many times basic K-means runs for each k, keeping the lowest SSE
N_TRIALS = 10 # How many times K-means runs for each bisecting split, keeping the lowest SSE
GAIN_KS = [4, 5, 6, 7] # The gains reported beside the chosen k, to show how close the choice is
OUTLIER_Z = 3.0 # A review further than this many standard deviations from the mean on a tested feature is an outlier
OUTLIER_FEATURES = ["log_price_per_100g", "agtron_bean", "agtron_ground"] # Only the measured values are tested, and not the five scores on a 10-point scale

SCORES = ["aroma", "acidity_structure", "body", "flavor", "aftertaste"]
FEATURE_SETS = {
    "scores_roast_price": SCORES + ["log_price_per_100g", "agtron_bean", "agtron_ground"], # The main run
    "scores_only": SCORES, # The check run
}
LABELS = {"aroma": "aroma", "acidity_structure": "acidity", "body": "body", "flavor": "flavor", "aftertaste": "aftertaste",
          "log_price_per_100g": "price", "agtron_bean": "Agtron bean", "agtron_ground": "Agtron ground"}


# 2. READ THE FEATURES FROM THE WAREHOUSE
# This reads one row per review with every possible feature, plus the dimensions that describe the clusters afterwards. The rows come back in url order by byte value (the C collation), so the order is the same on any machine.

reviews = read_sql("""
    SELECT url, rating, aroma, acidity_structure, body, flavor, aftertaste,
           price_per_100g, agtron_bean, agtron_ground,
           roast_level, roast_order, origin_continent, origin_country, roaster_country, roaster_state, year
    FROM analysis.v_review
    ORDER BY url
""")
reviews = reviews.sort_values("url", kind="stable").reset_index(drop=True) # The view already sorts the urls by byte value, and sorting them again in Python keeps the order independent of the database
numeric = ["rating"] + SCORES + ["price_per_100g", "agtron_bean", "agtron_ground"]
reviews[numeric] = reviews[numeric].astype(float)
reviews["log_price_per_100g"] = np.log(reviews["price_per_100g"]) # The price goes through a log because it has a long right tail

print(f"{len(reviews):,} reviews read from analysis.v_review")


# 3. PREPARE THE DATA
# Missing values can be handled by leaving out the rows or leaving out the attribute. Since acidity is empty on every review before 2017, filling it in would mean making up two thirds of a column, so I left out the rows instead. The price has a long right tail, so it goes through a log first. I then left out outliers more than three standard deviations out on log price or either Agtron reading, and the z-scores are worked out again after they're gone. However, I deliberately skipped outlier filtering for the five component scores, because those ratings sit on a fixed 10-point scale where a 10 represents a legitimate top grade rather than a measurement error. A 10 in flavor only crosses three standard deviations because the scores are bunched so tightly around 9 (all 93 of them sat at z = 3.06 when they were tested). Price and Agtron are measured on open scales, where a value far from the rest can be an entry or unit error.

def prepare(features):
    steps = [("reviews in the warehouse", len(reviews))]
    complete = reviews.dropna(subset=features).reset_index(drop=True)
    steps.append(("with every feature present", len(complete)))
    z, _, _ = cl.z_score_normalize(complete[features].to_numpy())
    tested = [features.index(f) for f in OUTLIER_FEATURES if f in features] # There are none for the run on the five scores only
    outlier = (np.abs(z[:, tested]) > OUTLIER_Z).any(axis=1) if tested else np.zeros(len(complete), dtype=bool)
    kept = complete[~outlier].reset_index(drop=True)
    removed = complete[outlier].reset_index(drop=True)
    steps.append((f"after leaving out outliers (more than {OUTLIER_Z:g} standard deviations out on log price or an Agtron reading)" if tested else "no outlier test (no price or Agtron feature)", len(kept)))
    X, mean, std = cl.z_score_normalize(kept[features].to_numpy())
    after_mean = cl.column_mean(X)
    assert np.allclose(after_mean, 0) and np.allclose(cl.column_std(X, after_mean), 1)
    return kept, removed, X, pd.DataFrame(steps, columns=["step", "rows"]), pd.DataFrame({"feature": features, "mean": mean, "std": std})


# 4. RUN BASIC AND BISECTING K-MEANS FOR EVERY K
# Basic K-means runs for each k from 10 random starts. Bisecting K-means runs once up to k = 10, and every smaller k comes from that same run. Each run starts again from the one seed (cl.make_rng), so each k gets the same draws no matter what ran before it. The clusters are numbered 1 to k by their mean rating from highest to lowest (cl.rank_clusters), so a number means the same thing on every run. Both tables check that WSS + BSS is the same total at every k.

def run_both(X, rating):
    basic = {k: cl.rank_clusters(cl.kmeans(X, k, cl.make_rng(), N_RESTARTS) | {"names": [], "nodes": ["-"] * k}, rating)
             for k in K_VALUES}
    snapshots, split_log = cl.bisecting_kmeans(X, max(K_VALUES), cl.make_rng(), N_TRIALS, rank_key=rating)
    bisecting = {k: cl.rank_clusters(cl.clustering_from_snapshot(X, snapshots[k]), rating) for k in K_VALUES}
    total = cl.total_square_error(X)
    tables = {}
    for method, results in (("basic", basic), ("bisecting", bisecting)):
        table = cl.compare_k_table(X, results)
        assert np.allclose(table["WSS + BSS"], total) # WSS + BSS is the same total at every k
        tables[method] = table
    return basic, bisecting, split_log, tables


# 5. DESCRIBE EACH CLUSTER
# Each cluster gets its size, its mean for every feature in the original units (with the price back in dollars), its most common roast level, and its mean rating, which isn't a feature. The plain-words line names every feature whose centroid is at least half a standard deviation above or below the overall mean.

def describe(kept, X, result, features):
    labels = result["labels"]
    rows = []
    for c, name in enumerate(result["names"]):
        members = kept[labels == c]
        centroid_z = result["centroids"][c]
        high = [LABELS[f] for f, z in zip(features, centroid_z) if z >= 0.5]
        low = [LABELS[f] for f, z in zip(features, centroid_z) if z <= -0.5]
        words = "; ".join(p for p in (("high " + ", ".join(high)) if high else "", ("low " + ", ".join(low)) if low else "") if p) or "close to the average on every feature"
        roast = members.groupby(["roast_order", "roast_level"]).size().reset_index(name="n").sort_values(["n", "roast_order"], ascending=[False, True]).set_index("roast_level")["n"] # A tie goes to the lighter roast
        row = {"cluster": name, "tree node": result["nodes"][c], "reviews": len(members), "share %": round(100 * len(members) / len(kept), 1),
               "mean rating": members["rating"].mean()}
        for f in features:
            row[LABELS[f]] = members["price_per_100g"].median() if f == "log_price_per_100g" else members[f].mean()
        row["most common roast"] = f"{roast.index[0]} ({100 * roast.iloc[0] / len(members):.0f}%)"
        row["in plain words"] = words
        rows.append(row)
    table = pd.DataFrame(rows)
    if "price" in table.columns:
        table = table.rename(columns={"price": "median price $/100g"})
    return table

# The roast levels of each cluster, as the share of its reviews
def roast_crosstab(kept, result):
    table = pd.crosstab(pd.Series(result["labels"] + 1, name="cluster"), kept["roast_level"], normalize="index") * 100 # Cluster 1 is the highest-rated
    order = kept.drop_duplicates("roast_level").set_index("roast_level")["roast_order"].sort_values().index
    return table[[c for c in order if c in table.columns]].round(1).reset_index()


# 6. FIGURES
# Each figure is drawn at FIGURE_SIZE, with no text under 14 pt, and save_figure won't save one whose text is too small or overlaps.
# The k chart draws WSS for both methods and BSS for bisecting K-means against k, with their total as a dashed line, to show how each new cluster moves a share of that total from WSS into BSS. The centroid chart shows the centroid of every cluster in z-scores on a blue-gray-orange scale, with blue below the mean and orange above it, and the features go down the side so that every label is easy to read. The roast chart stacks the roast levels of each cluster, with the legend under the plot.

DIVERGING = LinearSegmentedColormap.from_list("blue_grey_orange", ["#2a78d6", "#f1f0ed", "#eb6834"])
ROAST_COLORS = {"(not stated)": GREY, "Light": COLORS[0], "Medium-Light": COLORS[1], "Medium": COLORS[2],
                "Medium-Dark": COLORS[3], "Dark": COLORS[4], "Very Dark": COLORS[6]} # Each roast level keeps the same color in every chart

def plot_k(tables, chosen_k, title, filename):
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    bis, bas = tables["bisecting"], tables["basic"]
    ax.plot(bis.index, bis["WSS"], marker="o", color=COLORS[0], linewidth=2.5, label="WSS, bisecting")
    ax.plot(bas.index, bas["WSS"], marker="s", color=COLORS[2], linewidth=2.5, label="WSS, basic")
    ax.plot(bis.index, bis["BSS"], marker="o", color=COLORS[1], linewidth=2.5, label="BSS, bisecting")
    ax.plot(bis.index, bis["WSS + BSS"], linestyle="--", color=GREY, linewidth=2, label="WSS + BSS")
    ax.plot(chosen_k, bis.loc[chosen_k, "WSS"], marker="o", markersize=18, markerfacecolor="none",
            markeredgecolor=INK, markeredgewidth=2.5)
    ax.annotate(f"chosen k = {chosen_k}", (chosen_k, bis.loc[chosen_k, "WSS"]), textcoords="offset points",
                xytext=(0, -34), ha="center", color=INK, fontsize=MIN_PT)
    ax.set(xlabel="k", ylabel="sum of squares (z-scores)", xticks=list(bis.index))
    ax.set_title(title, fontsize=16)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
    fig.legend(*ax.get_legend_handles_labels(), frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 0.0))
    style_axes(ax)
    return save_figure(fig, filename, rect=(0, 0.14, 1, 1))

def plot_centroids(result, features, kept, title, filename):
    data = result["centroids"].T # One row per feature and one column per cluster, starting with cluster 1
    sizes = [(result["labels"] == i).sum() for i in range(result["k"])]
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    image = ax.imshow(data, cmap=DIVERGING, vmin=-2, vmax=2, aspect="auto")
    ax.set_yticks(range(len(features)), [LABELS[f] for f in features])
    ax.set_xticks(range(result["k"]), [f"{result['names'][i]}\n({sizes[i]})" for i in range(result["k"])])
    ax.set_xlabel("cluster (reviews)")
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            ax.text(j, i, f"{data[i, j]:+.1f}", ha="center", va="center", fontsize=MIN_PT, color="#0b0b0b")
    ax.set_title(title, fontsize=16)
    bar = fig.colorbar(image, ax=ax, shrink=0.9)
    bar.set_label("SDs from the mean", fontsize=MIN_PT)
    bar.ax.tick_params(labelsize=MIN_PT, colors=INK)
    ax.tick_params(colors=INK, labelsize=MIN_PT, length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return save_figure(fig, filename)

def plot_roast(crosstab, title, filename):
    levels = [c for c in crosstab.columns if c != "cluster"]
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    left = np.zeros(len(crosstab))
    for i, level in enumerate(levels):
        ax.barh(crosstab["cluster"].map(lambda n: f"cluster {n}"), crosstab[level], left=left, color=ROAST_COLORS[level],
                edgecolor="white", linewidth=2, label=level, height=0.7)
        left += crosstab[level].to_numpy()
    ax.invert_yaxis() # Cluster 1, the highest-rated one, goes at the top
    ax.set(xlabel="share of the cluster's reviews (%)", xlim=(0, 100))
    ax.set_title(title, fontsize=16)
    rows = -(-len(levels) // 3) # Three legend entries in each row
    fig.legend(*ax.get_legend_handles_labels(), frameon=False, ncol=min(3, len(levels)), loc="lower center", bbox_to_anchor=(0.5, 0.0))
    style_axes(ax)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color="#e6e5e1", linewidth=0.8)
    return save_figure(fig, filename, rect=(0, 0.07 * rows, 1, 1))


# 7. RUN EVERYTHING AND SAVE IT
# For each set of features, this prepares the data, runs both methods, chooses k from the bisecting table, describes the bisecting clusters at that k, compares them with basic K-means at the same k, and saves every table and figure. The chosen clusters from both methods go to analysis.review_cluster.

def run(feature_set):
    features = FEATURE_SETS[feature_set]
    folder = OUT / feature_set
    kept, removed, X, steps, scaling = prepare(features)
    basic, bisecting, split_log, tables = run_both(X, kept["rating"].to_numpy())
    chosen_k = cl.choose_k(tables["bisecting"])
    basic_k = cl.choose_k(tables["basic"])
    chosen = bisecting[chosen_k]

    save_table(steps, folder, "01_rows_kept", f"Rows kept for {feature_set}",
               "Rows missing a feature are left out, then outliers past 3 standard deviations on log price or either Agtron reading. The five 1-10 scores aren't tested, since a recorded score on a bounded scale isn't noise.")
    save_table(scaling.round(4), folder, "02_z_score_scaling", "Mean and standard deviation used for each z-score",
               "Price is log(USD per 100 g).")
    for method in ("bisecting", "basic"):
        t = tables[method].reset_index()
        t["BSS / total"] = t["BSS / total"].map(lambda v: f"{100 * v:.1f}%")
        t["gain from k - 1"] = t["gain from k - 1"].map(lambda v: "" if pd.isna(v) else f"{100 * v:.1f}%") # One decimal, so that a 4.5% gain doesn't read as 5%
        save_table(t.round(4), folder, f"03_choose_k_{method}", f"Choosing k, {method} K-means, {feature_set}",
                   f"BSS / total is the share of the spread between clusters. A k is kept while the next cluster adds at least {cl.MIN_GAIN:.0%}. Chosen k: {cl.choose_k(tables[method])}.")
    save_table(split_log.round(1), folder, "04_bisecting_split_log", "Bisecting K-means split log")
    description = describe(kept, X, chosen, features)
    save_table(description.round(2), folder, "05_clusters_described", f"Bisecting K-means clusters at k = {chosen_k}, {feature_set}",
               "Feature means are in the original units; price is the median USD per 100 g. Mean rating isn't a feature.")
    crosstab = roast_crosstab(kept, chosen)
    save_table(crosstab, folder, "06_cluster_by_roast_level", "Each cluster's reviews by roast level (%)")
    agreement = pd.crosstab(pd.Series(chosen["labels"] + 1, name="bisecting"),
                            pd.Series(basic[chosen_k]["labels"] + 1, name="basic")).reset_index()
    agreement.columns = [str(c) if c == "bisecting" else f"basic {c}" for c in agreement.columns]
    save_table(agreement, folder, "07_bisecting_against_basic", f"Bisecting against basic K-means at k = {chosen_k}",
               f"WSS bisecting {chosen['sse']:,.1f}, basic {basic[chosen_k]['sse']:,.1f}.")
    save_table(removed[["url", "rating", "roast_level"] + [f for f in features if f != "log_price_per_100g"] +
                       (["price_per_100g"] if "log_price_per_100g" in features else [])].round(2),
               folder, "08_outliers_left_out", "Reviews left out as outliers")

    plot_k(tables, chosen_k, "Choosing k from WSS and BSS", f"clustering_{feature_set}_k.png")
    plot_centroids(chosen, features, kept, f"Cluster centroids, bisecting K-means, k = {chosen_k}", f"clustering_{feature_set}_centroids.png")
    plot_roast(crosstab, "Roast level inside each cluster", f"clustering_{feature_set}_roast.png")

    rows = []
    for method, result in (("bisecting", chosen), ("basic", basic[chosen_k])):
        rows += [(u, feature_set, method, chosen_k, int(label) + 1, result["nodes"][label]) for u, label in zip(kept["url"], result["labels"])]
    info = {"feature_set": feature_set, "rows": len(kept), "chosen_k": chosen_k, "basic_choice": basic_k,
            "wss_bisecting": chosen["sse"], "wss_basic": basic[chosen_k]["sse"],
            "bss_share": tables["bisecting"].loc[chosen_k, "BSS / total"]}
    gains = [{"feature_set": feature_set, "method": method, "chosen k": cl.choose_k(tables[method]),
              **{f"gain at k = {k}": f"{100 * float(tables[method].loc[k, 'gain from k - 1']):.1f}%" for k in GAIN_KS}}
             for method in ("bisecting", "basic")]
    return info, gains, rows

summary, gain_rows, cluster_rows = [], [], []
for feature_set in FEATURE_SETS:
    info, gains, rows = run(feature_set)
    summary.append(info)
    gain_rows += gains
    cluster_rows += rows
    print(f"{feature_set}: {info['rows']:,} reviews, chosen k = {info['chosen_k']} (basic K-means would choose {info['basic_choice']})")

save_table(pd.DataFrame(summary).round(4), OUT, "00_summary", "Clustering runs at a glance")
save_table(pd.DataFrame(gain_rows), OUT, "00_gains_k4_to_k7", "How close the choice of k is",
           f"Each gain is the share of the total sum of squares that one more cluster moves from WSS into BSS. The rule keeps a cluster while its gain is at least {cl.MIN_GAIN:.0%}, so a gain near 5% means the choice is close.")

with connect() as conn, conn.cursor() as cur:
    cur.execute("TRUNCATE analysis.review_cluster")
    with cur.copy("COPY analysis.review_cluster (url, feature_set, method, k, cluster_rank, tree_node) FROM STDIN") as copy:
        for row in cluster_rows:
            copy.write_row(row)
print(f"Loaded {len(cluster_rows):,} rows into analysis.review_cluster")
