# Name:         Mauricio Gonzalez
# Class:        CS 7050 Data Warehouse and Mining
# Term:         Fall 2026
# Instructor:   Ferosh Jacob
# Assignment:   Final Project - the clustering functions
#
# How I wrote the clustering:
# - I wrote every step out by hand with NumPy, which includes the z-score normalization, basic K-means, bisecting K-means, WSS and BSS.
# - FP_DM_3_1_clustering.py imports these functions and runs them on the warehouse.
# - I didn't use scikit-learn for the clustering itself.


# 1. IMPORT LIBRARIES
# NumPy holds the data as arrays and does the arithmetic, and pandas gives the tables back with labels.

import numpy as np # NumPy for the arrays and the arithmetic
import pandas as pd # pandas for the split log and the k table

MAX_ITERATIONS = 100 # A limit on the rounds of assigning and updating
RANDOM_SEED = 42 # The project's seed and the only one in the analysis, since every random draw goes through make_rng()


# 2. NORMALIZATION
# K-means works with squared distances, so a column with a bigger range has more say in the clusters unless it's normalized. I used the z-score for it.

# The mean of each column, which is the sum divided by the number of rows
def column_mean(values):
    return values.sum(axis=0) / len(values)

# The standard deviation of each column, dividing by n
def column_std(values, mean):
    return np.sqrt(((values - mean) ** 2).sum(axis=0) / len(values))

# The z-score, v' = (v - mean) / std, for one number or a whole column
def z_score(value, mean, std):
    return (value - mean) / std

# Z-score every column, and return the new copy with the mean and standard deviation of each one
def z_score_normalize(values):
    values = np.asarray(values, dtype=float)
    mean = column_mean(values)
    std = column_std(values, mean)
    safe_std = np.where(std == 0, 1, std) # A column with the same value everywhere has a std of 0, so it's divided by 1 and becomes all zeros
    return z_score(values, mean, safe_std), mean, std


# 3. BASIC K-MEANS
# Basic K-means has three steps. It picks k starting means at random, puts each point with its closest mean and moves each mean to the average of its points, and repeats this until the means stop changing. Every point is assigned first, and then all the means move at once. Since the starting means can be bad ones, each k is run several times and the run with the lowest SSE is kept.
# To guarantee that two runs from scratch give the same clusters on any computer, nothing here depends on the order the rows arrive in:
# - The points are sorted by their values before anything else, and the labels are put back in their original order at the end.
# - The starting means are drawn from the distinct points, so two identical reviews can't both be picked.
# - Distances, SSEs and spreads are rounded to TIE_DECIMALS before they're compared, so a tie that only differs in the last bit of a float always goes to the lower index.
# - Every random draw comes from make_rng(), which starts from RANDOM_SEED, the only seed in the analysis.

TIE_DECIMALS = 9 # Two numbers that are equal to 9 decimals count as a tie

# The one random number generator, which always starts from the project's seed
def make_rng(seed=RANDOM_SEED):
    return np.random.RandomState(seed)

# Find the order that sorts the points by their values, starting with the first column, no matter what order they arrived in
def canonical_order(points):
    return np.lexsort(np.round(points, TIE_DECIMALS).T[::-1])

# The squared Euclidean distance from every point to every centroid, with one row per point
def squared_distances(points, centroids):
    return ((points[:, np.newaxis, :] - centroids[np.newaxis, :, :]) ** 2).sum(axis=2)

# Put each point in the cluster of its closest centroid, where a tie goes to the lower-numbered centroid
def assign_clusters(points, centroids):
    return np.round(squared_distances(points, centroids), TIE_DECIMALS).argmin(axis=1)

# Move each centroid to the mean of its points, and restart an empty cluster at the point farthest from every centroid
def update_centroids(points, labels, centroids):
    new_centroids = np.empty_like(centroids)
    for cluster in range(len(centroids)):
        members = points[labels == cluster]
        if len(members) > 0:
            new_centroids[cluster] = column_mean(members)
        else:
            farthest = np.round(squared_distances(points, centroids).min(axis=1), TIE_DECIMALS).argmax() # The first of the points that fit the worst
            new_centroids[cluster] = points[farthest]
    return new_centroids

# The SSE, which adds up the squared distance from each point to the centroid of its own cluster
def compute_sse(points, labels, centroids):
    order = canonical_order(points) # This gives the same sum no matter what order the rows are in
    return float(((points[order] - centroids[labels[order]]) ** 2).sum())

# The sum of squared distance from each point to the mean of its own cluster, which is the spread that bisecting K-means measures before each split
def cluster_sse(points):
    points = points[canonical_order(points)] # This gives the same sum no matter what order the points are in
    return float(((points - column_mean(points)) ** 2).sum())

# Run basic K-means from the given starting centroids, stopping once no point changes cluster
def kmeans_from(points, centroids):
    labels = assign_clusters(points, centroids)
    for _ in range(MAX_ITERATIONS):
        centroids = update_centroids(points, labels, centroids)
        new_labels = assign_clusters(points, centroids)
        if np.array_equal(new_labels, labels): # Nothing moved, so the means have stopped changing
            break
        labels = new_labels
    return labels, centroids

# Run basic K-means from n_restarts random starts, keeping the run with the lowest SSE, or the first one on a tie
def kmeans(points, k, rng, n_restarts):
    points = np.asarray(points, dtype=float)
    order = canonical_order(points)
    ordered = points[order]
    distinct = np.unique(np.round(ordered, TIE_DECIMALS), axis=0) # The distinct points in order, to draw the starting means from
    if len(distinct) < k:
        raise ValueError(f"only {len(distinct)} distinct points for k = {k}")
    best = None
    for _ in range(n_restarts):
        start = distinct[np.sort(rng.choice(len(distinct), size=k, replace=False))] # k different points in a fixed order
        labels, centroids = kmeans_from(ordered, start.copy())
        sse = compute_sse(ordered, labels, centroids)
        if best is None or round(sse, TIE_DECIMALS - 3) < round(best["sse"], TIE_DECIMALS - 3):
            best = {"k": k, "labels": labels, "centroids": centroids, "sse": sse}
    labels = np.empty_like(best["labels"])
    labels[order] = best["labels"] # Back in the original order of the rows
    best["labels"] = labels
    return best


# 4. BISECTING K-MEANS
# Bisecting K-means has six steps. It sets k, starts with all the data as one cluster, splits a cluster in two with K-means at k = 2, measures the sum of squared distance inside each cluster, splits the one with the largest next, and repeats this until there are k leaf clusters. Every split is tried n_trials times and the one with the lowest SSE is kept, because a split can't be undone later. Each split adds one cluster, so a single run up to max_k gives every k from 1 to max_k on the way.
# The nodes of the tree are named by their path and not by the order they were made. The root is "all", and the two halves of a node are its name plus ".1" and ".2", where ".1" is the half with the higher mean of rank_key, which is the overall rating for the coffee reviews. A tie in spread goes to the cluster listed first, and a tie in rank_key goes to the bigger half.

# Put two halves in order, with the higher mean of rank_key first, then the bigger one, and then by centroid
def _half_order(points, halves, rank_key):
    def key(members):
        score = 0.0 if rank_key is None else round(float(np.mean(rank_key[members])), TIE_DECIMALS)
        return (-score, -len(members), tuple(np.round(column_mean(points[members]), TIE_DECIMALS)))
    return sorted(halves, key=key)

# Run bisecting K-means, keeping a copy of the clusters at every k and a log of every split
def bisecting_kmeans(points, max_k, rng, n_trials, rank_key=None):
    points = np.asarray(points, dtype=float)
    rank_key = None if rank_key is None else np.asarray(rank_key, dtype=float)
    clusters = [np.arange(len(points))] # All the data as a single cluster
    names = ["all"]
    snapshots = {1: [(clusters[0], "all")]}
    split_log = [] # Initialize empty list for one row per split
    while len(clusters) < max_k:
        sses = [round(cluster_sse(points[members]), TIE_DECIMALS - 3) for members in clusters] # The sum of squared distance in each cluster
        worst = int(np.argmax(sses)) # The cluster with the largest one is split next, or the first one on a tie
        members, name = clusters[worst], names[worst]
        split = kmeans(points[members], 2, rng, n_trials) # Split it in two with K-means at k = 2
        halves = _half_order(points, [members[split["labels"] == 0], members[split["labels"] == 1]], rank_key)
        new_names = [f"{name}.1" if name != "all" else "1", f"{name}.2" if name != "all" else "2"]
        clusters[worst:worst + 1] = halves # The two halves take the place of the cluster they came from
        names[worst:worst + 1] = new_names
        split_log.append({
            "split": len(split_log) + 1,
            "node split": name,
            "its size": len(members),
            "its sum of square distance": sses[worst],
            "into": f"{new_names[0]} ({len(halves[0])}) + {new_names[1]} ({len(halves[1])})",
            "clusters now": len(clusters),
        })
        snapshots[len(clusters)] = list(zip(clusters, names))
    return snapshots, pd.DataFrame(split_log)

# Turn one saved copy into labels, centroids, SSE and the tree node of each cluster
def clustering_from_snapshot(points, snapshot):
    points = np.asarray(points, dtype=float)
    labels = np.empty(len(points), dtype=int)
    for cluster, (members, _) in enumerate(snapshot):
        labels[members] = cluster
    centroids = np.array([column_mean(points[members][canonical_order(points[members])]) for members, _ in snapshot])
    return {"k": len(snapshot), "labels": labels, "centroids": centroids,
            "sse": compute_sse(points, labels, centroids), "names": [name for _, name in snapshot],
            "nodes": [name for _, name in snapshot]}

# Number the clusters 1 to k by their mean of rank_key from highest to lowest, then by the bigger cluster, and then by centroid. The clusters of the result are renumbered to match, so cluster 0 is "1".
def rank_clusters(result, rank_key):
    rank_key = np.asarray(rank_key, dtype=float)
    labels = result["labels"]
    def key(c):
        members = labels == c
        return (-round(float(rank_key[members].mean()), TIE_DECIMALS), -int(members.sum()),
                tuple(np.round(result["centroids"][c], TIE_DECIMALS)))
    order = sorted(range(result["k"]), key=key)
    new_position = np.empty(len(order), dtype=int)
    new_position[order] = np.arange(len(order))
    ranked = dict(result)
    ranked["labels"] = new_position[labels]
    ranked["centroids"] = result["centroids"][order]
    ranked["names"] = [str(i + 1) for i in range(len(order))]
    nodes = result.get("nodes") or result.get("names") or ["-"] * result["k"]
    ranked["nodes"] = [nodes[i] for i in order]
    return ranked


# 5. COHESION AND SEPARATION
# Cohesion is the within-cluster sum of squares (WSS), and separation is the between-cluster sum of squares (BSS). WSS + BSS is the same total for any clustering, so each new cluster moves a share of that total from WSS into BSS.
# WSS = Σ_i Σ_(x in C_i) (x − m_i)²
# BSS = Σ_i |C_i| (m − m_i)²

# The WSS, which is the same number as the SSE
def compute_wss(points, labels, centroids):
    return compute_sse(np.asarray(points, dtype=float), labels, centroids)

# The BSS, which adds up the size of each cluster times the squared distance from its centroid to the overall mean
def compute_bss(points, labels, centroids):
    points = np.asarray(points, dtype=float)
    overall = column_mean(points[canonical_order(points)])
    sizes = np.bincount(labels, minlength=len(centroids)) # How many points are in each cluster
    return float((sizes * ((centroids - overall) ** 2).sum(axis=1)).sum())

# The total square error of the data around its overall mean, which is WSS + BSS at every k
def total_square_error(points):
    points = np.asarray(points, dtype=float)
    points = points[canonical_order(points)]
    return float(((points - column_mean(points)) ** 2).sum())


# 6. CHOOSING K FROM WSS AND BSS
# The easy way to lower the SSE is to raise k, and the lowest WSS would always pick the biggest k, so it can't be the rule. Since WSS + BSS is the same total at every k, each new cluster moves a share of that total from WSS into BSS. I keep adding clusters while that share is worth it, and stop at the first k where the next cluster would move less than MIN_GAIN of the total. A good clustering with a smaller k can beat a poor one with a bigger k, which is why the smaller k is kept once the gain gets small.

MIN_GAIN = 0.05 # The next cluster has to move at least 5% of the total from WSS into BSS

# Build a table with one row per k, giving WSS, BSS, their total, BSS as a share of the total, and how much that share went up from k - 1
def compare_k_table(points, results):
    total = total_square_error(points)
    rows = [] # Initialize empty list for one row per k
    previous_share = None
    for k in sorted(results):
        wss = results[k]["sse"]
        bss = compute_bss(points, results[k]["labels"], results[k]["centroids"])
        share = bss / total if total else 0.0
        rows.append({
            "k": k,
            "WSS": wss,
            "BSS": bss,
            "WSS + BSS": wss + bss,
            "BSS / total": share,
            "gain from k - 1": np.nan if previous_share is None else share - previous_share,
            "cluster sizes": ", ".join(str(n) for n in sorted(np.bincount(results[k]["labels"]), reverse=True)),
        })
        previous_share = share
    return pd.DataFrame(rows).set_index("k")

# Find the smallest k whose next cluster would move less than min_gain of the total, or the biggest k tried if every step clears it
def choose_k(table, min_gain=MIN_GAIN):
    ks = list(table.index)
    for i, k in enumerate(ks[:-1]):
        if k < 2:
            continue
        if table.loc[ks[i + 1], "gain from k - 1"] < min_gain:
            return int(k)
    return int(ks[-1])
