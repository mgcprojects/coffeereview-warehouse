# Name:         Mauricio Gonzalez
# Class:        CS 7050 Data Warehouse and Mining
# Term:         Fall 2026
# Instructor:   Ferosh Jacob
# Assignment:   Final Project - run the Colombia sourcing queries and draw their figures
#
# How I run the Colombia analysis:
# - Every numbered query in analysis/sql/FP_DM_3_2_colombia.sql runs against coffee_dw, and its SQL and result are saved to results/analysis/colombia/.
# - There are two figures, one with the gap between Colombia and the other single origins year by year, and one with the score of each Colombian area against its price.


# 1. IMPORT LIBRARIES

import sys # sys to find the analysis folder's own modules
from pathlib import Path # Path to build the file locations

import matplotlib
matplotlib.use("Agg") # Draws the figures straight to files
import matplotlib.pyplot as plt # matplotlib for the figures

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analysis_common import RESULTS, SQL_DIR, COLORS, GREY, INK, MIN_PT, FIGURE_SIZE, FIGURE_WIDE, run_sql_file, style_axes, save_figure


# 2. RUN THE QUERIES

results = run_sql_file(SQL_DIR / "FP_DM_3_2_colombia.sql", RESULTS / "colombia")
print(f"Ran {len(results)} Colombia queries, saved to {RESULTS / 'colombia'}")


# 3. THE GAP YEAR BY YEAR
# Query 2 compares Colombia with the other single origins reviewed the same year. Each bar is the gap in points, drawn only for years with 10 or more Colombian reviews, so that a single review doesn't make a bar.

by_year = results[2]
by_year = by_year[by_year["colombia_reviews"] >= 10].astype({"gap": float})
fig, ax = plt.subplots(figsize=FIGURE_WIDE)
ax.bar(by_year["year"], by_year["gap"], color=[COLORS[0] if g >= 0 else COLORS[1] for g in by_year["gap"]], width=0.7)
ax.axhline(0, color=GREY, linewidth=1)
for _, row in by_year.iterrows():
    ax.annotate(f"{row['colombia_reviews']}", (row["year"], row["gap"]), textcoords="offset points",
                xytext=(0, 5 if row["gap"] >= 0 else -7), ha="center", va="bottom" if row["gap"] >= 0 else "top", fontsize=MIN_PT, color=INK)
ax.set(xlabel="review year (number on each bar: Colombian reviews that year)", ylabel="Colombia minus others (points)")
ax.set_title("Colombia against other single origins reviewed the same year", fontsize=16)
ax.set_xticks(list(by_year["year"]), [f"'{y % 100:02d}" for y in by_year["year"]])
ax.set_ylim(min(by_year["gap"].min() - 0.9, -0.9), max(by_year["gap"].max() + 0.9, 0.9))
style_axes(ax)
save_figure(fig, "colombia_gap_by_year.png")


# 4. SCORE AGAINST PRICE BY AREA
# Query 3 gives the mean rating of each Colombian area from 2017 on and its median price, and the size of a dot is the number of reviews from 2017 on. The labels that would sit on top of each other are moved by hand in OFFSETS, and save_figure stops the run if any of them still overlap.

areas = results[3]
areas = areas[(areas["area"] != "(not named)") & areas["mean_rating_2017_on"].notna() & areas["median_price_per_100g"].notna()]
fig, ax = plt.subplots(figsize=FIGURE_SIZE)
ax.scatter(areas["median_price_per_100g"].astype(float), areas["mean_rating_2017_on"].astype(float),
           s=areas["reviews_2017_on"].astype(float) * 6, color=COLORS[0], alpha=0.75, edgecolor="white", linewidth=2)
OFFSETS = {"Santander": (-10, 10), "Narino": (10, -16), "Huila": (-14, -18), "Antioquia": (10, 6), "Tolima": (10, -14),
           "Cundinamarca": (-10, -16), "Quindio": (-10, 10), "Risaralda": (10, 4)} # Moved by hand where two labels would sit on top of each other
for _, row in areas.iterrows():
    dx, dy = OFFSETS.get(row["area"], (10, 4))
    ax.annotate(f"{row['area']} ({row['reviews_2017_on']})", (float(row["median_price_per_100g"]), float(row["mean_rating_2017_on"])),
                textcoords="offset points", xytext=(dx, dy), fontsize=MIN_PT, color=INK, ha="right" if dx < 0 else "left", va="center")
ax.set(xscale="log", xlabel="median price, USD per 100 g (log scale)", ylabel="mean rating, 2017 on")
ax.set_title("Colombian areas, score against price", fontsize=16)
ax.set_xticks([4, 6, 8, 10, 15, 20])
ax.set_xlim(3.3, 21)
ax.xaxis.set_major_formatter(lambda v, _: f"${v:g}")
ax.xaxis.set_minor_formatter(lambda v, _: "")
style_axes(ax)
save_figure(fig, "colombia_areas_score_price.png")
print("Saved the Colombia figures")
