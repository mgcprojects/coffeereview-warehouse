# Name:         Mauricio Gonzalez
# Class:        CS 7050 Data Warehouse and Mining
# Term:         Fall 2026
# Instructor:   Ferosh Jacob
# Assignment:   Final Project - shared helpers
#
# How I share code between the analysis scripts:
# - connect() opens the coffee_dw database, or the one named in COFFEE_DW_DB.
# - run_sql_file() runs a numbered query file one section at a time, and saves each result as a Markdown table and a CSV file.
# - save_table() and the chart settings keep every table and figure under results/analysis/ looking the same.


# 1. IMPORT LIBRARIES

import os # os to read the database name from the environment
import re # re to split a query file into its numbered sections
from pathlib import Path # Path to build the file locations

import pandas as pd # pandas for the result tables
import psycopg # psycopg to talk to PostgreSQL

REPO = Path(__file__).resolve().parents[1] # The repo root, one folder up from analysis/
SQL_DIR = REPO / "analysis" / "sql"
RESULTS = REPO / "results" / "analysis"
FIGURES = RESULTS / "figures"
DB_NAME = os.environ.get("COFFEE_DW_DB", "coffee_dw")

COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"] # The colors of the categories, always used in this order
GREY = "#8a8985"
INK = "#52514e"


# 2. DATABASE

# Open the warehouse database
def connect():
    return psycopg.connect(dbname=DB_NAME, autocommit=True, options="-c search_path=analysis,dw,public")

# Run one query and return its rows as a DataFrame
def read_sql(sql, params=None):
    with connect() as conn, conn.cursor() as cur:
        cur.execute(sql, params)
        columns = [c.name for c in cur.description]
        return pd.DataFrame(cur.fetchall(), columns=columns)


# 3. NUMBERED QUERY FILES
# A query file is split on its "-- 1. TITLE" comments. The comment lines right under a title are the question, and the rest of the section is one query. The result of every section is saved as qNN_<title>.md and .csv in the folder given.

SECTION = re.compile(r"^-- (\d+)\. (.+)$", re.MULTILINE)

# Split a query file into its numbered sections, each one with a number, a title, a question and its SQL
def read_sections(path):
    text = Path(path).read_text()
    matches = list(SECTION.finditer(text))
    sections = [] # Initialize empty list for one entry per section
    for i, m in enumerate(matches):
        body = text[m.end():matches[i + 1].start() if i + 1 < len(matches) else len(text)]
        lines = body.strip("\n").splitlines()
        question = [l[3:] for l in lines if l.startswith("-- ")]
        sql = "\n".join(l for l in lines if not l.startswith("--")).strip()
        sections.append((int(m.group(1)), m.group(2).strip(), " ".join(question), sql))
    return sections

# Make a file name from the title of a section
def slug(title):
    return re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")

# Turn a DataFrame into a Markdown table, where the numbers get thousands separators and two decimals
def to_markdown(df):
    def cell(v):
        if v is None or (isinstance(v, float) and pd.isna(v)):
            return ""
        if isinstance(v, bool):
            return str(v)
        if hasattr(v, "as_tuple") and v.as_tuple().exponent >= 0: # A whole Decimal, like the SUM of a count
            v = int(v)
        if isinstance(v, int):
            return f"{v:,}" if abs(v) >= 10000 else str(v)
        if isinstance(v, float) or hasattr(v, "as_tuple"): # float or Decimal
            return f"{float(v):,.2f}"
        return str(v).replace("|", "/")
    head = "| " + " | ".join(df.columns) + " |"
    rule = "|" + "|".join("---" for _ in df.columns) + "|"
    rows = ["| " + " | ".join(cell(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([head, rule] + rows)

# Save a table as Markdown and CSV, with a title and a note above it
def save_table(df, folder, name, title, note=""):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    df.to_csv(folder / f"{name}.csv", index=False)
    text = f"# {title}\n\n" + (f"{note}\n\n" if note else "") + to_markdown(df) + "\n"
    (folder / f"{name}.md").write_text(text)
    return folder / f"{name}.md"

# Run every section of a query file and save each result, returning {number: DataFrame}
def run_sql_file(path, out_folder):
    out_folder = Path(out_folder)
    out_folder.mkdir(parents=True, exist_ok=True)
    results = {}
    index = [f"# {Path(path).name}\n", "Every query in the file, run against coffee_dw, with its result beside it.\n"]
    for number, title, question, sql in read_sections(path):
        if not sql or not re.match(r"^\s*(WITH|SELECT)\b", sql, re.IGNORECASE):
            continue # Only the sections that give a result are saved
        df = read_sql(sql.rstrip(";"))
        name = f"q{number:02d}_{slug(title)}"
        df.to_csv(out_folder / f"{name}.csv", index=False)
        text = (f"# {number}. {title}\n\n{question}\n\n```sql\n{sql}\n```\n\n"
                f"{len(df)} rows.\n\n{to_markdown(df)}\n")
        (out_folder / f"{name}.md").write_text(text)
        index.append(f"- [{number}. {title}]({name}.md): {len(df)} rows")
        results[number] = df
    (out_folder / "README.md").write_text("\n".join(index) + "\n")
    return results


# 4. CHARTS
# Every figure has the same look, with no top or right frame, a light grid and gray axis text.
# There are two sizes, FIGURE_SIZE and the wider FIGURE_WIDE, and no text is smaller than MIN_PT.
# Before saving a figure, save_figure checks that no text is under MIN_PT, that no two pieces of text overlap, and that nothing is outside the figure. A figure that fails isn't saved, and the run stops.

import matplotlib # matplotlib for the settings of every figure
from matplotlib.text import Text # Text to find every piece of text in a figure

FIGURE_SIZE = (7.9, 5.9) # The width and height in inches
FIGURE_WIDE = (12.13, 4.6) # For a chart with a bar per year
MIN_PT = 14 # The smallest text on any figure
DPI = 200

matplotlib.rcParams.update({
    "font.size": MIN_PT, "axes.titlesize": 16, "axes.labelsize": 15, "xtick.labelsize": MIN_PT,
    "ytick.labelsize": MIN_PT, "legend.fontsize": MIN_PT, "figure.titlesize": 16,
})

def style_axes(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GREY)
    ax.tick_params(colors=INK, labelsize=MIN_PT)
    ax.grid(axis="y", color="#e6e5e1", linewidth=0.8)
    ax.set_axisbelow(True)

# Find every visible piece of text in a figure, with its box in pixels
def text_boxes(fig):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    hidden = set() # The tick labels outside an axis's range, which matplotlib keeps but never draws
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            lo, hi = sorted(axis.get_view_interval())
            span = (hi - lo) * 1e-9
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                if not lo - span <= tick.get_loc() <= hi + span:
                    hidden.update({id(tick.label1), id(tick.label2)})
    boxes = []
    for t in fig.findobj(Text):
        if t.get_visible() and t.get_text().strip() and t.get_figure() is fig and id(t) not in hidden:
            boxes.append((t, t.get_window_extent(renderer)))
    return boxes

# Find the pieces of text in a figure that are too small, overlap or fall outside of it
def text_problems(fig):
    problems = []
    width, height = fig.bbox.width, fig.bbox.height
    boxes = text_boxes(fig)
    for t, box in boxes:
        label = repr(t.get_text())[:40]
        if t.get_fontsize() < MIN_PT - 1e-9:
            problems.append(f"{label} is {t.get_fontsize():g} pt")
        if box.x0 < -1 or box.y0 < -1 or box.x1 > width + 1 or box.y1 > height + 1:
            problems.append(f"{label} runs off the figure")
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i][1], boxes[j][1]
            if min(a.x1, b.x1) - max(a.x0, b.x0) > 1 and min(a.y1, b.y1) - max(a.y0, b.y0) > 1: # They overlap by more than a pixel both ways
                problems.append(f"{repr(boxes[i][0].get_text())[:40]} overlaps {repr(boxes[j][0].get_text())[:40]}")
    return problems

# rect leaves room at the edges for a legend drawn with fig.legend, as fractions of the figure (left, bottom, right, top)
def save_figure(fig, name, rect=(0, 0, 1, 1)):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=rect)
    problems = text_problems(fig)
    if problems:
        raise SystemExit(f"{name} not saved:\n  " + "\n  ".join(problems))
    fig.savefig(FIGURES / name, dpi=DPI, metadata={"Software": None}) # There's no version stamp, so the file is byte-identical on every run
    return FIGURES / name
