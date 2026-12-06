# Name:         Mauricio Gonzalez
# Class:        CS 7050 Data Warehouse and Mining
# Term:         Fall 2026
# Instructor:   Ferosh Jacob
# Assignment:   Final Project - candidate roaster names to review
#
# How I find the roaster names to review:
# - I read every roaster name in the raw file and group the ones that share a suffix key from etl/parsers.py.
#   Each name has two keys, since an apostrophe-s can be read as a plain s or as a possessive, and the names that share
#   either key are linked, so a group is every name that can be reached through those links.
# - A group is only a candidate and not a merge. I decide each one by hand in etl/roaster_name_map.csv, as merge or keep.
# - Groups that only differ in case, accents, apostrophes, & or punctuation are drafted as merge. Groups that need a suffix
#   dropped are drafted as REVIEW, and the conform step won't use them until I've written merge or keep.
# - Running it from the repo folder with python etl/roaster_candidates.py prints the groups the list doesn't cover yet, as CSV rows to paste in.
#   With --check it exits with 1 if any group is missing from the list or still says REVIEW.

import csv
import re
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, read_raw_csv
from parsers import clean_roaster_spacing, roaster_keys, roaster_spelling_key

MAP_CSV = ROOT / "etl" / "roaster_name_map.csv"


# 1. WHICH RULE TURNS ONE SPELLING INTO ANOTHER

def _strip_accents(text):
    return "".join(ch for ch in unicodedata.normalize("NFKD", text) if not unicodedata.combining(ch))


# Each step only touches its own characters, so leaving one out shows whether that difference was there
STEPS = [
    ("case", str.lower),
    ("accent", _strip_accents),
    ("apostrophe", lambda s: re.sub(r"['’‘`]", "", s)),
    ("ampersand", lambda s: s.replace("&", " and ")),
    ("punctuation", lambda s: re.sub(r"[^\w\s'’‘`&]+", " ", s)),
]


def spelling_rules(raw, conformed):
    """Find the steps the raw name needs to become the conformed one. A step counts if leaving it out keeps the two from matching."""
    def apply(text, skip):
        for name, fn in STEPS:
            if name != skip:
                text = fn(text)
        return " ".join(text.split())
    if roaster_spelling_key(raw) != roaster_spelling_key(conformed):
        if roaster_spelling_key(raw, True) == roaster_spelling_key(conformed, True):
            return "apostrophe" # A possessive 's on one side and none on the other, like "Simon Hsieh's" and "Simon Hsieh"
        return "suffix"
    needed = [name for name, _ in STEPS if apply(raw, name) != apply(conformed, name)]
    return "+".join(needed) or "spacing"


# 2. CANDIDATE GROUPS

def candidate_groups(names):
    """Give {group label: {raw name: reviews}} for every group of two or more names linked by a shared key."""
    parent = {n: n for n in names}

    def root(n):
        while parent[n] != n:
            parent[n] = parent[parent[n]]
            n = parent[n]
        return n

    first_with_key = {}
    for name in sorted(names):
        for key in sorted(roaster_keys(name)):
            if key in first_with_key:
                parent[root(name)] = root(first_with_key[key])
            else:
                first_with_key[key] = name
    groups = defaultdict(dict)
    for name, n in names.items():
        groups[root(name)][name] = n
    # Each group is labeled by the smallest key of its members, so the label doesn't depend on which name was the root
    return {min(k for m in g for k in roaster_keys(m)): g for g in groups.values() if len(g) > 1}


def draft_conformed(group):
    """Pick the spelling with the most reviews. A tie goes to the accented spelling and then to the first by character code, and curly apostrophes become straight."""
    best = sorted(group, key=lambda s: (-group[s], _strip_accents(s) == s, s))[0]
    return best.replace("’", "'")


def raw_names():
    raw = read_raw_csv()
    names = raw["roaster"].map(clean_roaster_spacing).dropna()
    return names.value_counts().to_dict()


def read_map():
    if not MAP_CSV.exists():
        return []
    with MAP_CSV.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# 3. DRAFT OR CHECK

def main():
    names = raw_names()
    groups = candidate_groups(names)
    mapped = {r["roaster_raw"]: r for r in read_map()}
    missing, pending = [], []
    for key in sorted(groups):
        group = groups[key]
        for name in group:
            if name not in mapped:
                missing.append((key, name, group))
            elif mapped[name]["decision"] not in ("merge", "keep"):
                pending.append(name)
    if "--check" in sys.argv:
        print(f"{len(groups)} candidate groups, {sum(len(g) for g in groups.values())} names; "
              f"{len(missing)} not in the map, {len(pending)} still REVIEW")
        sys.exit(1 if missing or pending else 0)
    w = csv.writer(sys.stdout, lineterminator="\n")
    for key, name, group in missing:
        conformed = draft_conformed(group)
        spelling_only = len({roaster_spelling_key(n) for n in group}) == 1
        w.writerow([name, conformed, "merge" if spelling_only else "REVIEW", spelling_rules(name, conformed) if name != conformed else "conformed name",
                    f"{group[name]} reviews; group: " + " | ".join(f"{n} ({c})" for n, c in sorted(group.items()))])


if __name__ == "__main__":
    main()
