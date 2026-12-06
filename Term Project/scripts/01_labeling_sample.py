"""Draw the approved 200-comment human-labeling sample.

This script uses only Python's standard library. It never modifies the source
Cornell/ConvoKit-derived file.
"""

from __future__ import annotations

import csv
import gzip
import random
import re
from collections import Counter
from pathlib import Path


PROJECT_DIR = Path("/Users/linyuxin/Desktop/IDS/term project")
SOURCE = (
    PROJECT_DIR
    / "outputs"
    / "dataexp_revis"
    / "selected_utterances_without_automated.csv.gz"
)
OUTPUT_DIR = PROJECT_DIR / "outputs" / "labeling"
SEED = 42
ALLOCATION = {"short": 3, "medium": 4, "long": 3}


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def count_words(text: str) -> int:
    return len(re.findall(r"\b\w+(?:['’]\w+)?\b", text))


def length_stratum(word_count: int) -> str:
    if word_count <= 21:
        return "short"
    if word_count <= 55:
        return "medium"
    return "long"


def is_eligible_top_level(row: dict[str, str]) -> bool:
    if row.get("utterance_type") != "top_level_comment":
        return False
    text = (row.get("text") or "").strip()
    if text.lower() in {"", "[removed]", "[deleted]"}:
        return False
    # Excludes the single punctuation-only record and URL-only records while
    # retaining short, interpretable human replies.
    if not re.search(r"[A-Za-z0-9]", text):
        return False
    stripped_urls = re.sub(r"https?://\S+|www\.\S+", "", text).strip()
    if not re.search(r"[A-Za-z0-9]", stripped_urls):
        return False
    return True


with gzip.open(SOURCE, "rt", encoding="utf-8", newline="") as handle:
    all_rows = list(csv.DictReader(handle))

original_posts = {
    row["thread_id"]: row
    for row in all_rows
    if row.get("utterance_type") == "original_post"
}

eligible = [row for row in all_rows if is_eligible_top_level(row)]
normalized_counts = Counter(normalize_text(row["text"]) for row in eligible)

prepared: list[dict[str, str | int]] = []
for row in eligible:
    n_words = count_words(row["text"])
    prepared.append(
        {
            **row,
            "word_count": n_words,
            "length_stratum": length_stratum(n_words),
            "exact_duplicate_text": (
                "yes" if normalized_counts[normalize_text(row["text"])] > 1 else "no"
            ),
        }
    )

rng = random.Random(SEED)
selected: list[dict[str, str | int]] = []
thread_ids = sorted({str(row["thread_id"]) for row in prepared})

for thread_id in thread_ids:
    for stratum, required_n in ALLOCATION.items():
        candidates = [
            row
            for row in prepared
            if row["thread_id"] == thread_id
            and row["length_stratum"] == stratum
        ]
        if len(candidates) < required_n:
            raise RuntimeError(
                f"Thread {thread_id} has only {len(candidates)} {stratum} "
                f"comments; {required_n} are required."
            )
        selected.extend(rng.sample(candidates, required_n))

if len(selected) != 200:
    raise RuntimeError(f"Expected 200 selected comments; found {len(selected)}.")

# Randomize coding order so adjacent rows are not organized by thread or length.
rng.shuffle(selected)

# Select one short and one long case per thread for the blind second round.
relabel_ids: set[str] = set()
for thread_id in thread_ids:
    for stratum in ("short", "long"):
        candidates = [
            row
            for row in selected
            if row["thread_id"] == thread_id
            and row["length_stratum"] == stratum
        ]
        relabel_ids.add(str(rng.choice(candidates)["utterance_id"]))

if len(relabel_ids) != 40:
    raise RuntimeError(f"Expected 40 re-label cases; found {len(relabel_ids)}.")

fieldnames = [
    "sample_id",
    "thread_id",
    "utterance_id",
    "sample_group",
    "thread_title",
    "op_text",
    "comment_text",
    "comment_score",
    "word_count",
    "length_stratum",
    "exact_duplicate_text",
    "primary_label",
    "advice_present",
    "information_present",
    "personal_experience_present",
    "emotional_support_present",
    "criticism_target",
    "uncertain",
    "include_in_training",
    "coder_note",
    "first_label_date",
    "relabel_selected",
    "relabel_primary_label",
    "relabel_date",
]

export_rows: list[dict[str, str | int]] = []
for index, row in enumerate(selected, start=1):
    op = original_posts[str(row["thread_id"])]
    export_rows.append(
        {
            "sample_id": f"S{index:03d}",
            "thread_id": row["thread_id"],
            "utterance_id": row["utterance_id"],
            "sample_group": row["sample_group"],
            "thread_title": row["title"],
            "op_text": op["text"],
            "comment_text": row["text"],
            "comment_score": row["score"],
            "word_count": row["word_count"],
            "length_stratum": row["length_stratum"],
            "exact_duplicate_text": row["exact_duplicate_text"],
            "primary_label": "",
            "advice_present": "",
            "information_present": "",
            "personal_experience_present": "",
            "emotional_support_present": "",
            "criticism_target": "",
            "uncertain": "",
            "include_in_training": "yes",
            "coder_note": "",
            "first_label_date": "",
            "relabel_selected": (
                "yes" if str(row["utterance_id"]) in relabel_ids else "no"
            ),
            "relabel_primary_label": "",
            "relabel_date": "",
        }
    )

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

sample_path = OUTPUT_DIR / "labeling_sample_200.csv"
with sample_path.open("w", encoding="utf-8", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(export_rows)

round2_path = OUTPUT_DIR / "relabel_subset_40_blank.csv"
with round2_path.open("w", encoding="utf-8", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(
        {
            **row,
            "primary_label": "",
            "advice_present": "",
            "information_present": "",
            "personal_experience_present": "",
            "emotional_support_present": "",
            "criticism_target": "",
            "uncertain": "",
            "include_in_training": "yes",
            "coder_note": "",
            "first_label_date": "",
            "relabel_primary_label": "",
            "relabel_date": "",
        }
        for row in export_rows
        if row["relabel_selected"] == "yes"
    )

audit_path = OUTPUT_DIR / "labeling_sample_audit.csv"
audit_rows = []
for thread_id in thread_ids:
    for stratum in ("short", "medium", "long"):
        audit_rows.append(
            {
                "thread_id": thread_id,
                "length_stratum": stratum,
                "selected_n": sum(
                    row["thread_id"] == thread_id
                    and row["length_stratum"] == stratum
                    for row in export_rows
                ),
                "relabel_n": sum(
                    row["thread_id"] == thread_id
                    and row["length_stratum"] == stratum
                    and row["relabel_selected"] == "yes"
                    for row in export_rows
                ),
            }
        )

with audit_path.open("w", encoding="utf-8", newline="") as handle:
    writer = csv.DictWriter(
        handle,
        fieldnames=["thread_id", "length_stratum", "selected_n", "relabel_n"],
    )
    writer.writeheader()
    writer.writerows(audit_rows)

print(f"Eligible top-level comments: {len(eligible)}")
print(f"Selected comments: {len(export_rows)}")
print(f"Threads represented: {len({row['thread_id'] for row in export_rows})}")
print(f"Blind re-label cases: {sum(row['relabel_selected'] == 'yes' for row in export_rows)}")
print(f"Sample written to: {sample_path}")
