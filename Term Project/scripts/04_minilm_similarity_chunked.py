"""Main analysis: standalone chunk-and-average MiniLM semantic similarity.

The script constructs the three approved OP-comment relationship datasets
directly from the audited corpus, represents long texts with overlapping
chunks, and reports only the chunk-aware cosine-similarity results.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

PROJECT_DIR = Path(
    os.environ.get("IDS570_PROJECT_DIR", "/Users/linyuxin/Desktop/IDS/term project")
)
INPUT_PATH = (
    PROJECT_DIR
    / "outputs"
    / "dataexp_revis"
    / "selected_utterances_without_automated.csv.gz"
)
OUTPUT_DIR = PROJECT_DIR / "outputs" / "minilm_chunked"
FIGURE_DIR = OUTPUT_DIR / "figures"
MODEL_CACHE = PROJECT_DIR / "models" / "huggingface"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
SEED = 42
OVERLAP_WORDPIECES = 50

os.environ.setdefault("HF_HOME", str(MODEL_CACHE))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sentence_transformers
import sklearn
import torch
from sentence_transformers import SentenceTransformer


def substantive(text: object) -> bool:
    """Apply the approved non-substantive-text rule."""
    value = "" if text is None else str(text).strip()
    if value.lower() in {"", "[removed]", "[deleted]", "nan"}:
        return False
    if not re.search(r"[A-Za-z0-9]", value):
        return False
    without_urls = re.sub(r"https?://\S+|www\.\S+", "", value).strip()
    return bool(re.search(r"[A-Za-z0-9]", without_urls))


def bool_value(value: object) -> bool:
    return str(value).strip().lower() in {"true", "t", "1", "yes"}


def op_context(row: pd.Series) -> str:
    """Represent an OP using its title followed by its archived body."""
    title = str(row.get("title", "")).strip()
    body = str(row.get("text", "")).strip()
    if title and body:
        return f"{title}\n\n{body}"
    return title or body


def pair_record(
    relationship: str,
    reply: pd.Series,
    target: pd.Series,
    source_text: str,
    target_text: str,
) -> dict[str, object]:
    return {
        "relationship": relationship,
        "thread_id": reply["thread_id"],
        "sample_group": reply["sample_group"],
        "thread_title": reply["title"],
        "source_utterance_id": reply["utterance_id"],
        "source_utterance_type": reply["utterance_type"],
        "target_utterance_id": target["utterance_id"],
        "target_utterance_type": target["utterance_type"],
        "source_speaker_id": reply.get("speaker_id", ""),
        "target_speaker_id": target.get("speaker_id", ""),
        "source_text": source_text,
        "target_text": target_text,
        "source_text_key": f"utterance:{reply['utterance_id']}",
        "target_text_key": (
            f"op_context:{target['thread_id']}"
            if target["utterance_type"] == "original_post"
            else f"utterance:{target['utterance_id']}"
        ),
    }


def summarize_scores(group: pd.DataFrame, column: str) -> pd.Series:
    scores = group[column]
    return pd.Series(
        {
            "n": len(scores),
            "mean": scores.mean(),
            "sd": scores.std(ddof=1),
            "minimum": scores.min(),
            "p10": scores.quantile(0.10),
            "p25": scores.quantile(0.25),
            "median": scores.median(),
            "p75": scores.quantile(0.75),
            "p90": scores.quantile(0.90),
            "maximum": scores.max(),
        }
    )


def l2_normalize(vector: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vector)
    if norm == 0:
        return vector
    return vector / norm


OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

utterances = pd.read_csv(INPUT_PATH, compression="gzip", dtype=str).fillna("")
utterances["is_removed_bool"] = utterances["is_removed"].map(bool_value)

if utterances["utterance_id"].duplicated().any():
    raise ValueError("utterance_id is not unique; reply links would be ambiguous.")

lookup = utterances.set_index("utterance_id", drop=False)
original_posts = utterances.loc[
    utterances["utterance_type"].eq("original_post")
].copy()
if original_posts["thread_id"].duplicated().any() or len(original_posts) != 20:
    raise ValueError("Expected exactly one original post for each of 20 threads.")
op_by_thread = original_posts.set_index("thread_id", drop=False)

pair_rows: list[dict[str, object]] = []
exclusions: list[dict[str, str]] = []
comments = utterances.loc[
    ~utterances["utterance_type"].eq("original_post")
    & ~utterances["is_removed_bool"]
].copy()

for _, reply in comments.iterrows():
    reply_text = str(reply["text"]).strip()
    if not substantive(reply_text):
        exclusions.append(
            {
                "relationship": "all_source_relationships",
                "thread_id": reply["thread_id"],
                "utterance_id": reply["utterance_id"],
                "reason": "non_substantive_source_text",
            }
        )
        continue
    if reply["thread_id"] not in op_by_thread.index:
        exclusions.append(
            {
                "relationship": "op_relationships",
                "thread_id": reply["thread_id"],
                "utterance_id": reply["utterance_id"],
                "reason": "op_not_found",
            }
        )
        continue

    op = op_by_thread.loc[reply["thread_id"]]
    op_text = op_context(op)
    if not substantive(op_text):
        exclusions.append(
            {
                "relationship": "op_relationships",
                "thread_id": reply["thread_id"],
                "utterance_id": reply["utterance_id"],
                "reason": "non_substantive_op_text",
            }
        )
        continue

    if reply["utterance_type"] == "top_level_comment":
        if reply["reply_to"] != op["utterance_id"]:
            exclusions.append(
                {
                    "relationship": "top_level_comment_op",
                    "thread_id": reply["thread_id"],
                    "utterance_id": reply["utterance_id"],
                    "reason": "top_level_reply_to_is_not_op",
                }
            )
            continue
        pair_rows.append(
            pair_record("top_level_comment_op", reply, op, reply_text, op_text)
        )
    elif reply["utterance_type"] == "nested_reply":
        pair_rows.append(
            pair_record("nested_reply_op", reply, op, reply_text, op_text)
        )
        parent_id = reply["reply_to"]
        if parent_id not in lookup.index:
            exclusions.append(
                {
                    "relationship": "nested_reply_parent",
                    "thread_id": reply["thread_id"],
                    "utterance_id": reply["utterance_id"],
                    "reason": "parent_not_found_after_automated_removal",
                }
            )
            continue
        parent = lookup.loc[parent_id]
        parent_text = str(parent["text"]).strip()
        if parent["thread_id"] != reply["thread_id"]:
            reason = "parent_in_different_thread"
        elif bool_value(parent["is_removed"]):
            reason = "parent_removed_or_deleted"
        elif not substantive(parent_text):
            reason = "non_substantive_parent_text"
        else:
            reason = ""
        if reason:
            exclusions.append(
                {
                    "relationship": "nested_reply_parent",
                    "thread_id": reply["thread_id"],
                    "utterance_id": reply["utterance_id"],
                    "reason": reason,
                }
            )
        else:
            pair_rows.append(
                pair_record(
                    "nested_reply_parent", reply, parent, reply_text, parent_text
                )
            )

pairs = pd.DataFrame(pair_rows)
if pairs.empty:
    raise ValueError("No eligible similarity pairs were constructed.")

pair_counts = (
    pairs.groupby("relationship", as_index=False)
    .size()
    .rename(columns={"size": "eligible_pairs"})
)
pair_counts.to_csv(OUTPUT_DIR / "minilm_pair_counts.csv", index=False)
pd.DataFrame(exclusions).to_csv(
    OUTPUT_DIR / "minilm_exclusion_audit.csv", index=False
)

source_texts = pairs[["source_text_key", "source_text"]].rename(
    columns={"source_text_key": "text_key", "source_text": "text"}
)
target_texts = pairs[["target_text_key", "target_text"]].rename(
    columns={"target_text_key": "text_key", "target_text": "text"}
)
unique_texts = (
    pd.concat([source_texts, target_texts], ignore_index=True)
    .drop_duplicates("text_key")
    .reset_index(drop=True)
)

print(f"Loading {MODEL_NAME} on CPU...")
model = SentenceTransformer(MODEL_NAME, cache_folder=str(MODEL_CACHE), device="cpu")
model_max_length = int(model.max_seq_length)
special_tokens = int(model.tokenizer.num_special_tokens_to_add(pair=False))
content_limit = model_max_length - special_tokens
if OVERLAP_WORDPIECES >= content_limit:
    raise ValueError("Chunk overlap must be smaller than the content limit.")
chunk_step = content_limit - OVERLAP_WORDPIECES

tokenized_texts: dict[str, list[int]] = {}
audit_rows: list[dict[str, object]] = []
chunk_texts: list[str] = []
chunk_specs: list[tuple[str, int, int]] = []

for row in unique_texts.itertuples(index=False):
    token_ids = model.tokenizer.encode(
        row.text,
        add_special_tokens=False,
        truncation=False,
        verbose=False,
    )
    tokenized_texts[row.text_key] = token_ids
    chunks_for_text = []
    if len(token_ids) <= content_limit:
        # Preserve the exact tutorial input when no chunking is needed. This
        # makes any score change attributable to the handling of long text.
        chunk_texts.append(row.text)
        weight = max(len(token_ids), 1)
        chunk_specs.append((row.text_key, 0, weight))
        chunks_for_text.append((0, len(token_ids), weight))
    else:
        starts = list(range(0, len(token_ids), chunk_step))
        for chunk_index, start in enumerate(starts):
            end = min(start + content_limit, len(token_ids))
            ids = token_ids[start:end]
            if not ids:
                continue
            # Decode wordpieces back to text so SentenceTransformer uses its
            # normal tokenizer and special-token handling for every chunk.
            chunk_texts.append(
                model.tokenizer.decode(
                    ids,
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=True,
                )
            )
            # Weight the first chunk by all its tokens and later chunks only by
            # newly introduced tokens, avoiding double-counting the overlap.
            weight = len(ids) if chunk_index == 0 else min(chunk_step, len(ids))
            chunk_specs.append((row.text_key, chunk_index, weight))
            chunks_for_text.append((start, end, weight))
            if end >= len(token_ids):
                break
    audit_rows.append(
        {
            "text_key": row.text_key,
            "content_wordpiece_count": len(token_ids),
            "model_max_wordpieces_including_special_tokens": model_max_length,
            "chunk_content_limit": content_limit,
            "chunk_overlap_wordpieces": OVERLAP_WORDPIECES,
            "chunk_count": len(chunks_for_text),
            "was_chunked": len(chunks_for_text) > 1,
        }
    )

print(
    f"Encoding {len(chunk_texts):,} chunks from {len(unique_texts):,} unique texts; "
    f"content limit={content_limit}, overlap={OVERLAP_WORDPIECES}..."
)
chunk_embeddings = model.encode(
    chunk_texts,
    batch_size=64,
    show_progress_bar=True,
    convert_to_numpy=True,
    normalize_embeddings=True,
)

weighted_sums: dict[str, np.ndarray] = {}
weight_totals: dict[str, float] = {}
for (text_key, _chunk_index, weight), embedding in zip(
    chunk_specs, chunk_embeddings
):
    if text_key not in weighted_sums:
        weighted_sums[text_key] = np.zeros_like(embedding, dtype=np.float64)
        weight_totals[text_key] = 0.0
    weighted_sums[text_key] += embedding * weight
    weight_totals[text_key] += weight

embedding_lookup = {
    key: l2_normalize(weighted_sums[key] / weight_totals[key])
    for key in weighted_sums
}

audit = pd.DataFrame(audit_rows)
audit.to_csv(OUTPUT_DIR / "minilm_chunking_audit.csv", index=False)
pairs["chunked_similarity"] = [
    float(np.dot(embedding_lookup[source], embedding_lookup[target]))
    for source, target in zip(pairs["source_text_key"], pairs["target_text_key"])
]
pairs.to_csv(
    OUTPUT_DIR / "minilm_similarity_chunked_all_pairs.csv.gz",
    index=False,
    compression="gzip",
)

summary = (
    pairs.groupby("relationship", sort=False)
    .apply(
        lambda group: summarize_scores(group, "chunked_similarity"),
        include_groups=False,
    )
    .reset_index()
)
summary.to_csv(OUTPUT_DIR / "minilm_chunked_similarity_summary.csv", index=False)

# Main-result visualization: compare the full chunk-aware similarity
# distributions for the three relationship types with aligned histograms.
# Percentages are calculated within each relationship so groups with different
# numbers of pairs remain visually comparable.
relationship_order = [
    "top_level_comment_op",
    "nested_reply_parent",
    "nested_reply_op",
]
relationship_labels = {
    "top_level_comment_op": "Top-level comment–OP",
    "nested_reply_parent": "Nested reply–parent",
    "nested_reply_op": "Nested reply–OP",
}
distribution_data = [
    pairs.loc[
        pairs["relationship"].eq(relationship), "chunked_similarity"
    ].to_numpy()
    for relationship in relationship_order
]
colors = ["#3B6FB6", "#4C956C", "#C17C3A"]
bin_edges = np.linspace(-0.30, 0.90, 31)
fig, axes = plt.subplots(
    nrows=1,
    ncols=3,
    figsize=(15.5, 5.2),
    sharex=True,
    sharey=True,
)
for ax, relationship, values, color in zip(
    axes, relationship_order, distribution_data, colors
):
    percentages = np.full(len(values), 100.0 / len(values))
    mean_value = float(np.mean(values))
    median_value = float(np.median(values))
    ax.hist(
        values,
        bins=bin_edges,
        weights=percentages,
        color=color,
        edgecolor="white",
        linewidth=0.6,
        alpha=0.88,
    )
    ax.axvline(
        mean_value,
        color="#B22222",
        linestyle="--",
        linewidth=2.0,
        label=f"Mean = {mean_value:.3f}",
    )
    ax.set_title(
        f"{relationship_labels[relationship]}\n(n={len(values):,})",
        fontsize=11,
    )
    ax.set_xlabel("Cosine similarity")
    ax.grid(axis="y", alpha=0.20)
    ax.legend(frameon=False, loc="upper left")

axes[0].set_ylabel("Percent of pairs per bin")
fig.suptitle("Semantic similarity distributions", fontsize=15, y=1.02)
fig.tight_layout()
fig.savefig(
    FIGURE_DIR / "minilm_chunked_similarity_histograms.png",
    dpi=300,
    bbox_inches="tight",
)
fig.savefig(
    FIGURE_DIR / "minilm_chunked_similarity_histograms.pdf",
    bbox_inches="tight",
)
plt.close(fig)

# Recalculate the paired nested comparison using chunk-aware scores.
nested_parent = pairs.loc[
    pairs["relationship"].eq("nested_reply_parent"),
    ["thread_id", "source_utterance_id", "chunked_similarity"],
].rename(columns={"chunked_similarity": "parent_similarity"})
nested_op = pairs.loc[
    pairs["relationship"].eq("nested_reply_op"),
    ["thread_id", "source_utterance_id", "chunked_similarity"],
].rename(columns={"chunked_similarity": "op_similarity"})
paired_nested = nested_parent.merge(
    nested_op,
    on=["thread_id", "source_utterance_id"],
    validate="one_to_one",
)
paired_nested["parent_minus_op"] = (
    paired_nested["parent_similarity"] - paired_nested["op_similarity"]
)
paired_nested.to_csv(
    OUTPUT_DIR / "minilm_chunked_nested_paired_scores.csv", index=False
)
paired_summary = pd.DataFrame(
    {
        "n": [len(paired_nested)],
        "mean_parent_similarity": [paired_nested["parent_similarity"].mean()],
        "mean_op_similarity": [paired_nested["op_similarity"].mean()],
        "mean_parent_minus_op": [paired_nested["parent_minus_op"].mean()],
        "median_parent_minus_op": [paired_nested["parent_minus_op"].median()],
        "share_parent_higher_than_op": [
            (paired_nested["parent_minus_op"] > 0).mean()
        ],
    }
)
paired_summary.to_csv(
    OUTPUT_DIR / "minilm_chunked_nested_paired_summary.csv", index=False
)

# Recreate the 90-case close-reading sample from the chunk-aware scores.
rng = np.random.default_rng(SEED)
threshold_rows = []
close_reading_parts = []
for relationship, group in pairs.groupby("relationship", sort=False):
    q10, q45, q55, q90 = group["chunked_similarity"].quantile(
        [0.10, 0.45, 0.55, 0.90]
    )
    threshold_rows.append(
        {
            "relationship": relationship,
            "low_upper_p10": q10,
            "middle_lower_p45": q45,
            "middle_upper_p55": q55,
            "high_lower_p90": q90,
        }
    )
    bands = {
        "low_bottom_10pct": group[group["chunked_similarity"] <= q10],
        "middle_p45_to_p55": group[
            group["chunked_similarity"].between(q45, q55, inclusive="both")
        ],
        "high_top_10pct": group[group["chunked_similarity"] >= q90],
    }
    for band_name, candidates in bands.items():
        take = min(10, len(candidates))
        selected = candidates.iloc[
            rng.choice(len(candidates), size=take, replace=False)
        ].copy()
        selected["similarity_band"] = band_name
        close_reading_parts.append(selected)

thresholds = pd.DataFrame(threshold_rows)
thresholds.to_csv(
    OUTPUT_DIR / "minilm_chunked_close_reading_thresholds.csv", index=False
)
close_reading = pd.concat(close_reading_parts, ignore_index=True).sort_values(
    ["relationship", "similarity_band", "chunked_similarity"]
)
close_reading.to_csv(
    OUTPUT_DIR / "minilm_chunked_close_reading_pairs_90.csv", index=False
)
close_reading.to_excel(
    OUTPUT_DIR / "minilm_chunked_close_reading_pairs_90.xlsx", index=False
)

run_receipt = {
    "analysis_role": "main standalone chunk-and-average MiniLM analysis",
    "input_path": str(INPUT_PATH),
    "model_name": MODEL_NAME,
    "device": "cpu",
    "model_max_wordpieces_including_special_tokens": model_max_length,
    "chunk_content_limit": content_limit,
    "chunk_overlap_wordpieces": OVERLAP_WORDPIECES,
    "chunk_step_wordpieces": chunk_step,
    "chunk_aggregation": "weighted mean; later chunks weighted by newly introduced tokens, then L2 normalized",
    "unique_texts": int(len(unique_texts)),
    "texts_split_into_multiple_chunks": int(audit["was_chunked"].sum()),
    "total_chunks_encoded": int(len(chunk_texts)),
    "sentence_transformers_version": sentence_transformers.__version__,
    "torch_version": torch.__version__,
    "scikit_learn_version": sklearn.__version__,
    "numpy_version": np.__version__,
    "pandas_version": pd.__version__,
}
with open(
    OUTPUT_DIR / "minilm_chunked_run_receipt.json", "w", encoding="utf-8"
) as handle:
    json.dump(run_receipt, handle, indent=2)

print("\nChunk-aware similarity summary:")
print(summary.to_string(index=False))
print("\nChunk-aware paired nested summary:")
print(paired_summary.to_string(index=False))
print(f"\nOutputs saved to: {OUTPUT_DIR}")
