"""Entity-grouped splitting, cross-dataset near-duplicate removal, and leakage guards.

SPLIT PROTOCOL (for viva explanation):
1. Near-duplicate questions are deduplicated across ALL datasets using
   normalized exact text AND word-trigram Jaccard similarity (>= 0.85).
2. Remaining examples are grouped globally by normalized ``subject_entity`` so
   that NO entity appears in more than one split (train / dev / test), both
   within a dataset and across datasets. This prevents entity-memorization
   leakage where a probe recognizes the subject rather than epistemic state.
3. ``assert_no_leakage()`` enforces zero overlap in question IDs, normalized
   questions, normalized subject entities, and cross-split near-duplicates.
4. For D2 cross-domain evaluation, ``make_lodo_splits()`` constructs
   Leave-One-Dataset-Out views without ever touching the global test split.
"""

from __future__ import annotations

import random
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable

from data.loaders import QAExample


class LeakageError(AssertionError):
    """Raised when train/dev/test splits violate any leakage invariant."""


@dataclass
class DatasetSplits:
    """Container for entity-grouped train / dev / test splits."""

    train: list[QAExample]
    dev: list[QAExample]
    test: list[QAExample]


def normalize_entity(text: str) -> str:
    """Normalize an entity name for strict cross-split grouping."""
    s = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    s = s.lower()
    s = re.sub(r"[^a-z0-9\s]+", " ", s)
    return " ".join(s.split())


def normalize_question_text(text: str) -> str:
    """Normalize a question string for exact and near-duplicate matching."""
    return normalize_entity(text)


def _word_ngrams(text: str, n: int = 3) -> set[str]:
    words = normalize_question_text(text).split()
    if not words:
        return set()
    if len(words) < n:
        return {" ".join(words)}
    return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}


def trigram_jaccard(q1: str, q2: str) -> float:
    """Compute word-trigram Jaccard similarity between two normalized questions."""
    g1 = _word_ngrams(q1, n=3)
    g2 = _word_ngrams(q2, n=3)
    if not g1 or not g2:
        return 0.0
    return len(g1 & g2) / len(g1 | g2)


def deduplicate_near_duplicates(
    examples: list[QAExample],
    threshold: float = 0.85,
) -> tuple[list[QAExample], int]:
    """Remove exact and near-duplicate questions across all datasets.

    Uses inverted indexing over word trigrams to stay fast on thousands of rows.
    Returns ``(kept_examples, n_removed)``.
    """
    kept: list[QAExample] = []
    seen_exact: set[str] = set()
    kept_grams: list[set[str]] = []
    inv_index: dict[str, list[int]] = defaultdict(list)
    removed = 0

    for ex in examples:
        nq = normalize_question_text(ex.question)
        if nq in seen_exact:
            removed += 1
            continue

        grams = _word_ngrams(ex.question, n=3)
        candidate_idxs: set[int] = set()
        for g in grams:
            if g in inv_index:
                candidate_idxs.update(inv_index[g])

        is_dup = False
        for c_idx in candidate_idxs:
            other_grams = kept_grams[c_idx]
            if not other_grams or not grams:
                continue
            inter = len(grams & other_grams)
            if inter / len(grams | other_grams) >= threshold:
                is_dup = True
                break

        if is_dup:
            removed += 1
            continue

        new_idx = len(kept)
        kept.append(ex)
        seen_exact.add(nq)
        kept_grams.append(grams)
        for g in grams:
            inv_index[g].append(new_idx)

    return kept, removed


def make_entity_grouped_splits(
    examples: list[QAExample],
    train_frac: float = 0.60,
    dev_frac: float = 0.20,
    test_frac: float = 0.20,
    seed: int = 42,
    dedup_threshold: float = 0.85,
) -> DatasetSplits:
    """Create global entity-grouped train/dev/test splits with deduplication."""
    if not abs((train_frac + dev_frac + test_frac) - 1.0) < 1e-6:
        raise ValueError("train_frac + dev_frac + test_frac must sum to 1.0")

    deduped, _ = deduplicate_near_duplicates(examples, threshold=dedup_threshold)

    # Group globally by normalized subject entity (never split an entity across splits).
    entity_groups: dict[str, list[QAExample]] = defaultdict(list)
    for ex in deduped:
        key = normalize_entity(ex.subject_entity) or normalize_question_text(ex.question)
        entity_groups[key].append(ex)

    # Sort entity keys for determinism, then assign each group greedily to preserve
    # approximate dataset balance while honoring exact target split sizes.
    keys = sorted(entity_groups.keys())
    rng = random.Random(seed)
    rng.shuffle(keys)

    total = len(deduped)
    targets = {
        "train": total * train_frac,
        "dev": total * dev_frac,
        "test": total * test_frac,
    }
    buckets: dict[str, list[QAExample]] = {"train": [], "dev": [], "test": []}

    for key in keys:
        group = entity_groups[key]
        # Pick split with largest remaining capacity deficit.
        chosen = max(
            ("train", "dev", "test"),
            key=lambda name: (targets[name] - len(buckets[name])),
        )
        buckets[chosen].extend(group)

    splits = DatasetSplits(train=buckets["train"], dev=buckets["dev"], test=buckets["test"])
    assert_no_leakage(splits.train, splits.dev, splits.test, near_dup_threshold=dedup_threshold)
    return splits


def make_lodo_splits(
    train_examples: list[QAExample],
    dev_examples: list[QAExample],
) -> dict[str, dict[str, list[QAExample]]]:
    """Build Leave-One-Dataset-Out views from train & dev (never touches test!)."""
    datasets = sorted({ex.dataset for ex in train_examples} | {ex.dataset for ex in dev_examples})
    views: dict[str, dict[str, list[QAExample]]] = {}
    for held_out in datasets:
        views[held_out] = {
            "train": [ex for ex in train_examples if ex.dataset != held_out],
            "dev_in": [ex for ex in dev_examples if ex.dataset != held_out],
            "dev_target": [ex for ex in dev_examples if ex.dataset == held_out],
        }
    return views


def _pairwise_check(
    a_name: str,
    a_items: Iterable[QAExample],
    b_name: str,
    b_items: Iterable[QAExample],
    near_dup_threshold: float,
) -> None:
    a_list = list(a_items)
    b_list = list(b_items)

    a_ids = {ex.question_id for ex in a_list}
    b_ids = {ex.question_id for ex in b_list}
    id_overlap = a_ids & b_ids
    if id_overlap:
        raise LeakageError(f"Question ID leakage between {a_name} and {b_name}: {sorted(id_overlap)[:5]}")

    a_qs = {normalize_question_text(ex.question) for ex in a_list}
    b_qs = {normalize_question_text(ex.question) for ex in b_list}
    q_overlap = a_qs & b_qs
    if q_overlap:
        raise LeakageError(f"Exact normalized question leakage between {a_name} and {b_name}: {sorted(q_overlap)[:5]}")

    a_ents = {normalize_entity(ex.subject_entity) for ex in a_list if normalize_entity(ex.subject_entity)}
    b_ents = {normalize_entity(ex.subject_entity) for ex in b_list if normalize_entity(ex.subject_entity)}
    ent_overlap = a_ents & b_ents
    if ent_overlap:
        raise LeakageError(f"Subject entity leakage between {a_name} and {b_name}: {sorted(ent_overlap)[:5]}")

    # Inverted-index near-duplicate check across splits.
    inv: dict[str, list[tuple[str, set[str]]]] = defaultdict(list)
    for ex in a_list:
        grams = _word_ngrams(ex.question, n=3)
        entry = (ex.question_id, grams)
        for g in grams:
            inv[g].append(entry)

    for ex in b_list:
        grams = _word_ngrams(ex.question, n=3)
        checked: set[str] = set()
        for g in grams:
            for other_id, other_grams in inv.get(g, ()):
                if other_id in checked:
                    continue
                checked.add(other_id)
                sim = len(grams & other_grams) / len(grams | other_grams)
                if sim >= near_dup_threshold:
                    raise LeakageError(
                        f"Near-duplicate leakage ({sim:.2f} >= {near_dup_threshold}) between "
                        f"{a_name}:{other_id} and {b_name}:{ex.question_id}"
                    )


def assert_no_leakage(
    train: list[QAExample],
    dev: list[QAExample],
    test: list[QAExample],
    near_dup_threshold: float = 0.85,
) -> None:
    """Assert zero ID, exact question, entity, or near-duplicate overlap across splits."""
    _pairwise_check("train", train, "dev", dev, near_dup_threshold)
    _pairwise_check("train", train, "test", test, near_dup_threshold)
    _pairwise_check("dev", dev, "test", test, near_dup_threshold)
