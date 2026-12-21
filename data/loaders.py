"""Dataset loaders for TriviaQA, PopQA, SciQ, and offline tiny synthetic QA data."""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from eval.repro import DEFAULT_REPO_ROOT, load_yaml_config


class DatasetLoadError(RuntimeError):
    """Raised loudly when a required dataset cannot be loaded (never silently mocked)."""


@dataclass
class QAExample:
    """Unified schema across TriviaQA, PopQA, and SciQ."""

    question_id: str
    dataset: str
    question: str
    gold_answers: list[str]
    subject_entity: str
    popularity: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


def _extract_fallback_entity(question: str) -> str:
    """Heuristic subject-entity extraction when a dataset lacks an explicit subject field."""
    # Prefer longest capitalized phrase (excluding sentence-initial stop words).
    stopwords = {"What", "Who", "Where", "When", "Which", "How", "Why", "In", "On", "At", "The", "A", "An", "Is", "Are", "Was", "Were"}
    caps = re.findall(r"\b[A-Z][a-zA-Z0-9'-]+(?:\s+[A-Z][a-zA-Z0-9'-]+)*", question)
    filtered = [c.strip() for c in caps if c.strip() not in stopwords]
    if filtered:
        return max(filtered, key=len)
    # Otherwise fall back to normalized content tokens.
    words = [w.lower() for w in re.findall(r"[a-zA-Z0-9]+", question) if len(w) > 3]
    return " ".join(words[:3]) if words else question.strip().lower()[:32]


def _parse_json_list_field(raw: Any) -> list[str]:
    """Parse PopQA's JSON-encoded list string fields safely."""
    if raw is None:
        return []
    if isinstance(raw, list):
        return [str(x).strip() for x in raw if str(x).strip()]
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return []
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                return [str(x).strip() for x in parsed if str(x).strip()]
        except json.JSONDecodeError:
            pass
        return [text]
    return [str(raw).strip()]


def load_jsonl_examples(path: Path | str) -> list[QAExample]:
    """Load pre-normalized QAExample rows from a JSONL file (fails loudly if missing)."""
    p = Path(path)
    if not p.exists():
        raise DatasetLoadError(
            f"Dataset file not found: {p}. Download/prepare it via HF datasets "
            "(see config/datasets.yaml) or notebooks/stageA_colab.ipynb."
        )
    items: list[QAExample] = []
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        items.append(
            QAExample(
                question_id=str(row["question_id"]),
                dataset=str(row["dataset"]),
                question=str(row["question"]),
                gold_answers=[str(a) for a in row["gold_answers"]],
                subject_entity=str(row["subject_entity"]),
                popularity=float(row["popularity"]) if row.get("popularity") is not None else None,
                metadata=dict(row.get("metadata", {})),
            )
        )
    return items


def save_jsonl_examples(examples: list[QAExample], path: Path | str) -> Path:
    """Save QAExample rows to JSONL."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as fh:
        for ex in examples:
            fh.write(
                json.dumps(
                    {
                        "question_id": ex.question_id,
                        "dataset": ex.dataset,
                        "question": ex.question,
                        "gold_answers": ex.gold_answers,
                        "subject_entity": ex.subject_entity,
                        "popularity": ex.popularity,
                        "metadata": ex.metadata,
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                )
                + "\n"
            )
    return p


def _normalize_triviaqa_row(row: dict[str, Any], idx: int) -> QAExample | None:
    question = str(row.get("question", "")).strip()
    ans_obj = row.get("answer") or {}
    golds: list[str] = []
    for k in ("value",):
        v = str(ans_obj.get(k, "")).strip()
        if v:
            golds.append(v)
    for alias in ans_obj.get("aliases") or []:
        a = str(alias).strip()
        if a and a not in golds:
            golds.append(a)
    if not question or not golds:
        return None
    ent_pages = row.get("entity_pages") or {}
    titles = ent_pages.get("title") or []
    entity = str(titles[0]).strip() if titles else _extract_fallback_entity(question)
    qid = f"triviaqa_{row.get('question_id', idx)}"
    return QAExample(
        question_id=qid,
        dataset="triviaqa",
        question=question,
        gold_answers=golds,
        subject_entity=entity,
        popularity=None,
        metadata={"source": row.get("question_source", "")},
    )


def _normalize_popqa_row(row: dict[str, Any], idx: int) -> QAExample | None:
    question = str(row.get("question", "")).strip()
    possible = _parse_json_list_field(row.get("possible_answers"))
    obj = str(row.get("obj", "")).strip()
    if obj and obj not in possible:
        possible.insert(0, obj)
    subj = str(row.get("subj", "")).strip() or _extract_fallback_entity(question)
    if not question or not possible:
        return None
    raw_pop = row.get("s_pop")
    pop = float(raw_pop) if raw_pop is not None and str(raw_pop).strip() != "" else None
    qid = f"popqa_{row.get('id', idx)}"
    return QAExample(
        question_id=qid,
        dataset="popqa",
        question=question,
        gold_answers=possible,
        subject_entity=subj,
        popularity=pop,
        metadata={"prop": row.get("prop", ""), "subj_id": row.get("subj_id", "")},
    )


def _normalize_sciq_row(row: dict[str, Any], idx: int) -> QAExample | None:
    """Open-ended SciQ: uses ONLY question and correct_answer (no distractors/support)."""
    question = str(row.get("question", "")).strip()
    ans = str(row.get("correct_answer", "")).strip()
    if not question or not ans:
        return None
    entity = _extract_fallback_entity(question)
    return QAExample(
        question_id=f"sciq_{idx:05d}",
        dataset="sciq",
        question=question,
        gold_answers=[ans],
        subject_entity=entity,
        popularity=None,
        metadata={},
    )


def load_hf_dataset_examples(
    dataset_name: str,
    datasets_config_path: Path | str = DEFAULT_REPO_ROOT / "config" / "datasets.yaml",
    max_examples: int | None = None,
    seed: int = 42,
    allow_download: bool = False,
    local_jsonl_dir: Path | str | None = None,
) -> list[QAExample]:
    """Load TriviaQA, PopQA, or SciQ from local JSONL or Hugging Face datasets.

    Fails loudly with clear instructions when files are missing and
    ``allow_download=False``.
    """
    name = dataset_name.lower()
    if local_jsonl_dir is not None:
        candidate = Path(local_jsonl_dir) / f"{name}.jsonl"
        if candidate.exists():
            items = load_jsonl_examples(candidate)
            return items[:max_examples] if max_examples is not None else items

    if not allow_download:
        raise DatasetLoadError(
            f"Dataset '{name}' is not present locally and allow_download=False. "
            f"Pass allow_download=True on Colab/Kaggle or place normalized JSONL at "
            f"<local_jsonl_dir>/{name}.jsonl.\n"
            f"Download reference: config/datasets.yaml ({name})."
        )

    all_cfg = load_yaml_config(datasets_config_path)["datasets"]
    if name not in all_cfg:
        raise DatasetLoadError(f"Unknown dataset '{name}'. Expected one of {sorted(all_cfg.keys())}.")
    dcfg = all_cfg[name]
    limit = int(max_examples if max_examples is not None else dcfg.get("max_per_dataset", 1200))

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise DatasetLoadError("The `datasets` package is required to download HF datasets.") from exc

    collected: list[QAExample] = []
    normalizers = {
        "triviaqa": _normalize_triviaqa_row,
        "popqa": _normalize_popqa_row,
        "sciq": _normalize_sciq_row,
    }
    norm_fn = normalizers[name]

    try:
        for split in dcfg["splits"]:
            ds = load_dataset(dcfg["hf_id"], dcfg.get("hf_config"), split=split)
            for idx, row in enumerate(ds):
                ex = norm_fn(dict(row), len(collected) + idx)
                if ex is not None:
                    collected.append(ex)
                if len(collected) >= limit * 2:
                    break
            if len(collected) >= limit * 2:
                break
    except Exception as exc:
        msg = str(exc).lower()
        if any(k in msg for k in ("gated", "401", "403", "unauthorized", "license")):
            raise DatasetLoadError(
                f"[H1] Dataset '{dcfg['hf_id']}' requires HF login/license acceptance: {exc}"
            ) from exc
        raise DatasetLoadError(f"Failed to download dataset '{dcfg['hf_id']}': {exc}") from exc

    rng = random.Random(seed)
    rng.shuffle(collected)
    return collected[:limit]


def load_all_datasets(
    cfg: dict[str, Any],
    allow_download: bool = False,
    local_jsonl_dir: Path | str | None = None,
) -> list[QAExample]:
    """Load all configured datasets according to cfg['datasets_mode']."""
    mode = str(cfg.get("datasets_mode", "tiny_synthetic"))
    n_per = int(cfg.get("n_per_dataset", 40))
    seed = int(cfg.get("split", {}).get("seed", 42))
    if mode == "tiny_synthetic":
        return load_tiny_synthetic_datasets(seed=seed, n_per_dataset=n_per)
    if mode == "huggingface":
        out: list[QAExample] = []
        for ds_name in ("triviaqa", "popqa", "sciq"):
            out.extend(
                load_hf_dataset_examples(
                    ds_name,
                    max_examples=n_per,
                    seed=seed,
                    allow_download=allow_download,
                    local_jsonl_dir=local_jsonl_dir,
                )
            )
        return out
    raise DatasetLoadError(f"Unsupported datasets_mode: {mode!r}")


def load_tiny_synthetic_datasets(seed: int = 0, n_per_dataset: int = 40) -> list[QAExample]:
    """Build deterministic offline synthetic QA examples across 3 domains.

    Uses TinyTokenizer vocabulary words and realistic entity names. Includes
    a few repeated entities within domains to exercise entity-grouped splitting,
    and zero leakage tricks (gold answers are strictly factual synthetic labels).
    """
    rng = random.Random(seed)
    capitals = [
        ("france", "paris"), ("england", "london"), ("japan", "tokyo"),
        ("germany", "berlin"), ("italy", "rome"), ("spain", "madrid"),
        ("egypt", "cairo"), ("india", "delhi"),
    ]
    elements = [
        ("gold", "79", "solid"), ("silver", "47", "solid"), ("iron", "26", "solid"),
        ("carbon", "6", "solid"), ("oxygen", "8", "gas"), ("hydrogen", "1", "gas"),
        ("helium", "2", "gas"), ("water", "10", "liquid"),
    ]
    people = [
        ("newton", "scientist", "england"), ("einstein", "scientist", "germany"),
        ("curie", "scientist", "france"), ("darwin", "scientist", "england"),
        ("galileo", "scientist", "italy"), ("tesla", "scientist", "germany"),
        ("author", "poet", "france"), ("painter", "artist", "spain"),
        ("actor", "singer", "india"), ("doctor", "teacher", "japan"),
        ("pilot", "chef", "italy"), ("politician", "leader", "egypt"),
    ]
    planets = ["earth", "mars", "venus", "jupiter", "saturn", "sun", "moon"]
    concepts = ["cell", "atom", "energy", "light", "heat", "sound", "mass", "speed", "time", "acid", "base"]

    examples: list[QAExample] = []

    # TriviaQA synthetic
    for i in range(n_per_dataset):
        if i % 2 == 0:
            country, cap = capitals[i % len(capitals)]
            q = f"What is the capital city of {country} {i % 3} ?"
            examples.append(
                QAExample(
                    question_id=f"tiny_trivia_{i:03d}",
                    dataset="triviaqa",
                    question=q,
                    gold_answers=[cap, f"{cap} city"],
                    subject_entity=f"{country}_{i // 2}",
                    popularity=None,
                )
            )
        else:
            person, occ, country = people[i % len(people)]
            q = f"Which country is {person} from in {i % 4} ?"
            examples.append(
                QAExample(
                    question_id=f"tiny_trivia_{i:03d}",
                    dataset="triviaqa",
                    question=q,
                    gold_answers=[country],
                    subject_entity=f"{person}_{i // 2}",
                    popularity=None,
                )
            )

    # PopQA synthetic (includes entity popularity s_pop)
    for i in range(n_per_dataset):
        person, occ, country = people[i % len(people)]
        pop = float(rng.randint(50, 50000))
        q = f"What is the occupation of {person} {i} ?"
        examples.append(
            QAExample(
                question_id=f"tiny_popqa_{i:03d}",
                dataset="popqa",
                question=q,
                gold_answers=[occ, country],
                subject_entity=f"pop_{person}_{i}",
                popularity=pop,
                metadata={"prop": "occupation"},
            )
        )

    # SciQ synthetic (open-ended science QA)
    for i in range(n_per_dataset):
        if i % 2 == 0:
            elem, num, state = elements[i % len(elements)]
            q = f"What is the atomic number of {elem} {i} ?"
            examples.append(
                QAExample(
                    question_id=f"tiny_sciq_{i:03d}",
                    dataset="sciq",
                    question=q,
                    gold_answers=[num, state],
                    subject_entity=f"elem_{elem}_{i}",
                    popularity=None,
                )
            )
        else:
            planet = planets[i % len(planets)]
            concept = concepts[i % len(concepts)]
            q = f"Which planet has {concept} in science {i} ?"
            examples.append(
                QAExample(
                    question_id=f"tiny_sciq_{i:03d}",
                    dataset="sciq",
                    question=q,
                    gold_answers=[planet, concept],
                    subject_entity=f"sci_{planet}_{concept}_{i}",
                    popularity=None,
                )
            )

    return examples
