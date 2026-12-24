#!/usr/bin/env python3
"""Download, normalize, freeze, and verify HopRoute multi-hop benchmark datasets.

Builds disjoint `router_train` (600), `dev` (150), and `test` (450) splits across
MuSiQue, 2WikiMultihopQA, and HotpotQA, a shared deduplicated corpus with SHA-256
manifests, an optional AIR-Bench OOD drift slice, and an offline smoke fixture.

Splits (per dataset: MuSiQue, 2WikiMultihopQA, HotpotQA):
- router_train: 200 from official train split  -> 600 total
- dev:           50 from official validation    -> 150 total
- test:         150 from official validation    -> 450 total (disjoint from dev)

Key entry points: `main()`, `build_frozen_splits()`, `write_sample_fixture()`, `verify_manifest()`.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import random
import re
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypedDict, cast

from datasets import load_dataset
from pydantic import BaseModel, Field

DEFAULT_SEED = 42
PER_DATASET_COUNTS = {"router_train": 200, "dev": 50, "test": 150}


class DatasetSpec(TypedDict):
    hf_id: str
    config: str | None
    license: str


DATASET_SPECS: dict[str, DatasetSpec] = {
    "musique": {
        "hf_id": "dgslibisey/MuSiQue",
        "config": None,
        "license": "CC-BY-4.0",
    },
    "2wiki": {
        "hf_id": "framolfese/2WikiMultihopQA",
        "config": None,
        "license": "Apache-2.0",
    },
    "hotpotqa": {
        "hf_id": "hotpotqa/hotpot_qa",
        "config": "distractor",
        "license": "CC-BY-SA-4.0",
    },
}


class CorpusChunk(BaseModel):
    chunk_id: str
    title: str
    text: str
    source_datasets: list[str] = Field(default_factory=list)


class NormalizedQuestion(BaseModel):
    id: str
    dataset: str
    split: str
    question: str
    answer: str
    answer_aliases: list[str] = Field(default_factory=list)
    question_type: str
    hop_count: int
    gold_chunk_ids: list[str]
    evidences: list[list[str]] = Field(default_factory=list)


def normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def make_chunk_id(title: str, text: str) -> str:
    key = f"{normalize_ws(title).lower()}\n{normalize_ws(text)}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def cast_rows(rows: Iterable[Any]) -> list[dict[str, Any]]:
    return [cast(dict[str, Any], r) for r in rows]


class CorpusBuilder:
    def __init__(self) -> None:
        self._chunks: dict[str, CorpusChunk] = {}

    def add_paragraph(self, title: str, text: str, dataset_name: str) -> str:
        clean_title = normalize_ws(title)
        clean_text = normalize_ws(text)
        cid = make_chunk_id(clean_title, clean_text)
        if cid not in self._chunks:
            self._chunks[cid] = CorpusChunk(
                chunk_id=cid,
                title=clean_title,
                text=clean_text,
                source_datasets=[dataset_name],
            )
        elif dataset_name not in self._chunks[cid].source_datasets:
            self._chunks[cid].source_datasets.append(dataset_name)
        return cid

    def all_chunks(self) -> list[CorpusChunk]:
        return sorted(self._chunks.values(), key=lambda c: c.chunk_id)


def convert_musique_row(
    row: dict[str, Any], split_name: str, corpus: CorpusBuilder
) -> NormalizedQuestion:
    gold_ids: list[str] = []
    for para in row["paragraphs"]:
        cid = corpus.add_paragraph(para["title"], para["paragraph_text"], "musique")
        if para.get("is_supporting"):
            gold_ids.append(cid)

    decomp = row.get("question_decomposition") or []
    hop_count = len(decomp) if decomp else 2
    return NormalizedQuestion(
        id=f"musique::{row['id']}",
        dataset="musique",
        split=split_name,
        question=normalize_ws(row["question"]),
        answer=normalize_ws(row["answer"]),
        answer_aliases=[normalize_ws(a) for a in (row.get("answer_aliases") or [])],
        question_type=f"{hop_count}hop_musique",
        hop_count=hop_count,
        gold_chunk_ids=sorted(set(gold_ids)),
    )


def convert_hotpot_style_row(
    row: dict[str, Any], dataset_name: str, split_name: str, corpus: CorpusBuilder
) -> NormalizedQuestion:
    ctx = row["context"]
    titles: list[str] = ctx["title"]
    sentences_list: list[list[str]] = ctx["sentences"]
    supporting_titles = set(row["supporting_facts"]["title"])

    gold_ids: list[str] = []
    for title, sents in zip(titles, sentences_list, strict=True):
        paragraph_text = " ".join(sents)
        cid = corpus.add_paragraph(title, paragraph_text, dataset_name)
        if title in supporting_titles:
            gold_ids.append(cid)

    q_type = str(row.get("type") or "bridge")
    hop_count = max(2, len(gold_ids))
    evidences = [list(e) for e in (row.get("evidences") or [])]

    return NormalizedQuestion(
        id=f"{dataset_name}::{row['id']}",
        dataset=dataset_name,
        split=split_name,
        question=normalize_ws(row["question"]),
        answer=normalize_ws(row["answer"]),
        question_type=q_type,
        hop_count=hop_count,
        gold_chunk_ids=sorted(set(gold_ids)),
        evidences=evidences,
    )


def sample_musique_indices(ds_split: Any, count: int, rng: random.Random) -> list[int]:
    """Stratify MuSiQue by hop count using lightweight metadata columns only."""
    meta = ds_split.select_columns(["answerable", "question_decomposition"])
    buckets: dict[int, list[int]] = defaultdict(list)
    for idx, row in enumerate(meta):
        if not row.get("answerable", True):
            continue
        hops = len(row.get("question_decomposition") or []) or 2
        buckets[hops].append(idx)

    for bucket in buckets.values():
        rng.shuffle(bucket)

    hop_keys = sorted(buckets.keys())
    per_bucket = count // len(hop_keys)
    selected: list[int] = []
    leftovers: list[int] = []

    for h in hop_keys:
        take = buckets[h][:per_bucket]
        selected.extend(take)
        leftovers.extend(buckets[h][per_bucket:])

    if len(selected) < count:
        rng.shuffle(leftovers)
        selected.extend(leftovers[: count - len(selected)])

    rng.shuffle(selected)
    return selected[:count]


def write_jsonl(path: Path, items: Sequence[BaseModel | Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for item in items:
            line = item.model_dump_json() if isinstance(item, BaseModel) else json.dumps(item)
            f.write(line + "\n")


def write_sample_fixture(sample_dir: Path) -> None:
    """Create a deterministic offline smoke fixture (no HF download required)."""
    corpus = CorpusBuilder()
    docs = [
        (
            "Helios Robotics",
            "Helios Robotics was founded in 2018 in Waterloo by Nadia Vance.",
        ),
        (
            "Nadia Vance",
            "Nadia Vance earned her doctorate in control systems at McGill University.",
        ),
        (
            "McGill University",
            "McGill University is a public research university located in Montreal.",
        ),
        (
            "Apex Semiconductor",
            "Apex Semiconductor supplies custom silicon wafers to Helios Robotics.",
        ),
        (
            "Vortex Logistics",
            "Vortex Logistics is headquartered in Rotterdam and ships maritime freight.",
        ),
        (
            "Boreal Grid",
            "Boreal Grid operates hydroelectric substations across northern Ontario.",
        ),
    ]
    cids = {title: corpus.add_paragraph(title, text, "sample") for title, text in docs}

    questions = [
        NormalizedQuestion(
            id="sample::q1_single",
            dataset="sample",
            split="sample",
            question="Where is Vortex Logistics headquartered?",
            answer="Rotterdam",
            question_type="single_hop",
            hop_count=1,
            gold_chunk_ids=[cids["Vortex Logistics"]],
        ),
        NormalizedQuestion(
            id="sample::q2_single",
            dataset="sample",
            split="sample",
            question="Which company supplies custom silicon wafers to Helios Robotics?",
            answer="Apex Semiconductor",
            question_type="single_hop",
            hop_count=1,
            gold_chunk_ids=[cids["Apex Semiconductor"]],
        ),
        NormalizedQuestion(
            id="sample::q3_two_hop",
            dataset="sample",
            split="sample",
            question="Where did the founder of Helios Robotics earn her doctorate?",
            answer="McGill University",
            question_type="bridge",
            hop_count=2,
            gold_chunk_ids=sorted([cids["Helios Robotics"], cids["Nadia Vance"]]),
        ),
        NormalizedQuestion(
            id="sample::q4_three_hop",
            dataset="sample",
            split="sample",
            question="In which city is the university attended "
            "by the founder of Helios Robotics located?",
            answer="Montreal",
            question_type="3hop_sample",
            hop_count=3,
            gold_chunk_ids=sorted(
                [cids["Helios Robotics"], cids["Nadia Vance"], cids["McGill University"]]
            ),
        ),
    ]

    write_jsonl(sample_dir / "corpus.jsonl", corpus.all_chunks())
    write_jsonl(sample_dir / "questions.jsonl", questions)
    print(
        f"[sample] Wrote {len(corpus.all_chunks())} "
        f"chunks and {len(questions)} questions to {sample_dir}"
    )


def prepare_drift_slice(output_dir: Path, seed: int, count: int = 100) -> Path:
    ds = load_dataset(
        "AIR-Bench/qa_news_en",
        data_files={"test": "AIR-Bench_24.04/default/test_queries.jsonl"},
        split="test",
    )
    indices = list(range(len(ds)))
    rng = random.Random(seed)
    rng.shuffle(indices)
    picked = cast_rows(ds.select(indices[:count]))
    rows = [
        {
            "id": f"airbench_news::{r.get('qid') or r.get('id') or idx}",
            "dataset": "AIR-Bench/qa_news_en",
            "question": normalize_ws(str(r.get("text") or r.get("query") or r.get("question", ""))),
        }
        for idx, r in enumerate(picked)
    ]
    out_path = output_dir / "drift_ood.jsonl"
    write_jsonl(out_path, rows)
    print(f"[drift] Wrote {len(rows)} OOD queries to {out_path}")
    return out_path


def verify_manifest(output_dir: Path) -> int:
    manifest_path = output_dir / "manifest.json"
    if not manifest_path.exists():
        print(f"ERROR: Manifest not found at {manifest_path}")
        return 1

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    ok = True
    for rel_name, meta in manifest["files"].items():
        fpath = output_dir / rel_name
        if not fpath.exists():
            print(f"MISSING: {fpath}")
            ok = False
            continue
        actual = file_sha256(fpath)
        if actual != meta["sha256"]:
            print(f"MISMATCH: {fpath} (expected {meta['sha256']}, got {actual})")
            ok = False
        else:
            print(f"OK: {rel_name} ({meta['rows']} rows, sha256={actual[:12]}...)")
    return 0 if ok else 1


def build_frozen_splits(output_dir: Path, seed: int, with_drift: bool) -> None:
    rng = random.Random(seed)
    corpus = CorpusBuilder()
    splits: dict[str, list[NormalizedQuestion]] = {"router_train": [], "dev": [], "test": []}

    # 1. MuSiQue (stratified 2/3/4 hops, zero full-split materialization)
    print("Loading dgslibisey/MuSiQue...")
    musique = load_dataset("dgslibisey/MuSiQue")
    m_train_idx = sample_musique_indices(musique["train"], PER_DATASET_COUNTS["router_train"], rng)
    m_val_idx = sample_musique_indices(
        musique["validation"],
        PER_DATASET_COUNTS["dev"] + PER_DATASET_COUNTS["test"],
        rng,
    )
    m_dev_idx = m_val_idx[: PER_DATASET_COUNTS["dev"]]
    m_test_idx = m_val_idx[PER_DATASET_COUNTS["dev"] :]

    for split_name, idx_list, src in [
        ("router_train", m_train_idx, musique["train"]),
        ("dev", m_dev_idx, musique["validation"]),
        ("test", m_test_idx, musique["validation"]),
    ]:
        for row in cast_rows(src.select(idx_list)):
            splits[split_name].append(convert_musique_row(row, split_name, corpus))

    del musique
    gc.collect()

    # 2. 2WikiMultihopQA & HotpotQA (shuffle integer indices, select only needed rows)
    for name in ("2wiki", "hotpotqa"):
        spec = DATASET_SPECS[name]
        print(f"Loading {spec['hf_id']} (config={spec['config']})...")
        ds = load_dataset(spec["hf_id"], spec["config"])

        train_idx = list(range(len(ds["train"])))
        val_idx = list(range(len(ds["validation"])))
        rng.shuffle(train_idx)
        rng.shuffle(val_idx)

        dev_n = PER_DATASET_COUNTS["dev"]
        test_n = PER_DATASET_COUNTS["test"]

        for split_name, idx_list, src in [
            ("router_train", train_idx[: PER_DATASET_COUNTS["router_train"]], ds["train"]),
            ("dev", val_idx[:dev_n], ds["validation"]),
            ("test", val_idx[dev_n : dev_n + test_n], ds["validation"]),
        ]:
            for row in cast_rows(src.select(idx_list)):
                splits[split_name].append(convert_hotpot_style_row(row, name, split_name, corpus))

        del ds
        gc.collect()

    # Sanity check: zero ID overlap between splits
    train_ids = {q.id for q in splits["router_train"]}
    dev_ids = {q.id for q in splits["dev"]}
    test_ids = {q.id for q in splits["test"]}
    assert not (train_ids & dev_ids)
    assert not (train_ids & test_ids)
    assert not (dev_ids & test_ids)

    written_files: dict[str, dict[str, Any]] = {}
    for split_name, items in splits.items():
        out_path = output_dir / f"{split_name}.jsonl"
        write_jsonl(out_path, items)
        written_files[out_path.name] = {
            "rows": len(items),
            "sha256": file_sha256(out_path),
        }

    chunks = corpus.all_chunks()
    corpus_path = output_dir / "corpus.jsonl"
    write_jsonl(corpus_path, chunks)
    written_files[corpus_path.name] = {
        "rows": len(chunks),
        "sha256": file_sha256(corpus_path),
    }

    if with_drift:
        drift_path = prepare_drift_slice(output_dir, seed=seed)
        written_files[drift_path.name] = {
            "rows": sum(1 for _ in drift_path.open(encoding="utf-8")),
            "sha256": file_sha256(drift_path),
        }

    manifest = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "seed": seed,
        "datasets": DATASET_SPECS,
        "per_dataset_counts": PER_DATASET_COUNTS,
        "files": written_files,
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Done! Frozen splits + {len(chunks)} deduplicated chunks written to {output_dir}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare frozen HopRoute dataset splits.")
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--sample-dir", type=Path, default=Path("data/sample"))
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--with-drift", action="store_true")
    parser.add_argument("--sample-only", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()

    if args.verify:
        return verify_manifest(args.output_dir)

    write_sample_fixture(args.sample_dir)
    if not args.sample_only:
        build_frozen_splits(args.output_dir, seed=args.seed, with_drift=args.with_drift)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
