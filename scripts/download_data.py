"""Download all M0 data, pinned to revisions, and write data/MANIFEST.json (PLAN-M0 T3).

Usage: uv run python scripts/download_data.py
Re-running is safe; the manifest has no timestamps, so an unchanged download gives an identical file.
"""
import hashlib
import json
from pathlib import Path

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"

SOURCES = [
    {
        "name": "ragturk",
        "repo_id": "metunlp/ragturk",
        "repo_type": "dataset",
        "revision": "86d35335d01b30869ab8eb392e380921fa1e2185",
        "allow_patterns": ["formal_5k/dataset/json/*.json"],
        "license": "cc-by-nc-sa-4.0",
    },
    {
        "name": "mevzuat",
        "repo_id": "hasankursun/turkish-legislation-corpus",
        "repo_type": "dataset",
        "revision": "ea8d51f82047a25ffc547ae1aaaa08b077d70a9d",
        "allow_patterns": ["turkish_legislation_cleaned.jsonl"],
        "license": "cc-by-4.0",
    },
    {
        "name": "tokenizer",
        "repo_id": "Qwen/Qwen3-4B",
        "repo_type": "model",
        "revision": "1cfa9a7208912126459214e8b04321603b3df60c",
        "allow_patterns": ["tokenizer.json"],
        "license": "apache-2.0",
    },
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    manifest = []
    for src in SOURCES:
        dest = RAW / src["name"]
        snapshot_download(
            repo_id=src["repo_id"],
            repo_type=src["repo_type"],
            revision=src["revision"],
            allow_patterns=src["allow_patterns"],
            local_dir=dest,
        )
        files = sorted(
            p for p in dest.rglob("*") if p.is_file() and ".cache" not in p.relative_to(dest).parts
        )
        entry = {
            **{k: src[k] for k in ("name", "repo_id", "repo_type", "revision", "license")},
            "n_files": len(files),
            "total_bytes": sum(p.stat().st_size for p in files),
            "files": {p.relative_to(dest).as_posix(): sha256(p) for p in files},
        }
        manifest.append(entry)
        print(f"{src['name']}: {entry['n_files']} files, {entry['total_bytes'] / 1e6:.1f} MB")
    out = ROOT / "data" / "MANIFEST.json"
    out.write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
