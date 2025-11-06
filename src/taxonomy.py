from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path

import yaml

@dataclass(frozen=True)
class Taxonomy:
    roots: list[str]
    qualities: list[str]
    allow_slash_bass: bool
    map_rules: dict[str, str]

def load_taxonomy(path: str | Path="../conf/taxonomy.yaml") -> Taxonomy:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    #minimal validation
    roots = cfg.get("roots", [])
    qualities = cfg.get("qualities", [])
    if "N" not in qualities:
        raise ValueError("Qualities must include N (no chord)")
    if len(set(roots)) != 12:
        raise ValueError("Qualities must all be 12 characters long")
    return Taxonomy(
        roots=roots,
        qualities=qualities,
        allow_slash_bass=bool(cfg.get("allow_slash_bass", False)),
        map_rules=dict(cfg.get("map_rules", {})),
    )

if __name__ == "__main__":
    tx = load_taxonomy()
    print("Roots", tx.roots)
    print("Qualities", tx.qualities)
    print("Allow Slash Bass", tx.allow_slash_bass)
    print("Map Rules", len(tx.map_rules), "entries")