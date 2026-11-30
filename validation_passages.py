"""Select reproducible text panels and audit later-course excerpts against training."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path


LATER = ("extension", "papers", "domain", "curriculum")
MANIFEST = Path("research/later-corpora-panel.json")


def candidates(directories):
    groups = defaultdict(list)
    for directory in directories:
        with Path("data", directory, "documents.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                family = row["family"]
                if row["split"] != "val" or (directory == "specialist" and family not in ("EuropePMC", "calculated")):
                    continue
                text = row["text"].encode("utf-8")[:512].decode("utf-8", errors="ignore")
                source_id = hashlib.sha256(row["source"].encode()).hexdigest()
                group = f"{directory}/{family}" if directory in LATER else family
                groups[group].append((source_id, text))
    return groups


def digest(items):
    encoded = json.dumps(items, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def passages(later_corpora=False):
    if not later_corpora:
        groups = candidates(("stage1", "specialist"))
        return [(g, k, t) for g in sorted(groups) for k, t in sorted(groups[g])[:100]]
    freeze = json.loads(MANIFEST.read_bytes())
    groups = {g: dict(entries) for g, entries in candidates(LATER).items()}
    chosen = [(g, k, groups[g][k]) for g, k in freeze["source_ids"]]
    if digest(chosen) != freeze["panel_sha256"]:
        raise ValueError("Later-course validation texts differ from the frozen panel")
    return chosen


def freeze_later():
    import ahocorasick
    from corpus import norm

    groups = candidates(LATER)
    needles = ahocorasick.Automaton()
    for rows in groups.values():
        for _, text in rows:
            normalized = norm(text)
            if normalized:
                # The byte cutoff may leave a partial final word.
                needles.add_word(" " + normalized, normalized)
    needles.make_automaton()
    exposed = set()
    train_count = 0
    for directory in ("stage1", "specialist", *LATER):
        with Path("data", directory, "documents.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                item = json.loads(line)
                if item["split"] == "train":
                    train_count += 1
                    exposed.update(key for _, key in needles.iter(" " + norm(item["text"]) + " "))
    primary = {norm(t) for _, _, t in passages()}
    used = set()
    selected = []
    initial_matches = 0
    for group, rows in sorted(groups.items()):
        ordered = sorted(rows)
        initial_matches += sum(norm(t) in exposed for _, t in ordered[:32])
        count = 0
        for key, text in ordered:
            value = norm(text)
            if not value or value in exposed or value in primary or value in used:
                continue
            selected.append((group, key, text))
            used.add(value)
            count += 1
            if count == 32:
                break
        if count != 32:
            raise ValueError(f"Only {count} eligible held-out passages for {group}")
    report = dict(protocol="supplementary-later-corpora-v1",
        registered_after="A and B primary benchmark results; all four training schedules already fixed",
        purpose="Distribution diagnostics outside the predeclared budget-knee comparison",
        sampling="32 eligible validation sources per snapshot and family, ascending source SHA-256; first at most 512 UTF-8 bytes ending on a character boundary",
        exclusion="NFKC, casefold, Unicode word normalization; match from a word boundary, allowing the last word to be partial at the byte cutoff. Exclude matches anywhere in training documents, primary-panel and within-panel duplicates",
        training_records_scanned=train_count, before_exclusion_matches_in_first_32_per_group=initial_matches,
        selected_overlaps_with_training=0, selected_overlaps_with_primary_panel=0, passages=len(selected),
        bytes=sum(len(t.encode("utf-8")) for _, _, t in selected), panel_sha256=digest(selected),
        families=dict(Counter(g for g, _, _ in selected)), source_ids=[(g, k) for g, k, _ in selected])
    MANIFEST.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    freeze_later()
