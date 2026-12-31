"""Check the curated result/figure copies against the original evidence hashes."""
from pathlib import Path
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "results/original_evidence_manifest.json"
EXPECTED_MANIFEST_SHA256 = "07f5e16495d07241600dffab93241871a4ca3141faa5d60c4bc6ba41d44ebead"

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    if digest(MANIFEST) != EXPECTED_MANIFEST_SHA256:
        raise SystemExit("Original evidence manifest hash mismatch.")
    entries = json.loads(MANIFEST.read_text(encoding="utf-8"))["files"]
    expected = {}
    for f in entries:
        src = Path(f["path"])
        if src.suffix == ".pdf":
            target = ROOT / "figures" / src.name
        elif len(src.parts) == 1 and src.suffix in {".csv", ".json", ".txt"}:
            target = ROOT / "results" / src.name
        else:
            continue
        if target in expected:
            raise SystemExit(f"Duplicate target: {target}")
        expected[target] = f
    if len(expected) != 25:
        raise SystemExit("Unexpected curated file count.")
    failures = []
    for path, info in sorted(expected.items()):
        if not path.is_file() or path.stat().st_size != info["bytes"] or digest(path) != info["sha256"]:
            failures.append(str(path.relative_to(ROOT)))
    if failures:
        raise SystemExit("Missing or changed files:\n" + "\n".join(failures))
    print("PASS: original manifest and all 25 curated files (15 aggregate + 10 PDF figures).")
    print("This verifies file identity, not independent experimental validity.")

if __name__ == "__main__":
    main()
