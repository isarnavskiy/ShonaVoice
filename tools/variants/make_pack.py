"""Describe one downloadable model pack for the test build's catalog.

    python tools/variants/make_pack.py OUT.json --id nllb-1.3b --kind translation --title "NLLB 1.3B" \
        --note "..." ASSET=LOCAL_FILE=APP_PATH[=UNZIP_DIR] ...

ASSET is the file name on the test-models release, APP_PATH is where the phone stores it below
its downloads folder, and UNZIP_DIR (optional) unpacks a zip there after verification. Packs
are appended to OUT.json, which the catalog job merges into catalog.json.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    parser.add_argument("--id", required=True)
    parser.add_argument("--kind", required=True)
    parser.add_argument("--title", required=True)
    parser.add_argument("--note", default="")
    parser.add_argument("--license", default="")
    parser.add_argument("--optional", action="store_true", help="downloaded only on request")
    parser.add_argument("files", nargs="+")
    args = parser.parse_args()
    repository = os.environ.get("GITHUB_REPOSITORY", "isarnavskiy/ShonaVoice")
    base = f"https://github.com/{repository}/releases/download/test-models/"
    files = []
    for spec in args.files:
        parts = spec.split("=")
        asset, local, path = parts[0], Path(parts[1]), parts[2]
        entry = {"path": path, "url": base + asset, "bytes": local.stat().st_size, "sha256": sha256(local)}
        if len(parts) > 3:
            entry["unzip"] = parts[3]
        files.append(entry)
    out = Path(args.out)
    packs = json.loads(out.read_text()) if out.is_file() else []
    packs = [p for p in packs if p["id"] != args.id]
    pack = {"id": args.id, "kind": args.kind, "title": args.title, "note": args.note, "license": args.license}
    if args.optional:
        pack["optional"] = True
    pack["files"] = files
    packs.append(pack)
    out.write_text(json.dumps(packs, ensure_ascii=False, indent=2) + "\n")
    print(f"{args.id}: {len(files)} files, {sum(f['bytes'] for f in files)} bytes")


if __name__ == "__main__":
    main()
