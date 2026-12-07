"""Prepare verified offline model assets for the Shona Voice Android build.

The app embeds Shona speech recognition (MMS-1B) and the EveryVoice Shona voice, listed in
tools/release-pack.json. They are extracted from a signed v1.0.x release APK, whose own index is
tools/source-pack-v1.0.4.json. NLLB 1.3B, GigaAM and Piper are downloaded by the app on first launch.
With --source-pack every file of the old release (including NLLB 600M) is extracted, for benchmarks.
"""
import argparse
import hashlib
import json
import os
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RELEASE_SIZES = {
    "e60e3d71952bec12bdd4ee8ec11a077d7f806c0537f2a1e58f09e41ecfb5134b": 1_678_283_957,
    "123c7722ee8cfbc1adf0775ef6e46afcc8207a3d1edc5b26c36be48b61ee3fd4": 1_715_381_351,
    "d61d415821620e9fba204cb668bd44e8d30390911a58040c3962b9bb17e64bdb": 1_715_381_351,
}
PREFIX = "assets/embedded_models/"
BUF_SIZE = 1024 * 1024


def stream_hash(stream, target=None):
    digest = hashlib.sha256()
    size = 0
    while chunk := stream.read(BUF_SIZE):
        digest.update(chunk)
        size += len(chunk)
        if target is not None:
            target.write(chunk)
    return size, digest.hexdigest()


def unpack(apk_path, output, full=False):
    size = apk_path.stat().st_size
    if size not in RELEASE_SIZES.values():
        raise ValueError("Unexpected APK size. Use the signed ShonaVoice-Offline.apk from v1.0.2, v1.0.3 or v1.0.4.")
    print("Checking release APK SHA-256...", flush=True)
    with apk_path.open("rb") as apk_file:
        if RELEASE_SIZES.get(stream_hash(apk_file)[1]) != size:
            raise ValueError("APK SHA-256 mismatch. Use the original signed v1.0.2, v1.0.3 or v1.0.4 release.")
        apk_file.seek(0)
        with zipfile.ZipFile(apk_file) as archive:
            source = (ROOT / "tools/source-pack-v1.0.4.json").read_bytes()
            if archive.read(PREFIX + "pack-v1.json") != source:
                raise ValueError("The model index differs from the checked-in release index.")
            index = source if full else (ROOT / "tools/release-pack.json").read_bytes()
            known = {(item["path"], item["bytes"], item["sha256"]) for item in json.loads(source)["files"]}
            records = json.loads(index)["files"]
            if any((item["path"], item["bytes"], item["sha256"]) not in known for item in records):
                raise ValueError("tools/release-pack.json lists a file that the release APK does not have.")
            output.mkdir(parents=True, exist_ok=True)
            # Files of an earlier index (NLLB 600M, MMS voices) must not end up in the new APK.
            wanted = {item["path"] for item in records} | {"pack-v1.json"}
            for old in sorted(output.rglob("*"), reverse=True):
                relative = old.relative_to(output).as_posix()
                if old.is_file() and relative not in wanted:
                    old.unlink()
                    print(f"Removed {relative}", flush=True)
                elif old.is_dir() and not any(old.iterdir()):
                    old.rmdir()
            for item in records:
                name = item["path"]
                info = archive.getinfo(PREFIX + name)
                expected = (item["bytes"], item["sha256"])
                if info.file_size != expected[0]:
                    raise ValueError(f"Incorrect size in APK for {name}")
                destination = output / name
                if destination.is_file() and destination.stat().st_size == expected[0]:
                    with destination.open("rb") as existing:
                        if stream_hash(existing) == expected:
                            print(f"Verified {name}", flush=True)
                            continue
                destination.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as temporary:
                    tmp = Path(temporary.name)
                    try:
                        with archive.open(info) as model:
                            if stream_hash(model, temporary) != expected:
                                raise ValueError(f"Model SHA-256 mismatch for {name}")
                        temporary.close()
                        os.replace(tmp, destination)
                    finally:
                        temporary.close()
                        tmp.unlink(missing_ok=True)
                print(f"Prepared {name}", flush=True)
            # Publish the index only after the entire pack validates. Gradle checks it again.
            with tempfile.NamedTemporaryFile(dir=output, delete=False) as temporary:
                tmp = Path(temporary.name)
                try:
                    temporary.write(index)
                    temporary.close()
                    os.replace(tmp, output / "pack-v1.json")
                finally:
                    temporary.close()
                    tmp.unlink(missing_ok=True)
            return len(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apk", type=Path, required=True, help="Path to a signed v1.0.2, v1.0.3 or v1.0.4 release APK")
    parser.add_argument("--source-pack", action="store_true",
                        help="Extract every model of the old release, including NLLB 600M (benchmarks only)")
    args = parser.parse_args()
    try:
        count = unpack(args.apk, ROOT / "model-assets/embedded_models", full=args.source_pack)
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as error:
        parser.exit(1, f"Error: {error}\n")
    print(f"All {count} model files are ready.")


if __name__ == "__main__":
    main()
