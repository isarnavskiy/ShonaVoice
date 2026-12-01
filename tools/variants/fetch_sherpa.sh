#!/usr/bin/env bash
# Puts libsherpa-onnx-jni.so (sherpa-onnx v1.12.29, ONNX Runtime linked statically) into the test
# build's jniLibs. Piper voices and GigaAM run through it; the Kotlin API in
# app/src/main/java/com/k2fsa/sherpa/onnx must come from the same version.
# Static linking keeps sherpa's ONNX Runtime 1.17 separate from the app's ONNX Runtime 1.22.
set -euo pipefail
VERSION=v1.12.29
ASSET="sherpa-onnx-$VERSION-android-static-link-onnxruntime.tar.bz2"
DEST="$(cd "$(dirname "$0")/../.." && pwd)/app/src/debug/jniLibs/arm64-v8a"
WORK="$(mktemp -d)"
cd "$WORK"
if command -v gh > /dev/null && [ -n "${GH_TOKEN:-}" ]; then
  gh release download "$VERSION" --repo k2-fsa/sherpa-onnx --pattern "$ASSET"
else
  curl -fsSL -o "$ASSET" "https://github.com/k2-fsa/sherpa-onnx/releases/download/$VERSION/$ASSET"
fi
tar xjf "$ASSET"
LIB="$(find . -path '*arm64-v8a*' -name 'libsherpa-onnx-jni.so' | head -1)"
[ -n "$LIB" ] || { echo "libsherpa-onnx-jni.so not found in $ASSET"; exit 1; }
echo "NEEDED entries:"
readelf -d "$LIB" | grep NEEDED
if readelf -d "$LIB" | grep NEEDED | grep -q onnxruntime; then
  echo "This build links ONNX Runtime dynamically; it would clash with the app's runtime."
  exit 1
fi
mkdir -p "$DEST"
cp "$LIB" "$DEST/"
sha256sum "$DEST/libsherpa-onnx-jni.so"
ls -la "$DEST"
rm -rf "$WORK"
