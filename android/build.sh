#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
sdk="$(printenv ANDROID_SDK_ROOT || printenv ANDROID_HOME || true)"
test -n "$sdk"
tools="$(find "$sdk/build-tools" -mindepth 1 -maxdepth 1 -type d | sort -V | tail -n1)"
platform="$(find "$sdk/platforms" -mindepth 2 -maxdepth 2 -name android.jar | sort -V | tail -n1)"
test -x "$tools/aapt2" && test -x "$tools/d8" && test -f "$platform"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
mkdir -p "$tmp/classes" "$tmp/dex" "$root/android/out"
"$tools/aapt2" compile --dir "$root/android/res" -o "$tmp/resources.zip"
"$tools/aapt2" link --manifest "$root/android/AndroidManifest.xml" -I "$platform" -o "$tmp/resources.apk" "$tmp/resources.zip"
javac -encoding UTF-8 -source 8 -target 8 -cp "$platform" -d "$tmp/classes" "$root/android/src/io/technovalabsx/astracorenova/MainActivity.java"
jar cf "$tmp/classes.jar" -C "$tmp/classes" .
"$tools/d8" --release --min-api 26 --lib "$platform" --output "$tmp/dex" "$tmp/classes.jar"
(cd "$tmp/dex" && zip -q "$tmp/resources.apk" classes.dex)
"$tools/zipalign" -f 4 "$tmp/resources.apk" "$tmp/aligned.apk"
keytool -genkeypair -keystore "$tmp/preview.jks" -storetype PKCS12 -storepass android -keypass android -alias astra-preview -dname "CN=AstraCoreNova Preview" -keyalg RSA -validity 365 >/dev/null 2>&1
out="$root/android/out/AstraCoreNova-preview.apk"
"$tools/apksigner" sign --ks "$tmp/preview.jks" --ks-pass pass:android --ks-key-alias astra-preview --out "$out" "$tmp/aligned.apk"
"$tools/apksigner" verify --verbose "$out"
"$tools/aapt2" dump badging "$out" | grep -E '^(package:|application-label:|sdkVersion:|targetSdkVersion:)'
(cd "$root/android/out" && sha256sum AstraCoreNova-preview.apk > SHA256SUMS.txt)
