#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

ANDROID_SDK="${ANDROID_HOME:-${ANDROID_SDK_ROOT:-$HOME/Library/Android/sdk}}"
if [[ ! -d "$ANDROID_SDK" ]]; then
  echo "Android SDK not found at: $ANDROID_SDK" >&2
  exit 1
fi

NDK_DIR="${ANDROID_NDK_HOME:-}"
if [[ -z "$NDK_DIR" ]]; then
  for ver in 27.0.12077973 28.2.13676358; do
    if [[ -d "$ANDROID_SDK/ndk/$ver" ]]; then
      NDK_DIR="$ANDROID_SDK/ndk/$ver"
      break
    fi
  done
fi
if [[ -z "$NDK_DIR" || ! -d "$NDK_DIR" ]]; then
  NDK_DIR="$(find "$ANDROID_SDK/ndk" -maxdepth 1 -mindepth 1 -type d | sort -V | tail -n 1 || true)"
fi
if [[ -z "$NDK_DIR" || ! -d "$NDK_DIR" ]]; then
  echo "Android NDK not found under $ANDROID_SDK/ndk" >&2
  exit 1
fi

HOST_TAG=""
for tag in darwin-arm64 darwin-x86_64 linux-x86_64; do
  if [[ -d "$NDK_DIR/toolchains/llvm/prebuilt/$tag/bin" ]]; then
    HOST_TAG="$tag"
    break
  fi
done
if [[ -z "$HOST_TAG" ]]; then
  echo "NDK LLVM prebuilt toolchain not found in $NDK_DIR" >&2
  exit 1
fi

TOOLCHAIN="$NDK_DIR/toolchains/llvm/prebuilt/$HOST_TAG/bin"
API_LEVEL="${ANDROID_API_LEVEL:-26}"

export CC_aarch64_linux_android="$TOOLCHAIN/aarch64-linux-android${API_LEVEL}-clang"
export CXX_aarch64_linux_android="$TOOLCHAIN/aarch64-linux-android${API_LEVEL}-clang++"
export AR_aarch64_linux_android="$TOOLCHAIN/llvm-ar"
export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="$CC_aarch64_linux_android"

export CC_x86_64_linux_android="$TOOLCHAIN/x86_64-linux-android${API_LEVEL}-clang"
export CXX_x86_64_linux_android="$TOOLCHAIN/x86_64-linux-android${API_LEVEL}-clang++"
export AR_x86_64_linux_android="$TOOLCHAIN/llvm-ar"
export CARGO_TARGET_X86_64_LINUX_ANDROID_LINKER="$CC_x86_64_linux_android"

# 16 KiB pages (Android 15 and later); the list of addresses to adjust at start packed (Android 6 and
# later understand it).
LINK="-C link-arg=-Wl,-z,max-page-size=16384 -C link-arg=-Wl,--pack-dyn-relocs=android"
export CARGO_TARGET_AARCH64_LINUX_ANDROID_RUSTFLAGS="${CARGO_TARGET_AARCH64_LINUX_ANDROID_RUSTFLAGS:-} $LINK"
export CARGO_TARGET_X86_64_LINUX_ANDROID_RUSTFLAGS="${CARGO_TARGET_X86_64_LINUX_ANDROID_RUSTFLAGS:-} $LINK"

echo "Building uulan-mobile-ffi for Android (NDK: $NDK_DIR, API $API_LEVEL)..."
# The crate is a Rust library (the Mac app links it as one); the shared object is asked for here.
for target in aarch64-linux-android x86_64-linux-android; do
  cargo rustc --release -p uulan-mobile-ffi --lib --target "$target" --crate-type cdylib
done

JNILIBS="$ROOT/mobile/android/app/src/main/jniLibs"
mkdir -p "$JNILIBS/arm64-v8a" "$JNILIBS/x86_64"
cp -f "$ROOT/target/aarch64-linux-android/release/libuulan_mobile.so" "$JNILIBS/arm64-v8a/libuulan_mobile.so"
cp -f "$ROOT/target/x86_64-linux-android/release/libuulan_mobile.so" "$JNILIBS/x86_64/libuulan_mobile.so"

ls -lh "$JNILIBS/arm64-v8a/libuulan_mobile.so" "$JNILIBS/x86_64/libuulan_mobile.so"
echo "Android FFI build complete."
