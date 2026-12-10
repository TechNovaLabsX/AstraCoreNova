# AstraCoreNova Android preview

This Android preview opens the existing web workspace in an app window. It needs internet to load assets and is not a Play Store release. Building and verifying the APK is distinct from testing installation and operation on Android.

Build on Linux with an Android SDK, Android build tools, a JDK and zip: run bash android/build.sh. Each build uses a fresh preview key; a differently signed preview will not install over an earlier preview. No production signing key is included.

## Preview 0.2

This preview uses a separate installation ID so it can coexist with preview 0.1 without deleting its browser-local history. It reserves space for Android system bars and the keyboard. The app opens the live workspace; history from a different installation is not automatically imported.
