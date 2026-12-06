# Windows offline preview release (developer guide)

This source is based on `v0.2.1-desktop-preview.1` (`bc6b67bd4d560432f0542ab999fa951b295a0f72`), not on the newer upstream v0.2.2. The proposed release tag is `v0.3.0-desktop-preview.1` and is a prerelease. The Builder application version is 0.3.0. This is the fork's desktop Builder version, not a claim of incorporating newer upstream recompilation changes. Do not mix the former default-distribution WSL backend or its old mock tests into the private backend without reviewing the interfaces.

## Build the image (developer only)

On an x64 Windows machine with working WSL2 and Python 3.13+, run:

```powershell
py scripts/prepare_private_wsl_image.py --out Z:\orbitals-image --work Z:\orbitals-image-factory
```

This creates a dedicated Ubuntu 24.04 factory distribution. It downloads an official image, checks the published digest, installs packages, verifies the pinned Python Zstandard wheel, and exports only the factory. The factory uses an unprivileged user for builds. The developer needs internet access to prepare the image. Never export your personal Ubuntu, Docker or Podman distribution. The factory script may need `--resume-factory` if resuming its own marked factory. Inspect any existing factory before using this option. The apt inputs are rolling updates, so record the actual image digest and package versions; identical rebuild bytes are not guaranteed.

The already-prepared clean image can instead be used with its checksum and `factory-packages.txt` from the developer's image factory. The packaged runtime does not need the factory distribution. Do not place image, SDK, generated games, keys, cover/logo assets or build caches in Git.

## Packaging

Install Pillow and `lief==0.17.6` in a developer Python environment. The packaging command stages the source and obtains the pinned Windows runtime dependencies; it verifies both the SDK and the root filesystem digest. Supply the actual paths from your factory:

```powershell
python scripts/make_windows_builder.py --rootfs Z:\orbitals-image\wsl-rootfs.tar --rootfs-sha256 Z:\orbitals-image\wsl-rootfs.tar.sha256 --package-manifest Z:\orbitals-image\wsl-rootfs-packages.txt --out Z:\releases\PS5OrbitalsBuilder-v0.3.0-desktop-preview.1-windows-x64-offline.zip
```

Use `--sdk-archive` to supply the previously downloaded, verified kit archive instead of downloading it. The `.sha256` sidecar is generated automatically. Keep the staging checkout clean. The packager must not be pointed at the user's game output or modified personal Linux filesystem.

**Redistribution review:** Before uploading any ZIP, verify the PS5 SDK and all bundled runtime packages are redistributable, preserve their notices and provide corresponding source or other required materials under the applicable licenses. The package inventory is a starting point, not a license audit or a source offer. Review the Ubuntu base-image distribution terms, Microsoft .NET packages, the Zstandard wheel, all bundled SDK contents and existing project notices. Preserve the SwitchRecomp startup attribution and `NOTICE.txt`. Do not distribute copyrighted game files, keys, artwork or generated shaders.

## Acceptance gates

- Run the new `tests/test_private_windows_backend.py` on Windows and Linux; run the full original pytest suites on both. Some existing Windows tests mock the old direct build and synchronous readiness paths; update those tests rather than suppress them. The 14 earlier Windows failures were not resolved merely by introducing the private image.
- On a fresh extraction of the resulting archive, launch the actual EXE, clear the SDK field, verify the dedicated WSL distro and check that another default distro is unaffected. Test missing WSL2 and error messages.
- Test artwork responsiveness and the measured extraction/analysis/compilation/shader bars. Test keep/discard and resume, including protecting a previous package. Run a complete build offline with a legally owned game, verify the resulting UFS2 filesystem, and test deployment and console gameplay.
- A machine without the WSL2 engine may need OS setup and reboot. Test that scenario separately. Do not advertise fully automatic Windows feature installation: this version does not implement it.
- Record results against the final source commit and ZIP SHA-256. Until these gates and redistribution review are complete, keep the GitHub release as a **draft prerelease**.

## Automatic Windows previews on the fork

Each push to `main` runs the host test suite. After it passes, a Windows runner packages the pushed source with the verified offline tools from the original 0.3.0 release. Changes to the WSL image or SDK require a separately verified baseline.

The workflow run number supplies the patch number in `v0.3.N-desktop-preview.1`. Retrying the same run keeps its version. The runner checks the ZIP checksum, loads Qt with the bundled interpreter and runs the launcher before publishing the ZIP and SHA-256 file. Each release lists the commit subjects since the previous preview. Download the Windows ZIP from the fork’s Releases page, extract it, and open **PS5 Orbitals Builder.exe**.
