# Orbitals PS5-Port (`PPSA99201`)

[![License: GPL-3.0-or-later](https://img.shields.io/badge/License-GPL--3.0--or--later-blue.svg)](LICENSE)
[![Target: PlayStation 5 (RADV NAVI21)](https://img.shields.io/badge/Target-PS5%20Fat%2FSlim%20(RADV%20NAVI21)-00439C.svg)](docs/ps5_vk_caps.json)
[![Format: ShadowMountPlus .ffpkg (UFS2)](https://img.shields.io/badge/Format-ShadowMountPlus%20.ffpkg%20(UFS2)-36c98e.svg)](builder/ffpkg.py)

> Unofficial native static recompilation port of ***Orbitals*** (Nintendo Switch 2) for **PlayStation 5 (Fat / Slim / Pro)** using AArch64→C static recompilation + Vulkan 1.3 (`RADV NAVI21`), built on **[OrbitalsPCRecomp](https://github.com/Dimi-Sama/OrbitalsPCRecomp)** and **SwitchRecomp**. Building the title requires a compatible PS5 homebrew SDK, host tools, and your own legally obtained game files. **This repository contains ZERO game files, keys, pre-translated shaders, or copyrighted artwork.**

[Open the Builder and prepare your files](#desktop-builder-quick-start) · [Package the Builder from source](#package-the-builder-from-source)

---

## Performance on PS5

- **Native 1080p & 1440p · Locked `30.00 FPS` (`60.0 FG2X` with 2× optical-flow Frame Generation)** in 1P, cutscenes, and 2P split-screen — verified over a **16-minute continuous 1440p 2-zone session** (`29.83 FPS` native / `59.7 FG2X` avg, GPU `8.60 ms/frame` avg, audio **`100.0%` real-time avg / `96.6%` min**, `3.6 GiB` DMEM free, `0` crashes).
- **Automatic Local AOT Discovery (`PACIASP`/`BTI`/Gaps) + Address-Range PGO (`-O3 -mavx2` + Inline Hardware FMA3/SIMD):** automatically discovers ~36k uncovered AArch64 functions (`~398k` total, `4.30M` entry points) from your local executable, eliminates ~93.6% of interpreter calls, and auto-vectorizes the top >82% hot UE5 + Wwise DSP ranges (`vaddps`/`vsubps`/`vmulps`/`vfmadd`).
- **PS5 audio** buffers short interruptions in the game mixer and preserves the center channel when converting surround audio to stereo. [Audio settings](#audio-settings) let you adjust the tradeoff between stability and delay.
- **Lock-free seqlock `mem_query()`:** eliminates `libkernel` mutex contention in 2P split-screen.
- **Zero-Copy UMA + GPU Writeback Diff + `btex_view` (Upstream `#31` Deep Matter Caves laser fix) + `23,134` Pre-Translated Offline Shaders + `1,656`-Pipeline Background Pre-Warming Seed (`ps5/pipeline_seed.tsv`):** pre-warms pipelines in `40.9 ms` from disk cache for near-zero shader/pipeline stutter.

### Audio settings

Start with `auto`. Try `direct` for responsive playback with a steady source, or `continuous` if repeated supply interruptions cut words short. In `/data/orbitals-ps5/Orbitals.ini`, change the existing `audio_buffer_ms` line or add it beside `audio_slowdown`, then restart the game. Replacing the package preserves your writable settings.

| Setting | What it does |
| --- | --- |
| `audio_buffer_ms=auto` | When one 48 kHz stream repeatedly writes 481–639 frames per packet and waits on its mixer event, Auto targets 100 ms in the mixer. It uses audio already at the device to cover short interruptions. If the game stops sending audio for longer than both queues can cover, expect a brief fade. Other streams start at 150–290 ms and a steady single stream can gradually reduce this to 11.5–15 ms. The device adds about 40 ms. |
| `audio_buffer_ms=direct` | Targets 9 ms in the mixer and 25 ms at the device. Host simulations with timely packets measured about 40 ms to the output marker. Repeated shortages can exhaust this small reserve. |
| `audio_buffer_ms=continuous` | Reserves 240 ms in the mixer and about 40 ms at the device. This kept the original audio intact through the repeated 20–25 ms supply gaps in the stress test. Dialogue will trail the picture. |
| `audio_buffer_ms=sync` | Targets 95 ms in the mixer plus about 40 ms at the device. After the primary stream runs dry, it waits up to 15 ms for more audio once samples return. This mode can cut out more often when the game misses repeated mixer polls. Switch back to `auto` if that happens. |
| `audio_buffer_ms=stable` | Use this instead of `auto` if sound repeatedly cuts out during heavy action. The mixer reserves 170 ms for large writes, 210 ms for medium writes and 290 ms for small writes. With a single stream, the mixer can keep feeding the device if the output worker is late. Speech and effects can arrive later than the picture. |
| `audio_dialogue_focus=1` | Keeps the center speaker at its usual level in the default surround mix. Reduces the other speakers by 3 dB and the low-frequency effects channel by 6 dB. Use `0` for the original balance. Voices, music and effects already mixed into stereo cannot be adjusted separately. |

Use `audio_dialogue_focus=2` to add stereo leveling to the surround mix. This mode raises quiet passages by up to 4.9 dB, attenuates sustained loud sounds by up to 1.1 dB and reduces stereo differences by 2.2 dB. It uses the limiter's existing 48 frames of lookahead. It can also lift quiet music and narrow the soundstage. Restart after changing it. The watchdog reports the active primary stream's `focus_mode`, `primary_channels`, `gain_pct`, peak outstanding frames, and the number of observed 512-frame input gaps over 12.5 ms. The two power counters are mean square levels in millionths of full scale before stereo leveling. They do not measure dialogue separately.

If a single stream in Auto falls more than 100 ms behind its queue target, playback can now remove up to 40 ms of excess digital silence per tick. The next 100 ms must also be exactly silent in both channels.

When two streams play together, automatic mode keeps more audio ready so a late write on one stream is less likely to put it out of sync with the other. The mixer targets 130–165 ms during sustained overlap and can keep the full startup reserve if it runs less often. Short effects can join without making the first stream wait.

Auto and Sync limit playback speed adjustments to 0.1%. To catch up after a backlog, a single stream can shorten long stretches of digital silence in 5 ms steps. The mixer checks both channels and leaves at least 100 ms of silence before the next sound. Auto can also release startup delay this way after five seconds of steady playback. Continuous music or background noise prevents this shortcut. If a sudden stall exhausts the available audio, playback may pause briefly while the queue refills. Use `stable` to keep the larger reserve.

Direct and Continuous keep playback at the source rate when the clocks agree. They correct only for measured device clock drift, up to 0.1%. Queue depth never changes their playback speed. Neither mode can cover an unlimited source outage. The timing figures come from a simulated device and exclude TV or receiver delay.

Any whole number from `40` to `300` selects a fixed mixer buffer. For example, `audio_buffer_ms=46` still leaves roughly 40 ms of additional device buffering. Use `0` for the previous low-latency mode. Shorter buffers are more prone to gaps during heavy gameplay.

For the balance between voices, music and effects, use the game's volume settings. Dialogue focus acts on speaker channels. A speaker channel can contain a mix of several sounds.

#### Checking the running build and audio timing

After updating the Builder, rebuild and install the new package. Open `/data/orbitals-ps5/Orbitals.log` and check the `release ps5-builder-...` line near the top to verify which Builder produced the running executable. Source builds without a preview version report `ps5-source`.

The PS5 writes timing counters alongside FPS in `/data/orbitals-ps5/logs/orbitals_ps5.log`. Use the last boot section. These counters contain no recorded sound. Peaks on the same line can occur at different times during the reporting interval.

| Field | What it measures |
|---|---|
| `primary_frames`, `interval_ms` | Frames submitted by the primary mixer during the reporting interval. Continuous playback at 48 kHz needs about 48 frames per millisecond on average. A pause or an ending stream also reduces this count. |
| `retry_frames`, `offer_frames` | Frames recovered between mixer ticks. The second count is the portion picked up when the game waits for its next audio event. |
| `primary_empty_run`, `rebuffers` | Longest run of empty 5 ms primary mixer ticks with space available, and number of times playback faded out and had to refill. |
| `input_gap_us`, `cursor_updates` | Longest gap between observed advances of the primary 48 kHz write cursor and number of advances seen. The gap appears when writing resumes. A late mixer poll can inflate it, so compare with `mix_late_us`. |
| `packet_frames`, `ring_frames` | Most recently confirmed write size and ring capacity observed in this interval. Zero can mean no recent observation. |
| `busy_offers` | Times the game tried to hand off audio while the mixer lock was busy. The next poll can still collect that audio. |
| `codec_tasks`, `codec_batch_us` | Tasks in completed hardware codec batches and longest successful batch time, including the wait for the manager lock. Some game audio uses other paths. |
| `worker_late_us`, `wake_late_us` | Peak worker deadline overrun and peak oversleep. The former can include deliberate waits for more samples. |
| `mixer_ms`, `device_ms` | Recent queue depths. These exclude time spent generating sound and any TV or receiver delay. |

### Why Locked `30 FPS` + 2× Frame Generation (`60 FG2X`) Is Enforced

- *Orbitals* is an Unreal Engine 5 title designed around a 30 FPS simulation rate on Switch 2.
- Unlocking the UE5 simulation to `ue_fps=60` without Frame Generation pushes PS5's Zen 2 CPU past its single-thread budget during heavy gameplay and 2P split-screen, starving Wwise audio and dropping frames.
- Keeping the simulation locked at **`ue_fps=30`** (`TARGET FPS (LOCKED)` in Control Deck) with native Vulkan **2× Optical-Flow Frame Generation (`ps5_framegen=1`)** targets **`60.0 FG2X` HDMI output** in both **1080p** and **1440p** (and experimental **`4K / 2160p`** at ~42–52 FG2X in heavy scenes).
- When a real frame has already waited two display refreshes and at least two more frames are queued, the presenter skips optical flow for that frame. It restarts interpolation with fresh history after the backlog clears.
- Resolution changes auto-save to `/data/orbitals-ps5/Orbitals.ini`; `540P–1080P` apply live, while **`1440P EXP (RESTART)`** / **`4K EXP (RESTART)`** take effect on restart (reflected immediately in both the **MINI** and **COMPACT** HUDs, with `*` while a restart is pending).

---

## Key Features

| Subsystem | PS5 Implementation |
|---|---|
| **All-in-One `.ffpkg` (ShadowMountPlus)** | Packs the entire read-only title into a single FreeBSD UFS2 image (`PPSA99201.ffpkg`) using bundled **`tools/ufs2tool/UFS2Tool.dll`** (BSD-2-Clause, `newfs -b 65536 -f 65536` + mandatory `fsck_ufs -nf` verification). Mounted read-only at `/app0` (`eboot.bin`, `sce_module/`, `sce_sys/`, `exefs/`, `romfs/`, `ent_table.bin`, `orbitals_shaders.pack`, `pipeline_seed.tsv`, and default `Orbitals.ini`), while `/data/orbitals-ps5/` keeps `saves/`, `radv-shader-cache/`, `logs/`, and `Orbitals.ini` writable. **100% backward-compatible with loose-folder installs.** |
| **In-Game `L3 + R3` 3-Mode HUD** | 100% English ASCII overlay cycling `OFF` → **`MINI`** (ultra-compact 1-line pill: `★ 60.0 FG2X \| AUD OK \| 1440P`) → **`COMPACT`** (frametime graph + DMEM/FMEM + live resolution badge) → **`CONTROL DECK`** (`FrameGen 2×` live, `Resolution` `AUTO/540P–1080P` live + `1440P/4K EXP (RESTART)`, `Upscaler` `Standard/Sharp CAS/FSR1 EASU`, `Sharpness`, `Target FPS (LOCKED)` at `30 FPS (60 FG2X)`), auto-saving to `/data/orbitals-ps5/Orbitals.ini`. |
| **Desktop Builder** | English and Spanish GUI for selecting game files, preparing artwork, checking the SDK, and building or deploying a title. See the [desktop quick start](#desktop-builder-quick-start) for each platform. |
| **Bundled tools** | Includes the recompiler sources, .nup reader, shader translator, UFS2 packager and pipeline seed. The Windows offline preview includes a Linux SDK and prepared host tools; native Linux/macOS require separate compatible tools. |
| **Game input** | A decrypted `.nup` or an extracted game folder works without a key file. Raw `.nsp` and `.xci` require a separate extractor and keys. See [Choose your game input](#2-choose-your-game-input). |
| **Auto-Sized 4K PS5 Artwork** | Automatically generates `icon0.png` (512×512), `pic0.dds` & `pic1.dds` (3840×2160 `DX10 BC7_UNORM`), and `param.json` (`PPSA99201`) from your Cover image (local file or URL) and transparent PNG Logo (both required in the Builder GUI). |
| **Static Recompiled Binary** | Fully static link without `dlopen` (`swr_module_static`), `CODE_BASE = 0x40000000` (`1 GiB`), AOT auto-discovery + address-range PGO (`-O3 -mavx2` inline FMA3/SIMD), and offloaded `ent_table.bin` (`32.8 MiB`, 4.30M entries) keeping `eboot.bin` lean (`-85.7 MiB`). |
| **PS5 Virtual Memory & Graphics** | `sceKernelReserveVirtualRange` + 64 KiB DMEM demand-commit with native 16 KiB pages (`ps5/orbitals_vm_ps5.c`). Static NVN2 → Vulkan 1.3 (`libnvn_ps5.a`) with `btex_view` (Niagara ribbon / Deep Matter Caves `#31` fix) linked against `libvulkan_radeon.ps5.a` (`RADV NAVI21`) + `VK_KHR_display` (`1080p` / `1440p` / `4K`). |
| **Controllers, Audio & Per-User Saves** | DualSense 1P/2P (`libScePad`), SixAxis gyro, dual-motor rumble, native PlayStation button prompts (`button_layout=playstation`). Low-latency lock-free 48 kHz stereo `libSceAudioOut` (`ps5/orbitals_audio_ps5.c`). Automatic per-user PS5 save isolation (`sceUserServiceGetInitialUser` → `/data/orbitals-ps5/saves/u_<uid>/`). |

---

## PS5 Storage Layout

### Recommended: All-in-One `.ffpkg` (ShadowMountPlus)

```text
<storage>/homebrew/PPSA99201.ffpkg      (UFS2 image mounted read-only at /app0)
  ├── eboot.bin                         (Signed FSELF -Os + AOT auto-discovery + address-range PGO)
  ├── sce_module/libc.prx
  ├── sce_sys/                          (param.json, icon0.png, pic0.dds, pic1.dds)
  ├── Orbitals.ini                      (default 1080p + 60 FG2X seed)
  ├── Orbitals_data/
  │   ├── ent_table.bin                 (4.30M entry-point table in DMEM)
  │   ├── exefs/                        (decrypted game binaries)
  │   └── romfs/                        (game assets ~9.6 GiB)
  └── Orbitals_nvn/
      ├── pipeline_seed.tsv             (1,656 pre-warmed Vulkan pipelines)
      └── cache/
          └── orbitals_shaders.pack     (23,134 pre-translated shaders)

/data/orbitals-ps5/                     (writable runtime data on PS5)
  ├── Orbitals.ini                      (seeded from /app0 on first launch)
  ├── Orbitals_nvn/vk/                  (Vulkan / RADV pipeline manifests)
  ├── radv-shader-cache/                (persistent RADV NAVI21 ISA cache)
  ├── saves/                            [PROTECTED — never overwritten, per-user PS5 saves]
  └── logs/                             (telemetry & snapshots)
```

*(Unchecking `.ffpkg` in the Builder deploys the classic loose-folder layout `<storage>/homebrew/PPSA99201/` + `<storage>/orbitals-ps5/` with full backward compatibility.)*

---

> [!TIP]
> ### 💙 Enjoying the port?
>
> If you've gotten some enjoyment out of this project, voluntary tips are always appreciated. Every bit helps support ongoing open-source PS5 homebrew and porting work — thank you!
>
> [![Buy Me a Coffee](https://img.shields.io/badge/Buy%20Me%20a%20Coffee-FFDD00?style=for-the-badge&logo=buy-me-a-coffee&logoColor=black)](https://buymeacoffee.com/Cloudiny)

---

## Desktop Builder quick start

### 1. Open the Builder

See [this fork’s releases](https://github.com/ZenKhalil/orb-ps5-recomp/releases) for available assets. The Windows Offline Builder v0.3.0 is a new desktop release of this fork, based on the v0.2.1 desktop preview source. Its release tag is v0.3.0-desktop-preview.1. Linux and macOS instructions below refer to their existing platform packages, not newly validated builds of this preview.

| Computer | Steps |
|---|---|
| Apple Silicon Mac, macOS 14.4+ | Extract `PS5OrbitalsBuilder-v0.2.1-macos-arm64.zip`, move **PS5 Orbitals Builder.app** to Applications, and double-click it. Python and Qt are included. The preview is ad-hoc signed. A downloaded copy may be blocked by Gatekeeper pending Developer ID signing and notarization. |
| Windows x64 | Download the Windows offline preview ZIP from the release and choose **Extract All**. Open the extracted folder and double-click **PS5 Orbitals Builder.exe**. Keep the executable, `runtime`, and `project` together. Python and Qt are included. |
| Linux x86-64 | Install Python 3, PyQt6, and Pillow. Open a terminal in the download folder, run `chmod +x PS5OrbitalsBuilder-v0.2.1-linux-x64.AppImage`, then `./PS5OrbitalsBuilder-v0.2.1-linux-x64.AppImage`. |

You can open the desktop app, review settings, and run **Verify Kit** before connecting a PS5. The Windows GUI runs compilation in a dedicated, automatically imported x86-64 WSL2 distribution. Native macOS title builds remain unverified.

#### Windows offline preview: quick start

**Requires:** x64 Windows 10/11 with working WSL2, hardware virtualization enabled, and a local writable drive (NTFS recommended). Allow at least 60 GiB of free space for the input, intermediate files, SDK and final package; actual usage varies. The private WSL filesystem is stored under `%LOCALAPPDATA%/OrbitalsBuilder/WSL` unless configured otherwise, so allow free space there as well.

1. Extract the **entire** Windows offline ZIP. Keep `PS5 Orbitals Builder.exe`, `project/` and `runtime/` together. Do not launch the EXE from inside the ZIP.
2. Launch **PS5 Orbitals Builder.exe**. Leave the SDK field empty to use the included Linux SDK. Select a writable output folder.
3. Click **Verify Kit**. The first verification imports the bundled Linux filesystem into a private WSL2 distribution named `OrbitalsBuilder-v2`, checks dependencies, and verifies/extracts the SDK. It may take some time. No personal Ubuntu, Docker or Podman distribution is selected or altered. Later starts reuse the private environment. Previous private Builder distributions are preserved. The bundled environment includes Khronos Vulkan Headers v1.4.321 and all required Linux build dependencies.
4. Choose your decrypted `.nup` or extracted game folder, cover and transparent logo. **Apply Artwork** runs asynchronously using the private Linux native BC7 encoder. Select resolution and other presets; click **Build PS5**.
5. Follow the Activity log, estimated overall bar, current-operation bar, elapsed time and last-output indicator. Extraction and compilation use measured counters; phases with unknown totals are indeterminate. Use **Interrupt build** to keep reusable work or discard Builder-owned incomplete files. To resume, use the same inputs/settings/output and click **Build PS5** again. Some incomplete phases restart; an existing completed `.ffpkg` is protected from cancellation cleanup.
6. After a successful build, use the resulting `PPSA99201.ffpkg` with the compatible mount software on your PS5, or deploy through the Builder. Keep personal game files and packages private.

The archive includes Python/Qt for Windows, a prepared Linux filesystem, Python/Pillow/Zstandard, GCC/G++, Vulkan headers, glslang, SPIR-V tools, .NET 10 and a Linux PS5 SDK. Once WSL2 is operational, the intended build path does not need separate SDK or Linux package downloads. A machine without the Windows WSL engine must enable/install WSL2 first (administrator approval, internet for OS installation and reboot may be required); see [Microsoft's WSL installation guide](https://learn.microsoft.com/windows/wsl/install). Automatic OS feature installation is not included. Do not unregister unrelated WSL distributions to troubleshoot.

**Preview status:** private WSL import and Verify Kit have been demonstrated; the original Linux/WSL pipeline completed a verified package. End-to-end compilation and interruption/resume through this exact consolidated Windows release, clean-machine setup, and console gameplay require acceptance testing. Older Windows regression tests are being reconciled with the asynchronous backend.

### 2. Choose your game input

In **1. Build & Shaders**, select one of the first two options below.

| What you have | What to select | Keys |
|---|---|---|
| Your own decrypted `.nup` | Click **Choose file** and pick the `.nup`. | No key file is required. |
| Your own extracted game | Click **Folder** and select the parent directory that contains both `exefs/` and `romfs/`. | No key file is required. |
| A raw `.nsp` or `.xci` | The stock Builder cannot open it directly. Use a decrypted `.nup` or an already-extracted folder. Renaming a file does not convert it. | The optional source-code integration for these formats requires **both** a separate extractor and your own `prod.keys`. The release supplies neither. |

Keep keys, game files and resulting game packages on your own system.

### 3. Check the build tools

1. On the packaged Windows Builder, leave the SDK field empty. On other platforms, obtain a compatible local **PS5 homebrew SDK** for your build host. In **PS5 homebrew SDK folder**, select the directory containing `kit/` and `tools/`.
2. For a separate native Linux build host, install a C/C++ toolchain (`gcc` and `g++`), Vulkan development headers (for Ubuntu/Debian: `libvulkan-dev`), glslang, SPIR-V Tools (`spirv-val` and `spirv-opt`), and the .NET 10 runtime. The Windows offline preview bundles these. Use a writable **Output Folder** on a drive with room for the files below.
3. Click **Verify Kit** and read the log. Check the SDK and bundled sources first. The executable and shaders are generated during the build, so **NOT BUILT** for these items is normal on first launch.

### 4. Build first, deploy when ready

1. Under **1. Build & Shaders**, enable shader pre-translation and the all-in-one `.ffpkg` option.
2. Under **2. PS5 Layout & Art**, choose a cover image and a transparent PNG logo.
3. Click **Build PS5**. After a successful build, look in your selected output folder for **`PPSA99201.ffpkg`**. This package includes your game data.
4. To deploy later, keep the same output folder and package option selected. Start `ftpsrv` on your PS5, click **Connect to PS5**, enter its local IP and FTP port (default `2121`), choose the storage drive, and click **FTP Upload Only**. Mount the package using ShadowMountPlus on your console.

### Disk Space Requirements

| Stage | Approximate Space | Notes |
|---|---:|---|
| Decrypted `.nup` / extracted `exefs` + `romfs` | ~10.0 GB | Extracted game data under `out/_work/game_data/` |
| Recompiled C, objects & offline shader work | ~7.5 GB | `out/_work/` (reusable incremental cache) |
| Final All-in-One `PPSA99201.ffpkg` (PC output) | ~14.4 GB | Single UFS2 image (can be deleted after FTP deploy) |
| **PS5 Console Storage** | **~14.5 GB** | `<storage>/homebrew/PPSA99201.ffpkg` + `/data/orbitals-ps5/` |

### Package the Builder from source

Run the command for your target from the repository root. Packaging never requires game files or keys. The Windows offline asset additionally requires a clean prepared WSL image and verified redistributable SDK archive. Each command writes its release file under `out/`.

| Target | Packaging host and tools | Command |
|---|---|---|
| macOS ARM64 ZIP | Apple Silicon Mac, Xcode Command Line Tools, Python 3.11+ and Pillow | `python3 scripts/make_macos_release.py` |
| Windows x64 offline ZIP | Windows x64, WSL2 for image preparation, Python 3.13+, Pillow, and `lief==0.17.6` | See [Windows release developer guide](docs/windows-offline-release.md). |
| Linux x64 AppImage | Linux x86-64, Python 3, Pillow, `appimagetool` and `unsquashfs` | `python3 scripts/make_appimage.py` |

The macOS and Windows packaging scripts download pinned runtime dependencies. To verify a download against its accompanying `.sha256`, use `shasum -a 256 -c FILENAME.sha256` on macOS or `sha256sum -c FILENAME.sha256` on Linux. On Windows, use `Get-FileHash .\FILENAME.zip -Algorithm SHA256` in PowerShell and compare the hash with the one in `FILENAME.zip.sha256`.

## Launch the desktop GUI on macOS

The commands below are for developers running a checkout. Users of the macOS ZIP can open the included app directly.

From a source checkout on your Mac, run the following commands to create a
Python environment and generate a Finder launcher.

```bash
python3 -m venv out/macos-venv
out/macos-venv/bin/python -m pip install PyQt6 Pillow
out/macos-venv/bin/python scripts/make_macos_launcher.py
open "out/PS5 Orbitals Builder.app"
```

Keep the app in `out/` and use a Finder alias to launch it from elsewhere.
The GUI and its child scripts use the Python environment you selected during
setup. Use **Verify Kit** to check local dependencies without game files or a
console. Full title builds require a compatible SDK and host tools. The build
pipeline is currently tested on Linux x86-64.

## Command-Line Usage (CLI)

```bash
# Check environment readiness
./out/PS5OrbitalsBuilder-v0.3.0-linux-x64.AppImage --check --lang en

# Full build from scratch + offline shader pre-translation + .ffpkg packaging
python3 -m builder.cli --build \
  --game-dir /path/to/Orbitals.nup \
  --build-shaders \
  --pack-ffpkg \
  --cover-image /path/to/cover.jpg \
  --logo-image /path/to/logo.png \
  --jobs 8

# Deploy only the .ffpkg to PS5 (save-safe)
python3 -m builder.cli --pack-ffpkg \
  --deploy-ftp <PS5_IP> --ftp-port 2121 --storage-root /mnt/ext1
```

---

## Contributing

Contributions and pull requests are very welcome!

- **Desktop Builder testing:** Reports from Windows x64 and Apple Silicon users are welcome. Include the OS version, Builder version, and the step that failed.
- **Vulkan Pipeline Seed (`ps5/pipeline_seed.tsv`):** When playing through later chapters on PS5, the runtime appends device-independent pipeline state hashes to `/data/orbitals-ps5/Orbitals_nvn/vk/pipelines.tsv` (pure hashes, zero game data). PRs merging additional chapter entries into `ps5/pipeline_seed.tsv` help eliminate first-run pipeline stutter for everyone.

---

## Tests

```bash
QT_QPA_PLATFORM=offscreen python3 -m pytest -q
```

---

## License & Legal Notices

- The native PS5 layer, Builder GUI/AppImage, and build scripts in this repository are licensed under **`GPL-3.0-or-later`** ([LICENSE](LICENSE)).
- Upstream recompiler, runtime, and NVN components from **[OrbitalsPCRecomp](https://github.com/Dimi-Sama/OrbitalsPCRecomp)** / **SwitchRecomp** are licensed under **GNU AGPL v3.0** ([NOTICE.txt](NOTICE.txt), [CREDITS.md](CREDITS.md)).
- **`tools/ufs2tool/`** (`SvenGDK/UFS2Tool`) is licensed under **BSD-2-Clause** ([tools/ufs2tool/LICENSE](tools/ufs2tool/LICENSE)).
- *Orbitals* is owned by **Shapefarm Inc.** and **Kepler Interactive Limited**. This project is an unofficial port and is not affiliated with or endorsed by them, Nintendo, or Sony Interactive Entertainment.
