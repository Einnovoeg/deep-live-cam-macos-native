# Deep Live Cam — macOS Native (v1.0)

A native macOS face-swap app written in Swift/SwiftUI, built as an independent
macOS port of [Deep-Live-Cam](https://github.com/hacksider/deep-live-cam) by
**hacksider and contributors**. It runs the same ONNX model files directly on
Apple Silicon through ONNX Runtime with the CoreML execution provider (ANE) —
there is no Python runtime inside the app bundle.

> **Use responsibly.** Get consent before using a real person's face and label
> any output as a deepfake when you share it. You are responsible for how you
> use this software. See the upstream project's ethics statement.

---

## What it does

- **Camera mode** — live webcam face swap with Vision face boxes. An optional
  **Async live swap** toggle runs the model off the camera loop so the preview
  stays responsive on slower hardware.
- **Image mode** — swap a source face onto a target photo (PNG, JPEG, BMP,
  HEIC), with one-click *Swap source & target*.
- **Batch mode** — add several target photos, GIFs and videos
  (MP4/MOV/M4V) at once (*Add files…*) or add every supported file in a
  folder (*Add folder…*). Turn on **Include subfolders** to scan every
  subfolder too; hidden files, package contents, symlinks and files whose
  names contain `_swapped_` are skipped, so a folder re-run does not swap
  earlier results. Then press *Swap Files* to run them all with the same
  source face, swapper, enhancer, and upscaler. Each result is saved beside
  its target with the same model-tagged name and save counter (for example
  `photo_swapped_inswapper_128_GFPGANv1.4.png`, then `_2.png` on the next
  run). Videos use the batch's video settings (keep audio, keep frame rate,
  H.264/HEVC, bitrate) and are saved as `.mp4`; GIFs use the GIF pipeline
  (frame by frame). The upscaler applies to still photos only. The list shows
  the queue order and saved count, and *Show in Finder* reveals the saved
  results. Unreadable files are logged and skipped, and the status line names
  them, so the rest of the batch finishes.
- **Pick the face to swap** — when the target photo, GIF preview or video
  poster frame has more than one face, the preview shows a numbered box on
  each face. Click a face box to swap only that face; click it again to go
  back to the largest face. *Process every face* still swaps all faces, and
  clicking a face while it is on switches to only that face. In a video or
  animated GIF the clicked point chooses the person on the first frame; later
  frames follow that person by face identity (ArcFace), so the swap stays on
  the same person when people move or cross. If the picked person leaves the
  frame, no face is swapped until they come back; the swap does not switch
  just because another face is nearer the old click point.
- **GIF mode** — choose an animated `.gif` as the target; every frame is swapped
  and written beside the target as `<name>_swapped_<swap-model>[_<enhancer>][_N].gif`
  with the original frame delays and loop count preserved.
- **Video mode** — swap every frame of a video with AVFoundation, keeping the
  original audio and frame rate; H.264 or HEVC output.
- **Model-tagged output names with a save counter** — every in-app save
  (image, GIF, video, and the Comparison Matrix's selected result) is written
  beside the target with the models used in the file name:
  `<name>_swapped_<swap-model>[_<enhancer>][_<upscaler>].<ext>`.
  The enhancer tag appears when a face enhancer is on. The upscaler tag appears
  for images when the upscaler was applied. If a file with that name already
  exists, `_2`, `_3`, `_4`, … is added before the extension. Earlier results
  are never overwritten, even if you change settings and run the same models
  again. In the Comparison Matrix, *Save selected* saves the chosen model's
  result beside the target with the same rule:
  `<name>_swapped_<selected-model>[_<enhancer>][_N].png`.
- **CSCS 256 swapper (three files as one)** — pick `cscs_256.onnx` in the
  swapper list. The app automatically runs its two companion files,
  `cscs_arcface_model.onnx` and `cscs_id_adapter.onnx`, to build the CSCS
  identity embedding (CSCS ArcFace + identity adapter). The Model Manager
  shows when a companion file is missing or damaged and offers to download a
  fresh copy.
- **HyperSwap 256 swappers** — `hyperswap_1a_256.onnx`, `1b` and `1c`
  (FaceFusion Labs) are first-class swappers. The old download source removed
  them (HTTP 404), so the app now downloads them from the official FaceFusion
  model repository (`facefusion/models-3.3.0`). They use the raw normalised
  ArcFace embedding and [-1,1] image values.
- **Comparison Matrix (image mode)** — pick several installed face-swap models,
  process the target image with each one, and view all results in a grid. Click
  any tile to compare the original image with that model's result using a
  draggable before/after slider, then save the result you prefer as a PNG
  beside the target with the same model-tagged name and save counter.
- **Face masking — Forehead** — ported from upstream 2.2: keep more of the
  target's original hairline and forehead (0% = full swap, 100% = fades in at
  the eyebrows).
- **Segmentation face mask (XSeg / MODNet)** — download `xseg.onnx` or
  `modnet_photographic_portrait_matting.onnx` from the *Segmentation & matting*
  category in the Model Manager, then pick **XSeg** or **MODNet** under
  **Face mask** in the sidebar (or in the Model Manager's engine pickers).
  **XSeg** cuts the swap at the face edge and keeps hair, hands and glasses
  that cover the face. **MODNet** keeps the background outside the person's
  hair and shoulder outline. The mask also limits the enhancer, so protected
  pixels keep the original target. **Off** keeps the previous feathered blend.
  Both masks run on the CPU and add about 1–2 seconds per face.
- **Enhancement** — optional GFPGAN / GPEN face enhancer and Real-ESRGAN /
  4x-UltraSharp whole-image upscaler (image output). The upscaler runs in
  small overlapping fixed-size tiles with progress and Cancel support: fixed
  input models (Real-ESRGAN-x4plus, 128px tiles) use CoreML, dynamic models
  (4x-UltraSharp) use the CPU. It stays responsive and does not freeze the
  app even on large photos.
- **Model Manager** — browse a catalog of the full
  [`hacksider/deep-live-cam`](https://huggingface.co/hacksider/deep-live-cam/tree/main)
  HuggingFace collection, see installed and on-disk sizes, download or remove
  individual files with resume support, and point the models / InsightFace
  folders at another drive.
- **SHA-256 checksum verification** — every download is written to a temporary
  `.part` file beside the final path, then checked against the exact byte size
  and the SHA-256 checksum HuggingFace stores for the file. The final file is
  replaced only after both checks pass, in one atomic step, so an existing
  damaged file stays on disk until a good replacement is ready. A bad
  temporary download is deleted, and the error message says so. A failed or
  cancelled download keeps the existing file on disk. An interrupted or short
  transfer keeps its partial `.part` file so the next try can resume; a
  `.part` file that fails its SHA-256 check or has too many bytes is deleted.
  Network, firewall and DNS errors show plain guidance (for example, allow
  Deep Live Cam in LuLu), and the *Download again* / *Download* button stays
  ready for a retry. At app startup the selected catalog swap (plus its two
  companion files when it is a CSCS swapper), enhancer, upscaler and face mask
  files are checked in the background against their SHA-256; if one is
  missing, empty, damaged or the wrong size, a red warning above the preview
  shows the clear
  download-again message, with a button that opens the Model Manager so you
  can download it again. When the Model Manager opens (and
  when you press *Verify checksums*) it checks installed files in the
  background: good files show *SHA-256 OK*, and a damaged file shows a clear
  red message and a *Download again* button. The CLI command `--verify` runs
  the same check. Files for which HuggingFace stores no checksum fall back to
  byte-size checking.
- **Model updates in the UI** — *Check for model updates* asks HuggingFace for
  the current file list, lists new files and upstream size or SHA-256 checksum
  changes, and lets you download newly published ONNX models (with their
  SHA-256 checked) without updating the app.
- **Main-window model pickers** — choose the face-swap model and face enhancer
  directly from the sidebar; picks persist across launches. A stale saved pick
  that is not a face-swap model (for example a CSCS companion file) is ignored
  and the app falls back to the automatic choice.
- **Draft controls** — many-faces, mouth mask, face mask (Off / XSeg / MODNet),
  opacity, sharpness.

## What does not work yet / needs work

Honest list — help is welcome on any of these:

- **Animation / other segmentation models** (LivePortrait, GHOST,
  SegFormer-B5, RIFE, SAM2) can be downloaded from the catalog but no native
  runtime drives them yet; they are tagged *download-only*. MODNet and XSeg
  are now supported and tagged runnable.
- **Segmentation face masks** are computed per frame on the CPU, so a video
  with a mask is slower (about 1–2 seconds for each face in each frame). XSeg
  protects hair, hands and glasses that cover the face, but thin or fast-moving
  objects can be missed. MODNet follows the person's hair and shoulder outline;
  it does not keep hands or glasses that lie on the face. Help with faster or
  more accurate masking is welcome.
- **`map-faces` clustering UI** from the Python app is not ported.
- **Poisson blending** is not ported (no native seamless clone); the app uses
  feathered paste-back instead.
- **Optional NSFW gate (`opennsfw2`)** is not included (it is off by default in
  the Python app too).
- **Comparison Matrix** works in image mode. It does not yet compare animated
  GIFs frame by frame or compare enhancer / upscaler combinations.
- **Async live swap** intentionally shows the most recent finished swap, so on
  very slow hardware the face can trail the camera. Turn it off for the
  synchronous path.
- **Upstream UI layouts** (Simple view / compact layout) are not ported; this
  app has its own SwiftUI layout. Upstream 2.2 behaviour changes (forehead
  mask, async live swap, enhancer fix, TLS verification in downloads) are
  integrated.
- **Platforms**: Apple Silicon macOS only (macOS 15 or newer). Intel Macs,
  Windows, and Linux are not supported by this native port.
- **GIF transparency / palettes**: animated GIFs are re-encoded as standard
  indexed GIFs; very unusual palettes or partial-frame optimisations are not
  reproduced.
- **Model update check** downloads new `.onnx` files; non-ONNX upstream files
  are listed but not downloadable from the app.
- **Batch mode limits**: *Include subfolders* skips hidden folders, package
  contents and symlinks, and the scan skips files whose names contain
  `_swapped_` (earlier swap results; files picked one by one with *Add
  files…* are still added). Batch videos are always saved as `.mp4`, and
  GIFs and videos are not upscaled. Suggestions for more batch options are
  welcome.
- **Picked-face tracking** uses the face-recognition embedding, not a full
  body or re-identification model. It pauses when the picked person turns far
  away, is heavily blurred or is hidden, and resumes when their face matches
  again. It does not follow a person while their face is not visible. Help
  with a stronger tracker is welcome.
- **Live camera face picking**: the live camera preview still swaps the
  largest face (or every face with the toggle). Click-to-pick works on target
  previews (photos, GIFs and video poster frames).

**Found a bug or want to fix one of these?** Please open an issue or pull
request on the GitHub repository. Contributions, bug reports, and help fixing
the items above are very welcome.

---

## Dependencies

### Build / runtime

| Dependency | Version | Notes |
|---|---|---|
| macOS | 15.0 or newer | Apple Silicon (arm64) |
| Xcode / Swift toolchain | Swift 6 toolchain (verified with Xcode 27.3) | Full Xcode needed for `swift test`; Command Line Tools can build the app |
| ONNX Runtime | 1.28.0 (osx-arm64, with CoreML EP) | MIT License. Not committed to the repository — see below |
| Apple frameworks | AVFoundation, Vision, CoreImage, SwiftUI, ImageIO, UniformTypeIdentifiers | Included with macOS |

### Models (downloaded separately, not in the repository)

| Source | What it provides | License / credit |
|---|---|---|
| [`hacksider/deep-live-cam`](https://huggingface.co/hacksider/deep-live-cam/tree/main) on HuggingFace | Face swappers (`inswapper_128`, `inswapper_128_coreml`, reswapper, …), enhancers (GFPGAN, GPEN), upscalers, and the rest of the catalog | See the model repository; credit to the upstream Deep-Live-Cam project |
| [`facefusion/models-3.3.0`](https://huggingface.co/facefusion/models-3.3.0/tree/main) on HuggingFace | HyperSwap swappers (`hyperswap_1a_256.onnx`, `1b`, `1c`) — downloaded from here because the hacksider repo no longer hosts them | FaceFusion Labs, ResearchRAIL license; credit to the FaceFusion authors |
| [InsightFace](https://github.com/deepinsight/insightface) `buffalo_l` pack | `w600k_r50.onnx` (ArcFace recognition), `det_10g.onnx` (RetinaFace detection) | MIT License — DeepInsight / InsightFace authors |
| `inswapper_128` (InsightFace) | Face-swap weights, with the InsightFace embedding map | See InsightFace model terms; non-commercial / research use terms apply |

The app includes the full download catalog in `Sources/DeepLiveCamCore/Models/ModelCatalog.swift`
(generated by `Scripts/generate_model_catalog.py`). Each catalog entry pins the
file's byte size and the SHA-256 checksum from HuggingFace (`lfs.oid`); the
script reads both from the tree API. By default the script refreshes the
pinned entries; `--all` rebuilds the full upstream list. The **Model Manager**
can download the minimum required set automatically.

### Optional tooling

- Python 3 (standard library only) — only to refresh the model catalog with
  `Scripts/generate_model_catalog.py`.
- `iconutil` (macOS) — only to rebuild the app icon from
  `Scripts/make_app_icon.swift`.

---

## Build and run

1. **Get ONNX Runtime 1.28.0 for macOS arm64** from the
   [ONNX Runtime releases](https://github.com/microsoft/onnxruntime/releases)
   and unpack it so `lib/libonnxruntime.1.dylib` exists. The package looks for
   it in this order:
   1. `$ORT_HOME/lib`
   2. `Frameworks/onnxruntime-osx-arm64-1.28.0/lib` next to `Package.swift`
   3. the shared library folder configured in `Package.swift`

   Example:

   ```bash
   export ORT_HOME="$HOME/Library/onnxruntime-osx-arm64-1.28.0"
   ```

2. **Build** (use the full Xcode toolchain if `xcode-select` points at the
   Command Line Tools):

   ```bash
   export DEVELOPER_DIR="/Applications/Xcode.app/Contents/Developer"
   swift build -c release
   cp "$ORT_HOME/lib/libonnxruntime.1.28.0.dylib" .build/release/libonnxruntime.1.dylib
   ```

3. **Run the CLI** (useful for checks and scripted single-file swaps):

   ```bash
   ./.build/release/DeepLiveCamNative --smoke
   ./.build/release/DeepLiveCamNative --catalog
   ./.build/release/DeepLiveCamNative --verify
   ./.build/release/DeepLiveCamNative --swap source.png target.png out.png
   ./.build/release/DeepLiveCamNative --swap source.png anim.gif out.gif
   ./.build/release/DeepLiveCamNative --list-models
   ```

4. **Build the `.app` bundle**:

   ```bash
   APP="Deep Live Cam v1.0.app"
   mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Frameworks" "$APP/Contents/Resources"
   cp .build/release/DeepLiveCamApp "$APP/Contents/MacOS/DeepLiveCamApp"
   cp "$ORT_HOME/lib/libonnxruntime.1.28.0.dylib" "$APP/Contents/Frameworks/libonnxruntime.1.dylib"
   cp Packaging/Info.plist "$APP/Contents/Info.plist"
   cp Packaging/AppIcon.icns "$APP/Contents/Resources/AppIcon.icns"
   codesign --force --deep -s - "$APP"
   ditto "$APP" "$HOME/Applications/$APP"
   open "$HOME/Applications/$APP"
   ```

5. **Get models**: open the app, click **Manage models…**, and press
   **Download required** (or **Download all missing**). You can also point the
   Model Manager at an existing models folder or an external drive.

---

## Project layout

```
Package.swift                       SwiftPM package (core lib + CLI + SwiftUI app)
Sources/CORT/                       Minimal C bridge over the ONNX Runtime C API
Sources/DeepLiveCamCore/
  ORT/                              OrtSession (CoreML EP), OnnxWeights (emap reader)
  Processing/
    SwapEngine.swift                Detect → align → swap → paste-back → enhance
    AsyncLiveSwapper.swift          Off-loop live swapping (upstream 2.2)
    MediaJobs.swift                 Image + video (AVFoundation) pipeline
    GIFProcessor.swift              Animated GIF decode / swap / encode
    FaceSegmentation.swift          XSeg / MODNet face mask loading and mattes
    OutputNaming.swift              Model-tagged, no-overwrite output file names
    BatchImages.swift               Batch folder scan (optional subfolders), queue
                                    merging, per-file photos/GIFs/videos processing
    ImageLoading.swift              EXIF-corrected CGImage baking (shared by all image jobs)
    EngineCache.swift               Warm engine reuse for repeat jobs
    SwapSettings.swift              Swap options (incl. forehead and face mask)
  Models/                           Catalog, ModelStore, ModelSelection, Downloads,
                                    ModelIntegrity (SHA-256), InstalledModels,
                                    ModelCatalogUpdates
  Vision/                           RetinaFace, FaceAligner, Vision detection,
                                    FaceSelection (picked-face matching +
                                    PickedFaceTracker identity tracking)
  Camera/                           AVFoundation camera manager
  Safety/                           On-device Foundation Model info probe
Sources/DeepLiveCamNative/main.swift  CLI entry point
App/DeepLiveCamApp/                 SwiftUI application
  UI/ContentView.swift              Main window, live / image / video / batch modes
  UI/ComparisonView.swift           Comparison Matrix + before/after slider
  UI/ModelManagerView.swift         Model Manager + update check
  UI/FacePickerPreview.swift        Target preview with clickable face boxes
  UI/ImageLoading.swift             Aligned 128px source face crop preview
  CameraFeed.swift, DeepLiveCamApp.swift
Packaging/Info.plist, AppIcon.icns  Bundle metadata and app icon
Scripts/generate_model_catalog.py   Regenerates ModelCatalog.swift from HuggingFace
Scripts/make_app_icon.swift         Renders the app icon
LICENSE                             GNU AGPL v3.0
```

The local `Tests/` folder is excluded from the public repository on purpose
(no test files are published).

---

## Credits and license

This project is a derivative work of **Deep-Live-Cam** by **hacksider** and
contributors (https://github.com/hacksider/deep-live-cam), which is licensed
under the **GNU Affero General Public License v3.0**. In line with that license:

- This project is distributed under the **GNU Affero General Public License
  v3.0** — see [`LICENSE`](LICENSE). The full upstream license text is kept
  verbatim.
- Credit for the original design, Python implementation, model pipeline
  (`face_swapper.py`, `face_enhancer*.py`, `face_analyser.py`, model downloader,
  UI concept, and the model catalog) belongs to the Deep-Live-Cam authors and
  contributors.
- The native macOS port adds its own Swift/SwiftUI implementation, upstream
  2.2 feature parity (forehead mask, async live swap, enhancer and download
  fixes), GIF support, the Comparison Matrix, model update checks, and engine
  caching.

Third-party credits:

- **ONNX Runtime** — © Microsoft Corporation, MIT License.
- **InsightFace** (`buffalo_l`, `inswapper_128`, ArcFace) — © DeepInsight,
  MIT License / InsightFace model terms.
- **GFPGAN** — TencentARC, Apache-2.0 / NVIDIA Source Code License as noted
  upstream.
- **GPEN**, **Real-ESRGAN**, **4x-UltraSharp**, **RESwapper**,
  **SimSwap**, **InStyleSwapper** and other catalog models — credit to their
  original authors; the app only downloads and runs the files published in the
  upstream HuggingFace repositories.
- **HyperSwap** (`hyperswap_1a_256.onnx`, `hyperswap_1b_256.onnx`,
  `hyperswap_1c_256.onnx`) — FaceFusion Labs, ResearchRAIL license; downloaded
  from the official [`facefusion/models-3.3.0`](https://huggingface.co/facefusion/models-3.3.0/tree/main)
  repository. The app applies FaceFusion's HyperSwap normalisation (raw
  normalised ArcFace embedding, no emap, [-1,1] image values).
- **CSCS 256** — «Identity-Preserving Face Swapping via Dual Surrogate
  Generative Models» by Huang et al., ACM TOG 2024 (official code:
  https://github.com/ICTMCG/CSCS). The `cscs_256.onnx`,
  `cscs_arcface_model.onnx` and `cscs_id_adapter.onnx` files are run as
  published in the upstream HuggingFace repository. The CSCS authors state
  academic / non-commercial research use only.
- **XSeg** — DeepFaceLab face segmentation (GPL-3.0); **MODNet** — «MODNet:
  Real-Time Trimap-Free Portrait Matting via Objective Decomposition» by Ke et
  al. (Apache-2.0). Both files are downloaded from the upstream HuggingFace
  collection; their own licenses apply.
- **Apple frameworks** — Vision, AVFoundation, CoreML, CoreImage, SwiftUI.

If you believe credit is missing or a license term is not met, please open an
issue so it can be corrected.

---

## Support

If this project is useful to you, you can support development:

☕ **[Buy Me a Coffee — buymeacoffee.com/einnovoeg](https://buymeacoffee.com/einnovoeg)**
