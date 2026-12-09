# Licensing and third-party components

The dashboard source and included trained checkpoint are distributed under
**GNU AGPL-3.0**; see [LICENSE](LICENSE). The repository owner is
[mshafay5](https://github.com/mshafay5). Third-party components retain their own
licenses. Institution logos, training images, videos, annotations, and saved
inspection records are not included in this public release.

## Ultralytics and the trained model

The detector uses [Ultralytics](https://github.com/ultralytics/ultralytics)
8.4.160 and a YOLO26s model fine-tuned from the official `yolo26s.pt` checkpoint.
Ultralytics distributes its software and models under AGPL-3.0 and also offers
enterprise licensing. See the [upstream license](https://www.ultralytics.com/license)
and [YOLO26 documentation](https://docs.ultralytics.com/models/yolo26/).

`models/leaf-health/best.pt` contains the two-class demo detector. Its training
metadata was sanitized for publication without changing its tensor state.
Its checksum, class mapping, and provenance summary are in
`models/leaf-health/manifest.json`; its limitations are in
[the model card](docs/MODEL_CARD.md). The private training dataset is not licensed
or distributed by this repository. Publishing the checkpoint does not grant
access to that dataset.

## MediaMTX

Setup downloads the official **MediaMTX v1.21.0 Windows AMD64** archive from
[the upstream release](https://github.com/bluenviron/mediamtx/releases/tag/v1.21.0).
The executable is not stored in Git. The MIT license is included at
`src/Xiaomi Live Receiver/server/LICENSE`.

The download helper verifies both archive and executable before installation:

| Artifact | SHA-256 |
| --- | --- |
| `mediamtx_v1.21.0_windows_amd64.zip` | `8a58a9b8c25ee99a96c23dc0a17f39ace3072c01d2e148329073c64ddf83493d` |
| `mediamtx.exe` | `e3d383984111e80a545c346b2ae21421a8e23bf8573800057da309ec59ec78df` |

## Installed Python dependencies

Setup installs dependencies from PyPI and official PyTorch wheel indexes. They
are not vendored in this repository. Their distributions include the applicable
license notices: PyTorch/torchvision (BSD-style), NumPy (BSD), Pillow (HPND),
OpenCV (Apache-2.0), and Ultralytics (AGPL-3.0), among their transitive dependencies.
Packaged codec libraries have separate notices within their respective wheels.

## Retained experimental adapter

The source contains an optional Grounding DINO adapter for comparison and legacy
unit tests. It is not the configured detector and its dependencies/weights are
not installed by the Windows dashboard setup. The adapter references the
[official Apache-2.0 Grounding DINO Tiny checkpoint](https://huggingface.co/IDEA-Research/grounding-dino-tiny)
at revision `a2bb814dd30d776dcf7e30523b00659f4f141c71`.

## Branding

The public interface uses text and an inline leaf icon. Partner logos and private
demo photographs were deliberately omitted. No institutional endorsement is
implied. Add your own approved branding only if you have the necessary rights.
