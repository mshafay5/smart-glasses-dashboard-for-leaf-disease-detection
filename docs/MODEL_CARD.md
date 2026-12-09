# Model card: synthetic leaf health demo

## Model identity

| Item | Value |
| --- | --- |
| Architecture | Ultralytics YOLO26s, ordinary closed-class object detection |
| Published checkpoint | `models/leaf-health/best.pt` |
| Task | Locate leaves and classify their demo appearance |
| Class 0 | `healthy` |
| Class 1 | `unhealthy` |
| Default inference input | 640-pixel model input |
| Execution | Local receiving PC, CUDA or CPU |
| Artifact identity | SHA-256 and file size in `models/leaf-health/manifest.json` |

The public checkpoint removes original training metadata that contained private workspace paths. Its learned tensor state is unchanged from the demo checkpoint. The metadata sanitization helper is supplied as `scripts/prepare_public_model.py` for trusted local checkpoints. It does not convert arbitrary untrusted checkpoints into safe files.

The repository name uses “leaf disease detection,” but this checkpoint's labels describe **artificial leaves and simulated damage**. It does not identify a pathogen, a disease subtype, or the cause of visible symptoms.

## Intended use

Demonstrate the glasses-to-PC workflow: register a plant QR, collect two-class leaf observations, finish the scan, and inspect saved crops. Use similar demonstration plants and scenes when reproducing the original experiment. Validate behavior with the actual camera and lighting before a demonstration.

It is not validated for agricultural treatment decisions, real plant disease diagnosis, unseen crop species, field deployment, or estimating the exact number of physical leaves on a plant.

## Training data and procedure

- Five videos of artificial demo plants supplied the private source imagery.
- Frames were prepared at approximately 2 FPS for manual annotation.
- The training snapshot used **160 reviewed images** with **1,047 boxes**: 913 healthy and 134 unhealthy.
- Annotators intentionally labeled the target plant rather than neighboring vines.
- Training ran for **100 epochs**, using YOLO26s initialization, 640-pixel input, batch size 8, and AdamW with initial learning rate 0.001.
- Spatial/color/mosaic/mix/copy augmentations were disabled for the intentional overfit experiment. Normal resizing/letterboxing still applied.
- **The identical image set was used for training, validation, and testing.** There was no held-out evaluation set.

The training implementation is supplied for transparency. The source videos, images, labels, and annotation metadata remain private. The published weights permit inference, but the repository alone cannot reproduce the exact training run without that private data.

## Reported evaluation

The original run recorded these same-image results:

| Metric | Value |
| --- | --- |
| Precision | 0.996275 |
| Recall | 0.999452 |
| mAP@50 | 0.995000 |
| mAP@50–95 | 0.991613 |

These measure fit on images already used to train the model. **They are not estimates of performance on new plants or scenes.** Highly similar video frames and recurring leaves also make a random frame split unsuitable for a strong generalization claim. A future evaluation should separate genuinely new physical plants and capture sessions.

No new benchmark or training was performed merely by preparing the public repository. Runtime verification checks that the model loads and produces the expected output structure; it does not establish detection quality.

## Known limitations

- Lighting, reflections on artificial leaves, motion blur, occlusion, camera distance, and a different glasses camera can affect predictions.
- Target-only annotations can make neighboring-plant behavior inconsistent. The runtime does not automatically isolate the active plant from the rest of the image.
- The model's confidence is a detector score, not a calibrated probability of biological health.
- A missed leaf is not a healthy leaf. No accepted observations cannot establish a healthy plant result.
- The dashboard tracks short-term leaf observations; reappearance after occlusion can double-count a leaf, and crowded views can miss associations.
- The green-to-red plant fill summarizes retained classifications and saturates at 60% unhealthy. It is a UI rule, not an agronomic threshold established by this training experiment.
- Changing hardware may change speed; changing cameras or plants may change accuracy. These are separate questions.

## Replacing the model

A compatible replacement must be a normal Ultralytics detection checkpoint with exactly `{0: 'healthy', 1: 'unhealthy'}`. Segmentation, YOLOE, YOLOWorld, different class IDs, and different class names are not interchangeable with this adapter.

Keep custom weights outside version control unless you intend to publish them. Update `model.weights` in `dashboard/config.json` and restart the service. Test with independently labeled images and the real stream before relying on a replacement. Historical inspection results are not recomputed when the model changes.

Only load checkpoints from a trusted source. The repository manifest identifies the distributed artifact; it does not certify unrelated replacement checkpoints.

## Licensing

The release uses AGPL-3.0 and the Ultralytics framework/model lineage. See the repository [LICENSE](../LICENSE), [THIRD_PARTY.md](../THIRD_PARTY.md), and [Ultralytics licensing](https://www.ultralytics.com/license). Keeping the private dataset out of the release does not remove the licensing obligations of distributed code and weights.
