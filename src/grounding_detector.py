"""Local Grounding DINO Tiny inference for the glasses demonstration.

The official Apache-2.0 checkpoint is downloaded once, then loaded locally.
Images and prompts stay on this computer. Scores are model matching scores,
not calibrated plant-health probabilities; detections are returned without NMS.
Heavy dependencies are imported only when constructing GroundingDetector.
"""
from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = 'IDEA-Research/grounding-dino-tiny'
MODEL_REVISION = 'a2bb814dd30d776dcf7e30523b00659f4f141c71'
DEFAULT_ABNORMAL_PROMPT = 'an abnormal leaf. a discolored leaf. a yellow leaf with brown spots.'
DEFAULT_MODEL_DIR = ROOT / 'models/grounding-dino-tiny'
MODEL_FILES = ('config.json', 'preprocessor_config.json', 'tokenizer_config.json',
               'tokenizer.json', 'vocab.txt', 'added_tokens.json',
               'special_tokens_map.json', 'model.safetensors')


class GroundingDetector:
    """One-image detector; construct and call from a single inference worker.

    ``input_size`` in predict results is ``[height, width]`` of the actual model
    tensor. Boxes use original-image pixel coordinates in ``[x1,y1,x2,y2]``.
    ``inference_ms`` measures the synchronized forward pass; ``pipeline_ms``
    additionally includes preprocessing, transfers, and result conversion.
    Optional fp16/bf16 precision uses autocast, with model weights kept in fp32.
    """

    def __init__(self, model_dir=None, device='cuda', shortest_edge=640,
                 longest_edge=960, precision='fp32'):
        if precision not in ('fp32', 'fp16', 'bf16'):
            raise ValueError('Precision must be fp32, fp16, or bf16.')
        if (type(shortest_edge) is not int or type(longest_edge) is not int
                or not 32 <= shortest_edge <= longest_edge):
            raise ValueError('Image edges must be integers with 32 <= shortest <= longest.')
        try:
            import torch
            from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        except ImportError as exc:
            raise RuntimeError('Grounding DINO requires the CUDA PyTorch and Transformers dependencies.') from exc
        self.torch = torch
        # Avoid CPU oversubscription while the UI, video decoder and QR reader run.
        torch.set_num_threads(4)
        torch.set_float32_matmul_precision('high')
        torch.backends.cudnn.allow_tf32 = True
        self.device = torch.device(device)
        if self.device.type not in ('cuda', 'cpu'):
            raise ValueError('Use a CUDA device or explicitly select cpu.')
        if self.device.type == 'cuda':
            if not torch.cuda.is_available():
                raise RuntimeError('CUDA is unavailable. Install CUDA-enabled PyTorch and check the NVIDIA driver; CPU fallback is not automatic.')
            index = torch.cuda.current_device() if self.device.index is None else self.device.index
            self.device = torch.device('cuda', index)
            torch.cuda.get_device_properties(self.device)
            if precision == 'bf16':
                with torch.cuda.device(self.device):
                    if not torch.cuda.is_bf16_supported():
                        raise RuntimeError('This CUDA device does not support bf16; use fp32 or fp16.')
        self.precision = precision
        self.size = {'shortest_edge': shortest_edge, 'longest_edge': longest_edge}
        self.model_dir = Path(model_dir) if model_dir is not None else DEFAULT_MODEL_DIR
        if not all((self.model_dir / name).is_file() and (self.model_dir / name).stat().st_size
                   for name in MODEL_FILES):
            from huggingface_hub import snapshot_download
            print(f'Downloading {MODEL_ID} to {self.model_dir} (about 690 MB).', flush=True)
            snapshot_download(repo_id=MODEL_ID, revision=MODEL_REVISION, local_dir=str(self.model_dir),
                              allow_patterns=list(MODEL_FILES), token=False)
        print(f'Loading Grounding DINO Tiny on {self.device}, precision={precision}.', flush=True)
        self.processor = AutoProcessor.from_pretrained(
            str(self.model_dir), local_files_only=True, trust_remote_code=False)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(
            str(self.model_dir), local_files_only=True, trust_remote_code=False,
            use_safetensors=True, disable_custom_kernels=True, dtype=torch.float32)
        self.model.to(self.device).eval()
        self._synchronize()

    def _synchronize(self):
        if self.device.type == 'cuda':
            self.torch.cuda.synchronize(self.device)

    def predict_leaf_health(self, frame_bgr, abnormal_prompt=DEFAULT_ABNORMAL_PROMPT, leaf_threshold=.20,
                            abnormal_threshold=.35, text_threshold=.25):
        """Find leaves, then independently match visible abnormalities on one frame.

        Both passes analyze the same frozen full-frame image. Unmatched leaves
        remain neutral; scores and the 'Unhealthy (experimental)' label describe
        model matches, not a verified health assessment. Raw stages are retained.
        """
        from leaf_health import fuse_leaf_health

        if not isinstance(abnormal_prompt, str) or not abnormal_prompt.strip():
            raise ValueError('Enter a nonblank prompt describing abnormal leaves.')
        if not (0 <= leaf_threshold <= 1 and 0 <= abnormal_threshold <= 1 and 0 <= text_threshold <= 1):
            raise ValueError('Leaf, abnormal, and text thresholds must be between zero and one.')
        started = time.perf_counter()
        image = frame_bgr.copy()
        leaf_prompt = 'a leaf.'
        leaf_result = self.predict(image, prompt=leaf_prompt, box_threshold=leaf_threshold,
                                   text_threshold=text_threshold)
        abnormal_result = self.predict(image, prompt=abnormal_prompt,
                                       box_threshold=abnormal_threshold, text_threshold=text_threshold)
        fusion_started = time.perf_counter()
        fusion = fuse_leaf_health(leaf_result['detections'], abnormal_result['detections'])
        fusion['audit']['pipeline_ms'] = (time.perf_counter() - fusion_started) * 1000
        result = dict(leaf_result)
        result.update(mode='leaf_health', detections=fusion['detections'],
                      prompts={'leaf': leaf_prompt, 'abnormal': abnormal_prompt},
                      thresholds={'leaf': leaf_threshold, 'abnormal': abnormal_threshold,
                                  'text': text_threshold},
                      stages={'leaf': leaf_result, 'abnormal': abnormal_result, 'fusion': fusion['audit']},
                      unconfirmed_abnormal=fusion['unconfirmed_abnormal'], counts=fusion['counts'],
                      inference_ms=leaf_result['inference_ms'] + abnormal_result['inference_ms'],
                      pipeline_ms=(time.perf_counter() - started) * 1000)
        return result

    def predict(self, frame_bgr, prompt='a leaf.', box_threshold=.25, text_threshold=.25):
        """Detect a period-separated text prompt in an OpenCV uint8 BGR frame."""
        import numpy as np

        if (not isinstance(frame_bgr, np.ndarray) or frame_bgr.ndim != 3
                or frame_bgr.shape[2] != 3 or frame_bgr.size == 0
                or frame_bgr.dtype != np.uint8):
            raise ValueError('Expected a nonempty uint8 BGR image with three channels.')
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError('Enter a nonblank detection prompt, for example: a leaf.')
        if not (0 <= box_threshold <= 1 and 0 <= text_threshold <= 1):
            raise ValueError('Box and text thresholds must be between zero and one.')
        torch = self.torch
        self._synchronize()
        pipeline_start = time.perf_counter()
        rgb = np.ascontiguousarray(frame_bgr[:, :, ::-1])
        inputs = self.processor(images=rgb, text=prompt, return_tensors='pt', size=self.size)
        if inputs['input_ids'].shape[-1] > self.model.config.max_text_len:
            raise ValueError(f'Prompt is too long; use at most {self.model.config.max_text_len} tokens.')
        inputs = inputs.to(self.device)
        input_size = list(inputs['pixel_values'].shape[-2:])
        mixed_precision = (nullcontext() if self.precision == 'fp32' else
                           torch.autocast(device_type=self.device.type,
                                          dtype=torch.float16 if self.precision == 'fp16' else torch.bfloat16))
        self._synchronize()
        inference_start = time.perf_counter()
        with torch.inference_mode(), mixed_precision:
            outputs = self.model(**inputs)
        self._synchronize()
        inference_ms = (time.perf_counter() - inference_start) * 1000
        if not torch.isfinite(outputs.pred_boxes).all() or torch.isnan(outputs.logits).any():
            raise RuntimeError(f'Model produced nonfinite results with {self.precision}; retry using fp32.')
        result = self.processor.post_process_grounded_object_detection(
            outputs, inputs['input_ids'], threshold=box_threshold,
            text_threshold=text_threshold, target_sizes=[frame_bgr.shape[:2]])[0]
        labels = result.get('text_labels')
        if labels is None:
            labels = result.get('labels')
        if labels is None or any(not isinstance(label, str) for label in labels):
            raise RuntimeError('Grounding DINO postprocessor did not return text labels.')
        boxes = result['boxes'].detach().float().cpu().tolist()
        scores = result['scores'].detach().float().cpu().tolist()
        detections = [{'box': box, 'label': label, 'score': float(score)}
                      for box, label, score in zip(boxes, labels, scores)]
        self._synchronize()
        return {'detections': detections, 'inference_ms': inference_ms,
                'pipeline_ms': (time.perf_counter() - pipeline_start) * 1000,
                'device': str(self.device), 'input_size': input_size,
                'precision': self.precision}
