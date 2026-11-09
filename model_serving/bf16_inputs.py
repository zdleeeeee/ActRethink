"""Incremental image preparation for the single-session BF16 backend.

Follows upstream server.py::_tokenise: tokenize the unexpanded chat template,
then expand image placeholders using each frame's grid. Unlike the upstream
FP8 executor this keeps the checkpoint's official CPU image processor unchanged.
Only hashes and grids survive between requests, never old pixel tensors. The
caller must rebuild in full if the separate token/M-RoPE/KV guard rejects reuse.
Importing upstream server.py is unsafe: it loads FP8 weights at module scope.
"""
import base64
import hashlib
import io

from PIL import Image
import torch
from transformers import LogitsProcessor


class IncrementalInputs:
    def __init__(self, processor):
        self.processor = processor
        self.clear()

    def clear(self):
        self.keys = []
        self.grids = None
        self.processed_images = 0
        self.reused_images = 0

    def _process(self, urls):
        images = []
        for url in urls:
            if not url.startswith('data:image/') or ';base64,' not in url:
                raise ValueError('only inline base64 images are supported')
            with Image.open(io.BytesIO(base64.b64decode(url.split(',', 1)[1]))) as image:
                images.append(image.convert('RGB'))
        return self.processor.image_processor(images=images, return_tensors='pt')

    def prepare(self, text, urls, *, force_full=False):
        keys = [hashlib.sha256(url.encode()).hexdigest() for url in urls]
        reused = len(self.keys) if (not force_full and self.grids is not None
            and keys[:len(self.keys)] == self.keys) else 0
        processed = self._process(urls[reused:]) if len(urls) > reused else {}
        grids = processed.get('image_grid_thw')
        if reused:
            grids = torch.cat([self.grids, grids]) if grids is not None else self.grids

        # Reuse the official text defaults without sending old images through
        # decoding, resize, normalization or patchification. The original service
        # likewise tokenizes before expanding image placeholders.
        inputs = dict(self.processor(text=[text], return_tensors='pt'))
        image_id = self.processor.tokenizer.convert_tokens_to_ids(self.processor.image_token)
        placeholders = (inputs['input_ids'][0] == image_id).nonzero().flatten().tolist()
        if len(placeholders) != len(urls):
            raise ValueError(f'expected {len(urls)} image placeholders, got {len(placeholders)}')
        if placeholders:
            counts = (grids.prod(dim=-1) // self.processor.image_processor.merge_size**2).tolist()
            for key in ('input_ids', 'attention_mask', 'mm_token_type_ids'):
                if key not in inputs:
                    continue
                source = inputs[key]
                parts = []
                start = 0
                for index, count in zip(placeholders, counts):
                    parts.extend([source[:, start:index], source[:, index:index+1].expand(-1, count)])
                    start = index + 1
                parts.append(source[:, start:])
                inputs[key] = torch.cat(parts, dim=-1)
            # Full grids are metadata needed to validate the complete M-RoPE
            # prefix. Pixel data contains only new images, not these old grids.
            inputs['image_grid_thw'] = grids
        if 'pixel_values' in processed:
            inputs['pixel_values'] = processed['pixel_values']
        self.keys = keys
        self.grids = grids.clone() if grids is not None else None
        self.processed_images = len(urls) - reused
        self.reused_images = reused
        return inputs


class PhaseSampling(LogitsProcessor):
    """Same phase temperature/top-p, without copying generated history to CPU."""
    def __init__(self, tokenizer, prompt_len, force_thinking):
        self.prompt_len = prompt_len
        self.force_thinking = force_thinking
        self.thought_start = tokenizer.convert_tokens_to_ids('<|thought_start|>')
        self.ends = [tokenizer.convert_tokens_to_ids(token) for token in
            ('<|thought_end|>', '<|action_start|>', '<|action_end|>')]
        self.phase = None

    def __call__(self, ids, scores):
        if self.phase is None:
            self.phase = torch.zeros((ids.shape[0], 1), device=ids.device, dtype=torch.bool)
        if ids.shape[-1] == self.prompt_len:
            if self.force_thinking:
                scores.fill_(-float('inf'))
                scores[:, self.thought_start] = 0
            return scores
        last = ids[:, -1:]
        end = (last == self.ends[0]) | (last == self.ends[1]) | (last == self.ends[2])
        self.phase = (self.phase | (last == self.thought_start)) & ~end
        # Preserve scalar division rounding in BF16; materializing .6 as a
        # BF16 tensor first would change logits and potentially the top-p mask.
        scores = torch.where(self.phase, scores / .6, scores)
        ordered, indices = scores.sort(descending=True)
        probabilities = ordered.softmax(-1)
        remove = (probabilities.cumsum(-1) - probabilities >= .95) & self.phase
        return scores.scatter(1, indices, ordered.masked_fill(remove, -float('inf')))
