"""Exact-prefix guards for Qwen3.5's attention + recurrent state cache.

The hybrid cache cannot safely be cropped like a plain attention KV cache.
Reuse requires an identical token, M-RoPE position and historical-image prefix;
otherwise rebuild it in full. The final sampled token may remain unbacked and
is deliberately included in the next request's prefill suffix.
"""


class PrefixCache:
    def __init__(self):
        self.clear()

    def clear(self):
        self.kv = None
        self.ids = None
        self.positions = None
        self.images = []

    def match(self, ids, positions, images):
        import torch
        if self.kv is None:
            return 0
        count = self.kv.get_seq_length()
        if count <= 0 or self.ids.shape[-1] != count or ids.shape[-1] <= count:
            return 0
        if images[:len(self.images)] != self.images:
            return 0
        if not torch.equal(ids[:, :count].cpu(), self.ids):
            return 0
        if not torch.equal(positions[..., :count].cpu(), self.positions):
            return 0
        return count

    def commit(self, kv, ids, positions, images):
        count = kv.get_seq_length()
        if ids.shape[-1] != count or positions.shape[-1] != count:
            raise ValueError('cache/token/position length mismatch')
        self.kv = kv
        self.ids = ids.detach().cpu().clone()
        self.positions = positions.detach().cpu().clone()
        self.images = list(images)


def full_positions(model, inputs):
    import torch
    vision, deltas = model.model.get_rope_index(inputs['input_ids'],
        image_grid_thw=inputs.get('image_grid_thw'),
        attention_mask=inputs.get('attention_mask'), mm_token_type_ids=inputs.get('mm_token_type_ids'))
    text = torch.arange(inputs['input_ids'].shape[-1]).view(1, 1, -1)
    return torch.cat([text, vision.cpu()], dim=0), deltas


def uncached_images(inputs, count):
    result = dict(inputs)
    grids = result.get('image_grid_thw')
    if grids is not None and count:
        offset = int(grids[:count].prod(dim=-1).sum())
        result['pixel_values'] = result['pixel_values'][offset:]
        result['image_grid_thw'] = grids[count:]
        if len(result['image_grid_thw']) == 0:
            result.pop('pixel_values')
            result.pop('image_grid_thw')
    return result
