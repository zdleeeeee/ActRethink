"""System and current-segment text-prefix snapshots for the original FP8 executor.

Restores authoritative recurrent/attention state in-place so captured
CUDA graph addresses stay valid. A suffix prefill always follows restoration.
"""


class SystemPrefixCache:
    def __init__(self):
        self.key = self.snapshot = None
        self.control_key = self.control_snapshot = None
        self.last = {}

    def capture(self, ex, req):
        ex.stream_copy.synchronize()
        n, m = req.pos, int(ex.mtp_seq.item())
        return {
            "pos": n,
            "rope_pos": req.rope_pos,
            "mtp_pos": m,
            "kv": {i: [t[:, :n].clone() for t in pair] for i, pair in ex.kv.items()},
            "dn": {i: [pair[0].clone(), pair[1].clone()] for i, pair in ex.dn.items()},
            "mtp": [ex.mtp_kc[:, :m].clone(), ex.mtp_vc[:, :m].clone()],
            "mtp_inputs": {
                name: getattr(ex, name).clone()
                for name in ("mtp_hidden_in", "mtp_tok_in")
                if hasattr(ex, name)
            },
        }

    def restore(self, ex, req, snapshot=None):
        ex.stream_copy.synchronize()
        s = self.snapshot if snapshot is None else snapshot
        for i, pair in s["kv"].items():
            for dest, source in zip(ex.kv[i], pair):
                dest[:, : s["pos"]].copy_(source)
        for i, pair in s["dn"].items():
            for dest, source in zip(ex.dn[i][:2], pair):
                dest.copy_(source)
        ex.mtp_kc[:, : s["mtp_pos"]].copy_(s["mtp"][0])
        ex.mtp_vc[:, : s["mtp_pos"]].copy_(s["mtp"][1])
        for name, value in s["mtp_inputs"].items():
            getattr(ex, name).copy_(value)
        ex.kv_seq.fill_(s["pos"])
        ex.mtp_seq.fill_(s["mtp_pos"])
        req.pos, req.rope_pos = s["pos"], s["rope_pos"]
        ex.tail_unbacked = False

    def prefill(self, ex, req, ids, *, system_tokens, control_tokens=0, pixel_values=None, grid_thw=None):
        self.last = {"hit": False, "saved_tokens": 0}
        if req.pos or not 0 < system_tokens < ids.shape[1]:
            return ex.prefill(req, ids, pixel_values=pixel_values, grid_thw=grid_thw)
        cpu = getattr(ids, "_cpu_token_ids", None)
        if cpu is None:
            cpu = ids[0].tolist()
        key = (id(ex), str(ids.device), tuple(cpu[:system_tokens]))
        if self.key == key:
            self.restore(ex, req)
            self.last = {"hit": True, "saved_tokens": system_tokens}
        else:
            # Split on the exact system token boundary. Never cache an image.
            # A new prefix must not inherit graph inputs left by a previous
            # conversation: GraphExecutor.reset clears cursors, not these buffers.
            for name in ("mtp_hidden_in", "mtp_tok_in"):
                if hasattr(ex, name):
                    getattr(ex, name).zero_()
            prefix = ids[:, :system_tokens]
            prefix._cpu_token_ids = cpu[:system_tokens]
            ex.prefill(req, prefix)
            self.snapshot = self.capture(ex, req)
            self.key = key
        boundary = system_tokens
        if system_tokens < control_tokens < ids.shape[1]:
            control_key = (id(ex), str(ids.device), tuple(cpu[:control_tokens]))
            if self.control_key == control_key:
                self.restore(ex, req, self.control_snapshot)
                self.last.update(hit=True, saved_tokens=control_tokens, control_hit=True,
                                 saved_control_tokens=control_tokens-system_tokens)
            else:
                control = ids[:, system_tokens:control_tokens]
                control._cpu_token_ids = cpu[system_tokens:control_tokens]
                ex.prefill(req, control)
                self.control_snapshot = self.capture(ex, req)
                self.control_key = control_key
                self.last.update(control_hit=False, saved_control_tokens=0)
            boundary = control_tokens
        suffix = ids[:, boundary:]
        suffix._cpu_token_ids = cpu[boundary:]
        return ex.prefill(req, suffix, pixel_values=pixel_values, grid_thw=grid_thw)


def control_prefix_tokens(messages, ids, anchor, vision_start_id):
    """Cache only the segment anchor before the first image envelope.

    Require it at the beginning of the first user turn. No image, assistant
    reply or retained thought may enter this prefix, even on cold rebuilds.
    """
    if anchor is None:
        return 0
    first = next((m for m in messages if m["role"] == "user"), None)
    if first is None or not isinstance(first.get("content"), list):
        return 0
    parts = first["content"]
    if not parts or parts[0].get("type") != "text" or parts[0].get("text") != anchor:
        return 0
    if len(parts) < 2 or parts[1].get("type") not in ("image_url", "image"):
        return 0
    cpu = getattr(ids, "_cpu_token_ids", None)
    if cpu is None:
        cpu = ids[0].tolist()
    try:
        return cpu.index(vision_start_id)
    except ValueError:
        return 0
