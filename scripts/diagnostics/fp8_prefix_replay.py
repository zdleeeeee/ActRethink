"""GPU prefill-only replay using the repository FP8 executor and fixed recorded replies.

Teacher-forced assistant prefill is NOT autoregressive/MTP decode latency.
No game or external S2 API is started. Each pass resets its own local session.
"""

import argparse
import base64
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stride", type=int, default=4)
    args = parser.parse_args()
    if args.stride < 1:
        parser.error("stride must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "evaluation-main"))
    from eval.minecraft.coordination import SegmentContext

    config = json.loads((args.episode / "config.json").read_text())
    goal = config["original_instruction"]
    trace = [
        json.loads(l)
        for l in (args.episode / "execution.jsonl").read_text().splitlines()
    ]
    trace = [
        r for r in trace if r.get("step") and r.get("raw_output") and not r.get("error")
    ][:: args.stride]
    template = (
        (args.episode.parents[3] / "minecraft_system_prompt.txt")
        .read_text()
        .replace("<thinking_mode>", "Adaptive Thinking")
    )
    inputs = []
    for r in trace:
        data = (args.episode / r["frame"]).read_bytes()
        inputs.append(
            {
                "context": r["instruction"],
                "reply": r["raw_output"],
                "step": r["step"],
                "image_b64": base64.b64encode(data).decode(),
                "image_sha256": hashlib.sha256(data).hexdigest(),
            }
        )
    (args.output / "inputs.json").write_text(json.dumps(inputs, ensure_ascii=False))
    manifest = {
        "scope": "FP8 GPU prefill-only; teacher-forced replies, no autoregressive decode",
        "episode": str(args.episode),
        "turns": len(inputs),
        "stride": args.stride,
        "order": [
            "dynamic_system_v1",
            "segmented_control_v3",
            "segmented_cached",
            "segmented_cached",
            "segmented_control_v3",
            "dynamic_system_v1",
        ],
        "inputs_sha256": hashlib.sha256(
            (args.output / "inputs.json").read_bytes()
        ).hexdigest(),
        "source_sha256": {
            name: hashlib.sha256((root / name).read_bytes()).hexdigest()
            for name in [
                "scripts/diagnostics/fp8_prefix_replay.py",
                "evaluation-main/eval/minecraft/coordination.py",
                "qwen3.5-weihao-history_reasoning_1004/server.py",
            ]
        },
    }
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2)
    )
    import os, fcntl

    lease = Path("/tmp") / f"actrethink-gpus-{os.getuid()}" / "gpu_0.lock"
    lease.parent.mkdir(exist_ok=True)
    with lease.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        sys.path.insert(0, str(root / "qwen3.5-weihao-history_reasoning_1004"))
        import server as s
        import torch

        s._context_scheme = "reasoning_reprefill"
        s._reasoning_history_rounds = 15
        s._force_thinking_steps = -1
        s._idle_secs = 3600
        records = []
        events = []
        s._emit = lambda event: events.append(dict(event))
        from system_prefix_cache import SystemPrefixCache

        current = {}
        prefix_cache = SystemPrefixCache()
        segment = None
        mode = None

        def teacher_prefill(
            messages, images, max_tokens, image_wh, force_thinking=False
        ):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            ids, pv, thw = s._tokenise(messages, images)
            reply = current["reply"]
            answer = s._processor.tokenizer(
                reply.removesuffix("<|im_end|>") + "<|im_end|>\n",
                return_tensors="pt",
                add_special_tokens=False,
            ).input_ids.to(s.DEVICE)
            s._check_capacity(ids.shape[1] + max(2048, answer.shape[1]) + 3)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            before = s._state.req.pos
            rope = s._state.req.rope_pos
            mtp = s._executor.mtp_seq.item()
            saved = 0
            if mode == "segmented_cached":
                logits, _ = prefix_cache.prefill(
                    s._executor,
                    s._state.req,
                    ids,
                    system_tokens=s._state.system_prefix,
                    pixel_values=pv,
                    grid_thw=thw,
                )
                saved = prefix_cache.last["saved_tokens"]
            else:
                s._executor.prefill(s._state.req, ids, pixel_values=pv, grid_thw=thw)
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            # Back the exact recorded reply into the cache instead of sampling it.
            s._executor.prefill(s._state.req, answer)
            torch.cuda.synchronize()
            t3 = time.perf_counter()
            s._state.context_initialized = True
            s._state.pending_close = False
            s._state.pending_tail = None
            s._state.pending_closed_by_reply = False
            timing = {
                "started_thinking": reply.startswith("<|thought_start|>"),
                "net_rope": s._state.req.rope_pos - rope,
                "net_mtp": s._executor.mtp_seq.item() - mtp,
                "carried_prev": 0,
                "n_prefill_tok": ids.shape[1] - saved,
                "saved_system_tokens": saved,
                "preprocess_ms": (t1 - t0) * 1000,
                "prefill_ms": (t2 - t1) * 1000,
                "teacher_reply_ms": (t3 - t2) * 1000,
            }
            return reply, s._state.req.pos - before, timing

        s._prefill_and_decode = teacher_prefill

        def turn(row, protocol):
            current.update(row)
            if protocol.startswith("segmented"):
                system, text, reset = segment.prepare(
                    json.loads(row["context"])["s2_guidance"]
                )
                if reset:
                    s._do_reset(source="api")
            else:
                system, text = template.replace("<instruction>", row["context"]), None
            content = [
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/jpeg;base64," + row["image_b64"]},
                }
            ]
            if text:
                content.insert(0, {"type": "text", "text": text})
            messages = [
                {"role": "system", "content": system},
                {"role": "user", "content": content},
            ]
            reply, stats = s._handle_chat(messages, 2048)
            s._record_history(messages[-1], reply)
            s._advance_context_window()
            return stats

        # Warm kernels outside measurement; reset before every measured pass.
        for row in inputs[:3]:
            turn(row, "dynamic_system_v1")
        for pass_index, protocol in enumerate(manifest["order"]):
            mode = protocol
            segment = SegmentContext(template, goal)
            s._do_reset(source="api")
            events.clear()
            with (args.output / f"pass_{pass_index}.jsonl").open(
                "w", buffering=1
            ) as out:
                for index, row in enumerate(inputs):
                    start = len(events)
                    stats = turn(row, protocol)
                    record = {
                        "pass": pass_index,
                        "protocol": protocol,
                        "index": index,
                        "step": row["step"],
                        **stats,
                        "events": events[start:],
                    }
                    records.append(record)
                    out.write(json.dumps(record, ensure_ascii=False) + "\n")
            print("completed", pass_index, protocol, flush=True)
        # Independent correctness check AFTER measurements: identical split
        # prefill from clean state vs restored system state, then real MTP decode.
        checks = []
        # Deterministic eager prefill proposals: the reused prefix otherwise
        # intentionally skips RNG draws made when recomputing that prefix.
        s.infer._gumbel_argmax = lambda logits: logits.argmax(-1)
        for row in (inputs[0], inputs[len(inputs) // 2]):
            control = SegmentContext(template, goal)
            system, text, _ = control.prepare(json.loads(row["context"])["s2_guidance"])
            messages = [
                {"role": "system", "content": system},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": text},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": "data:image/jpeg;base64," + row["image_b64"]
                            },
                        },
                    ],
                },
            ]
            ids, pv, thw = s._tokenise(
                messages, [(base64.b64decode(row["image_b64"]), True)]
            )
            n = s._measure_system_prefix(system)
            cache = SystemPrefixCache()
            answers = []
            states = []
            logits_list = []
            for attempt in range(2):
                s._executor.reset()
                req = s.Req()
                if attempt == 0:
                    s._executor.mtp_hidden_in.zero_()
                    s._executor.mtp_tok_in.zero_()
                logits, draft = cache.prefill(
                    s._executor,
                    req,
                    ids,
                    system_tokens=n,
                    pixel_values=pv,
                    grid_thw=thw,
                )
                logits_list.append(logits.clone())
                torch.manual_seed(123)
                first = logits[0, -1].argmax().reshape(1, 1)
                tokens, _, _ = s._executor.run(req, first, draft, max_new_tokens=24)
                answers.append(tokens)
                states.append(cache.capture(s._executor, req))
            torch.testing.assert_close(logits_list[0], logits_list[1], rtol=0, atol=0)
            assert (
                answers[0] == answers[1]
            ), "MTP output differs after prefix restoration"
            for key in ("pos", "rope_pos", "mtp_pos"):
                assert states[0][key] == states[1][key]
            for bucket in ("kv", "dn"):
                for layer in states[0][bucket]:
                    for a, b in zip(states[0][bucket][layer], states[1][bucket][layer]):
                        torch.testing.assert_close(a, b, rtol=0, atol=0)
            for a, b in zip(states[0]["mtp"], states[1]["mtp"]):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
            checks.append(
                {
                    "step": row["step"],
                    "logits_bit_equal": True,
                    "mtp_tokens_equal": True,
                    "authoritative_state_bit_equal": True,
                    "cache_hit": cache.last["hit"],
                }
            )
        (args.output / "correctness.json").write_text(json.dumps(checks, indent=2))
        import numpy as np

        summary = {}
        for protocol in dict.fromkeys(manifest["order"]):
            rows = [r for r in records if r["protocol"] == protocol]
            # All-turn totals; latency excludes first cold turn of each pass.
            steady = [r for r in rows if r["index"] > 0]
            summary[protocol] = {
                "turns": len(rows),
                "system_prompt_changed": sum(
                    e.get("source") == "system_prompt_changed"
                    for r in rows
                    for e in r["events"]
                ),
                "capacity_or_reasoning_resets": sum(
                    e.get("source") == "reasoning_reprefill"
                    for r in rows
                    for e in r["events"]
                ),
                "cold_turns": sum(r["cold_start"] for r in rows),
                "prefill_tokens": sum(r["n_prefill_tok"] for r in rows),
                "prefill_ms": {
                    f"p{p}": float(np.percentile([r["prefill_ms"] for r in steady], p))
                    for p in (50, 95)
                },
                "preprocess_ms": {
                    f"p{p}": float(
                        np.percentile([r["preprocess_ms"] for r in steady], p)
                    )
                    for p in (50, 95)
                },
            }
        (args.output / "summary.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
