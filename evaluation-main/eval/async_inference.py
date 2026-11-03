"""Inference worker shared by the one-observation-delayed runners."""

import json

from env.const_var import EMPTY_ACTION, NUM_CHUNK


def infer_action(model_client, frame, instruction, system_message,
                 observation_index, process_frame, parse_output):
    """Return an action and its log record; only the caller writes the log."""
    record = {"observation_index": observation_index, "instruction": instruction,
              "processed_frame": None, "raw_output": None}
    try:
        processed = process_frame(frame)
        record["processed_frame"] = processed
        content = ([{"type": "image_url", "image_url": f"data:image/jpeg;base64,{processed}"}]
                   if processed else [])
        output = model_client.complete([system_message, {"role": "user", "content": content}])
        record["raw_output"] = output
        thought, action = parse_output(output)
    except Exception as exc:
        thought, action = "", [EMPTY_ACTION] * NUM_CHUNK
        record.update(error=str(exc), fallback="empty_action")
        print(f"Observation {observation_index} inference error: {exc}; "
              f"raw output: {record['raw_output']!r}", flush=True)
    record.update(thought=thought, action_string=action)
    return thought, action, record


def write_record(fout, record, step, action_observation_index):
    # action_string is the newly inferred action, for the following step.
    # executed_action_observation_index identifies the action used this step.
    record.update(step=step, executed_action_observation_index=action_observation_index)
    fout.write(json.dumps(record, ensure_ascii=False) + "\n")
    fout.flush()
