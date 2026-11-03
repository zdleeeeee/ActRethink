#!/bin/bash
# Assemble a loadable checkpoint dir for ltzheng/Qwen3.5-9B-General-Game-2700.
#
# The HF export carries the *base* Qwen/Qwen3.5-9B tokenizer: 33 added tokens,
# missing <|action_start|> <|action_end|> <|action_sep|> <|thought_start|>
# <|thought_end|> at 248077-248081.  The model is trained on those ids and still
# emits them (lm_head row 248077 has norm 0.995 against a 0.427 untrained floor),
# so with the exported tokenizer the prompt's tags shred into 6 plain-text pieces
# each and the reply mixes both forms and never terminates.  See progress.md.
#
# gi_llava_bc700_mix_5epoch's tokenizer is byte-identical to the exported one in
# BPE vocab, merges, normalizer, pre_tokenizer, post_processor, decoder and all 33
# shared added tokens -- it differs *only* by those five entries.  So we take it
# wholesale rather than patching: same result, nothing hand-edited.
#
# Weights are symlinked, not copied.  The links point into the Linux-side HF
# cache, so this dir resolves under WSL only -- which is all that is needed, as
# the Windows harness reaches the model over HTTP and never reads the checkpoint.
set -euo pipefail

SRC="${SRC:-$HOME/.cache/huggingface/hub/models--ltzheng--Qwen3.5-9B-General-Game-2700/snapshots/457b4ecb265299bf471811e7a2ce5b733d9afde2}"
TOK="${TOK:-/mnt/e/gi_llava_bc700_mix_5epoch/step-400}"
DST="${DST:-/mnt/e/gg2700}"

[ -d "$SRC" ] || { echo "error: SRC not found: $SRC" >&2; exit 1; }
[ -d "$TOK" ] || { echo "error: TOK not found: $TOK" >&2; exit 1; }
if [ -e "$DST" ]; then
  echo "error: $DST already exists — remove it or set DST=<other>" >&2
  exit 1
fi

mkdir -p "$DST"

# Everything except the tokenizer comes from the new export, by symlink.
for f in "$SRC"/*; do
  b=$(basename "$f")
  case "$b" in
    tokenizer.json|tokenizer_config.json) continue ;;
  esac
  ln -s "$(readlink -f "$f")" "$DST/$b"
done

# The tokenizer comes from the old checkpoint, as real files: this is the fix,
# and it should not silently follow that checkpoint if it is ever moved.
cp "$TOK/tokenizer.json" "$TOK/tokenizer_config.json" "$DST/"
chmod 644 "$DST/tokenizer.json" "$DST/tokenizer_config.json"

echo "built $DST"
python3 - "$DST" <<'EOF'
import sys, json
from transformers import AutoTokenizer
d = sys.argv[1]
tk = AutoTokenizer.from_pretrained(d, trust_remote_code=True)
s = "<|action_start|>0 0 0<|action_sep|> W Shift<|action_end|>"
ids = tk.encode(s, add_special_tokens=False)
assert tk.decode(ids) == s, "tokenizer round-trip mismatch"
for i, name in ((248077, "action_start"), (248078, "action_end"), (248079, "action_sep"),
                (248080, "thought_start"), (248081, "thought_end")):
    assert tk.decode([i]) == f"<|{name}|>", f"id {i} does not decode to {name}"
cfg = json.load(open(f"{d}/config.json"))
assert cfg["text_config"]["vocab_size"] == 248320, "unexpected vocab_size"
n = len(json.load(open(f"{d}/model.safetensors.index.json"))["weight_map"])
assert n == 775, f"expected 775 tensors, found {n}"
print(f"verified: len(tk)={len(tk)}, {len(ids)} ids for the action probe, {n} tensors")
EOF
