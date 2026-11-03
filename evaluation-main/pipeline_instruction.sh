#!/usr/bin/env bash
# pipeline_instruction.sh — CP2077 单 session 完整处理流程
#
# 流程:
#   1. align_jsonl  : 原始 JSONL → aligned JSONL（只保留视频范围内的行）
#   2. instruction  : aligned JSONL → .caption.json/.txt（caption/instruction/reasoning），同时写回 aligned JSONL
#   3. signal_subtitle : aligned JSONL → 软字幕 MKV（ASS 轨道嵌入，顶部+底部双轨，视频流 copy 几乎即时）
#
# 用法:
#   bash pipeline_instruction.sh \
#     --jsonl  "raw_data/KeyMouseScript/2026_06_06_00_14_59_unknown/2026-06-06 00-13-17.jsonl" \
#     --video  "raw_data/KeyMouseScript/2026_06_06_00_14_59_unknown/video.mkv" \
#     --out    "output/2026_06_06_00_14_59_unknown"
#
# 可选参数:
#   --llm               启用 LLM 标注（默认开启；需要 .env 里配好 OPENROUTER_API_KEY）
#   --no-llm            跳过 LLM 标注（只做分段/固定文案/字幕封装，调试或省额度时用）
#   --model  <id>       LLM 模型 ID（默认 google/gemini-3.1-flash-lite，已默认开启 thinking）
#   --skip-types <t..>  跳过 LLM 的段类型（默认 session_reset）
#   --no-qc             关闭 instruction 质检层

set -euo pipefail
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1

JSONL=""
VIDEO=""
OUT_DIR=""
LLM=1
MODEL="google/gemini-3.5-flash"
SKIP_TYPES="session_reset"
VISUAL_REFINE=1
VISUAL_REFINE_LIMIT=80
VISUAL_REFINE_WORKERS=4
QC=0
QC_WORKERS=4
QC_MIN_DURATION=2.0

usage() {
    echo "用法: bash $0 --jsonl <path> --video <path> --out <dir> [--no-llm]"
    echo ""
    echo "可选参数:"
    echo "  --llm                         启用 LLM 标注（默认）"
    echo "  --no-llm                      跳过 LLM 标注"
    echo "  --model <id>                  LLM 模型 ID"
    echo "  --skip-types \"session_reset\"  跳过 LLM 的段类型"
    echo "  --no-visual-refine            关闭电梯/电脑/手机等视觉二次切分"
    echo "  --visual-refine-limit <n>     最多检查 n 个视觉候选段"
    echo "  --visual-refine-workers <n>   视觉二次切分并发请求数"
    echo "  --qc                          开启 instruction 质检层（默认关闭）"
    echo "  --no-qc                       关闭 instruction 质检层"
    echo "  --qc-workers <n>              instruction 质检并发请求数"
    echo "  --qc-min-duration <s>        质检：短于此秒数的段直接判不保留（默认 2.0）"
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    usage
    exit 0
fi

if [[ -n "${PYTHON_BIN:-}" ]]; then
    PYTHON_CMD=("$PYTHON_BIN")
elif command -v python >/dev/null 2>&1; then
    PYTHON_CMD=(python)
elif command -v python3 >/dev/null 2>&1; then
    PYTHON_CMD=(python3)
elif command -v py >/dev/null 2>&1; then
    PYTHON_CMD=(py -3)
elif [[ -x /mnt/host/d/ProgramData/Anaconda3/python.exe ]]; then
    PYTHON_CMD=(/mnt/host/d/ProgramData/Anaconda3/python.exe)
elif [[ -x /mnt/host/c/Python310/python.exe ]]; then
    PYTHON_CMD=(/mnt/host/c/Python310/python.exe)
else
    echo "[错误] 未找到 Python。请把 python 加入 Git Bash PATH，或设置 PYTHON_BIN 后运行。"
    exit 1
fi

while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help)    usage; exit 0 ;;
        --jsonl)       JSONL="$2";       shift 2 ;;
        --video)       VIDEO="$2";       shift 2 ;;
        --out)         OUT_DIR="$2";     shift 2 ;;
        --llm)         LLM=1;            shift   ;;
        --no-llm)      LLM=0;            shift   ;;
        --model)       MODEL="$2";       shift 2 ;;
        --skip-types)  SKIP_TYPES="$2";  shift 2 ;;
        --no-visual-refine) VISUAL_REFINE=0; shift ;;
        --visual-refine-limit) VISUAL_REFINE_LIMIT="$2"; shift 2 ;;
        --visual-refine-workers) VISUAL_REFINE_WORKERS="$2"; shift 2 ;;
        --qc) QC=1; shift ;;
        --no-qc) QC=0; shift ;;
        --qc-workers) QC_WORKERS="$2"; shift 2 ;;
        --qc-min-duration) QC_MIN_DURATION="$2"; shift 2 ;;
        *) echo "[错误] 未知参数: $1"; exit 1 ;;
    esac
done

if [[ -z "$JSONL" || -z "$VIDEO" || -z "$OUT_DIR" ]]; then
    usage
    exit 1
fi

mkdir -p "$OUT_DIR"

STEM=$(basename "$JSONL" .jsonl)
ALIGNED_JSONL="$OUT_DIR/${STEM}.aligned.jsonl"
CAPTION_STEM="$OUT_DIR/${STEM}.caption"
ASS_PATH="$OUT_DIR/video.signals.ass"
OUT_VIDEO="$OUT_DIR/video.signals.mkv"

echo ""
echo "====== Step 1: align_jsonl ======"
"${PYTHON_CMD[@]}" -m env.cyberpunk.align_jsonl \
    --jsonl  "$JSONL" \
    --video  "$VIDEO" \
    --out    "$ALIGNED_JSONL" \
    --video-only

echo ""
echo "====== Step 2: instruction ======"
CAPTION_ARGS=()
if [[ $LLM -eq 1 ]]; then
    echo "[LLM] enabled: model=$MODEL, skip-types=$SKIP_TYPES"
    CAPTION_ARGS+=(--llm --model "$MODEL")
    # 把空格分隔的 skip-types 展开为多个参数
    read -ra SKIP_ARR <<< "$SKIP_TYPES"
    CAPTION_ARGS+=(--skip-types "${SKIP_ARR[@]}")
    CAPTION_ARGS+=(--visual-refine-limit "$VISUAL_REFINE_LIMIT")
    CAPTION_ARGS+=(--visual-refine-workers "$VISUAL_REFINE_WORKERS")
    if [[ $VISUAL_REFINE -eq 0 ]]; then
        CAPTION_ARGS+=(--no-visual-refine)
    fi
    CAPTION_ARGS+=(--qc-workers "$QC_WORKERS")
    CAPTION_ARGS+=(--qc-min-duration "$QC_MIN_DURATION")
    if [[ $QC -eq 1 ]]; then
        CAPTION_ARGS+=(--qc)
    else
        CAPTION_ARGS+=(--no-qc)
    fi
else
    echo "[LLM] disabled: use --llm to enable or remove --no-llm"
fi
"${PYTHON_CMD[@]}" -m env.cyberpunk.instruction \
    "$ALIGNED_JSONL" \
    --out "$CAPTION_STEM" \
    --video "$VIDEO" \
    "${CAPTION_ARGS[@]+"${CAPTION_ARGS[@]}"}"

echo ""
echo "====== Step 3: signal_subtitle (软字幕 mux) ======"
"${PYTHON_CMD[@]}" -m env.cyberpunk.signal_subtitle \
    --jsonl     "$ALIGNED_JSONL" \
    --video     "$VIDEO" \
    --caption-json "${CAPTION_STEM}.json" \
    --out-ass   "$ASS_PATH" \
    --out-video "$OUT_VIDEO"

echo ""
echo "====== 完成 ======"
echo "  aligned JSONL : $ALIGNED_JSONL"
echo "  caption JSON  : ${CAPTION_STEM}.json"
echo "  caption TXT   : ${CAPTION_STEM}.txt"
echo "  output video  : $OUT_VIDEO"
