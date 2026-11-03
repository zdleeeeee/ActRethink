#!/usr/bin/env python3
"""qwen35-server deployment CLI for PPIO.

Env vars:
  PPIO_API_KEY   - PPIO API key
  HF_TOKEN       - HuggingFace token (for private repos)

Usage:
  python ppio.py products
  python ppio.py create --product-id <id> --image <registry/image:tag>
  python ppio.py wait <instance-id>
  python ppio.py list / get / stop / delete <id>
  python ppio.py prewarm --image <full-tag>
  python ppio.py prewarm-wait <task-id>
"""
import argparse
import json
import os
import sys
import time

import ppio_api as api

DEFAULT_IMAGE    = "image.ppinfra.com/prod-yyptvulyicxxvssnomkm/qwen35-server"
DEFAULT_PRODUCT  = "4090.16c62g"
DEFAULT_REGION   = "cn-south-1"
DEFAULT_REPO     = "WeihaoTan/yuanshen-bc-9b-noprivate"
DEFAULT_CKPT     = "checkpoint-18000"
SERVER_PORT      = 8000
SERVER_CMD       = "/start.sh"
# PPIO's built-in acceleration proxy — works for HuggingFace downloads
PPIO_PROXY       = "http://172.17.0.1:1081"


def _model_envs(model_repo, checkpoint):
    hf_token = os.environ.get("HF_TOKEN", "")
    if not hf_token:
        print("Warning: HF_TOKEN not set — will fail for private repos", file=sys.stderr)
    return [
        {"key": "HF_TOKEN",          "value": hf_token},
        {"key": "MODEL_REPO",        "value": model_repo},
        {"key": "MODEL_CHECKPOINT",  "value": checkpoint},
        {"key": "HTTP_PROXY",        "value": PPIO_PROXY},
        {"key": "HTTPS_PROXY",       "value": PPIO_PROXY},
    ]


# ── commands ──────────────────────────────────────────────────────────────────

def cmd_balance(_):
    print(json.dumps(api.get_balance(), indent=2))


def cmd_regions(_):
    print(json.dumps(api.list_regions(), indent=2))


def cmd_products(_):
    for p in api.list_products().get("data", []):
        gpu = p.get("resource_spec", {}).get("gpu") or {}
        price = p.get("pricing", {}).get("postpaid") or {}
        precision = p.get("pricing", {}).get("precision", 3)
        divisor = 10 ** precision
        print(
            f"{p['id']:40s}  {gpu.get('name',''):24s} {gpu.get('memory_gb', 0):3d}GB"
            f"  {p.get('inventory_state',''):6s}  deployable={p.get('deployable')}"
            f"  postpaid={price.get('final_price', 0) / divisor:.3f}/hr"
        )


def cmd_create(args):
    body = {
        "name":       args.name,
        "product_id": args.product_id,
        "image":      args.image,
        "billing":    {"mode": "postpaid"},
        "resource":   {"rootfs_size_gb": args.rootfs_gb, "gpu_num": 1},
        "ports":      [{"port": SERVER_PORT, "protocol": "http"}],
    }
    if not args.test:
        body["command"] = SERVER_CMD
        body["envs"] = _model_envs(args.model_repo, args.checkpoint)
    if args.regions:
        body["candidate_regions"] = args.regions.split(",")
    print(json.dumps(api.create_instance(body), indent=2))


def cmd_wait(args):
    while True:
        d = api.get_instance(args.id)
        status = d["status"]["status"]
        ep = (d.get("ports") or [{}])[0].get("endpoint", "")
        print(f"  {status}  {ep}", flush=True)
        if status in ("running", "stopped", "failed", "deleted"):
            if ep:
                print(f"endpoint: {ep}")
            print(f"log: {d['tools']['log']['instance_endpoint']}")
            break
        time.sleep(10)


def cmd_list(_):
    print(json.dumps(api.list_instances(), indent=2))


def cmd_get(args):
    print(json.dumps(api.get_instance(args.id), indent=2))


def cmd_stop(args):
    print(json.dumps(api.stop_instance(args.id), indent=2))


def cmd_delete(args):
    print(json.dumps(api.delete_instance(args.id), indent=2))


def cmd_prewarm(args):
    product_ids = args.product_ids.split(",") if args.product_ids else None
    print(json.dumps(api.create_prewarm(args.image, args.region, product_ids), indent=2))


def cmd_prewarm_list(_):
    print(json.dumps(api.list_prewarms(), indent=2))


def cmd_prewarm_get(args):
    print(json.dumps(api.get_prewarm(args.id), indent=2))


def cmd_prewarm_wait(args):
    while True:
        result = api.get_prewarm(args.id)
        status = result.get("status", {}).get("status", "unknown")
        print(f"  {status}", flush=True)
        if status in ("succeeded", "failed"):
            print(json.dumps(result, indent=2))
            break
        time.sleep(15)


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="qwen35-server PPIO deployment")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("balance")
    sub.add_parser("regions")
    sub.add_parser("products")

    p = sub.add_parser("create")
    p.add_argument("--name",        default="qwen35-server")
    p.add_argument("--product-id",  default=DEFAULT_PRODUCT)
    p.add_argument("--image",       default=DEFAULT_IMAGE)
    p.add_argument("--rootfs-gb",   type=int, default=50)
    p.add_argument("--regions",     default=DEFAULT_REGION)
    p.add_argument("--model-repo",  default=DEFAULT_REPO)
    p.add_argument("--checkpoint",  default=DEFAULT_CKPT)
    p.add_argument("--test",        action="store_true",
                   help="Skip model env vars and startup command (e.g. for nginx test)")

    p = sub.add_parser("wait");  p.add_argument("id")
    sub.add_parser("list")
    p = sub.add_parser("get");   p.add_argument("id")
    p = sub.add_parser("stop");  p.add_argument("id")
    p = sub.add_parser("delete"); p.add_argument("id")

    p = sub.add_parser("prewarm")
    p.add_argument("--image",       required=True)
    p.add_argument("--region",      default=DEFAULT_REGION)
    p.add_argument("--product-ids", default=DEFAULT_PRODUCT)

    sub.add_parser("prewarm-list")
    p = sub.add_parser("prewarm-get");  p.add_argument("id")
    p = sub.add_parser("prewarm-wait"); p.add_argument("id")

    args = parser.parse_args()
    {
        "balance":      cmd_balance,
        "regions":      cmd_regions,
        "products":     cmd_products,
        "create":       cmd_create,
        "wait":         cmd_wait,
        "list":         cmd_list,
        "get":          cmd_get,
        "stop":         cmd_stop,
        "delete":       cmd_delete,
        "prewarm":      cmd_prewarm,
        "prewarm-list": cmd_prewarm_list,
        "prewarm-get":  cmd_prewarm_get,
        "prewarm-wait": cmd_prewarm_wait,
    }[args.cmd](args)


if __name__ == "__main__":
    main()
