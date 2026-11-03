#!/usr/bin/env python3
"""Thin PPIO GPU API v2 client — no business logic."""
import json
import os
import sys
import urllib.error
import urllib.request

API_BASE = "https://api.ppio.com"


def api_key():
    key = os.environ.get("PPIO_API_KEY", "")
    if not key:
        sys.exit("PPIO_API_KEY env var required")
    return key


def request(method, path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        f"{API_BASE}{path}", data=data,
        headers={
            "Authorization": f"Bearer {api_key()}",
            "Content-Type": "application/json",
        },
        method=method,
    )
    try:
        with urllib.request.urlopen(req) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        sys.exit(f"HTTP {e.code}: {e.read().decode()}")


# ── instances ─────────────────────────────────────────────────────────────────

def create_instance(body):
    return request("POST", "/gpus/v2/instances", body)

def list_instances():
    return request("GET", "/gpus/v2/instances")

def get_instance(instance_id):
    return request("GET", f"/gpus/v2/instances/{instance_id}")

def stop_instance(instance_id):
    return request("POST", f"/gpus/v2/instances/{instance_id}/stop")

def delete_instance(instance_id):
    return request("DELETE", f"/gpus/v2/instances/{instance_id}")


# ── prewarm ───────────────────────────────────────────────────────────────────

def create_prewarm(image, region_id, product_ids=None):
    body = {"image": image, "region_id": region_id}
    if product_ids:
        body["product_ids"] = product_ids
    return request("POST", "/gpus/v2/prewarm-tasks", body)

def list_prewarms():
    return request("GET", "/gpus/v2/prewarm-tasks")

def get_prewarm(task_id):
    return request("GET", f"/gpus/v2/prewarm-tasks/{task_id}")


# ── catalog ───────────────────────────────────────────────────────────────────

def get_balance():
    return request("GET", "/v3/user")

def list_regions():
    return request("GET", "/gpus/v2/regions")

def list_products():
    return request("GET", "/gpus/v2/products?type=gpu&category=instance")
