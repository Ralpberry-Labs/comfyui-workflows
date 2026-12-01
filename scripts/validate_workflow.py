#!/usr/bin/env python3
"""Static checks for ComfyUI API-format workflow JSON (the format from "Export (API)").

Checks: every link points at an existing node, output slot indexes are in range for
known core nodes, the graph has no cycles, and at least one output node exists.
Unknown (custom) node types are allowed; only their links are checked.

    python3 scripts/validate_workflow.py workflows/*.api.json
"""

from __future__ import annotations

import json
import sys
from typing import Dict, List

# Number of outputs for common core nodes. Output order matters for links: ["node_id", slot].
KNOWN_OUTPUTS: Dict[str, int] = {
    "CheckpointLoaderSimple": 3,   # MODEL, CLIP, VAE
    "CLIPTextEncode": 1,           # CONDITIONING
    "EmptyLatentImage": 1,         # LATENT
    "KSampler": 1,                 # LATENT
    "KSamplerAdvanced": 1,
    "VAEDecode": 1,                # IMAGE
    "VAEEncode": 1,                # LATENT
    "VAEEncodeForInpaint": 1,      # LATENT
    "VAELoader": 1,
    "LoadImage": 2,                # IMAGE, MASK
    "SaveImage": 0,
    "PreviewImage": 0,
    "LoraLoader": 2,               # MODEL, CLIP
    "LatentUpscaleBy": 1,
    "LatentUpscale": 1,
    "UpscaleModelLoader": 1,
    "ImageUpscaleWithModel": 1,
    "ImageScale": 1,
    "ImageScaleBy": 1,
    "ControlNetLoader": 1,
    "ControlNetApplyAdvanced": 2,  # positive, negative
}
OUTPUT_NODES = {"SaveImage", "PreviewImage", "SaveAnimatedWEBP", "SaveVideo", "SaveAudio"}


def is_link(value) -> bool:
    return (
        isinstance(value, list) and len(value) == 2
        and isinstance(value[0], str) and isinstance(value[1], int)
    )


def validate(graph: dict) -> List[str]:
    errors: List[str] = []
    if not isinstance(graph, dict) or not graph:
        return ["workflow must be a non-empty JSON object of nodes"]
    if "nodes" in graph and "links" in graph:
        return ["this is the UI (editor) format; export with 'Export (API)' instead"]

    edges: Dict[str, List[str]] = {nid: [] for nid in graph}
    for nid, node in graph.items():
        ctype = node.get("class_type")
        if not ctype:
            errors.append(f"node {nid}: missing class_type")
            continue
        if not isinstance(node.get("inputs"), dict):
            errors.append(f"node {nid} ({ctype}): missing inputs object")
            continue
        for name, value in node["inputs"].items():
            if not is_link(value):
                continue
            src, slot = value
            if src not in graph:
                errors.append(f"node {nid} ({ctype}).{name}: links to missing node {src}")
                continue
            edges[nid].append(src)
            src_type = graph[src].get("class_type")
            n_out = KNOWN_OUTPUTS.get(src_type)
            if n_out is not None and not 0 <= slot < n_out:
                errors.append(
                    f"node {nid} ({ctype}).{name}: slot {slot} out of range for {src_type} ({n_out} outputs)"
                )

    # cycle detection (DFS with colors)
    WHITE, GREY, BLACK = 0, 1, 2
    color = {n: WHITE for n in graph}

    def visit(n: str) -> bool:
        color[n] = GREY
        for m in edges.get(n, []):
            if color[m] == GREY or (color[m] == WHITE and visit(m)):
                return True
        color[n] = BLACK
        return False

    if any(color[n] == WHITE and visit(n) for n in list(graph)):
        errors.append("graph contains a cycle")

    if not any(node.get("class_type") in OUTPUT_NODES for node in graph.values()):
        errors.append("no output node (SaveImage, PreviewImage, ...): ComfyUI would refuse to run it")
    return errors


def main(paths: List[str]) -> int:
    bad = 0
    for p in paths:
        with open(p, encoding="utf-8") as f:
            errs = validate(json.load(f))
        if errs:
            bad += 1
            print(f"FAIL {p}")
            for e in errs:
                print(f"  - {e}")
        else:
            print(f"ok   {p}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
