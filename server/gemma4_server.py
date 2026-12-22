# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 gemma4-26b-bitcos-arc770 contributors
#
# Based on gemma4_server.py from
# TheSanchezian/Gemma-4-26B-A4B-BITCOS-Ternary-OpenVINO-A770 (Apache-2.0).
# See NOTICE for attribution. Local modifications relative to upstream:
#   - GPU device-name alias (GPU.0/GPU.1 -> available GPU) with CPU fallback
#   - compile-cache guards (plugin_guard / guard via ops/cache_guard.py)
#   - adaptive think budget with answer-room clamp, robust flag parsing,
#     reasoning_content / reasoning_tokens, forced think-channel closing
#   - /api/v0/models (LM Studio style), enriched /health and /v1/models
#   - default port 1234
#   - data-folder fallback (cwd) for mtp/ and vision_int8_ov/ when the server
#     runs from the repository folder while the data lives in -DataDir
#   - canonical Gemma 4 tool calling: tool declarations in the prompt, tool
#     call / tool response rendering, <|tool_call> parsing, SSE tool_calls
#     deltas, finish_reason "tool_calls", stop at <tool_call|>
r"""OpenAI-compatible OpenVINO GPU server for Gemma 4 26B-A4B Mixed-Ternary + Unmerged LoRA.

Runs on OpenVINO 2026.4.1 GPU plugin + tokenizers (installed by the repository
scripts in a local venv; see README.md and docs/usage.md).

Endpoints:
  - GET  /health
  - GET  /v1/models
  - POST /v1/chat/completions  (non-streaming JSON and SSE streaming)

Features:
  - Native Gemma 4 chat template (<bos><|turn>system\n<|think|>\n...<turn|>\n<|turn>user\n...<turn|>\n<|turn>model\n)
  - Clean channel splitting: <|channel>thought\n...<channel|> -> reasoning_content, final answer -> content
  - Canonical Gemma 4 tool calling (tools / tool_calls / tool responses, streaming and non-streaming)
  - Optional Prompt Lookup Decoding (--pld): n-gram self-drafting using logits_start=[-K] + safe KV rollback
  - Accurate usage & timing reporting (prompt_tokens, completion_tokens, tok/s)
"""
from __future__ import annotations

import argparse
import base64
import importlib.util
import io
import json
import math
import os
import re
import sys
import tempfile
import threading
import time
import urllib.parse
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent


def _find_data_file(rel: str):
    """Locate a runtime data file (mtp/, vision_int8_ov/) in the data folder.

    The server may live in the repository (server/gemma4_server.py) while the
    model package lives in another data folder: scripts/gemma4.ps1 and
    scripts/start_gemma4_server.bat start the server with the data folder as
    working directory and pass absolute --model/--tokenizer/--ops/--cache
    paths.  Look next to this script first (upstream layout), then in the
    current working directory (data folder).
    """
    for base in (SCRIPT_DIR, Path.cwd()):
        p = base / rel
        if p.exists():
            return p
    return None


EOS_IDS = {1, 106}  # <eos>, <turn|>
BOI_TOKEN_ID = 255999
IMAGE_TOKEN_ID = 258880
EOI_TOKEN_ID = 258882
VIDEO_TOKEN_ID = 258884
MEDIA_PLACEHOLDER_IDS = {BOI_TOKEN_ID, IMAGE_TOKEN_ID, EOI_TOKEN_ID, VIDEO_TOKEN_ID}
EMBED_SCALE = float(math.sqrt(2816.0))
THINK_START_TAG = "<|channel>thought\n"
THINK_START_ALT = "<|channel>thought"
THINK_END_TAG = "<channel|>"
MAX_KV_SLIDING = 1024
MAX_KV_GLOBAL = 4096
REPEAT_LAST_N = 64


def make_fixed_masks(pos: int, m: int, max_kv_global: int = MAX_KV_GLOBAL) -> tuple[np.ndarray, np.ndarray]:
    """Fixed-shape causal masks [1, 1, M, 1024] (ring-buffer sliding) and [1, 1, M, max_kv_global] (global) for ScatterUpdate KV."""
    mask_g = np.full((1, 1, m, max_kv_global), -10000.0, dtype=np.float32)
    for i in range(m):
        mask_g[0, 0, i, : min(pos + i + 1, max_kv_global)] = 0.0

    if pos + m <= MAX_KV_SLIDING:
        mask_s = np.full((1, 1, m, MAX_KV_SLIDING), -10000.0, dtype=np.float32)
        for i in range(m):
            mask_s[0, 0, i, : pos + i + 1] = 0.0
    else:
        mask_s = np.zeros((1, 1, m, MAX_KV_SLIDING), dtype=np.float32)
        for i in range(m):
            for fut in range(pos + i + 1, pos + m):
                mask_s[0, 0, i, fut % MAX_KV_SLIDING] = -10000.0
    return mask_s, mask_g


def make_dynamic_masks(pos: int, m: int) -> tuple[np.ndarray, np.ndarray]:
    """Legacy dynamic causal masks [1, 1, M, pos + M] for pre-Phase-4 IRs."""
    total_kv = pos + m
    q_pos = pos + np.arange(m, dtype=np.int64)[:, None]
    k_pos = np.arange(total_kv, dtype=np.int64)[None, :]
    valid_g = k_pos <= q_pos
    valid_s = valid_g & (k_pos > (q_pos - MAX_KV_SLIDING))
    mask_g = np.where(valid_g, 0.0, -10000.0).astype(np.float32)[None, None]
    mask_s = np.where(valid_s, 0.0, -10000.0).astype(np.float32)[None, None]
    return mask_s, mask_g


def strip_thinking(text: str) -> str:
    """Strip <|channel>...<channel|> blocks and unclosed Gemma control tails from prior model turns."""
    out = []
    for part in text.split(THINK_END_TAG):
        if "<|channel>" in part:
            out.append(part.split("<|channel>")[0])
        else:
            out.append(part)
    cleaned = "".join(out)
    # Strip any unclosed raw <|tool_call>... tail (prevents poisoned tool-call loops in history)
    idx = 0
    kept: list[str] = []
    while idx < len(cleaned):
        tc_pos = cleaned.find(GEMMA_TOOL_CALL_START, idx)
        if tc_pos < 0:
            kept.append(cleaned[idx:])
            break
        kept.append(cleaned[idx:tc_pos])
        end_pos = cleaned.find(GEMMA_TOOL_CALL_END, tc_pos + len(GEMMA_TOOL_CALL_START))
        if end_pos < 0:
            # Unclosed tool call in plain assistant text — drop tail completely
            break
        idx = end_pos + len(GEMMA_TOOL_CALL_END)
    return "".join(kept).strip()


def _detect_repetition_loop(gen: list[int]) -> tuple[int, int] | None:
    """Detect exact periodic token repetition at the tail of `gen`. Returns (period, span) or None."""
    n = len(gen)
    if n < 192:
        return None
    for p in range(1, 129):
        min_repeats = 16 if p <= 4 else (10 if p <= 12 else 6)
        need = max(192, p * min_repeats)
        if n >= need:
            tail = gen[-need:]
            if tail[:-p] == tail[p:]:
                return p, need
    return None


def extract_text_content(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            elif isinstance(item, str):
                parts.append(item)
        return "".join(parts)
    return str(content)


GEMMA_TOOL_CALL_START = "<|tool_call>"
GEMMA_TOOL_CALL_END = "<tool_call|>"
GEMMA_TOOL_STR = '<|"|>'
_GEMMA_SCHEMA_STD_KEYS = {"description", "type", "properties", "required", "nullable", "additionalProperties"}


def _gemma_type_str(t) -> str:
    if isinstance(t, (list, tuple)):
        return "[" + ",".join(GEMMA_TOOL_STR + str(x).upper() + GEMMA_TOOL_STR for x in t) + "]"
    return GEMMA_TOOL_STR + str(t if t is not None else "").upper() + GEMMA_TOOL_STR


def _gemma_format_arg(value, escape_keys: bool = True) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return GEMMA_TOOL_STR + value + GEMMA_TOOL_STR
    if isinstance(value, dict):
        parts = []
        for key in sorted(value.keys(), key=lambda x: str(x)):
            k = (GEMMA_TOOL_STR + str(key) + GEMMA_TOOL_STR) if escape_keys else str(key)
            parts.append(k + ":" + _gemma_format_arg(value[key], escape_keys=escape_keys))
        return "{" + ",".join(parts) + "}"
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(_gemma_format_arg(v, escape_keys=escape_keys) for v in value) + "]"
    return str(value)


def _gemma_format_parameters(properties, required=None, filter_keys: bool = False) -> str:
    if not isinstance(properties, dict):
        return ""
    out = []
    for key in sorted(properties.keys(), key=lambda x: str(x)):
        if filter_keys and key in _GEMMA_SCHEMA_STD_KEYS:
            continue
        value = properties[key]
        if not isinstance(value, dict):
            value = {}
        parts = []

        def add(s: str) -> None:
            parts.append(s)

        desc = value.get("description")
        if desc:
            add("description:" + _gemma_format_arg(str(desc)))
        vtype = value.get("type")
        vtype_u = str(vtype).upper() if vtype is not None else ""
        if vtype_u == "STRING" and value.get("enum"):
            add("enum:" + _gemma_format_arg(value.get("enum")))
        if vtype_u == "ARRAY":
            items = value.get("items")
            if isinstance(items, dict) and items:
                iparts = []
                for ik in sorted(items.keys(), key=lambda x: str(x)):
                    if ik == "additionalProperties":
                        continue
                    iv = items[ik]
                    if iv is None:
                        continue
                    if ik == "properties":
                        fp = _gemma_format_parameters(iv, items.get("required") or [])
                        if fp:
                            iparts.append("properties:{" + fp + "}")
                    elif ik == "required":
                        iparts.append("required:[" + ",".join(GEMMA_TOOL_STR + str(x) + GEMMA_TOOL_STR for x in iv) + "]")
                    elif ik == "type":
                        iparts.append("type:" + _gemma_type_str(iv))
                    else:
                        iparts.append(str(ik) + ":" + _gemma_format_arg(iv))
                add("items:{" + ",".join(iparts) + "}")
        if value.get("nullable"):
            add("nullable:true")
        if vtype_u == "OBJECT":
            props = value.get("properties")
            if isinstance(props, dict):
                fp = _gemma_format_parameters(props, value.get("required") or [])
                if fp:
                    add("properties:{" + fp + "}")
            elif isinstance(value, dict):
                fp = _gemma_format_parameters(value, value.get("required") or [], filter_keys=True)
                if fp:
                    add("properties:{" + fp + "}")
            req = value.get("required")
            if req:
                add("required:[" + ",".join(GEMMA_TOOL_STR + str(x) + GEMMA_TOOL_STR for x in req) + "]")
        if vtype is not None:
            add("type:" + _gemma_type_str(vtype))
        out.append(str(key) + ":{" + ",".join(parts) + "}")
    return ",".join(out)


def _gemma_format_function_declaration(tool) -> str:
    if not isinstance(tool, dict):
        return ""
    fn = tool.get("function") if isinstance(tool.get("function"), dict) else tool
    name = str(fn.get("name") or tool.get("name") or "").strip()
    if not name:
        return ""
    desc = fn.get("description")
    if desc is None:
        desc = tool.get("description") or ""
    out = "<|tool>declaration:" + name + "{description:" + _gemma_format_arg(str(desc))
    params = fn.get("parameters")
    if not isinstance(params, dict):
        params = tool.get("parameters") if isinstance(tool.get("parameters"), dict) else None
    if params:
        pparts = []
        props = params.get("properties")
        if isinstance(props, dict) and props:
            pparts.append("properties:{" + _gemma_format_parameters(props, params.get("required") or []) + "}")
        req = params.get("required")
        if req:
            pparts.append("required:[" + ",".join(GEMMA_TOOL_STR + str(x) + GEMMA_TOOL_STR for x in req) + "]")
        if params.get("type") is not None:
            pparts.append("type:" + _gemma_type_str(params.get("type")))
        out += ",parameters:{" + ",".join(pparts) + "}"
    out += "}<tool|>"
    return out


def _parse_arguments_dict(raw) -> dict:
    if isinstance(raw, dict):
        return raw
    if raw is None:
        return {}
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return {}
        try:
            v = json.loads(s)
            return v if isinstance(v, dict) else {"value": v}
        except Exception:
            return {"value": raw}
    return {"value": str(raw)}


def format_gemma4_tool_call_block(name, arguments) -> str:
    args = _parse_arguments_dict(arguments)
    return (
        GEMMA_TOOL_CALL_START + "call:" + str(name)
        + _gemma_format_arg(args, escape_keys=False) + GEMMA_TOOL_CALL_END
    )


def format_gemma4_tool_response_block(name, content) -> str:
    if isinstance(content, dict):
        return "<|tool_response>response:" + str(name) + _gemma_format_arg(content, escape_keys=False) + "<tool_response|>"
    return (
        "<|tool_response>response:" + str(name) + "{value:"
        + _gemma_format_arg("" if content is None else str(content)) + "}<tool_response|>"
    )


def _gemma_system_block(messages, enable_thinking: bool, tools) -> tuple[str, list[dict]]:
    loop = list(messages or [])
    sys_chunks: list[str] = []
    has_sys = False
    while loop and loop[0].get("role") in ("system", "developer"):
        has_sys = True
        chunk = extract_text_content(loop[0].get("content")).strip()
        if chunk:
            sys_chunks.append(chunk)
        loop = loop[1:]
    sys_txt = "\n\n".join(sys_chunks)
    tool_blocks = []
    if isinstance(tools, list):
        for t in tools:
            b = _gemma_format_function_declaration(t)
            if b:
                tool_blocks.append(b)
    if not (enable_thinking or tool_blocks or has_sys):
        return "", loop
    parts = ["<|turn>system\n"]
    if enable_thinking:
        parts.append("<|think|>\n")
    if sys_txt:
        parts.append(sys_txt)
        if tool_blocks:
            parts.append("\n")
    parts.extend(tool_blocks)
    parts.append("<turn|>\n")
    return "".join(parts), loop


def _render_gemma4_message_turns(loop_msgs: list[dict]) -> tuple[str, bool]:
    out: list[str] = []
    call_names: dict[str, str] = {}
    ends_with_tool_response = False
    i = 0
    n = len(loop_msgs)
    while i < n:
        msg = loop_msgs[i]
        role = msg.get("role", "user")
        if role == "tool":
            while i < n and loop_msgs[i].get("role") == "tool":
                tmsg = loop_msgs[i]
                tname = tmsg.get("name") or call_names.get(str(tmsg.get("tool_call_id") or ""), "unknown")
                out.append(format_gemma4_tool_response_block(tname, extract_text_content(tmsg.get("content"))))
                i += 1
            if i == n:
                ends_with_tool_response = True
            else:
                out.append("<turn|>\n")
            continue
        if role == "assistant":
            out.append("<|turn>model\n")
            while i < n and loop_msgs[i].get("role") == "assistant":
                amsg = loop_msgs[i]
                txt = strip_thinking(extract_text_content(amsg.get("content")))
                if txt:
                    out.append(txt)
                tcs = amsg.get("tool_calls") or []
                last_name = "unknown"
                for tc in tcs:
                    if not isinstance(tc, dict):
                        continue
                    fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
                    if not isinstance(fn, dict):
                        continue
                    name = str(fn.get("name") or "")
                    if not name:
                        continue
                    last_name = name
                    out.append(format_gemma4_tool_call_block(name, fn.get("arguments")))
                    if tc.get("id"):
                        call_names[str(tc.get("id"))] = name
                i += 1
                saw_tool_after = False
                while i < n and loop_msgs[i].get("role") == "tool":
                    saw_tool_after = True
                    tmsg = loop_msgs[i]
                    tname = tmsg.get("name") or call_names.get(str(tmsg.get("tool_call_id") or "")) or last_name
                    out.append(format_gemma4_tool_response_block(tname, extract_text_content(tmsg.get("content"))))
                    i += 1
                if saw_tool_after:
                    if i < n and loop_msgs[i].get("role") == "assistant":
                        continue
                    if i == n:
                        ends_with_tool_response = True
                    else:
                        out.append("<turn|>\n")
                else:
                    out.append("<turn|>\n")
                break
            continue
        g_role = role
        chunks: list[str] = []
        while i < n and loop_msgs[i].get("role", "user") == role:
            txt = extract_text_content(loop_msgs[i].get("content")).strip()
            if txt:
                chunks.append(txt)
            i += 1
        merged = "\n\n".join(chunks)
        out.append(f"<|turn>{g_role}\n{merged}<turn|>\n")
    return "".join(out), ends_with_tool_response


def format_gemma4_prompt(messages: list[dict], enable_thinking: bool = True, tools=None) -> str:
    """Render OpenAI chat messages using Gemma 4's canonical turn + thinking + tool prompt format."""
    out = ["<bos>"]
    sys_block, loop_msgs = _gemma_system_block(messages, enable_thinking, tools)
    out.append(sys_block)
    turns_str, ends_with_tool_response = _render_gemma4_message_turns(loop_msgs)
    out.append(turns_str)
    if not ends_with_tool_response:
        out.append("<|turn>model\n")
    if not enable_thinking:
        out.append("<|channel>thought\n<channel|>")
    return "".join(out)


def _parse_quoted_string_at(s: str, pos: int) -> tuple[str, int]:
    quote = s[pos]
    i = pos + 1
    n = len(s)
    out = []
    while i < n:
        ch = s[i]
        if ch == "\\" and i + 1 < n:
            nxt = s[i + 1]
            if nxt == "n":
                out.append("\n")
                i += 2
            elif nxt == "t":
                out.append("\t")
                i += 2
            elif nxt == "r":
                out.append("\r")
                i += 2
            elif nxt in ('"', "'", "\\", "/"):
                out.append(nxt)
                i += 2
            elif nxt == "u" and i + 5 < n:
                try:
                    out.append(chr(int(s[i + 2:i + 6], 16)))
                    i += 6
                except ValueError:
                    out.append(nxt)
                    i += 2
            else:
                out.append(nxt)
                i += 2
            continue
        if ch == quote:
            return "".join(out), i + 1
        out.append(ch)
        i += 1
    raise ValueError("unterminated string")


class _GemmaArgsParser:
    def __init__(self, s: str):
        self.s = s
        self.i = 0
        self.n = len(s)

    def _skip_ws(self) -> None:
        while self.i < self.n and self.s[self.i].isspace():
            self.i += 1

    def parse(self):
        self._skip_ws()
        val = self.parse_value()
        self._skip_ws()
        if self.i != self.n:
            raise ValueError("trailing characters")
        return val

    def parse_key(self) -> str:
        self._skip_ws()
        s = self.s
        if s.startswith(GEMMA_TOOL_STR, self.i):
            end = s.find(GEMMA_TOOL_STR, self.i + len(GEMMA_TOOL_STR))
            if end < 0:
                raise ValueError("unterminated key")
            key = s[self.i + len(GEMMA_TOOL_STR):end]
            self.i = end + len(GEMMA_TOOL_STR)
            return key
        if self.i < self.n and s[self.i] in ('"', "'"):
            key, self.i = _parse_quoted_string_at(s, self.i)
            return key
        start = self.i
        while self.i < self.n and (s[self.i].isalnum() or s[self.i] in "_-."):
            self.i += 1
        if self.i == start:
            raise ValueError("invalid key")
        return s[start:self.i]

    def parse_object(self) -> dict:
        if self.i >= self.n or self.s[self.i] != "{":
            raise ValueError("expected {")
        self.i += 1
        d = {}
        self._skip_ws()
        if self.i < self.n and self.s[self.i] == "}":
            self.i += 1
            return d
        while True:
            key = self.parse_key()
            self._skip_ws()
            if self.i >= self.n or self.s[self.i] != ":":
                raise ValueError("expected :")
            self.i += 1
            val = self.parse_value()
            d[key] = val
            self._skip_ws()
            if self.i >= self.n:
                raise ValueError("unterminated object")
            c = self.s[self.i]
            if c == ",":
                self.i += 1
                continue
            if c == "}":
                self.i += 1
                return d
            raise ValueError("expected , or }")

    def parse_array(self) -> list:
        if self.i >= self.n or self.s[self.i] != "[":
            raise ValueError("expected [")
        self.i += 1
        arr = []
        self._skip_ws()
        if self.i < self.n and self.s[self.i] == "]":
            self.i += 1
            return arr
        while True:
            arr.append(self.parse_value())
            self._skip_ws()
            if self.i >= self.n:
                raise ValueError("unterminated array")
            c = self.s[self.i]
            if c == ",":
                self.i += 1
                continue
            if c == "]":
                self.i += 1
                return arr
            raise ValueError("expected , or ]")

    def parse_value(self):
        self._skip_ws()
        if self.i >= self.n:
            raise ValueError("unexpected end")
        s = self.s
        if s.startswith(GEMMA_TOOL_STR, self.i):
            end = s.find(GEMMA_TOOL_STR, self.i + len(GEMMA_TOOL_STR))
            if end < 0:
                raise ValueError("unterminated string")
            val = s[self.i + len(GEMMA_TOOL_STR):end]
            self.i = end + len(GEMMA_TOOL_STR)
            return val
        c = s[self.i]
        if c == "{":
            return self.parse_object()
        if c == "[":
            return self.parse_array()
        if c in ('"', "'"):
            val, self.i = _parse_quoted_string_at(s, self.i)
            return val
        start = self.i
        while self.i < self.n and s[self.i] not in ",}]":
            self.i += 1
        tok = s[start:self.i].strip()
        if tok == "true":
            return True
        if tok == "false":
            return False
        if tok == "null":
            return None
        if re.fullmatch(r"-?\d+", tok):
            return int(tok)
        if re.fullmatch(r"-?\d+\.\d+([eE][+-]?\d+)?", tok) or re.fullmatch(r"-?\d+[eE][+-]?\d+", tok):
            return float(tok)
        return tok


def parse_gemma4_tool_call_at(text: str, pos: int = 0):
    """Parse `call:name{args}<tool_call|>` starting at pos. Returns (call_dict, new_pos) or (None, pos)."""
    n = len(text)
    i = pos
    while i < n and text[i].isspace():
        i += 1
    if text.startswith("call", i):
        j = i + 4
        if j < n and (text[j].isspace() or text[j] == ":"):
            i = j
            while i < n and text[i].isspace():
                i += 1
            if i < n and text[i] == ":":
                i += 1
                while i < n and text[i].isspace():
                    i += 1
    m = re.match(r"[A-Za-z_][A-Za-z0-9_.\-]*", text[i:])
    if not m:
        return None, pos
    name = m.group(0)
    i += len(name)
    while i < n and text[i].isspace():
        i += 1
    if i >= n or text[i] != "{":
        return None, pos
    obj_start = i
    depth = 0
    while i < n:
        if text.startswith(GEMMA_TOOL_STR, i):
            end = text.find(GEMMA_TOOL_STR, i + len(GEMMA_TOOL_STR))
            if end < 0:
                return None, pos
            i = end + len(GEMMA_TOOL_STR)
            continue
        ch = text[i]
        if ch in ('"', "'"):
            try:
                _, i = _parse_quoted_string_at(text, i)
            except ValueError:
                return None, pos
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                i += 1
                break
        i += 1
    else:
        return None, pos
    args_str = text[obj_start:i]
    try:
        args = _GemmaArgsParser(args_str).parse()
        if not isinstance(args, dict):
            args = {"value": args}
    except Exception:
        try:
            args = json.loads(args_str)
            if not isinstance(args, dict):
                args = {"value": args}
        except Exception:
            return None, pos
    j = i
    while j < n and text[j].isspace():
        j += 1
    if text.startswith(GEMMA_TOOL_CALL_END, j):
        j += len(GEMMA_TOOL_CALL_END)
    else:
        j = i
    return {"name": name, "arguments": json.dumps(args, ensure_ascii=False, separators=(",", ":"))}, j


def extract_gemma4_tool_calls(text: str, enabled: bool = True) -> tuple[str, list[dict]]:
    if not enabled or GEMMA_TOOL_CALL_START not in text:
        return text, []
    out = []
    calls = []
    i = 0
    n = len(text)
    while i < n:
        idx = text.find(GEMMA_TOOL_CALL_START, i)
        if idx < 0:
            out.append(text[i:])
            break
        out.append(text[i:idx])
        parsed, newpos = parse_gemma4_tool_call_at(text, idx + len(GEMMA_TOOL_CALL_START))
        if parsed is None:
            out.append(GEMMA_TOOL_CALL_START)
            i = idx + len(GEMMA_TOOL_CALL_START)
        else:
            calls.append(parsed)
            i = newpos
    return "".join(out).strip(), calls


class Gemma4ToolStreamFilter:
    """Incremental splitter for visible Gemma 4 content into text and `<|tool_call>` blocks."""

    def __init__(self, enabled: bool = True):
        self.enabled = bool(enabled)
        self.buf = ""
        self.in_call = False
        self.malformed_calls = 0

    def feed(self, text: str) -> list[tuple[str, object]]:
        if not self.enabled:
            return [("content", text)] if text else []
        if text:
            self.buf += text
        return self._drain(False)

    def finish(self) -> list[tuple[str, object]]:
        if not self.enabled:
            return []
        return self._drain(True)

    def _drain(self, final: bool) -> list[tuple[str, object]]:
        events: list[tuple[str, object]] = []
        while True:
            if not self.in_call:
                idx = self.buf.find(GEMMA_TOOL_CALL_START)
                if idx >= 0:
                    if idx > 0:
                        events.append(("content", self.buf[:idx]))
                    self.buf = self.buf[idx + len(GEMMA_TOOL_CALL_START):]
                    self.in_call = True
                    continue
                if final:
                    if self.buf:
                        events.append(("content", self.buf))
                    self.buf = ""
                    break
                keep = 0
                maxk = min(len(self.buf), len(GEMMA_TOOL_CALL_START) - 1)
                for k in range(maxk, 0, -1):
                    if GEMMA_TOOL_CALL_START.startswith(self.buf[-k:]):
                        keep = k
                        break
                if keep:
                    emit = self.buf[:-keep]
                    self.buf = self.buf[-keep:]
                else:
                    emit = self.buf
                    self.buf = ""
                if emit:
                    events.append(("content", emit))
                break
            end_idx = self.buf.find(GEMMA_TOOL_CALL_END)
            if end_idx >= 0:
                body = self.buf[:end_idx]
                self.buf = self.buf[end_idx + len(GEMMA_TOOL_CALL_END):]
                self.in_call = False
                parsed, _ = parse_gemma4_tool_call_at(body, 0)
                if parsed is not None:
                    events.append(("tool_call", parsed))
                else:
                    self.malformed_calls += 1
                    events.append(("content", GEMMA_TOOL_CALL_START + body + GEMMA_TOOL_CALL_END))
                continue
            if final:
                body = self.buf
                self.buf = ""
                self.in_call = False
                parsed, endpos = parse_gemma4_tool_call_at(body, 0)
                if parsed is not None:
                    events.append(("tool_call", parsed))
                    self.buf = body[endpos:]
                    continue
                self.malformed_calls += 1
                events.append(("content", GEMMA_TOOL_CALL_START + body))
                break
            break
        return events


def split_gemma4_channels(text: str) -> tuple[bool, str, str]:
    """Split Gemma 4 raw output into (think_closed, reasoning_content, content).

    If `<|channel>thought...<channel|>` is closed -> (True, reasoning, answer).
    If `<|channel>thought...` was opened but never closed -> (False, "", text_after_open_tag).
    If no thought channel opened -> (False, "", text).
    """
    if THINK_END_TAG in text:
        before, after = text.split(THINK_END_TAG, 1)
        if before.startswith(THINK_START_TAG):
            reasoning = before[len(THINK_START_TAG):]
        elif before.startswith(THINK_START_ALT):
            reasoning = before[len(THINK_START_ALT):].lstrip("\n")
        elif "<|channel>" in before:
            reasoning = before.split("<|channel>", 1)[1]
            if reasoning.startswith("thought\n"):
                reasoning = reasoning[len("thought\n"):]
            elif reasoning.startswith("thought"):
                reasoning = reasoning[len("thought"):].lstrip("\n")
        else:
            reasoning = before
        while True:
            if after.startswith("<|channel>thought\n<channel|>"):
                after = after[len("<|channel>thought\n<channel|>"):]
            elif after.startswith("<|channel>thought<channel|>"):
                after = after[len("<|channel>thought<channel|>"):]
            else:
                break
        return True, reasoning, after
    if text.startswith(THINK_START_TAG):
        return False, "", text[len(THINK_START_TAG):]
    if text.startswith(THINK_START_ALT):
        return False, "", text[len(THINK_START_ALT):].lstrip("\n")
    return False, "", text


def apply_penalties(logits: np.ndarray, hist: list[int], params: dict) -> np.ndarray:
    rp = float(params.get("repeat_penalty", 1.0) or 1.0)
    fp = float(params.get("frequency_penalty", 0.0) or 0.0)
    pp = float(params.get("presence_penalty", 0.0) or 0.0)
    if not hist or (rp == 1.0 and fp == 0.0 and pp == 0.0):
        return logits if logits.dtype == np.float32 else logits.astype(np.float32, copy=False)
    lg = logits.astype(np.float32, copy=True)
    ids, cnt = np.unique(np.array(hist[-REPEAT_LAST_N:], dtype=np.int64), return_counts=True)
    v = lg[ids]
    v = np.where(v > 0, v / rp, v * rp) - fp * cnt - pp
    lg[ids] = v
    return lg


def target_distribution(logits: np.ndarray, hist: list[int], params: dict) -> tuple[np.ndarray, np.ndarray]:
    """Return (candidate_ids, probs) after penalties -> top-k -> temperature -> top-p."""
    lg = apply_penalties(logits, hist, params)
    temp = float(params.get("temperature", 1.0) if params.get("temperature") is not None else 1.0)
    if temp <= 0.0:
        return np.array([int(np.argmax(lg))], dtype=np.int64), np.array([1.0], dtype=np.float32)

    top_k = int(params.get("top_k", 64) if params.get("top_k") is not None else 64)
    if 0 < top_k < lg.size:
        idx = np.argpartition(lg, lg.size - top_k)[-top_k:]
    else:
        idx = np.arange(lg.size, dtype=np.int64)
    v = lg[idx]
    order = np.argsort(-v)
    idx, v = idx[order], v[order]

    probs = np.exp((v - v[0]) / temp)
    probs /= np.sum(probs)

    top_p = float(params.get("top_p", 0.95) if params.get("top_p") is not None else 0.95)
    if 0.0 < top_p < 1.0:
        keep = int(np.searchsorted(np.cumsum(probs), top_p) + 1)
        idx = idx[:keep]
        probs = probs[:keep]
        probs /= np.sum(probs)
    return idx, probs.astype(np.float32)


def top64_distribution(
    vals64: np.ndarray,
    idx64: np.ndarray,
    hist: list[int],
    params: dict,
) -> tuple[np.ndarray, np.ndarray]:
    """Return exact (candidate_ids, probs) from Top-64 logits after penalties -> top-k -> temp -> top-p."""
    v = vals64.astype(np.float32, copy=True)
    ids = idx64.astype(np.int64, copy=False)
    rp = float(params.get("repeat_penalty", 1.0) or 1.0)
    fp = float(params.get("frequency_penalty", 0.0) or 0.0)
    pp = float(params.get("presence_penalty", 0.0) or 0.0)
    if hist and (rp != 1.0 or fp != 0.0 or pp != 0.0):
        recent = hist[-REPEAT_LAST_N:]
        counts: dict[int, int] = {}
        for t in recent:
            counts[t] = counts.get(t, 0) + 1
        for i in range(ids.size):
            c = counts.get(int(ids[i]), 0)
            if c:
                val = v[i]
                v[i] = (val / rp if val > 0.0 else val * rp) - fp * c - pp
        order = np.argsort(-v, kind="stable")
        v = v[order]
        ids = ids[order]

    temp = float(params.get("temperature", 1.0) if params.get("temperature") is not None else 1.0)
    if temp <= 0.0:
        return np.array([int(ids[0])], dtype=np.int64), np.array([1.0], dtype=np.float32)

    top_k = int(params.get("top_k", 64) if params.get("top_k") is not None else 64)
    if 0 < top_k < ids.size:
        v = v[:top_k]
        ids = ids[:top_k]

    probs = np.exp((v - v[0]) / temp)
    probs /= np.sum(probs)

    top_p = float(params.get("top_p", 0.95) if params.get("top_p") is not None else 0.95)
    if 0.0 < top_p < 1.0:
        keep = int(np.searchsorted(np.cumsum(probs), top_p) + 1)
        ids = ids[:keep]
        probs = probs[:keep]
        probs /= np.sum(probs)
    return ids, probs.astype(np.float32)


def sample_token_top64(
    vals64: np.ndarray,
    idx64: np.ndarray,
    hist: list[int],
    params: dict,
    rng: np.random.Generator,
) -> int:
    """Fast GPU Top-64 sampling (512-byte D2H transfer): penalties -> top-k -> temp -> top-p."""
    ids, probs = top64_distribution(vals64, idx64, hist, params)
    if ids.size == 1:
        return int(ids[0])
    return int(rng.choice(ids, p=probs))


def verify_mtp_top64(
    target_vals: np.ndarray,
    target_idx: np.ndarray,
    drafts: list[int],
    draft_dists: list[tuple[np.ndarray, np.ndarray]],
    hist: list[int],
    params: dict,
    rng: np.random.Generator,
) -> tuple[list[int], int]:
    """100% lossless exact verification for BOTH greedy (temp<=0) and Leviathan speculative sampling (temp>0)."""
    temp = float(params.get("temperature", 1.0) if params.get("temperature") is not None else 1.0)
    rp = float(params.get("repeat_penalty", 1.0) or 1.0)
    fp = float(params.get("frequency_penalty", 0.0) or 0.0)
    pp = float(params.get("presence_penalty", 0.0) or 0.0)
    no_pen = (rp == 1.0 and fp == 0.0 and pp == 0.0)

    # Fast exact greedy path when temperature <= 0 and no penalties
    if temp <= 0.0 and no_pen:
        acc: list[int] = []
        for j, d_tok in enumerate(drafts):
            t_tok = int(target_idx[j, 0])
            if t_tok == d_tok:
                acc.append(d_tok)
            else:
                return acc, t_tok
        return acc, int(target_idx[len(drafts), 0])

    # General exact greedy (with penalties) or Leviathan et al. exact rejection sampling (temp > 0)
    acc = []
    cur_hist = list(hist)
    for j, d_tok in enumerate(drafts):
        p_ids, p_probs = top64_distribution(target_vals[j], target_idx[j], cur_hist, params)
        if temp <= 0.0:
            t_tok = int(p_ids[0])
            if t_tok == d_tok:
                acc.append(d_tok)
                cur_hist.append(d_tok)
                continue
            return acc, t_tok

        # Map target & draft distributions on Top-64 support
        p_map = {int(tid): float(pr) for tid, pr in zip(p_ids, p_probs)}
        q_ids, q_probs = draft_dists[j]
        q_map = {int(tid): float(pr) for tid, pr in zip(q_ids, q_probs)}
        p_d = p_map.get(d_tok, 0.0)
        q_d = q_map.get(d_tok, 0.0)
        if q_d > 0.0 and (p_d >= q_d or float(rng.random()) <= (p_d / q_d)):
            acc.append(d_tok)
            cur_hist.append(d_tok)
            continue

        # Rejected -> sample exact residual distribution norm(max(0, p - q))
        res_ids = []
        res_w = []
        for tid, pr in p_map.items():
            diff = pr - q_map.get(tid, 0.0)
            if diff > 0.0:
                res_ids.append(tid)
                res_w.append(diff)
        if res_ids:
            w = np.array(res_w, dtype=np.float64)
            w /= w.sum()
            corr = int(rng.choice(np.array(res_ids, dtype=np.int64), p=w))
        else:
            corr = int(rng.choice(p_ids, p=p_probs))
        return acc, corr

    # All K drafts accepted -> sample exact bonus token from slot K
    b_ids, b_probs = top64_distribution(target_vals[len(drafts)], target_idx[len(drafts)], cur_hist, params)
    bonus = int(b_ids[0]) if b_ids.size == 1 else int(rng.choice(b_ids, p=b_probs))
    return acc, bonus


def sample_token(logits, hist: list[int], params: dict, rng: np.random.Generator) -> int:
    if isinstance(logits, tuple):
        return sample_token_top64(logits[0], logits[1], hist, params, rng)
    temp = float(params.get("temperature", 1.0) if params.get("temperature") is not None else 1.0)
    if temp <= 0.0:
        lg = apply_penalties(logits, hist, params)
        return int(np.argmax(lg))
    idx, probs = target_distribution(logits, hist, params)
    if idx.size == 1:
        return int(idx[0])
    return int(rng.choice(idx, p=probs))


def pld_find_draft(
    history: list[int],
    max_draft: int,
    max_ngram: int = 5,
    min_ngram: int = 3,
    max_window: int = 32768,
) -> list[int]:
    """Sub-0.05 ms CPU n-gram lookup (n = max_ngram -> ... -> min_ngram) over prompt + generated history.
    Finds the most recent matching span and drafts up to max_draft tokens (stopping before EOS).
    """
    n_hist = len(history)
    floor_ng = max(2, min_ngram)
    if max_draft <= 0 or n_hist <= floor_ng:
        return []
    lo = max(0, n_hist - max_window)
    hi_ng = min(max_ngram, n_hist - 1)
    last_tok = history[-1]
    if last_tok in MEDIA_PLACEHOLDER_IDS:
        return []
    stop_draft_ids = EOS_IDS | MEDIA_PLACEHOLDER_IDS
    # Fast anchor scan: check n = 5 -> 4 -> 3 using last-token anchor matches from right to left
    for ng in range(hi_ng, floor_ng - 1, -1):
        needle = history[-ng:]
        if any(t in MEDIA_PLACEHOLDER_IDS for t in needle):
            continue
        # Search backward for occurrences of needle[-1] at index pos_end in [lo + ng - 1 .. n_hist - 2]
        start_limit = lo + ng - 1
        end_idx = n_hist - 2
        while end_idx >= start_limit:
            if history[end_idx] == last_tok:
                s = end_idx - ng + 1
                if history[s : end_idx + 1] == needle:
                    cand = history[end_idx + 1 : end_idx + 1 + max_draft]
                    clean: list[int] = []
                    for tid in cand:
                        if tid in stop_draft_ids:
                            break
                        clean.append(tid)
                    if clean:
                        return clean
            end_idx -= 1
    return []


def _load_ops_module(ops_arg: str):
    p = Path(ops_arg)
    if p.is_file():
        mod_path = p
    else:
        c1 = p / "gemma4_moe_ops.py"
        c2 = p / "gemma4_moe_ops_bitcos.py"
        mod_path = c1 if c1.exists() else c2
    if not mod_path.exists():
        raise FileNotFoundError(f"Could not find Gemma 4 custom ops module at {ops_arg}")
    spec = importlib.util.spec_from_file_location("gemma4_moe_ops_loaded", str(mod_path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _extract_embed_table(model) -> tuple[np.ndarray, np.ndarray]:
    """Extract INT8 embed_tokens.q [V, 2816] and FP16 embed_tokens.s [V, 1] directly from loaded ov.Model."""
    emb_q, emb_s = None, None
    for op in model.get_ordered_ops():
        if op.get_type_name() == "Constant":
            nm = op.get_friendly_name()
            if nm == "embed_tokens.q":
                emb_q = op.get_data().copy()
            elif nm == "embed_tokens.s":
                emb_s = op.get_data().copy()
    if emb_q is None or emb_s is None:
        raise RuntimeError("Could not find embed_tokens.q / embed_tokens.s in backbone IR")
    return emb_q, emb_s


def _attach_eagle3_aux_outputs(model, aux_layers_0based: list[int]) -> int:
    """Tap post-layer_scalar hidden outputs of layers `aux_layers_0based` via model.add_outputs (0 .bin re-export!).
    Slices each hidden state at `logits_start` and concatenates into [1, n_logits, 3*2816] f16.
    Returns output index of `eagle3_aux_hidden`.
    """
    import openvino as ov
    import openvino.opset13 as ops

    # Locate logits_start parameter and all 30 Gemma4MoeRouter nodes in topological order
    logits_start_p = None
    for p in model.get_parameters():
        if "logits_start" in p.get_output_tensor(0).get_names() or p.get_friendly_name() == "logits_start":
            logits_start_p = p
            break
    if logits_start_p is None:
        raise RuntimeError("Backbone IR lacks 'logits_start' parameter required for EAGLE-3 aux slicing")

    ordered = list(model.get_ordered_ops())
    by_name = {op.get_friendly_name(): op for op in ordered}
    routers = [op for op in ordered if op.get_type_name() == "Gemma4MoeRouter"]
    use_post_ffn = all(f"L{idx}.post_ffn" in by_name for idx in aux_layers_0based)
    if not use_post_ffn and len(routers) < max(aux_layers_0based) + 1:
        raise RuntimeError(
            f"Could not locate L{{i}}.post_ffn or >= {max(aux_layers_0based)+1} Gemma4MoeRouter ops"
        )

    sliced = []
    c_end = ops.constant(np.array([2147483647], dtype=np.int64))
    c_step = ops.constant(np.array([1], dtype=np.int64))
    c_ax = ops.constant(np.array([1], dtype=np.int64))

    for idx in aux_layers_0based:
        if use_post_ffn:
            h_layer = by_name[f"L{idx}.post_ffn"].output(0)
        else:
            # Legacy pre-6A IR: router input 0 is residual (post-attn); its Add consumer is residual + h_ff_norm;
            # that Add's Multiply consumer is hidden * layer_scalar (the exact layer output!).
            residual_out = routers[idx].input_value(0)
            add_nodes = [ti.get_node() for ti in residual_out.get_target_inputs() if ti.get_node().get_type_name() == "Add"]
            if not add_nodes:
                raise RuntimeError(f"Could not locate post-MoE residual Add for layer {idx}")
            mul_nodes = [ti.get_node() for ti in add_nodes[0].output(0).get_target_inputs() if ti.get_node().get_type_name() == "Multiply"]
            if not mul_nodes:
                raise RuntimeError(f"Could not locate layer_scalar Multiply for layer {idx}")
            h_layer = mul_nodes[0].output(0)
        h_sl = ops.slice(h_layer, logits_start_p, c_end, c_step, c_ax)
        sliced.append(ops.convert(h_sl, ov.Type.f16))

    aux_cat = ops.concat(sliced, axis=-1)
    aux_cat.set_friendly_name("eagle3_aux_hidden")
    aux_cat.output(0).add_names({"eagle3_aux_hidden"})
    model.add_outputs(aux_cat.output(0))
    return len(model.outputs) - 1


class Eagle3DrafterOV:
    """OpenVINO 1-layer EAGLE-3 draft head (economize-eagle3-gemma-4-26B-A4B-it) with exact KV sync & rollback."""

    def __init__(self, core, draft_xml: str, device: str, cache_dir: str, embed_q: np.ndarray, embed_s: np.ndarray):
        import openvino as ov

        self._ov = ov
        draft_p = Path(draft_xml)
        eagle_dir = draft_p.parent
        fc_xml = eagle_dir / "eagle3_fc.xml"
        meta_npz = eagle_dir / "eagle3_meta.npz"
        meta = np.load(meta_npz)
        self.draft_ids = meta["draft_ids"].astype(np.int64)
        self.aux_layers_0based = [int(x) for x in meta["aux_layers_0based"].tolist()]
        self.embed_q = embed_q
        self.embed_s = embed_s
        self.embed_scale = float(np.sqrt(embed_q.shape[1]))

        e_cache = os.path.join(cache_dir, f"_eagle3_{device.replace('.', '_')}")
        os.makedirs(e_cache, exist_ok=True)
        props = {
            "CACHE_DIR": e_cache,
            "PERFORMANCE_HINT": "LATENCY",
            "DYNAMIC_QUANTIZATION_GROUP_SIZE": "64",
        }
        t0 = time.perf_counter()
        dr_model = core.read_model(str(draft_p))
        self.fixed_kv = False
        self.max_ctx = MAX_KV_GLOBAL
        for inp in dr_model.inputs:
            if "causal_mask" in inp.get_names():
                ps = inp.get_partial_shape()
                if ps.rank.is_static and ps.rank.get_length() == 4 and ps[3].is_static:
                    self.fixed_kv = True
                    self.max_ctx = int(ps[3].get_length())
                break
        self._k_grid = np.arange(self.max_ctx, dtype=np.int64)[None, :]
        self._mask_1 = np.full((1, 1, 1, self.max_ctx), -10000.0, dtype=np.float32)

        self.cm_fc = core.compile_model(str(fc_xml), device, props)
        self.cm_dr = core.compile_model(dr_model, device, props)
        self.r_fc = self.cm_fc.create_infer_request()
        self.r_dr = self.cm_dr.create_infer_request()
        self.device = device
        self.kv_pos = 0
        self.last_exact_fused: np.ndarray | None = None
        print(
            f"[eagle3] compiled {draft_p.name} + {fc_xml.name} on {device} in {time.perf_counter()-t0:.1f}s "
            f"(fixed_kv={self.fixed_kv}, max_ctx={self.max_ctx}, aux_layers_0based={self.aux_layers_0based}, draft_vocab={len(self.draft_ids)})",
            flush=True,
        )

    def embed_lookup(self, ids: list[int]) -> np.ndarray:
        arr = np.array(ids, dtype=np.int64)
        emb = self.embed_q[arr].astype(np.float32) * self.embed_s[arr].astype(np.float32) * self.embed_scale
        return np.ascontiguousarray(emb[None, :, :], dtype=np.float32)  # [1, M, 2816]

    def fuse(self, aux_hidden: np.ndarray) -> np.ndarray:
        """aux_hidden: [1, M, 8448] -> fused [1, M, 2816] float32."""
        self.r_fc.infer({"aux_hidden": np.ascontiguousarray(aux_hidden, dtype=np.float32)})
        return self.r_fc.get_output_tensor(0).data.astype(np.float32, copy=True)

    def reset(self) -> None:
        self.r_dr.reset_state()
        self.kv_pos = 0
        self.last_exact_fused = None

    def trim_kv(self, target_pos: int) -> None:
        if target_pos == self.kv_pos:
            return
        if self.fixed_kv:
            # Fixed-KV ScatterUpdate: 0.00 ms integer pos rollback (ZERO query_state() PCIe copies!)
            self.kv_pos = target_pos
            return
        if target_pos == 0:
            self.r_dr.reset_state()
            self.kv_pos = 0
            return
        ov = self._ov
        for st in self.r_dr.query_state():
            arr = np.ascontiguousarray(np.array(st.state.data, copy=True)[:, :, :target_pos, :])
            st.state = ov.Tensor(arr)
        self.kv_pos = target_pos

    def _make_mask(self, q_pos_1d: np.ndarray, total_kv: int) -> np.ndarray:
        q_pos = q_pos_1d[:, None]
        k_pos = self._k_grid if self.fixed_kv else np.arange(total_kv, dtype=np.int64)[None, :]
        # economize zero_source_first=False -> first_visible=1: mask key 0 for all q >= 1!
        valid = (k_pos <= q_pos) & ((k_pos >= 1) | (k_pos == q_pos))
        return np.where(valid, 0.0, -10000.0).astype(np.float32)[None, None]

    def observe_prefill(self, ids: list[int], aux_all: np.ndarray) -> None:
        """Populate draft KV slots 0..N-1 from exact prefill tokens and aux hidden states [1, N, 8448]."""
        self.reset()
        n = len(ids)
        fused = self.fuse(aux_all)  # [1, N, 2816]
        # Token p reads fused exact states of token p-1 (zeros at p=0)
        src = np.zeros_like(fused)
        if n > 1:
            src[:, 1:, :] = fused[:, :-1, :]
        embs = self.embed_lookup(ids)
        pos_arr = np.arange(n, dtype=np.int64)
        mask = self._make_mask(pos_arr, n)
        self.r_dr.infer({
            "source": src,
            "token_embeds": embs,
            "position_ids": pos_arr[None, :],
            "causal_mask": mask,
        })
        self.kv_pos = n
        self.last_exact_fused = np.ascontiguousarray(fused[:, -1:, :], dtype=np.float32)

    def observe_committed(self, committed_ids: list[int], aux_committed: np.ndarray, start_pos: int) -> None:
        """Trim any speculative draft slots >= start_pos, then observe exact committed tokens at start_pos..start_pos+L-1."""
        self.trim_kv(start_pos)
        L = len(committed_ids)
        fused = self.fuse(aux_committed)  # [1, L, 2816]
        src = np.zeros((1, L, fused.shape[-1]), dtype=np.float32)
        if self.last_exact_fused is not None:
            src[:, 0:1, :] = self.last_exact_fused
        if L > 1:
            src[:, 1:, :] = fused[:, :-1, :]
        embs = self.embed_lookup(committed_ids)
        total_kv = start_pos + L
        pos_arr = np.arange(start_pos, total_kv, dtype=np.int64)
        mask = self._make_mask(pos_arr, total_kv)
        self.r_dr.infer({
            "source": src,
            "token_embeds": embs,
            "position_ids": pos_arr[None, :],
            "causal_mask": mask,
        })
        self.kv_pos = total_kv
        self.last_exact_fused = np.ascontiguousarray(fused[:, -1:, :], dtype=np.float32)

    def propose(self, cur_tok: int, start_pos: int, max_steps: int) -> list[int]:
        """Autoregressively draft up to `max_steps` tokens starting from `cur_tok` at position `start_pos`."""
        if self.last_exact_fused is None or max_steps <= 0:
            return []
        self.trim_kv(start_pos)
        draft: list[int] = []
        src = self.last_exact_fused
        tok = cur_tok
        for j in range(max_steps):
            p = start_pos + j
            embs = self.embed_lookup([tok])
            if self.fixed_kv:
                mask = self._mask_1
                mask.fill(-10000.0)
                if p == 0:
                    mask[0, 0, 0, 0] = 0.0
                else:
                    mask[0, 0, 0, 1 : p + 1] = 0.0
            else:
                mask = np.zeros((1, 1, 1, p + 1), dtype=np.float32)
                if p >= 1:
                    mask[0, 0, 0, 0] = -10000.0
            self.r_dr.infer({
                "source": src,
                "token_embeds": embs,
                "position_ids": np.array([[p]], dtype=np.int64),
                "causal_mask": mask,
            })
            self.kv_pos = p + 1
            lg = self.r_dr.get_output_tensor(0).data[0, -1]  # [32768]
            next_tid = int(self.draft_ids[int(np.argmax(lg))])
            if next_tid in EOS_IDS:
                break
            draft.append(next_tid)
            src = np.ascontiguousarray(self.r_dr.get_output_tensor(1).data[:, -1:, :], dtype=np.float32)
            tok = next_tid
        return draft


class FakeEagle3Drafter:
    """Protocol/smoke-test EAGLE-3 drafter for --fake --eagle3 tests."""

    def __init__(self, script: list[int]):
        self.script = script
        self.kv_pos = 0
        self._cursor = 0

    def observe_prefill(self, ids: list[int], aux_all: np.ndarray) -> None:
        self.kv_pos = len(ids)
        self._cursor = 0

    def observe_committed(self, committed_ids: list[int], aux_committed: np.ndarray, start_pos: int) -> None:
        self.kv_pos = start_pos + len(committed_ids)
        self._cursor += len(committed_ids)

    def propose(self, cur_tok: int, start_pos: int, max_steps: int) -> list[int]:
        draft = []
        for j in range(max_steps):
            idx = self._cursor + 1 + j
            if idx >= len(self.script):
                break
            tid = self.script[idx]
            if tid in EOS_IDS:
                break
            draft.append(tid)
        return draft


class OfficialMtpDrafterOV:
    """Zero-copy GPU Official Gemma 4 26B-A4B MTP Assistant (google/gemma-4-26B-A4B-it-assistant).
    Shares backbone Layer 28 (sliding) + Layer 29 (global) KV cache via USM_DEVICE_BUFFER RemoteTensors (0 MB extra KV!).
    """

    EMBED_SCALE = np.float32(2816.0 ** 0.5)

    def __init__(
        self,
        core,
        mtp_xml: str,
        device: str,
        cache_dir: str,
        embed_q: np.ndarray,
        embed_s: np.ndarray,
        shared_kv: dict,
    ):
        import openvino as ov

        self.embed_q = embed_q
        self.embed_s = embed_s
        mtp_path = Path(mtp_xml).resolve()
        mtp_dir = mtp_path.parent
        # Load mtp_ops from alongside mtp_assistant.xml (or sprint9/mtp fallback)
        ops_candidates = [mtp_dir / "mtp_ops.py", SCRIPT_DIR / "mtp" / "mtp_ops.py", SCRIPT_DIR / "ops" / "mtp_ops.py"]
        mtp_ops_path = next((p for p in ops_candidates if p.exists()), None)
        if mtp_ops_path is None:
            raise FileNotFoundError(f"Could not find mtp_ops.py next to {mtp_xml}")
        if str(mtp_ops_path.parent) not in sys.path:
            sys.path.insert(0, str(mtp_ops_path.parent))
        spec = importlib.util.spec_from_file_location("gemma4_mtp_ops_loaded", str(mtp_ops_path))
        mtp_ops = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mtp_ops)

        mtp_cfg_dir = os.path.join(cache_dir, "_mtp_kernels")
        mtp_ops.register_mtp_into_cfg(core, cfg_dir=mtp_cfg_dir, gpu=True)

        t0 = time.perf_counter()
        mtp_cache = os.path.join(cache_dir, "_mtp_blob")
        os.makedirs(mtp_cache, exist_ok=True)
        m_mtp = core.read_model(str(mtp_path))
        for op in m_mtp.get_ordered_ops():
            if op.get_type_name() in ("Gemma4MtpGlobalXAttnSplitK128", "Gemma4MtpGlobalXAttnSplitK128Reg"):
                op.get_rt_info()["precise"] = True
        self.cm = core.compile_model(
            m_mtp,
            device,
            {
                "CACHE_DIR": mtp_cache,
                "INFERENCE_PRECISION_HINT": "f16",
                "PERFORMANCE_HINT": "LATENCY",
                "DYNAMIC_QUANTIZATION_GROUP_SIZE": "0",
            },
        )
        del m_mtp
        self.req = self.cm.create_infer_request()
        for kv_name, rt in shared_kv.items():
            self.req.set_tensor(kv_name, rt)

        self._t_emb = self.req.get_tensor("inputs_embeds")
        self._t_pos = self.req.get_tensor("position_ids")
        self._t_kvl = self.req.get_tensor("kv_len")
        self._t_proj = self.req.get_output_tensor(0)  # [1, 1, 2816] f16
        self._t_p2 = self.req.get_output_tensor(1)    # [1, 1, 2, 64] i32
        print(f"[gemma4] compiled Official MTP Assistant ({mtp_path.name}) on {device} in {time.perf_counter()-t0:.2f}s (0 MB extra KV)", flush=True)

    def propose(
        self,
        cur_tok: int,
        last_hn: np.ndarray,
        kv_len: int,
        k_steps: int,
        hist: list[int],
        params: dict,
        rng: np.random.Generator,
    ) -> tuple[list[int], list[tuple[np.ndarray, np.ndarray]]]:
        """Draft exactly k_steps tokens autoregressively using constant position_ids=kv_len."""
        if cur_tok in MEDIA_PLACEHOLDER_IDS:
            return [], []
        temp = float(params.get("temperature", 1.0) if params.get("temperature") is not None else 1.0)
        self._t_pos.data[0, 0] = kv_len
        self._t_kvl.data[0] = kv_len
        drafts: list[int] = []
        dists: list[tuple[np.ndarray, np.ndarray]] = []
        h_cur = last_hn
        tok_cur = cur_tok
        cur_hist = hist if temp <= 0.0 else list(hist)

        for _ in range(k_steps):
            self._t_emb.data[0, 0, :2816] = (
                self.embed_q[tok_cur].astype(np.float32) * (self.embed_s[tok_cur, 0].astype(np.float32) * self.EMBED_SCALE)
            ).astype(np.float16)
            self._t_emb.data[0, 0, 2816:] = h_cur
            self.req.infer()
            p2 = self._t_p2.data
            if temp <= 0.0:
                nd = int(p2[0, 0, 1, 0])
                if nd in MEDIA_PLACEHOLDER_IDS:
                    return [], []
                drafts.append(nd)
                dists.append((np.array([nd], dtype=np.int64), np.array([1.0], dtype=np.float32)))
            else:
                v64 = p2[0, 0, 0, :].view(np.float32)
                i64 = p2[0, 0, 1, :]
                q_ids, q_probs = top64_distribution(v64, i64, cur_hist, params)
                nd = int(q_ids[0]) if q_ids.size == 1 else int(rng.choice(q_ids, p=q_probs))
                if nd in MEDIA_PLACEHOLDER_IDS:
                    return [], []
                drafts.append(nd)
                dists.append((q_ids, q_probs))
                cur_hist.append(nd)
            tok_cur = nd
            h_cur = self._t_proj.data.reshape(-1)
        return drafts, dists


_SUPPORTED_VISION_TOKENS = (70, 140, 280, 560, 1120)
_VIDEO_EXTS = (".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v")


def get_aspect_ratio_preserving_size(
    height: int,
    width: int,
    patch_size: int = 16,
    max_patches: int = 2520,
    pooling_kernel_size: int = 3,
) -> tuple[int, int]:
    """Exact Gemma 4 aspect-ratio-preserving resize target (multiples of patch_size * pooling_kernel_size = 48)."""
    total_px = height * width
    target_px = max_patches * (patch_size**2)
    factor = math.sqrt(target_px / max(1, total_px))
    ideal_height = factor * height
    ideal_width = factor * width
    side_mult = pooling_kernel_size * patch_size

    target_height = int(math.floor(ideal_height / side_mult)) * side_mult
    target_width = int(math.floor(ideal_width / side_mult)) * side_mult

    if target_height == 0 and target_width == 0:
        target_height = side_mult
        target_width = side_mult

    max_side_length = (max_patches // (pooling_kernel_size**2)) * side_mult
    if target_height == 0:
        target_height = side_mult
        target_width = max(side_mult, min(int(math.floor(width / max(1, height))) * side_mult, max_side_length))
    elif target_width == 0:
        target_width = side_mult
        target_height = max(side_mult, min(int(math.floor(height / max(1, width))) * side_mult, max_side_length))

    return target_height, target_width


def preprocess_rgb_to_gemma4_patches(
    rgb: np.ndarray,
    max_soft_tokens: int = 280,
    pad_to_patches: int = 2520,
    patch_size: int = 16,
    pooling_kernel_size: int = 3,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Preprocess an HxWx3 uint8 RGB image into Gemma 4 ViT static-padded inputs.

    Returns (pixel_values [1, pad_to_patches, 768] f32, pixel_position_ids [1, pad_to_patches, 2] i64, n_valid_tokens).
    """
    from PIL import Image

    if rgb.ndim == 2:
        rgb = np.stack([rgb, rgb, rgb], axis=-1)
    elif rgb.shape[2] == 4:
        rgb = rgb[:, :, :3]
    h, w = int(rgb.shape[0]), int(rgb.shape[1])
    max_patches = min(pad_to_patches, max_soft_tokens * (pooling_kernel_size**2))
    th, tw = get_aspect_ratio_preserving_size(h, w, patch_size=patch_size, max_patches=max_patches, pooling_kernel_size=pooling_kernel_size)
    if th != h or tw != w:
        pil_img = Image.fromarray(rgb, mode="RGB").resize((tw, th), Image.Resampling.BICUBIC)
        arr = np.asarray(pil_img, dtype=np.float32) * (1.0 / 255.0)
    else:
        arr = rgb.astype(np.float32) * (1.0 / 255.0)

    ph = th // patch_size
    pw = tw // patch_size
    # Exact Gemma4ImageProcessor HWC patch order: [H_p, W_p, 16, 16, 3] -> [N_patches, 768]
    patches = arr.reshape(ph, patch_size, pw, patch_size, 3).transpose(0, 2, 1, 3, 4).reshape(ph * pw, patch_size * patch_size * 3)
    grid_x, grid_y = np.meshgrid(np.arange(pw, dtype=np.int64), np.arange(ph, dtype=np.int64), indexing="xy")
    positions = np.stack([grid_x, grid_y], axis=-1).reshape(ph * pw, 2)
    n_valid = (ph * pw) // (pooling_kernel_size**2)

    pad_len = pad_to_patches - patches.shape[0]
    if pad_len > 0:
        patches = np.pad(patches, [(0, pad_len), (0, 0)], mode="constant", constant_values=0.0)
        positions = np.pad(positions, [(0, pad_len), (0, 0)], mode="constant", constant_values=-1)
    return np.ascontiguousarray(patches[None, :, :], dtype=np.float32), np.ascontiguousarray(positions[None, :, :], dtype=np.int64), n_valid


def _resolve_media_url(item: dict, key: str) -> str:
    val = item.get(key)
    if isinstance(val, dict):
        return str(val.get("url") or val.get("path") or "").strip()
    if isinstance(val, str):
        return val.strip()
    for alt in ("url", "path", "image", "video"):
        if isinstance(item.get(alt), str) and item[alt].strip():
            return item[alt].strip()
    return ""


def _is_video_source(src: str) -> bool:
    low = src.lower().split("?", 1)[0]
    return low.startswith("data:video/") or any(low.endswith(ext) for ext in _VIDEO_EXTS)


def _file_uri_to_path(src: str) -> str:
    if src.lower().startswith("file://"):
        parsed = urllib.parse.urlparse(src)
        p = urllib.parse.unquote(parsed.path)
        if os.name == "nt" and p.startswith("/") and len(p) >= 3 and p[2] == ":":
            p = p[1:]
        return p
    return src


def load_image_rgb(src: str) -> np.ndarray:
    """Load an RGB uint8 numpy image from base64 data URI, http(s) URL, file URI, or local path."""
    from PIL import Image

    if src.startswith("data:"):
        _, b64 = src.split(",", 1)
        raw = base64.b64decode(b64)
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        return np.asarray(img, dtype=np.uint8)
    if src.startswith(("http://", "https://")):
        req = urllib.request.Request(src, headers={"User-Agent": "Gemma4-OpenVINO-Server/1.1"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read()
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        return np.asarray(img, dtype=np.uint8)
    p = _file_uri_to_path(src)
    if os.path.exists(p):
        img = Image.open(p).convert("RGB")
        return np.asarray(img, dtype=np.uint8)
    # Fallback: raw base64 string without data: prefix
    raw = base64.b64decode(src)
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    return np.asarray(img, dtype=np.uint8)


def sample_video_frames(
    src: str,
    target_fps: float | None = None,
    max_frames: int = 60,
) -> list[tuple[float, np.ndarray]]:
    """Sample RGB frames from a video using OpenCV (cv2.VideoCapture).

    Default: 1.0 fps up to 60s; for clips > 60s, auto-scales fps = 60.0 / duration_s
    to cap at 60 frames unless target_fps is explicitly supplied.
    """
    import cv2

    tmp_path = None
    try:
        if src.startswith("data:"):
            _, b64 = src.split(",", 1)
            raw = base64.b64decode(b64)
            fd, tmp_path = tempfile.mkstemp(suffix=".mp4")
            with os.fdopen(fd, "wb") as fp:
                fp.write(raw)
            vpath = tmp_path
        elif src.startswith(("http://", "https://")):
            req = urllib.request.Request(src, headers={"User-Agent": "Gemma4-OpenVINO-Server/1.1"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                raw = resp.read()
            fd, tmp_path = tempfile.mkstemp(suffix=".mp4")
            with os.fdopen(fd, "wb") as fp:
                fp.write(raw)
            vpath = tmp_path
        else:
            vpath = _file_uri_to_path(src)
            if not os.path.exists(vpath):
                raise FileNotFoundError(f"Video file not found: {vpath}")

        cap = cv2.VideoCapture(vpath)
        if not cap.isOpened():
            raise ValueError(f"OpenCV failed to open video: {src}")
        try:
            native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            if native_fps <= 0.0 or math.isnan(native_fps):
                native_fps = 30.0
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            if total_frames <= 0:
                # Fallback linear scan if container lacks frame count header
                all_frames: list[np.ndarray] = []
                while True:
                    ok, frm = cap.read()
                    if not ok:
                        break
                    all_frames.append(frm)
                total_frames = len(all_frames)
                if total_frames == 0:
                    raise ValueError(f"Video contains 0 readable frames: {src}")
                duration_s = total_frames / native_fps
                eff_fps = float(target_fps) if target_fps is not None else (1.0 if duration_s <= max_frames else (max_frames / duration_s))
                eff_fps = max(1e-3, eff_fps)
                step_s = 1.0 / eff_fps
                out: list[tuple[float, np.ndarray]] = []
                t_cur = 0.0
                while t_cur < duration_s + 1e-6:
                    idx = min(total_frames - 1, int(round(t_cur * native_fps)))
                    rgb = cv2.cvtColor(all_frames[idx], cv2.COLOR_BGR2RGB)
                    out.append((round(t_cur, 2), rgb))
                    t_cur += step_s
                    if target_fps is None and len(out) >= max_frames:
                        break
                return out

            duration_s = total_frames / native_fps
            if target_fps is not None:
                eff_fps = max(1e-3, float(target_fps))
            else:
                eff_fps = 1.0 if duration_s <= float(max_frames) else (float(max_frames) / duration_s)

            step_s = 1.0 / eff_fps
            timestamps: list[float] = []
            t_cur = 0.0
            while t_cur < max(duration_s, 1e-3):
                timestamps.append(t_cur)
                t_cur += step_s
                if target_fps is None and len(timestamps) >= max_frames:
                    break
            if not timestamps:
                timestamps = [0.0]

            frames: list[tuple[float, np.ndarray]] = []
            last_idx = -1
            for ts in timestamps:
                f_idx = min(total_frames - 1, max(0, int(round(ts * native_fps))))
                if f_idx == last_idx and len(frames) > 0:
                    continue
                cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
                ok, bgr = cap.read()
                if not ok:
                    continue
                last_idx = f_idx
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                frames.append((round(f_idx / native_fps, 2), rgb))
            if not frames:
                raise ValueError(f"Failed to decode any frames from video: {src}")
            return frames
        finally:
            cap.release()
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


class Gemma4VisionEncoderOV:
    """Standalone INT8 OpenVINO Vision Encoder + Multimodal Projector (batch=1 sequential, zero GPU.0 spill)."""

    IR_MAX_SOFT_TOKENS = 280
    IR_MAX_PATCHES = 2520

    def __init__(
        self,
        xml_path: str,
        device: str,
        cache_dir: str,
        image_tokens: int = 280,
        video_tokens: int = 70,
        precision: str = "f16",
    ):
        import openvino as ov

        # Dedicated ov.Core so vision compilation NEVER touches the backbone's custom-op CONFIG_FILE!
        self._core = ov.Core()
        avail = list(self._core.available_devices)
        # gemma4-local-patch: gpu-name-alias-v2
        if device.startswith('GPU') and device not in avail:
            if 'GPU' in avail:
                device = 'GPU'
            elif 'GPU.0' in avail:
                device = 'GPU.0'
            elif any(d.startswith('GPU') for d in avail):
                device = sorted(d for d in avail if d.startswith('GPU'))[0]
        if device not in avail:
            fallback = "GPU.0" if "GPU.0" in avail else ("GPU" if "GPU" in avail else "CPU")
            print(f"[gemma4-vision] {device} not detected (available: {avail}); placing vision encoder on {fallback} (single-card mode).", flush=True)
            device = fallback
        self.device = device
        self.precision = "f32" if device == "CPU" else precision

        if image_tokens > self.IR_MAX_SOFT_TOKENS:
            print(
                f"[gemma4-vision] NOTE: --vision-tokens={image_tokens} exceeds vision_int8_ov fixed pooler output_length={self.IR_MAX_SOFT_TOKENS}; clamping to {self.IR_MAX_SOFT_TOKENS}.",
                flush=True,
            )
        self.image_tokens = min(int(image_tokens), self.IR_MAX_SOFT_TOKENS)
        self.video_tokens = min(int(video_tokens), self.IR_MAX_SOFT_TOKENS)

        t0 = time.perf_counter()
        m = self._core.read_model(str(xml_path))
        # Pin static batch=1, N=2520 patches -> eliminates dynamic-shape recompiles & ViT activation spikes!
        m.reshape({"pixel_values": [1, self.IR_MAX_PATCHES, 768], "pixel_position_ids": [1, self.IR_MAX_PATCHES, 2]})
        # Omit OpenVINO CACHE_DIR for vision_encoder_int8: OV 2026.4.1 oneDNN GPU .blob reload
        # triggers CL_INVALID_KERNEL_ARGS, whereas fresh compile uses Intel driver cache (~3.5s).
        props = {"PERFORMANCE_HINT": "LATENCY"}
        if device.startswith("GPU"):
            props["INFERENCE_PRECISION_HINT"] = self.precision
        self.cm = self._core.compile_model(m, device, props)
        del m
        self.req = self.cm.create_infer_request()
        self._lock = threading.Lock()
        # One-time warm-up pass (batch=1)
        self.req.infer({
            "pixel_values": np.zeros((1, self.IR_MAX_PATCHES, 768), dtype=np.float32),
            "pixel_position_ids": np.full((1, self.IR_MAX_PATCHES, 2), -1, dtype=np.int64),
        })
        print(
            f"[gemma4-vision] compiled {os.path.basename(xml_path)} on {device} ({self.precision}, static [1,{self.IR_MAX_PATCHES},768], batch=1) "
            f"in {time.perf_counter()-t0:.2f}s (image_tokens={self.image_tokens}, video_tokens={self.video_tokens})",
            flush=True,
        )

    def encode_rgb(self, rgb: np.ndarray, max_soft_tokens: int | None = None) -> np.ndarray:
        """Encode a single RGB image sequentially (batch=1) -> [N_valid, 2816] float32 language-space embeddings."""
        budget = min(int(max_soft_tokens or self.image_tokens), self.IR_MAX_SOFT_TOKENS)
        pv, pp, _ = preprocess_rgb_to_gemma4_patches(rgb, max_soft_tokens=budget, pad_to_patches=self.IR_MAX_PATCHES)
        with self._lock:
            self.req.infer({"pixel_values": pv, "pixel_position_ids": pp})
            embeds = self.req.get_output_tensor(0).data[0].copy()  # [280, 2816] f32
            mask = self.req.get_output_tensor(1).data[0].astype(bool).copy()  # [280] bool
        valid = np.ascontiguousarray(embeds[mask], dtype=np.float32)
        if valid.shape[0] == 0:
            raise ValueError("Vision encoder produced 0 valid tokens")
        if np.isnan(valid).any() or np.isinf(valid).any():
            raise RuntimeError("Vision encoder produced NaN/Inf embeddings")
        return valid

    def encode_image_source(self, src: str, max_soft_tokens: int | None = None) -> np.ndarray:
        rgb = load_image_rgb(src)
        return self.encode_rgb(rgb, max_soft_tokens=max_soft_tokens)

    def encode_video_source(
        self,
        src: str,
        video_fps: float | None = None,
        video_tokens: int | None = None,
    ) -> list[tuple[float, np.ndarray]]:
        frames = sample_video_frames(src, target_fps=video_fps, max_frames=60)
        tok_budget = min(int(video_tokens or self.video_tokens), self.IR_MAX_SOFT_TOKENS)
        out: list[tuple[float, np.ndarray]] = []
        for ts, rgb in frames:
            emb = self.encode_rgb(rgb, max_soft_tokens=tok_budget)
            out.append((ts, emb))
        return out


def messages_have_media(messages: list[dict]) -> bool:
    for msg in messages or []:
        c = msg.get("content")
        if isinstance(c, list):
            for item in c:
                if isinstance(item, dict) and item.get("type") in ("image_url", "image", "video_url", "video"):
                    return True
    return False


def build_gemma4_multimodal_inputs(
    messages: list[dict],
    tok,
    enable_thinking: bool,
    vision_enc: Gemma4VisionEncoderOV | None,
    req_body: dict,
) -> tuple[list[int], list[tuple[int, np.ndarray]], dict]:
    """Tokenize OpenAI messages with optional image_url/video_url content arrays.

    Places image/video tokens BEFORE text per Gemma 4's multimodal template:
      - Images: [BOI(255999)] + [IMAGE(258880)] * N + [EOI(258882)]
      - Videos: interleaved [0.0s] [BOI][IMAGE*N][EOI] [1.0s] ...
    Returns (prompt_ids, vision_spans [(start_idx, embeds_f32 [N, 2816])], vision_stats).
    """
    if not messages_have_media(messages):
        prompt = format_gemma4_prompt(messages, enable_thinking=enable_thinking, tools=req_body.get("tools") or [])
        return tok.encode(prompt, add_special_tokens=False).ids, [], {}

    if vision_enc is None:
        raise ValueError("Request contains image/video content, but vision encoder is disabled (--vision-device off or missing vision_int8_ov).")

    tv0 = time.perf_counter()
    req_img_toks = req_body.get("vision_tokens")
    req_vid_toks = req_body.get("video_tokens")
    req_vid_fps = req_body.get("video_fps")
    if req_vid_fps is not None:
        req_vid_fps = float(req_vid_fps)

    def _enc(s: str) -> list[int]:
        return tok.encode(s, add_special_tokens=False).ids if s else []

    ids: list[int] = _enc("<bos>")
    vision_spans: list[tuple[int, np.ndarray]] = []
    n_images = 0
    n_video_frames = 0
    n_vision_tokens = 0

    tools = req_body.get("tools") or []
    loop_msgs = list(messages or [])
    call_names: dict[str, str] = {}
    sys_chunks: list[str] = []
    has_sys = False
    while loop_msgs and loop_msgs[0].get("role") in ("system", "developer"):
        has_sys = True
        chunk = extract_text_content(loop_msgs[0].get("content")).strip()
        if chunk:
            sys_chunks.append(chunk)
        loop_msgs = loop_msgs[1:]
    sys_txt = "\n\n".join(sys_chunks)
    tool_blocks = []
    if isinstance(tools, list):
        for t in tools:
            tb = _gemma_format_function_declaration(t)
            if tb:
                tool_blocks.append(tb)
    if enable_thinking or tool_blocks or has_sys:
        sys_parts = ["<|turn>system\n"]
        if enable_thinking:
            sys_parts.append("<|think|>\n")
        if sys_txt:
            sys_parts.append(sys_txt)
            if tool_blocks:
                sys_parts.append("\n")
        sys_parts.extend(tool_blocks)
        sys_parts.append("<turn|>\n")
        ids.extend(_enc("".join(sys_parts)))

    mi_idx = 0
    n_msgs = len(loop_msgs)
    ends_with_tool_response = False
    while mi_idx < n_msgs:
        msg = loop_msgs[mi_idx]
        role = msg.get("role", "user")
        if role == "tool":
            while mi_idx < n_msgs and loop_msgs[mi_idx].get("role") == "tool":
                tmsg = loop_msgs[mi_idx]
                tname = tmsg.get("name") or call_names.get(str(tmsg.get("tool_call_id") or ""), "unknown")
                ids.extend(_enc(format_gemma4_tool_response_block(tname, extract_text_content(tmsg.get("content")))))
                mi_idx += 1
            if mi_idx == n_msgs:
                ends_with_tool_response = True
            else:
                ids.extend(_enc("<turn|>\n"))
            continue
        if role == "assistant":
            ids.extend(_enc("<|turn>model\n"))
            while mi_idx < n_msgs and loop_msgs[mi_idx].get("role") == "assistant":
                amsg = loop_msgs[mi_idx]
                atxt = strip_thinking(extract_text_content(amsg.get("content")))
                if atxt:
                    ids.extend(_enc(atxt))
                last_name = "unknown"
                for tc in (amsg.get("tool_calls") or []):
                    if not isinstance(tc, dict):
                        continue
                    fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
                    if not isinstance(fn, dict):
                        continue
                    aname = str(fn.get("name") or "")
                    if not aname:
                        continue
                    last_name = aname
                    ids.extend(_enc(format_gemma4_tool_call_block(aname, fn.get("arguments"))))
                    if tc.get("id"):
                        call_names[str(tc.get("id"))] = aname
                mi_idx += 1
                saw_tool_after = False
                while mi_idx < n_msgs and loop_msgs[mi_idx].get("role") == "tool":
                    saw_tool_after = True
                    tmsg = loop_msgs[mi_idx]
                    tname = tmsg.get("name") or call_names.get(str(tmsg.get("tool_call_id") or "")) or last_name
                    ids.extend(_enc(format_gemma4_tool_response_block(tname, extract_text_content(tmsg.get("content")))))
                    mi_idx += 1
                if saw_tool_after:
                    if mi_idx < n_msgs and loop_msgs[mi_idx].get("role") == "assistant":
                        continue
                    if mi_idx == n_msgs:
                        ends_with_tool_response = True
                    else:
                        ids.extend(_enc("<turn|>\n"))
                else:
                    ids.extend(_enc("<turn|>\n"))
                break
            continue

        g_role = role
        ids.extend(_enc(f"<|turn>{g_role}\n"))
        media_items = []
        text_chunks: list[str] = []
        while mi_idx < n_msgs and loop_msgs[mi_idx].get("role", "user") == role:
            content = loop_msgs[mi_idx].get("content")
            if isinstance(content, list):
                tparts = []
                for item in content:
                    if isinstance(item, str):
                        tparts.append(item)
                    elif isinstance(item, dict):
                        tp = item.get("type", "")
                        if tp == "text":
                            tparts.append(str(item.get("text", "")))
                        elif tp in ("image_url", "image", "video_url", "video"):
                            media_items.append(item)
                txt = "".join(tparts).strip()
            else:
                txt = extract_text_content(content).strip()
            if txt:
                text_chunks.append(txt)
            mi_idx += 1

        # Place all image/video tokens BEFORE text per Gemma 4's multimodal convention
        for mi in media_items:
            tp = mi.get("type", "")
            if tp in ("video_url", "video"):
                src = _resolve_media_url(mi, "video_url")
                item_fps = mi.get("video_fps", req_vid_fps)
                if isinstance(mi.get("video_url"), dict) and "fps" in mi["video_url"]:
                    item_fps = float(mi["video_url"]["fps"])
                frame_pairs = vision_enc.encode_video_source(src, video_fps=item_fps, video_tokens=req_vid_toks)
                for fi, (ts, emb) in enumerate(frame_pairs):
                    if fi > 0:
                        ids.extend(_enc(" "))
                    ids.extend(_enc(f"[{ts:.1f}s] "))
                    ids.append(BOI_TOKEN_ID)
                    v_start = len(ids)
                    n_tok = int(emb.shape[0])
                    ids.extend([IMAGE_TOKEN_ID] * n_tok)
                    vision_spans.append((v_start, emb))
                    ids.append(EOI_TOKEN_ID)
                    n_video_frames += 1
                    n_vision_tokens += n_tok
            else:
                src = _resolve_media_url(mi, "image_url")
                if _is_video_source(src):
                    frame_pairs = vision_enc.encode_video_source(src, video_fps=req_vid_fps, video_tokens=req_vid_toks)
                    for fi, (ts, emb) in enumerate(frame_pairs):
                        if fi > 0:
                            ids.extend(_enc(" "))
                        ids.extend(_enc(f"[{ts:.1f}s] "))
                        ids.append(BOI_TOKEN_ID)
                        v_start = len(ids)
                        n_tok = int(emb.shape[0])
                        ids.extend([IMAGE_TOKEN_ID] * n_tok)
                        vision_spans.append((v_start, emb))
                        ids.append(EOI_TOKEN_ID)
                        n_video_frames += 1
                        n_vision_tokens += n_tok
                else:
                    emb = vision_enc.encode_image_source(src, max_soft_tokens=req_img_toks)
                    ids.append(BOI_TOKEN_ID)
                    v_start = len(ids)
                    n_tok = int(emb.shape[0])
                    ids.extend([IMAGE_TOKEN_ID] * n_tok)
                    vision_spans.append((v_start, emb))
                    ids.append(EOI_TOKEN_ID)
                    n_images += 1
                    n_vision_tokens += n_tok

        merged_txt = "\n\n".join(text_chunks)
        if merged_txt:
            ids.extend(_enc(merged_txt))
        ids.extend(_enc("<turn|>\n"))

    if not ends_with_tool_response:
        ids.extend(_enc("<|turn>model\n"))
    if not enable_thinking:
        ids.extend(_enc("<|channel>thought\n<channel|>"))

    vision_ms = (time.perf_counter() - tv0) * 1e3
    stats = {
        "vision_ms": round(vision_ms, 1),
        "vision_images": n_images,
        "vision_video_frames": n_video_frames,
        "vision_tokens": n_vision_tokens,
    }
    return ids, vision_spans, stats


def _swap_input_ids_to_inputs_embeds(model, max_m: int) -> None:
    """In-memory graph rewrite replacing Gather(embed_tokens, input_ids) * sqrt(2816) with Parameter('inputs_embeds').

    Leaves model .xml/.bin on disk untouched, leaves BITCOS MoE / 256k FP16 KV / Split-K=128 untouched,
    prunes 738 MB embed_tokens.q off GPU.0, and allows zero-overhead vision embedding splicing during prefill.
    """
    import openvino as ov

    p_ids = None
    for p in model.get_parameters():
        if "input_ids" in p.output(0).get_names() or p.get_friendly_name() == "input_ids":
            p_ids = p
            break
    if p_ids is None:
        raise RuntimeError("Could not find 'input_ids' parameter in backbone IR")

    # Trace input_ids -> Gather -> (optional Convert) -> Multiply(sqrt(2816))
    gather_targets = [ti.get_node() for ti in p_ids.output(0).get_target_inputs()]
    if len(gather_targets) != 1 or gather_targets[0].get_type_name() != "Gather":
        raise RuntimeError(f"Expected single Gather consumer of input_ids, got {[n.get_type_name() for n in gather_targets]}")
    cur = gather_targets[0]
    while True:
        outs = [ti.get_node() for ti in cur.output(0).get_target_inputs()]
        if len(outs) == 1 and outs[0].get_type_name() in ("Convert", "Multiply"):
            cur = outs[0]
            if cur.get_type_name() == "Multiply":
                break
        else:
            break
    if cur.get_type_name() != "Multiply":
        raise RuntimeError(f"Expected Multiply(sqrt(2816)) after embed Gather, ended at {cur.get_type_name()} ({cur.get_friendly_name()})")

    p_emb = ov.opset13.parameter(ov.PartialShape([1, ov.Dimension(1, max_m), 2816]), ov.Type.f32, name="inputs_embeds")
    p_emb.output(0).set_names({"inputs_embeds"})
    for ti in list(cur.output(0).get_target_inputs()):
        ti.replace_source_output(p_emb.output(0))
    model.remove_parameter(p_ids)
    model.add_parameters([p_emb])
    model.validate_nodes_and_infer_types()


class Gemma4Engine:
    """Compiled Gemma 4 26B-A4B OpenVINO GPU engine with optional PLD + EAGLE-3 + safe KV rollback."""

    def __init__(self, args: argparse.Namespace):
        import openvino as ov

        self._ov = ov
        self.args = args
        ops_mod = _load_ops_module(args.ops)
        os.makedirs(args.cache, exist_ok=True)
        core = ops_mod.register(ov.Core(), gpu=True, out_dir=os.path.join(args.cache, "_kernels"))
        self.core = core

        xml_path = str(args.model)
        bin_path = args.bin if args.bin else str(Path(xml_path).with_suffix(".bin"))

        t0 = time.perf_counter()
        model = core.read_model(xml_path, bin_path)

        # Optional Official Gemma 4 MTP Assistant & v1.1 Vision: extract INT8 embed_tokens before pin_f32_ops!
        mtp_xml = str(getattr(args, "mtp", "") or "").strip()
        if mtp_xml.lower() == "auto":
            # local patch: look next to the script and in the data folder (cwd)
            cand = _find_data_file("mtp/mtp_assistant.xml")
            mtp_xml = str(cand) if cand is not None else ""
        self.mtp_k = max(1, min(5, int(getattr(args, "mtp_k", 3) or 3)))

        vis_dev = str(getattr(args, "vision_device", "off") or "off").strip()
        vis_xml = str(getattr(args, "vision_model", "auto") or "auto").strip()
        if vis_dev.lower() == "off":
            vis_xml = ""
        elif vis_xml.lower() == "auto":
            # local patch: look next to the script and in the data folder (cwd)
            vcand = _find_data_file("vision_int8_ov/vision_encoder_int8.xml")
            if vcand is not None:
                vis_xml = str(vcand)
            else:
                print(f"[gemma4-vision] WARNING: vision IR not found at {SCRIPT_DIR / 'vision_int8_ov' / 'vision_encoder_int8.xml'} or {Path.cwd() / 'vision_int8_ov' / 'vision_encoder_int8.xml'}; disabling vision.", flush=True)
                vis_xml = ""

        mtp_embed_q = mtp_embed_s = None
        if mtp_xml or vis_xml:
            mtp_embed_q, mtp_embed_s = _extract_embed_table(model)
        self._embed_q = mtp_embed_q
        self._embed_s = mtp_embed_s
        self.uses_inputs_embeds = False
        self.vision: Gemma4VisionEncoderOV | None = None

        # Auto-detect Step 6A 3-input mask-free In-Place KV IR vs legacy Fixed-KV ScatterUpdate IR
        raw_input_names = {n for inp in model.inputs for n in inp.get_names()}
        self.mask_free_ip = "causal_mask_full" not in raw_input_names
        raw_has_logits_start = "logits_start" in raw_input_names
        self.fixed_kv = self.mask_free_ip
        self.max_kv_global = MAX_KV_GLOBAL

        if self.mask_free_ip:
            max_kv = 0
            for v in model.get_variables():
                ps = v.get_info().data_shape
                if ps.rank.is_static and ps.rank.get_length() == 4 and ps[2].is_static:
                    max_kv = max(max_kv, int(ps[2].get_length()))
            if max_kv > 0:
                self.max_kv_global = max_kv
            max_m = max(16, int(args.prefill_chunk))
            reshape_map = {
                "input_ids": [1, ov.Dimension(1, max_m)],
                "position_ids": [1, ov.Dimension(1, max_m)],
            }
            if raw_has_logits_start:
                reshape_map["logits_start"] = [1]
            model.reshape(reshape_map)

        if hasattr(ops_mod, "pin_f32_ops"):
            if mtp_xml:
                import inspect
                sig = inspect.signature(ops_mod.pin_f32_ops)
                if "expose_shared_kv" in sig.parameters:
                    ops_mod.pin_f32_ops(model, mtp_outputs=True, expose_shared_kv=True)
                else:
                    ops_mod.pin_f32_ops(model)
            else:
                ops_mod.pin_f32_ops(model)

        if vis_xml and self.mask_free_ip and self._embed_q is not None:
            _swap_input_ids_to_inputs_embeds(model, max_m=max(16, int(args.prefill_chunk)))
            self.uses_inputs_embeds = True

        post_in_names = {n for inp in model.inputs for n in inp.get_names()}
        raw_out_names = {n for o in model.outputs for n in o.get_names()}
        self.top64_mode = ("top64_vals" in raw_out_names and "top64_idx" in raw_out_names)
        self.has_last_hn = "last_hidden_state" in raw_out_names
        self.has_shared_kv_params = all(k in post_in_names for k in ("kv_k_28", "kv_v_28", "kv_k_29", "kv_v_29"))

        if not self.mask_free_ip:
            for inp in model.inputs:
                if "causal_mask_full" in inp.get_names():
                    ps = inp.get_partial_shape()
                    if ps.rank.is_static and ps.rank.get_length() == 4 and ps[3].is_static:
                        self.fixed_kv = True
                        self.max_kv_global = int(ps[3].get_length())
                    break

            if self.fixed_kv:
                max_m = max(16, int(args.prefill_chunk))
                model.reshape({
                    "input_ids": [1, ov.Dimension(1, max_m)],
                    "position_ids": [1, ov.Dimension(1, max_m)],
                    "causal_mask_sliding": [1, 1, ov.Dimension(1, max_m), MAX_KV_SLIDING],
                    "causal_mask_full": [1, 1, ov.Dimension(1, max_m), self.max_kv_global],
                    "logits_start": [1],
                })

        if int(args.ctx) <= 0 or int(args.ctx) > self.max_kv_global:
            args.ctx = self.max_kv_global

        self.eagle3: Eagle3DrafterOV | None = None
        self.aux_out_idx: int | None = None
        if args.eagle3:
            embed_q, embed_s = _extract_embed_table(model)
            e3_dev = args.eagle3_device if args.eagle3_device else args.device
            self.eagle3 = Eagle3DrafterOV(core, args.eagle3, e3_dev, args.cache, embed_q, embed_s)
            self.aux_out_idx = _attach_eagle3_aux_outputs(model, self.eagle3.aux_layers_0based)

        cache_suffix = "_mtp" if mtp_xml else ("_e3" if args.eagle3 else "")
        if self.uses_inputs_embeds:
            cache_suffix += "_vis"
        props = {
            "CACHE_DIR": str(args.cache) + cache_suffix,
            "PERFORMANCE_HINT": "LATENCY",
            "DYNAMIC_QUANTIZATION_GROUP_SIZE": "0" if self.mask_free_ip else "64",
        }
        if mtp_xml:
            props["INFERENCE_PRECISION_HINT"] = "f16"
        if not self.fixed_kv:
            props["KV_CACHE_PRECISION"] = args.kv_precision
        try:  # cache guards: wipe everything if the GPU plugin DLL changed, then *.blob if XML / ops / kernels changed
            import cache_guard
            _ops_p = Path(args.ops)
            _ops_dir = _ops_p.parent if _ops_p.is_file() else _ops_p
            _ov_plugin = Path(ov.__file__).resolve().parent / "libs" / "openvino_intel_gpu_plugin.dll"
            cache_guard.plugin_guard(args.cache, props["CACHE_DIR"], str(_ov_plugin), log=lambda m: print(m, flush=True))
            cache_guard.guard(props["CACHE_DIR"], xml_path, sorted(_ops_dir.glob("*.py")), os.path.join(args.cache, "_kernels"), log=lambda m: print(m, flush=True))
        except Exception as _e:
            print(f"[gemma4] WARNING: cache guard failed ({_e}); delete the cache dir manually after any ops/plugin change", flush=True)
        os.makedirs(props["CACHE_DIR"], exist_ok=True)
        self.cm = core.compile_model(model, args.device, props)
        del model
        self._core = core
        dt = time.perf_counter() - t0
        self.req = self.cm.create_infer_request()
        self.input_names = {n for inp in self.cm.inputs for n in inp.get_names()}

        # Zero-copy shared GPU RemoteTensors for L28/L29 KV when MTP is active (0 MB extra KV VRAM!)
        self._shared_kv: dict = {}
        self.mtp: OfficialMtpDrafterOV | None = None
        if self.has_shared_kv_params:
            ctx = core.get_default_context(args.device)
            for kv_name, shp in (
                ("kv_k_28", [1, 8, 1280, 256]),
                ("kv_v_28", [1, 8, 1280, 256]),
                ("kv_k_29", [1, 2, self.max_kv_global, 128]),
                ("kv_v_29", [1, 2, self.max_kv_global, 512]),
            ):
                rt = ctx.create_tensor(ov.Type.f16, ov.Shape(shp), {})
                self._shared_kv[kv_name] = rt
                self.req.set_tensor(kv_name, rt)
        if mtp_xml and self.has_shared_kv_params and self.has_last_hn and mtp_embed_q is not None:
            bb_cfg_file = os.path.join(args.cache, "_kernels", "gemma4_moe_ops.xml")
            self.mtp = OfficialMtpDrafterOV(
                core, mtp_xml, args.device, props["CACHE_DIR"], mtp_embed_q, mtp_embed_s, self._shared_kv
            )
            if os.path.exists(bb_cfg_file):
                core.set_property("GPU", {"CONFIG_FILE": bb_cfg_file})
        self.mtp_enabled = bool(self.mtp is not None and self.top64_mode and self.has_last_hn)
        pld_arg = str(getattr(args, "pld", "auto") or "auto").strip().lower()
        self.pld_mode = pld_arg if pld_arg in ("auto", "on", "off") else ("on" if pld_arg in ("1", "true", "yes") else "off")
        self.pld_k = max(1, min(5, int(getattr(args, "pld_k", 5) or 5)))
        self.pld_ngram = max(3, int(getattr(args, "pld_ngram", 5) or 5))
        self.pld_min_ngram = max(2, min(self.pld_ngram, int(getattr(args, "pld_min_ngram", 5) or 5)))
        self.pld_mtp_enabled = bool(self.mtp_enabled and self.pld_mode in ("auto", "on"))

        # Warm-up exact working shapes (M=1 + M=1+mtp_k + M=1+pld_k when Hybrid PLD+MTP enabled; zero duplicate request!)
        try:
            def _mk_warm_feed(wm: int) -> dict:
                if self.uses_inputs_embeds:
                    f = {"inputs_embeds": np.zeros((1, wm, 2816), np.float32), "position_ids": np.arange(wm, dtype=np.int64)[None, :]}
                else:
                    f = {"input_ids": np.zeros((1, wm), np.int64), "position_ids": np.arange(wm, dtype=np.int64)[None, :]}
                if "logits_start" in self.input_names:
                    f["logits_start"] = np.array([-1], np.int64)
                return f

            _wf = _mk_warm_feed(1)
            if self.mtp_enabled:
                m_ver = 1 + self.mtp_k
                warm_ms = [m_ver]
                if self.pld_mtp_enabled and (1 + self.pld_k) != m_ver:
                    warm_ms.append(1 + self.pld_k)
                for wm in warm_ms:
                    self.req.infer(_mk_warm_feed(wm))
                self.req.infer(_wf)
                self.req.reset_state()
                self.mtp.req.get_tensor("position_ids").data[0, 0] = 1
                self.mtp.req.get_tensor("kv_len").data[0] = 1
                self.mtp.req.infer()
                print(f"[gemma4] MTP warm-up done (M={warm_ms} + M=1 + zero-copy MTP, pld_cascade={self.pld_mode}(K={self.pld_k}))", flush=True)
            else:
                _wr = self.cm.create_infer_request()
                _wr.infer(_mk_warm_feed(2))
                _wr.infer(_wf)
                try:
                    _wr.reset_state()
                except Exception:
                    pass
                del _wr
                print("[gemma4] M=2 + M==1 warm-up + reset_state done (_warm_m1)", flush=True)
        except Exception as _e:
            print(f"[gemma4] WARNING: warm-up failed ({_e})", flush=True)

        # Initialize standalone INT8 Vision Encoder on --vision-device (dedicated ov.Core -> zero backbone CONFIG_FILE conflict)
        if vis_xml and self.uses_inputs_embeds:
            self.vision = Gemma4VisionEncoderOV(
                xml_path=vis_xml,
                device=vis_dev,
                cache_dir=props["CACHE_DIR"],
                image_tokens=int(getattr(args, "vision_tokens", 280) or 280),
                video_tokens=int(getattr(args, "video_tokens", 70) or 70),
                precision=str(getattr(args, "vision_precision", "f16") or "f16"),
            )

        self.has_logits_start = "logits_start" in self.input_names
        self.pld_enabled = bool((self.pld_mode == "on") and self.has_logits_start and not self.top64_mode)
        self.eagle3_enabled = bool(self.eagle3 is not None and self.has_logits_start and not self.top64_mode)
        if self.pld_mode == "on" and not self.pld_enabled and not self.pld_mtp_enabled:
            print("[gemma4] WARNING: --pld requires MTP Top-64 IR or full-logits IR with 'logits_start'; running base decode.", flush=True)

        # Preallocated M=1 numpy buffers for zero-allocation decode steps
        self._in_ids_1 = np.zeros((1, 1), dtype=np.int64)
        self._emb_1 = np.zeros((1, 1, 2816), dtype=np.float32)
        self._pos_1 = np.zeros((1, 1), dtype=np.int64)
        self._lstart_1 = np.array([-1], dtype=np.int64)
        self._feeds_m1 = (
            {"inputs_embeds": self._emb_1, "position_ids": self._pos_1}
            if self.uses_inputs_embeds
            else {"input_ids": self._in_ids_1, "position_ids": self._pos_1}
        )
        if self.has_logits_start:
            self._feeds_m1["logits_start"] = self._lstart_1
        self._out_t0 = self.req.get_output_tensor(0)
        self._out_t1 = self.req.get_output_tensor(1) if self.top64_mode else None
        self._out_t2 = self.req.get_output_tensor(2) if self.has_last_hn else None

        self.pos = 0
        self._cached_ids: list[int] = []
        self.last_aux: np.ndarray | None = None
        self.last_hn: np.ndarray | None = None
        self._rollback_warned = False
        print(
            f"[gemma4] compiled {os.path.basename(xml_path)} on {args.device} in {dt:.1f}s "
            f"(OV {ov.__version__}, step6a_ip={self.mask_free_ip}, top64={self.top64_mode}, max_kv={self.max_kv_global}, "
            f"dq={props['DYNAMIC_QUANTIZATION_GROUP_SIZE']}, pld={'on' if self.pld_enabled else 'off'}, "
            f"eagle3={'on' if self.eagle3_enabled else 'off'}, "
            f"mtp={'on(K=' + str(self.mtp_k) + ')' if self.mtp_enabled else 'off'})",
            flush=True,
        )

    def _embed_ids(self, ids) -> np.ndarray:
        """Exact bit-for-bit match to Gather_52(embed_q.f16 * embed_s.f16) -> Convert(f32) -> Multiply(sqrt(2816))."""
        arr = np.asarray(ids, dtype=np.int64)
        e16 = self._embed_q[arr].astype(np.float16) * self._embed_s[arr]
        return np.ascontiguousarray(e16.astype(np.float32) * EMBED_SCALE, dtype=np.float32)[None, :, :]

    def _read_top64_last(self) -> tuple[np.ndarray, np.ndarray]:
        v = self._out_t0.data.reshape(-1, 64)[-1]
        i = self._out_t1.data.reshape(-1, 64)[-1]
        if self._out_t2 is not None:
            self.last_hn = self._out_t2.data[0, -1].copy()
        return v, i

    def _run_chunk(self, ids: list[int], pos: int, n_logits: int = 1, chunk_embeds: np.ndarray | None = None):
        m = len(ids)
        if self.mask_free_ip:
            if self.uses_inputs_embeds:
                emb = chunk_embeds if chunk_embeds is not None else self._embed_ids(ids)
                feeds = {
                    "inputs_embeds": emb,
                    "position_ids": np.arange(pos, pos + m, dtype=np.int64)[None, :],
                }
            else:
                feeds = {
                    "input_ids": np.array([ids], dtype=np.int64),
                    "position_ids": np.arange(pos, pos + m, dtype=np.int64)[None, :],
                }
            if self.has_logits_start:
                feeds["logits_start"] = self._lstart_1 if n_logits == 1 else np.array([-n_logits], dtype=np.int64)
        else:
            mask_s, mask_g = make_fixed_masks(pos, m, self.max_kv_global) if self.fixed_kv else make_dynamic_masks(pos, m)
            feeds = {
                "input_ids": np.array([ids], dtype=np.int64),
                "position_ids": np.arange(pos, pos + m, dtype=np.int64)[None, :],
                "causal_mask_sliding": mask_s,
                "causal_mask_full": mask_g,
            }
            if self.has_logits_start:
                feeds["logits_start"] = self._lstart_1 if n_logits == 1 else np.array([-n_logits], dtype=np.int64)
        self.req.infer(feeds)
        if self.top64_mode:
            return self._read_top64_last()
        raw = self._out_t0.data[0]
        out = raw if raw.dtype == np.float32 else raw.astype(np.float32)  # [n_logits, vocab]
        if self.aux_out_idx is not None:
            self.last_aux = self.req.get_output_tensor(self.aux_out_idx).data.astype(np.float32, copy=True)
        return out

    def prefill(
        self,
        ids: list[int],
        use_prefix_cache: bool = False,
        vision_spans: list[tuple[int, np.ndarray]] | None = None,
        on_progress=None,
    ):
        has_vision = bool(vision_spans)
        if has_vision:
            # Never falsely match cached KV across distinct images sharing IMAGE_TOKEN_ID=258880 placeholders!
            use_prefix_cache = False
        start_idx = 0
        if use_prefix_cache and self.mask_free_ip and self._cached_ids and not self.eagle3_enabled:
            lcp = 0
            lim = min(len(self._cached_ids), len(ids))
            while lcp < lim and self._cached_ids[lcp] == ids[lcp]:
                lcp += 1
            # Ensure at least 1 token runs for fresh logits (+ last_hn), and ring sliding window has zero overwritten slots
            if lcp == len(ids) and lcp > 0:
                lcp -= 1
            ring_safe = (len(self._cached_ids) <= 1040) or ((len(self._cached_ids) - lcp) <= 16)
            if lcp > 0 and ring_safe:
                start_idx = lcp
                self.pos = lcp
        if start_idx == 0:
            self.req.reset_state()
            self.pos = 0
        # Invalidate cached IDs before chunk loop so a mid-prefill abort never leaves stale prefix cache.
        self._cached_ids = []
        chunk_sz = max(1, min(int(self.args.prefill_chunk), 128 if self.mask_free_ip else (16 if self.fixed_kv else 512)))
        mtp_m = (1 + self.mtp_k) if self.mtp_enabled else 1
        logits = None
        aux_chunks = []
        s = start_idx
        n = len(ids)
        while s < n:
            rem = n - s
            if rem >= chunk_sz:
                chunk = ids[s : s + chunk_sz]
            elif self.mtp_enabled and rem >= mtp_m:
                # Reuse the exact M=1+K verify shape for prefill tails -> zero extra JIT shapes & zero 590ms stalls!
                chunk = ids[s : s + mtp_m]
            elif self.fixed_kv and chunk_sz > 1:
                chunk = ids[s : s + 1]
            else:
                chunk = ids[s : s + rem]
            n_lg = len(chunk) if self.eagle3_enabled else 1
            chunk_embeds = None
            if self.uses_inputs_embeds:
                chunk_embeds = self._embed_ids(chunk)
                if has_vision and vision_spans:
                    c_end = s + len(chunk)
                    for v_start, v_emb in vision_spans:
                        v_end = v_start + v_emb.shape[0]
                        ov_lo = max(s, v_start)
                        ov_hi = min(c_end, v_end)
                        if ov_lo < ov_hi:
                            chunk_embeds[0, ov_lo - s : ov_hi - s, :] = v_emb[ov_lo - v_start : ov_hi - v_start, :]
            if len(chunk) == 1 and self.mask_free_ip and n_lg == 1:
                if self.uses_inputs_embeds:
                    self._emb_1[0, 0, :] = chunk_embeds[0, 0, :]
                else:
                    self._in_ids_1[0, 0] = chunk[0]
                self._pos_1[0, 0] = self.pos
                self.req.infer(self._feeds_m1)
                if self.top64_mode:
                    logits = self._read_top64_last()
                else:
                    raw = self._out_t0.data[0, 0]
                    logits = raw if raw.dtype == np.float32 else raw.astype(np.float32)
                if self.aux_out_idx is not None:
                    self.last_aux = self.req.get_output_tensor(self.aux_out_idx).data.astype(np.float32, copy=True)
            else:
                res = self._run_chunk(chunk, self.pos, n_logits=n_lg, chunk_embeds=chunk_embeds)
                logits = res if self.top64_mode else res[-1]
            if self.eagle3_enabled and self.last_aux is not None:
                aux_chunks.append(self.last_aux)
            self.pos += len(chunk)
            s += len(chunk)
            if on_progress is not None:
                on_progress()
        if self.eagle3_enabled and self.eagle3 is not None and aux_chunks:
            self.eagle3.observe_prefill(ids, np.concatenate(aux_chunks, axis=1))
        self._cached_ids = [] if has_vision else list(ids)
        assert logits is not None
        return logits

    def step(self, tok: int):
        start_pos = self.pos
        if self.mask_free_ip:
            if self.uses_inputs_embeds:
                self._emb_1[0, 0, :] = (self._embed_q[tok].astype(np.float16) * self._embed_s[tok, 0]).astype(np.float32) * EMBED_SCALE
            else:
                self._in_ids_1[0, 0] = tok
            self._pos_1[0, 0] = start_pos
            self.req.infer(self._feeds_m1)
            if self.top64_mode:
                logits = self._read_top64_last()
            else:
                raw = self._out_t0.data[0, 0]
                logits = raw if raw.dtype == np.float32 else raw.astype(np.float32)
            if self.aux_out_idx is not None:
                self.last_aux = self.req.get_output_tensor(self.aux_out_idx).data.astype(np.float32, copy=True)
        else:
            res = self._run_chunk([tok], start_pos, n_logits=1)
            logits = res if self.top64_mode else res[-1]
        self.pos += 1
        self._cached_ids.append(tok)
        if self.eagle3_enabled and self.eagle3 is not None and self.last_aux is not None:
            self.eagle3.observe_committed([tok], self.last_aux, start_pos)
        return logits

    def verify_mtp(self, cur_tok: int, drafts: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Single-pass M = 1 + K verify returning (vals [M, 64], idx [M, 64], last_hn [M, 2816]).
        Always runs at fixed M = 1 + len(drafts) (zero dynamic shape switches). Caller commits pos & cached_ids.
        """
        batch = [cur_tok] + drafts
        m = len(batch)
        if self.uses_inputs_embeds:
            feeds = {
                "inputs_embeds": self._embed_ids(batch),
                "position_ids": np.arange(self.pos, self.pos + m, dtype=np.int64)[None, :],
            }
        else:
            feeds = {
                "input_ids": np.array([batch], dtype=np.int64),
                "position_ids": np.arange(self.pos, self.pos + m, dtype=np.int64)[None, :],
            }
        self.req.infer(feeds)
        vals = self._out_t0.data[0].copy()   # [M, 64] f32
        idx = self._out_t1.data[0].copy()    # [M, 64] i32
        hns = self._out_t2.data[0].copy()    # [M, 2816] f16
        return vals, idx, hns

    def verify_draft(self, cur_tok: int, draft: list[int], pad_to: int = 0) -> np.ndarray:
        """Feed [cur_tok] + draft in a single batch forward pass, returning logits [1 + len(draft), vocab].
        When pad_to > len(batch) on Fixed-KV IR, pads to constant M=pad_to to avoid dynamic-M reallocation stalls!
        """
        batch = [cur_tok] + draft
        real_len = len(batch)
        if self.fixed_kv and pad_to > real_len and (self.pos + pad_to <= self.args.ctx):
            padded = batch + [0] * (pad_to - real_len)
            logits_all = self._run_chunk(padded, self.pos, n_logits=pad_to)
            self.pos += real_len
            if self.last_aux is not None:
                self.last_aux = self.last_aux[:, :real_len, :]
            return logits_all[:real_len]
        logits_batch = self._run_chunk(batch, self.pos, n_logits=real_len)
        self.pos += real_len
        return logits_batch

    def sync_eagle3_committed(self, committed_ids: list[int], start_pos: int) -> None:
        if self.eagle3_enabled and self.eagle3 is not None and self.last_aux is not None:
            self.eagle3.observe_committed(committed_ids, self.last_aux[:, : len(committed_ids), :], start_pos)

    def rollback_kv(self, target_pos: int, full_prefix_ids: list[int]) -> bool:
        """0.00 ms integer pos rollback on Fixed-KV ScatterUpdate IR; legacy state-slicing fallback otherwise."""
        if target_pos == self.pos:
            return True
        if self.fixed_kv:
            # Phase 4 ScatterUpdate overwrites [target_pos..] in-place on the next step - ZERO PCIe copies!
            self.pos = target_pos
            return True
        ov = self._ov
        try:
            states = self.req.query_state()
            trimmed_pairs = []
            for st in states:
                t = st.state
                shape = tuple(t.shape)
                if len(shape) == 4 and shape[2] == self.pos:
                    arr = np.ascontiguousarray(np.array(t.data, copy=True)[:, :, :target_pos, :])
                    trimmed_pairs.append((st, ov.Tensor(arr)))
                else:
                    raise RuntimeError(f"Unexpected KV state shape {shape} for pos={self.pos}")
            for st, new_t in trimmed_pairs:
                st.state = new_t
            self.pos = target_pos
            return True
        except Exception as exc:
            if not self._rollback_warned:
                print(
                    f"[gemma4] WARNING: KV state slicing unsupported ({exc}); disabling speculative decode and safely re-prefilling.",
                    flush=True,
                )
                self._rollback_warned = True
            self.pld_enabled = False
            self.eagle3_enabled = False
            self.prefill(full_prefix_ids[:target_pos])
            return False


class FakeEngine:
    """Protocol/smoke-test engine without GPU hardware."""

    def __init__(self, tok, script: str, pld: bool = False, eagle3: bool = False):
        self.vocab = tok.get_vocab_size()
        self.script = tok.encode(script, add_special_tokens=False).ids + [106]
        self.i = 0
        self.pos = 0
        self.pld_enabled = pld
        self.eagle3_enabled = eagle3
        self.eagle3 = FakeEagle3Drafter(self.script) if eagle3 else None
        self.mtp_enabled = False
        self.pld_mtp_enabled = False
        self.pld_mode = "off"
        self.pld_k = 5
        self.pld_ngram = 5
        self.mtp = None
        self.mtp_k = 3
        self.last_hn = None
        self.vision = None

    def _lg_at(self, idx: int) -> np.ndarray:
        lg = np.zeros(self.vocab, dtype=np.float32)
        lg[self.script[min(idx, len(self.script) - 1)]] = 25.0
        return lg

    def prefill(self, ids: list[int], use_prefix_cache: bool = False, vision_spans=None, on_progress=None) -> np.ndarray:
        self.i = 0
        self.pos = len(ids)
        if self.eagle3 is not None:
            self.eagle3.observe_prefill(ids, np.zeros((1, len(ids), 1), dtype=np.float32))
        if on_progress is not None:
            on_progress()
        return self._lg_at(0)

    def step(self, tok: int) -> np.ndarray:
        start_pos = self.pos
        self.i += 1
        self.pos += 1
        if self.eagle3 is not None:
            self.eagle3.observe_committed([tok], np.zeros((1, 1, 1), dtype=np.float32), start_pos)
        return self._lg_at(self.i)

    def verify_mtp(self, cur_tok: int, drafts: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Single-pass M = 1 + K verify returning (vals [M, 64], idx [M, 64], last_hn [M, 2816]).
        Always runs at fixed M = 1 + len(drafts) (zero dynamic shape switches). Caller commits pos & cached_ids.
        """
        batch = [cur_tok] + drafts
        m = len(batch)
        feeds = {
            "input_ids": np.array([batch], dtype=np.int64),
            "position_ids": np.arange(self.pos, self.pos + m, dtype=np.int64)[None, :],
        }
        self.req.infer(feeds)
        vals = self._out_t0.data[0].copy()   # [M, 64] f32
        idx = self._out_t1.data[0].copy()    # [M, 64] i32
        hns = self._out_t2.data[0].copy()    # [M, 2816] f16
        return vals, idx, hns

    def verify_draft(self, cur_tok: int, draft: list[int], pad_to: int = 0) -> np.ndarray:
        out = []
        for j in range(1 + len(draft)):
            out.append(self._lg_at(self.i + 1 + j))
        self.i += 1 + len(draft)
        self.pos += 1 + len(draft)
        return np.stack(out, axis=0)

    def sync_eagle3_committed(self, committed_ids: list[int], start_pos: int) -> None:
        if self.eagle3 is not None:
            self.eagle3.observe_committed(committed_ids, np.zeros((1, len(committed_ids), 1), dtype=np.float32), start_pos)

    def rollback_kv(self, target_pos: int, full_prefix_ids: list[int]) -> bool:
        delta = self.pos - target_pos
        self.i -= delta
        self.pos = target_pos
        return True


class Gemma4Server:
    def __init__(self, args: argparse.Namespace, engine, tok):
        self.args = args
        self.eng = engine
        self.tok = tok
        self.lock = threading.Lock()
        self.rng = np.random.default_rng(args.seed)
        self.think_end_ids = tok.encode(THINK_END_TAG, add_special_tokens=False).ids
        self._think_end_single = self.think_end_ids[0] if len(self.think_end_ids) == 1 else None
        self.channel_start_ids = tok.encode("<|channel>", add_special_tokens=False).ids
        self._channel_start_single = self.channel_start_ids[0] if len(self.channel_start_ids) == 1 else None
        try:
            self.tool_call_end_ids = set(tok.encode(GEMMA_TOOL_CALL_END, add_special_tokens=False).ids)
        except Exception:
            self.tool_call_end_ids = set()
        # Precompute token IDs containing markdown code fences (```) for O(1) code-only PLD gating
        self._code_fence_toggles: dict[int, int] = {}
        try:
            for tid in range(tok.get_vocab_size()):
                piece = tok.id_to_token(tid)
                if piece and "```" in piece:
                    c = piece.count("```")
                    if c & 1:
                        self._code_fence_toggles[tid] = 1
        except Exception:
            pass

    @staticmethod
    def _parse_bool_flag(v, default: bool = True) -> bool:
        if v is None:
            return default
        if isinstance(v, bool):
            return v
        if isinstance(v, (int, float)):
            return v != 0
        s = str(v).strip().lower()
        if s in ("off", "false", "0", "no", "none", ""):
            return False
        if s in ("on", "true", "1", "yes"):
            return True
        return default

    def _resolve_thinking(self, body: dict) -> bool:
        if "think" in body and body["think"] is not None:
            return self._parse_bool_flag(body["think"], default=True)
        if "enable_thinking" in body and body["enable_thinking"] is not None:
            return self._parse_bool_flag(body["enable_thinking"], default=True)
        if "reasoning_effort" in body:
            eff = str(body.get("reasoning_effort") or "").strip().lower()
            if eff in ("none", "off", "0", "false"):
                return False
        return self.args.think == "on"

    def _resolve_think_budget(self, body: dict, enable_thinking: bool, max_tokens: int) -> int:
        if not enable_thinking:
            return 0
        if max_tokens >= 64:
            max_auto_think = max(1, max_tokens - max(32, max_tokens // 3))
        elif max_tokens >= 8:
            max_auto_think = max(1, max_tokens // 2)
        else:
            max_auto_think = 0

        def _cap_to_answer_room(n: int) -> int:
            # Positive caps are clamped to leave ~1/3 of max_tokens (min 32) for the answer.
            return min(n, max_auto_think) if max_auto_think > 0 else n

        if "think_budget" in body and body["think_budget"] is not None:
            raw_tb = body["think_budget"]
            if isinstance(raw_tb, bool):
                raise ValueError("think_budget must be an integer (-1 = unlimited, 0 = auto, >0 = max reasoning tokens)")
            try:
                req_tb = int(raw_tb)
            except (TypeError, ValueError):
                raise ValueError("think_budget must be an integer (-1 = unlimited, 0 = auto, >0 = max reasoning tokens)")
            if req_tb < 0:
                return 0
            if req_tb > 0:
                return _cap_to_answer_room(req_tb)

        eff = str(body.get("reasoning_effort") or "").strip().lower()
        effort_map = {"low": 1024, "medium": 4096, "high": 16384}
        if eff in effort_map:
            mapped = _cap_to_answer_room(effort_map[eff])
            cli_tb = int(self.args.think_budget or 0)
            if cli_tb > 0:
                mapped = _cap_to_answer_room(min(mapped, cli_tb))
            return mapped

        cli_tb = int(self.args.think_budget or 0)
        if cli_tb < 0:
            return 0
        if cli_tb > 0:
            return _cap_to_answer_room(cli_tb)

        return min(16384, max_auto_think) if max_auto_think > 0 else 0

    def _verify_pld_batch(
        self,
        logits_batch: np.ndarray,
        draft: list[int],
        hist_after_cur: list[int],
        params: dict,
    ) -> tuple[list[int], int]:
        """Exact lossless speculative verification for deterministic PLD drafts.
        Returns (accepted_draft_tokens, next_sampled_token).
        """
        temp = float(params.get("temperature", 1.0) if params.get("temperature") is not None else 1.0)
        accepted: list[int] = []
        running_hist = list(hist_after_cur)

        for j, d_tok in enumerate(draft):
            idx, probs = target_distribution(logits_batch[j], running_hist, params)
            if temp <= 0.0:
                chosen = int(idx[0])
                if chosen == d_tok:
                    accepted.append(d_tok)
                    running_hist.append(d_tok)
                else:
                    return accepted, chosen
            else:
                # Exact Leviathan et al. speculative verification for point-mass draft q(x) = 1[x == d_tok]
                pos_arr = np.where(idx == d_tok)[0]
                p_d = float(probs[pos_arr[0]]) if pos_arr.size > 0 else 0.0
                if p_d > 0.0 and float(self.rng.random()) < p_d:
                    accepted.append(d_tok)
                    running_hist.append(d_tok)
                else:
                    # Residual distribution: zero out d_tok and renormalize
                    if pos_arr.size > 0 and idx.size > 1:
                        mask = idx != d_tok
                        r_idx = idx[mask]
                        r_p = probs[mask]
                        r_sum = float(np.sum(r_p))
                        if r_sum > 0.0:
                            return accepted, int(self.rng.choice(r_idx, p=r_p / r_sum))
                    return accepted, int(self.rng.choice(idx, p=probs))

        # All draft tokens accepted -> sample bonus token from logits_batch[len(draft)]
        bonus = sample_token(logits_batch[len(draft)], running_hist, params, self.rng)
        return accepted, bonus

    def _resolve_sample_params(self, body: dict, tools_enabled: bool) -> dict:
        params = dict(body)
        if params.get("temperature") is None and tools_enabled:
            tool_temp = float(getattr(self.args, "tool_temperature", 0.2))
            if tool_temp >= 0.0:
                params["temperature"] = tool_temp
        if params.get("repeat_penalty") is None:
            rp = float(getattr(self.args, "repeat_penalty", 1.0))
            if rp != 1.0:
                params["repeat_penalty"] = rp
        return params

    def generate_chat(self, body: dict, emit_delta=None, emit_tool_call=None, on_keepalive=None) -> dict:
        """Run chat completion generation.

        emit_delta(field, text) is called for SSE streaming where field is 'reasoning_content' or 'content'.
        emit_tool_call(call) is called for SSE tool-call deltas (OpenAI `delta.tool_calls` entry).
        Returns complete OpenAI chat completion response dict + timings.
        """
        messages = body.get("messages") or []
        req_tools = body.get("tools") or []
        tools_enabled = bool(req_tools)
        sample_params = self._resolve_sample_params(body, tools_enabled)
        enable_thinking = self._resolve_thinking(body)
        prompt_ids, vision_spans, vision_stats = build_gemma4_multimodal_inputs(
            messages, self.tok, enable_thinking, getattr(self.eng, "vision", None), body
        )

        req_max = body.get("max_tokens")
        if req_max is None:
            req_max = body.get("max_completion_tokens", 2048)
        req_max = int(req_max)
        room = self.args.ctx - len(prompt_ids)
        if room < 1:
            raise ValueError(f"Prompt has {len(prompt_ids)} tokens, exceeding server context {self.args.ctx}")
        max_tokens = max(1, min(req_max, room))

        stops = body.get("stop") or []
        if isinstance(stops, str):
            stops = [stops]
        stops = [s for s in stops if s]
        think_budget = self._resolve_think_budget(body, enable_thinking, max_tokens)

        # Streaming channel parser state
        stream_state = {
            "in_think": enable_thinking,
            "think_closed": not enable_thinking,
            "sent_r": 0,
            "sent_c": 0,
        }
        tool_filter = Gemma4ToolStreamFilter(enabled=tools_enabled)
        stream_tool_calls: list[dict] = []

        def handle_filter_events(events) -> None:
            for kind, payload in events:
                if kind == "content":
                    if payload:
                        emit_delta("content", payload)
                elif kind == "tool_call":
                    call = {
                        "id": "call_" + uuid.uuid4().hex[:24],
                        "type": "function",
                        "function": {
                            "name": payload["name"],
                            "arguments": payload["arguments"],
                        },
                    }
                    idx = len(stream_tool_calls)
                    stream_tool_calls.append(call)
                    if emit_tool_call is not None:
                        emit_tool_call({"index": idx, **call})

        def emit_visible_delta(delta_text: str) -> None:
            if not delta_text:
                return
            if tools_enabled:
                handle_filter_events(tool_filter.feed(delta_text))
            else:
                emit_delta("content", delta_text)

        def flush_stream(cur_text: str):
            if emit_delta is None:
                return
            if cur_text.endswith("\ufffd"):
                return
            closed, r_txt, c_txt = split_gemma4_channels(cur_text)
            if closed:
                if enable_thinking and len(r_txt) > stream_state["sent_r"]:
                    emit_delta("reasoning_content", r_txt[stream_state["sent_r"]:])
                    stream_state["sent_r"] = len(r_txt)
                if not enable_thinking and not stream_state.get("saw_closed_channel"):
                    stream_state["saw_closed_channel"] = True
                    stream_state["sent_c"] = 0
                stream_state["think_closed"] = True
                if len(c_txt) > stream_state["sent_c"]:
                    emit_visible_delta(c_txt[stream_state["sent_c"]:])
                    stream_state["sent_c"] = len(c_txt)
            elif enable_thinking:
                # Hold back potential prefix of "<|channel>thought\n" or "<channel|>"
                if len(cur_text) < len(THINK_START_TAG) and THINK_START_TAG.startswith(cur_text):
                    return
                safe_end = max(0, len(c_txt) - len(THINK_END_TAG))
                if safe_end > stream_state["sent_r"]:
                    emit_delta("reasoning_content", c_txt[stream_state["sent_r"]:safe_end])
                    stream_state["sent_r"] = safe_end
            else:
                if len(cur_text) <= 128 and (
                    cur_text.startswith("<|channel>")
                    or (len(cur_text) < len("<|channel>") and "<|channel>".startswith(cur_text))
                ):
                    return
                if len(c_txt) > stream_state["sent_c"]:
                    emit_visible_delta(c_txt[stream_state["sent_c"]:])
                    stream_state["sent_c"] = len(c_txt)

        pld_hits = 0
        pld_drafted = 0
        pld_accepted = 0
        pld_streak = False
        e3_drafted = 0
        e3_accepted = 0
        mtp_hits = 0
        mtp_drafted = 0
        mtp_accepted = 0
        backbone_steps = 0
        backbone_ms = 0.0
        e3_prop_ms = 0.0
        e3_sync_ms = 0.0
        mtp_prop_ms = 0.0
        pld_lookup_ms = 0.0

        if self.args.log:
            print(
                f"[gemma4] start: prompt={len(prompt_ids)} max_tokens={max_tokens} "
                f"tools={len(req_tools)} temp={sample_params.get('temperature', 1.0)} think={enable_thinking}",
                flush=True,
            )

        if on_keepalive is not None:
            while not self.lock.acquire(timeout=5.0):
                on_keepalive(force=True)
        else:
            self.lock.acquire()
        try:
            if on_keepalive is not None:
                on_keepalive(force=True)
            t0 = time.perf_counter()
            lg = self.eng.prefill(prompt_ids, vision_spans=vision_spans, on_progress=on_keepalive)
            t1 = time.perf_counter()
            if self.args.log:
                print(
                    f"[gemma4] prefill: prompt={len(prompt_ids)} ({(t1 - t0) * 1e3:.0f}ms, "
                    f"{len(prompt_ids) / max(t1 - t0, 1e-6):.1f} tok/s)",
                    flush=True,
                )

            hist = list(prompt_ids)
            gen: list[int] = []
            finish_reason = "length"
            text = ""
            forced_close_done = False
            think_closed_seen = not enable_thinking
            spurious_channel_open = False
            spurious_channel_closed = False
            think_end_gen_idx: int | None = None
            in_code_block = False
            need_per_tok_decode = (emit_delta is not None) or bool(stops)
            te_single = self._think_end_single
            te_seq = self.think_end_ids
            te_len = len(te_seq)
            cs_single = self._channel_start_single
            cs_seq = self.channel_start_ids
            cs_len = len(cs_seq)
            comp_pld_streak = False
            fence_toggles = self._code_fence_toggles
            pld_code_only = not bool(getattr(self.args, "pld_all", False))
            last_loop_check = 0
            loop_broken: tuple[int, int] | None = None

            def _mark_think_closed(tok_id: int) -> None:
                nonlocal think_closed_seen, in_code_block, think_end_gen_idx
                nonlocal spurious_channel_open, spurious_channel_closed
                if not think_closed_seen:
                    if te_single is not None:
                        if tok_id == te_single:
                            think_closed_seen = True
                            think_end_gen_idx = len(gen)
                            in_code_block = False
                    elif te_len > 0 and len(gen) >= te_len and gen[-te_len:] == te_seq:
                        think_closed_seen = True
                        think_end_gen_idx = len(gen)
                        in_code_block = False
                elif not enable_thinking and not spurious_channel_closed:
                    if not spurious_channel_open:
                        if len(gen) <= 4 and (
                            (cs_single is not None and tok_id == cs_single)
                            or (cs_len > 0 and len(gen) >= cs_len and gen[-cs_len:] == cs_seq)
                        ):
                            spurious_channel_open = True
                    else:
                        if (te_single is not None and tok_id == te_single) or (
                            te_len > 0 and len(gen) >= te_len and gen[-te_len:] == te_seq
                        ):
                            spurious_channel_open = False
                            spurious_channel_closed = True
                if think_closed_seen and tok_id in fence_toggles:
                    in_code_block = not in_code_block

            def _check_loop() -> bool:
                nonlocal last_loop_check, loop_broken, finish_reason, text
                if len(gen) >= 192 and (len(gen) - last_loop_check) >= 16:
                    last_loop_check = len(gen)
                    hit = _detect_repetition_loop(gen)
                    if hit is not None:
                        loop_broken = hit
                        finish_reason = "stop"
                        if need_per_tok_decode:
                            text = self.tok.decode(gen, skip_special_tokens=False)
                            flush_stream(text)
                        return True
                return False

            tool_stop_ids = self.tool_call_end_ids if tools_enabled else set()
            cur_tok = sample_token(lg, hist, sample_params, self.rng)
            while len(gen) < max_tokens:
                if on_keepalive is not None:
                    on_keepalive()
                if cur_tok in tool_stop_ids:
                    gen.append(cur_tok)
                    hist.append(cur_tok)
                    _mark_think_closed(cur_tok)
                    finish_reason = "stop"
                    if need_per_tok_decode:
                        text = self.tok.decode(gen, skip_special_tokens=False)
                        flush_stream(text)
                    break
                if cur_tok in EOS_IDS:
                    finish_reason = "stop"
                    break

                # Force-close unexpected <|channel> emitted under --think off after 16 tokens
                if (
                    not enable_thinking
                    and spurious_channel_open
                    and not spurious_channel_closed
                    and len(gen) >= 16
                ):
                    spurious_channel_open = False
                    spurious_channel_closed = True
                    for tid in self.think_end_ids:
                        if len(gen) >= max_tokens:
                            break
                        gen.append(tid)
                        hist.append(tid)
                        lg = self.eng.step(tid)
                    if self.args.log:
                        print(
                            f"[gemma4] WARNING: force-closed unexpected <|channel> under think=off at {len(gen)} tok",
                            flush=True,
                        )
                    if need_per_tok_decode:
                        text = self.tok.decode(gen, skip_special_tokens=False)
                        flush_stream(text)
                    if len(gen) >= max_tokens:
                        break
                    cur_tok = sample_token(lg, hist, sample_params, self.rng)
                    continue

                # Optional think-budget enforcement (O(1) check via token ID tracking!)
                if (
                    think_budget > 0
                    and enable_thinking
                    and not forced_close_done
                    and not think_closed_seen
                    and len(gen) >= think_budget
                ):
                    forced_close_done = True
                    think_closed_seen = True
                    for tid in self.think_end_ids:
                        if len(gen) >= max_tokens:
                            break
                        gen.append(tid)
                        hist.append(tid)
                        lg = self.eng.step(tid)
                    think_end_gen_idx = len(gen)
                    if need_per_tok_decode:
                        text = self.tok.decode(gen, skip_special_tokens=False)
                        flush_stream(text)
                    if len(gen) >= max_tokens:
                        break
                    cur_tok = sample_token(lg, hist, sample_params, self.rng)
                    continue

                gen.append(cur_tok)
                hist.append(cur_tok)
                _mark_think_closed(cur_tok)

                if len(gen) >= max_tokens:
                    if need_per_tok_decode:
                        text = self.tok.decode(gen, skip_special_tokens=False)
                        flush_stream(text)
                    break

                # Decode per token ONLY when streaming or checking custom stop strings (O(1) non-streaming!)
                if need_per_tok_decode:
                    text = self.tok.decode(gen, skip_special_tokens=False)
                    if stops:
                        hits = [(text.find(s), s) for s in stops if s in text]
                        if hits:
                            cut, _ = min(hits)
                            text = text[:cut]
                            finish_reason = "stop"
                            flush_stream(text)
                            break
                    flush_stream(text)

                if _check_loop():
                    break

                # Think-budget strictness: don't let a speculative batch cross the budget.
                # MTP uses fixed verify shapes, so skip it when fewer than K think tokens remain;
                # PLD/EAGLE-3 drafts below are capped to the remaining room.
                think_room: int | None = None
                if think_budget > 0 and enable_thinking and not think_closed_seen:
                    think_room = think_budget - len(gen)

                # Hybrid PLD-first -> Official Gemma 4 MTP-fallback speculative cascade (0 extra VRAM, 100% lossless!)
                # Gate: PLD enabled when temp <= 0.2 (greedy/near-greedy); higher temp stays strictly on OfficialMtpDrafterOV.
                if (
                    self.eng.mtp_enabled
                    and self.eng.mtp is not None
                    and self.eng.last_hn is not None
                    and not spurious_channel_open
                    and cur_tok not in MEDIA_PLACEHOLDER_IDS
                    and self.eng.pos + 1 + max(self.eng.mtp_k, self.eng.pld_k if self.eng.pld_mtp_enabled else 0) <= self.args.ctx
                    and (max_tokens - len(gen)) >= 2
                    and (think_room is None or think_room >= max(self.eng.mtp_k, self.eng.pld_k if self.eng.pld_mtp_enabled else 0))
                ):
                    req_temp = float(sample_params.get("temperature", 1.0) if sample_params.get("temperature") is not None else 1.0)
                    use_pld_now = bool(self.eng.pld_mtp_enabled and req_temp <= 0.2)
                    drafts: list[int] = []
                    draft_dists: list[tuple[np.ndarray, np.ndarray]] = []
                    used_pld = False

                    if use_pld_now:
                        # Probe at K=mtp_k (constant-M, zero shape switch!) on cold hit; shift to full K=pld_k (5) once streak confirms!
                        k_pld_cur = self.eng.pld_k if pld_streak else min(self.eng.pld_k, self.eng.mtp_k)
                        tl0 = time.perf_counter()
                        cand_pld = pld_find_draft(hist, k_pld_cur, self.eng.pld_ngram, min_ngram=self.eng.pld_min_ngram)
                        pld_lookup_ms += (time.perf_counter() - tl0) * 1e3
                        if len(cand_pld) == k_pld_cur:
                            # Exact full-width PLD hit -> skip MTP GPU pass completely!
                            drafts = cand_pld
                            draft_dists = [(np.array([dt], dtype=np.int64), np.array([1.0], dtype=np.float32)) for dt in drafts]
                            used_pld = True
                            pld_hits += 1
                            pld_drafted += len(drafts)

                    if not used_pld:
                        pld_streak = False
                        k_mtp = self.eng.mtp_k
                        tp0 = time.perf_counter()
                        drafts, draft_dists = self.eng.mtp.propose(
                            cur_tok, self.eng.last_hn, self.eng.pos, k_mtp, hist, sample_params, self.rng
                        )
                        mtp_prop_ms += (time.perf_counter() - tp0) * 1e3
                        if drafts:
                            mtp_hits += 1
                            mtp_drafted += len(drafts)

                    if drafts:
                        tb0 = time.perf_counter()
                        t_vals, t_idx, t_hns = self.eng.verify_mtp(cur_tok, drafts)
                        backbone_ms += (time.perf_counter() - tb0) * 1e3
                        backbone_steps += 1

                        acc_toks, next_tok = verify_mtp_top64(t_vals, t_idx, drafts, draft_dists, hist, sample_params, self.rng)
                        n_acc = len(acc_toks)
                        if used_pld:
                            pld_accepted += n_acc
                            pld_streak = (n_acc >= 2)
                        else:
                            mtp_accepted += n_acc

                        # Commit pos & cached_ids (exact 0.000 ms KV rollback via pos integer!)
                        self.eng.last_hn = t_hns[n_acc].copy()
                        self.eng.pos += 1 + n_acc
                        self.eng._cached_ids.append(cur_tok)

                        hit_stop_or_eos = False
                        for t_acc in acc_toks:
                            if t_acc in EOS_IDS:
                                finish_reason = "stop"
                                hit_stop_or_eos = True
                                break
                            gen.append(t_acc)
                            hist.append(t_acc)
                            self.eng._cached_ids.append(t_acc)
                            _mark_think_closed(t_acc)
                            if t_acc in tool_stop_ids:
                                finish_reason = "stop"
                                hit_stop_or_eos = True
                                break
                            if len(gen) >= max_tokens:
                                hit_stop_or_eos = True
                                break

                        if need_per_tok_decode:
                            text = self.tok.decode(gen, skip_special_tokens=False)
                            if stops:
                                hits = [(text.find(s), s) for s in stops if s in text]
                                if hits:
                                    cut, _ = min(hits)
                                    text = text[:cut]
                                    finish_reason = "stop"
                                    flush_stream(text)
                                    break
                            flush_stream(text)
                        if hit_stop_or_eos or len(gen) >= max_tokens or _check_loop():
                            break
                        cur_tok = next_tok
                        continue
                    pld_streak = False

                # Hybrid speculative drafting: free PLD n-gram first -> EAGLE-3 multi-step fallback!
                rem_budget = min(max_tokens - len(gen), self.args.ctx - self.eng.pos - 1)
                if think_room is not None:
                    rem_budget = min(rem_budget, max(0, think_room))
                draft: list[int] = []
                draft_src = ""
                if rem_budget >= 2 and not stops and not spurious_channel_open:
                    if self.eng.pld_enabled and ((not pld_code_only) or (think_closed_seen and in_code_block)):
                        draft = pld_find_draft(
                            hist,
                            min(self.args.pld_k, rem_budget),
                            self.args.pld_ngram,
                            min_ngram=3 if pld_code_only else 2,
                        )
                        if draft:
                            draft_src = "pld"
                    if not draft and self.eng.eagle3_enabled and self.eng.eagle3 is not None:
                        tp0 = time.perf_counter()
                        draft = self.eng.eagle3.propose(cur_tok, self.eng.pos, min(self.args.eagle3_k, rem_budget))
                        e3_prop_ms += (time.perf_counter() - tp0) * 1e3
                        if draft:
                            draft_src = "eagle3"

                if draft:
                    if draft_src == "pld":
                        pld_drafted += len(draft)
                    else:
                        e3_drafted += len(draft)
                    pos_before = self.eng.pos
                    tb0 = time.perf_counter()
                    pad_m = (1 + self.args.pld_k) if draft_src == "pld" else (1 + self.args.eagle3_k)
                    logits_batch = self.eng.verify_draft(cur_tok, draft, pad_to=pad_m)
                    backbone_ms += (time.perf_counter() - tb0) * 1e3
                    backbone_steps += 1
                    acc_toks, next_tok = self._verify_pld_batch(logits_batch, draft, hist, sample_params)
                    if draft_src == "pld":
                        pld_accepted += len(acc_toks)
                    else:
                        e3_accepted += len(acc_toks)

                    hit_tool_end = False
                    for t_acc in acc_toks:
                        gen.append(t_acc)
                        hist.append(t_acc)
                        _mark_think_closed(t_acc)
                        if t_acc in tool_stop_ids:
                            finish_reason = "stop"
                            hit_tool_end = True
                            break
                    if len(acc_toks) < len(draft):
                        target_pos = pos_before + 1 + len(acc_toks)
                        self.eng.rollback_kv(target_pos, hist)
                    ts0 = time.perf_counter()
                    self.eng.sync_eagle3_committed([cur_tok] + acc_toks, pos_before)
                    e3_sync_ms += (time.perf_counter() - ts0) * 1e3

                    if need_per_tok_decode:
                        text = self.tok.decode(gen, skip_special_tokens=False)
                        flush_stream(text)
                    if hit_tool_end or len(gen) >= max_tokens or _check_loop():
                        break
                    cur_tok = next_tok
                else:
                    lg = self.eng.step(cur_tok)
                    backbone_steps += 1
                    cur_tok = sample_token(lg, hist, sample_params, self.rng)

            if not need_per_tok_decode:
                text = self.tok.decode(gen, skip_special_tokens=False)

            t2 = time.perf_counter()
        finally:
            self.lock.release()

        closed, reasoning, content = split_gemma4_channels(text)
        # Flush any trailing unemitted characters in streaming mode
        if emit_delta is not None:
            if closed:
                if enable_thinking and len(reasoning) > stream_state["sent_r"]:
                    emit_delta("reasoning_content", reasoning[stream_state["sent_r"]:])
                if len(content) > stream_state["sent_c"]:
                    emit_visible_delta(content[stream_state["sent_c"]:])
                    stream_state["sent_c"] = len(content)
            elif enable_thinking:
                if len(content) > stream_state["sent_r"]:
                    emit_delta("reasoning_content", content[stream_state["sent_r"]:])
                    stream_state["sent_r"] = len(content)
            else:
                if len(content) > stream_state["sent_c"]:
                    emit_visible_delta(content[stream_state["sent_c"]:])
                    stream_state["sent_c"] = len(content)
            if tools_enabled:
                handle_filter_events(tool_filter.finish())

        visible_content = content
        parsed_calls: list[dict] = []
        if emit_delta is None and tools_enabled:
            visible_content, parsed_calls = extract_gemma4_tool_calls(content, enabled=True)
        wire_tool_calls = [
            {
                "id": "call_" + uuid.uuid4().hex[:24],
                "type": "function",
                "function": {"name": c["name"], "arguments": c["arguments"]},
            }
            for c in parsed_calls
        ]
        if emit_delta is not None and stream_tool_calls and finish_reason == "stop":
            finish_reason = "tool_calls"
        if wire_tool_calls and finish_reason == "stop":
            finish_reason = "tool_calls"

        prefill_ms = (t1 - t0) * 1e3
        decode_ms = max((t2 - t1) * 1e3, 1e-3)
        n_gen = len(gen)
        n_think = (think_end_gen_idx if think_end_gen_idx is not None else n_gen) if enable_thinking else 0
        tok_per_s = n_gen / (decode_ms / 1e3) if n_gen > 0 else 0.0

        if closed and enable_thinking:
            msg_obj: dict = {"role": "assistant", "content": visible_content, "reasoning_content": reasoning}
        elif closed:
            msg_obj = {"role": "assistant", "content": visible_content}
        elif enable_thinking:
            msg_obj = {"role": "assistant", "content": "", "reasoning_content": content}
        else:
            msg_obj = {"role": "assistant", "content": visible_content}
        if wire_tool_calls:
            msg_obj["content"] = visible_content
            msg_obj["tool_calls"] = wire_tool_calls

        timings = {
            "prompt_n": len(prompt_ids),
            "prompt_ms": round(prefill_ms, 1),
            "prompt_per_second": round(len(prompt_ids) / max(prefill_ms / 1e3, 1e-6), 1),
            "predicted_n": n_gen,
            "predicted_ms": round(decode_ms, 1),
            "predicted_per_second": round(tok_per_s, 2),
        }
        if pld_drafted > 0:
            timings["pld_hits"] = pld_hits
            timings["pld_drafted"] = pld_drafted
            timings["pld_accepted"] = pld_accepted
            timings["pld_accept_rate"] = round(pld_accepted / pld_drafted, 3)
        if pld_lookup_ms > 0.0:
            timings["pld_lookup_ms"] = round(pld_lookup_ms, 2)
        if e3_drafted > 0:
            timings["eagle3_drafted"] = e3_drafted
            timings["eagle3_accepted"] = e3_accepted
            timings["eagle3_accept_rate"] = round(e3_accepted / e3_drafted, 3)
        if mtp_drafted > 0:
            timings["mtp_k"] = self.eng.mtp_k
            timings["mtp_hits"] = mtp_hits
            timings["mtp_drafted"] = mtp_drafted
            timings["mtp_accepted"] = mtp_accepted
            timings["mtp_accept_rate"] = round(mtp_accepted / mtp_drafted, 3)
            timings["mtp_propose_ms"] = round(mtp_prop_ms, 1)
        if vision_stats:
            timings.update(vision_stats)
            timings["ttft_ms"] = round(float(vision_stats.get("vision_ms", 0.0)) + prefill_ms, 1)
        if backbone_steps > 0:
            timings["backbone_steps"] = backbone_steps
            timings["mean_tok_per_step"] = round(n_gen / backbone_steps, 2)
            timings["backbone_ms"] = round(backbone_ms, 1)
            timings["eagle3_propose_ms"] = round(e3_prop_ms, 1)
            timings["eagle3_sync_ms"] = round(e3_sync_ms, 1)

        if self.args.log:
            if loop_broken is not None:
                print(
                    f"[gemma4] WARNING: broke repetition loop (period={loop_broken[0]}, "
                    f"span={loop_broken[1]} tok, gen={n_gen}, in_tool_call={tool_filter.in_call})",
                    flush=True,
                )
            if tool_filter.malformed_calls:
                print(
                    f"[gemma4] WARNING: {tool_filter.malformed_calls} malformed/unclosed <|tool_call> block(s) "
                    f"emitted as plain text (fin={finish_reason})",
                    flush=True,
                )
            pld_str = f" pld={pld_hits}h/{pld_accepted}/{pld_drafted}({100.0*pld_accepted/pld_drafted:.0f}%)" if pld_drafted else ""
            e3_str = f" eagle3={e3_accepted}/{e3_drafted}" if e3_drafted else ""
            mtp_str = f" mtp={mtp_hits}h/{mtp_accepted}/{mtp_drafted}({100.0*mtp_accepted/mtp_drafted:.0f}%)" if mtp_drafted else ""
            vis_str = (
                f" vis={vision_stats['vision_images']}img/{vision_stats['vision_video_frames']}frm/"
                f"{vision_stats['vision_tokens']}tok({vision_stats['vision_ms']:.0f}ms)"
                if vision_stats else ""
            )
            if enable_thinking:
                if think_budget > 0:
                    think_over = "+" if n_think > think_budget else ""
                    think_str = f" think={n_think}/{think_budget}{think_over}"
                else:
                    think_str = f" think={n_think}/unlimited"
            else:
                think_str = ""
            print(
                f"[gemma4] prompt={len(prompt_ids)} ({prefill_ms:.0f}ms) gen={n_gen} "
                f"({tok_per_s:.2f} tok/s) fin={finish_reason} think_closed={closed}{think_str}{vis_str}{pld_str}{e3_str}{mtp_str}",
                flush=True,
            )

        usage_obj: dict = {
            "prompt_tokens": len(prompt_ids),
            "completion_tokens": n_gen,
            "total_tokens": len(prompt_ids) + n_gen,
        }
        if enable_thinking:
            usage_obj["completion_tokens_details"] = {"reasoning_tokens": n_think}

        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:16]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": self.args.model_id,
            "choices": [
                {
                    "index": 0,
                    "message": msg_obj,
                    "finish_reason": finish_reason,
                }
            ],
            "usage": usage_obj,
            "timings": timings,
        }

    def generate_completion(self, body: dict, emit_piece=None) -> dict:
        """Raw prompt completion compatible with llama-server /completion (used by MustacheOS LlamaCppALU)."""
        prompt = str(body.get("prompt") or "")
        think_on = (self.args.think == "on")
        hide_thought = bool(getattr(self.args, "hide_thought", False)) or (not think_on)

        if think_on:
            # Ensure <|think|> sits at the very top of the first system turn (required by Gemma 4 26B)
            if "<|think|>" not in prompt:
                if "<|turn>system\n" in prompt:
                    prompt = prompt.replace("<|turn>system\n", "<|turn>system\n<|think|>\n", 1)
                else:
                    prompt = "<|turn>system\n<|think|>\n<turn|>\n" + prompt
            # Strip MustacheOS's trailing empty thought marker so Gemma 4 opens <|channel>thought natively
            if prompt.endswith("<|channel>thought\n<channel|>"):
                prompt = prompt[: -len("<|channel>thought\n<channel|>")]
        else:
            if prompt.endswith("<|turn>model\n"):
                prompt = prompt + "<|channel>thought\n<channel|>"
            elif prompt.endswith("<|channel>thought\n"):
                prompt = prompt + "<channel|>"

        prompt_ids = self.tok.encode(prompt, add_special_tokens=False).ids
        # Always prepend Gemma 4 <bos> (id=2) if caller omitted it (matches llama-server)
        if not prompt_ids or prompt_ids[0] != 2:
            prompt_ids = [2] + prompt_ids

        req_max = int(body.get("n_predict", body.get("max_tokens", 512)) or 512)
        think_budget = int(self.args.think_budget or 0)
        if think_budget < 0:
            think_budget = 0
        elif think_on and think_budget == 0:
            think_budget = 2048
        room = self.args.ctx - len(prompt_ids)
        if room < 1:
            raise ValueError(f"Prompt has {len(prompt_ids)} tokens, exceeding server context {self.args.ctx}")
        max_ans_tokens = max(1, min(req_max, room))
        max_total_tokens = max(1, min((think_budget + max_ans_tokens) if (think_on and think_budget > 0) else max_ans_tokens, room))

        stops = body.get("stop") or []
        if isinstance(stops, str):
            stops = [stops]
        stops = [s for s in stops if s]
        max_stop_len = max((len(s) for s in stops), default=0)
        hold_tail = max(max_stop_len, len(THINK_START_TAG) if hide_thought else 0)
        use_cache = bool(body.get("cache_prompt", True))

        def _extract_visible(raw_txt: str) -> tuple[bool, str]:
            """When hide_thought is True, suppress <|channel>thought...<channel|> and emit only the final answer."""
            if not hide_thought:
                return True, raw_txt
            if THINK_END_TAG in raw_txt:
                _, after = raw_txt.split(THINK_END_TAG, 1)
                return True, after.lstrip("\n")
            if raw_txt.startswith("<|channel>") or THINK_START_TAG.startswith(raw_txt):
                return False, ""
            return True, raw_txt

        with self.lock:
            t0 = time.perf_counter()
            if hasattr(self.eng, "prefill"):
                try:
                    lg = self.eng.prefill(prompt_ids, use_prefix_cache=use_cache)
                except TypeError:
                    lg = self.eng.prefill(prompt_ids)
            t1 = time.perf_counter()

            hist = list(prompt_ids)
            gen: list[int] = []
            sent = 0
            text = ""
            visible = ""
            stopped_eos = False
            stopped_word = False
            think_closed = not think_on
            forced_close = False
            think_tok_cnt = 0
            ans_tok_cnt = 0
            te_single = self._think_end_single
            te_seq = self.think_end_ids
            te_len = len(te_seq)
            comp_pld_streak = False

            cur_tok = sample_token(lg, hist, body, self.rng)
            while len(gen) < max_total_tokens:
                if cur_tok in EOS_IDS:
                    stopped_eos = True
                    break

                # Enforce think budget so thinking never starves the visible answer
                if think_on and think_budget > 0 and not think_closed and not forced_close and think_tok_cnt >= think_budget:
                    forced_close = True
                    think_closed = True
                    for tid in te_seq:
                        if len(gen) >= max_total_tokens:
                            break
                        gen.append(tid)
                        hist.append(tid)
                        lg = self.eng.step(tid)
                    if len(gen) >= max_total_tokens:
                        break
                    cur_tok = sample_token(lg, hist, body, self.rng)
                    continue

                gen.append(cur_tok)
                hist.append(cur_tok)
                if not think_closed:
                    think_tok_cnt += 1
                    if te_single is not None:
                        if cur_tok == te_single:
                            think_closed = True
                    elif te_len > 0 and len(gen) >= te_len and gen[-te_len:] == te_seq:
                        think_closed = True
                else:
                    ans_tok_cnt += 1

                if emit_piece is not None or stops or hide_thought:
                    # Only decode every token once answer starts (or if not hiding thoughts)
                    if think_closed or not hide_thought:
                        text = self.tok.decode(gen, skip_special_tokens=False)
                        ready, visible = _extract_visible(text)
                        if stops and ready:
                            hits = [(visible.find(s), s) for s in stops if s in visible]
                            if hits:
                                cut, _ = min(hits)
                                visible = visible[:cut]
                                stopped_word = True
                                if emit_piece is not None and len(visible) > sent:
                                    emit_piece(visible[sent:])
                                    sent = len(visible)
                                break
                        if emit_piece is not None and ready and not visible.endswith("\ufffd"):
                            safe_end = max(sent, len(visible) - hold_tail)
                            if safe_end > sent:
                                emit_piece(visible[sent:safe_end])
                                sent = safe_end

                if think_closed and ans_tok_cnt >= max_ans_tokens:
                    break
                if len(gen) >= max_total_tokens:
                    break

                # Think-budget strictness: skip MTP when fewer than K think tokens remain.
                think_room = None
                if think_on and think_budget > 0 and not think_closed:
                    think_room = think_budget - think_tok_cnt

                # Hybrid PLD-first -> Official Gemma 4 MTP-fallback for /completion (MustacheOS + Drag Race!)
                if (
                    self.eng.mtp_enabled
                    and self.eng.mtp is not None
                    and self.eng.last_hn is not None
                    and cur_tok not in MEDIA_PLACEHOLDER_IDS
                    and self.eng.pos + 1 + max(self.eng.mtp_k, self.eng.pld_k if self.eng.pld_mtp_enabled else 0) <= self.args.ctx
                    and (max_total_tokens - len(gen)) >= 2
                    and (think_room is None or think_room >= max(self.eng.mtp_k, self.eng.pld_k if self.eng.pld_mtp_enabled else 0))
                ):
                    req_temp = float(body.get("temperature", 1.0) if body.get("temperature") is not None else 1.0)
                    drafts: list[int] = []
                    draft_dists: list[tuple[np.ndarray, np.ndarray]] = []
                    used_pld = False
                    if self.eng.pld_mtp_enabled and req_temp <= 0.2:
                        k_pld_cur = self.eng.pld_k if comp_pld_streak else min(self.eng.pld_k, self.eng.mtp_k)
                        cand_pld = pld_find_draft(hist, k_pld_cur, self.eng.pld_ngram, min_ngram=self.eng.pld_min_ngram)
                        if len(cand_pld) == k_pld_cur:
                            drafts = cand_pld
                            draft_dists = [(np.array([dt], dtype=np.int64), np.array([1.0], dtype=np.float32)) for dt in drafts]
                            used_pld = True
                    if not used_pld:
                        comp_pld_streak = False
                        drafts, draft_dists = self.eng.mtp.propose(
                            cur_tok, self.eng.last_hn, self.eng.pos, self.eng.mtp_k, hist, body, self.rng
                        )
                    if drafts:
                        t_vals, t_idx, t_hns = self.eng.verify_mtp(cur_tok, drafts)
                        acc_toks, next_tok = verify_mtp_top64(t_vals, t_idx, drafts, draft_dists, hist, body, self.rng)
                        if used_pld:
                            comp_pld_streak = (len(acc_toks) >= 2)
                        n_acc = len(acc_toks)
                        self.eng.last_hn = t_hns[n_acc].copy()
                        self.eng.pos += 1 + n_acc
                        self.eng._cached_ids.append(cur_tok)

                        hit_end = False
                        for t_acc in acc_toks:
                            if t_acc in EOS_IDS:
                                stopped_eos = True
                                hit_end = True
                                break
                            gen.append(t_acc)
                            hist.append(t_acc)
                            self.eng._cached_ids.append(t_acc)
                            if not think_closed:
                                think_tok_cnt += 1
                                if te_single is not None:
                                    if t_acc == te_single:
                                        think_closed = True
                                elif te_len > 0 and len(gen) >= te_len and gen[-te_len:] == te_seq:
                                    think_closed = True
                            else:
                                ans_tok_cnt += 1
                            if (think_closed and ans_tok_cnt >= max_ans_tokens) or len(gen) >= max_total_tokens:
                                hit_end = True
                                break

                        if emit_piece is not None or stops or hide_thought:
                            if think_closed or not hide_thought:
                                text = self.tok.decode(gen, skip_special_tokens=False)
                                ready, visible = _extract_visible(text)
                                if stops and ready:
                                    hits = [(visible.find(s), s) for s in stops if s in visible]
                                    if hits:
                                        cut, _ = min(hits)
                                        visible = visible[:cut]
                                        stopped_word = True
                                        if emit_piece is not None and len(visible) > sent:
                                            emit_piece(visible[sent:])
                                            sent = len(visible)
                                        break
                                if emit_piece is not None and ready and not visible.endswith("\ufffd"):
                                    safe_end = max(sent, len(visible) - hold_tail)
                                    if safe_end > sent:
                                        emit_piece(visible[sent:safe_end])
                                        sent = safe_end
                        if hit_end:
                            break
                        cur_tok = next_tok
                        continue
                    comp_pld_streak = False

                lg = self.eng.step(cur_tok)
                cur_tok = sample_token(lg, hist, body, self.rng)

            text = self.tok.decode(gen, skip_special_tokens=False)
            ready, visible = _extract_visible(text)
            if stops and ready:
                hits = [(visible.find(s), s) for s in stops if s in visible]
                if hits:
                    cut, _ = min(hits)
                    visible = visible[:cut]
                    stopped_word = True
            if emit_piece is not None and ready and len(visible) > sent:
                emit_piece(visible[sent:])
            t2 = time.perf_counter()

        prefill_ms = (t1 - t0) * 1e3
        decode_ms = max((t2 - t1) * 1e3, 1e-3)
        n_gen = len(gen)
        tok_per_s = n_gen / (decode_ms / 1e3) if n_gen > 0 else 0.0
        stop_type = "word" if stopped_word else ("eos" if stopped_eos else "limit")
        if self.args.log:
            print(
                f"[gemma4 /completion] prompt={len(prompt_ids)} ({prefill_ms:.0f}ms) "
                f"think={think_tok_cnt} ans={ans_tok_cnt} total={n_gen} ({tok_per_s:.2f} tok/s) stop={stop_type}",
                flush=True,
            )
        return {
            "content": visible,
            "stop": True,
            "stopped_eos": stopped_eos,
            "stopped_word": stopped_word,
            "stop_type": stop_type,
            "tokens_predicted": n_gen,
            "timings": {
                "prompt_n": len(prompt_ids),
                "prompt_ms": round(prefill_ms, 1),
                "prompt_per_second": round(len(prompt_ids) / max(prefill_ms / 1e3, 1e-6), 1),
                "predicted_n": n_gen,
                "predicted_ms": round(decode_ms, 1),
                "predicted_per_second": round(tok_per_s, 2),
            },
        }


def make_handler(srv: Gemma4Server):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def _send_json(self, obj: dict, code: int = 200):
            payload = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(payload)

        def do_OPTIONS(self):
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self):
            path = self.path.split("?", 1)[0].rstrip("/")
            has_vision = getattr(srv.eng, "vision", None) is not None
            ctx_len = int(srv.args.ctx)
            max_out_len = min(ctx_len, 16384)
            model_type = "vlm" if has_vision else "llm"
            if path == "/health":
                return self._send_json(
                    {
                        "status": "ok",
                        "model": srv.args.model_id,
                        "device": srv.args.device,
                        "context_length": ctx_len,
                        "vision": has_vision,
                    }
                )
            if path == "/v1/models":
                return self._send_json(
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": srv.args.model_id,
                                "object": "model",
                                "created": int(time.time()),
                                "owned_by": "local-openvino",
                                "type": model_type,
                                "context_length": ctx_len,
                                "max_context_length": ctx_len,
                                "max_model_len": ctx_len,
                                "max_output_tokens": max_out_len,
                                "vision": has_vision,
                                "capabilities": {
                                    "vision": has_vision,
                                    "thinking": srv.args.think == "on",
                                },
                            }
                        ],
                    }
                )
            if path == "/api/v0/models":
                return self._send_json(
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": srv.args.model_id,
                                "object": "model",
                                "type": model_type,
                                "publisher": "local-openvino",
                                "arch": "gemma4",
                                "state": "loaded",
                                "max_context_length": ctx_len,
                                "loaded_context_length": ctx_len,
                                "max_output_tokens": max_out_len,
                                "vision": has_vision,
                                "capabilities": {
                                    "vision": has_vision,
                                    "thinking": srv.args.think == "on",
                                },
                            }
                        ],
                    }
                )
            return self._send_json({"error": {"message": f"Not found: {path}"}}, 404)

        def do_POST(self):
            path = self.path.split("?", 1)[0].rstrip("/")
            n = int(self.headers.get("Content-Length") or 0)
            try:
                raw = self.rfile.read(n).decode("utf-8") if n > 0 else "{}"
                body = json.loads(raw or "{}")
            except ValueError:
                return self._send_json({"error": {"message": "Invalid JSON body"}}, 400)

            if path == "/tokenize":
                content = str(body.get("content") or "")
                add_sp = bool(body.get("add_special", False))
                ids = srv.tok.encode(content, add_special_tokens=add_sp).ids
                return self._send_json({"tokens": ids}, 200)

            if path == "/completion":
                if not body.get("stream"):
                    try:
                        resp = srv.generate_completion(body, emit_piece=None)
                    except ValueError as exc:
                        return self._send_json({"error": {"message": str(exc)}}, 400)
                    return self._send_json(resp, 200)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                self.close_connection = True

                def write_comp_sse(obj: dict):
                    self.wfile.write(b"data: " + json.dumps(obj, ensure_ascii=False).encode("utf-8") + b"\n\n")
                    self.wfile.flush()

                try:
                    fin = srv.generate_completion(
                        body,
                        emit_piece=lambda piece: write_comp_sse({"content": piece, "stop": False}),
                    )
                    fin_ev = dict(fin)
                    fin_ev["content"] = ""
                    write_comp_sse(fin_ev)
                except ValueError as exc:
                    write_comp_sse({"error": {"message": str(exc)}, "stop": True})
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    if srv.args.log:
                        print("[gemma4] client aborted /completion SSE stream", flush=True)
                return

            if path != "/v1/chat/completions":
                return self._send_json({"error": {"message": f"Unsupported endpoint: {path}"}}, 404)

            if not body.get("stream"):
                try:
                    resp = srv.generate_chat(body, emit_delta=None)
                except ValueError as exc:
                    return self._send_json({"error": {"message": str(exc)}}, 400)
                return self._send_json(resp, 200)

            # SSE streaming mode
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.close_connection = True

            cid = f"chatcmpl-{uuid.uuid4().hex[:16]}"
            created = int(time.time())
            sent_role = False
            last_sse_write = time.monotonic()

            def write_sse(obj: dict):
                nonlocal last_sse_write
                self.wfile.write(b"data: " + json.dumps(obj, ensure_ascii=False).encode("utf-8") + b"\n\n")
                self.wfile.flush()
                last_sse_write = time.monotonic()

            def emit_keepalive(force: bool = False):
                nonlocal last_sse_write
                now = time.monotonic()
                if force or (now - last_sse_write) >= 5.0:
                    self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()
                    last_sse_write = now

            def emit_delta(field: str, piece: str):
                nonlocal sent_role
                if not piece:
                    return
                delta = {field: piece}
                if not sent_role:
                    delta["role"] = "assistant"
                    sent_role = True
                write_sse(
                    {
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": srv.args.model_id,
                        "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                    }
                )

            def emit_tool_call(call: dict):
                nonlocal sent_role
                delta = {"tool_calls": [call]}
                if not sent_role:
                    delta["role"] = "assistant"
                    sent_role = True
                write_sse(
                    {
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": srv.args.model_id,
                        "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                    }
                )

            try:
                fin = srv.generate_chat(
                    body,
                    emit_delta=emit_delta,
                    emit_tool_call=emit_tool_call,
                    on_keepalive=emit_keepalive,
                )
                write_sse(
                    {
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": srv.args.model_id,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": fin["choices"][0]["finish_reason"]}],
                        "usage": fin["usage"],
                        "timings": fin["timings"],
                    }
                )
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except ValueError as exc:
                write_sse({"error": {"message": str(exc)}})
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                if srv.args.log:
                    print("[gemma4] client aborted SSE stream", flush=True)

    return Handler


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="OpenAI-compatible Gemma 4 26B-A4B OpenVINO GPU server")
    ap.add_argument("--model", default=str(SCRIPT_DIR / "model" / "gemma4_26b_mixed_ternary.xml"), help="Path to OpenVINO IR .xml")
    ap.add_argument("--bin", default="", help="Optional path to IR .bin (defaults to matching .bin)")
    ap.add_argument("--tokenizer", default=str(SCRIPT_DIR / "tokenizer.json"), help="Path to tokenizer.json")
    ap.add_argument("--ops", default=str(SCRIPT_DIR / "ops"), help="Path to custom ops folder or gemma4_moe_ops.py")
    ap.add_argument("--cache", default=str(SCRIPT_DIR.parent / "ov_export" / "cache_g4_server"), help="OpenVINO GPU cache directory")
    ap.add_argument("--device", default="GPU.0", help="OpenVINO device (GPU.0 or GPU.1)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=1234)
    ap.add_argument("--kv-precision", choices=("u4", "u8", "f16"), default="u4")
    ap.add_argument("--ctx", type=int, default=0, help="Max context window (0 = auto-detect from exported IR)")
    ap.add_argument("--prefill-chunk", type=int, default=128, help="Prefill chunk size (default 128 = Sprint 8 race-fixed ring-1280 IR; set 1 for static M=1 decode-only)")
    ap.add_argument("--think", choices=("on", "off"), default="on")
    ap.add_argument("--hide-thought", action="store_true", help="Hide <|channel>thought...<channel|> block from /completion output while keeping reasoning active")
    ap.add_argument("--think-budget", type=int, default=0, help="Reasoning cap in tokens: 0=auto adaptive (chat) / 2048 (/completion), N>0=explicit capped to leave answer room, -1=unlimited")
    ap.add_argument("--pld", nargs="?", const="on", default="auto", choices=("auto", "on", "off"), help="Hybrid PLD+MTP cascade mode (auto|on|off, default auto; enabled when temp<=0.2)")
    ap.add_argument("--pld-all", action="store_true", help="Allow legacy PLD outside fenced code blocks / during thinking")
    ap.add_argument("--pld-k", type=int, default=5, help="Draft tokens on PLD hit (1..5, default 5)")
    ap.add_argument("--pld-ngram", type=int, default=5, help="Max n-gram length for PLD lookup (default 5)")
    ap.add_argument("--pld-min-ngram", type=int, default=5, help="Min n-gram length for PLD hit in auto cascade (default 5: zero false-positive regression)")
    ap.add_argument("--eagle3", default="", help="Path to EAGLE-3 OpenVINO draft IR (eagle3_draft.xml) for MTP/hybrid PLD+EAGLE-3")
    ap.add_argument("--eagle3-device", default="", help="Optional device for EAGLE-3 draft head (e.g. GPU.1; defaults to --device)")
    ap.add_argument("--eagle3-k", type=int, default=4, help="Max draft tokens per EAGLE-3 step (default 4)")
    ap.add_argument("--mtp", default="", help="Path to Official Gemma 4 MTP Assistant IR (mtp_assistant.xml, or 'auto')")
    ap.add_argument("--mtp-k", type=int, default=3, help="Draft tokens per MTP step (1..5, default 3)")
    ap.add_argument("--vision-device", choices=("GPU.1", "GPU.0", "CPU", "off"), default="GPU.1", help="Device for v1.1 INT8 Vision Encoder (default GPU.1 so GPU.0 stays flat with zero spill)")
    ap.add_argument("--vision-model", default="auto", help="Path to vision_encoder_int8.xml (default 'auto' -> release_hf/vision_int8_ov/vision_encoder_int8.xml)")
    ap.add_argument("--vision-tokens", type=int, choices=(70, 140, 280, 560, 1120), default=280, help="Soft vision token budget per image (default 280; IR fixed pooler max=280)")
    ap.add_argument("--video-tokens", type=int, choices=(70, 140, 280), default=70, help="Soft vision token budget per sampled video frame (default 70)")
    ap.add_argument("--vision-precision", choices=("f16", "f32"), default="f16", help="OpenVINO GPU inference precision hint for vision encoder (default f16: 163ms/frame, cos_sim=0.9959)")
    ap.add_argument("--model-id", default="gemma-4-26b-a4b-ternary-ov")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tool-temperature", type=float, default=0.2, help="Default temperature when tools are supplied and client omits temperature (set <0 to disable)")
    ap.add_argument("--repeat-penalty", type=float, default=1.0, help="Default repeat_penalty when client omits it (default 1.0 = disabled)")
    ap.add_argument("--fake", action="store_true", help="Protocol test mode without loading OpenVINO model")
    ap.add_argument("--fake-script", default="<|channel>thought\nLet me reason briefly.<channel|>Hello from Gemma 4!")
    ap.add_argument("--log", action="store_true")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(args.tokenizer)
    if args.fake:
        if args.ctx <= 0:
            args.ctx = 8192
        eng = FakeEngine(tok, args.fake_script, pld=args.pld, eagle3=bool(args.eagle3))
    else:
        eng = Gemma4Engine(args)

    srv = Gemma4Server(args, eng, tok)
    httpd = ThreadingHTTPServer((args.host, args.port), make_handler(srv))
    vis_obj = getattr(eng, "vision", None)
    vis_tag = f"{vis_obj.device}({vis_obj.image_tokens}/{vis_obj.video_tokens},{vis_obj.precision})" if vis_obj is not None else "off"
    print(
        f"[gemma4] listening on http://{args.host}:{args.port} "
        f"(device={args.device}, kv={args.kv_precision}, think={args.think}, ctx={args.ctx}, "
        f"pld={'cascade(' + getattr(eng, 'pld_mode', 'off') + ',K=' + str(getattr(eng, 'pld_k', 5)) + ')' if getattr(eng, 'pld_mtp_enabled', False) else ('on' if eng.pld_enabled else 'off')}, eagle3={'on' if eng.eagle3_enabled else 'off'}, "
        f"mtp={'on(K=' + str(eng.mtp_k) + ')' if getattr(eng, 'mtp_enabled', False) else 'off'}, "
        f"vision={vis_tag}"
        f"{', FAKE' if args.fake else ''})",
        flush=True,
    )
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("[gemma4] shutting down (Ctrl+C)", flush=True)
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
