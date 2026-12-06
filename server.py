"""Lightweight local HTTP server with SSE token streaming for the Mini-LLM Web UI."""

from __future__ import annotations

import argparse
import codecs
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import threading
import time
from urllib.parse import urlparse

import torch

from src.chat_format import DEFAULT_SYSTEM_PROMPT, build_chat_prompt_ids, format_conversation
from src.model import load_checkpoint


class ModelRegistry:
    """Discovers .pt checkpoints on disk and caches loaded models by filename + mtime."""

    def __init__(self, checkpoints_dir: Path, device: str = "cpu") -> None:
        self.checkpoints_dir = checkpoints_dir
        self.device = device
        self._cache: dict[str, tuple[float, object, object, dict]] = {}
        self._meta_cache: dict[str, tuple[float, dict]] = {}
        self._load_lock = threading.Lock()
        self._prefix_lock = threading.Lock()
        self._prefix_cache: tuple[str, list[int], list[tuple[torch.Tensor, torch.Tensor]]] | None = (
            None
        )

    def get_metadata(self, model_id: str) -> dict:
        """Read lightweight checkpoint metadata lazily without instantiating the model."""
        safe_name = Path(model_id).name
        if safe_name != model_id or not safe_name.endswith(".pt"):
            raise ValueError(f"Invalid model id: {model_id}")

        path = self.checkpoints_dir / safe_name
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {safe_name}")

        mtime = path.stat().st_mtime
        cached_model = self._cache.get(safe_name)
        if cached_model is not None and cached_model[0] == mtime:
            meta = cached_model[3]
            return self._format_model_entry(safe_name, meta)

        cached_meta = self._meta_cache.get(safe_name)
        if cached_meta is not None and cached_meta[0] == mtime:
            return cached_meta[1]

        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        tok_state = checkpoint.get("tokenizer", {})
        config = checkpoint.get("config", {})
        vocab_size = config.get("vocab_size")
        if vocab_size is None:
            chars = tok_state.get("chars")
            if isinstance(chars, list):
                vocab_size = len(chars)
            else:
                vocab_size = 0
        meta = {
            "step_name": checkpoint.get("step_name", path.stem),
            "model_type": checkpoint.get("model_type", "bigram"),
            "tokenizer_type": tok_state.get("type", "char"),
            "chat_template": checkpoint.get("metrics", {}).get("chat_template", "mini"),
            "metrics": checkpoint.get("metrics", {}),
            "config": config,
            "vocab_size": int(vocab_size),
        }
        del checkpoint
        entry = self._format_model_entry(safe_name, meta)
        self._meta_cache[safe_name] = (mtime, entry)
        return entry

    @staticmethod
    def _format_model_entry(model_id: str, meta: dict) -> dict:
        return {
            "id": model_id,
            "name": meta["step_name"],
            "model_type": meta["model_type"],
            "tokenizer_type": meta.get("tokenizer_type", "char"),
            "stage": meta.get("metrics", {}).get("stage", "pretrain"),
            "chat_mode": bool(meta.get("metrics", {}).get("chat_mode", False)),
            "chat_template": meta.get("metrics", {}).get("chat_template", "mini"),
            "block_size": int(meta.get("config", {}).get("block_size") or 1),
            "metrics": meta["metrics"],
            "vocab_size": meta["vocab_size"],
        }

    def list_models(self) -> list[dict]:
        """Scan checkpoints/*.pt and return metadata for the Web UI selector."""
        if not self.checkpoints_dir.exists():
            return []

        models: list[dict] = []
        for path in sorted(self.checkpoints_dir.glob("*.pt")):
            try:
                models.append(self.get_metadata(path.name))
            except Exception as exc:  # noqa: BLE001 - surface corrupt/incompatible checkpoints safely
                models.append(
                    {
                        "id": path.name,
                        "name": f"{path.stem} (load error)",
                        "model_type": "unknown",
                        "metrics": {},
                        "vocab_size": 0,
                        "error": str(exc),
                    }
                )
                continue

        # Show trained models first, ordered from newest step to oldest.
        def _sort_key(item: dict) -> tuple[bool, int, str]:
            mid = item["id"].lower()
            match = re.search(r"step(\d+)", mid)
            step_num = int(match.group(1)) if match else 0
            return ("untrained" in mid, -step_num, mid)

        models.sort(key=_sort_key)
        return models

    def get_model(self, model_id: str) -> tuple[object, object, dict]:
        """Load a checkpoint by filename, refreshing the cache if the file changed."""
        safe_name = Path(model_id).name
        if safe_name != model_id or not safe_name.endswith(".pt"):
            raise ValueError(f"Invalid model id: {model_id}")

        path = self.checkpoints_dir / safe_name
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {safe_name}")

        mtime = path.stat().st_mtime
        cached = self._cache.get(safe_name)
        if cached is not None and cached[0] == mtime:
            return cached[1], cached[2], cached[3]

        with self._load_lock:
            cached = self._cache.get(safe_name)
            if cached is not None and cached[0] == mtime:
                return cached[1], cached[2], cached[3]
            model, tokenizer, meta = load_checkpoint(path, device=self.device)
            self._cache[safe_name] = (mtime, model, tokenizer, meta)
            return model, tokenizer, meta

    def get_prefix_cache(
        self, model_id: str, token_ids: list[int]
    ) -> tuple[int, list[tuple[torch.Tensor, torch.Tensor]] | None]:
        """Return reusable prefix KV tensors matching the start of token_ids."""
        with self._prefix_lock:
            if self._prefix_cache is None or self._prefix_cache[0] != model_id:
                return 0, None
            _, cached_ids, cached_kvs = self._prefix_cache
            limit = min(len(cached_ids), max(0, len(token_ids) - 1))
            common = 0
            while common < limit and cached_ids[common] == token_ids[common]:
                common += 1
            if common == 0:
                return 0, None
            reused = [
                (k[:, :, :common, :].clone(), v[:, :, :common, :].clone())
                for k, v in cached_kvs
            ]
            return common, reused

    def set_prefix_cache(
        self,
        model_id: str,
        token_ids: list[int],
        past_kvs: list[tuple[torch.Tensor, torch.Tensor]],
    ) -> None:
        """Store the latest KV cache alongside its exact token ID sequence."""
        if not past_kvs:
            return
        kv_len = past_kvs[0][0].size(2)
        if len(token_ids) != kv_len:
            return
        with self._prefix_lock:
            self._prefix_cache = (model_id, list(token_ids), past_kvs)

    def prewarm_default_model(self) -> None:
        """Load the top-ranked model in a background thread so the first message is instant."""
        try:
            models = self.list_models()
            if models and "error" not in models[0]:
                self.get_model(models[0]["id"])
        except Exception as exc:  # noqa: BLE001
            print(f"[server] Pre-warm skipped: {exc}", flush=True)


def format_token_display(token: str) -> str:
    """Make whitespace characters visible in inspector panels (supports multi-char BPE tokens)."""
    if not token:
        return "∅"
    return token.replace("\n", "↵").replace("\t", "⇥").replace(" ", "␣")


def make_handler(registry: ModelRegistry, web_dir: Path) -> type[BaseHTTPRequestHandler]:
    """Bind the checkpoint registry and web root into a request handler class."""

    class ChatRequestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: object) -> None:
            # Keep server output concise while still logging requests.
            print(f"[server] {self.address_string()} - {format % args}")

        def _send_json(self, status: HTTPStatus, payload: dict) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_sse(self, event: str, data: dict) -> bool:
            """Write a single Server-Sent Event frame; return False if client disconnected."""
            frame = f"event: {event}\ndata: {json.dumps(data)}\n\n".encode("utf-8")
            try:
                self.wfile.write(frame)
                self.wfile.flush()
                return True
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                return False

        def do_GET(self) -> None:
            parsed = urlparse(self.path)

            if parsed.path in ("/", "/index.html"):
                index_path = web_dir / "index.html"
                if not index_path.is_file():
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "web/index.html not found"})
                    return
                body = index_path.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if parsed.path == "/api/models":
                self._send_json(HTTPStatus.OK, {"models": registry.list_models()})
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path not in ("/api/chat", "/api/compare"):
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
                return

            try:
                content_length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid Content-Length"})
                return

            try:
                raw_body = self.rfile.read(content_length)
                req = json.loads(raw_body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON body"})
                return

            if parsed.path == "/api/compare":
                self._handle_compare(req)
                return

            model_id = str(req.get("model_id", "")).strip()
            prompt = str(req.get("prompt", ""))
            raw_messages = req.get("messages")
            max_tokens = max(1, min(int(req.get("max_tokens", 150)), 1000))
            temperature = max(0.05, min(float(req.get("temperature", 1.0)), 3.0))
            raw_top_k = req.get("top_k")
            top_k = int(raw_top_k) if raw_top_k is not None and int(raw_top_k) > 0 else None
            raw_top_p = req.get("top_p")
            top_p = float(raw_top_p) if raw_top_p is not None and 0.0 < float(raw_top_p) < 1.0 else None
            rep_penalty = max(1.0, min(float(req.get("repetition_penalty", 1.0)), 2.0))

            try:
                model, tokenizer, meta = registry.get_model(model_id)
            except (ValueError, FileNotFoundError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            block_size = int(meta.get("config", {}).get("block_size") or 1)
            is_chat_mode = bool(meta.get("metrics", {}).get("chat_mode", False))
            chat_template = meta.get("metrics", {}).get("chat_template", "mini")
            if is_chat_mode:
                system_prompt = str(req.get("system_prompt") or DEFAULT_SYSTEM_PROMPT)
                history = (
                    raw_messages
                    if isinstance(raw_messages, list) and len(raw_messages) > 0
                    else [{"role": "user", "content": prompt}]
                )
                prompt_ids, context_info = build_chat_prompt_ids(
                    history,
                    system_prompt,
                    tokenizer,
                    block_size=block_size,
                    chat_template=chat_template,
                )
            else:
                prompt_ids = tokenizer.encode(prompt)
                if not prompt_ids:
                    # Seed with token 0 if prompt is empty or contains only out-of-vocab chars.
                    prompt_ids = [0]
                context_info = {
                    "prompt_tokens": min(len(prompt_ids), block_size),
                    "block_size": block_size,
                    "turns_kept": 1,
                    "turns_dropped": 0,
                }

            idx = torch.tensor([prompt_ids], dtype=torch.long, device=registry.device)
            prefilled_state = None
            full_ids: list[int] = []
            kv_out: dict | None = None
            if meta.get("model_type") == "modern":
                idx_cond = model._crop_context(idx)
                full_ids = idx_cond[0].tolist()
                common_len, reused_kvs = registry.get_prefix_cache(model_id, full_ids)
                with torch.no_grad():
                    prefill_logits, _, past_kvs, attn = model(
                        idx_cond[:, common_len:],
                        past_kvs=reused_kvs,
                        use_cache=True,
                        pos_offset=common_len,
                        return_last_attn=True,
                        last_token_only=True,
                    )
                attn["token_ids"] = full_ids
                top_probs = model.top_probs_from_logits(
                    prefill_logits[:, -1, :],
                    temperature=temperature,
                    top_k=5,
                    sample_top_k=top_k,
                    sample_top_p=top_p,
                )
                prefilled_state = (prefill_logits, past_kvs, len(full_ids))
                kv_out = {}
            else:
                top_probs = model.next_token_probs(
                    idx, temperature=temperature, top_k=5, sample_top_k=top_k, sample_top_p=top_p
                )
                attn = model.attention_weights(idx) if hasattr(model, "attention_weights") else None

            def _inspector_display(tid: int) -> tuple[str, str]:
                if hasattr(tokenizer, "decode_piece"):
                    raw_p = tokenizer.decode_piece(tid)
                else:
                    raw_p = tokenizer.decode([tid])
                return raw_p, format_token_display(raw_p)

            top_tokens = [
                {
                    "token": _inspector_display(token_id)[0],
                    "display": _inspector_display(token_id)[1],
                    "prob": round(prob, 4),
                }
                for token_id, prob in top_probs
            ]

            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

            if not self._send_sse("probs", {"top_tokens": top_tokens}):
                return

            if attn is not None:
                raw_tokens = [_inspector_display(tid)[0] for tid in attn["token_ids"]]
                display_tokens = [format_token_display(tok) for tok in raw_tokens]
                attn_payload = {
                    "supported": True,
                    "tokens": display_tokens,
                    "raw_tokens": raw_tokens,
                    "avg": attn["avg"],
                    "heads": attn["heads"],
                    "layer": attn.get("layer", 0),
                    "n_layer": attn.get("n_layer", 1),
                }
            else:
                attn_payload = {"supported": False}

            if not self._send_sse("attention", attn_payload):
                return

            if not self._send_sse("context", context_info):
                return

            utf8_decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
            has_token_bytes = hasattr(tokenizer, "token_bytes")
            is_hf_tok = meta.get("tokenizer_type") == "hf_json"

            tokens_generated = 0
            decode_elapsed = 0.0
            generated_ids: list[int] = []
            emitted_text = ""
            eos_id = getattr(tokenizer, "special_tokens", {}).get("<|eos|>")
            gen_kwargs = {
                "max_new_tokens": max_tokens,
                "temperature": temperature,
                "top_k": top_k,
                "top_p": top_p,
                "eos_token_id": eos_id,
                "repetition_penalty": rep_penalty,
            }
            if prefilled_state is not None:
                gen_kwargs["prefilled"] = prefilled_state
                gen_kwargs["cache_out"] = kv_out
            stream = model.generate_stream(idx, **gen_kwargs)
            while True:
                t0 = time.perf_counter()
                try:
                    token_id = next(stream)
                except StopIteration:
                    break
                step_dt = time.perf_counter() - t0
                decode_elapsed += step_dt

                if is_hf_tok:
                    generated_ids.append(token_id)
                    full_text = tokenizer.decode(generated_ids)
                    piece = full_text[len(emitted_text) :]
                    emitted_text = full_text
                else:
                    if kv_out is not None:
                        generated_ids.append(token_id)
                    if has_token_bytes:
                        piece = utf8_decoder.decode(tokenizer.token_bytes(token_id), final=False)
                    else:
                        piece = tokenizer.decode([token_id])
                if piece and not self._send_sse("token", {"text": piece}):
                    return
                tokens_generated += 1
                if step_dt < 0.012:
                    time.sleep(0.012 - step_dt)

            if has_token_bytes:
                tail = utf8_decoder.decode(b"", final=True)
                if tail and not self._send_sse("token", {"text": tail}):
                    return

            if kv_out and kv_out.get("past_kvs") is not None:
                registry.set_prefix_cache(
                    model_id, kv_out.get("token_ids", []), kv_out["past_kvs"]
                )

            tokens_per_sec = round(tokens_generated / max(decode_elapsed, 1e-6), 1)
            self._send_sse(
                "done",
                {
                    "tokens_generated": tokens_generated,
                    "tokens_per_sec": tokens_per_sec,
                    "kv_cache": meta.get("model_type") == "modern",
                    "chat_mode": is_chat_mode,
                },
            )

        def _handle_compare(self, req: dict) -> None:
            model_ids = req.get("model_ids") or []
            if not isinstance(model_ids, list) or len(model_ids) == 0:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Provide at least one model_id"})
                return

            prompt = str(req.get("prompt", ""))
            system_prompt = str(req.get("system_prompt") or DEFAULT_SYSTEM_PROMPT)
            max_tokens = max(1, min(int(req.get("max_tokens", 80)), 200))
            temperature = max(0.05, min(float(req.get("temperature", 0.4)), 3.0))
            raw_top_k = req.get("top_k")
            top_k = int(raw_top_k) if raw_top_k is not None and int(raw_top_k) > 0 else None
            raw_top_p = req.get("top_p")
            top_p = float(raw_top_p) if raw_top_p is not None and 0.0 < float(raw_top_p) < 1.0 else None
            rep_penalty = max(1.0, min(float(req.get("repetition_penalty", 1.0)), 2.0))

            results: list[dict] = []
            for mid in [str(m).strip() for m in model_ids[:4]]:
                try:
                    model, tokenizer, meta = registry.get_model(mid)
                except (ValueError, FileNotFoundError) as exc:
                    results.append({"model_id": mid, "name": mid, "error": str(exc)})
                    continue

                block_size = int(meta.get("config", {}).get("block_size") or 1)
                is_chat_mode = bool(meta.get("metrics", {}).get("chat_mode", False))
                chat_template = meta.get("metrics", {}).get("chat_template", "mini")
                if is_chat_mode:
                    prompt_ids, _ = build_chat_prompt_ids(
                        [{"role": "user", "content": prompt}],
                        system_prompt,
                        tokenizer,
                        block_size=block_size,
                        chat_template=chat_template,
                    )
                else:
                    prompt_ids = tokenizer.encode(prompt) or [0]

                idx = torch.tensor([prompt_ids], dtype=torch.long, device=registry.device)
                eos_id = getattr(tokenizer, "special_tokens", {}).get("<|eos|>")
                t0 = time.perf_counter()
                out_ids = list(
                    model.generate_stream(
                        idx,
                        max_new_tokens=max_tokens,
                        temperature=temperature,
                        top_k=top_k,
                        top_p=top_p,
                        eos_token_id=eos_id,
                        repetition_penalty=rep_penalty,
                    )
                )
                elapsed = max(time.perf_counter() - t0, 1e-6)
                out_text = tokenizer.decode(out_ids)
                if not is_chat_mode:
                    out_text = prompt + out_text
                results.append(
                    {
                        "model_id": mid,
                        "name": meta["step_name"],
                        "stage": meta.get("metrics", {}).get("stage", "pretrain"),
                        "chat_mode": is_chat_mode,
                        "output": out_text,
                        "tokens_generated": len(out_ids),
                        "tokens_per_sec": round(len(out_ids) / elapsed, 1),
                    }
                )

            self._send_json(HTTPStatus.OK, {"results": results})

    return ChatRequestHandler


def resolve_device(requested: str) -> str:
    """Resolve 'auto', 'cpu', or 'cuda' into a concrete torch device string."""
    req = requested.strip().lower()
    if req == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if req == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available")
        return "cuda"
    if req == "cpu":
        return "cpu"
    raise ValueError(f"Unsupported device: {requested}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve the Mini-LLM Web Chat UI")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    parser.add_argument("--web-dir", type=Path, default=Path("web"))
    parser.add_argument("--threads", type=int, default=(os.cpu_count() or 6))
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()

    if args.threads > 0:
        torch.set_num_threads(args.threads)

    device = resolve_device(args.device)
    registry = ModelRegistry(checkpoints_dir=args.checkpoints, device=device)
    handler = make_handler(registry=registry, web_dir=args.web_dir)
    server = ThreadingHTTPServer((args.host, args.port), handler)
    threading.Thread(target=registry.prewarm_default_model, daemon=True).start()
    print(f"Mini-LLM Web UI running at http://{args.host}:{args.port} (device={device})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
