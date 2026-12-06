"""Step 10: Download and map open Llama/Qwen2.5 safetensors weights into our ModernLLM."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import urllib.error
import urllib.request

from safetensors.torch import load_file
import torch

from src.chat_format import DEFAULT_SYSTEM_PROMPT, build_chat_prompt_ids
from src.model import ModernLLM, precompute_rope_freqs
from src.tokenizer import HFTokenizerWrapper


def map_llama_state_dict(
    hf_state: dict[str, torch.Tensor],
    n_layer: int,
    tie_embeddings: bool = True,
    qkv_bias: bool = False,
) -> dict[str, torch.Tensor]:
    """Map HuggingFace Llama/Qwen2 tensor keys onto our ModernLLM state_dict."""
    mapped: dict[str, torch.Tensor] = {
        "token_embedding_table.weight": hf_state["model.embed_tokens.weight"],
        "norm_f.weight": hf_state["model.norm.weight"],
    }
    if tie_embeddings:
        mapped["lm_head.weight"] = hf_state["model.embed_tokens.weight"]
    else:
        mapped["lm_head.weight"] = hf_state["lm_head.weight"]

    for i in range(n_layer):
        hf_p = f"model.layers.{i}"
        our_p = f"blocks.{i}"
        mapped[f"{our_p}.norm1.weight"] = hf_state[f"{hf_p}.input_layernorm.weight"]
        mapped[f"{our_p}.attn.query.weight"] = hf_state[f"{hf_p}.self_attn.q_proj.weight"]
        mapped[f"{our_p}.attn.key.weight"] = hf_state[f"{hf_p}.self_attn.k_proj.weight"]
        mapped[f"{our_p}.attn.value.weight"] = hf_state[f"{hf_p}.self_attn.v_proj.weight"]
        if qkv_bias:
            mapped[f"{our_p}.attn.query.bias"] = hf_state[f"{hf_p}.self_attn.q_proj.bias"]
            mapped[f"{our_p}.attn.key.bias"] = hf_state[f"{hf_p}.self_attn.k_proj.bias"]
            mapped[f"{our_p}.attn.value.bias"] = hf_state[f"{hf_p}.self_attn.v_proj.bias"]
        mapped[f"{our_p}.attn.proj.weight"] = hf_state[f"{hf_p}.self_attn.o_proj.weight"]
        mapped[f"{our_p}.norm2.weight"] = hf_state[f"{hf_p}.post_attention_layernorm.weight"]
        mapped[f"{our_p}.ffwd.w_gate.weight"] = hf_state[f"{hf_p}.mlp.gate_proj.weight"]
        mapped[f"{our_p}.ffwd.w_up.weight"] = hf_state[f"{hf_p}.mlp.up_proj.weight"]
        mapped[f"{our_p}.ffwd.w_down.weight"] = hf_state[f"{hf_p}.mlp.down_proj.weight"]

    return mapped


def download_hf_file(repo: str, filename: str, dest: Path) -> Path:
    """Download a file from HuggingFace Hub if not already cached locally."""
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/{repo}/resolve/main/{filename}"
    print(f"Downloading {url} -> {dest}...")
    urllib.request.urlretrieve(url, dest)
    return dest


def load_hf_state_dict(repo: str, repo_cache: Path) -> dict[str, torch.Tensor]:
    """Load single-file model.safetensors or sharded model.safetensors.index.json weights."""
    single_path = repo_cache / "model.safetensors"
    index_path = repo_cache / "model.safetensors.index.json"
    if not index_path.exists():
        try:
            weights_path = download_hf_file(repo, "model.safetensors", single_path)
            return load_file(str(weights_path))
        except urllib.error.HTTPError as exc:
            if exc.code != 404:
                raise

    index_path = download_hf_file(repo, "model.safetensors.index.json", index_path)
    index_data = json.loads(index_path.read_text(encoding="utf-8"))
    shard_names = sorted(set(index_data["weight_map"].values()))
    hf_state: dict[str, torch.Tensor] = {}
    for shard_name in shard_names:
        shard_path = download_hf_file(repo, shard_name, repo_cache / shard_name)
        hf_state.update(load_file(str(shard_path)))
    return hf_state


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(
        description="Import HuggingFace Llama/Qwen2.5 weights into our ModernLLM"
    )
    parser.add_argument("--repo", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--out", type=Path, default=Path("checkpoints/step10_qwen25_05b.pt"))
    parser.add_argument("--cache-dir", type=Path, default=Path("data/hf_cache"))
    parser.add_argument("--block-size", type=int, default=2048)
    parser.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
    parser.add_argument("--skip-sanity", action="store_true")
    args = parser.parse_args()

    repo_slug = args.repo.replace("/", "__")
    repo_cache = args.cache_dir / repo_slug

    config_path = download_hf_file(args.repo, "config.json", repo_cache / "config.json")
    tok_path = download_hf_file(args.repo, "tokenizer.json", repo_cache / "tokenizer.json")
    hf_state = load_hf_state_dict(args.repo, repo_cache)

    hf_cfg = json.loads(config_path.read_text(encoding="utf-8"))
    tok_json = tok_path.read_text(encoding="utf-8")
    tokenizer = HFTokenizerWrapper(tokenizer_json=tok_json, eos_token="<|im_end|>")

    n_embd = int(hf_cfg["hidden_size"])
    n_head = int(hf_cfg["num_attention_heads"])
    n_kv_head = int(hf_cfg.get("num_key_value_heads", n_head))
    n_layer = int(hf_cfg["num_hidden_layers"])
    ffn_dim = int(hf_cfg["intermediate_size"])
    norm_eps = float(hf_cfg.get("rms_norm_eps", 1e-5))
    rope_base = float(hf_cfg.get("rope_theta", 10000.0))
    tie_embeddings = bool(hf_cfg.get("tie_word_embeddings", True))
    max_pos = int(hf_cfg.get("max_position_embeddings", 2048))
    block_size = min(args.block_size, max_pos)
    vocab_size = int(hf_cfg.get("vocab_size", tokenizer.vocab_size))

    qkv_bias = "model.layers.0.self_attn.q_proj.bias" in hf_state

    model_cfg = {
        "vocab_size": vocab_size,
        "n_embd": n_embd,
        "n_head": n_head,
        "n_kv_head": n_kv_head,
        "n_layer": n_layer,
        "ffn_dim": ffn_dim,
        "block_size": block_size,
        "dropout": 0.0,
        "norm_eps": norm_eps,
        "rope_base": rope_base,
        "rope_style": "neox",
        "tie_embeddings": tie_embeddings,
        "qkv_bias": qkv_bias,
    }

    print(
        f"Building ModernLLM: vocab={vocab_size}, n_embd={n_embd}, "
        f"heads={n_head}Q/{n_kv_head}KV (GQA), layers={n_layer}, "
        f"ffn={ffn_dim}, block_size={block_size}, qkv_bias={qkv_bias}"
    )
    with torch.device("meta"):
        model = ModernLLM(**model_cfg)
    mapped = map_llama_state_dict(
        hf_state, n_layer=n_layer, tie_embeddings=tie_embeddings, qkv_bias=qkv_bias
    )
    model.load_state_dict(mapped, strict=True, assign=True)
    if tie_embeddings:
        model.lm_head.weight = model.token_embedding_table.weight
    cos, sin = precompute_rope_freqs(
        n_embd // n_head, block_size * 2, base=rope_base, device=torch.device("cpu")
    )
    model.register_buffer("rope_cos", cos, persistent=False)
    model.register_buffer("rope_sin", sin, persistent=False)
    param_count = sum(p.numel() for p in model.parameters())
    print(f"Loaded weights strictly! Parameters: {param_count:,}")

    model_label = args.repo.split("/")[-1].replace("-Instruct", "")
    save_model = model.to(torch.bfloat16) if args.dtype == "bf16" else model.float()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "step_name": f"Step 10: {model_label} (Our ModernLLM)",
        "model_type": "modern",
        "config": model_cfg,
        "tokenizer": tokenizer.state_dict(),
        "model_state_dict": save_model.state_dict(),
        "metrics": {
            "stage": "instruct",
            "chat_mode": True,
            "chat_template": "chatml",
            "params": param_count,
            "n_kv_head": n_kv_head,
            "n_head": n_head,
            "gqa": True,
            "qkv_bias": qkv_bias,
            "source_repo": args.repo,
            "steps": "18T tok" if "Qwen2.5" in args.repo else "2T tok",
        },
    }
    torch.save(payload, args.out)
    print(f"Saved checkpoint: {args.out}")

    if args.skip_sanity:
        return

    sanity_device = "cuda" if torch.cuda.is_available() else "cpu"
    if sanity_device == "cuda":
        model.to("cuda")
        if model.token_embedding_table.weight.dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
            model.half()
            if tie_embeddings:
                model.lm_head.weight = model.token_embedding_table.weight
    model.eval()
    eos_id = tokenizer.special_tokens["<|eos|>"]
    print(f"\n--- Step 10 Sanity Check ({model_label} in our ModernLLM on {sanity_device}) ---")

    def _run_chat(messages: list[dict[str, str]], label: str) -> str:
        prompt_ids, _ = build_chat_prompt_ids(
            messages,
            DEFAULT_SYSTEM_PROMPT,
            tokenizer,
            block_size=block_size,
            chat_template="chatml",
        )
        idx = torch.tensor([prompt_ids], dtype=torch.long, device=sanity_device)
        out_ids = list(
            model.generate_stream(
                idx,
                max_new_tokens=80,
                temperature=0.3,
                top_k=40,
                top_p=0.9,
                eos_token_id=eos_id,
                repetition_penalty=1.0,
            )
        )
        ans = tokenizer.decode(out_ids).strip()
        print(f"User: {label}")
        print(f"Bot : {ans}")
        return ans

    rainbow_ans = _run_chat([{"role": "user", "content": "What color is a rainbow?"}], "What color is a rainbow?")
    _run_chat(
        [
            {"role": "user", "content": "What color is a rainbow?"},
            {"role": "assistant", "content": rainbow_ans},
            {"role": "user", "content": "shorter answer"},
        ],
        "shorter answer (follow-up)",
    )
    _run_chat([{"role": "user", "content": "What is 89 + 88?"}], "What is 89 + 88?")
    _run_chat([{"role": "user", "content": "What is a ball?"}], "What is a ball?")


if __name__ == "__main__":
    main()
