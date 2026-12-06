"""Unit tests for Step 10 GQA, NeoX RoPE, weight tying, repetition penalty, ChatML, and HF weight mapping."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from server import ModelRegistry, resolve_device
from src.chat_format import build_chat_prompt_ids
from src.import_hf import load_hf_state_dict, map_llama_state_dict
from src.model import ModernLLM, apply_repetition_penalty, load_checkpoint
from src.tokenizer import BPETokenizer


class TestStep10GQA(unittest.TestCase):
    def test_gqa_kv_cache_matches_uncached_exact(self) -> None:
        torch.manual_seed(0)
        model = ModernLLM(
            vocab_size=32,
            n_embd=24,
            n_head=6,
            n_kv_head=2,
            n_layer=2,
            ffn_dim=48,
            block_size=16,
            dropout=0.0,
            norm_eps=1e-5,
            rope_style="neox",
            tie_embeddings=True,
        )
        model.eval()

        prompt = torch.tensor([[2, 5, 7, 1]])
        logits_prefill, _, past_kvs = model(prompt, use_cache=True, pos_offset=0)
        logits_full, _ = model(prompt)
        self.assertTrue(torch.allclose(logits_prefill, logits_full, atol=1e-5))

        # KV cache should store n_kv_head=2 heads rather than n_head=6.
        self.assertEqual(past_kvs[0][0].shape[1], 2)

        seq = prompt.clone()
        pos = prompt.size(1)
        for next_tok in [9, 4, 11]:
            tok_tensor = torch.tensor([[next_tok]])
            seq = torch.cat([seq, tok_tensor], dim=1)
            logits_step, _, past_kvs = model(
                tok_tensor, past_kvs=past_kvs, use_cache=True, pos_offset=pos
            )
            pos += 1
            logits_uncached, _ = model(seq)
            self.assertTrue(
                torch.allclose(logits_step[:, -1, :], logits_uncached[:, -1, :], atol=1e-5)
            )

    def test_weight_tying_shares_tensor(self) -> None:
        model = ModernLLM(
            vocab_size=32, n_embd=16, n_head=4, n_layer=1, block_size=8, tie_embeddings=True
        )
        self.assertIs(model.lm_head.weight, model.token_embedding_table.weight)

    def test_repetition_penalty_penalizes_seen_tokens(self) -> None:
        logits = torch.tensor([[4.0, -2.0, 3.0]])
        out = apply_repetition_penalty(logits, seen_ids=[0, 1], penalty=2.0)
        self.assertAlmostEqual(out[0, 0].item(), 2.0, places=5)
        self.assertAlmostEqual(out[0, 1].item(), -4.0, places=5)
        self.assertAlmostEqual(out[0, 2].item(), 3.0, places=5)

    def test_chatml_prompt_formatting_and_truncation(self) -> None:
        tok = BPETokenizer.train(
            "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
            "<|im_start|>user\nHello!<|im_end|>\n"
            "<|im_start|>assistant\nHi there!<|im_end|>\n",
            vocab_size=320,
            special_tokens=["<|im_start|>", "<|im_end|>"],
        )
        msgs = [
            {"role": "user", "content": "Hello!"},
            {"role": "assistant", "content": "Hi there!"},
            {"role": "user", "content": "What is a rainbow?"},
        ]
        ids, stats = build_chat_prompt_ids(
            msgs, "You are a helpful assistant.", tok, block_size=128, chat_template="chatml"
        )
        decoded = tok.decode(ids)
        self.assertLessEqual(len(ids), 128)
        self.assertTrue(decoded.startswith("<|im_start|>system\n"))
        self.assertTrue(decoded.endswith("<|im_start|>assistant\n"))
        self.assertEqual(stats["turns_kept"], 3)

    def test_llama_state_dict_mapping_strict(self) -> None:
        vocab, n_embd, n_head, n_kv_head, n_layer, ffn_dim = 32, 24, 6, 2, 2, 48
        head_size = n_embd // n_head
        hf_state: dict[str, torch.Tensor] = {
            "model.embed_tokens.weight": torch.randn(vocab, n_embd),
            "model.norm.weight": torch.ones(n_embd),
        }
        for i in range(n_layer):
            p = f"model.layers.{i}"
            hf_state[f"{p}.input_layernorm.weight"] = torch.ones(n_embd)
            hf_state[f"{p}.self_attn.q_proj.weight"] = torch.randn(n_embd, n_embd)
            hf_state[f"{p}.self_attn.k_proj.weight"] = torch.randn(n_kv_head * head_size, n_embd)
            hf_state[f"{p}.self_attn.v_proj.weight"] = torch.randn(n_kv_head * head_size, n_embd)
            hf_state[f"{p}.self_attn.o_proj.weight"] = torch.randn(n_embd, n_embd)
            hf_state[f"{p}.post_attention_layernorm.weight"] = torch.ones(n_embd)
            hf_state[f"{p}.mlp.gate_proj.weight"] = torch.randn(ffn_dim, n_embd)
            hf_state[f"{p}.mlp.up_proj.weight"] = torch.randn(ffn_dim, n_embd)
            hf_state[f"{p}.mlp.down_proj.weight"] = torch.randn(n_embd, ffn_dim)

        model = ModernLLM(
            vocab_size=vocab,
            n_embd=n_embd,
            n_head=n_head,
            n_kv_head=n_kv_head,
            n_layer=n_layer,
            ffn_dim=ffn_dim,
            block_size=16,
            rope_style="neox",
            tie_embeddings=True,
        )
        mapped = map_llama_state_dict(hf_state, n_layer=n_layer, tie_embeddings=True)
        model.load_state_dict(mapped, strict=True)

    def test_qwen_qkv_bias_mapping_and_kv_cache(self) -> None:
        vocab, n_embd, n_head, n_kv_head, n_layer, ffn_dim = 32, 28, 7, 1, 2, 56
        head_size = n_embd // n_head
        hf_state: dict[str, torch.Tensor] = {
            "model.embed_tokens.weight": torch.randn(vocab, n_embd),
            "model.norm.weight": torch.ones(n_embd),
        }
        for i in range(n_layer):
            p = f"model.layers.{i}"
            hf_state[f"{p}.input_layernorm.weight"] = torch.ones(n_embd)
            hf_state[f"{p}.self_attn.q_proj.weight"] = torch.randn(n_embd, n_embd)
            hf_state[f"{p}.self_attn.q_proj.bias"] = torch.randn(n_embd)
            hf_state[f"{p}.self_attn.k_proj.weight"] = torch.randn(n_kv_head * head_size, n_embd)
            hf_state[f"{p}.self_attn.k_proj.bias"] = torch.randn(n_kv_head * head_size)
            hf_state[f"{p}.self_attn.v_proj.weight"] = torch.randn(n_kv_head * head_size, n_embd)
            hf_state[f"{p}.self_attn.v_proj.bias"] = torch.randn(n_kv_head * head_size)
            hf_state[f"{p}.self_attn.o_proj.weight"] = torch.randn(n_embd, n_embd)
            hf_state[f"{p}.post_attention_layernorm.weight"] = torch.ones(n_embd)
            hf_state[f"{p}.mlp.gate_proj.weight"] = torch.randn(ffn_dim, n_embd)
            hf_state[f"{p}.mlp.up_proj.weight"] = torch.randn(ffn_dim, n_embd)
            hf_state[f"{p}.mlp.down_proj.weight"] = torch.randn(n_embd, ffn_dim)

        model = ModernLLM(
            vocab_size=vocab,
            n_embd=n_embd,
            n_head=n_head,
            n_kv_head=n_kv_head,
            n_layer=n_layer,
            ffn_dim=ffn_dim,
            block_size=16,
            rope_style="neox",
            tie_embeddings=True,
            qkv_bias=True,
        )
        mapped = map_llama_state_dict(
            hf_state, n_layer=n_layer, tie_embeddings=True, qkv_bias=True
        )
        model.load_state_dict(mapped, strict=True)
        model.eval()
        seq = torch.tensor([[1, 5, 9, 3, 7]], dtype=torch.long)
        with torch.no_grad():
            _, _, past_kvs = model(seq[:, :-1], use_cache=True, pos_offset=0)
            logits_step, _, _ = model(
                seq[:, -1:], past_kvs=past_kvs, use_cache=True, pos_offset=seq.size(1) - 1
            )
            logits_uncached, _ = model(seq)
            self.assertTrue(
                torch.allclose(logits_step[:, -1, :], logits_uncached[:, -1, :], atol=1e-5)
            )

    def test_single_pass_prefill_matches_separate_calls(self) -> None:
        torch.manual_seed(7)
        model = ModernLLM(
            vocab_size=32,
            n_embd=24,
            n_head=6,
            n_kv_head=2,
            n_layer=2,
            ffn_dim=48,
            block_size=16,
            dropout=0.0,
            rope_style="neox",
            tie_embeddings=True,
        )
        model.eval()
        idx = torch.tensor([[2, 9, 4, 15]], dtype=torch.long)

        with torch.no_grad():
            logits_p, _, past_kvs, attn_p = model(
                idx, use_cache=True, pos_offset=0, return_last_attn=True
            )
            attn_ref = model.attention_weights(idx)
            probs_p = model.top_probs_from_logits(logits_p[:, -1, :], temperature=0.8, top_k=5)
            probs_ref = model.next_token_probs(idx, temperature=0.8, top_k=5)

            self.assertEqual(attn_p, attn_ref)
            self.assertEqual([t for t, _ in probs_p], [t for t, _ in probs_ref])
            for (_, p1), (_, p2) in zip(probs_p, probs_ref):
                self.assertAlmostEqual(p1, p2, places=4)

            prefilled_tokens = list(
                model.generate_stream(
                    idx,
                    max_new_tokens=6,
                    temperature=1e-5,
                    prefilled=(logits_p, past_kvs, idx.size(1)),
                )
            )
            direct_tokens = list(
                model.generate_stream(idx, max_new_tokens=6, temperature=1e-5)
            )
            self.assertEqual(prefilled_tokens, direct_tokens)

    def test_bfloat16_meta_load_and_lazy_registry(self) -> None:
        torch.manual_seed(11)
        tok = BPETokenizer.train("hello rainbow world!", vocab_size=264)
        model = ModernLLM(
            vocab_size=tok.vocab_size,
            n_embd=16,
            n_head=4,
            n_kv_head=2,
            n_layer=2,
            ffn_dim=32,
            block_size=16,
            dropout=0.0,
            rope_style="neox",
            tie_embeddings=True,
            qkv_bias=True,
        )
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_path = Path(tmp) / "step10_test_bf16.pt"
            torch.save(
                {
                    "step_name": "Step 10 Test BF16",
                    "model_type": "modern",
                    "config": {
                        "vocab_size": tok.vocab_size,
                        "n_embd": 16,
                        "n_head": 4,
                        "n_kv_head": 2,
                        "n_layer": 2,
                        "ffn_dim": 32,
                        "block_size": 16,
                        "dropout": 0.0,
                        "rope_base": 10000.0,
                        "norm_eps": 1e-6,
                        "rope_style": "neox",
                        "tie_embeddings": True,
                        "qkv_bias": True,
                    },
                    "tokenizer": tok.state_dict(),
                    "model_state_dict": model.to(torch.bfloat16).state_dict(),
                    "metrics": {"stage": "instruct", "chat_mode": True, "params": 1234},
                },
                ckpt_path,
            )

            registry = ModelRegistry(Path(tmp), device="cpu")
            listed = registry.list_models()
            self.assertEqual(len(listed), 1)
            self.assertEqual(listed[0]["id"], "step10_test_bf16.pt")
            self.assertEqual(registry._cache, {})

            loaded, _, _ = load_checkpoint(ckpt_path, device="cpu")
            self.assertEqual(loaded.token_embedding_table.weight.dtype, torch.bfloat16)
            self.assertEqual(loaded.rope_cos.device.type, "cpu")
            self.assertEqual(loaded.rope_sin.device.type, "cpu")
            self.assertIs(loaded.lm_head.weight, loaded.token_embedding_table.weight)

            seq = torch.tensor([[1, 3, 5]], dtype=torch.long)
            with torch.no_grad():
                logits, _, past_kvs, _ = loaded(
                    seq, use_cache=True, pos_offset=0, return_last_attn=True
                )
                self.assertTrue(torch.isfinite(logits).all())
                out = list(
                    loaded.generate_stream(
                        seq, max_new_tokens=4, temperature=0.5, prefilled=(logits, past_kvs, 3)
                    )
                )
                self.assertEqual(len(out), 4)

    def test_last_token_only_and_hybrid_bf16_prefill(self) -> None:
        torch.manual_seed(17)
        model = ModernLLM(
            vocab_size=48,
            n_embd=24,
            n_head=6,
            n_kv_head=2,
            n_layer=2,
            ffn_dim=48,
            block_size=32,
            dropout=0.0,
            rope_style="neox",
            tie_embeddings=True,
            qkv_bias=True,
        ).to(torch.bfloat16)
        model.eval()
        idx = torch.tensor([[3, 7, 11, 2, 19, 5]], dtype=torch.long)

        with torch.no_grad():
            full_logits, _, full_kvs, full_attn = model(
                idx, use_cache=True, pos_offset=0, return_last_attn=True, last_token_only=False
            )
            last_logits, _, last_kvs, last_attn = model(
                idx, use_cache=True, pos_offset=0, return_last_attn=True, last_token_only=True
            )
            self.assertEqual(full_logits.shape, (1, idx.size(1), 48))
            self.assertEqual(last_logits.shape, (1, 1, 48))
            self.assertTrue(
                torch.allclose(full_logits[:, -1:, :].float(), last_logits.float(), atol=1e-5)
            )
            self.assertEqual(full_attn, last_attn)
            for (fk, fv), (lk, lv) in zip(full_kvs, last_kvs):
                self.assertTrue(torch.equal(fk, lk))
                self.assertTrue(torch.equal(fv, lv))

            toks_prefilled = list(
                model.generate_stream(
                    idx, max_new_tokens=5, temperature=1e-5, prefilled=(last_logits, last_kvs, 6)
                )
            )
            toks_direct = list(model.generate_stream(idx, max_new_tokens=5, temperature=1e-5))
            self.assertEqual(toks_prefilled, toks_direct)

    def test_prefix_kv_cache_reuse_matches_fresh_prefill(self) -> None:
        torch.manual_seed(23)
        model = ModernLLM(
            vocab_size=48,
            n_embd=24,
            n_head=6,
            n_kv_head=2,
            n_layer=2,
            ffn_dim=48,
            block_size=32,
            dropout=0.0,
            rope_style="neox",
            tie_embeddings=True,
            qkv_bias=True,
        )
        model.eval()
        registry = ModelRegistry(Path("checkpoints"), device="cpu")

        turn1_ids = [1, 5, 9, 12, 4]
        idx1 = torch.tensor([turn1_ids], dtype=torch.long)
        kv_out: dict = {}
        with torch.no_grad():
            p_logits1, _, p_kvs1, _ = model(
                idx1, use_cache=True, pos_offset=0, return_last_attn=True, last_token_only=True
            )
            gen1 = list(
                model.generate_stream(
                    idx1,
                    max_new_tokens=4,
                    temperature=1e-5,
                    prefilled=(p_logits1, p_kvs1, len(turn1_ids)),
                    cache_out=kv_out,
                )
            )
        registry.set_prefix_cache("m1.pt", kv_out["token_ids"], kv_out["past_kvs"])

        # Simulate Turn 2 sharing turn1_ids + first 3 generated tokens plus new user turn tokens.
        turn2_ids = turn1_ids + gen1[:3] + [20, 21, 22, 23]
        common_len, reused_kvs = registry.get_prefix_cache("m1.pt", turn2_ids)
        self.assertEqual(common_len, len(turn1_ids) + 3)
        self.assertIsNotNone(reused_kvs)

        idx2 = torch.tensor([turn2_ids], dtype=torch.long)
        with torch.no_grad():
            reused_logits, _, _, reused_attn = model(
                idx2[:, common_len:],
                past_kvs=reused_kvs,
                use_cache=True,
                pos_offset=common_len,
                return_last_attn=True,
                last_token_only=True,
            )
            fresh_logits, _, _, fresh_attn = model(
                idx2,
                use_cache=True,
                pos_offset=0,
                return_last_attn=True,
                last_token_only=True,
            )

        self.assertTrue(
            torch.allclose(reused_logits[:, -1, :], fresh_logits[:, -1, :], atol=1e-4)
        )
        self.assertEqual(len(reused_attn["avg"]), len(turn2_ids))
        for a, b in zip(reused_attn["avg"], fresh_attn["avg"]):
            self.assertAlmostEqual(a, b, places=3)

    def test_resolve_device_auto_and_cpu(self) -> None:
        self.assertEqual(resolve_device("cpu"), "cpu")
        expected_auto = "cuda" if torch.cuda.is_available() else "cpu"
        self.assertEqual(resolve_device("auto"), expected_auto)

    def test_load_hf_state_dict_sharded_index(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp)
            shard1 = {"model.embed_tokens.weight": torch.randn(8, 4)}
            shard2 = {"model.norm.weight": torch.ones(4)}
            p1 = cache_dir / "model-00001-of-00002.safetensors"
            p2 = cache_dir / "model-00002-of-00002.safetensors"
            p1.write_bytes(b"shard1")
            p2.write_bytes(b"shard2")
            (cache_dir / "model.safetensors.index.json").write_text(
                json.dumps(
                    {
                        "weight_map": {
                            "model.embed_tokens.weight": "model-00001-of-00002.safetensors",
                            "model.norm.weight": "model-00002-of-00002.safetensors",
                        }
                    }
                ),
                encoding="utf-8",
            )
            fake_shards = {str(p1): shard1, str(p2): shard2}
            with patch("src.import_hf.load_file", side_effect=lambda p: fake_shards[p]):
                loaded = load_hf_state_dict("org/dummy", cache_dir)
            self.assertIn("model.embed_tokens.weight", loaded)
            self.assertIn("model.norm.weight", loaded)
            self.assertTrue(
                torch.equal(loaded["model.embed_tokens.weight"], shard1["model.embed_tokens.weight"])
            )
            self.assertTrue(torch.equal(loaded["model.norm.weight"], shard2["model.norm.weight"]))


if __name__ == "__main__":
    unittest.main()
