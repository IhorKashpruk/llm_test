# Mini-LLM From Scratch

Build your own LLM step by step — from a tiny Bigram baseline up to a modern Transformer assistant — with a local ChatGPT/Claude/Gemini-style Web UI from **Step 1** and a Google Colab training setup for larger models later.

---

## Roadmap & Progress Checklist

### Already Implemented (Foundation)
- [x] **Local Web Chat UI** (`server.py`, `web/index.html`) — streaming token output (SSE), checkpoint switcher, temperature & max-tokens controls, and live next-token probability inspector
- [x] **Google Colab Notebook** (`notebooks/colab_train.ipynb`) — GPU training workflow to generate `.pt` checkpoints and load them locally

### Phase 1: Foundations — Next-Token Prediction
- [x] **Step 1 — Project Setup & Bigram Language Model**
  - Character tokenizer (`src/tokenizer.py`), Bigram embedding lookup model (`src/model.py`), training loop (`src/train.py`) on TinyShakespeare
  - Checkpoints: `step1_bigram_untrained.pt`, `step1_bigram_trained.pt`
- [x] **Step 2 — Self-Attention from Scratch**
  - Scaled dot-product attention ($Q, K, V$), causal masking, and Multi-Head Attention (`MultiHeadCausalAttention`, `AttentionLanguageModel` in `src/model.py`)
  - Unit tests for causal masking + zero future gradients (`tests/test_attention.py`) + live **Attention Weights** inspector in the Web UI
  - Checkpoints: `step2_attention_untrained.pt`, `step2_attention_trained.pt`
- [x] **Step 3 — Full GPT-Style Transformer (Pre-training v1)**
  - Residual connections, LayerNorm, GELU MLP blocks (`FeedForward`, `TransformerBlock`, `MiniGPT`), positional embeddings, LR warmup + cosine decay, and Top-K / Top-P sampling (`filter_logits`)
  - Checkpoints: `step3_minigpt_untrained.pt`, `step3_minigpt_trained.pt`

### Phase 2: Modern LLM Upgrades (Llama / Gemini / Claude Style)
- [x] **Step 4 — Byte-Pair Encoding (BPE) Tokenizer**
  - Lossless byte-level subword BPE tokenizer from scratch (`BPETokenizer` in `src/tokenizer.py`) with special chat tokens (`<|system|>`, `<|user|>`, `<|assistant|>`, `<|eos|>`)
  - Unit tests (`tests/test_bpe.py`) + Web UI subword token display & incremental UTF-8 streaming
  - Checkpoints: `step4_bpe_minigpt_untrained.pt`, `step4_bpe_minigpt_trained.pt` (`1.95` chars/token)
- [x] **Step 5 — Modern Architecture & Fast Inference**
  - Upgraded to **RMSNorm**, **RoPE** (Rotary Positional Embeddings), **SwiGLU** (`ModernLLM`), and **KV Caching** (`use_cache=True` incremental decoding, `1.67x` faster on 60-token CPU generation)
  - Unit tests (`tests/test_modern.py`) + Web UI `tok/s` speed readout
  - Checkpoints: `step5_modern_untrained.pt`, `step5_modern_trained.pt` (`2.66` train / `3.02` val loss)
- [x] **Step 6 — Mini Pre-training on Real English**
  - Pre-trained `ModernLLM` on **TinyStories** (`data/tinystories.txt`) with gradient accumulation (`--grad-accum-steps`), mixed precision (`--precision auto`), perplexity tracking, and `<|eos|>` story stopping
  - Unit tests (`tests/test_pretrain.py`) + Web UI `Val PPL` stat & TinyStories prompt button
  - Checkpoints: `step6_tinystories_untrained.pt` (`518.69` PPL), `step6_tinystories_base.pt` (`2.28` val loss / `9.8` PPL, `2.39` chars/token)

### Phase 3: Turning a Base Model into an Assistant
- [x] **Step 7 — Supervised Fine-Tuning (SFT)**
  - Role-tagged chat templates (`<|system|>`, `<|user|>`, `<|assistant|>`, `<|eos|>` in `src/chat_format.py`), curated `192`-conversation dataset (`src/sft_data.py`), and assistant-only loss masking (`ignore_index=-100` in `src/sft.py`)
  - Unit tests (`tests/test_sft.py`) + Web UI Chat mode replies & assistant prompt chips
  - Checkpoint: `step7_sft_assistant.pt` (`4.95 -> 2.12` SFT val loss, `141.49 -> 8.34` PPL)
- [x] **Step 8 — Alignment with DPO (Direct Preference Optimization)**
  - From-scratch DPO + NLL anchor loss (`sequence_logprobs_and_nll`, `dpo_loss` in `src/dpo.py`) with frozen reference model on `80` `(prompt, chosen, rejected)` preference pairs (`src/dpo_data.py`)
  - Unit tests (`tests/test_dpo.py`) + Web UI `Pref Acc` stat & aligned DPO mode
  - Checkpoint: `step8_dpo_assistant.pt` (`0.6931 -> 0.5276` val DPO loss, `75%` val pref accuracy, `+0.591` margin at best step `80`)
- [x] **Step 9 — Full Assistant Web Chat Upgrade**
  - Multi-turn conversation history (`build_chat_prompt_ids` in `src/chat_format.py`), live **Context Window** meter (`<progress>` + turns kept/dropped), editable **System Prompt**, and side-by-side **Compare** tab (`POST /api/compare`) for Base vs. SFT vs. DPO
  - Unit tests (`tests/test_chat_app.py`) + accessible tabbed Web UI (`web/index.html`)

### Phase 4: Scaling & Real Capabilities
- [x] **Step 10 — GQA, QKV Bias, Weight Tying, Repetition Penalty & Open Weights (`Qwen2.5-0.5B`)**
  - Upgraded `ModernLLM` (`src/model.py`) with **Grouped-Query Attention (GQA)**, **`qkv_bias`**, **NeoX RoPE**, **Weight Tying**, `F.scaled_dot_product_attention`, and **Repetition Penalty**
  - Added `HFTokenizerWrapper` (`src/tokenizer.py`), **ChatML** formatting (`src/chat_format.py`), and `src/import_hf.py` mapping HuggingFace `.safetensors` weights strictly into our own `ModernLLM` (no `transformers` wrapper)
  - Unit tests (`tests/test_step10_gqa.py`) + Web UI **Repetition Penalty** slider
  - Checkpoint: `step10_qwen25_05b.pt` (`494,032,768` params, `14Q/2KV` GQA, `24` layers, `2048` context, `18T` pre-training tokens)
- [ ] **Step 11 — LoRA Fine-Tuning from Scratch**
  - Low-Rank Adaptation (`W + A @ B`) to fine-tune 135M+ models efficiently on Colab or local CPU
- [ ] **Step 12 — Tool Calling & RAG**
  - Exact Python calculator tool execution and local document retrieval inside the Web Chat UI

---

## Checkpoints & Milestones

Every training run saves self-contained `.pt` checkpoints (weights + tokenizer + metrics) into `checkpoints/`. Drop any checkpoint from local training or Google Colab into `checkpoints/` and click **Refresh** in the Web UI sidebar.

| Checkpoint | Step | Status | Notes |
| --- | --- | --- | --- |
| `checkpoints/step1_bigram_untrained.pt` | Step 1 | Implemented | Baseline random weights (~`4.76` val loss) |
| `checkpoints/step1_bigram_trained.pt` | Step 1 | Implemented | Trained 3,000 steps on TinyShakespeare (~`2.48` val loss) |
| `checkpoints/step2_attention_untrained.pt` | Step 2 | Implemented | Untrained 4-head causal attention (~`4.17` val loss) |
| `checkpoints/step2_attention_trained.pt` | Step 2 | Implemented | Trained 2,500 steps on TinyShakespeare (`2.05` train / `2.14` val loss) |
| `checkpoints/step3_minigpt_untrained.pt` | Step 3 | Implemented | Untrained 3-layer MiniGPT (`~4.19` val loss, `161,985` params) |
| `checkpoints/step3_minigpt_trained.pt` | Step 3 | Implemented | Trained 2,000 steps on TinyShakespeare (`1.78` train / `1.91` val loss) |
| `checkpoints/step4_bpe_minigpt_untrained.pt` | Step 4 | Implemented | Untrained BPE MiniGPT (`vocab_size=512`, `~6.25` val loss, `219,648` params) |
| `checkpoints/step4_bpe_minigpt_trained.pt` | Step 4 | Implemented | Trained 2,000 steps with BPE (`1.95` chars/token, `3.02` train / `3.33` val loss; per-token loss is on a 512-token scale vs. 65-char) |
| `checkpoints/step5_modern_untrained.pt` | Step 5 | Implemented | Untrained ModernLLM (RMSNorm/RoPE/SwiGLU, `~6.25` val loss, `216,512` params) |
| `checkpoints/step5_modern_trained.pt` | Step 5 | Implemented | Trained 2,000 steps with BPE (`2.66` train / `3.02` val loss; `1.67x` KV-cache speedup) |
| `checkpoints/step6_tinystories_untrained.pt` | Step 6 | Implemented | Untrained TinyStories ModernLLM (`~6.25` val loss / `518.69` PPL) |
| `checkpoints/step6_tinystories_base.pt` | Step 6 | Implemented | Pre-trained 1,500 steps on TinyStories (`2.21` train / `2.28` val loss, `9.8` val PPL, `2.39` chars/token) |
| `checkpoints/step7_sft_assistant.pt` | Step 7 | Implemented | SFT fine-tuned 600 steps on `192` chat examples (`0.26` train / `2.12` val loss, `8.34` PPL, Chat mode) |
| `checkpoints/step8_dpo_assistant.pt` | Step 8 | Implemented | DPO + NLL anchor (`sft_weight=0.5`, best step `80`: `0.16` train / `0.53` val DPO loss, `75%` val pref acc, `+0.59` margin) |
| `checkpoints/step10_qwen25_05b.pt` | Step 10 | Implemented | `Qwen2.5-0.5B-Instruct` mapped strictly into our `ModernLLM` (`494M` params, `14Q/2KV` GQA, `2048` ctx, ChatML) |

---

## Project Layout

```text
llm_test/
├── data/                    # Training datasets (TinyShakespeare, etc.)
├── checkpoints/             # Saved .pt checkpoints (local or from Colab)
├── notebooks/
│   └── colab_train.ipynb    # GPU training notebook for Google Colab
├── src/
│   ├── tokenizer.py         # Step 1: CharTokenizer -> Step 4: BPETokenizer
│   ├── model.py             # Steps 1-5: Bigram -> Attention -> MiniGPT -> ModernLLM
│   ├── train.py             # Pre-training loop (grad accum, mixed precision, perplexity)
│   ├── chat_format.py       # Step 7: Role-tagged chat formatter & loss masking
│   ├── sft_data.py          # Step 7: Conversational SFT dataset builder/loader
│   ├── sft.py               # Step 7: Supervised Fine-Tuning loop
│   ├── dpo_data.py          # Step 8: Preference triple dataset builder/loader
│   ├── dpo.py               # Step 8: DPO + NLL anchor alignment loop
│   └── import_hf.py         # Step 10: HuggingFace safetensors -> ModernLLM importer
├── tests/
│   ├── test_attention.py    # Causal masking & checkpoint unit tests
│   ├── test_gpt.py          # MiniGPT, Top-K/Top-P & LR schedule unit tests
│   ├── test_bpe.py          # Byte-level BPE & special token unit tests
│   ├── test_modern.py       # RMSNorm, RoPE, SwiGLU & KV-cache exactness tests
│   ├── test_pretrain.py     # Gradient accumulation, perplexity & EOS unit tests
│   ├── test_sft.py          # Chat template & assistant-only loss masking tests
│   ├── test_dpo.py          # DPO loss, NLL anchor & preference masking tests
│   ├── test_chat_app.py     # Multi-turn history truncation & system prompt tests
│   └── test_step10_gqa.py   # GQA, NeoX RoPE, weight tying & Llama mapping tests
├── web/
│   └── index.html           # Dark-mode Web Chat UI (Chat + Compare tabs)
├── server.py                # Local HTTP + SSE streaming server
└── requirements.txt
```

---

## Quickstart (Local)

1. **Train or fine-tune any step locally** (saves checkpoints into `checkpoints/`):
   ```powershell
   .\.venv\Scripts\python.exe -m src.train --model bigram
   .\.venv\Scripts\python.exe -m src.train --model attention --steps 2500
   .\.venv\Scripts\python.exe -m src.train --model gpt --steps 2000
   .\.venv\Scripts\python.exe -m src.train --model gpt --tokenizer bpe --vocab-size 512 --steps 2000
   .\.venv\Scripts\python.exe -m src.train --model modern --tokenizer bpe --vocab-size 512 --steps 2000
   .\.venv\Scripts\python.exe -m src.train --model modern --dataset tinystories --tokenizer bpe --vocab-size 512 --max-chars 2000000 --batch-size 16 --grad-accum-steps 2 --steps 1500
   .\.venv\Scripts\python.exe -m src.sft --base checkpoints/step6_tinystories_base.pt --steps 600
   .\.venv\Scripts\python.exe -m src.dpo --sft checkpoints/step7_sft_assistant.pt --steps 120
   .\.venv\Scripts\python.exe -m src.import_hf --repo Qwen/Qwen2.5-0.5B-Instruct --out checkpoints/step10_qwen25_05b.pt
   ```

2. **Run Unit Tests**:
   ```powershell
   .\.venv\Scripts\python.exe -m unittest discover -s tests -v
   ```

3. **Start the Web Chat UI**:
   ```powershell
   .\.venv\Scripts\python.exe server.py
   ```
   Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser:
   - **Chat tab:** Multi-turn conversation memory (in SFT/DPO Chat mode), editable **System Prompt**, live **Context Window** token/turn meter, **Next-Token Probabilities**, and per-head **Attention Weights**.
   - **Compare tab:** Run up to 4 checkpoints side by side (e.g., Base vs. SFT vs. DPO) on the same prompt.

---

## Training on Google Colab (for Later / Larger Models)

1. Open [notebooks/colab_train.ipynb](notebooks/colab_train.ipynb) in Google Colab and switch to a GPU runtime (**Runtime -> Change runtime type**).
2. Run training (`!python -m src.train ...`).
3. Download the generated `.pt` checkpoint and place it in your local `checkpoints/` folder.
4. Click **Refresh** in the Web UI sidebar — the new checkpoint appears automatically without restarting `server.py`.
