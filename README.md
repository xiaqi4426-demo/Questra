# Questra

[中文说明](README.zh-CN.md)

Questra is a research project on language-model architecture and training. This repository contains the reference implementation of the Self–World architecture (v0.4), together with the training and sampling code built on it.

## Overview

Self–World is a decoder with two content streams and a separate prediction stream:

- **World** holds the input and everything the model has already output: system and user messages, tool calls and results, and the model's own replies.
- **Self** holds tokens the model generates but does not output.
- **G** is the prediction stream. At every generation step it reads Self and World and predicts the next token.

The model chooses which stream a generated token goes into by emitting one of two switch tokens, `<|to_self|>` and `<|to_world|>`. What to write into Self, and when, is learned in training; the architecture does not prescribe it.

The model starts from a pretrained decoder (currently Qwen3) and is trained further. Every new path starts with a zero-initialized gate, so at step 0 the model computes exactly what the base model computes, layer by layer.

## Architecture

![Self–World v0.4](docs/figures/architecture.png)

Each layer computes three things:

- **World stream.** Causal self-attention over World, then an FFN. World never reads Self, so its representations are the same as the base decoder's.
- **Self stream.** Self-attention over Self, then attention over the World tokens that existed when each Self token was produced, then an FFN.
- **Prediction stream G.** (1) Attend to Self. (2) Attend to World, with the query built from the result of (1). (3) Update and read a recurrent state carried across generation steps (Gated DeltaNet). (4) An FFN. After the last layer, the LM head produces the next token.

Further details:

- Self and World each have their own KV cache and their own positions; RoPE is applied within each stream. Each layer encodes the KV of a stream once, and both the content streams and G read from it.
- All streams share the backbone weights (attention projections and FFN). The recurrent state has its own q/k/v projections.
- Visibility follows event time: a token can only read content that already existed when it was produced. Every attention path except World→World also adds a learned bias based on event distance.
- The two cross-stream reads, G→Self and Self→World, have per-head gates that depend on the current input, and optional low-rank adapters on their query and output projections.
- Editing one stream recomputes only that stream, from the edit point onward. World KV is a cache that can be rebuilt from text; Self KV and the recurrent state belong to the session.
- Training runs over a whole sequence in parallel, and gives the same result as step-by-step generation.

## Training and evaluation

![Training and evaluation system](docs/figures/system.png)

The model is trained and evaluated in a loop:

- **Data pipeline.** Builds the general text corpus and the cold-start demonstrations, and packs them into the two-stream training format in event order.
- **Training and sampling engine.** One engine does both, because in full-text training the model samples its own Self segments while it reads a document.
- **Evaluation and RL platform.** Runs the model together with an agent harness in isolated sandboxes, grades the results, and records full trajectories for later training.

Training, sampling and inference all use the same model implementation. This repository currently contains the model, training, sampling and evaluation code; the data pipeline and the platform are not included yet.

## Repository layout

```text
src/
  questra_core/        model, token protocol, event state machine, kernels
  questra_training/    training loop, packed windows, losses and metrics
  questra_sampling/    sampling engine
  questra_evaluation/  reference checks, including step-0 equivalence with Qwen3
  questra_data/        constants, tokenizer helpers and dataset validation used by the code above
tests/                 unit and reference tests
fixtures/              small synthetic datasets used by the tests
locks/                 pinned base-model metadata (Qwen3-1.7B-Base)
data_local/            plain tokenizer used by the tests
docs/figures/
```

The plain tokenizer in `data_local/` is derived from the Qwen3 tokenizer, which is released under Apache-2.0.

## Getting started

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest
```

Tests that need a GPU are skipped on CPU. For the Triton and Gated DeltaNet kernels on CUDA:

```bash
uv sync --extra cuda
```

## Roadmap

- **Stage 1.** On Qwen3-1.7B, check that the architecture works and run the whole pipeline once: full-text training, then SFT, then RL. Build the training and evaluation infrastructure along the way.
- **Stage 2.** A larger base model, larger-scale RL, and longer multi-step tasks.

## License

[Apache License 2.0](LICENSE)
