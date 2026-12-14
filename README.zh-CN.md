# Questra

[English](README.md)

Questra 是一个关于大模型架构与训练的研究项目。本仓库包含 Self–World 架构（v0.4）的参考实现，以及在它之上的训练与采样代码。

## 概述

Self–World 是一个解码器，有两条内容流和一条独立的预测流：

- **World**：输入，以及模型已经输出的全部内容，包括系统和用户消息、工具调用与结果、模型自己的回复。
- **Self**：模型生成、但不对外输出的 token。
- **G**：预测流。每个生成步读取 Self 和 World，预测下一个 token。

模型通过生成两个切换 token（`<|to_self|>`、`<|to_world|>`）之一，决定生成的 token 进入哪条流。Self 里写什么、什么时候写，由训练学出来，架构不做规定。

模型从预训练好的解码器（目前是 Qwen3）出发继续训练。所有新增路径的门控都从零开始，所以第 0 步时模型逐层算出的结果与底座模型完全相同。

## 架构

![Self–World v0.4](docs/figures/architecture.png)

每一层计算三部分：

- **World 流**：对 World 做因果自注意力，再经过 FFN。World 不读 Self，所以它的表示与底座解码器相同。
- **Self 流**：对 Self 做自注意力，再读取每个 Self token 产生时已有的 World，再经过 FFN。
- **预测流 G**：(1) 读 Self；(2) 读 World，Query 由 (1) 的结果构造；(3) 更新并读取一个跨生成步传递的递推状态（Gated DeltaNet）；(4) FFN。最后一层之后由 LM Head 输出下一个 token。

其他细节：

- Self 和 World 各有自己的 KV 缓存和位置编号，RoPE 在各自流内计算。每层每条流的 KV 只编码一次，内容流和 G 都从中读取。
- 所有流共用主干权重（注意力投影和 FFN）。递推状态有自己的 q/k/v 投影。
- 可见性按事件时间判定：一个 token 只能读到它产生时已经存在的内容。除 World→World 外，每条注意力路径还会加上一个按事件距离学习的偏置。
- 两条跨流读取（G→Self、Self→World）带有随当前输入变化的逐头门控，以及 Query、输出投影上可选的低秩增量。
- 编辑一条流只重算这条流从编辑处往后的部分。World 的 KV 是缓存，可以由文本重建；Self 的 KV 和递推状态属于会话状态。
- 训练时整段序列并行计算，结果与逐步生成一致。

## 训练与评测

![训练与评测体系](docs/figures/system.png)

模型在一个循环里训练和评测：

- **数据管线**：构建通用文本语料和冷启动示范，并按事件顺序打包成双流训练格式。
- **训练与采样引擎**：训练和采样用同一个引擎，因为全文本训练时，模型要在阅读文档的过程中采样自己的 Self 段。
- **评测与 RL 平台**：在隔离沙箱中运行模型和 agent harness，判分，并记录完整轨迹供之后训练使用。

训练、采样和推理用的是同一份模型实现。本仓库目前包含模型、训练、采样和评测代码；数据管线和平台暂未放入。

## 仓库结构

```text
src/
  questra_core/        模型、token 协议、事件状态机、算子
  questra_training/    训练循环、整窗打包、损失与指标
  questra_sampling/    采样引擎
  questra_evaluation/  参考检查，包括与 Qwen3 的第 0 步等价检查
  questra_data/        上面代码用到的常量、分词工具和数据校验
tests/                 单元测试与参考测试
fixtures/              测试用的小型合成数据
locks/                 底座模型（Qwen3-1.7B-Base）的固定元数据
data_local/            测试用的纯文本分词器
docs/figures/
```

`data_local/` 中的分词器由 Qwen3 的分词器派生，Qwen3 以 Apache-2.0 协议发布。

## 运行

需要 Python 3.12 和 [uv](https://docs.astral.sh/uv/)。

```bash
uv sync
uv run pytest
```

需要 GPU 的测试在 CPU 上会跳过。在 CUDA 上使用 Triton 和 Gated DeltaNet 算子：

```bash
uv sync --extra cuda
```

## 路线

- **阶段 1**：在 Qwen3-1.7B 上验证架构可行，完整跑通一遍全文本训练、SFT、RL，同时建好训练与评测基础设施。
- **阶段 2**：更大的底座模型、更大规模的 RL、更长的多步任务。

## 许可证

[Apache License 2.0](LICENSE)
