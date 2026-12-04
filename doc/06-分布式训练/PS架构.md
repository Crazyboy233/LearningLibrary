---
id: ps-arch
title: PS 架构
desc: 参数服务器范式：ps、Worker、梯度延迟（lag）与 checkpoint
badge: 架构
kind: term
order: 3
---

# PS 架构

## ps/PS

一般是指 **参数服务器。**

- **什么是 Parameter Server (PS)**：在分布式训练里，参数服务器是一种经典架构。

    - **Worker节点**：负责前向/反向，算梯度。
    - **PS 节点**：负责存储全局参数，接收梯度并更新，再把最新参数发回给 worker。

    这种模式在早期的 **大规模推荐系统 / embedding 模型** 里特别常见，因为 embedding 表可能有几十亿条，放不下单卡，需要分布式存储和更新。

- **ps 目录通常包含的内容**：

    1. **通信层**
        - 定义 RPC 或 RPC-like 接口（push/pull 参数、拉取梯度、参数广播）。
        - 可能有 gRPC、ZMQ、MPI、RDMA 等实现。
    2. **参数存储**
        - 大量参数表（尤其是 embedding），可能是哈希表、分块数组。
        - 提供接口：`Pull(keys)` 拉参数，`Push(keys, grads)` 更新参数。
    3. **优化器逻辑（服务端版本）**
        - 在 PS 上实现的 SGD/Adam/FTRL 等优化器。
        - worker 只传梯度，优化完全在 PS 上完成。
    4. **一致性/调度策略**
        - 同步模式（同步 SGD）：所有 worker 算完梯度再一起更新。
        - 异步模式（async SGD）：worker 直接 push，PS 异步更新。
        - 半同步（bounded staleness）：允许一定延迟。
    5. **分布式管理**
        - 参数分片（shard），不同 PS 进程各存一部分参数。
        - 路由逻辑（某个 key 属于哪台 PS）。

> 在早期的 TensorFlow 1.x 就有 ps 角色，后来逐渐淡出，被AllReduce/NCCL ring-based 替代。

---

## Worker

**Worker = 执行训练任务的进程/角色**。Worker 最常见的就是使用一个独立进程表示。

> 哪怕有多个worker，step也是同步训练的。多机多卡的分布式训练里，**一个 step 是所有 worker 协同完成的**，也就是说 step 是一个全局的概念。

它负责：

- 拿数据（batch）
- 前向计算 (forward)
- 反向传播 (backward)
- 产生梯度 (gradients)
- 把梯度交给参数服务器（PS）或者做 Allreduce

> **AllReduce 就是分布式系统里“大家算完各自的一份，然后合起来，再让每个人都有最终结果”的高效算法**。

Worker 本身并不一定存储全局参数，而是**用参数、算梯度、推回去**。

---

## lag（延迟）

​	**lag** 在深度学习/分布式训练框架语境下，确实通常就是 **延迟 (latency, delay)** 的意思。

- **训练里的梯度延迟（gradient lag / staleness）**

    - 在 **异步参数服务器 (async PS)** 模式下，不同 worker 速度不一样。
    - 有的 worker 已经 push 新梯度，有的 worker 还在用旧参数。
    - 这会导致 **梯度延迟 (lag)**：模型在更新时用的不是最新的全局参数，而是落后若干 step 的版本。
    - 相关概念：**stale gradient**。

    👉 在论文里经常看到 *“lag of k steps”*，就是参数延迟了 k 个迭代才更新上去。

- **系统通信/计算延迟 (system lag)**

    - 分布式训练时，通信（allreduce / remote_gsu）需要时间。
    - 如果通信没和计算 overlap，就会出现 **同步等待的 lag**。
    - 类似：某个 GPU 算完了，却要等别的 GPU → 训练整体卡住。

- **数据管道的延迟 (data lag)**

    - 数据读取/预处理速度跟不上训练速度，GPU 等不到 batch。
    - 这时也叫 lag（数据延迟）。
    - 解决方法：多线程/异步加载，或者 `mio/shuffle2` 优化。

---

## ckpt/checkpoint

在深度学习框架语境里，**`ckpt` = checkpoint（检查点）** 的缩写。它指的是：

👉 **在训练过程中，把模型的参数（weights）、优化器状态、甚至训练进度保存到磁盘的文件**。

> 总结：一个文件

1. **为什么要有 ckpt**
    - **断点续训**：训练几天的模型，不能因为断电/进程挂了就从头来；从最近的 ckpt 继续训练。
    - **持久化模型**：把某一时刻的参数保存下来，用于推理/部署。
    - **回溯/对比**：保存不同阶段的 ckpt，可以比较效果。
2. **ckpt 文件里一般包含什么**
    - **模型参数（weights）**：神经网络各层的权重矩阵、偏置。
    - **优化器状态（optimizer states）**：如 Adam 的动量项 (m, v)。
    - **训练进度信息**：当前 epoch、step，方便恢复训练。
    - **其他元信息**：随机数种子、配置。​

---
