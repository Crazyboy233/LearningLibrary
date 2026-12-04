---
id: tensorflow
title: TensorFlow
desc: 从张量、计算图到 Serving / Lite / JS 的全链路框架组成
badge: 框架
kind: page
order: 2
---

# TensorFlow

```
TensorFlow 框架
│
├── 数据层
│    └── Tensor (张量)
│
├── 执行层
│    ├── Computation Graph (计算图)
│    ├── Ops (算子库)
│    └── 自动微分 Autodiff
│
├── 训练层
│    ├── Optimizers (优化器)
│    ├── Loss Function (损失函数)
│    └── tf.GradientTape (梯度记录)
│
├── API 层
│    ├── tf.keras (高层建模)
│    └── 低层 API (Variable, Graph)
│
├── 分布式 & 加速
│    ├── GPU/TPU 支持
│    └── tf.distribute.Strategy
│
└── 部署层
     ├── TensorFlow Serving
     ├── TensorFlow Lite
     └── TensorFlow.js

```



### 1、框架组成



#### 1. **Tensor（张量）**

- 核心数据结构，相当于“多维数组”。
- 用来存储神经网络的输入、输出、权重、梯度等。
- 类似于 PyTorch 里的 `torch.Tensor` 或 Numpy 的 `ndarray`。

------

#### 2. **Computation Graph（计算图）**

- 表示计算过程的抽象结构。
- 节点（Node）：一个运算（比如矩阵乘法、卷积）。
- 边（Edge）：数据依赖关系（张量在算子之间流动）。
- 优点：方便做自动微分、优化、跨设备执行。

> 早期的 TensorFlow (1.x) 强调静态图，TensorFlow 2.x 改为动态图（Eager Execution），更接近 PyTorch。

------

#### 3. **Ops（算子库）**

- “算子”就是基本运算的封装。
- 包括：矩阵乘法、卷积、激活函数、池化、损失函数等。
- 底层由 C++/CUDA 实现，能在 CPU/GPU/TPU 上高效运行。

------

#### 4. **自动微分（Autodiff）**

- 反向传播的引擎。
- 在计算图上应用链式法则，自动生成梯度。
- 用户只要定义 forward，框架自动给出 backward。

------

#### 5. **优化器（Optimizers）**

- 负责根据梯度更新参数。
- 常见的：SGD、Adam、RMSProp。
- TensorFlow 提供了 `tf.keras.optimizers` 模块。

------

#### 6. **模型构建 API**

- **低层 API**：`tf.Variable`、`tf.GradientTape`，适合科研或自定义算子。
- **高层 API**：`tf.keras`，提供 `Sequential`、`Model`、`Layer`，类似乐高积木。

------

#### 7. **分布式训练（Distributed Strategy）**

- 大模型训练必须多卡、多机。
- TensorFlow 提供 `tf.distribute.Strategy`：
    - **MirroredStrategy**：多 GPU 数据并行。
    - **MultiWorkerMirroredStrategy**：多机多卡。
    - **TPU Strategy**：跑在 TPU 上。

------

#### 8. **Serving & 部署**

- **TensorFlow Serving**：推理服务框架。
- **TensorFlow Lite (TFLite)**：轻量化，部署到手机/IoT。
- **TensorFlow.js**：跑在浏览器。

---
