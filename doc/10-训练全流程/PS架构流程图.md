---
id: training-flow
title: PS 架构更新参数流程
desc: 参数服务器与 Worker 的 Pull / Push 协同，以及单节点前向反向计算的每一步
badge: 流程图
kind: page
order: 2
---

# PS 架构更新参数流程
```mermaid
flowchart TB
    %% 定义节点样式
    subgraph PS集群[参数服务器集群 PS Cluster]
        direction TB
        PS1[PS Node 1<br/>存储参数分片1]
        PS2[PS Node 2<br/>存储参数分片2]
        PS3[PS Node 3<br/>存储参数分片3]
        PS_Mgr[PS Manager<br/>参数分片管理/同步]
        PS1 --- PS_Mgr
        PS2 --- PS_Mgr
        PS3 --- PS_Mgr
    end

    subgraph Worker集群[计算节点集群 Worker Cluster]
        direction TB
        Worker1[Worker Node 1<br/>计算分片1]
        Worker2[Worker Node 2<br/>计算分片2]
        Worker3[Worker Node 3<br/>计算分片3]
        Worker_Mgr[Worker Manager<br/>任务分配/数据分片]
        Worker1 --- Worker_Mgr
        Worker2 --- Worker_Mgr
        Worker3 --- Worker_Mgr
    end

    subgraph Data[训练数据集]
        Data_Split[数据分片<br/>按Worker数量拆分]
    end

    %% 核心流程（循环迭代直到收敛）
    Start[训练开始<br/>初始化模型参数] --> PS_Mgr
    PS_Mgr -->|初始化参数分片| PS1 & PS2 & PS3
    Data -->|1. 分配数据分片| Data_Split
    Data_Split -->|推送至对应Worker| Worker1 & Worker2 & Worker3

    %% Worker通用流程（以Worker1为例，Worker2/3流程完全一致）
    Worker1 -->|2. Pull：拉取对应参数分片| PS1 & PS2 & PS3
    PS1 & PS2 & PS3 -->|返回当前参数weight| Worker1
    
    Worker1 -->|3. 前向传播 Forward| W1_Forward[计算批次输出y_pred<br/>计算Loss]
    W1_Forward -->|4. 反向传播 Backward| W1_Backward[计算参数梯度grad]
    W1_Backward -->|5. 本地参数更新 Update| W1_Update[weight = weight - lr*grad]
    W1_Update -->|6. Push：推送更新后的参数分片| PS1 & PS2 & PS3
    
    %% Worker2/3 同步流程
    Worker2 -->|2. Pull：拉取参数分片| PS1 & PS2 & PS3
    PS1 & PS2 & PS3 -->|返回参数| Worker2
    Worker2 --> W2_Forward[Forward] --> W2_Backward[Backward] --> W2_Update[Update] -->|6. Push| PS1 & PS2 & PS3
    
    Worker3 -->|2. Pull：拉取参数分片| PS1 & PS2 & PS3
    PS1 & PS2 & PS3 -->|返回参数| Worker3
    Worker3 --> W3_Forward[Forward] --> W3_Backward[Backward] --> W3_Update[Update] -->|6. Push| PS1 & PS2 & PS3

    %% PS集群参数聚合与同步
    PS1 & PS2 & PS3 -->|7. 聚合多Worker更新| PS_Mgr
    PS_Mgr -->|8. 同步参数分片（平均/累加）| PS1 & PS2 & PS3
    PS_Mgr -->|判断Loss是否收敛？| Judge{收敛？}
    Judge -->|否| Worker_Mgr[重新分配数据分片]
    Worker_Mgr --> Worker1 & Worker2 & Worker3
    Judge -->|是| End[训练结束<br/>输出最终模型参数]

    %% 标注核心动作
    note1[核心动作：Pull/Push 实现参数跨节点同步]
    note2[核心动作：Forward/Backward 实现梯度计算]
    note3[核心动作：Update 实现本地参数更新]
    note1 -.-> Worker1
    note2 -.-> W1_Forward
    note3 -.-> W1_Update
```
**整体流程**：计算节点会**pull**参数，然后**ps**返回参数，然后计算节点开始前向计算**loss**，反向计算梯度**grad**，然后**push**，最后 ps 根据梯度和优化器**update**更新参数。

注：
- **数据分片阶段**：按批次动态分片（先获取总批次数据(batch_size * worker)→分片→执行→下一轮再取新批次）
- **计算阶段**：在计算节点 **update** 完向 **ps** 节点 **push** 参数时，是向 **pull** 参数的节点 **push** 而不是所有 **ps** 节点。
- **聚合多 worker 更新**：同一个参数分片可能会被多个 Worker 同时更新。，此时，PS Manager 会让负责该参数分片的 PS 节点，对所有 Worker 推送的同一份参数更新执行聚合运算，生成一个全局最优的更新值。（常见聚合策略：梯度平均，参数加权平均，累加更新）
- **同步参数分片**：按需同步，不是全量复制。同步的参数属于 备份/迁移 副本。常见的两种同步场景：
  - **高可用备份**：防止参数归属的 PS 节点宕机，导致参数丢失。
    1. PS Manager 让 某个 ps 节点 把最新的 参数，同步一份只读备份到 另一个ps节点，备份节点（PS3）不参与正常的 Pull/Push，
    2. 只有当 PS1 宕机时，PS Manager 才会更新映射表，让 Worker 改从 PS3 拉取参数。
  - **负载均衡迁移同步**：解决 PS 节点负载不均（比如 PS1 存储的参数太多，计算压力大）。操作如下：
    1. PS Manager 决定把conv1.weight从 PS1 迁移到 PS2。
    2. PS1 将最新的conv1.weight同步到 PS2
    3. PS Manager 向所有 Worker 推送更新后的映射表（conv1.weight → PS2）
    4. 下一轮训练，Worker 就会改向 PS2 拉取这个参数，PS1 不再负责该参数。


## worker 节点计算流程
```mermaid
flowchart TD
    subgraph init[初始化阶段]
        A[初始化模型参数 W,b<br/>随机初始化或预训练值]
        B[定义损失函数 Loss_fn<br/>如MSE, CrossEntropy]
        C[定义优化器 Optimizer<br/>如SGD, Adam<br/>设置学习率 lr]
        D[加载单批次数据<br/>输入 X: （batch_size, in_dim）<br/>标签 Y_true: （batch_size, out_dim）]
    end

    A --> E
    B --> G
    C --> I
    D --> E

    subgraph 1. 前向传播[Forward]
        E[输入层：接收数据 X]
        F[隐藏层计算：Z = X·W + b<br/>线性变换]
        G[激活函数：A = σ（Z）<br/>如ReLU、Sigmoid<br/>得到模型输出 Y_pred]
        H[计算损失 Loss = Loss_fn（Y_pred, Y_true）<br/>量化预测值与真实值的差距]
    end

    E --> F
    F --> G
    G --> H

    subgraph 2. 反向传播Backward[基于链式法则求梯度]
        H --> I[初始化梯度清零<br/>optimizer.zero_grad（）<br/>避免梯度累积]
        I --> J[计算 Loss 对 A 的梯度<br/>dLoss/dA = ∂Loss_fn/∂Y_pred]
        J --> K[计算 A 对 Z 的梯度<br/>dA/dZ = σ’（Z）<br/>激活函数的导数]
        K --> L[计算 Z 对 W 和 b 的梯度<br/>dZ/dW = X^T, dZ/db = 1]
        L --> M[链式法则求参数梯度<br/>dLoss/dW = dLoss/dA · dA/dZ · dZ/dW<br/>dLoss/db = dLoss/dA · dA/dZ · dZ/db]
    end

    subgraph 3. 参数更新Update[优化器根据梯度调整参数]
        M --> N[优化器执行更新步骤<br/>optimizer.step（）]
        N --> O[更新公式（以SGD为例）<br/>W = W - lr × dLoss/dW<br/>b = b - lr × dLoss/db]
        O --> P[得到更新后的新参数 W_new, b_new]
    end

    P --> Q{是否完成本轮训练？<br/>（是否遍历完所有批次/达到epoch数）}
    Q -->|否| D[加载下一批数据]
    Q -->|是| R[训练结束，输出最终模型参数]
```

## 训练流程
**第一步：离线特征工程**
这部分是在数据准备阶段做的，和框架无关：
- 原始日志清洗
- 特征拼接、统计（用户7日点击数、item曝光次数等）
- 数值归一化、分桶
- 生成训练样本文件（tfrecord / parquet / csv）

**第二层：在线特征处理（在模型内部，forward 里）**
```
数据文件（tfrecord / csv / parquet）
    ↓
DataLoader / Dataset 读取，按 batch 喂入
    ↓
进入 forward
    ├─ Embedding 查表（离散ID → 向量）
    ├─ 特征拼接 torch.cat
    ├─ 特征交叉（如 FM、DIN 的 attention）
    └─ MLP 等网络结构
    ↓
输出 logit
    ↓
算 loss → backward → 更新参数
```
也就是说，从样本输入到训练中之后，再对特征处理（类似特征交叉，特征拼接等）是发生在 forward 里的，算是 forward 的一部分
