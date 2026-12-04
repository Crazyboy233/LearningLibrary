---
id: libs-cpp
title: C++ 与分布式库
desc: folly、glog、NCCL、Gloo、DeepSpeed：从高性能基础库到多卡通信与训练加速
badge: C++
kind: page
order: 1
---

# C++ 与分布式库
### folly
folly 是 Facebook（现 Meta）开源的一款功能强大的 C++ 库。
地址：https://github.com/facebook/folly

folly（全称 Facebook Open-source Library）是 Meta 为大规模高性能 C++ 应用开发打造的基础库，是一套综合性的 C++ 工具集，填补了 C++ 标准库在高性能场景下的不足，广泛用于 Meta 内部的服务端、移动端等核心系统。

folly 包含了大量实用且高性能的组件，核心模块包括：
- **基础数据结构**：如高性能的字符串处理（fbstring）、动态数组（dynamic）、无锁队列（MPMCQueue）等；
- **并发与线程**：轻量级线程（fibers）、原子操作、线程池、同步原语（如SharedMutex）；
- **网络与 IO**：异步 IO、HTTP 客户端 / 服务端、字节流处理；
- **内存管理**：高效的内存分配器（jemalloc封装）、对象池；
- **工具类**：日志、异常处理、配置解析、性能监控等。

该库：
- 适配 C++11 及以上标准，对高性能、低延迟、高并发场景做了极致优化；
- 依赖较少（主要依赖系统库和 jemalloc），但对编译环境要求较高（需 GCC 7+、Clang 6 + 等）；
- 主要用于服务端开发，不推荐在移动端等资源受限场景直接使用（体积较大）。

### glog
glog（Google Logging Library）是谷歌开源的一款轻量级、高性能的 C++ 日志库。
**glog 的核心特性**：
- **日志分级**：支持 DEBUG/INFO/WARNING/ERROR/FATAL 5 个级别，可灵活控制输出哪些级别的日志；
- **日志轮转**：自动按文件大小 / 时间切割日志文件，避免单个日志文件过大；
- **线程安全**：多线程环境下日志输出不混乱，无需额外加锁；
- **丰富的格式化**：支持类似 printf 的格式化输出，还能自动记录文件名、行号、时间、进程 / 线程 ID；
- **便捷的宏定义**：通过简单的宏（如 LOG(INFO)）即可输出日志，使用成本极低；
- **自定义配置**：可配置日志输出路径、级别过滤、是否输出到控制台等。

**安装**
```bash
# 以 Ubuntu 为例
sudo apt-get install libgoogle-glog-dev
```

**使用示例**：
```c++
#include <glog/logging.h>  // 引入glog头文件

int main(int argc, char* argv[]) {
    // 1. 初始化glog：参数为程序名，会自动处理命令行参数（如--log_dir指定日志路径）
    google::InitGoogleLogging(argv[0]);

    // 2. 配置日志（可选）
    // 设置日志输出目录（需确保目录存在）
    FLAGS_log_dir = "./logs";
    // 只输出 WARNING 及以上级别的日志（DEBUG/INFO 会被过滤）
    // FLAGS_minloglevel = google::WARNING;
    // 日志同时输出到控制台（默认开启）
    FLAGS_alsologtostderr = true;
    // 按文件大小轮转：单个日志文件最大100MB
    FLAGS_max_log_size = 100;

    // 3. 不同级别日志输出（核心用法）
    LOG(DEBUG) << "这是 DEBUG 级日志：调试信息（默认不输出）";
    LOG(INFO)  << "这是 INFO 级日志：普通运行信息 | 数值示例：" << 123 << " | 浮点数：" << 3.14;
    LOG(WARNING) << "这是 WARNING 级日志：警告信息（非致命）";
    LOG(ERROR) << "这是 ERROR 级日志：错误信息（可恢复）";

    // 4. 条件日志：满足条件才输出
    int num = 10;
    LOG_IF(INFO, num > 5) << "num > 5 时输出这条INFO日志，当前num=" << num;
    // 频率限制：每10次调用只输出1次
    LOG_EVERY_N(WARNING, 10) << "每10次输出1次WARNING日志（当前是第" << google::COUNTER << "次）";

    // 5. FATAL级日志：输出后程序直接终止（慎用）
    // LOG(FATAL) << "这是 FATAL 级日志：致命错误，程序会退出";

    // 6. 关闭glog（释放资源）
    google::ShutdownGoogleLogging();

    return 0;
}
```

### NCCL
**NCCL**(NVIDIA Collective Communications Library) 是 NVIDIA 专为多 GPU / 多节点分布式计算打造的集合通信库，核心是高效实现 GPU 间的数据交换（如同步、聚合、分片），是 PyTorch DDP/FSDP、TensorFlow 分布式训练、DeepSpeed 等框架的底层通信核心。


#### 相关环境变量

```bash
NCCL_IB_DISABLE=1 # 关闭 NCCL 对 InfiniBand（IB）/RDMA 网络的使用。设置之后，NCCL 不会尝试使用 RDMA，而是改用普通的 TCP Socket 通信。
NCCL_IB_GID_INDEX=3 # 指定 NCCL 在使用 InfiniBand/RoCE 时，使用哪个 GID（Global Identifier）进行通信。它只对 IB/RoCE 网络有效，对普通 TCP 和单机 PCIe/NVLink 没有作用。上述表示 NCCL 建立 RDMA 连接时，使用网卡 GID Table 中的第 3 个 GID。
```

#### 什么是 GID？

在 InfiniBand/RoCE 中，每个网卡端口都有一个 GID Table。可以用下面命令查看：`show_gids`

[github:NCCL](https://github.com/NVIDIA/nccl)

### Gloo
**Gloo** 是 Meta 开源的集合通信库，PyTorch `torch.distributed` 的内置后端之一，主打 **CPU（主机内存）上的分布式通信**——NCCL 管 GPU 之间，Gloo 管 CPU 之间，两者正好互补。

一句话定位：Gloo = 不依赖 CUDA 的通用通信后端，CPU 训练与 NCCL 兜底都用它。

核心特点：
- 面向 CPU Tensor / 主机内存设计，传输走 TCP，也支持 InfiniBand / RoCE（ibverbs）；
- 跨平台：Linux、macOS、Windows 都能用，Windows 上的 PyTorch 基本只有 Gloo 可用；
- 支持 MPI 式的分布式编程（按 rank 组织进程、集合通信语义），适合小规模 CPU 训练和调试；
- 只支持 CPU Tensor —— 把 CUDA Tensor 传进去会直接报错，这点和 NCCL 是硬分界。

#### 支持的通信原语

与 NCCL 语义一致，只是作用对象是主机内存：

| 操作 | 功能描述 | 典型应用场景 |
| --- | --- | --- |
| Broadcast | 根进程的数据广播给所有进程 | 参数初始化、配置分发 |
| AllReduce | 所有进程规约（sum / avg）后同步回每个进程 | CPU 版 DDP 的梯度同步 |
| AllGather | 收集各进程分片，每个进程拿到完整数据 | 分片参数聚合 |
| Reduce | 规约后只发给指定进程（通常是 rank 0） | 汇总指标、收集结果 |
| Scatter / Gather | 一对多分发 / 多对一收集 | 数据切分与回收 |
| Send / Recv | 点对点收发 | 进程间直接传数据 |

#### 和 NCCL 的区别

| 对比 | Gloo | NCCL |
| --- | --- | --- |
| 作用对象 | CPU / 主机内存 | GPU 显存 |
| Tensor 支持 | 仅 CPU Tensor | 仅 CUDA Tensor |
| 传输方式 | TCP、IB/RoCE | NVLink、PCIe、IB/RoCE |
| 拓扑优化 | 相对有限 | 原生拓扑感知（环形 / 树形） |
| 典型用途 | CPU 训练、元数据同步、NCCL 出问题时的兜底 | 多卡 / 多机 GPU 梯度同步 |

实际训练里常见组合：**梯度用 NCCL AllReduce，rank 数、epoch、early-stop 这类 CPU 元数据用 Gloo 同步**。CPU 缓冲区通信会伴随 D2H / H2D 拷贝，细节见《名词解释》里的「H2D & Gloo 交换」词条。

#### 使用

PyTorch 自带，无需单独安装，初始化时指定 backend 即可：

```python
import torch.distributed as dist

dist.init_process_group(backend="gloo", init_method="env://")
dist.all_reduce(tensor)          # tensor 必须在 CPU 上
```

常用环境变量（和 NCCL 的用法类似，用来指定网卡）：

```bash
export GLOO_SOCKET_IFNAME=eth0        # 指定走哪块网卡，多网卡机器必设
export GLOO_DEVICE_TRANSPORT=TCP      # 传输实现：TCP / IBV（走 RDMA 时）
```

单纯用 C++ 时也可以直接从源码编译：`https://github.com/facebookincubator/gloo`

### DeepSpeed
DeepSpeed 是微软开源、基于 PyTorch 的大模型分布式训练与推理优化库，核心是用 ZeRO 零冗余优化 + 多维并行 + 内存卸载，让单卡 / 多卡能训千亿 / 万亿参数模型，同时提速、省显存、降成本DeepSpeed。
一句话定位：DeepSpeed = 大模型显存救星 + 分布式训练加速器。

DeepSpeed 的核心创新包括 ZeRO（Zero Redundancy Optimizer） 系列优化器，通过分区模型参数与梯度，大幅降低显存占用，使单卡即可训练百亿参数模型；3D 并行 技术结合数据、流水线与张量并行，实现多节点超大规模分布式训练；此外还引入 DeepSpeed-MoE（Mixture of Experts）、ZeRO-Infinity 等框架，用于高效训练与推理稀疏专家模型。

安装：
```bash
pip install deepspeed
```

url = https://github.com/deepspeedai/DeepSpeed
