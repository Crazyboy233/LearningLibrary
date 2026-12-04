---
id: libs-misc
title: 其他 · DLPack
desc: 跨框架张量内存共享的开放标准：数据指针、shape、dtype 与所有权协议
badge: 标准
kind: page
order: 3
---

# DLPack
### DLPack
DLPack 是一个用于在不同深度学习框架之间共享张量内存的开放标准，是一份“张量该长什么样、怎么被别人安全接管”的协议。
DLPack 实现了**零拷贝**共享张量数据。

DLPack 定义了一个极小但足够的信息集合：
- 数据指针（data pointer）
- shape / ndim
- strides
- dtype（float32、int64…）
- device（CPU / CUDA / ROCm / …）
- 谁负责释放内存（ownership）
这些信息打包成一个结构体，叫：
```cpp
DLManagedTensor
```
“Managed”的意思很重要：
它自带析构协议，明确谁最后负责 free 内存，避免 double free 或泄漏。
