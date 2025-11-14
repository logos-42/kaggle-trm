# TRM升级版 - Rust/Burn.rs实现

基于Burn.rs框架实现的TRM（Tiny Recursive Model）升级版，结合因果图学习机制，约7M参数，面向ARC-AGI任务。

## 特性

- ✅ **TRM核心架构**：递归推理网络 + 深度监督机制
- ✅ **因果图学习**：可学习邻接矩阵 + 无环约束 + 稀疏正则化
- ✅ **约7M参数**：高效的参数设计
- ✅ **GPU支持**：通过Burn.rs LibTorch后端支持CUDA
- ✅ **Kaggle部署**：完整的Kaggle环境配置指南

## 项目结构

```
trm-kaggle/
├── src/
│   ├── main.rs              # 训练主程序
│   ├── config.rs            # 配置参数
│   ├── model/               # 模型模块
│   │   ├── trm.rs          # TRM核心模型
│   │   └── graph_learner.rs # 因果图学习模块
│   ├── data/                # 数据处理
│   │   └── arc_agi.rs      # ARC-AGI数据集
│   ├── training/            # 训练相关
│   │   ├── trainer.rs      # 训练器
│   │   └── metrics.rs      # 评估指标
│   └── utils.rs             # 工具函数
├── Cargo.toml               # Rust依赖配置
└── README.md                # 本文档
```

## 安装

### 本地环境

1. **安装Rust工具链**
```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
```

2. **安装LibTorch（用于CUDA支持）**
```bash
# 下载LibTorch CUDA版本
wget https://download.pytorch.org/libtorch/cu118/libtorch-cxx11-abi-shared-with-deps-2.1.0%2Bcu118.zip
unzip libtorch-cxx11-abi-shared-with-deps-2.1.0+cu118.zip

# 设置环境变量
export LIBTORCH=/path/to/libtorch
export LD_LIBRARY_PATH=$LIBTORCH/lib:$LD_LIBRARY_PATH
```

3. **编译项目**
```bash
cargo build --release
```

### Kaggle环境

**在Kaggle Notebook中运行以下代码：**

```bash
# 1. 安装Rust
!curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
import os
os.environ['PATH'] += ":/root/.cargo/bin"

# 2. 安装编译工具
!apt update && apt install -y build-essential cmake clang libclang-dev

# 3. 下载LibTorch（CUDA版本）
!wget https://download.pytorch.org/libtorch/cu118/libtorch-cxx11-abi-shared-with-deps-2.1.0%2Bcu118.zip
!unzip -q libtorch-cxx11-abi-shared-with-deps-2.1.0+cu118.zip

# 4. 设置环境变量
os.environ['LIBTORCH'] = '/kaggle/working/libtorch'
os.environ['LD_LIBRARY_PATH'] = '/kaggle/working/libtorch/lib:' + os.environ.get('LD_LIBRARY_PATH', '')

# 5. 创建项目目录
!mkdir -p trm-kaggle
%cd trm-kaggle

# 6. 上传项目文件（或使用git clone）
# ... 上传代码 ...

# 7. 编译
!cargo build --release

# 8. 测试CUDA
!cargo run --release -- test-cuda
```

## 使用

### 训练模型

```bash
# 基本训练
cargo run --release -- train \
    --task arc-agi \
    --data-path data/arc-agi \
    --checkpoint-dir checkpoints

# 指定设备
cargo run --release -- train --device cuda

# 完整参数
cargo run --release -- train \
    --task arc-agi \
    --data-path /kaggle/input/arc-agi-data \
    --checkpoint-dir /kaggle/working/checkpoints
```

### 推理

```bash
cargo run --release -- infer \
    --model-path checkpoints/model.pt \
    --input-path data/test.json
```

### 查看模型信息

```bash
cargo run --release -- info
```

### 测试CUDA

```bash
cargo run --release -- test-cuda
```

## 模型配置

### TRM模型配置

```rust
TRMConfig {
    embed_dim: 256,        // 嵌入维度
    hidden_dim: 512,       // 隐藏层维度
    n_nodes: 64,           // 节点数（因果图）
    n_recursion: 6,        // 递归步数
    n_supervision: 16,     // 深度监督步数
    vocab_size: 256,       // 词汇表大小
    input_dim: 256,        // 输入维度
    output_dim: 256,       // 输出维度
}
```

### 训练配置

```rust
TrainingConfig {
    learning_rate: 1e-4,              // 学习率
    embedding_learning_rate: 1e-2,    // 嵌入层学习率
    weight_decay: 0.1,                // 权重衰减
    batch_size: 32,                   // 批大小
    num_epochs: 100000,               // 训练轮数
    lambda_acyc: 3.0,                 // 无环损失权重
    lambda_sparse: 0.05,              // 稀疏损失权重
    checkpoint_interval: 1000,        // Checkpoint间隔
    validation_interval: 100,         // 验证间隔
    early_stop_threshold: 0.99,       // 早期停止阈值
}
```

## 模型架构

### TRM核心组件

1. **输入嵌入层**：将输入token转换为嵌入向量
2. **递归推理网络**：2层MLP，进行n次递归推理
3. **因果图学习模块**：学习可训练的邻接矩阵
4. **输出头**：生成最终预测
5. **Q-head**：判断答案正确性，实现早期停止

### 递归推理机制

```rust
// latent_recursion: 递归更新潜在状态z
for i in 0..n_recursion {
    z = recursive_net(x, y, z);
}
// 更新答案y
y = update_answer(y, z);
```

### 深度监督训练

```rust
// 多个监督步骤，每个步骤detach梯度
for step in 0..n_supervision {
    (y, z) = deep_recursion(x, y, z, n_recursion, T);
    loss = task_loss + q_head_loss + acyclicity_loss + sparsity_loss;
    if q_head > threshold { break; } // 早期停止
    z = z.detach();
}
```

## 参数估算

- **输入嵌入**：vocab_size × embed_dim ≈ 1M
- **递归网络**：2层MLP ≈ 3M
- **GraphLearner**：n_nodes × n_nodes ≈ 0.1M
- **输出头**：embed_dim × vocab_size ≈ 2M
- **其他**：RMSNorm、bias等 ≈ 0.9M
- **总计**：≈ 7M参数

## Kaggle部署完整流程

### 1. 创建Kaggle Notebook

1. 登录 [Kaggle](https://www.kaggle.com/)
2. 点击 "New Notebook"
3. 选择 **GPU T4 x2** 或 **P100** 运行时

### 2. 配置环境（第一个Cell）

```python
# 安装Rust
!curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
import os
os.environ['PATH'] += ":/root/.cargo/bin"

# 安装编译工具
!apt update && apt install -y build-essential cmake clang libclang-dev

# 验证安装
!rustc --version
!cargo --version
```

### 3. 下载LibTorch（第二个Cell）

```bash
# 下载LibTorch CUDA版本
!wget https://download.pytorch.org/libtorch/cu118/libtorch-cxx11-abi-shared-with-deps-2.1.0%2Bcu118.zip
!unzip -q libtorch-cxx11-abi-shared-with-deps-2.1.0+cu118.zip

# 设置环境变量
import os
os.environ['LIBTORCH'] = '/kaggle/working/libtorch'
os.environ['LD_LIBRARY_PATH'] = '/kaggle/working/libtorch/lib:' + os.environ.get('LD_LIBRARY_PATH', '')
```

### 4. 上传项目文件（第三个Cell）

```bash
# 创建项目目录
!mkdir -p trm-kaggle
%cd trm-kaggle

# 上传所有项目文件（使用Kaggle的文件上传功能）
# 或使用git clone
# !git clone https://github.com/your-repo/trm-kaggle.git .
```

### 5. 编译项目（第四个Cell）

```bash
%cd trm-kaggle
!cargo build --release
```

### 6. 测试CUDA（第五个Cell）

```bash
!cargo run --release -- test-cuda
```

### 7. 开始训练（第六个Cell）

```bash
!cargo run --release -- train \
    --task arc-agi \
    --data-path /kaggle/input/arc-agi-data \
    --checkpoint-dir /kaggle/working/checkpoints \
    --device cuda
```

## 注意事项

1. **Kaggle运行时限制**：每个session最多9小时
2. **Checkpoint保存**：定期保存checkpoint，避免超时丢失进度
3. **GPU内存**：根据GPU内存调整batch_size
4. **编译时间**：第一次编译需要时间，后续会更快（使用缓存）

## 开发计划

- [x] 项目初始化和配置
- [x] TRM模型实现
- [x] GraphLearner模块
- [x] ARC-AGI数据处理
- [x] 训练循环框架
- [x] 评估指标
- [ ] 完整训练循环实现（使用Learner API）
- [ ] 模型保存/加载
- [ ] 数据增强实现
- [ ] 可视化工具

## 许可证

MIT License

## 参考资料

- [TRM论文](https://arxiv.org/pdf/2510.04871)
- [Burn.rs文档](https://burn.dev/)
- [Kaggle Notebook文档](https://www.kaggle.com/docs/notebooks)

