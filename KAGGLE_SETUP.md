# Kaggle环境配置完整指南

这是TRM模型在Kaggle GPU上运行的完整配置步骤。

## 快速开始（一键脚本）

在Kaggle Notebook的第一个Cell中运行：

```python
# ===== 第一步：安装Rust =====
!curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
import os
os.environ['PATH'] += ":/root/.cargo/bin"

# 验证安装
!rustc --version
!cargo --version

# ===== 第二步：安装编译工具 =====
!apt update && apt install -y build-essential cmake clang libclang-dev

# ===== 第三步：下载LibTorch（CUDA版本）=====
!wget -q https://download.pytorch.org/libtorch/cu118/libtorch-cxx11-abi-shared-with-deps-2.1.0%2Bcu118.zip
!unzip -q libtorch-cxx11-abi-shared-with-deps-2.1.0+cu118.zip
!rm libtorch-cxx11-abi-shared-with-deps-2.1.0+cu118.zip

# ===== 第四步：设置环境变量 =====
os.environ['LIBTORCH'] = '/kaggle/working/libtorch'
os.environ['LD_LIBRARY_PATH'] = '/kaggle/working/libtorch/lib:' + os.environ.get('LD_LIBRARY_PATH', '')

# ===== 第五步：创建项目目录 =====
!mkdir -p trm-kaggle
%cd trm-kaggle

print("✅ 环境配置完成！")
print("   下一步：上传项目文件或使用git clone")
```

## 详细步骤说明

### 1. 创建Kaggle Notebook

1. 登录 [Kaggle](https://www.kaggle.com/)
2. 点击右上角 **"Code"** → **"New Notebook"**
3. 选择运行时：
   - **GPU T4 x2**（推荐，9小时运行时间）
   - **GPU P100**（更快的GPU）

### 2. 环境配置（第一个Cell）

运行上面的快速开始脚本，或者分步执行：

```python
# Cell 1: 安装Rust
!curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
import os
os.environ['PATH'] += ":/root/.cargo/bin"
```

```bash
# Cell 2: 安装编译工具
!apt update && apt install -y build-essential cmake clang libclang-dev
```

```bash
# Cell 3: 下载LibTorch
!wget https://download.pytorch.org/libtorch/cu118/libtorch-cxx11-abi-shared-with-deps-2.1.0%2Bcu118.zip
!unzip -q libtorch-cxx11-abi-shared-with-deps-2.1.0+cu118.zip
```

```python
# Cell 4: 设置环境变量
import os
os.environ['LIBTORCH'] = '/kaggle/working/libtorch'
os.environ['LD_LIBRARY_PATH'] = '/kaggle/working/libtorch/lib:' + os.environ.get('LD_LIBRARY_PATH', '')
```

### 3. 上传项目文件

有两种方式：

#### 方式A：使用Kaggle文件上传

1. 在Kaggle Notebook中点击 **"Data"** 标签
2. 点击 **"Add data"** → **"Upload"**
3. 上传项目文件（或打包为zip上传后解压）

#### 方式B：使用Git（如果项目在GitHub上）

```bash
!git clone https://github.com/your-repo/trm-kaggle.git
%cd trm-kaggle
```

### 4. 编译项目

```bash
# 进入项目目录
%cd trm-kaggle

# 编译（第一次会比较慢，需要下载依赖）
!cargo build --release
```

**注意**：第一次编译可能需要10-20分钟，因为需要：
- 下载Rust依赖包
- 编译Burn.rs框架
- 编译LibTorch绑定

后续编译会更快（使用缓存）。

### 5. 测试CUDA

```bash
!cargo run --release -- test-cuda
```

应该看到：
```
✅ CUDA 可用！
   设备: CUDA:0
```

### 6. 开始训练

```bash
# 基本训练
!cargo run --release -- train \
    --task arc-agi \
    --data-path /kaggle/input/arc-agi-data \
    --checkpoint-dir /kaggle/working/checkpoints

# 使用GPU（默认）
!cargo run --release -- train --device cuda
```

### 7. 监控训练

训练过程中，Kaggle Notebook会显示：
- 每个epoch的loss和accuracy
- GPU使用情况
- 内存使用情况

### 8. 保存结果

Kaggle会自动保存 `/kaggle/working/` 目录下的所有文件，包括：
- Checkpoints（模型权重）
- 训练日志
- 评估结果

训练完成后，可以在Kaggle界面下载这些文件。

## 常见问题

### Q1: 编译时间太长怎么办？

**A**: 第一次编译确实需要时间。可以：
- 使用Kaggle的持久化存储保存编译缓存
- 或者使用预编译的二进制文件（如果有）

### Q2: CUDA不可用？

**A**: 检查：
1. 是否选择了GPU运行时
2. LibTorch是否正确安装
3. 环境变量是否正确设置

```python
# 检查CUDA
import os
print("LIBTORCH:", os.environ.get('LIBTORCH'))
print("LD_LIBRARY_PATH:", os.environ.get('LD_LIBRARY_PATH'))
```

### Q3: 内存不足？

**A**: 
- 减小batch_size（在config.rs或命令行参数中）
- 使用gradient checkpointing
- 清理不必要的变量

### Q4: 训练中断怎么办？

**A**: 
- Kaggle Notebook有9小时限制
- 定期保存checkpoint（代码中已配置）
- 训练恢复功能（待实现）

### Q5: 如何查看训练进度？

**A**: 训练过程会输出：
```
[Epoch   1] Loss: 2.345 | Acc: 12.3%
[Epoch  10] Loss: 1.234 | Acc: 45.6%
...
```

## 性能优化建议

1. **批大小调整**：根据GPU内存调整batch_size
   - T4 GPU: batch_size = 16-32
   - P100 GPU: batch_size = 32-64

2. **混合精度训练**（如果支持）：可以加快训练速度

3. **数据加载**：使用多线程数据加载（num_workers > 0）

4. **编译优化**：使用release模式编译
   ```bash
   cargo build --release
   ```

## 参考资源

- [Kaggle Notebook文档](https://www.kaggle.com/docs/notebooks)
- [Burn.rs文档](https://burn.dev/)
- [LibTorch文档](https://pytorch.org/cppdocs/)

## 下一步

训练完成后：
1. 评估模型性能
2. 保存最佳模型
3. 在测试集上推理
4. 提交结果（如果是比赛）

