use serde::{Deserialize, Serialize};

/// TRM模型配置
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TRMConfig {
    /// 嵌入维度
    pub embed_dim: usize,
    /// 隐藏层维度
    pub hidden_dim: usize,
    /// 节点数（用于因果图学习）
    pub n_nodes: usize,
    /// 递归步数（n）
    pub n_recursion: usize,
    /// 深度监督步数（T）
    pub n_supervision: usize,
    /// 词汇表大小
    pub vocab_size: usize,
    /// 输入维度
    pub input_dim: usize,
    /// 输出维度
    pub output_dim: usize,
}

impl Default for TRMConfig {
    fn default() -> Self {
        Self {
            embed_dim: 256,
            hidden_dim: 512,
            n_nodes: 64,
            n_recursion: 6,
            n_supervision: 16,
            vocab_size: 256,
            input_dim: 256,
            output_dim: 256,
        }
    }
}

/// 训练配置
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainingConfig {
    /// 学习率
    pub learning_rate: f64,
    /// 嵌入层学习率
    pub embedding_learning_rate: f64,
    /// 权重衰减
    pub weight_decay: f64,
    /// 批大小
    pub batch_size: usize,
    /// 训练轮数
    pub num_epochs: usize,
    /// 无环损失权重
    pub lambda_acyc: f64,
    /// 稀疏损失权重
    pub lambda_sparse: f64,
    /// Checkpoint保存间隔
    pub checkpoint_interval: usize,
    /// 验证间隔
    pub validation_interval: usize,
    /// 早期停止阈值
    pub early_stop_threshold: f64,
}

impl Default for TrainingConfig {
    fn default() -> Self {
        Self {
            learning_rate: 1e-4,
            embedding_learning_rate: 1e-2,
            weight_decay: 0.1,
            batch_size: 32,
            num_epochs: 100000,
            lambda_acyc: 3.0,
            lambda_sparse: 0.05,
            checkpoint_interval: 1000,
            validation_interval: 100,
            early_stop_threshold: 0.99,
        }
    }
}

