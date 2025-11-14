use burn::{
    nn::{
        Dropout, DropoutConfig, Linear, LinearConfig,
        Embedding, EmbeddingConfig,
    },
    prelude::*,
    tensor::{backend::Backend, Tensor},
};

use crate::config::TRMConfig;
use super::graph_learner::GraphLearner;

/// TRM (Tiny Recursive Model) 核心模型
/// 结合递归推理和因果图学习
#[derive(Module, Debug)]
pub struct TRM<B: Backend> {
    /// 输入嵌入层
    pub embedding: Embedding<B>,
    /// 递归推理网络（2层MLP）
    pub recursive_net: RecursiveNet<B>,
    /// 因果图学习模块
    pub graph_learner: GraphLearner<B>,
    /// 输出头
    pub output_head: OutputHead<B>,
    /// Q-head（用于早期停止判断）
    pub q_head: QHead<B>,
    /// Dropout
    pub dropout: Dropout,
    /// 嵌入维度
    #[module(ignore)]
    pub embed_dim: usize,
    /// 递归步数
    #[module(ignore)]
    pub n_recursion: usize,
    /// 深度监督步数
    #[module(ignore)]
    pub n_supervision: usize,
    /// 早期停止阈值
    #[module(ignore)]
    pub early_stop_threshold: f64,
}

/// 递归推理网络（2层MLP）
#[derive(Module, Debug)]
struct RecursiveNet<B: Backend> {
    layer1: Linear<B>,
    layer2: Linear<B>,
    dropout: Dropout,
}

impl<B: Backend> RecursiveNet<B> {
    fn new(config: &TRMConfig, device: &B::Device) -> Self {
        let embed_dim = config.embed_dim;
        let hidden_dim = config.hidden_dim;
        
        Self {
            layer1: LinearConfig::new(embed_dim * 3, hidden_dim).init(device),
            layer2: LinearConfig::new(hidden_dim, embed_dim).init(device),
            dropout: DropoutConfig::new(0.1).init(),
        }
    }

    fn forward(&self, x: Tensor<B, 2>, y: Tensor<B, 2>, z: Tensor<B, 2>) -> Tensor<B, 2> {
        // 拼接 x, y, z
        let input = Tensor::cat(vec![x, y, z], 1);
        
        // 2层MLP
        let hidden = self.layer1.forward(input);
        let hidden = burn::tensor::activation::gelu(hidden);
        let hidden = self.dropout.forward(hidden);
        let output = self.layer2.forward(hidden);
        
        output
    }
}

/// 输出头
#[derive(Module, Debug)]
struct OutputHead<B: Backend> {
    layer1: Linear<B>,
    layer2: Linear<B>,
    dropout: Dropout,
}

impl<B: Backend> OutputHead<B> {
    fn new(config: &TRMConfig, device: &B::Device) -> Self {
        let embed_dim = config.embed_dim;
        let vocab_size = config.vocab_size;
        
        Self {
            layer1: LinearConfig::new(embed_dim, embed_dim).init(device),
            layer2: LinearConfig::new(embed_dim, vocab_size).init(device),
            dropout: DropoutConfig::new(0.1).init(),
        }
    }

    fn forward(&self, input: Tensor<B, 2>) -> Tensor<B, 2> {
        let hidden = self.layer1.forward(input);
        let hidden = burn::tensor::activation::gelu(hidden);
        let hidden = self.dropout.forward(hidden);
        let output = self.layer2.forward(hidden);
        
        output
    }
}

/// Q-head（用于判断答案是否正确，实现早期停止）
#[derive(Module, Debug)]
struct QHead<B: Backend> {
    layer: Linear<B>,
}

impl<B: Backend> QHead<B> {
    fn new(config: &TRMConfig, device: &B::Device) -> Self {
        let embed_dim = config.embed_dim;
        
        Self {
            layer: LinearConfig::new(embed_dim, 1).init(device),
        }
    }

    fn forward(&self, input: Tensor<B, 2>) -> Tensor<B, 2> {
        burn::tensor::activation::sigmoid(self.layer.forward(input))
    }
}

impl<B: Backend> TRM<B> {
    pub fn new(config: TRMConfig, device: &B::Device) -> Self {
        let vocab_size = config.vocab_size;
        let embed_dim = config.embed_dim;
        
        Self {
            embedding: EmbeddingConfig::new(vocab_size, embed_dim).init(device),
            recursive_net: RecursiveNet::new(&config, device),
            graph_learner: GraphLearner::<B>::new(&config, device),
            output_head: OutputHead::new(&config, device),
            q_head: QHead::new(&config, device),
            dropout: DropoutConfig::new(0.1).init(),
            embed_dim: config.embed_dim,
            n_recursion: config.n_recursion,
            n_supervision: config.n_supervision,
            early_stop_threshold: 0.99,
        }
    }

    /// 递归更新潜在状态z（latent recursion）
    /// 输入: x (问题), y (当前答案), z (潜在状态)
    /// 返回: 更新后的z
    pub fn latent_recursion(
        &self,
        x: Tensor<B, 2>,
        y: Tensor<B, 2>,
        mut z: Tensor<B, 2>,
        n: usize,
    ) -> Tensor<B, 2> {
        for _ in 0..n {
            z = self.recursive_net.forward(x.clone(), y.clone(), z);
        }
        z
    }

    /// 更新答案y
    pub fn update_answer(&self, x: Tensor<B, 2>, y: Tensor<B, 2>, z: Tensor<B, 2>) -> Tensor<B, 2> {
        // 使用z来更新y
        let updated = self.recursive_net.forward(x, y, z);
        updated
    }

    /// 深度递归（deep recursion）
    /// 先进行T-1次无梯度递归，然后进行一次有梯度的递归
    pub fn deep_recursion(
        &self,
        x: Tensor<B, 2>,
        mut y: Tensor<B, 2>,
        mut z: Tensor<B, 2>,
        n: usize,
        t: usize,
    ) -> (Tensor<B, 2>, Tensor<B, 2>) {
        // T-1次无梯度递归（推理阶段）
        for _ in 0..t.saturating_sub(1) {
            z = self.latent_recursion(x.clone(), y.clone(), z.detach(), n);
            y = self.update_answer(x.clone(), y.detach(), z.clone());
        }
        
        // 最后一次有梯度递归（训练阶段）
        z = self.latent_recursion(x.clone(), y.clone(), z, n);
        y = self.update_answer(x, y, z.clone());
        
        (y, z)
    }

    /// 完整前向传播
    /// 输入: input_ids (batch_size, seq_len)
    /// 返回: (预测输出, Q-head输出, 软邻接矩阵, 邻接logits)
    pub fn forward(
        &self,
        input_ids: Tensor<B, 2>,
        initial_answer: Option<Tensor<B, 2>>,
    ) -> (Tensor<B, 2>, Tensor<B, 2>, Tensor<B, 2>, Tensor<B, 2>) {
        // 嵌入输入
        let input_ids_int = input_ids.int();
        let x_emb = self.embedding.forward(input_ids_int);
        // 取平均池化得到固定长度的表示 [batch_size, seq_len, embed_dim] -> [batch_size, embed_dim]
        // mean_dim 可能保留维度，需要 squeeze 或 reshape
        let x = x_emb.mean_dim(1).squeeze_dim(1);
        
        // 初始化答案y（如果未提供）
        let batch_size = x.dims()[0];
        let embed_dim = self.embed_dim;
        let mut y = initial_answer.unwrap_or_else(|| {
            Tensor::zeros([batch_size, embed_dim], &x.device())
        });
        
        // 初始化潜在状态z
        let mut z = Tensor::zeros([batch_size, embed_dim], &x.device());
        
        // 获取因果图邻接矩阵
        let (adjacency, adjacency_logits) = self.graph_learner.forward();
        
        // 深度监督：多个推理步骤
        for _ in 0..self.n_supervision {
            let (y_new, z_new) = self.deep_recursion(
                x.clone(),
                y.clone(),
                z.clone(),
                self.n_recursion,
                3, // T=3
            );
            
            // 判断是否需要提前停止（通过Q-head）
            let q_output = self.q_head.forward(y_new.clone());
            let q_mean = q_output.mean();
            
            // 检查是否应该停止（需要从张量中提取值）
            // 注意：这里简化处理，实际应该从to_data()中提取
            let q_mean_val = q_mean.into_scalar().to_f64();
            let should_stop = q_mean_val > self.early_stop_threshold;
            
            // 更新 y 和 z
            y = y_new;
            z = z_new;
            
            if should_stop {
                break;
            }
            
            // Detach以模拟深度监督
            y = y.detach();
            z = z.detach();
        }
        
        // 最终输出
        let output = self.output_head.forward(y.clone());
        let q_output = self.q_head.forward(y);
        
        (output, q_output, adjacency, adjacency_logits)
    }

    /// 计算模型参数数量（约7M）
    pub fn num_parameters(&self) -> usize {
        // 这是一个简化版本，实际应该递归计算所有参数
        // 这里返回近似值
        let embed_dim = self.embed_dim;
        // 注意：这里需要从其他地方获取 hidden_dim 和 vocab_size
        // 为了简化，我们使用默认值
        let hidden_dim = 512; // 默认值
        let vocab_size = 256; // 默认值
        let n_nodes = 64; // 默认值
        
        // 嵌入层
        let embedding_params = vocab_size * embed_dim;
        
        // 递归网络（2层MLP）
        let recursive_params = (embed_dim * 3 * hidden_dim) + (hidden_dim * embed_dim);
        
        // GraphLearner
        let graph_params = n_nodes * n_nodes;
        
        // 输出头
        let output_params = (embed_dim * embed_dim) + (embed_dim * vocab_size);
        
        // Q-head
        let q_params = embed_dim;
        
        embedding_params + recursive_params + graph_params + output_params + q_params
    }
}

