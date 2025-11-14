use burn::{
    module::Param,
    prelude::*,
    tensor::{backend::Backend, Distribution, Tensor},
};

use crate::config::TRMConfig;

/// 因果图学习模块
/// 学习可训练的邻接矩阵，支持无环约束和稀疏正则化
#[derive(Module, Debug)]
pub struct GraphLearner<B: Backend> {
    /// 可学习的邻接矩阵logits（作为可训练参数）
    pub adjacency_logits: Param<Tensor<B, 2>>,
    /// 节点数
    #[module(ignore)]
    pub n_nodes: usize,
}

impl<B: Backend> GraphLearner<B> {
    pub fn new(config: &TRMConfig, device: &B::Device) -> Self {
        let n_nodes = config.n_nodes;
        
        // 初始化邻接矩阵logits（小随机值）
        let adjacency_logits = Tensor::random(
            [n_nodes, n_nodes],
            Distribution::Normal(0.0, 0.1),
            device,
        );
        
        Self {
            adjacency_logits: Param::from_tensor(adjacency_logits),
            n_nodes,
        }
    }

    /// 前向传播：返回软邻接矩阵和logits
    pub fn forward(&self) -> (Tensor<B, 2>, Tensor<B, 2>) {
        let logits = self.adjacency_logits.val();
        
        // 创建单位矩阵掩码（对角线置0）
        let eye_mask = Tensor::eye(self.n_nodes, &logits.device());
        let mask = eye_mask.sub_scalar(1.0).mul_scalar(-1.0);
        
        // 应用掩码，然后sigmoid得到软邻接矩阵
        let masked_logits = logits.clone().mul(mask);
        let adjacency = burn::tensor::activation::sigmoid(masked_logits.clone());
        
        (adjacency, masked_logits)
    }

    /// 计算无环惩罚（NOTEARS风格）
    pub fn acyclicity_penalty(&self, adjacency: &Tensor<B, 2>) -> Tensor<B, 1> {
        // h(A) = tr(e^(A ⊙ A)) - n
        // 其中 A ⊙ A 是逐元素平方
        let a_squared = adjacency.clone().powf_scalar(2.0);
        
        // 计算矩阵指数（使用级数展开近似）
        // exp(A) ≈ I + A + A²/2! + A³/3! + ...
        // 这里简化使用前几项
        let eye = Tensor::eye(self.n_nodes, &adjacency.device());
        let exp_approx = eye
            .add(a_squared.clone())
            .add(a_squared.clone().powf_scalar(2.0).div_scalar(2.0));
        
        // 计算迹
        let trace = exp_approx
            .select(0, Tensor::arange(0..self.n_nodes as i64, &adjacency.device()))
            .select(1, Tensor::arange(0..self.n_nodes as i64, &adjacency.device()))
            .sum()
            .unsqueeze_dim(0);
        
        let n = Tensor::<B, 1>::from_data(
            [self.n_nodes as f32],
            &adjacency.device()
        ).unsqueeze_dim(0);
        
        trace.sub(n)
    }

    /// 计算稀疏正则化项
    pub fn sparsity_penalty(&self, logits: &Tensor<B, 2>) -> Tensor<B, 1> {
        burn::tensor::activation::sigmoid(logits.clone()).sum().unsqueeze_dim(0)
    }
}

