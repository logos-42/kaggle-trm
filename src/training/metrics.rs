use burn::tensor::{backend::Backend, Tensor};
use burn::prelude::ToElement;

/// 准确率指标
#[derive(Debug, Clone)]
pub struct AccuracyMetric {
    correct: usize,
    total: usize,
}

impl AccuracyMetric {
    pub fn new() -> Self {
        Self {
            correct: 0,
            total: 0,
        }
    }

    pub fn update<B: Backend>(
        &mut self,
        predictions: &Tensor<B, 2>,
        targets: &Tensor<B, 2>,
    ) {
        // 使用张量操作计算准确率（简化版：比较argmax）
        let pred_argmax = predictions.clone().argmax(1);
        let target_argmax = targets.clone().argmax(1);
        
        // 先获取维度信息
        let total = pred_argmax.dims().iter().product::<usize>();
        
        // 比较 argmax 结果
        let equal = pred_argmax.equal(target_argmax);
        // 将 Bool 转换为 Float 以便求和
        let equal_float = equal.float();
        let equal_sum = equal_float.sum().into_scalar().to_f64() as usize;
        
        self.correct += equal_sum;
        self.total += total;
    }

    pub fn compute(&self) -> f64 {
        if self.total == 0 {
            0.0
        } else {
            self.correct as f64 / self.total as f64
        }
    }

    pub fn reset(&mut self) {
        self.correct = 0;
        self.total = 0;
    }
}

impl Default for AccuracyMetric {
    fn default() -> Self {
        Self::new()
    }
}

/// 损失指标
#[derive(Debug, Clone)]
pub struct LossMetric {
    total_loss: f64,
    count: usize,
}

impl LossMetric {
    pub fn new() -> Self {
        Self {
            total_loss: 0.0,
            count: 0,
        }
    }

    pub fn update(&mut self, loss: f64) {
        self.total_loss += loss;
        self.count += 1;
    }

    pub fn compute(&self) -> f64 {
        if self.count == 0 {
            0.0
        } else {
            self.total_loss / self.count as f64
        }
    }

    pub fn reset(&mut self) {
        self.total_loss = 0.0;
        self.count = 0;
    }
}

impl Default for LossMetric {
    fn default() -> Self {
        Self::new()
    }
}

