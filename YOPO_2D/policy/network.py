"""
2D YOPO 神经网络
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import cfg
from policy.primitive import LatticePrimitive2D, StateTransform2D


class MLP(nn.Module):
    """多层感知机"""
    
    def __init__(self, input_dim: int, hidden_dims: list, output_dim: int, activation=nn.ReLU):
        super().__init__()
        
        layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(activation())
            prev_dim = h_dim
        layers.append(nn.Linear(prev_dim, output_dim))
        
        self.net = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.net(x)


class Conv1DBackbone(nn.Module):
    """1D卷积骨干网络 (处理激光数据)"""
    
    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        
        self.conv = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Conv1d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)
        )
        
        self.fc = nn.Linear(128, output_dim)
    
    def forward(self, x):
        # x: [batch, num_beams]
        x = x.unsqueeze(1)  # [batch, 1, num_beams]
        x = self.conv(x)
        x = x.squeeze(-1)  # [batch, 128]
        x = self.fc(x)
        return x


class MLPBackbone(nn.Module):
    """MLP骨干网络"""
    
    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, output_dim)
        )
    
    def forward(self, x):
        return self.net(x)


class YopoHead2D(nn.Module):
    """YOPO输出头"""
    
    def __init__(self, input_dim: int, num_primitives: int, output_per_primitive: int = 7):
        """
        Args:
            input_dim: 输入特征维度
            num_primitives: 基元数量
            output_per_primitive: 每个基元输出 [dx, dy, dvx, dvy, dax, day, score]
        """
        super().__init__()
        
        self.num_primitives = num_primitives
        self.output_per_primitive = output_per_primitive
        
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, num_primitives * output_per_primitive)
        )
    
    def forward(self, x):
        # x: [batch, input_dim]
        out = self.net(x)  # [batch, num_primitives * output_per_primitive]
        out = out.view(-1, self.num_primitives, self.output_per_primitive)
        return out


class YopoNetwork2D(nn.Module):
    """2D YOPO网络"""
    
    def __init__(self):
        super().__init__()
        
        net_cfg = cfg['network']
        traj_cfg = cfg['trajectory']
        
        self.input_dim = net_cfg['input_dim']  # 激光束数量
        self.state_dim = net_cfg['state_dim']  # [vx, vy, ax, ay, goal_x, goal_y]
        self.hidden_dim = net_cfg['hidden_dim']
        self.num_primitives = traj_cfg['num_directions']
        
        # 状态变换
        self.state_transform = StateTransform2D()
        
        # 骨干网络
        backbone_type = net_cfg.get('backbone', 'mlp')
        if backbone_type == 'cnn1d':
            self.lidar_backbone = Conv1DBackbone(self.input_dim, self.hidden_dim)
        else:
            self.lidar_backbone = MLPBackbone(self.input_dim, self.hidden_dim)
        
        # 状态编码器
        self.state_encoder = MLP(self.state_dim, [64], self.hidden_dim // 2)
        
        # 输出头
        combined_dim = self.hidden_dim + self.hidden_dim // 2
        self.head = YopoHead2D(combined_dim, self.num_primitives, output_per_primitive=7)
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    def forward(self, lidar: torch.Tensor, state: torch.Tensor) -> tuple:
        """
        前向传播
        
        Args:
            lidar: [batch, num_beams] 归一化的激光数据
            state: [batch, 6] 归一化的状态 [vx, vy, ax, ay, goal_x, goal_y]
            
        Returns:
            endstate: [batch, num_primitives, 6] 终止状态偏移 (tanh激活)
            score: [batch, num_primitives] 轨迹评分 (softplus激活)
        """
        # 提取特征
        lidar_feat = self.lidar_backbone(lidar)
        state_feat = self.state_encoder(state)
        
        # 融合特征
        combined = torch.cat([lidar_feat, state_feat], dim=-1)
        
        # 输出
        output = self.head(combined)  # [batch, num_primitives, 7]
        
        # 分离终止状态和评分
        endstate = torch.tanh(output[:, :, :6])  # [batch, num_primitives, 6]
        score = F.softplus(output[:, :, 6])  # [batch, num_primitives]
        
        return endstate, score
    
    def inference(self, lidar: torch.Tensor, state: torch.Tensor) -> tuple:
        """
        推理模式 (包含状态归一化和反归一化)
        
        Args:
            lidar: [batch, num_beams] 归一化的激光数据
            state: [batch, 6] 原始状态 (机体坐标系)
            
        Returns:
            endstate: [batch, num_primitives, 6] 终止状态 (机体坐标系)
            score: [batch, num_primitives]
        """
        # 归一化状态
        state_normalized = self.state_transform.normalize_state(state)
        
        # 前向传播
        endstate_pred, score = self.forward(lidar, state_normalized)
        
        # 反归一化终止状态
        endstate = self.state_transform.denormalize_endstate(endstate_pred)
        
        return endstate, score
    
    def select_best_trajectory(
        self,
        endstate: torch.Tensor,
        score: torch.Tensor
    ) -> tuple:
        """
        选择最优轨迹
        
        Args:
            endstate: [batch, num_primitives, 6]
            score: [batch, num_primitives]
            
        Returns:
            best_endstate: [batch, 6]
            best_idx: [batch]
        """
        # 选择得分最低的轨迹
        best_idx = torch.argmin(score, dim=-1)  # [batch]
        
        batch_idx = torch.arange(endstate.shape[0], device=endstate.device)
        best_endstate = endstate[batch_idx, best_idx]  # [batch, 6]
        
        return best_endstate, best_idx


if __name__ == "__main__":
    # 测试网络
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    net = YopoNetwork2D().to(device)
    print(net)
    
    # 测试输入
    batch_size = 4
    lidar = torch.randn(batch_size, cfg['network']['input_dim']).to(device)
    state = torch.randn(batch_size, cfg['network']['state_dim']).to(device)
    
    # 前向传播
    endstate, score = net(lidar, state)
    print(f"Endstate shape: {endstate.shape}")
    print(f"Score shape: {score.shape}")
    
    # 推理
    net.eval()
    with torch.no_grad():
        endstate, score = net.inference(lidar, state)
        best_endstate, best_idx = net.select_best_trajectory(endstate, score)
    
    print(f"Best endstate shape: {best_endstate.shape}")
    print(f"Best idx: {best_idx}")
    
    # 参数数量
    num_params = sum(p.numel() for p in net.parameters())
    print(f"Total parameters: {num_params:,}")
