"""
2D YOPO 损失函数
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import cfg


class SafetyLoss2D(nn.Module):
    """安全损失 - 基于ESDF的避障"""
    
    def __init__(self, esdf_maps: list = None):
        """
        Args:
            esdf_maps: 预计算的ESDF地图列表 [(H, W), ...]
        """
        super().__init__()
        
        traj_cfg = cfg['trajectory']
        
        self.d0 = traj_cfg['safe_distance']
        self.robot_r = traj_cfg['robot_inflation']
        self.segment_time = traj_cfg['segment_time']
        self.num_eval_points = 20
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # ESDF相关
        self.esdf_maps = None
        self.map_info = None  # {'size': [x, y], 'resolution': r}
        
        if esdf_maps is not None:
            self.set_esdf_maps(esdf_maps)
    
    def set_esdf_maps(self, esdf_maps: list, map_info: dict = None):
        """设置ESDF地图"""
        self.esdf_maps = [torch.tensor(m, dtype=torch.float32, device=self.device) for m in esdf_maps]
        self.map_info = map_info or {
            'size': cfg['env']['map_size'],
            'resolution': cfg['env']['resolution']
        }
    
    def query_distance(self, positions: torch.Tensor, map_idx: torch.Tensor) -> torch.Tensor:
        """
        查询位置到最近障碍物的距离
        
        Args:
            positions: [batch, N, 2] 世界坐标
            map_idx: [batch] 地图索引
            
        Returns:
            distances: [batch, N] 距离值 (meters)
        """
        batch_size, N, _ = positions.shape
        
        if self.esdf_maps is None:
            return torch.ones(batch_size, N, device=self.device) * self.d0 * 2
        
        resolution = self.map_info['resolution']
        map_size = self.map_info['size']
        
        distances = torch.zeros(batch_size, N, device=self.device)
        
        for b in range(batch_size):
            esdf = self.esdf_maps[map_idx[b].item() % len(self.esdf_maps)]
            H, W = esdf.shape
            
            # 转换为栅格坐标
            grid_x = (positions[b, :, 0] / resolution).long().clamp(0, H - 1)
            grid_y = (positions[b, :, 1] / resolution).long().clamp(0, W - 1)
            
            # 查询距离
            distances[b] = esdf[grid_x, grid_y] * resolution
        
        return distances
    
    def compute_cost(self, distance: torch.Tensor) -> torch.Tensor:
        """
        计算安全代价
        
        使用三段式代价函数:
        - d > d0: 0
        - r < d <= d0: (d - d0)^2
        - d <= r: (d - d0)^2 + (r - d)^3 / 3
        """
        d0 = self.d0
        r = self.robot_r
        
        cost = torch.zeros_like(distance)
        
        # 中间区域
        mask_mid = (distance > r) & (distance <= d0)
        cost[mask_mid] = (distance[mask_mid] - d0) ** 2
        
        # 危险区域
        mask_danger = distance <= r
        cost[mask_danger] = (distance[mask_danger] - d0) ** 2 + (r - distance[mask_danger]) ** 3 / 3
        
        return cost
    
    def forward(
        self,
        start_state: torch.Tensor,
        end_state: torch.Tensor,
        map_idx: torch.Tensor
    ) -> torch.Tensor:
        """
        计算安全损失
        
        Args:
            start_state: [batch, 3, 2] = [[px, py], [vx, vy], [ax, ay]]
            end_state: [batch, 3, 2]
            map_idx: [batch] 地图索引
            
        Returns:
            cost: [batch] 安全代价
        """
        batch_size = start_state.shape[0]
        
        # 生成轨迹采样点
        t = torch.linspace(0, self.segment_time, self.num_eval_points, device=self.device)
        t = t.view(1, -1, 1)  # [1, N, 1]
        
        # 五次多项式系数 (简化: 使用线性插值)
        alpha = t / self.segment_time  # [1, N, 1]
        
        # 插值位置
        start_pos = start_state[:, 0:1, :]  # [batch, 1, 2]
        end_pos = end_state[:, 0:1, :]  # [batch, 1, 2]
        
        # 使用三次Hermite插值
        start_vel = start_state[:, 1:2, :]
        end_vel = end_state[:, 1:2, :]
        
        # H00, H10, H01, H11
        h00 = 2*alpha**3 - 3*alpha**2 + 1
        h10 = alpha**3 - 2*alpha**2 + alpha
        h01 = -2*alpha**3 + 3*alpha**2
        h11 = alpha**3 - alpha**2
        
        positions = (h00 * start_pos + h10 * self.segment_time * start_vel + 
                    h01 * end_pos + h11 * self.segment_time * end_vel)  # [batch, N, 2]
        
        # 查询距离
        distances = self.query_distance(positions, map_idx)  # [batch, N]
        
        # 计算代价
        costs = self.compute_cost(distances)  # [batch, N]
        
        # 平均代价
        return costs.mean(dim=-1)  # [batch]


class SmoothnessLoss2D(nn.Module):
    """平滑性损失 - 最小化Jerk"""
    
    def __init__(self):
        super().__init__()
        self.segment_time = cfg['trajectory']['segment_time']
    
    def forward(
        self,
        start_state: torch.Tensor,
        end_state: torch.Tensor
    ) -> torch.Tensor:
        """
        计算平滑性损失 (近似Jerk积分)
        
        Args:
            start_state: [batch, 3, 2] = [[px, py], [vx, vy], [ax, ay]]
            end_state: [batch, 3, 2]
            
        Returns:
            cost: [batch]
        """
        # 加速度变化量作为Jerk的近似
        start_acc = start_state[:, 2, :]  # [batch, 2]
        end_acc = end_state[:, 2, :]  # [batch, 2]
        
        jerk_approx = (end_acc - start_acc) / self.segment_time
        
        # Jerk平方的积分近似
        cost = (jerk_approx ** 2).sum(dim=-1) * self.segment_time
        
        return cost


class AccelerationLoss2D(nn.Module):
    """加速度损失"""
    
    def __init__(self):
        super().__init__()
        self.segment_time = cfg['trajectory']['segment_time']
        self.max_acc = cfg['robot']['max_acc']
    
    def forward(
        self,
        start_state: torch.Tensor,
        end_state: torch.Tensor
    ) -> torch.Tensor:
        """
        计算加速度损失
        
        Args:
            start_state: [batch, 3, 2]
            end_state: [batch, 3, 2]
            
        Returns:
            cost: [batch]
        """
        start_acc = start_state[:, 2, :]
        end_acc = end_state[:, 2, :]
        
        # 加速度平方的平均
        acc_sq = (start_acc ** 2 + end_acc ** 2) / 2
        cost = acc_sq.sum(dim=-1)
        
        return cost


class GuidanceLoss2D(nn.Module):
    """引导损失 - 朝向目标"""
    
    def __init__(self):
        super().__init__()
        self.planning_horizon = cfg['trajectory']['planning_horizon']
    
    def forward(
        self,
        start_state: torch.Tensor,
        end_state: torch.Tensor,
        goal: torch.Tensor
    ) -> torch.Tensor:
        """
        计算引导损失
        
        Args:
            start_state: [batch, 3, 2]
            end_state: [batch, 3, 2]
            goal: [batch, 2] 世界坐标系下的目标
            
        Returns:
            cost: [batch]
        """
        start_pos = start_state[:, 0, :]  # [batch, 2]
        end_pos = end_state[:, 0, :]  # [batch, 2]
        
        # 轨迹方向
        traj_dir = end_pos - start_pos  # [batch, 2]
        
        # 目标方向
        goal_dir = goal - start_pos  # [batch, 2]
        goal_dist = torch.norm(goal_dir, dim=-1, keepdim=True).clamp(min=1e-6)
        goal_dir_norm = goal_dir / goal_dist
        
        # 投影损失: 轨迹在目标方向上的投影
        projection = (traj_dir * goal_dir_norm).sum(dim=-1)  # [batch]
        
        # 我们希望投影越大越好, 所以损失为负投影
        # 同时考虑垂直分量
        perp = traj_dir - projection.unsqueeze(-1) * goal_dir_norm
        perp_dist = torch.norm(perp, dim=-1)
        
        # 组合损失
        parallel_loss = (goal_dist.squeeze(-1).clamp(max=self.planning_horizon * 2) - projection).abs()
        perp_loss = perp_dist
        
        cost = parallel_loss + 0.5 * perp_loss
        
        return cost


class YopoLoss2D(nn.Module):
    """YOPO 2D 综合损失"""
    
    def __init__(self, esdf_maps: list = None):
        super().__init__()
        
        traj_cfg = cfg['trajectory']
        
        self.w_guidance = traj_cfg['w_guidance']
        self.w_smoothness = traj_cfg['w_smoothness']
        self.w_safety = traj_cfg['w_safety']
        self.w_acceleration = traj_cfg['w_acceleration']
        
        self.safety_loss = SafetyLoss2D(esdf_maps)
        self.smoothness_loss = SmoothnessLoss2D()
        self.acceleration_loss = AccelerationLoss2D()
        self.guidance_loss = GuidanceLoss2D()
        
        self._normalize_weights()
        
        print("---------- 2D Loss Weights ----------")
        print(f"| {'guidance':<12} = {self.w_guidance:>6.3f} |")
        print(f"| {'smoothness':<12} = {self.w_smoothness:>6.3f} |")
        print(f"| {'safety':<12} = {self.w_safety:>6.3f} |")
        print(f"| {'acceleration':<12} = {self.w_acceleration:>6.3f} |")
        print("-------------------------------------")
    
    def _normalize_weights(self):
        """根据速度归一化权重"""
        vel_scale = cfg['robot']['max_vel'] / 1.0
        # 类似3D版本的归一化
        self.w_smoothness = self.w_smoothness / (vel_scale ** 3)
        self.w_acceleration = self.w_acceleration / (vel_scale ** 2)
    
    def set_esdf_maps(self, esdf_maps: list, map_info: dict = None):
        """设置ESDF地图"""
        self.safety_loss.set_esdf_maps(esdf_maps, map_info)
    
    def forward(
        self,
        start_state: torch.Tensor,
        end_state: torch.Tensor,
        goal: torch.Tensor,
        map_idx: torch.Tensor
    ) -> tuple:
        """
        计算总损失
        
        Args:
            start_state: [batch, 3, 2] 世界坐标系
            end_state: [batch, 3, 2] 世界坐标系
            goal: [batch, 2] 世界坐标系
            map_idx: [batch]
            
        Returns:
            total_cost: [batch]
            costs_dict: 各项损失的字典
        """
        safety_cost = self.safety_loss(start_state, end_state, map_idx)
        smoothness_cost = self.smoothness_loss(start_state, end_state)
        acceleration_cost = self.acceleration_loss(start_state, end_state)
        guidance_cost = self.guidance_loss(start_state, end_state, goal)
        
        total_cost = (
            self.w_safety * safety_cost +
            self.w_smoothness * smoothness_cost +
            self.w_acceleration * acceleration_cost +
            self.w_guidance * guidance_cost
        )
        
        return total_cost, {
            'safety': safety_cost,
            'smoothness': smoothness_cost,
            'acceleration': acceleration_cost,
            'guidance': guidance_cost
        }


if __name__ == "__main__":
    # 测试损失函数
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    loss_fn = YopoLoss2D()
    
    batch_size = 4
    start_state = torch.randn(batch_size, 3, 2, device=device)
    end_state = torch.randn(batch_size, 3, 2, device=device)
    goal = torch.randn(batch_size, 2, device=device) * 10
    map_idx = torch.zeros(batch_size, dtype=torch.long, device=device)
    
    total_cost, costs_dict = loss_fn(start_state, end_state, goal, map_idx)
    
    print(f"Total cost: {total_cost}")
    print(f"Costs dict: {costs_dict}")
