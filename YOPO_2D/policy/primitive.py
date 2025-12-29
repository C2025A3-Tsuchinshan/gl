"""
2D运动基元 (Motion Primitives)
类似YOLO的锚点机制
"""

import numpy as np
import torch
from typing import Tuple, Optional
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import cfg


class LatticePrimitive2D:
    """2D栅格运动基元"""
    
    _instance = None
    
    @classmethod
    def get_instance(cls):
        """单例模式"""
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance
    
    def __init__(self):
        traj_cfg = cfg['trajectory']
        robot_cfg = cfg['robot']
        
        # 参数
        self.num_directions = traj_cfg['num_directions']
        self.direction_fov = np.deg2rad(traj_cfg['direction_fov'])
        self.planning_horizon = traj_cfg['planning_horizon']
        self.segment_time = traj_cfg['segment_time']
        self.max_vel = robot_cfg['max_vel']
        self.max_acc = robot_cfg['max_acc']
        
        # 设备
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # 计算基元方向角度 (以机器人朝向为中心)
        if self.num_directions == 1:
            self.angles = np.array([0.0])
        else:
            self.angles = np.linspace(
                -self.direction_fov / 2,
                self.direction_fov / 2,
                self.num_directions
            )
        
        # 基元终点位置 (机体坐标系)
        self.end_positions = np.stack([
            np.cos(self.angles) * self.planning_horizon,
            np.sin(self.angles) * self.planning_horizon
        ], axis=1)  # [num_directions, 2]
        
        # 转为torch tensor
        self.angles_tensor = torch.tensor(self.angles, dtype=torch.float32, device=self.device)
        self.end_positions_tensor = torch.tensor(self.end_positions, dtype=torch.float32, device=self.device)
        
        self._print_params()
    
    def _print_params(self):
        """打印参数"""
        print("---------- 2D Primitive Params ----------")
        print(f"| {'num_directions':<16} = {self.num_directions:>6} |")
        print(f"| {'direction_fov':<16} = {np.rad2deg(self.direction_fov):>6.1f}° |")
        print(f"| {'planning_horizon':<16} = {self.planning_horizon:>6.1f}m |")
        print(f"| {'segment_time':<16} = {self.segment_time:>6.2f}s |")
        print(f"| {'max_vel':<16} = {self.max_vel:>6.1f}m/s |")
        print("-----------------------------------------")
    
    def get_primitive_endpoints(self, batch_size: int = 1) -> torch.Tensor:
        """
        获取所有基元的终点位置 (机体坐标系)
        
        Returns:
            endpoints: [batch_size, num_directions, 2]
        """
        return self.end_positions_tensor.unsqueeze(0).expand(batch_size, -1, -1)
    
    def get_primitive_angles(self) -> torch.Tensor:
        """
        获取所有基元的方向角度
        
        Returns:
            angles: [num_directions]
        """
        return self.angles_tensor
    
    def transform_to_world(
        self,
        endpoints_body: torch.Tensor,
        position: torch.Tensor,
        heading: torch.Tensor
    ) -> torch.Tensor:
        """
        将机体坐标系的终点转换到世界坐标系
        
        Args:
            endpoints_body: [batch_size, num_directions, 2] 机体系终点
            position: [batch_size, 2] 世界系位置
            heading: [batch_size] 朝向角
            
        Returns:
            endpoints_world: [batch_size, num_directions, 2]
        """
        batch_size = endpoints_body.shape[0]
        
        # 构建旋转矩阵
        cos_h = torch.cos(heading)
        sin_h = torch.sin(heading)
        R = torch.stack([
            torch.stack([cos_h, -sin_h], dim=-1),
            torch.stack([sin_h, cos_h], dim=-1)
        ], dim=-2)  # [batch_size, 2, 2]
        
        # 旋转 + 平移
        endpoints_world = torch.einsum('bij,bnj->bni', R, endpoints_body) + position.unsqueeze(1)
        
        return endpoints_world
    
    def get_default_end_state(
        self,
        start_vel: torch.Tensor,
        primitive_idx: int = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        获取默认的终止状态
        
        Args:
            start_vel: [batch_size, 2] 起始速度
            primitive_idx: 基元索引 (None表示所有基元)
            
        Returns:
            end_pos, end_vel, end_acc: 终止状态
        """
        batch_size = start_vel.shape[0]
        
        if primitive_idx is not None:
            end_pos = self.end_positions_tensor[primitive_idx].unsqueeze(0).expand(batch_size, -1)
            # 终止速度朝向基元方向
            angle = self.angles_tensor[primitive_idx]
            speed = torch.norm(start_vel, dim=-1, keepdim=True).clamp(min=0.5)
            end_vel = speed * torch.stack([torch.cos(angle), torch.sin(angle)], dim=-1).expand(batch_size, -1)
        else:
            end_pos = self.end_positions_tensor.unsqueeze(0).expand(batch_size, -1, -1)
            angles = self.angles_tensor.unsqueeze(0).expand(batch_size, -1)
            speed = torch.norm(start_vel, dim=-1, keepdim=True).clamp(min=0.5)
            end_vel = speed.unsqueeze(-1) * torch.stack([
                torch.cos(angles), torch.sin(angles)
            ], dim=-1)
        
        end_acc = torch.zeros_like(end_vel)
        
        return end_pos, end_vel, end_acc


class StateTransform2D:
    """2D状态变换"""
    
    def __init__(self):
        robot_cfg = cfg['robot']
        traj_cfg = cfg['trajectory']
        
        self.max_vel = robot_cfg['max_vel']
        self.max_acc = robot_cfg['max_acc']
        self.goal_length = traj_cfg['planning_horizon'] * 2
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    def normalize_state(self, state: torch.Tensor) -> torch.Tensor:
        """
        归一化状态
        
        Args:
            state: [batch_size, 6] = [vx, vy, ax, ay, goal_x, goal_y]
            
        Returns:
            normalized: [batch_size, 6]
        """
        vel = state[:, :2] / self.max_vel
        acc = state[:, 2:4] / self.max_acc
        goal = state[:, 4:6] / self.goal_length
        
        return torch.cat([vel, acc, goal], dim=-1)
    
    def denormalize_endstate(self, endstate: torch.Tensor) -> torch.Tensor:
        """
        反归一化终止状态
        
        Args:
            endstate: [batch_size, num_primitives, 6] = [dx, dy, dvx, dvy, dax, day] (normalized offsets)
            
        Returns:
            denormalized: [batch_size, num_primitives, 6]
        """
        primitives = LatticePrimitive2D.get_instance()
        
        # 基元终点作为锚点
        anchors = primitives.end_positions_tensor  # [num_primitives, 2]
        
        # 位置偏移
        pos_offset = endstate[:, :, :2] * primitives.planning_horizon * 0.5
        pos = anchors.unsqueeze(0) + pos_offset
        
        # 速度偏移
        vel = endstate[:, :, 2:4] * self.max_vel
        
        # 加速度偏移
        acc = endstate[:, :, 4:6] * self.max_acc
        
        return torch.cat([pos, vel, acc], dim=-1)
    
    def body_to_world(
        self,
        state_body: torch.Tensor,
        position: torch.Tensor,
        heading: torch.Tensor
    ) -> torch.Tensor:
        """
        机体坐标系转世界坐标系
        
        Args:
            state_body: [batch_size, 6] or [batch_size, N, 6]
            position: [batch_size, 2]
            heading: [batch_size]
            
        Returns:
            state_world: same shape as state_body
        """
        squeeze = False
        if state_body.dim() == 2:
            state_body = state_body.unsqueeze(1)
            squeeze = True
        
        batch_size, N, _ = state_body.shape
        
        # 旋转矩阵
        cos_h = torch.cos(heading)
        sin_h = torch.sin(heading)
        R = torch.stack([
            torch.stack([cos_h, -sin_h], dim=-1),
            torch.stack([sin_h, cos_h], dim=-1)
        ], dim=-2)  # [batch_size, 2, 2]
        
        # 分离位置、速度、加速度
        pos_body = state_body[:, :, :2]
        vel_body = state_body[:, :, 2:4]
        acc_body = state_body[:, :, 4:6]
        
        # 旋转
        pos_world = torch.einsum('bij,bnj->bni', R, pos_body) + position.unsqueeze(1)
        vel_world = torch.einsum('bij,bnj->bni', R, vel_body)
        acc_world = torch.einsum('bij,bnj->bni', R, acc_body)
        
        state_world = torch.cat([pos_world, vel_world, acc_world], dim=-1)
        
        if squeeze:
            state_world = state_world.squeeze(1)
        
        return state_world
    
    def world_to_body(
        self,
        state_world: torch.Tensor,
        position: torch.Tensor,
        heading: torch.Tensor
    ) -> torch.Tensor:
        """
        世界坐标系转机体坐标系
        """
        squeeze = False
        if state_world.dim() == 2:
            state_world = state_world.unsqueeze(1)
            squeeze = True
        
        batch_size, N, _ = state_world.shape
        
        # 逆旋转矩阵
        cos_h = torch.cos(-heading)
        sin_h = torch.sin(-heading)
        R_inv = torch.stack([
            torch.stack([cos_h, -sin_h], dim=-1),
            torch.stack([sin_h, cos_h], dim=-1)
        ], dim=-2)
        
        pos_world = state_world[:, :, :2]
        vel_world = state_world[:, :, 2:4]
        acc_world = state_world[:, :, 4:6]
        
        pos_body = torch.einsum('bij,bnj->bni', R_inv, pos_world - position.unsqueeze(1))
        vel_body = torch.einsum('bij,bnj->bni', R_inv, vel_world)
        acc_body = torch.einsum('bij,bnj->bni', R_inv, acc_world)
        
        state_body = torch.cat([pos_body, vel_body, acc_body], dim=-1)
        
        if squeeze:
            state_body = state_body.squeeze(1)
        
        return state_body


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    
    # 测试运动基元
    primitives = LatticePrimitive2D()
    
    # 可视化基元
    fig, ax = plt.subplots(figsize=(8, 8))
    
    # 机器人位置
    robot_pos = np.array([0.0, 0.0])
    robot_heading = 0.0
    
    # 绘制机器人
    ax.plot(robot_pos[0], robot_pos[1], 'go', markersize=15, label='Robot')
    ax.arrow(robot_pos[0], robot_pos[1], 
             np.cos(robot_heading) * 0.5, np.sin(robot_heading) * 0.5,
             head_width=0.2, head_length=0.1, fc='g', ec='g')
    
    # 绘制基元终点
    colors = plt.cm.rainbow(np.linspace(0, 1, primitives.num_directions))
    for i, (pos, angle) in enumerate(zip(primitives.end_positions, primitives.angles)):
        ax.plot([robot_pos[0], pos[0]], [robot_pos[1], pos[1]], 
                '-', color=colors[i], linewidth=2, alpha=0.7)
        ax.plot(pos[0], pos[1], 'o', color=colors[i], markersize=10)
        ax.annotate(f'{np.rad2deg(angle):.0f}°', (pos[0], pos[1]), 
                   fontsize=8, ha='center', va='bottom')
    
    ax.set_xlim(-1, primitives.planning_horizon + 1)
    ax.set_ylim(-primitives.planning_horizon/2 - 1, primitives.planning_horizon/2 + 1)
    ax.set_aspect('equal')
    ax.grid(True)
    ax.set_title('2D Motion Primitives')
    ax.legend()
    
    plt.tight_layout()
    plt.savefig('primitives_test.png')
    plt.show()
