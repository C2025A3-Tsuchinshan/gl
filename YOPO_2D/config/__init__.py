import os
import yaml
from typing import Any, Dict


class Config:
    """全局配置管理器"""
    
    _instance = None
    _data: Dict[str, Any] = {}
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._load_config()
        return cls._instance
    
    def _load_config(self):
        """加载配置文件"""
        config_path = os.path.join(os.path.dirname(__file__), "config.yaml")
        with open(config_path, 'r', encoding='utf-8') as f:
            self._data = yaml.safe_load(f)
        
        # 计算派生参数
        self._compute_derived_params()
    
    def _compute_derived_params(self):
        """计算派生参数"""
        traj = self._data['trajectory']
        robot = self._data['robot']
        
        # 轨迹时间 = 2 * 规划距离 / 最大速度
        traj['segment_time'] = 2 * traj['planning_horizon'] / robot['max_vel']
        
        # 总轨迹数
        traj['num_primitives'] = traj['num_directions']
    
    def __getitem__(self, key: str) -> Any:
        """支持 cfg['env'] 方式访问"""
        return self._data[key]
    
    def __setitem__(self, key: str, value: Any):
        """支持 cfg['env'] = value 方式设置"""
        self._data[key] = value
    
    def get(self, *keys, default=None):
        """支持嵌套访问 cfg.get('env', 'map_size')"""
        data = self._data
        for key in keys:
            if isinstance(data, dict) and key in data:
                data = data[key]
            else:
                return default
        return data
    
    def reload(self):
        """重新加载配置"""
        self._load_config()


# 全局配置实例
cfg = Config()
