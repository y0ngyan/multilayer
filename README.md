# Multilayer SOGM (Sliding Occupancy Grid Map)

[![Ask DeepWiki](https://deepwiki.com/badge.svg)](https://deepwiki.com/y0ngyan/multilayer)

一个基于 ROS 的多层级滑动窗口占据栅格地图库，用于机器人实时三维环境建图。支持 **深度相机** 和 **LiDAR 点云** 两种传感器输入模式。

## 📋 目录

- [特性](#-特性)
- [系统架构](#-系统架构)
- [依赖项](#-依赖项)
- [安装](#-安装)
- [快速开始](#-快速开始)
- [配置说明](#-配置说明)
- [节点与话题](#-节点与话题)
- [工具脚本](#-工具脚本)
- [参数调优指南](#-参数调优指南)

---

## ✨ 特性

- **多层级体素结构**：采用 Block → Voxel → Subvoxel 三层级体素结构，支持自适应分辨率建图
- **滑动窗口机制**：地图随机器人位置滑动，无需维护全局大地图
- **双传感器模式**：
  - 深度相机模式 (针孔投影模型)
  - LiDAR 点云模式 (球面投影模型)
- **概率更新**：基于贝叶斯概率模型进行占据状态更新
- **深度图金字塔**：多分辨率深度图处理，提升大范围体素投影效率
- **对象池管理**：线程安全的 Voxel/Block 内存池，减少动态内存分配开销
- **多线程处理**：支持并行体素投影与状态更新

---

## 🏗️ 系统架构

### 核心数据结构

```
Block (块)
├── occupancy_value_    // 块整体占据概率
├── voxels_[]          // 体素指针数组
└── LayerType          // 层级类型标识

    Voxel (体素)
    ├── occupancy_value_    // 体素占据概率
    ├── subvoxel_values_[]  // 子体素概率值数组
    └── LayerType           // 层级类型标识

        Subvoxel (子体素)
        └── probability_value  // 占据概率值 (存储在 Voxel.subvoxel_values_ 中)
```

### 主要类

| 类名 | 描述 |
|------|------|
| `SOGMMap` | 深度相机模式的滑动栅格地图核心类 |
| `PCSOGMMap` | LiDAR 点云模式的滑动栅格地图核心类 |
| `RayCaster` | 3D-DDA 射线投射器，用于射线追踪 |
| `ObjectPool<T>` | 泛型线程安全对象池 |
| `PointCloudToDepthMap` | 点云到球面深度图的转换器 |

### 投影状态机

```
VoxelProjectionStatus
├── BEHIND_CAMERA   // 在相机后方
├── OUT_OF_IMAGE    // 超出图像范围
├── NO_DATA         // 无深度数据
├── NO_VALID_DATA   // 无有效深度
├── LESS_VALID_DATA // 有效数据不足
├── OCCLUDED        // 被遮挡
├── FREE            // 空闲
├── OCCUPIED        // 占据
└── NOT_MATCHED     // 深度不匹配
```

---

## 📦 依赖项

### ROS 依赖
- `roscpp`, `rospy`
- `std_msgs`, `sensor_msgs`, `geometry_msgs`
- `nav_msgs`
- `cv_bridge`
- `pcl_ros`, `pcl_conversions`
- `message_runtime`
- `tf`

### 系统依赖
- **OpenCV** (≥3.0)
- **PCL** (≥1.7)
- **Eigen3**
- **C++17**

---

## 🔧 安装

```bash
# 1. 将包放入 catkin 工作空间
cd ~/catkin_ws/src
git clone <repository_url> multilayer

# 2. 安装依赖
rosdep install --from-paths . --ignore-src -r -y

# 3. 编译
cd ~/catkin_ws
catkin_make
# 或使用 catkin build
catkin build multilayer

# 4. 刷新环境
source devel/setup.bash
```

---

## 🚀 快速开始

### LiDAR 点云模式

```bash
# 启动节点
roslaunch multilayer pointcloud_multilayer_map.launch

# 播放数据包 (示例)
rosbag play HKUdense2.bag --topic /Odometry /uav1/cloud_mid360_body
```

### 深度相机模式

```bash
# 启动节点
roslaunch multilayer local_multilayer_map.launch

# 播放数据包 (示例)
rosbag play uHumans2_apartment_s1_00h.bag --topic /tesse/odom /tesse/depth_cam/mono/image_raw
```

---

## ⚙️ 配置说明

配置文件位于 `config/` 目录：

| 配置文件 | 用途 |
|----------|------|
| `pointcloud_multilayer_map.yaml` | LiDAR 点云模式配置 |
| `multilayer_map.yaml` | 深度相机模式配置 |

### 核心参数

#### OccMap (地图参数)

```yaml
OccMap:
  resolution: 0.05       # 基础分辨率 (m)
  map_x: 120             # 地图 X 维度 (m)
  map_y: 120             # 地图 Y 维度 (m)
  map_z: 30              # 地图 Z 维度 (m)
  voxel_depth: 2         # 体素细分深度 (每个 Block 边长 = resolution * 2^voxel_depth)
  block_depth: 3         # 块细分深度

  near_distance_threshold: 15.0   # 近距离阈值 (m)，近处使用更高分辨率
  far_distance_threshold: 30.0    # 远距离阈值 (m)

  # 有效像素比例阈值
  min_valid_ratio_sub: 0.5        # 子体素层
  min_valid_ratio_voxel: 0.25     # 体素层
  min_valid_ratio_block: 0.25     # 块层

  # 深度图金字塔
  enable_depth_preprocessing: 1   # 启用积分图/金字塔预处理
  pyramid_area_threshold_level0: 256   # 各层级投影面积阈值
  pyramid_area_threshold_level1: 512
  pyramid_area_threshold_level2: 2048
  pyramid_area_threshold_level3: 4096
```

#### Probability (概率参数)

```yaml
Probability:
  p_hit: 0.85            # 命中更新概率
  p_miss: 0.4            # 未命中更新概率
  p_min: 0.12            # 最小概率阈值
  p_max: 0.97            # 最大概率阈值
  p_occ: 0.75            # 占据判定阈值
```

#### LiDAR (激光雷达参数)

```yaml
LiDAR:
  # Livox Mid-360 预设
  fov_theta_range: [-180.0, 180.0]    # 水平 FOV (度)
  fov_phi_range: [-7.0, 52.0]         # 垂直 FOV (度)
  fov_depth: [80.0]                    # 最大探测距离 (m)
  sensor_res_hor: [1.8]               # 水平分辨率 (度)
  sensor_res_vert: [0.6]              # 垂直分辨率 (度)

  depth_mindist: 1.0                  # 最小有效深度 (m)
  k_depth_scaling_factor: 1000        # 深度缩放因子

  # 传感器到机体坐标变换
  R_C_2_B: !!opencv-matrix
    rows: 3
    cols: 3
    dt: d
    data: [1, 0, 0, 0, 1, 0, 0, 0, 1]  # 单位矩阵 (传感器与机体重合)
```

#### DepthCamera (深度相机参数)

```yaml
DepthCamera:
  height: 400
  width: 640
  fx: 286.88              # 焦距 fx
  fy: 286.61              # 焦距 fy
  cx: 317.05              # 主点 cx
  cy: 199.12              # 主点 cy

  depth_maxdist: 40.0     # 最大深度 (m)
  depth_mindist: 0.05     # 最小深度 (m)
  k_depth_scaling_factor: 1000   # 深度图缩放因子 (mm -> m)
```

### 预设 LiDAR 配置

配置文件中包含多种 LiDAR 预设配置 (在 YAML 中已注释)：

- **Livox Avia**: 非重复扫描模式
- **Livox Mid-360**: 360° 扫描
- **KITTI (Velodyne HDL-64E)**: 64 线激光雷达
- **Newer College (Ouster OS1-128)**: 128 线激光雷达

---

## 📡 节点与话题

### pointcloud_multilayer_node (LiDAR 模式)

**订阅话题：**
| 话题 | 类型 | 描述 |
|------|------|------|
| `/odom` | `nav_msgs/Odometry` | 里程计数据 |
| `/pointcloud` | `sensor_msgs/PointCloud2` | 点云数据 |

**发布话题：**
| 话题 | 类型 | 描述 |
|------|------|------|
| `/local_map_state` | `multilayer/VoxelGridMsgArray` | 局部地图体素状态 |
| `/local_update_range` | `visualization_msgs/Marker` | 局部更新范围可视化 |
| `/slide_global_map_range` | `visualization_msgs/Marker` | 滑动窗口范围可视化 |
| `/generated_depth` | `sensor_msgs/Image` | 生成的球面投影深度图 |

### multilayer_node (深度相机模式)

**订阅话题：**
| 话题 | 类型 | 描述 |
|------|------|------|
| `/odom` | `nav_msgs/Odometry` | 里程计数据 |
| `/depth` | `sensor_msgs/Image` | 深度图像 |

### local_map_visualizer_node

可视化局部地图体素状态到 RViz。

### 自定义消息

```
# VoxelGridMsg.msg
geometry_msgs/Point position   # 体素中心位置
uint8 layer                    # 层级: 0=BLOCK, 1=VOXEL, 2=SUBVOXEL

# VoxelGridMsgArray.msg
Header header
VoxelGridMsg[] voxels
```

---

## 🛠️ 工具脚本

位于 `scripts/` 目录：

| 脚本 | 描述 |
|------|------|
| `point2depth.py` | 点云转深度图转换器 (ROS 节点) |
| `vis_depth.py` | 深度图交互式可视化工具，点击显示原始深度值 |
| `depth_to_bin.py` | 深度图转二进制文件 |
| `extract_images_from_bag.py` | 从 rosbag 提取图像 |
| `merge_bag.py` | 合并多个 rosbag |
| `parse_topic.py` | 解析话题数据 |
| `trim_rosbag_tail.py` | 裁剪 rosbag 尾部 |

### 使用示例

```bash
# 深度图可视化
rosrun multilayer vis_depth.py _depth_image_topic:=/generated_depth _max_depth_viz:=80.0

# 点云转深度图
rosrun multilayer point2depth.py _lidar_topic:=/livox/pointcloud2
```

---

## 🎯 参数调优指南

### 体素投影半径

> **关键参数**：过大的投影半径会导致不同分辨率层级间出现空洞

- `sub_radius_ratio`: 子体素投影半径比例 (建议 0.3)
- `voxel_radius_ratio`: 体素投影半径比例 (建议 0.3)
- `block_radius_ratio`: 块投影半径比例 (建议 0.5)

### 深度差阈值

> **影响最大的参数**：如果最大值和最小值差异过大，建议取中心点数据

- `depth_threshold_subvoxel`: 子体素深度差阈值 (0.0 = 禁用)
- `depth_threshold_voxel`: 体素深度差阈值
- `depth_threshold_block`: 块深度差阈值

### 距离自适应

```yaml
valid_ratio_base: 1.0        # 基础比例 (近距离)
valid_ratio_min: 0.5         # 最小比例 (远距离衰减后)
distance_decay_rate: 0.10    # 距离衰减系数
consistency_factor: 1.0      # 一致性因子
```

### 性能优化

```yaml
enable_depth_preprocessing: 1    # 启用深度图预处理 (积分图 + 金字塔)
min_sample_pixels: 2             # 最小采样像素数
max_std_dev: 2.0                 # 最大标准差阈值
```

---

## 📂 项目结构

```
multilayer/
├── CMakeLists.txt
├── package.xml
├── README.md
│
├── config/                          # 配置文件
│   ├── pointcloud_multilayer_map.yaml  # LiDAR 配置
│   ├── multilayer_map.yaml             # 深度相机配置
│   └── *.rviz                          # RViz 配置
│
├── include/                         # 头文件
│   ├── MultiLayerSOGMMap.hpp           # 深度相机模式核心类
│   ├── PointcloudMultiLayerSOGMMap.hpp # LiDAR 模式核心类
│   ├── RayCast.hpp                     # 射线投射器
│   ├── ObjectPool.hpp                  # 对象池
│   ├── converter.hpp                   # 点云转换器
│   └── ros_converter.hpp               # ROS 消息转换
│
├── src/                             # 源文件
│   ├── MultiLayerSOGMMap.cpp
│   ├── PointcloudMultiLayerSOGMMap.cpp
│   ├── RayCast.cpp
│   └── converter.cpp
│
├── msg/                             # 自定义消息
│   ├── VoxelGridMsg.msg
│   └── VoxelGridMsgArray.msg
│
├── launch/                          # Launch 文件
│   ├── pointcloud_multilayer_map.launch
│   ├── local_multilayer_map.launch
│   └── *.rviz
│
├── test/                            # 测试节点
│   ├── pointcloud_multilayer_node.cpp   # LiDAR 模式节点
│   ├── multilayer_node.cpp              # 深度相机模式节点
│   ├── local_map_visualizer_node.cpp    # 可视化节点
│   └── converter_node.cpp               # 转换器节点
│
└── scripts/                         # Python 工具脚本
    ├── point2depth.py
    ├── vis_depth.py
    └── ...
```

---

## 📄 License

TODO

---

## 👤 Maintainer

- **yy** (yy@todo.todo)
