# WNOJ-EKF-LIO

White Noise On Jerk (WNOJ) 模型驱动的 EKF LiDAR-Inertial Odometry 离线系统。

基于 FAST-LIO 的 ikd-Tree 地图管理和点云去畸变框架，将状态模型替换为 WNOJ（18 维状态），并支持 S2 流形上的在线重力方向估计。

## 状态模型

### 基础状态 (18D)

```
x = [p, v, a, φ, ω, α]   (各 3 维)
    位置  速度  加速度  旋转矢量  角速度  角加速度
```

过程模型：White Noise On Jerk，即加加速度 (jerk) 为白噪声。
- 平动：恒定 jerk 模型，`p(t+dt) = p + v·dt + ½·a·dt²`
- 转动：`R(t+dt) = R · Exp(ω·dt + ½·α·dt²)`，含 ω-α 耦合项

### S2 重力估计 (+2D，IMU 传感器自动启用)

当 `imu_enabled = true` 时自动开启。重力方向在 S2 流形上估计：

- **流形约束**：`||g|| = G`（幅值恒定，仅估计方向，2 DOF）
- **误差状态**：切空间中的 2D 向量 δ，通过 retraction `g_new = Exp(B·δ)·g` 投影回 S2
- **过程模型**：`ḡ = 0`（重力常量），无过程噪声
- **IMU 测量 Jacobian**：`∂f_b/∂δg = Rᵀ·[g]×·B`（3×2，仅加速度计行）

初始化：取前 50 个 IMU 加速度计读数的均值，`g_init = -mean_acc / ||mean_acc|| · G`。

### 传感器驱动的增广架构

状态 = 基础 18D WNOJ + Σ(传感器增广)。系统启动时根据传感器配置组装总状态维度。

```
传感器 → 增广映射：
  LiDAR → 无（只观测 p, φ）
  IMU   → S2 重力 (+2D)
  未来 GNSS → position bias (+3D)
```

所有 EKF 运算（predict, update, correct）在**全维度上统一运行**，无论 aug_dim 为多少——公式一致，仅矩阵大小变化。差异只在 H 矩阵中各传感器对应的非零列不同。`AugmentedState` 内部无任何 `if (sensor_enabled)` 分支。

添加新传感器增广：创建新的 estimator 结构体 → 加入 `AugmentedState` 成员 → 在 `total_dim()` 中计入其 `AUG_DIM` → 在 `apply_correction()` 中分发其 retraction。

## EKF 更新

- **IMU 更新**：标准形式 `K = P·Hᵀ·(H·P·Hᵀ + R)⁻¹`，Joseph 协方差更新。H 在全维度上组装：`H_full = [H_base(6×18), H_grav(6×aug)]`
- **LiDAR 更新**：信息形式 `K = (HᵀR⁻¹H + P⁻¹)⁻¹·HᵀR⁻¹`，批处理，迭代重线性化。LiDAR 列的 H 为零，但通过 P_cross 间接修正增广状态
- **点云去畸变**：位置线性插值 + 姿态恒定角速度插值

## 文件结构

```
include/
├── common_lib.h                          # 通用定义 (PointType, G_m_s2 等)
├── so3_math.h                            # SO(3) 运算 (Exp, Log, skew, Jr)
├── s2_math.hpp                           # S2 流形运算 (basis, retract, Jacobian)
├── wnoj_ekf_lio/
│   ├── wnoj_state.hpp                    # WNOJ 18D 状态 + predict_to + 协方差传播
│   ├── wnoj_meas_imu.hpp                 # IMU 测量模型 (比力 + 角速度)
│   ├── wnoj_meas_lidar.hpp               # LiDAR 点-面测量模型
│   ├── wnoj_est_gravity.hpp              # S2 重力增广估计器
│   └── wnoj_aug_state.hpp                # 增广状态管理器
├── ikd-Tree/                             # ikd-Tree (来自 FAST-LIO)
└── json.hpp                              # nlohmann/json

src/
├── wnoj_ekf_lio_runner.cpp               # 主程序 (数据加载 + 主循环)
└── wnoj_ekf_lio_bag_runner.cpp           # bag 版主程序 (直接读 ROS1 .bag)

config/
└── config.json                           # 参数配置

scripts/
└── run_public_wnoj_lio.py              # 公开序列离线运行
```

## 配置参数

### 数据路径
| 参数 | 说明 | 默认值 |
|------|------|--------|
| `lidar_dir` | LiDAR bin 文件目录 | - |
| `imu_path` | IMU binary 文件路径 | - |
| `output_dir` | 输出目录 | - |

### 预处理
| 参数 | 说明 | 默认值 |
|------|------|--------|
| `point_filter_num` | 点云降采样间隔 | 2 |
| `blind` | 近距离盲区 (m) | 2.0 |
| `skip_scans` | 跳过前 N 帧 | 0 |
| `max_scans` | 最大处理帧数 (0=全部) | 0 |
| `lidar_type` | 雷达类型/坐标布局（统一语义）：`racing` (URF→FLU，默认) \| `livox` \| `ouster` (恒等 FLU)。转换器不再旋转，.bin 与 bag 同为原生系 | `racing` |

### 过程噪声
| 参数 | 说明 | 默认值 |
|------|------|--------|
| `Q_xy_jerk` | 水平 jerk 方差 | 800.0 |
| `Q_z_jerk` | 垂直 jerk 方差 | 4000.0 |
| `Q_ang_jerk` | 角 jerk 方差 | 200.0 |

### 测量噪声
| 参数 | 说明 | 默认值 |
|------|------|--------|
| `imu_acc_xy_var` | 加速度计 xy 方差 | 0.002 |
| `imu_acc_z_var` | 加速度计 z 方差 | 0.2 |
| `imu_gyro_var` | 陀螺仪方差 | 1e-5 |
| `lidar_R_noise` | LiDAR 点-面噪声方差 | 0.01 |

### IMU / 重力估计
| 参数 | 说明 | 默认值 |
|------|------|--------|
| `imu_enabled` | 启用 IMU（自动开启 S2 重力估计） | `true` |
| `grav_init_cov` | 重力切空间初始协方差 | 4.0 |

### 地图
| 参数 | 说明 | 默认值 |
|------|------|--------|
| `filter_size_surf` | 特征降采样体素大小 | 0.5 |
| `filter_size_map` | 地图降采样体素大小 | 0.5 |
| `cube_len` | 局部地图边长 | 200.0 |
| `det_range` | 检测范围 | 300.0 |
| `lidar_max_iter` | LiDAR 迭代更新次数 | 3 |

## 使用方法

### 构建

```bash
cd ~/ros/wnoj_ekf_ws
bash scripts/build_algorithms.sh wnoj-lio
```

同时生成两个可执行文件：`wnoj_ekf_lio`（读 .bin）与 `wnoj_ekf_lio_bag`（直接读 .bag）。

### 运行

```bash
./devel/lib/wnoj_ekf_lio/wnoj_ekf_lio --config src/WNOJ_EKF_LIO/config/config.json
```

### bag 直接输入 (wnoj_ekf_lio_bag)

**一套配置文件两个可执行共用**：`tiers_forest01.json`、`tiers_indoor02.json`、
`viral_eee_01.json`、`viral_spms_02.json` 同时携带 .bin 字段（`lidar_dir`/`imu_path`，
供 `wnoj_ekf_lio`）和 bag 字段（供 `wnoj_ekf_lio_bag`），各取所需、互不干扰：

```json
{
    "lidar_dir": ".../lidar/livox_points",
    "imu_path": ".../imu.bin",
    "bag_path": ".../*.bag",
    "lidar_topic": "/avia/livox/lidar",
    "imu_topic": "/avia/livox/imu",
    "lidar_type": "livox",
    "imu_convention": "flu",
    "accel_input_unit": "g"
}
```

```bash
./devel/lib/wnoj_ekf_lio/wnoj_ekf_lio_bag --config src/WNOJ_EKF_LIO/config/tiers_forest01.json
```

bag 字段说明：

- `bag_path` / `lidar_topic` / `imu_topic`：bag 路径与话题。留空时自动检测
  （LiDAR 优先 livox `CustomMsg`，其次 `PointCloud2`）；IMU 有多个候选时直接
  报错并列出候选（如 VIRAL 的 `/dji_sdk/imu` vs `/imu/imu`），必须显式指定。
- `accel_input_unit`: `"ms2"`（默认）| `"g"`（×9.81，tiers/avia）。
- `lidar_type`（**统一语义**：输入点云的坐标系，两个可执行同一含义）：
  - `"racing"`（默认）：URF 布局，加载时 (z,−y,x) → FLU。racing 平台的 .bin
    （驱动原始输出）与**旧版旋转转换器**产出的 .bin 都是这个布局——旧 .bin 配
    `racing` 可精确复现历史结果（置换不改变浮点位）
  - `"livox"`：Livox 标准系（x 前 y 左 z 上）= FLU，恒等 —— tiers/avia
  - `"ouster"`：Ouster 标准系 = FLU，恒等 —— VIRAL
  - 转换器（extract_tiers/viral_wnoj_bins.py）自 2026-11 起只换容器**不动坐标**，
    .bin 与 bag 同为原生系，共用配置里 `lidar_type` 对两个 runner 一致生效
- `imu_convention`: `"frd"`（默认，VectorNav racing）| `"flu"`（Livox 内置 IMU / VIRAL）。
- 逐点时间：`CustomMsg` 固定 timebase + offset_time (ns)；`PointCloud2` 的 t 单位
  （sec/ms/us/ns，FLOAT32 或 UINT32/INT32 字段）**按数据幅值自动判别**，无需配置。
- 输出目录：不共用 `output_dir`（那是 .bin 版的，避免互相覆盖）。默认写到 bag
  同目录的 `wnoj_ekf_lio_bag_result/`，可用 `bag_output_dir` 指定，命令行
  `--output_dir` 优先级最高。
- `lidar_time` 子对象（与 file 版共用一个块、各读各的键）：file 版读
  `lt_header_ref`/`lt_t_unit`；bag 版读 `lt_sort_by_time`（默认开）、
  `lt_drop_t_zero` 与 `lt_decimate_sorted`（VIRAL 复现选项：丢弃 t==0 点、
  抽点前按 t 排序，使 bag 版与 viral_to_bin.py 的 .bin 抽点集合一致）。

同参数下 bag 版与 .bin 版轨迹一致（racing 字节级相同；tiers 差异 <1e-6 m；
viral 因 .bin 的 float32 时间量化约 1 cm/30 帧）。racing 协议包示例见
`bag_loop26.json`（bag 专用配置）。

### 公开序列

参见工作区的 [运行说明](../../REVISION_RUNS.md)。

### 输出

- `odometry.csv` — 位姿 (`timestamp, x, y, z, qx, qy, qz, qw`)
- `state_log.csv` — 完整状态 (`p, v, a, roll/pitch/yaw, ω, α, grav[可选], P对角线`)
  - 列数随 `total_dim` 自适应：无 IMU 时 18 列 P 对角线，有 IMU 时 20 列

## 坐标系约定

数据加载时统一转换为 FLU (Forward-Left-Up)，由 `lidar_type`/`imu_convention` 决定：
- **IMU**：`.bin` 恒为 FRD（转换器统一），`(x, -y, -z)`；bag 按 `imu_convention`
  （`frd` 翻转 / `flu` 恒等）
- **LiDAR**：转换器只换容器不动坐标（.bin 与 bag 同为原生系）；`racing` →
  `(z, -y, x)`，`livox`/`ouster` → 恒等。旧版旋转转换器产出的 URF 布局 .bin 配
  `racing` 精确等价

## 依赖

- ROS (catkin)
- Eigen3
- PCL
- Boost
- C++14
- rosbag、sensor_msgs、livox_ros_driver（仅 bag 版需要；工作区 `src/livox_ros_driver` 已提供）
