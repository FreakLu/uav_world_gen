# uav_world_gen

面向无人机 3D 避障规划训练与闭环仿真的**通用程序化世界生成器**。所有场景共享同一套 `core/` 几何基元、`assets/` 分类资产库与 `exporters/` 导出层，支持平滑扩展室内（`worlds/indoor`）、森林（`worlds/forest`）、大棚/仓库等不同世界类型。

## 目录结构

```text
uav_world_gen/
├── configs/                   # 各世界预设配置（如 indoor_office.yaml）
├── uav_world_gen/
│   ├── core/                  # 通用类型、NWU 坐标系、碰撞检测与世界注册表
│   ├── assets/                # CC0 资产拉取与分类目录扫描（大文件存外部 ~/uav_assets/）
│   ├── worlds/
│   │   ├── indoor/            # 生活化/办公大室内生成器（多尺度走廊、门洞、吧台夹缝、壁挂柜、细腿家具+未知杂物）
│   │   └── forest/            # 预留：后续合并重写后的森林/室外程序化生成器
│   └── exporters/             # 通用导出层（整层 .glb、GPU 高清预览图、YOPO 数据集、未来 ROS 闭环仿真）
└── tests/                     # 单元测试
```

## 外部资产目录（不进 Git）

```text
~/uav_assets/
├── desks/       # 细腿办公桌、餐桌、茶几
├── chairs/      # 办公椅、四腿餐椅、高脚椅、扶手椅
├── sofas/       # 沙发
├── cabinets/    # 书架、文件柜、壁挂吊柜
├── tabletop/    # 显示器、笔记本、杯子、瓶子、台灯、小盆栽
└── decor/       # 落地盆栽、垃圾桶、杂项
```

## 常用命令

```bash
# 1. 拉取并归一化 CC0 分类家具库到 ~/uav_assets/
python3 -m uav_world_gen.assets.fetch_assets

# 2. 生成大室内世界（.glb + 预览图，可选导出 YOPO 数据集）
python3 -m uav_world_gen.cli generate --config configs/indoor_office.yaml --seed 0

# 3. 跑单元测试
python3 -m unittest discover -s tests
```

## 批量导出与验收

在仓库根目录运行。连通图需要 Pillow，三维预览需要 Open3D 和可用的离屏渲染设备。Linux 无桌面环境使用 EGL。YOPO 导出需要 Open3D、SciPy 和 Pillow，不依赖预览渲染器。

```bash
# 3080 工作站。用临时配置将种子 0 的训练数据缩减到 40 帧。
cd ~/Projects/uav_world_gen
export EGL_PLATFORM=surfaceless
PYTHON=~/miniconda3/envs/yopo/bin/python
mkdir -p outputs
sed 's/samples: 2000/samples: 40/' configs/indoor_office.yaml > outputs/smoke.yaml
"$PYTHON" -m uav_world_gen.cli generate --config outputs/smoke.yaml \
  --seed 0 --output outputs/indoor_office_seed0 --yopo-dataset outputs/yopo_smoke_seed0

for seed in 1 2; do
  "$PYTHON" -m uav_world_gen.cli generate --config configs/indoor_office.yaml \
    --seed "$seed" --output "outputs/indoor_office_seed$seed"
done

# 在确认 EGL 可用的主机上启用 GPU 集成测试
UAV_TEST_EGL=1 "$PYTHON" -m unittest discover -s tests
```

每个种子使用单独的 `--output` 目录。该目录含完整的 `world.glb`、去掉 `ceiling` 的 `world_cutaway.glb` 和记录 NWU 米制边界、房间、开口、采样点与网格计数的 `scene_meta.json`。GLB 使用 glTF 的 Y 向上坐标。

`previews/` 中 01、02 为正俯视和轴测剖切，03 至 06 保留天花板，分别查看走廊门洞、吧台缝、工位和吊柜。缺少对应语义时使用场景采样点或全景机位。07 为连通图，绿线表示门洞，橙线表示吧台缝，蓝点表示采样点，红框表示从首个房间不可达。未安装 Open3D 时仍可导出 GLB、元数据和连通图。加 `--no-previews` 跳过全部预览。

### YOPO 数据格式

使用独立的 `--yopo-dataset` 目录，避免混入其他批次的旧帧。配置项 `yopo_export.samples` 控制帧数，`yopo_export.index` 指定地图编号 k，默认为 0。图像从 0 编号。

- `pointcloud-{k}.ply` 为全部网格表面的米制点云，默认体素边长 0.05 m。
- `pose-{k}.csv` 按 `px,py,pz,qw,qx,qy,qz` 存储位置与四元数。旋转将相机前、左、上轴变换到世界 NWU 坐标系。
- `{k}/img_{i}.png` 为 16 位单通道光轴深度，单位毫米。未命中或超过 `camera.max_depth` 的像素为 0。默认使用配置中的 640×480 D435if 内参。
- `export_report.json` 记录采样帧数、相机内参、最小表面距离与对齐误差。导出器回读 PLY、CSV 和最多 16 帧 PNG，将有效像素反投影到世界坐标系。最近邻距离中位数达到或超过 30 mm 时导出报错。

## V2 大场景与定向采样

中型预设为 32×28 m，大型预设为 56×48 m。两者均有折弯回廊、短通道、复合办公室、无玻璃穿孔与人物。大型预设的 `furnishing.density_scale` 为 1.75。可在 `furnishing.people` 调整坐姿概率、每室站立人数和走廊人数，或设 `enabled: false` 禁用人物。

`scene_meta.json` 中的 `rooms` 逐个列出矩形子区和走廊。相同 L/T 编号的子区组成一个复合房间，成员列表在 `metadata.compound_rooms`。共享边的 `passage` 表示没有隔墙的通道。图 07 用蓝线标出通窗、紫线标出高窗、酒红色圆点标出人物。图 08 展示通窗或高窗与附近人物。

在已配置 EGL 的主机上生成大型预设及 80 帧样本可用以下命令。

```bash
mkdir -p outputs
sed 's/samples: 2000/samples: 80/' configs/indoor_office_large.yaml > outputs/smoke_v2.yaml
python -m uav_world_gen.cli generate --config outputs/smoke_v2.yaml --seed 0 \
  --output outputs/v2_large_seed0 --yopo-dataset outputs/yopo_v2_large_seed0
```

批量生产可加 `--no-glb --no-previews`，保留场景元数据和指定的 YOPO 数据集。大预设启用 `compact_xyz_ply: true`，以小端二进制 float32 保存 XYZ，每点 12 字节。关闭时保留 Open3D 原有写法。

`yopo_export.sampling_weights` 按相对权重分配整数帧数，未配置时全部采用常规自由空间采样。每类都要通过网格距离与内部占用检查。若无法满足指定配额，导出会报告缺少的目标类别。可在 `export_report.json` 查看 `sampling_counts`、逐帧目标、位姿位置、安全距离和 PLY 字节数。

| 采样类别 | 大预设权重 | 目标 |
|---|---:|---|
| general_free | 30% | 房间和走廊自由空间 |
| under_desk | 16% | 桌下离地 0.22–0.58 m，朝向桌外 |
| tabletop_clutter | 16% | 桌面或吧台上方 0.14–0.45 m，朝向小物 |
| opening_approach | 22% | 距开口 0.6–2.2 m，沿法线对准开口中心 |
| crowd_corridor | 16% | 距走廊人物或吊柜 0.6–2.0 m |
