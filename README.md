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
