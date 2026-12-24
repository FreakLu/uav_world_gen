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
