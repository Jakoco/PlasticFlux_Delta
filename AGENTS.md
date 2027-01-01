# AGENTS.md — Bristol

## 项目概述

**课题：高尔顿板群智网络（Galton Swarm Network）** —— 用受随机过程支配的粒子群体（"bean"）取代梯度回归的神经网络研究。

核心愿景：信息落入网络 → 群体在"集体智能"决策下分流（钉板偏转 + 拥挤耦合）→ 终点计数给出统计结果。**训练全程无梯度下降**（NES 进化策略），随机过程即计算本身。

## 当前状态（2027-01-01；最新已完成实验为 2026-09-19）

- 首轮实验完成（合成数据，Colab CPU）：**val acc 0.9619 / test acc 0.9571**（14 类，随机 0.071，单次前向离散度 ±0.0029），详见 `reports/2026-09-19_galton_swarm_v1.md`，tag `exp-swarm-v1`
- 关键发现：分类决策主要发生在末段钉排（t≈15–24）；P=256 群体在直方图层面自我平均，推理几乎无随机方差
- 历史 checkpoint 路径：`/content/drive/MyDrive/Checkpoints/galton_swarm.pt`；2027-01-01 挂载 Drive 后检查为不存在，本轮实验不依赖旧存档
- 图注已改为英文，避开 Colab 缺 CJK 字体导致的乱码；下轮先跑 `galton_ablation.py` 机制对照（完整 / 去耦合 / 去噪声 / bean，3 个训练种子 + 最近质心基线），仍固定首轮合成数据以隔离变量，结果尚未产生
- 待办：Colab 选 GPU runtime，先冒烟再跑正式对照；机制结论明确后换真实 Drive 数据
- 旧 MDU 审计结论见 `legacy/galton_sde_fixed.py`（仅存档，勿运行）

## 目录结构

```
Bristol/
├── galton_swarm.py        # 当前原型：GaltonSwarm + NES 训练 + 探针可视化（Colab 直接 %run；函数可导入复用）
├── galton_ablation.py     # 下轮机制对照：4 变体 × 3 种子，最近质心基线 + 推理粒子数扫描
├── reports/               # 每轮实验记录：配置 X / 结果 Y / 结论 Z
├── legacy/
│   └── galton_sde_fixed.py # 旧 MDU 遗留代码，仅存档参考，勿直接运行（数据路径指向 Drive 且含审计出的结构缺陷）
└── requirements.txt       # torch>=2.1, numpy>=1.24, matplotlib>=3.7（Colab 预装）
```

## 运行方式

**本地 Windows 机器没有 Python/PyTorch，不能运行训练；只能做静态检查。一切执行在 Colab。**

Colab 首格：

```python
from google.colab import drive
drive.mount('/content/drive')
!git clone https://github.com/Jakoco/bristol.git
%cd /content/bristol
!pip install -r requirements.txt
# 重连时：%cd /content/bristol && !git pull
```

训练：`%run galton_swarm.py`（GPU 约 1–2 分钟，600 代 NES）。冒烟：把 `CFG['es']['gens']` 调到 5–10。

机制对照：`%run galton_ablation.py`（4 变体 × 3 种子 × 600 代）。冒烟用 `import galton_ablation as exp; exp.EXP.update(gens=5, seeds=(42,)); exp.main()`，确认无报错后再 `%run galton_ablation.py` 跑正式值。结果写入 Drive `/content/drive/MyDrive/Checkpoints/galton_ablation_v1/`；同一代数的已完成组会跳过，可从断点继续。

换真实数据：改 `galton_swarm.py` 第 1 节注释处（Drive 的 `F_data_X/F_data_Y`），替换 `make_blobs` 调用即可，分割/标准化代码复用。

## 设计准则（对应旧 MDU 审计结论）

1. **全局无梯度下降**：训练只用 NES（反对称采样 + 居中秩），全文零 `loss.backward()`；参数声明为 buffer，物理上进不了计算图。各候选个体的适应度可在 GPU 上批量并行评估，但不得改变 NES 更新规则、训练批次或适应度定义。
2. **读出 = 计数**：类别分布是终点位置的 soft 直方图，禁止线性投影头（无 slots/einsum）。
3. **粒子是持久实体，主模型采样全程开启**：训练/推理都不去噪（旧 MDU 的 `noise.zero_()` 是死刑点）。只有预注册的 `noise_scale=0` 对照组可以关闭扩散噪声，用来检验随机性的实际贡献；不得把该对照组当作主模型。
4. **交互 = 介质耦合**：群密度 ρ 逐排回授钉子偏置（拥挤侧向力）；禁止用"特征图"冒充智能体。
5. **可读性内建**：`probe()` 输出轨迹、密度场、逐时证据流；每轮实验必须保存并查看。

## 关键超参（CFG）

`P=256` 粒子数 / `T=24` 钉排数 / `G=33` 每排钉列 / `M=16` 上下文维度 / `mode='sde'|'bean'`。
`crowd_beta=1` 为主模型拥挤耦合，`noise_scale=1` 为主模型扩散强度；两者只在命名对照组中分别置 0。
参数总量 ≈ 13.6k（编码器 + 钉子偏置 + 钉子上下文权重）。

## 维护原则

- 每轮 Colab 实验后：结果结论记入本文件"当前状态"与 `reports/`（建目录后），例：配置 X → 结果 Y → 结论 Z
- 改动训练/读出/交互结构 = 大改动，先更新本文件的设计准则再写代码
- `legacy/` 下的旧代码不要修复、不要运行，只作历史对照
- 只放稳定具体的知识：命令给全、参数给值，不给"运行训练脚本"这种空话
