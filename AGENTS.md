# AGENTS.md — Bristol

## 项目概述

**课题：随机可塑介质中的自组织学习**。研究母体是：信息在局部可塑的随机计算介质中传播时，能否通过自组织结构演化形成学习与泛化能力，完全不依赖显式梯度、误差反向传播或外部参数优化。英文原句与完整研究边界见 `README.md`。

**概念边界**：高尔顿板与离散树形 Flow 都只是候选载体；随机微分只是描述演化的数学工具之一；群体智能是希望观察到的宏观现象；局部可塑性与信息驱动的持久结构改变才是核心研究对象。不得把某一载体的成败直接外推为整个母体的成败。

目标闭环：X/Y 信息流共同激活 → 局部单元状态与连接改变 → 后续信息选择新路径 → 宏观行为改变。测试时撤去 Y 流，仅用 X 流检验泛化。信息传播本身就是学习过程，不能在介质之外另设损失函数和参数优化器。

## 当前状态（2027-01-01）

- 机制对照已完成（同一合成数据、T4、并行 NES、4 变体 × 3 种子 × 600 代）：**full test acc 0.9540±0.0050 / no_crowd 0.9532±0.0084 / no_noise 0.3579±0.0322 / bean 0.9381±0.0086**；最近质心基线 **0.9857**
- 研究边界已澄清：上述 v1 使用显式 NLL 适应度和全局 NES 参数更新，**只是外部优化参照，不是研究母体要求的自组织学习实现**
- 结论：仅在外部 NES 前提下，随机过程分类、计数读出和动力学可读已跑通；扩散噪声对当前优化重要，但**拥挤耦合的独立性能贡献未获支持**，且完整模型仍低于简单基线
- 探针继续显示末段钉排（t≈15–24）主导分类；推理 P=32 与 P=256 的平均准确率均约 0.9524，增加粒子主要降低前向波动
- 完整模型 600 代训练约 124 秒；12 组训练合计 23.9 分钟。12 个 checkpoint 均已确认存在，`full_seed42.pt` 已成功读取
- 报告与关键图件：`reports/2027-01-01_galton_ablation_v1.md`；全部原始产物在 Drive `/content/drive/MyDrive/Checkpoints/galton_ablation_v1/`
- 首轮实验见 `reports/2026-09-19_galton_swarm_v1.md`（CPU，test acc 0.9571）；旧路径 `galton_swarm.pt` 已确认不存在，本轮不依赖旧存档
- Bristol Flow 已作为第二种候选载体纳入（源码 commit `c49c296`）：X 流驱动内部中心与方向的持久局部更新，Y 流只写入末端类别关联；无梯度、误差反传、NES 或外置拟合分类头，**但尚未实现全内部 X/Y 共同激活**
- Flow 新种子复验（201–216）：双月完整 / 固定 / 逐列打乱为 94.50% / 85.24% / 94.45%，双螺旋为 60.81% / 57.13% / 60.90%，Digits 为 87.88% / 85.15% / 87.42%；Digits 相对逐列打乱仅 +0.46pp，持续学习首批只剩 1.94%，不能宣称联合结构利用或持续学习已解决
- 2027-01-01 Colab CPU 完整复现通过：Python 3.13.18 / NumPy 2.4.6 / scikit-learn 1.6.1，12 项测试 OK；4 工作进程运行三组标准实验，2,096 行原始记录在 `1e-10` 容差下匹配（耗时除外），manifest 合计约 13.46 分钟。记录见 `reports/2027-01-01_bristol_flow_colab_reproduction.md`，产物在 `Bristol-Flow/bristol_flow/reproduction/colab_20270101/`
- 待办：先分解 Flow 中心与方向更新的贡献、分析持续遗忘及逐列打乱后的残余增益，再检验真正的内部 X/Y 共同激活，并保留冻结 / 乱序标签 / 无共同激活 / 仅输出端可塑对照。高尔顿板与离散树均为候选载体，不把单载体结果外推为母体结论
- 旧 MDU 审计结论见 `legacy/galton_sde_fixed.py`（仅存档，勿运行）

## 目录结构

```
Bristol/
├── galton_swarm.py        # v1 外部 NES 参照：GaltonSwarm + NES + 探针；不是局部可塑目标模型
├── galton_ablation.py     # v1 外部优化对照：4 变体 × 3 种子，最近质心基线 + 粒子数扫描
├── Bristol-Flow/
│   └── bristol_flow/      # 离散树形局部可塑模型、测试、随附结果与复现产物
├── reports/               # 每轮实验记录：配置 X / 结果 Y / 结论 Z
├── legacy/
│   └── galton_sde_fixed.py # 旧 MDU 遗留代码，仅存档参考，勿直接运行（数据路径指向 Drive 且含审计出的结构缺陷）
└── requirements.txt       # torch>=2.1, numpy>=1.24, matplotlib>=3.7（Colab 预装）
```

## Bristol Flow 运行方式（Colab CPU）

**本地 Windows 只维护代码与文档，一切计算实验在 Colab 执行。Flow 不依赖 PyTorch，也不需要挂载 Drive。**

```python
!git clone https://github.com/Jakoco/PlasticFlux_Delta.git
%cd /content/PlasticFlux_Delta/Bristol-Flow/bristol_flow
!python -m pip install -r requirements.txt
!python -m unittest -v
!python reproduce.py --jobs 4 --out runs/replay
# 已克隆时改用：%cd /content/PlasticFlux_Delta && !git pull --ff-only
```

完整复现依次运行 `run.py`、`preflow.py`、`replicate.py`，逐项核对原始记录，耗时字段除外，容差 `1e-10`。输出目录非空会拒绝覆盖；换用 `runs/replay2` 等新目录。不同 Python/NumPy/scikit-learn 版本可能产生数值分支差异，必须保存实际环境、日志与退出状态。

## v1 外部优化参照运行方式

**本地 Windows 机器没有 Python/PyTorch，不能运行训练；只能做静态检查。一切执行在 Colab。**

Colab 首格：

```python
from google.colab import drive
drive.mount('/content/drive')
!git clone https://github.com/Jakoco/PlasticFlux_Delta.git
%cd /content/PlasticFlux_Delta
!pip install -r requirements.txt
# 重连时：%cd /content/PlasticFlux_Delta && !git pull --ff-only
```

训练：`%run galton_swarm.py`（T4 上 600 代训练约 124 秒，含评估和绘图约 2–3 分钟；首轮 CPU 为 3569 秒）。冒烟：把 `CFG['es']['gens']` 调到 5–10。

机制对照：`%run galton_ablation.py`（4 变体 × 3 种子 × 600 代，T4 训练合计约 24 分钟）。冒烟用 `import galton_ablation as exp; exp.EXP.update(gens=5, seeds=(42,)); exp.main()`，确认无报错后再 `%run galton_ablation.py` 跑正式值。结果写入 Drive `/content/drive/MyDrive/Checkpoints/galton_ablation_v1/`；同一代数的已完成组会跳过，可从断点继续。

并行 NES 校验：固定非零噪声下，`sde` / `bean`、开 / 关扩散噪声的批量与逐个适应度最大差均为 0。不同 CUDA 采样形状不保证产生逐位相同的随机序列，不能把随机轨迹不同误判为并行计算错误。

若仅扩展 v1 数据：改 `galton_swarm.py` 第 1 节注释处（Drive 的 `F_data_X/F_data_Y`），替换 `make_blobs` 调用即可，分割/标准化代码复用。这些命令均复现外部优化参照，不是局部可塑目标模型。

## 目标机制设计准则（新原型必须先满足）

1. **学习无外部优化**：禁止显式梯度、误差反向传播、显式训练损失、NES/进化搜索、全局候选排序和按验证集逐代挑模。评价指标不得回传到介质更新。
2. **局部可塑且状态持久**：局部单元只能利用局部前后活动、共同激活、活动痕迹、密度和资源更新；状态必须跨样本保留，瞬时密度或激活不能冒充学习历史。
3. **标签是信息流**：X/Y 可在内部共同激活，也可先只到末端形成局部关联；后者是较弱的监督实现，不能冒充内部语义可塑。测试时完全撤去 Y 流，禁止标签硬接输出槽或逐样本答案查找表。
4. **结构回授传播**：目标模型中承担路由的内部单元都应具备可塑性，改变后的状态必须影响后续路径；仅输出端可塑只能作为对照，不能作为内部自组织证据。
5. **宏观读出保持物理意义**：终点计数或其他宏观统计可以读出类别，禁止外置线性投影分类头。
6. **概念不得混同**：SDE/bean 是可选演化工具；粒子数量、自我平均和高准确率不等于群体智能；群体现象必须由交互和结构适应对照验证。
7. **载体开放**：高尔顿板、离散树及后续介质都是候选猜想；不得为迁就某一载体而改写母体问题，也不得将单载体结果外推为一般定律。
8. **可读性、可证伪性与来源分层**：保存局部状态、路径、密度和宏观输出的逐时记录；必须包含冻结、乱序标签、无共同激活、仅输出端可塑等对照，并如实保留负结果。随附参考结果、本次复现和新实验必须分开记录，保存环境、命令和原始日志。

## v1 参照代码约束（只适用于旧实验）

- `galton_swarm.py` 使用 NES（反对称采样 + 居中秩），无 `loss.backward()`，参数为 buffer；批量适应度并行不得改变 NES 更新、训练批次或适应度定义。
- 终点读出为 soft 直方图，无 slots/einsum；主模型全程采样，只有 `no_noise` 对照允许 `noise_scale=0`，`no_crowd` 对照允许 `crowd_beta=0`。
- v1 的 NLL 和 NES 只能作为外部优化参照，禁止被描述为研究母体要求的局部可塑学习。

## v1 关键超参（CFG）

`P=256` 粒子数 / `T=24` 钉排数 / `G=33` 每排钉列 / `M=16` 上下文维度 / `mode='sde'|'bean'`。
`crowd_beta=1` 为主模型拥挤耦合，`noise_scale=1` 为主模型扩散强度；两者只在命名对照组中分别置 0。
参数总量 ≈ 13.6k（编码器 + 钉子偏置 + 钉子上下文权重）。

## 维护原则

- 每轮 Colab 实验后：结果结论记入本文件"当前状态"与 `reports/`（建目录后），例：配置 X → 结果 Y → 结论 Z
- 改动训练/读出/交互结构 = 大改动，先更新本文件的设计准则再写代码
- `legacy/` 下的旧代码不要修复、不要运行，只作历史对照
- 只放稳定具体的知识：命令给全、参数给值，不给"运行训练脚本"这种空话
