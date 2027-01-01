# 实验记录 — Bristol Flow Colab 完整复现

- 日期：2027-01-01
- 源码：GitHub `main` 的 commit `c49c296d402512982671cd27cb13f6a5f0ebd84e`（`Add Bristol Flow local plasticity prototype`）
- 环境：Colab CPU，Python 3.13.18，NumPy 2.4.6，scikit-learn 1.6.1，Linux 6.6.159+ x86_64
- 目的：从 GitHub 新克隆源码，在不同于随附参考结果的环境中运行全部单元测试与三组标准实验，核对全部原始记录；不新增模型或任务
- 产物：[`Bristol-Flow/bristol_flow/reproduction/colab_20270101/`](../Bristol-Flow/bristol_flow/reproduction/colab_20270101/)

## 执行方式

在 Colab 中逐格执行，没有使用“全部运行”，没有挂载 Google Drive。以下命令保留当时的实际仓库名与路径；GitHub 仓库现名为 [`Jakoco/PlasticFlux_Delta`](https://github.com/Jakoco/PlasticFlux_Delta)，现行克隆命令见根目录项目书：

```python
!git clone https://github.com/Jakoco/Bristol.git /content/bristol-flow-repro-20270101
%cd /content/bristol-flow-repro-20270101/Bristol-Flow/bristol_flow
!python -m unittest -v
!python reproduce.py --jobs 4 --out reproduction/colab_20270101/replay
```

`reproduce.py` 依次调用 `run.py`、`preflow.py`、`replicate.py`，保留默认任务、种子和模型配置，仅将并行工作进程数设为 4。没有缩减任务数或种子数，没有修改核心源码。

## 验证与耗时

- `python -m unittest -v`：12 项测试全部通过，用时 3.083 秒；完整输出见 [`unit_tests.txt`](../Bristol-Flow/bristol_flow/reproduction/colab_20270101/unit_tests.txt)。
- 完整复现最终输出：`Verified 2096 raw rows. Timing excluded.`；完整进度见 [`reproduce.txt`](../Bristol-Flow/bristol_flow/reproduction/colab_20270101/reproduce.txt)。
- 五个原始 CSV 合计 2,096 行数据，不含表头。复现脚本逐行检查字段名和所有原始字段：文本精确匹配，数值的绝对与相对容差均为 `1e-10`，仅忽略 `seconds` 耗时字段。
- 下载后另核对 `pre_raw.csv`、`rep_raw.csv`、`chain_raw.csv`、`stream_raw.csv`，均与随附参考文件逐字节一致。
- `environment.json` 保存实际版本与源提交；各组 `manifest.json` 保存任务、种子、参数、耗时和源码 SHA-256。

| 阶段 | 范围 | manifest 记录耗时 |
|---|---|---:|
| 在线关联 | `run.py`：7 项任务，种子 101–116 | 472.512 秒 |
| 无标签预暴露 | `preflow.py`：3 项任务，种子 101–116，288 条原始记录 | 130.770 秒 |
| 新种子复验 | `replicate.py`：3 项任务，种子 201–216，480 条原始记录 | 204.240 秒 |
| 合计 | 三组标准实验 | 807.522 秒（约 13.46 分钟） |

耗时来自各组 manifest，不含单元测试、下载和提交；它包含实验管理成本，不构成跨硬件或跨模型的性能比较。

## 复现的主要结果

新种子复验（201–216，每组 16 个种子）的准确率与随附结果一致：

| 任务 | 完整局部可塑 | 固定路径 | 逐列打乱后仍可塑 |
|---|---:|---:|---:|
| 双月 | 94.50% | 85.24% | 94.45% |
| 双螺旋 | 60.81% | 57.13% | 60.90% |
| 手写数字 | 87.88% | 85.15% | 87.42% |

Digits 上完整组相对固定路径高 2.72 个百分点，16 次配对均获胜；相对逐列打乱组仅高 0.46 个百分点，8 胜、2 平、6 负。持续学习中，完整组学习全部十类数字后，首批准确率为 1.94%；只更新中心、关闭方向更新时为 82.71%。完整在线结果、逐种子数据和配对差均保存在 `replay/`，解释与协议见 [`Bristol Flow 说明`](../Bristol-Flow/bristol_flow/README.md)。

## 结论与边界

1. **可复现性通过**：在不同 Python 与依赖版本的 Colab CPU 环境中，12 项测试和三组标准实验均完成，全部 2,096 行原始记录通过核对。
2. **这是复现，不是新的外部验证**：复验使用既定数据源和既定种子，未引入新的独立数据集，也未检验新模型结构。
3. **当前实现是两阶段局部可塑原型**：X 流可改变内部中心、方向和后续路径，Y 流只在末端形成类别关联。标签不进入内部节点，因此尚未实现全内部 X/Y 共同激活。
4. **母体假说仍未被证明**：局部结构变化能改善部分后续读出，但逐列打乱后的残余增益、持续遗忘、简单统计适应和分区覆盖仍需进一步检验；本实验没有证明群体智能、自发推理或跨载体的一般学习原则。

下一步先分解中心与方向更新的贡献，分析持续学习中的旧路径干扰和逐列打乱后的残余增益，再检验 Y 流进入内部并参与共同激活的局部规则。高尔顿板与离散树都保持为候选载体，不预设某一拓扑必须成功。
