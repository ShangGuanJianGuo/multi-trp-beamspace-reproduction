# Multi-TRP 波束域预编码与个性化联邦决策复现

本复现包对应 4 站 4 用户、8 站 8 用户、8 站 12 用户的规模试验。每站 32 个发射端口，每用户两条空间流，由两站服务。各方法共享发送前可获得的 CSI 和历史预测，每站保留八个二维 DFT 方向，联合求解低维复数预编码系数。把实际二进制系数报文恢复成波形，再按全网带噪接收端计算有效频谱效率及用户保护。六候选菜单用于比较物理规则、MLP 和个性化联邦 MoE。干扰感知选束 E 与 Efull 参加同载荷物理对照。

## 运行

准备 Git 和 Python 3.11。在仓库根目录执行。

```console
python -m venv .venv
```

Windows PowerShell 使用 `..venvScriptspython.exe`。Linux/macOS 使用 `.venv/bin/python`。以下命令中的 `python` 指该虚拟环境的解释器。

```console
python -m pip install -r requirements.txt
python run.py --pilot
python run.py --workers 2 --learning-workers 2
```

首次运行会检出公开的 [Two-Timescale Role-Aware CSI 源码](https://github.com/ShangGuanJianGuo/two-timescale-role-aware-csi/tree/adb5e39ede81f8d67000730112c7a881105764dd) 到本地 `reference/`，固定在上述提交。已有该提交的干净检出时，可以设置环境变量 `MULTITRP_REFERENCE` 指向该目录。模型从随机初始化训练，物理数据按协议种子生成。PyTorch 可使用官方 CPU 构建。

试跑执行三种规模的 1 窗物理试验与独立数值校验。完整命令运行各规模 96 个正式窗口、四折联邦学习、训练窗口数敏感性、码本宽度和 Rank 补充实验，最后生成报告及配对区间。计算密集，完整运行通常需数小时。逐窗输出可续用。线程数取决于机器内存。不同 BLAS、SciPy/HiGHS 与 CPU 的浮点和求解行为可能导致个别决策变化。

## 文件与输出

| 文件或目录 | 用途 |
|---|---|
| [run.py](run.py) | 固定上游版本并编排完整复现 |
| [协议](rank_admission_covariance/beamspace_type2/network_scale/protocol.md) | 网络、预算、种子与主比较定义 |
| [系统流程与五专家](rank_admission_covariance/beamspace_type2/network_scale/系统流程与五专家.md) | CSI 到实际接收的流程、五专家输入输出 |
| network_scale/study.py、frontend.py、scale_geometry.py | 生成场景、候选、发包并评分 |
| network_scale/learning_setup.py、evaluate.py | 训练设置、四折评估与统计 |
| network_scale/width.py、rank.py | 宽度、码本和 Rank 诊断 |
| network_scale/verify.py、report.py | 独立数值校验与结果汇总 |
| beamspace_type2 下的核心模块和其余 phase_*、trajectory_refinement 模块 | 候选、CSI、物理求解器和接收器的源码依赖 |

结果保存在 `rank_admission_covariance/beamspace_type2/network_scale/` 下的 `results/`、`windows/`、`figures/` 及 [规模复验报告.md](rank_admission_covariance/beamspace_type2/network_scale/规模复验报告.md)。波形报文位数与 CSI 反馈位数分开核算。正式协议包含三个已知部署上的新窗口，学习模型逐规模训练。

---

## 最新扩展：两级条件计算深度个性化联邦 MoE（`Cascade-Deep-pFedMoE`，固定 `8×12` 规模）

最新代码、96 窗真实带噪 DMRS 数据集、零泄露 4 折交叉验证与 8,000 次分层配对 Bootstrap 核验结果、以及 MATLAB 出版级图表均位于 [`rank_admission_covariance/beamspace_type2/network_scale/pre_wmmse_pfedmoe/`](rank_admission_covariance/beamspace_type2/network_scale/pre_wmmse_pfedmoe/)（仓库不包含任何 `.pt/.pth/.npz` 模型权重或二进制缓存）。

### 核心方法
* **固定规模内闭环**：严格在固定 `8×12` 场景（8 站 12 用户、24 并发流、3 类异构小区部署 × 32 窗 = 96 窗）内运行，不跨 AP/UE 规模路由。
* **Stage-1 自检早退路由**：先运行 1 次主锚点 `ia_std_55_67`（原最强固定臂 `Fixed E-full`），违约自检 4 折 OOF AUC 达 `0.900`；约 **44%** 安全平稳窗口直接 `1.0×` 早退，仅对高危窗触发救场分支或对富余窗触发提速分支，平均求解次数从 `6.0×` 降至 **`1.85×`（省 69% 物理层 WMMSE 算力）**。
* **Stage-2 深层物理视角跨候选 MoE**：跨候选 4 头自注意力 + 4 个深层残差 FiLM-SwiGLU 物理专家（E0 裕量与保护、E1 子空间与干扰、E2 信道老化与漂移、E3 同窗竞争排序）+ 物理耦合残差输出头 + 窗口级机会成本缩放期望 $J$ 决策损失。
* **超轻量个性化联邦**：仅 **17,290** 总参数（17,279 共享 + **11 个本地客户端个性化旋钮**，每轮联邦通信 **69.1 KB**，比 2.17× 参数量的 `FedPer-ResMLP` 省 **54%** 通信），RTX 4060 Ti 单窗神经推理仅 **`4.99 ms`**。

### 快速复现（无需重跑物理层求解）

仓库已包含 `dataset_8x12/`（96 窗预求解与因果特征 JSON），可直接复现 4 折训练、统计核验与 MATLAB 出图：

```console
python rank_admission_covariance/beamspace_type2/network_scale/pre_wmmse_pfedmoe/run_cascade_experiment.py
python rank_admission_covariance/beamspace_type2/network_scale/pre_wmmse_pfedmoe/finalize_cascade_audit.py
```

如需从头重建 96 窗物理层数据集，可先运行：

```console
python rank_admission_covariance/beamspace_type2/network_scale/pre_wmmse_pfedmoe/build_pre_wmmse_dataset.py --workers 12
```

### `8×12` 严格受保护有效 SE 核心结果（违约窗严格记 0 增益，相对 `Dual-TRP RZF`）

完整审核数据见 [final_verified_8x12_report.json](rank_admission_covariance/beamspace_type2/network_scale/pre_wmmse_pfedmoe/results_cascade_8x12/final_verified_8x12_report.json)，技术细节见 [两级条件计算Deep-pFedMoE设计报告.md](rank_admission_covariance/beamspace_type2/network_scale/pre_wmmse_pfedmoe/两级条件计算Deep-pFedMoE设计报告.md)。

| 方法 | 平均算力 | 联合通过 | 保护增益 $J$ | 受保护弱用户 SE | 受保护最差 25% SE | 受保护全网 SE |
|---|---:|---:|---:|---:|---:|---:|
| `BS-WMMSE (Role-Aware D)` | 1.00× | 63/96 | 0.7707 | `1.746` (+79.0%) | `0.406` (+62.7%) | `3.029` (+17.8%) |
| `Old 6-Cand pFedMoE (6×)` | 6.00× | 68/96 | 0.9763 | `1.952` (+100.1%) | `0.420` (+68.3%) | `3.055` (+18.8%) |
| `FedPer-ResMLP (2.2× Params)` | 1.81× | 72/96 | 1.2462 | `2.222` (+127.8%) | `0.567` (+127.0%) | `3.080` (+19.8%) |
| `BS-WMMSE (Fixed E-full)` | 1.00× | 74/96 | 1.2795 | `2.255` (+131.2%) | `0.609` (+143.7%) | `3.135` (+21.9%) |
| **`Cascade-pFedMoE (Early-Exit 1.85×)`** | **1.85×** | **76/96** | **1.3247** | **`2.300` (+135.8%)** | **`0.629` (+151.7%)** | **`3.104` (+20.7%)** |
| **`Cascade-pFedMoE (High-Gain 2.69×)`** | **2.69×** | **74/96** | **1.3415** | **`2.317` (+137.5%)** | **`0.639` (+156.0%)** | **`3.076` (+19.6%)** |
| *理论上限 `Oracle (Het-7)`* | *7.00×* | *83/96* | *1.5725* | *`2.548` (+161.2%)* | *`0.957` (+283.3%)* | *`3.060` (+19.0%)* |
