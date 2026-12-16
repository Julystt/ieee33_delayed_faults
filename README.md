# IEEE 33 节点配电网拓扑滞后与线路故障最小仿真

基于 pandapower 3.2.1 的 IEEE 33 节点（33 bus / 37 物理线路）配电网。构建有效径向开关重构，在**真实拓扑**上进行三相短路计算，将同一物理事件的量测与正确拓扑、滞后拓扑分别配对，提供 GCN/GAT 和电气一致性研究的基础数据接口。

## Windows / PyCharm

要求 64-bit Python 3.11 / 3.12（验证环境为 Linux Python 3.12.14，未在 Windows 上实测）。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe generate_dataset.py --config config.json --output outputs/demo
.\.venv\Scripts\python.exe inspect_dataset.py --data outputs/demo
```

PyCharm 请选择 `.venv\Scripts\python.exe` 作为项目解释器，工作目录设为仓库根目录。生成器不会覆盖已有的非空输出目录。

## 仿真方法

- `case33bw()`：33 母线、37 条物理线路。将初始 5 条退出的联络线表示为“线路投运、线路开关断开”，并通过 `create_switch(..., et="l", closed=...)` 显式管理全部 37 个线路开关。
- 默认重构：合线路 32 / 断线路 6；合线路 35 / 断线路 27。检查开闭条件、环路交换、连通与径向性，拒绝未标记孤岛。
- 线路内部故障：停用原始线路，在位置 `fault_location` 插入内部母线，并按线路长度及阻抗分为两段；标签始终使用**原始线路编号**（0 至 36）。
- 故障前 `runpp()`，短路计算 `pandapower.shortcircuit.calc_sc(fault="3ph", case="max", use_pre_fault_voltage=True, branch_results=True, return_all_currents=True)`，输出**平衡相量快照**，不是 PMU 暂态波形。
- 一次事件仅求解一次真实拓扑；正确/滞后输入完全共用量测和原始线路标签。滞后状态仅作为模型输入。
- 未模拟频率动态、ROCOF、保护动作、暂态波形或通信延迟秒数；`fault_time=null`。电源短路参数是配置中的显式假设。

## 导出和图接口

`generate_dataset.py` 生成 `samples.jsonl`、`samples.csv`、`measurements.csv`、`dataset.npz`、`lines.csv`、`buses.csv`、`topologies.json`、`simulation_audit.json` 和 `manifest.json`。默认 16 物理事件、32 条配对输入。NPZ 的缺测位置零填充，但必须使用 `bus_mask` 和 `terminal_mask` 避免把缺测当作零观测。

```python
from graph_data import load_graph
g = load_graph("outputs/demo/dataset.npz", index=0)
print(g["x"].shape)                # (33, 5)
print(g["edge_index"].shape)       # (2, 74)
print(g["candidate_edge_index"].shape) # (2, 37)
```

`physics.py` 提供基于量测及输入开关状态的线路端电气残差接口；包含故障线路的状态下，健康线路方程不再直接适用，不能把残差直接视为拓扑分类或定位性能。可选 `examples/pyg_example.py` 需要自行安装与 CPU/CUDA 兼容的 torch/torch_geometric。

### IEEE 论文绘图规范

统一绘图工具位于项目根目录的 \`ieee_plot_standard.py\`，基于 Matplotlib + SciencePlots 的 science、ieee、no-latex 风格，采用 Times New Roman/STIX 字体和色盲友好配色，不需要额外安装 LaTeX。导出时禁用 bbox_inches='tight' 自动裁边，以保留画布尺寸：单栏 PDF 宽度 252 pt、300 dpi PNG 宽度 1050 px；双栏 PDF 宽度 515.52 pt、300 dpi PNG 宽度 2148 px。IEEE 风格拓扑对照示例读取数据生成器输出的真实线路和开关状态：

\`\`\`powershell
python examples/plot_ieee_topology.py --data outputs/demo
\`\`\`

默认输出到 \`outputs/figures/Fig_topology_comparison.pdf\` 和 \`.png\`。该示例只绘制物理拓扑与滞后输入拓扑，不生成或替代尚未计算的模型定位性能指标。新增实验图统一调用 \`apply_ieee_style()\` 和 \`save_ieee_figure()\`，并使用 \`IEEE_SINGLE_COL_IN\` / \`IEEE_DOUBLE_COL_IN\` 控制版面宽度。

## 运行记录及可重复性

`validation_report.json` 为独立前次执行记录（Linux / CPython 3.12.14，24 passed）；本次 GitHub 上传不等于在 Windows / AutoDL 重测。完整生成样例由上述命令生成，可按 `event_id` 对正确/滞后输入分组划分，避免数据泄漏。对故障物理模型及接口范围的详细说明见附带的项目交付说明。

Python 依赖固定在 `requirements.txt`。不要提交 `.venv/`、密钥、令牌或个人数据。
