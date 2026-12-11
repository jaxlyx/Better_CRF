# Better CRF：秀丽隐杆线虫头部神经元身份识别

软件发行版本：**2.2.0** · 拟合模型：**CRF 2.1**

Better CRF 根据三维几何位置、同步的前进/后退行为，以及同一只线虫内部的神经活动关系，推断头部神经元身份。随包提供 191 个身份的拟合先验、Python 接口、命令行工具和本地交互标注界面；缺少活动或行为数据时，可使用可用的几何证据完成推理。

## 2.2.0 新增了什么

| 更新 | 功能与使用效果 |
|---|---|
| **统一几何预处理** | Python、文件预测、命令行和标注编辑器共用同一流程。默认使用 `scale_normalization="rms"`，将输入点云的中心化 RMS 半径匹配到训练均值点云，并保存缩放因子、仿射变换和处理前后的坐标。 |
| **批量暂存标注** | 可以连续修改多个 ROI，最后点击“应用 N 项并推理”统一计算。支持整批身份交换、草稿保存/恢复和过期页面冲突检查；推理失败时保留草稿与上一次成功结果。 |
| **CUDA 局部搜索加速** | 将大规模交换、三循环候选的增益计算移至 GPU，使用 float64 运算并缓存完整候选集合。保留候选、硬约束与搜索预算；显存不足时回退到 CPU。 |
| **独立离线 HTML** | 新增 `run.export_html()`，生成内嵌 Plotly、三维点云、标注、活动和行为的 `annotations_viewer.html`。关闭 Python 内核与服务器后，仍可选点、查身份、看曲线和导出所选轨迹 CSV。 |
| **相对支持度筛选** | 按当前分配身份的支持度筛选点云，同时更新身份标签、ROI 列表和显示数量。锚点、人工标注与暂存修改可单独保留；在线界面和离线 HTML 均可使用。 |
| **神经元知识卡片** | 覆盖全部 191 个身份，提供不超过 50 字的中文简述、类型/功能、前两位化学连接上游/下游及来源。可查看当前身份或 Top5 候选的知识，不改变模型打分和标注。 |
| **编辑器布局改进** | 桌面端同时容纳三维点云和活动曲线，侧栏独立滚动、批量操作按钮固定可见；支持调整点大小，并增强行为时间条的可读性。 |
| **数据转换入口** | 新增 W2 双通道活动数据、W3 活动浏览器 HTML 的转换脚本与 notebook，输出带来源信息的 NPZ/H5，便于接入预测与标注流程。 |
| **发布与资源完整性管理** | 新增版本同步/校验脚本、变更记录和发布指南；资源 JSON 统一换行并更新校验值，Git 按原始字节保存模型资源，避免跨平台检出时破坏校验。 |

本版同时修复了：

- 输入 ROI 数多于图谱点数时，盲配准中的矩形匹配维度错误。
- 对已声明为 `AP_DV_LR` 的输入，显式指定 `blind` 或 `anchors` 后未按请求重新配准的问题。
- Query-H5 中 `metadata_json` 未从数据集或根属性正确读取，以及 UTF-8 字节字符串处理问题。

**默认行为变化：**2.2.0 会自动统一点云尺度，因此同一个输入文件的预测可能与旧流程不同。已有物理尺度校准的局部视野、少量 ROI 或裁剪点云，宜使用 `scale_normalization="none"` 保留给定尺度。训练先验与选定权重沿用原拟合版本；经验尺度归一化不能代替显微镜像素/体素的物理校准。

完整记录见[版本变更](CHANGELOG.md)、[几何预处理说明](info/PREPROCESSING.md)和[加速验证](info/EDITOR_SPEED.md)。

## 安装

需要 **Python 3.11 及以上**，以及适合当前系统的 CPU 或 CUDA 版 PyTorch。在准备好 Python 环境后执行：

```powershell
git clone https://github.com/jaxlyx/Better_CRF.git
cd Better_CRF
python -m pip install ".[interactive,notebooks]"
```

仅使用推理接口时，可以改为 `python -m pip install .`。拟合先验和编辑器资源随包提供，选定的成对势推理流程不需要另行下载模型，也不依赖当前工作目录。

需要固定到本次发布的源码版本时：

```powershell
python -m pip install "better-crf[interactive,notebooks] @ git+https://github.com/jaxlyx/Better_CRF.git@v2.2.0"
```

## 快速开始

### 使用 notebook 标注数据

打开 [demo/03_annotate_data.ipynb](demo/03_annotate_data.ipynb)，设置：

- `INPUT_FILE`：准备好的 Query 文件；保留 `None` 可运行内置模拟示例。
- `INPUT_TYPE`：`auto`、`npz`、`h5`、`hdf5`、`csv`、`tsv` 或 `json`。
- `OUTPUT_DIR`：本次标注的输出目录。
- `DISPLAY_ACTIVITY`：可选的活动显示来源。
- `REGISTRATION` 和 `SCALE_NORMALIZATION`：配准与尺度策略。

依次运行后，会保存初始标注并给出本地交互页面。完成网页中的人工校正后，运行最后的保存单元，可同时导出标注与独立离线 HTML。模拟示例用于检查流程是否可运行，不用于估计生物学识别准确率。

### 使用 Python 接口

输入文件应符合下文的 Query 约定。文件预测会保存结果和预处理记录：

```python
from better_crf import Model

model = Model()  # 加载一次先验，可复用于多个输入
frame, result = model.predict_file("query.npz", "outputs/annotations")

print(frame[["roi_id", "prediction", "score"]].head())
print(result["preprocessing"]["scale"]["scale_factor"])
```

也可以先读取 Query，在内存中推理：

```python
from better_crf import load_query

query = load_query("query.npz")
result = model.predict(query)

names = result["prediction"]       # 每个 ROI 的预测身份，可为 __unassigned__
top5 = result["ranking"][:, :5]    # 前五个候选身份
scores = result["score"]           # 诊断性间隔分数，未经正确率校准
```

通过 `model.with_config(activity_unary=0.25)` 可复用已加载的先验并修改配置。

## 输入约定与几何预处理

支持 Query-NPZ、Query-H5、CSV/TSV 和 JSON。完整字段与格式见[接口协议](info/INTERFACE_PROTOCOL.md)。

| 字段 | 约定 |
|---|---|
| `xyz` | 有限的 N×3 坐标，至少两个 ROI；`AP_DV_LR` 的列顺序为前后、背腹、左右，正方向分别为前、背、右。 |
| `roi_id` | 与输入行对应的唯一来源 ID。活动和显示数据按该 ID 关联，不随预测身份改变。 |
| `anchors` | 可选的 `{行号: "身份"}`，行号从 0 开始；只有明确提供的锚点才会固定身份。 |
| `activity` | 可选的 N×T 活动矩阵，必须事先与相同 ROI 对齐；缺失值保留为 NaN。 |
| `time` / `volume_id` | 分别保存实测秒数和原始体积编号；没有真实时间依据时，不把体积编号标成秒。 |
| `velocity` | 可选的 T 长度有符号行为量，前进为正、后退为负；缺少该信息时，方向一元项不提供证据。 |

原始采集 Session-H5 需要先准备静态几何和真实 ROI 对应关系，才能作为空间身份识别的 Query；它也可作为单独的活动显示来源。同步活动关系在同一只虫内部计算，不跨个体逐帧比较时间序列。

2.2.0 先执行单一各向同性尺度归一化，再根据坐标声明和配准模式处理姿态：

- `registration="auto"`：对 `AP_DV_LR` 输入按已对齐声明处理；原生坐标根据锚点数量选择锚点配准或盲配准。
- `registration="blind"`：即使输入声明为已对齐，也重新搜索姿态；要求没有锚点。
- `registration="anchors"`：显式使用至少四个非共面锚点配准。
- 盲配准保留反射候选，根据模型分数选择姿态；无标签点云不能据此验证解剖学左右方向。部分锚定的原生坐标仍需至少四个非共面锚点。

对已有物理校准的局部点云，可关闭尺度归一化：

```python
result = model.predict(query, scale_normalization="none")
```

手工修改身份时，编辑器沿用初始化后冻结的坐标，不重复归一化。切换预处理策略或升级导致会话签名变化时，保留原输出，并为新流程选择新的输出目录。

## 交互标注与活动查看

### 启动编辑器

```powershell
better-crf-editor --input query.npz --output outputs/review --port 8765
```

打开 `http://127.0.0.1:8765/`，按以下流程操作：

1. 点击三维点云中的 ROI，或按来源 ROI/预测身份搜索。
2. 查看该 ROI 的 Top5、相对支持度、活动曲线和知识卡片。
3. 选择人工身份，点击“暂存此身份”；可继续修改其他 ROI。
4. 点击“应用 N 项并推理”，整批应用约束。紫色方块表示尚未应用的修改。
5. 需要放弃草稿时点击“撤销暂存”；保存会话可保留未应用草稿。

草稿应用成功前，预测、Top5 和支持度保持上一次成功推理的结果。进度区显示真实计算阶段、BP 迭代和耗时。人工锁定与姿态锚点有独立来源标记，不被赋予虚假的 100% 模型支持度。

“置信度筛选 · 当前身份相对支持度”使用当前分配身份的支持度筛选，不使用候选中的最大值。**90% 支持度阈值不等于 90% 识别正确率。**筛选只改变显示，不删除 ROI 或修改标注；“显示全部”可恢复视图。

### 关联活动与行为

Query 未携带所需显示信号时，可指定单独的活动来源：

```powershell
better-crf-editor --input query.npz --output outputs/review --port 8765 --display-activity recording.h5
```

界面支持 ratio、ΔR/R₀、有限连续片段内平滑、行为/刺激时间条及轨迹 CSV 导出。已存 ratio 与另行计算的钙信号/参考信号比值分开展示；缺失值不插补，活动始终按来源 ROI ID 关联。`display_activity` 仅用于显示，不替换模型推理使用的活动。

知识卡片的类型和功能说明主要位于神经元类别层面；上游/下游来自 Cook2019 成年雌雄同体化学连接矩阵的 July2020 修正版，按细胞级权重选取前两位。权重表示 EM 连续切片中的连接范围，不直接等同于突触数、功能相关性或兴奋/抑制符号。未知功能保留未知表述，详见[知识来源](info/NEURON_KNOWLEDGE.md)。

### 从 Python 保存及导出离线页面

```python
from better_crf import run_annotation

run = run_annotation("query.npz", "outputs/review", scale_normalization="rms")
print(run.url)  # 在浏览器中打开并完成标注

# 完成网页中的人工修改后执行
run.save()
viewer = run.export_html()  # 同时保存同一标注版本的 CSV、JSON 和 Query
print(viewer)

# 全部完成后关闭本次运行的服务器
run.close()
```

| 页面文件 | 用途 |
|---|---|
| `annotation_editor.html` | 本地交互编辑器入口，需要 Python 进程保持运行；支持身份修改和重新推理。 |
| `annotations_viewer.html` | 独立离线快照；关闭内核/服务器后仍可旋转点云、搜索选点、查看 Top5/支持度、切换信号、筛选和导出轨迹。继续修改身份需回到运行中的编辑器，修改后重新导出快照。 |

## 命令行预测与结果文件

```powershell
better-crf query.npz --output outputs/annotations
better-crf query.npz --output outputs/annotations --config overrides.json
better-crf query.npz --output outputs/annotations --coordinate-frame native --scale-normalization rms
```

主要输出如下；不同入口的详细字段见[接口协议](info/INTERFACE_PROTOCOL.md)：

| 文件 | 内容 |
|---|---|
| `annotations.csv` | 预测身份、分数和候选信息；编辑器保存时还区分已应用约束与暂存修改。 |
| `annotations.json` / `annotations.query.npz` | 编辑器可恢复会话与最近一次成功推理对应的 Query；草稿另存于会话 JSON。 |
| `annotations.npz` / `full_ranking.npz` / `confidence_features.npz` / `inference.json` | 文件预测入口的结果数组、完整排名、诊断特征和配置/来源记录。 |
| `preprocessing.json` | 尺度因子、配准方法、参考指纹和可复现输出坐标的仿射变换。 |
| `preprocessing_geometry.npz` / `preprocessed.query.npz` | 原始、对齐和参考坐标，以及可再次使用的预处理后 Query。 |

## 示例与数据转换

| Notebook | 内容 |
|---|---|
| [01_core_performance.ipynb](demo/01_core_performance.ipynb) | 已保存的留出实验 Top1/Top2/Top5、逐动物结果、受控消融，以及可运行的模拟集成检查。 |
| [02_learned_priors.ipynb](demo/02_learned_priors.ipynb) | 交互式三维图谱、位置变化、几何配对先验和活动先验。 |
| [03_annotate_data.ipynb](demo/03_annotate_data.ipynb) | 数据输入、自动保存、本地人工标注、ratio/行为联动和独立 HTML 导出。 |
| [data_transfomation.ipynb](demo/data_transfomation.ipynb) | W2 活动与 W3 浏览器 HTML 的转换、NPZ/H5 检查和来源清单。 |

转换函数位于 [demo/data_transformation.py](demo/data_transformation.py)。W2 缺少真实几何时输出活动侧车，不生成虚构坐标；W3 转换保留坐标、ROI 和尺度的来源及未验证状态，不能由格式转换推断真实解剖方向或物理标定。

## 验证结果与适用范围

2.2.0 发布时通过了 **32 项 Python 测试**，包括 RTX 3090 上的 CUDA 增益等价性检查；在线/离线筛选脚本、wheel 资源完整性及 Windows 检出副本加载也已检查。

已有固定姿态计时记录如下，仅计 `solve`，不包含特征加载和配准：

| 输入 | ROI 数 | 原实现 | CUDA 候选增益 | 加速比 |
|---|---:|---:|---:|---:|
| W3 固定姿态输入 | 136 | 232.452 秒 | 38.392 秒 | 6.05 倍 |
| W5 固定姿态输入及两个约束 | 125 | 190.157 秒 | 33.592 秒 | 5.66 倍 |

这两次受控运行中的预测、完整排名、分数和置信诊断特征一致；计时不代表所有数据或硬件上的速度，执行等价性也不构成独立准确率评估。完整条件见[加速验证说明](info/EDITOR_SPEED.md)。

核心 notebook 保存的历史留出实验为 **Top1 300/377（79.58%）**、**Top5 94.43%**，涉及五个动物，每个动物给定的六个锚点不计入评分。该实验使用排除测试动物的训练先验；随包部署图谱来自完整 116 份几何数据的拟合，两者的评估范围分开记录。

**上述准确率早于本版默认 RMS 预处理，尚未针对新默认策略独立重测。**完整数据重新拟合后也没有附带新的置信度校准。支持度、诊断性间隔分数和人工修改后的预测均不应视为正确率保证。默认完整推理包含多个结构化优化阶段，大点云仍可能需要数分钟。

## 仓库结构与版本管理

```text
src/better_crf/        Python 接口、推理核心和编辑器
  _model/             拟合先验、配置与校验清单
demo/                 核心检查、标注及数据转换 notebook
info/                 接口、预处理、加速和知识来源说明
scripts/              版本同步与完整性校验工具
CHANGELOG.md          各版本变更记录
RELEASE.md            开发、验证、打标签与发布流程
```

仓库分发拟合参数和小型评估汇总，原始成像、个体活动记录、个人标注与训练观测库不随包发布。当前选定的成对势推理流程可独立使用；实验性高阶分支需要额外的外部训练观测库。

软件版本、`better_crf.__version__`、资源清单与文档发行号通过以下脚本同步：

```powershell
python scripts/release_version.py --check
# 下次准备补丁版本时使用
python scripts/release_version.py 2.2.1
```

版本采用 `主版本.次版本.修订号`，Git 标签采用 `v2.2.0` 形式。保留已发布标签，通过新版本记录后续变化。完整流程与命令见[发布指南](RELEASE.md)。

## Wenlab 组织镜像

个人主库 [jaxlyx/Better_CRF](https://github.com/jaxlyx/Better_CRF) 向组织镜像
[Wenlab/Better_CRF](https://github.com/Wenlab/Better_CRF) 单向同步全部分支和版本标签。
继续在个人主库开发、提交和发布；推送后由 GitHub Actions 更新组织镜像。
也可以使用脚本手动补同步。
镜像按主库覆盖和删除对应引用，组织镜像用于查看、克隆和备份，不独立开发。
配置、手动补同步与验证方法见[镜像同步说明](info/MIRROR_SYNC.md)。
