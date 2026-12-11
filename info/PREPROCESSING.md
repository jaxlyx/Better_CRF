# 测试数据的统一几何预处理

2026-11-25：Python 预测、文件预测和交互标注共用同一套几何预处理。训练先验和 CRF 势函数权重不变。

## 检查结论

此前 `geometry.registration_poses` 提供了 PCA 初始化、允许镜像的刚体 ICP 和多候选姿势；四个及以上非共面的明确锚点可以做刚体拟合。`coordinate_frame="AP_DV_LR"` 则表示调用者已经完成方向校正。

这些刚体变换都没有尺度拟合。W3 的缩放仅在 `demo/data_transformation.py` 中完成，因此其他 Query 直接进入模型时并没有统一尺度。原来 Python、文件和交互标注还分别维护了盲配准入口。

现在这三个入口使用 `preprocessing.infer_query`，默认执行统一尺度和姿势处理。

## 数学定义

输入坐标为 \(x_i\)，训练资源 `geometry/position_priors.npz` 中的均值点云为 \(m_k\)。这里使用该均值点云，不重新读取或拟合测试动物的真实身份。

\[
c_x=\frac{1}{N}\sum_i x_i,\qquad
c_m=\frac{1}{K}\sum_k m_k,
\]
\[
r_x=\sqrt{\frac{1}{N}\sum_i\|x_i-c_x\|^2},\qquad
r_m=\sqrt{\frac{1}{K}\sum_k\|m_k-c_m\|^2},\qquad
s=\frac{r_m}{r_x}.
\]

尺度统一采用：

\[
\widetilde{x}_i=c_x+s(x_i-c_x).
\]

它只使用一个各向同性因子，因此距离整体乘以 \(s\)，角度、相对形状和 ROI 行顺序保持。输入已经匹配参考 RMS 时使用严格的 \(s=1\)，避免对预先缩放的 W3 再乘一次旧因子。`scale_normalization="none"` 则固定 \(s=1\)。

为避免原始尺度差异破坏最近邻匹配，数值计算先统一尺度，再拟合姿势。以输入质心为中心的缩放与正交旋转可交换；最终坐标统一写成：

\[
x_i^{\mathrm{out}}=s x_i R+t,\qquad R^TR=I.
\]

`matrix=sR`、`offset=t` 保存在变换记录中，按行向量约定使用 `xyz @ matrix + offset` 可重建最终坐标。记录包括 CRF 共享姿势阶段选定的最终刚体变换。

## 姿势处理规则

| 配置 | 行为 |
|---|---|
| `registration="auto"` 且输入为 `native`，无锚点 | 48 个带符号 PCA 初始化，刚体 ICP 提出候选，CRF 联合分数选择姿势 |
| `registration="auto"` 且输入为 `native`，至少四个非共面锚点 | 按明确锚点拟合允许镜像的正交变换 |
| `registration="auto"` 且输入为 `AP_DV_LR` | 保留已声明的基准姿势；CRF 原有的可选共享姿势阶段仍按配置执行 |
| `registration="blind"` | 强制重新搜索姿势，包括已声明 `AP_DV_LR` 的输入；需要零锚点 |
| `registration="anchors"` | 强制用至少四个非共面锚点拟合 |

锚点始终是显式输入。待识别神经元的人工真值不会用来选择方向或计算缩放。盲配准保留镜像候选，不能据此独立确认左右、背腹的生物学方向。

初始化后交互标注冻结最终坐标，后续增删身份约束、暂存批量标注和重新推理不再缩放或配准。

## 使用方法

```python
from better_crf import Model, Query, run_annotation

query = Query(xyz=xyz, roi_id=roi_id, coordinate_frame="native")
result = Model().predict(query, registration="auto", scale_normalization="rms")
print(result["preprocessing"])

run = run_annotation(
    "query.npz", "outputs/new_preprocessed_review",
    coordinate_frame="native", registration="auto", scale_normalization="rms",
)
```

`demo/03_annotate_data.ipynb` 提供 `COORDINATE_FRAME`、`REGISTRATION`、`SCALE_NORMALIZATION` 配置。`COORDINATE_FRAME=None` 使用文件内的声明；无此声明的 CSV 等输入按协议默认解释为 `AP_DV_LR`，原始方向数据应明确指定 `native`。

两个命令行入口均支持 `--scale-normalization rms|none`。内部数值内核 `advanced.engine.solve` 接收已准备的坐标，供固定姿势再推理使用；直接调用该内核会绕过公共入口的自动预处理。

## 保存与复核

| 文件 | 内容 |
|---|---|
| `preprocessing.json` | 版本、参考点云指纹、尺度因子、各阶段 RMS、姿势策略、仿射参数、重建误差 |
| `preprocessing_geometry.npz` | 当前输入 `xyz_raw`、最终 `xyz`、训练均值点云、原生 ROI ID、变换参数 |
| `preprocessed.query.npz` | 保留活动、时间、行为和 ROI 对应关系的最终坐标 Query |
| `inference.json` / `annotations.json` | 对应推理或会话中的预处理信息 |

这里的 `xyz_raw` 指这一次传入公共入口的坐标；若文件之前已经离线缩放，它不会冒充最初的显微镜坐标。原始输入文件保持原样。离线转换来源信息仍保留在 Query metadata 中，H5 的 metadata 也会读取。

换预处理策略后请用新输出目录。旧会话的输入、策略、冻结坐标核验继续生效，不能静默覆盖人工标注。

## 适用范围

- RMS 匹配只保证整体空间展布相同，不保证每个神经元的位置分布或三轴协方差相同；不做逐轴拉伸、非刚性展开或弯曲虫体拉直。
- 输入应覆盖与训练头部均值点云相近的视野。少量神经元、裁剪视野、离群点、分割遗漏都会影响 RMS；有可靠物理尺度的局部数据应设 `scale_normalization="none"`。
- 经验尺度统一不能推出显微镜的真实像素尺寸。发生非单位缩放时，输出 Query 标记为经验坐标，不能自动使用物理尺度域的置信度校准。
- 同时保留 `um` 与显式经验单位的输入约束。未知单位的像素坐标仍需准备物理校准或明确声明经验尺度。
- 新预处理策略的身份准确率仍需重新做按动物划分的独立评估，历史约 80% 的成绩不直接代表本次修改后的性能。

## 本地验证（2026-11-25）

32 项测试全部通过，包含 11 项新增预处理测试，覆盖缩放和旋转平移不变性、锚点与盲配准、三个公共入口一致性、重复输入不再缩放、冻结姿势编辑、会话恢复、H5 metadata 和退化点云处理。

另外对真实 W3 的 121 个 ROI 执行了两次完整默认推理：一次从原始尺度坐标开始走文件预测，另一次从离线缩放过的 Query 开始执行整个标注 notebook。

| 输入 | 输入 RMS 半径 | 本次缩放因子 | 输出 RMS 半径 |
|---|---:|---:|---:|
| W3 原始尺度 | 90.3290686257 | 0.3451863033 | 31.1803572766 |
| W3 离线缩放后的 Query | 31.1803572766 | 1.0 | 31.1803572766 |

两条路径的最终 XYZ 完全一致，身份预测也完全一致。原生 ROI 与活动对应关系保持，NPZ/H5 的坐标、活动和来源 metadata 一致。完整 notebook 四个代码单元均成功执行，包含独立 HTML 导出。这里没有独立人工身份真值评分，因此不能把预测一致性解释为身份准确率。

本地证据：`outputs/preprocessing_checks/unit_validation.json`、`w3_validation.json` 和交互式 `geometry_comparison.html`。新版 notebook 输出使用 `outputs/20261122dop3w3_preprocessed`，旧 W3 会话目录保留。
