# 神经元基础知识卡片

版本：2026-11-18。用于人工核对当前身份与候选资料；不参与 CRF、支持度、活动匹配或自动判错。

覆盖模型的 191 个身份、88 类；每条短说明至多 50 个 Unicode 字符（本版最大 39）。身份标题和折叠来源不计入短说明。

## 来源与范围

- 类型和功能人工归纳自已读取的 WormAtlas 个体页面；页面空缺时补充原始论文。功能支持只表示该描述有来源，不表示该神经元只执行这一种功能。
- 上游/下游来自 Cook 等 2019 全动物连接组的成体雌雄同体化学连接矩阵，使用 2020 年 7 月修订文件。
- 行为/感觉功能通常为类别层面的描述；结构伙伴按具体细胞计算，保留 L/R。ASEL/ASER 分别注明对盐浓度升高/降低的响应；不把 AWC ON/OFF 亚型固定到某一侧。
- `功能未明` 表示本次所用来源不足以给出确定功能，不表示所有文献都没有相关发现；`或相关` 表示来源中仍带不确定性。
- WormAtlas 原站部分页面使用 .html，部分使用 .htm；来源列表保留此次实际成功读取的地址。RIC 页面此次未成功获取，RIC 描述使用 Zhao 等原始研究与 NemaNode 类型元数据。
- 获取公开 WormAtlas 页面时，系统与 Conda 均未信任其站点证书；只对这些不含私人信息的公开读取使用请求级证书例外，未改动系统设置。原始缓存与哈希用于审计。

## 连接规则

原 XLSX 的 TITLE AND LEGEND 明确规定：行是突触前细胞、列是突触后细胞；权重为连接占据的 EM 连续切片总量，综合连接数量和规模，不是直接突触数。参考由多个个体拼合，含缺口外推。
对每个身份，分别按入列/出行中正权重降序选前两个神经元；排除自连接、肌肉和其他非神经细胞。同分按名称排序；不把伙伴限制在 191 个头部身份内。
AS01/AS1、DA01/DA1 等运动神经元名称先统一，再查找矩阵。无正权重时写 `未记`，不能推断该细胞没有输入/输出。
化学连接不代表活动相关、不表示兴奋或抑制、也不能涵盖电突触及肽类的非突触调节。知识说明与当前虫子的钙成像曲线分别展示。

## 原始论文补充

- [Turek等2016：RIS/FLP-11诱导睡眠](https://elifesciences.org/articles/12499)；DOI `10.7554/eLife.12499`。
- [Lim等2016：RID维持前进状态](https://elifesciences.org/articles/19887)；DOI `10.7554/eLife.19887`。
- [Shen等2016：RME调节头部摆动幅度](https://elifesciences.org/articles/14197)；DOI `10.7554/eLife.14197`。
- [Bhatla等2015：光诱咽泵抑制与吐食](https://pmc.ncbi.nlm.nih.gov/articles/PMC4546535/)；DOI `10.1016/j.cub.2015.06.052`。
- [Zhao等2026：RIC章鱼胺与饥饿增强学习](https://doi.org/10.1002/advs.202513842)；DOI `10.1002/advs.202513842`。

## 全部短说明

| 身份 | 说明 |
|---|---|
| ADAL | 中间·功能未明；上URXL/VB1；下AVBR/AVJR |
| ADAR | 中间·功能未明；上RIMR/RICL；下AVBR/RIMR |
| ADEL | 感觉·触食减速；上FLPL/BDUL；下RIGL/RIGR |
| ADER | 感觉·触食减速；上FLPR/ADEL；下RIGL/RIGR |
| ADFL | 感觉·化学感觉；上AWBL/ASHL；下RIAL/AIZL |
| ADFR | 感觉·化学感觉；上AWAR/AWBR；下RIAR/AIZR |
| ADLL | 感觉·厌恶化学刺激；上ASHL/ASER；下AIBL/AIAL |
| ADLR | 感觉·厌恶化学刺激；上ASHR/AIAR；下AIBR/AVDL |
| AFDL | 感觉·温度感知；上AINR/AWAL；下AIYL/AWBL |
| AFDR | 感觉·温度感知；上AWAR/AINL；下AIYR/ASER |
| AIAL | 中间·感觉整合；上ASGL/ASKL；下AIBL/ASER |
| AIAR | 中间·感觉整合；上ASGR/ASKR；下AIBR/ADLR |
| AIBL | 中间·局部觅食调节；上AIZR/AIAL；下RIMR/AVBL |
| AIBR | 中间·局部觅食调节；上AIZL/AIAR；下RIML/SMDDL |
| AIML | 中间·回收血清素；上AIAL/ASKL；下AIAL/ASGL |
| AIMR | 中间·回收血清素；上ASKR/URXR；下AIAR/ASGR |
| AINL | 中间·低温耐受；上CEPDL/AINR；下ASIL/AFDR |
| AINR | 中间·低温耐受；上AFDL/ASGL；下AFDL/BAGR |
| AIYL | 中间·趋温与感觉整合；上ASEL/AFDL；下AIZL/RIAL |
| AIYR | 中间·趋温与感觉整合；上ASER/AFDR；下AIZR/RIBR |
| AIZL | 中间·趋温与感觉整合；上AIYL/ADFL；下AIBR/RIML |
| AIZR | 中间·趋温与感觉整合；上AIYR/ADFR；下AIBL/RIMR |
| ALA | 中间/感觉·促睡眠；上ADLL/ASJL；下PVDL/PVDR |
| AQR | 感觉·氧气感知；上PVPL/DVA；下AVBR/BAGL |
| AS1 | 运动·协调体波传播；上DB1/DA1；下VD1/DA1 |
| ASEL | 感觉·盐浓度升高响应；上AWCR/AWAL；下AIYL/AIYR |
| ASER | 感觉·盐浓度降低响应；上ADLL/AIAL；下AIYR/AIBR |
| ASGL | 感觉·化学感觉；上AIML/ASIL；下AIAL/AIBL |
| ASGR | 感觉·化学感觉；上AIMR/AIAR；下AIAR/AIBR |
| ASHL | 感觉·伤害刺激回避；上ADLL/HSNR；下AIAL/AVDR |
| ASHR | 感觉·伤害刺激回避；上ADFR/RIFR；下AIAR/AVDL |
| ASIL | 感觉·食物与休眠调节；上AINL/AWAR；下ASER/AWCR |
| ASIR | 感觉·食物与休眠调节；上AIAR/AWCR；下AWCR/AIAR |
| ASJL | 感觉·光感与休眠调节；上AIAL/PVQL；下PVQL/ASKL |
| ASJR | 感觉·光感与休眠调节；上AIMR/ALA；下PVQR/ASKR |
| ASKL | 感觉·化学及信息素感知；上ASJL/PVQL；下AIAL/AIBL |
| ASKR | 感觉·化学及信息素感知；上ASJR/PVQR；下AIAR/AIMR |
| AUAL | 中间·聚食行为调节；上URXL/ADFL；下RIBL/RIAL |
| AUAR | 中间·聚食行为调节；上URXR/ADFR；下RIBR/RIAR |
| AVAL | 中间·促后退；上SAAVL/PHBL；下PVCL/PVCR |
| AVAR | 中间·促后退；上AVDR/FLPL；下DA8/PVCL |
| AVBL | 中间·促前进；上FLPR/RIFL；下AVAR/AVAL |
| AVBR | 中间·促前进；上RIFR/PVCL；下AVAR/AVAL |
| AVDL | 中间·头触后退；上FLPL/ASHR；下AVAL/AVAR |
| AVDR | 中间·头触后退；上FLPL/ASHL；下AVAR/AVAL |
| AVEL | 中间·促后退；上OLLR/AIZR；下SABD/AVAL |
| AVER | 中间·促后退；上OLLL/AIZL；下AVAR/AVAL |
| AVFL | 中间·产卵前加速；上HSNL/AVFR；下AVFR/AVG |
| AVFR | 中间·产卵前加速；上AVFL/AVHL；下AVFL/AVBL |
| AVG | 中间·轴突导向；上PHAL/PHAR；下AVJL/AVBL |
| AVHL | 中间·触诱逃避调节；上AVFL/PHAL；下ADFR/AVFR |
| AVHR | 中间·触诱逃避调节；上AVFR/PVPL；下PVPL/RIR |
| AVJL | 中间·功能未明；上ADAR/PVR；下AVBR/AVBL |
| AVJR | 中间·功能未明；上ADAL/ADLL；下AVBL/AVDR |
| AVKL | 中间·头部弯曲调节；上RIGR/PDER；下RIVL/AVEL |
| AVKR | 中间·头部弯曲调节；上RIGL/RMFL；下RIML/AVKL |
| AVL | 中间/运动·排便运动；上DVB/RIS；下SABD/SABVL |
| AWAL | 感觉·吸引性气味感知；上AIYL/AWBL；下AIZL/AWBL |
| AWAR | 感觉·吸引性气味感知；上AIAR/PVQR；下AIZR/AFDR |
| AWBL | 感觉·厌恶气味感知；上AWAL/HSNL；下ADFL/AIZL |
| AWBR | 感觉·厌恶气味感知；上ADFR/AVHL；下AIZR/ADFR |
| AWCL | 感觉·气味感知与觅食；上AWCR/ASEL；下AIYL/AIBL |
| AWCR | 感觉·气味感知与觅食；上ASEL/AWCL；下AIYR/AIBR |
| BAGL | 感觉·氧及二氧化碳感知；上AQR/RIBR；下RIBR/RIAR |
| BAGR | 感觉·氧及二氧化碳感知；上AINR/AQR；下RIBL/RIAL |
| CEPDL | 感觉·头触感知与触食减速；上RIH/OLLL；下OLQDL/IL1DL |
| CEPDR | 感觉·头触感知与触食减速；上ADER/OLLR；下OLQDR/RICR |
| CEPVL | 感觉·头触感知与触食减速；上OLLL/RIS；下RICL/OLQVL |
| CEPVR | 感觉·头触感知与触食减速；上OLLR/SMBVR；下RMHR/OLLR |
| DA1 | 运动·后退运动；上DB1/AVEL；下AS1/VD1 |
| DB1 | 运动/感觉·前进及本体感觉；上AS1/AS2；下DD1/AS1 |
| DB2 | 运动/感觉·前进及本体感觉；上PVCL/PVCR；下VD3/DD2 |
| DD1 | 运动·协调体部运动；上DB1/VB2；下DA2/VD2 |
| FLPL | 感觉·强触与高温回避；上FLPR/ADEL；下AVAR/AVDR |
| FLPR | 感觉·强触与高温回避；上ADER/AVJR；下AVBL/AVDL |
| I1L | 咽中间·调节咽泵；上I2L/I5；下I2L/M3L |
| I1R | 咽中间·调节咽泵；上I2R/I3；下I2R/M3R |
| I2L | 咽感觉/运动·光诱咽泵抑制；上I1L/I2R；下NSMR/NSML |
| I2R | 咽感觉/运动·光诱咽泵抑制；上I4/I1R；下NSML/I4 |
| I3 | 咽中间·功能未明；上I6/M1；下I5/M1 |
| I4 | 咽中间·功能未明；上I2R/I2L；下M3R/NSMR |
| I5 | 咽中间·咽肌舒张调节；上M2R/I1L；下M4/I4 |
| I6 | 咽中间·功能未明；上NSMR/I2R；下NSML/NSMR |
| IL1DL | 感觉/运动/中间·头缩回反射；上CEPDL/IL2DL；下RIPL/URADL |
| IL1DR | 感觉/运动/中间·头缩回反射；上IL2DR/CEPDR；下RMDVR/RIPR |
| IL1L | 感觉/运动/中间·头缩回反射；上URBL/IL2L；下RMDVL/RMDDL |
| IL1R | 感觉/运动/中间·头缩回反射；上RMDDL/URBR；下RMDVR/RMDDR |
| IL1VL | 感觉/运动/中间·头缩回反射；上IL2VL/CEPVL；下RMDDL/RIPL |
| IL1VR | 感觉/运动/中间·头缩回反射；上IL2VR/PVR；下RMDDR/RIPR |
| IL2DL | 感觉·休眠幼虫摆立；上CEPDL/IL1DL；下RIPL/IL1DL |
| IL2DR | 感觉·休眠幼虫摆立；上IL1DR；下RIPR/IL1DR |
| IL2L | 感觉·休眠幼虫摆立；上ADEL/AWCR；下RIH/OLQDL |
| IL2R | 感觉·休眠幼虫摆立；上RIH/URBR；下OLQVR/RIH |
| IL2VL | 感觉·休眠幼虫摆立；上RIH；下RIPL/IL1VL |
| IL2VR | 感觉·休眠幼虫摆立；上RIH/CEPVR；下RIPR/IL1VR |
| M1 | 咽运动·光诱吐食；上MI/I2R；下I3/MI |
| M2L | 咽运动·功能未明；上I4/I5；下I4/M3L |
| M2R | 咽运动·功能未明；上I1R/I2R；下I5/M3L |
| M3L | 咽运动·促进咽肌舒张；上NSML/I6；下NSML |
| M3R | 咽运动·促进咽肌舒张；上NSMR/I4；下M4 |
| M4 | 咽运动·驱动咽峡蠕动；上I5/I6；下I4/I5 |
| M5 | 咽运动·功能未明；上I5/M1；下I5/M1 |
| MCL | 咽运动·咽泵起搏；上I1R/MI；下未记 |
| MCR | 咽运动·咽泵起搏；上I1R/I1L；下未记 |
| MI | 咽运动/中间·功能未明；上M1/I5；下M1/M2L |
| NSML | 咽感觉/运动/调节·食物信号调节；上I2R/I6；下M3L/M4 |
| NSMR | 咽感觉/运动/调节·食物信号调节；上I2L/I6；下M3R/I6 |
| OLLL | 感觉·机械感觉；上URYVL/CEPDL；下AVER/RIBL |
| OLLR | 感觉·机械感觉；上CEPVR/CEPDR；下AVEL/RMDDR |
| OLQDL | 感觉/中间·头缩回反射；上CEPDL/IL2L；下RMDDR/SIBVL |
| OLQDR | 感觉/中间·头缩回反射；上CEPDR/IL2R；下RMDDL/SIBVR |
| OLQVL | 感觉/中间·头缩回反射；上CEPVL/IL2L；下RMDVR/SIBDL |
| OLQVR | 感觉/中间·头缩回反射；上IL2R/CEPVR；下RIH/RIPR |
| RIAL | 中间·趋温与感觉整合；上AIYL/ADFL；下RMDDL/RMDVL |
| RIAR | 中间·趋温与感觉整合；上ADFR/AIYR；下RMDVL/RMDDR |
| RIBL | 中间·感觉信息整合；上AIYL/AUAL；下AVER/AUAL |
| RIBR | 中间·感觉信息整合；上AIYR/AUAR；下BAGL/RIAR |
| RICL | 中间/调节·饥饿学习调节；上CEPVL/CEPDR；下AVAR/AVAL |
| RICR | 中间/调节·饥饿学习调节；上CEPDR/CEPVL；下AVAL/AVAR |
| RID | 调节·维持前进；上PVCR/PVCL；下RMED/DD1 |
| RIFL | 中间·功能未明；上AIAL/HSNL；下AVBL/AVJR |
| RIFR | 中间·功能未明；上AIAR/HSNR；下AVBR/RIMR |
| RIGL | 中间·功能未明；上ADEL/DVC；下RMHR/AVKR |
| RIGR | 中间·功能未明；上ADFR/ADEL；下AVKL/RMHL |
| RIH | 中间·回收血清素；上IL2L/IL2R；下RIAR/RIAL |
| RIML | 中间/运动·后退与头动调节；上AIBR/AIZL；下AIBR/RMDR |
| RIMR | 中间/运动·后退与头动调节；上AIBL/AIZR；下AIBL/RMDL |
| RIPL | 中间·触诱咽泵抑制；上IL2VL/IL2DL；下BAGL/OLLL |
| RIPR | 中间·触诱咽泵抑制；上IL2DR/IL2VR；下OLQDR/AVBR |
| RIR | 中间·功能未明；上AVHR/RIGL；下AIZR/AIZL |
| RIS | 中间·促睡眠；上SDQL/RIBL；下AVER/RIBR |
| RIVL | 中间/运动·转弯腹侧偏向；上RIAL/RIVR；下SAADR/SMDDR |
| RIVR | 中间/运动·转弯腹侧偏向；上RIAL/ADAR；下SAADL/RIVL |
| RMDDL | 运动·觅食头动及缩回；上RIAL/RIAR；下RMDVR/IL1R |
| RMDDR | 运动·觅食头动及缩回；上RIAR/RMDVL；下RMDVL/RMDVR |
| RMDL | 运动·觅食头动及缩回；上RIAL/RMGR；下RIAR/RIAL |
| RMDR | 运动·觅食头动及缩回；上RIAR/RIML；下RIAR/RIAL |
| RMDVL | 运动·觅食头动及缩回；上RIAR/RIAL；下RMDDR/OLQVR |
| RMDVR | 运动·觅食头动及缩回；上RIAL/RIAR；下RMDDL/URAVL |
| RMED | 运动·限制头摆幅度；上SMBDR/SMDVR；下SMDDR/RIBL |
| RMEL | 运动·限制头摆幅度；上IL2DR/IL2DL；下IL1R/OLLR |
| RMER | 运动·限制头摆幅度；上IL2VR/IL2DR；下IL1L/RMHR |
| RMEV | 运动·限制头摆幅度；上SMBVL/IL2VR；下RIBR/RIH |
| RMFL | 运动·功能未明；上DVC/VB1；下AVKR/RMDR |
| RMFR | 运动·功能未明；上SAAVL/DVC；下AVKR/AVKL |
| RMGL | 中间·聚食与信息素整合；上RMHR/ADEL；下RMDR/RMDVL |
| RMGR | 中间·聚食与信息素整合；上URBR/ASHR；下RMDVR/RMDL |
| RMHL | 运动·功能未明；上RIGR/SDQR；下IL1R/RMDDL |
| RMHR | 运动·功能未明；上RIGL/CEPVR；下RMGL/RMDL |
| SAADL | 中间/运动·功能未明；上VB1/SMBVL；下AVAL/RIMR |
| SAADR | 中间/运动·功能未明；上SMBVR/RIVL；下AVAR/RIMR |
| SAAVL | 中间/运动·功能未明；上RIMR/RIML；下AVAL/RIMR |
| SAAVR | 中间/运动·功能未明；上RIML/SMBDL；下AVAR/SMDDL |
| SABD | 中间/运动·功能未明；上AVEL/AVL；下SAADL/SAADR |
| SABVL | 中间/运动·功能未明；上AVEL/AVER；下RIGR |
| SABVR | 中间/运动·功能未明；上AVEL/AVER；下未记 |
| SIADL | 中间/运动·神经环定位；上SMBDL/SMDDL；下SMBDL/SMDDL |
| SIADR | 中间/运动·神经环定位；上SMBDR/SMDDR；下SMBDR/SMDDR |
| SIAVL | 中间/运动·神经环定位；上SMDVR/PLNL；下PLNL/SMDVR |
| SIAVR | 中间/运动·神经环定位；上SMDVL/PLNR；下PLNR/SIBVL |
| SIBDL | 中间/运动·神经环定位；上SMDDL/OLQVL；下SIADL |
| SIBDR | 中间/运动·神经环定位；上OLQVR/SMDDR；下SMDDR/SIADR |
| SIBVL | 中间/运动·神经环定位；上SMDVL/OLQDL；下SIAVR/ALNR |
| SIBVR | 中间/运动·神经环定位；上SMDVR/PVCR；下SIAVL/AVDR |
| SMBDL | 运动·控制体波幅度；上AIZL/SIADL；下SIADL/SDQR |
| SMBDR | 运动·控制体波幅度；上AIZR/SIADR；下RMED/SIADR |
| SMBVL | 运动·控制体波幅度；上AIZL/PLNL；下RMEV/SAADL |
| SMBVR | 运动·控制体波幅度；上ADFR/AIZR；下SAADR/CEPVR |
| SMDDL | 运动·调节急转弯幅度；上RIAR/RIAL；下SMDVR/RIAR |
| SMDDR | 运动·调节急转弯幅度；上RIAL/RIAR；下SIADR/SIBDR |
| SMDVL | 运动·调节急转弯幅度；上RIAR/RIAL；下RIAR/SIAVR |
| SMDVR | 运动·调节急转弯幅度；上RIAL/RIAR；下SIAVL/SIBVR |
| URADL | 运动·功能未明；上IL1DL/CEPDL；下RIPL/RMEL |
| URADR | 运动·功能未明；上IL1DR/IL2DR；下RIPR/IL1DR |
| URAVL | 运动·功能未明；上RMDVR/IL2VL；下RIPL/RMEV |
| URAVR | 运动·功能未明；上IL2VR/IL1VR；下RIPR/IL1VR |
| URBL | 中间·功能未明；上CEPDL/ADEL；下URXL/IL1L |
| URBR | 中间·功能未明；上CEPDR/URXR；下URXR/RMGR |
| URXL | 感觉/中间·氧气感知；上URBL/RIR；下RIAL/AUAL |
| URXR | 感觉/中间·氧气感知；上URBR/ADFR；下AUAR/RIAR |
| URYDL | 感觉·或参与病原感知；上CEPDL/AIZL；下RMDVL/RMDDR |
| URYDR | 感觉·或参与病原感知；上CEPDR/ADAR；下RMDVR/SMDDL |
| URYVL | 感觉·或参与病原感知；上CEPVL/IL1VL；下AVER/RMDDL |
| URYVR | 感觉·或参与病原感知；上RIS/RIH；下RMDDR/AVEL |
| VA1 | 运动·体部运动；上AVEL/VD1；下DD1/VD1 |
| VA2 | 运动·体部运动；上VD2/AVAL；下VD2/DD1 |
| VB1 | 运动/感觉·前进及本体感觉；上RIML/RICR；下SAADL/RIML |
| VB2 | 运动/感觉·前进及本体感觉；上VD2/AVBL；下DD1/VD2 |
| VB3 | 运动/感觉·前进及本体感觉；上VA4/VA3；下DD2/VA4 |
| VD1 | 运动·协调体部运动；上AS1/DB1；下VA1/VB1 |
| VD2 | 运动·协调体部运动；上VA2/DB1；下VA2/VB2 |
