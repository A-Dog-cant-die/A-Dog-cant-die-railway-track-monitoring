# v11 事实基础、方法与外部证据稿

本稿以2026-10-15保存的冻结协议、来源收据及实际数据产物为依据，供主报告和论文Methods使用。它不读取本轮Region5候选模型分数、不决定赢家；本轮模型完成数、最佳AP及稳定性应以最终试验账本和结果报告为准。文中路径均相对于本交付根目录。旧证据复用、本轮独立核对、公开任务新实验分别标注，避免将三类证据混合。

## 1. 固定研究任务与历史锚点

研究对象是Region5 Denise—Glenbury的完整存储通行记录与**已观察捣固安排日期**的弱关联：采集日与目标安排日相距不超过60天为正例；阴性仅表示没有匹配已观察安排。标签不等于作业实际执行状态、物理缺陷或健康真值，本文不能命名为事故识别准确率。输入需要完整记录才能计算，任务也不是实时预警。（来源：`PROTOCOL_FREEZE.json`、`inputs/split_manifest.csv`、`literature/METHODS_AND_LIMITS_CN.md`。）

|固定集合|记录数|正/负|日期数|pass数|三通道联合数值身份数|
|---|---:|---:|---:|---:|---:|
|2014训练|112|91/21|32|100|107|
|2015开发评价|251|160/91|56|226|251|

评价的56个日期中36正、20负，每日期标签唯一。记录、趟车、日期、数值源身份不是同一种单位：训练112条中存在重复数值来源，不能把它们全部称为独立采集样本。原人口和标签保持不变。2015已经反复参与方法选择；时间顺序虽仍为2014→2015，仍只能称为开发评价。（来源：`audit/SPLIT_GATE.json`、`inputs/split_manifest.csv`、`controls/CONSTANT_RECEIPT.json`。）

v7交付包CRC和文件清单复核通过，清单中的2138个文件与本机原目录SHA一致。保存预测回读复算：v7最佳记录AP为0.9495172465207973，旧M6+F16 Logistic为0.8798389909068906。两者是**含旧六项元信息的历史结果**，没有被改写成剔除异常字段后的新结果。本轮删除字段属于明确输入协议变体，须报告新旧差别。（来源：`audit/V7_BASELINE_ACCEPTANCE.json`、`reference_evidence/HISTORICAL_METRIC_READBACK.csv`、`reference_evidence/v7/predictions/`；复制来源SHA为`reference_evidence/COPY_SOURCE_SHA256.json`。）

## 2. stored_acc_samp：已查明的数值链与未闭合的物理链

旧v10来源核验已从两份原始`obj_dict.mat`解码41,744个对象，存储字段与原对象清单一致。本轮在对应输入SHA不变的范围复用这项审计，没有把它写成本轮重做的41,744对象解码。原`pass.m`构造器仅将外部参数`sa`赋给`obj.acc_samp`；代码将字段称作Hz并用于绘图轴，但目前没有找到`sa`生成公式、调用构造器的上游程序或保存`obj_dict.mat`的完整链。名义约1.6 kHz的论文说明不能证明每条实际存储值对应真实硬件采样率。（来源：`audit/V10_PROVENANCE_REUSE.json`、`reference_evidence/v10/provenance/PROVENANCE_REPORT_CN.md`、`reference_evidence/v10/provenance/SOURCE_LINE_EVIDENCE.csv`、`reference_evidence/v10/provenance/UPSTREAM_DOCUMENT_EVIDENCE.csv`；原数据论文[Scientific Data 2019](https://doi.org/10.1038/s41597-019-0148-9)。）

已定位两类不同现象。第一，363条活动记录有65条在早期CSV默认解析边界发生1 ULP差异，最大为2.2737367544323206e−13；该末位误差不能解释随后数百万量级的标准化值。第二，旧完整预算训练中log字段标准差仅1.6793853844e−8，评价侧存储字段外推后最大绝对z约6,550,945。保存模型该列最大绝对decision-score贡献约423,305，而其余123输入评分和最大绝对值约14.1072；9份旧保存模型预测可逐值重构。这里证明的是数值支持范围和实际加性评分依赖，不是硬件采样率变化、直接标签泄漏或物理故障机制。（来源：`reference_evidence/v10/diagnostics/METADATA_NUMERICAL_AUDIT_CN.md`、`reference_evidence/v10/diagnostics/RAW_LOG_Z_BY_DRAW_AND_SIDE.csv`、`reference_evidence/v10/diagnostics/SAVED_MODEL_COLUMN_CONTRIBUTIONS.csv`、`reference_evidence/v10/diagnostics/SAVED_PREDICTION_RECONSTRUCTION.csv`。）

本轮禁用`stored_acc_samp`本身、log/圆整/分箱/异常指示等变体，以及显式重建采样率、时长的代理；禁止维修日期、事件编号、文件名日期及标签推导量进入预测器。主线S仅用振动；M5固定为下表诊断信息，M5S按M5在前、振动在后拼接。删除一个异常字段并不证明剩余振动或M5已去除全部采集批次混杂。（来源：`PROTOCOL_FREEZE.json`、`src/model_core.py`、`src/ranking_core.py`、`reference_evidence/v10/diagnostics/SAFE_INPUT_CONTRACT.json`。）

|M5字段|本轮变换|用途与边界|
|---|---|---|
|c1_sample_count|自然对数|记录长度诊断，可能代理时长/采集过程。|
|GPS_raw_point_count|自然对数|GPS覆盖量诊断，不与样本数相除重建采样率。|
|same_direction_raw_reference_p95_m|原值|相对轨道参考的距离分布诊断。|
|same_direction_raw_fraction_points_within50m|原值|参考邻近覆盖比例诊断。|
|same_direction_raw_reference_span_fraction|原值|参考跨度覆盖诊断。|

M5不是校准后的维修概率，也未被证明全部可部署。本轮纯信号S的251条记录pooled AP严格大于0.95才满足约定开发目标；M5S高分不能替代这个条件。最小上游补件仍是`pass(...,sa,...)`调用及保存程序、原时钟/时间戳与公式、NI/LabVIEW实际配置、截取或重采样链、通道与GPS共同起点映射。（来源：`reference_evidence/v10/provenance/MINIMUM_UPSTREAM_REQUEST.json`、`PROTOCOL_FREEZE.json`。）

## 3. 本轮实际完成的提取及信号质量发现

本轮对363条固定活动记录的1089个三通道源文件实际提取11分支，逐条读取、计算、缓存、释放；不是重扫全187 GB库。每条RAW的136维F13/F16/F18与旧float32锚点逐元素相同；11份矩阵的363活动行均有限，缓存和矩阵逐行一致。1089个源文件重新核对SHA，均未改变。矩阵保留455行原索引，其中92行是原排除人口的NaN占位，不进入模型或填补。（来源：`audit/EXTRACTION_FINAL_RECEIPT.json`、`audit/EXTRACTION_READBACK.csv`、`features/MATRIX_REGISTRY.json`、`features/records/`。）

初始模型使用F13的49维与F16的69维，合计118维；原始与处理后并行时236维。F13是在1、2、4段共7块上计算三通道能量份额、对数比和不平衡；F16是三通道Welch的8箱log1p能量、8箱份额及7个相邻比，频带边界为0、0.01、0.025、0.05、0.1、0.2、0.3、0.4、0.5 cycles/sample。另缓存F18的18维固定块谱变化，是否纳入后续模型以追加协议为准；缓存可用不等于模型实验已经完成。固定8192样本块不称为等里程或等物理时长。（来源：`features/FEATURE_DEFINITIONS.json`、`src/signals.py`、`protocol/EXTRACTION_FREEZE.json`。）

|分支|实施定义|需要保留的解释边界|
|---|---|---|
|RAW|原存储波形|同源、同定义强锚点。|
|HAMP8 / HAMP3|7样本中位基线及残差中位尺度，8或3倍阈值替换|Hampel-type近似；高峰不自动是坏点。|
|DETREND2049|减去反射边界2049样本移动均值|去掉的低频未证实为噪声。|
|LOW020|四阶Butterworth SOS，0.20 cycles/sample，前后向滤波|固定数字频率敏感性处理，未校准物理噪声频带。|
|WAVE_BAYES|db4，最多5层，逐记录BayesShrink式软阈值|细节MAD也可能含真实冲击。|
|WAVE_SOFT025|同小波，四分之一通用软阈值|轻收缩变体，非新铁路算法精确复现。|
|STFT20|Hann256、重叠128；逐频率功率20%分位谱底，增益下限0.2，3×3平滑|持续信号也可能被当谱底，不称干净噪声。|
|PCA_RES / PCA_COMPONENT|记录内三通道去均值，分别删除/保留最大主成分|含中心化与投影两个因素，不能直接解释车辆—轨道物理分离。|
|COMMON_MEDIAN|逐索引减去三通道中位数|三轴不是可交换重复传感器，可能删除共同物理响应。|

全部处理仅用当前完整记录的无标签统计，不汇集2015总体拟合字典、噪声底或阈值；它仍是离线记录内自适应，不是因果在线算法。双向滤波、全记录协方差和完整通行汇总均需要未来样本。采样率链未闭合时只用数字频率；存储幅值不附加未经确认的g或m/s²单位。（来源：`src/signals.py`、`literature/METHODS_AND_LIMITS_CN.md`、`literature/DENOISER_REVIEW_CN.md`。）

实际质量诊断有11,979个记录×分支×通道行，全部唯一、有限；363份收据与诊断CSV在绝对容差1e−12内吻合。训练/评价c2 RMS中位数分别0.244352/0.0163475。LOW020该通道能量中位保留比为0.181786/0.682081，而WAVE_BAYES为0.935806/0.519416。处理作用显著依赖分布，不能把平滑或能量下降自动称为去噪成功。评价有一个c2峰均比270.199的记录，仍保留；1089原通道未出现所登记的重复极值>2或相邻相等≥1%信号，但缺ADC量程，不能由此排除所有饱和。（来源：`literature/SIGNAL_QUALITY_FINDINGS_CN.md`、`literature/signal_quality_tables/`、`literature/SIGNAL_QUALITY_RECEIPT.json`。）

全记录能量比、原abs幅值最高0.5%位置的能量比、0.3–0.5 cycles/sample频带保留比是不同量，均不等于真实SNR、缺陷召回或物理冲击保真。逐记录统计和图已保留，原高幅值位置未被用于排除记录。GPS原速度字段的单位仍未权威确认，且未建立波形样本共同时间轴；速度分布只作上下文，不用于恢复采样率。（来源：`features/SIGNAL_DIAGNOSTICS.csv`、`tables/GPS_VELOCITY_CONTEXT.csv`、`figures/ALL_RECORD_ENERGY_IMPACT_RETENTION.png`及对应收据。）

## 4. 同条件模型、重复坐标控制与评价

初始清单登记301个完整预算配置：258个成对Elastic-net排序、43个普通L2 Logistic，覆盖RAW、处理后单独、RAW+处理后以及S/M5S/M5对照。这个数字是初始登记规模，不能替代最终成功/失败/复用/新增fit计数。成对模型C为0.003、0.01、0.03、0.1、0.3、1，L1比例0.25；训练正负差向量镜像为3822实现行，仍只来自112条相关记录。普通Logistic C=1；各预算按原冻结约定缩放C。近常数列判断、标准化和所有允许训练状态仅用当前训练成员。成对解数值资格要求KKT最大残差≤1e−4；警告和不合格结果完整保留。（来源：`PROTOCOL_FREEZE.json`、`src/model_core.py`、`src/ranking_core.py`、`literature/METHODS_AND_LIMITS_CN.md`。）

另在查看降噪模型成绩前登记14项RAW+RAW控制，当前别名激活收据确认原11项矩阵登记未变、RAW_DUP仍是RAW同值同SHA。复制坐标不增加信息，但对于给定总系数，最小L1惩罚不变、L2惩罚减半；因此RAW+处理后优于RAW不能单凭这一次差值归因“去掉了噪声”。必须同时比较RAW、处理后、RAW+RAW及RAW+处理后，M5S时只有信号块复制，M5只拼一次。14项是额外登记计算，实际执行状态仍以trial账本为准。（来源：`protocol/DUPLICATION_CONTROL_FREEZE.json`、`audit/MATRIX_ALIAS_RECEIPT.json`、`literature/DUPLICATION_CONTROL_RATIONALE_CN.md`。）

主指标固定为全部251条记录的pooled AP，常数AP=160/251≈0.6374501992。辅助记录AUC、日期等权记录AP、日期决策AP、前26名负记录权重；前26名边界同分按比例分配。日期等权给每条记录权重1/当天记录数；日期决策先将同日评分取算术平均再评价56个日期，二者不能互换或取代主指标。成对Logistic输出decision score，不伪称维修概率。AP是排序指标，不能称准确率，也不能独自推导固定工作点误报下降。（来源：`src/common.py`、`controls/predictions/CONSTANT_TRAINING_PREVALENCE.csv`、`PROTOCOL_FREEZE.json`。）

沿用9个有效且唯一的日期训练成员作预算敏感性，不补抽单类成员、不把100%别名当新增重复。它们共享2015评价，不是9次独立确认。每份预测保存后按17位精度round-trip回读，检查固定键、标签、251人口、160正例及有限评分，重算指标要求rtol=0、atol=1e−12；另对保存模型回载预测与重新拟合分别记账。（来源：`inputs/original_draws.json`、`src/run_models.py`、`src/common.py`及每个trial审计收据。）

## 5. 隔离成立的范围与仍不足的独立性

训练/评价的pass、日期、全部候选事件、目标事件、三通道数值波形、GPS数值身份、采集组交集均为空。全部候选事件每侧各78个，目标事件训练16个、评价5个；不能仅检查冻结标签保留的第一条事件。完整关联图将日期、pass、所有候选事件、波形/GPS数值身份和采集组共同连边，训练形成4个组件（1个含正例，最大102条），评价形成2个组件（1个含正例，最大229条；另一22条全负）。（来源：`audit/SPLIT_GATE.json`、`tables/DEPENDENCY_COMPONENTS.csv`、`audit/DEPENDENCY_GRAPH_INDEPENDENT_RECEIPT.json`。）

这证明所登记连接键没有跨侧重合，**不证明图组件是真正统计独立样本**。评价仅一个含正例的保守依赖组件；不能以251条记录或九成员重复构造伪独立显著性/置信区间。2015被反复选择使用的事实，也不会因来源交集为空而消失。

## 6. 本库跨区域实际检查：有信号诊断，没有同任务AP

本轮检查31个既有资格锚点和53个已知来源SHA未变；49,234文件、187,196,255,418字节的库清单名字/大小无变化，不宣称重算187 GB内容SHA，也不宣称整个电脑绝不存在新资料。48个车辆×区域×年份资格项保留来源与缺件：Region5 2016日志覆盖未闭合，不能判为全负；Region2 frog更换不改名捣固；Region8缺权威资产映射；LRV4313与4306通道安装/轴向需要补同义映射。（来源：`generalization/LOCAL_DATA_QUALIFICATION.csv`、`generalization/local_diagnostic/INPUT_ANCHOR_DELTA.csv`、`generalization/local_diagnostic/V7_SOURCE_DELTA.csv`、`generalization/GENERALIZATION_REPORT_CN.md`。）

另在无标签协议下实际读取LRV4306 Region2/5/8共12条2016记录、36个MAT波形、205,589,712字节；均三通道完整、有限、等长，读前后SHA不变。每条固定4个4096样本块描述频谱，不计算AP。Region8一条平均RMS为0.00092942344，其余该区所读约0.0357–0.0544；这说明异质性，不能判故障、健康或速度因果。普通MAT解析失败后改用h5py，失败现场保留、记录未替换。（来源：`generalization/local_diagnostic/DIAGNOSTIC_PROTOCOL_FREEZE.json`、`generalization/local_diagnostic/FROZEN_SELECTED_SOURCES.csv`、`generalization/local_diagnostic/WAVEFORM_READ_RECEIPTS.json`、`generalization/local_diagnostic/CHANNEL_QUALITY.csv`、`failed_attempt_01/`。）

Region5同任务状态仍为`confirmation_inputs_missing`，没有确认预测或确认拟合。最小恢复条件是未参与开发批次的真实日期、目标安排的完整覆盖及边界、执行/取消状态、同义通道与M字段、资产/区域映射、完整事件与来源隔离清单、足够含正例的独立依赖来源。具体申请材料已交付，不能靠把2016空日志标阴性来恢复。（来源：`generalization/MINIMUM_EXTERNAL_MATERIALS.csv`、`generalization/DATA_REQUEST_CN.md`。）

## 7. Rail-VIVID：已完成的公开单独任务及负结果

本轮从[Scientific Data 2026原论文](https://www.nature.com/articles/s41597-026-07555-y)、[出版社Table 2](https://www.nature.com/articles/s41597-026-07555-y/tables/2)及[官方仓库](https://huggingface.co/datasets/saluslab/Rail-VIVID)取得三次运行和九条资产坐标。固定提交为`5fbbc49ca795296c7fb3fd6ee55a3cae2bb01410`，三个CSV共225,147,081字节，匹配官方LFS SHA，许可CC-BY 4.0。坐标对应7接头、1分歧、1汇合，并非全部危险故障；幅值g/m/s²说明冲突未消除。（来源：`generalization/public_metadata/`、`generalization/railvivid_separate_task/SOURCE_RECEIPTS.json`。）

独立于Region5另冻“已列资产/异常邻域识别”任务：4000样本无重叠窗；中心距资产≤15.24m为正、≥30.48m为未匹配对照，中间带排除；北段训练、南段评价并留空间保护带。285候选窗在揭示成绩前按规则纳入88、排除197：训练45窗12正/33负，评价43窗12正/31负；训练资产1–6，评价7–9，完整候选资产、run、数值窗口无跨侧重合。完整原run仍经过同线，两评价run只有3个正资产，其中一run与训练同日；不是独立新线路确认。（来源：`generalization/railvivid_separate_task/PROTOCOL_FREEZE.json`、`generalization/railvivid_separate_task/WINDOW_MANIFEST.csv`、`generalization/railvivid_separate_task/PRE_MODEL_GATE.json`、`generalization/GENERALIZATION_REPORT_CN.md`。）

六垂向通道生成固定123维，GPS/日期/速度/文件名不作输入。原始与固定轻db4小波使用同窗、同模型，结果如下。它们是本轮新训练所得，**不是Region5模型直接迁移或Region5外部AP**。（来源：`generalization/railvivid_separate_task/RESULTS.csv`及`predictions/`。）

|模型|原始AP|轻小波AP|原始AUC|轻小波AUC|
|---|---:|---:|---:|---:|
|Logistic C=1|0.261290475|0.350067890|0.379032258|0.489247312|
|RBF-SVC C=1，gamma=scale|0.279069767|0.279069767|0.500000000|0.500000000|
|Extra Trees：200棵/深5/叶最少3|0.508927377|0.558927377|0.725806452|0.739247312|

常数AP=12/43=0.279069767。SVC两分支43个分数全相同：最大训练核相似度仅1.57e−23/6.10e−22，训练标准化后的评价最大绝对z约170；保留核外推失败，未事后调gamma。Logistic原始低于常数，轻小波AUC仍低于0.5。Extra Trees各run的原始AP为0.873412698/0.611111111，轻小波0.873412698/0.711111111，不能用这些较高逐run值替代合并AP；跨run评分可比性是失败线索。轻小波对该任务有有限配对改善，不证明普遍去噪、真实缺陷识别或Region5泛化。（来源：`generalization/railvivid_separate_task/PER_RUN_RESULTS.csv`、`generalization/railvivid_separate_task/independent_reproduction/NUMERICAL_SUPPORT_DIAGNOSTICS.json`、`generalization/railvivid_separate_task/FAILURE_CASES.csv`、`audit/PUBLIC_TASK_AUDIT_RECEIPT.json`。）

六格保存预测均回读核验，另冻结相同配置重新拟合六格并与原CSV逐位一致；再由另一执行员重载六模型验证。共12分类器+8Scaler=20次fit，调参0，工程重现不增加独立科学证据。公开225 MB源CSV不放交付ZIP，可由固定官方版本恢复；小型特征、模型、预测、协议及收据保留。（来源：`generalization/GENERALIZATION_RECEIPT.json`、`generalization/railvivid_separate_task/independent_reproduction/`、`audit/PUBLIC_MODEL_RELOAD_RECEIPT.json`、`generalization/REPRODUCE.md`。）

## 8. 文献对应与软件精确身份

本轮截至2026-10-15定向核查原研究，读取范围和许可分开记录；没有把摘要访问当全文，也没有把未找到作者代码写成代码不存在。

|原研究|可借鉴的核心观点|本项目边界|
|---|---|---|
|Ghiasi等，EAAI 139，2025，[跨线路无监督域适应](https://doi.org/10.1016/j.engappai.2024.109516)|IRIS320四线路实测；源有标签、目标无标签的域对齐。|目标是几何缺陷；不为安排日标签提供真值。此次读摘要/摘录，全文403；作者实现许可未核实。|
|Baasch等，MSSP 241，2025，[车载振动稀疏编码](https://doi.org/10.1016/j.ymssp.2025.113542)，[机构全文](https://elib.dlr.de/219065/1/1-s2.0-S0888327025012439-main.pdf)|STFT非负稀疏字典用于实车振动/声学压缩与重构。|压缩/重构结果不等于分类AP；本轮简单滤波/PCA不称其精确复现。全文CC-BY 4.0，代码许可未核实。|
|Huo等，MSSP 247，2026，[ASNMF车辆—轨道解耦](https://doi.org/10.1016/j.ymssp.2026.113907)|Hankel嵌入、Gini稀疏与MMD对齐，仿真及城轨实测。|仅读摘要/引言，完整配置及代码未核实；当前PCA没有物理源身份。|
|Naseri、Rizos，TRR，2026，[WPA→VMD→Hilbert](https://doi.org/10.1177/03611981261438030)|多阶段离线信号处理；仿真加现场，现场缺独立刚度/几何真值。|相近轻轨资料并非新独立批次；论文Region5命名与本任务不同。不能照搬物理Hz界限。全文CC-BY-NC 4.0，代码许可未核实。|

成对Logistic可追溯到[Burges等，ICML 2005](https://www.microsoft.com/en-us/research/wp-content/uploads/2005/08/icml_ranking.pdf)的成对概率偏好损失，本项目是线性Elastic-net改造；[Rudin，JMLR 2009](https://www.jmlr.org/papers/v10/rudin09b.html)说明全列表成对错误与顶部目标的区别，本轮没有实现其P-Norm Push。小波、Welch、STFT和滤波属于经典信号处理，不包装为2026新算法。文献的读取收据、真实链接及方法映射见`literature/LITERATURE_AND_DENOISING_CN.md`、`literature/SOURCES.csv`、`literature/PUBLISHER_CROSSREF_METADATA.json`、`literature/METHODS_AND_LIMITS_CN.md`。

环境需按**精确文件身份**复现：PyWavelets实际导入`__version__=1.8.0`，同一复制包的distribution metadata写1.9.0。67文件、7,985,470字节与首次冻结SHA全部一致，本轮实际始终使用这一包；不能仅凭1.9.0字符串另装另一份依赖。旧封存公开分支文档中单写1.9.0应解读为发行元数据标记，不能据此声称运行时已经换版。主环境与精确依赖保留，封存目录不追改。（来源：`environment.json`、`audit/DEPENDENCY_IDENTITY.json`、`audit/DEPENDENCY_IDENTITY_INDEPENDENT_RECEIPT.json`、`audit/DEPENDENCY_FILE_IDENTITY_INDEPENDENT.csv`。）

本文可支持的论文方向是“维修安排弱标签下的振动表示、采集过程诊断与评价边界”。本轮任何AP增益只能先记为开发性观察；来源闭合、同条件消融和数值重现能增强可信度，不能替代未参与选择的新事件/批次确认。最终结论必须同时呈现失败、日期/方向受损、训练成员反复及物理解释仍缺的证据。
