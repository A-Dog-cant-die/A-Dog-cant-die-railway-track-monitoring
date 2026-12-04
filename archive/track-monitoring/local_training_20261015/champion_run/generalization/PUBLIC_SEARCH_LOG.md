# 2026-10-15 有限公开资料补查

检索词：`railway track vibration dataset defect healthy acceleration open data 2025 2026`；`railway track vibration data defects real measurements dataset zenodo 2025`；针对新增候选再检索 `site.mdpi.com/2227-7390/13/17/2815 corrugation labels data 2025`。

来源优先级：原作者/机构 Zenodo 数据记录、官方 API、源 README、出版社论文。不采信 Kaggle/博客中的无来源合成故障标签，不把图像、桥梁或列车出现识别接为 Region5 AP。

## 实际新增读取

- [CITEF Corrugation Database](https://zenodo.org/records/16569018)：官方 API 6,560 字节；README.pdf 112,999 字节，通过官方 MD5 `49cce2731fa3405336d16806e555412f`。本地 SHA 和链接在 `public_metadata/DOWNLOAD_RECEIPTS.json`。许可 CC-BY-4.0 来自 API。阅读全文 README 2 页；未下载四个共约607MB的 MAT。
- 对应原论文 DOI [10.3390/math13172815](https://doi.org/10.3390/math13172815)，标题 *A Mathematical Methodology for the Detection of Rail Corrugation Based on Acoustic Analysis: Toward Autonomous Operation*。出版社[版本记录](https://www.mdpi.com/2227-7390/13/17/2815/notes)可读，确认2025年发表与DOI；正文/HTML工具访问429，PDF本机请求403，保留响应和 `CORRUGATION_PAPER_RECEIPT.json`。不声称读到全文标签表，不从检索摘要编造物理故障区间。收到拒绝后没有尝试绕过访问控制。
- [Real-World Dataset Collection for Drive-by and Direct Monitoring of Railway Bridges](https://zenodo.org/records/19046962)：官方 API 9,960 字节。许可 CC-BY-NC-SA-4.0。任务为桥梁监测，未下载12.7GB原始包。API只说明五桥/三车型/同步振动，不建立本研究的捣固或轨道缺陷标签。

## 复用来源

Rail-VIVID、OnboardEU、DLR draisine、Railway Presence、Experimental Rail Sections、AIRCAT 的既有资料审计见 v11；本轮仅重新检索到其官方记录，未重新下载旧信号或重训已完成分支。Rail-VIVID 的已有43窗分数已参与开发，不能改称本轮独立确认。

结论限于本轮有边界检索：新增两个真实来源线索，未获得同任务确认所需的完整维修日志与可隔离评价人口。CITEF 是值得申请标注的单独任务候选，当前README中没有明确的波磨/健康逐区段真值字段。元数据可下载不是标签资格通过。
