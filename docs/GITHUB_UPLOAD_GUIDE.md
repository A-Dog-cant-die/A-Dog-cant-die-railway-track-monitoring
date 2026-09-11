# GitHub 仓库建立与上传说明

## 推荐仓库

- GitHub 账号：`A-Dog-cant-die`
- 推荐仓库名：`railway-track-monitoring`
- 推荐可见性：**Private**
- 推荐描述：`Railway track condition monitoring with cochlear features and noise-aware calibration`

当前 GitHub 连接已经确认账号身份，但可用接口不能直接创建新仓库。因此需要在 GitHub 网页点击 **New repository** 创建空的私有仓库，再执行下面的本地命令。

## 本地仓库状态

本目录已准备：

- 根目录 `README.md`；
- `docs/` 下的归档、GitHub 上传和网页对话清单；
- `.gitignore`，默认排除原始数据、派生特征、模型、实验输出、论文资料和凭据脚本；
- 根目录 AutoDL 脚本已改为读取 `RAILWAY_AUTODL_PASSWORD`，不再保存明文密码。

## 建仓后的推送命令

在 GitHub 网页创建空仓库后，在 `D:\RAILWAY` 执行：

```powershell
git remote add origin https://github.com/A-Dog-cant-die/railway-track-monitoring.git
git branch -M main
git add README.md .gitignore docs
git add point_study_gpu\README.md point_study_gpu\*.py point_study_gpu\*.sh
git add workspace\region5\src workspace\region5\WORKSPACE_INVENTORY.md
git add workspace\region5\experiments\EXPERIMENT_LOG.md workspace\region5\experiments\RESULTS_CONSOLIDATED.md workspace\region5\experiments\RIGOR_REVIEW.md workspace\region5\experiments\WORK_LOG.md
git add workspace\region2\src workspace\region2\README.md workspace\region2\requirements.txt workspace\region2\Dockerfile workspace\region2\configs
git add workspace\region2\experiments\*.md
git add workspace\region8\src
git status --short
git commit -m "Organize railway track monitoring research workspace"
git push -u origin main
```

如果 `git status --short` 出现 `.mat`、`.parquet`、`.npz`、`.h5`、`.pdf`、`.docx`、`.pth`、`railwaydata` 或 `data_processed`，先不要提交，检查 `.gitignore` 和暂存区。

## 不应上传到 GitHub 的项目

- `railwaydata/` 全目录；其中包含原始数据、论文 PDF 和个人材料。
- `workspace/*/data_processed/`、`data_raw/`、`experiments/results/`、`experiments/logs/`、模型和图像产物。
- 根目录 `autodl_*.py` 旧运行器；它们是本地/远程执行脚本，不是公共 API。
- 任何 `.env`、密钥、服务器密码、远程连接令牌。

## 公开前检查

```powershell
git diff --cached --stat
git grep -n -I -E 'PASSWORD|TOKEN|API_KEY|BEGIN (RSA|OPENSSH|PRIVATE)|tNS/' -- ':!docs/*'
git ls-files | Select-String -Pattern '\.(mat|parquet|npz|h5|pth|pdf|docx?)$'
```

没有输出才可以继续推送。若远程服务器凭据曾经提交过历史仓库，必须先撤销/更换凭据，再考虑清理 Git 历史。
