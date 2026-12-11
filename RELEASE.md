# 版本管理与发布

本仓库的软件发行号采用三段形式：`2.2.0`，Git 标签为 `v2.2.0`。
修复问题使用 `2.2.1`；新增兼容功能使用 `2.3.0`；不兼容的公共接口修改使用
`3.0.0`。已发布标签保持不变，后续修改发布新版本，不移动旧标签或强制推送。
版本规则参见 [Semantic Versioning](https://semver.org/)。

软件版本与拟合模型来源分别记录。软件 2.2.0 仍使用 CRF 2.1 的训练先验；
`config.json` 的 `version`、协议标记与历史实验中的 2.1 不应全局替换。

## 日常开发

`main` 保存可运行代码，功能开发使用短期分支。工作区干净时执行：

```powershell
git switch main
git pull --ff-only origin main
git switch -c feature/your-change
# 修改并验证代码，再提交具体文件
git add src tests
git commit -m "Describe the behavior change"
git push -u origin feature/your-change
```

通过 Pull Request 合入 `main`，或者在本地检查后正常合并。不要将 `outputs/`、
原始记录、个人标注和本机临时文件加入 Git。标注与数据转换 notebook 清除本机
输出后提交；核心检验 notebook 的指定结果用于科学证据，不应统一清空。

## 发布新版本

下面以本次发布后的补丁版本 **2.2.1** 为例。在仓库根目录使用 Python 3.11+
和安装了本项目依赖的环境执行：

```powershell
git switch main
git pull --ff-only origin main
python scripts/release_version.py 2.2.1
```

该脚本同步 `pyproject.toml`、`better_crf.__version__`、模型清单的软件发行号、
README、NOTICE 和接口文档，并重算清单签名、核验拟合资源 SHA256。
它保留训练模型版本及数值先验。随后在 `CHANGELOG.md` 添加日期、行为变化、
修复及验证范围，再运行：

```powershell
python scripts/release_version.py --check
python -m unittest discover -s tests -p "test_*.py" -v
node tests/test_confidence_filter.js
python -m pip install build
python -m build
git diff --check
git status --short
git diff --stat
```

CUDA 测试仅在可用的 GPU 环境执行；CPU 环境会跳过该项。Windows 受限执行环境
若限制临时目录 ACL，应使用可写目录的测试适配器，不修改产品测试来掩盖失败。
构建后检查 wheel 包含 `_model` 的所有分块、编辑器 JS 与知识 JSON，并从构建包
加载一次 `Model()`，验证版本和资源完整性。

检查要提交的文件后，创建提交和带说明的标签，再原子推送两个引用：

```powershell
git add .gitattributes MANIFEST.in pyproject.toml src README.md NOTICE.md info demo tests scripts CHANGELOG.md RELEASE.md
git diff --cached --stat
git commit -m "Release Better CRF 2.2.1"
git tag -a v2.2.1 -m "Better CRF 2.2.1"
git push --atomic origin main refs/tags/v2.2.1
git ls-remote --heads --tags origin
```

[`--atomic`](https://git-scm.com/docs/git-push) 要求分支与标签一起成功或一起失败。
只推送当前版本的标签，避免把其他本地标签一起发布。若远程新增了提交，先
`git fetch origin` 并检查、合并新增内容，再验证、标记最终提交；不要强制覆盖。
推送成功后可在 GitHub Releases 选择该标签，并使用本版本 changelog 作为说明。

## 固定版本与复现

```powershell
python -m pip install "git+https://github.com/jaxlyx/Better_CRF.git@v2.2.0"
python -c "import better_crf; print(better_crf.__version__)"
```

需要查看旧源码时，先确保工作区干净，再执行 `git switch --detach v2.1.1`；
返回开发分支用 `git switch main`。不要在 detached HEAD 上直接进行日常开发。

研究记录还应保存输入文件哈希、拟合资源签名、预处理参数、完整配置与软件标签。
包版本或预处理变化可能使旧标注会话的签名校验失败。保留原会话文件，用对应
旧版本读取；新策略使用新输出目录，不手工改签名绕过校验。支持度阈值不是
识别正确率，执行提速也不代表独立准确率提高。

## 组织镜像

向个人主库推送发布提交与标签后，由 GitHub Actions 单向同步到
`Wenlab/Better_CRF`。也可用脚本手动补同步。版本仍在主库创建，镜像沿用相同
提交与标签，不重复发版。
详见[镜像同步说明](info/MIRROR_SYNC.md)。
