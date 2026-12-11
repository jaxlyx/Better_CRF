# Wenlab 组织镜像同步

主仓库为 [jaxlyx/Better_CRF](https://github.com/jaxlyx/Better_CRF)，组织镜像为
[Wenlab/Better_CRF](https://github.com/Wenlab/Better_CRF)。两者是独立仓库，个人
主库的所有权和原有地址保持不变。

## 同步规则

- 单向同步：个人主库 → Wenlab 镜像。
- 同步全部 Git 分支、标签和它们可达的提交历史，包括 `v2.1.1`、`v2.2.0`。
- 镜像会按主库更新、覆盖和删除对应的分支/标签。因此开发与发布在个人主库
  进行；组织镜像用于查看、克隆和备份，不独立修改其分支或标签。
- Issues、PR、Stars、权限，以及 GitHub Release 的文字和附件属于 GitHub
  元数据，不通过 Git 镜像同步。两处的提交 SHA 与标签对象 SHA 应相同。
- 同步范围仅为 `refs/heads/*` 和 `refs/tags/*`，不会推送工作目录里的本地文件、
  `outputs/` 或远程跟踪引用。

## 自动同步

自动同步已配置专用 Deploy key 与 Actions secret，并通过主库 Actions variable
`WENLAB_MIRROR_ENABLED=true` 启用。将该变量设为 `false` 可暂停自动同步；
变量不存在或不为 `true` 时，工作流跳过任务。手动补同步始终可以单独使用。

工作流为 [.github/workflows/mirror-wenlab.yml](../.github/workflows/mirror-wenlab.yml)。
启用后，个人主库的 push、分支/标签创建或删除会触发同步；也可以在主库的
**Actions → Mirror to Wenlab → Run workflow** 手动触发。

工作流只在 `jaxlyx/Better_CRF` 执行同步任务。它被复制到组织镜像后会跳过任务，
避免镜像反向同步或反复触发。同步任务串行运行，并使用原子推送，使同一批
分支与标签的更新一起成功或一起失败。

日常继续向个人仓库推送即可，例如：

```powershell
git push origin main
git push --atomic origin main refs/tags/v2.2.1
```

第二条用于已经创建好相应提交和标签的新版本发布；同步不会创建或移动软件
版本标签。Actions 完成后，组织镜像会跟上主库。

## 同步凭据

组织镜像使用一个专用的、可写入该仓库的 SSH Deploy key；对应私钥加密保存
在个人主库的 Actions secret `WENLAB_MIRROR_SSH_KEY` 中。工作流内的
`GITHUB_TOKEN` 仅用于读取 GitHub 主机公钥，跨仓库推送使用专用 Deploy key。
代码和文档不包含私钥。

轮换时，先给镜像添加新的可写 Deploy key，并更新主库同名 secret；验证一次
同步成功后，再删除旧 Deploy key。移除 secret 或撤销 Deploy key 会停止自动同步。

## 本地远程与手动补同步

本地 `origin` 继续指向个人仓库，另设 `wenlab` 指向组织镜像：

```powershell
git remote -v
# origin  git@github.com:jaxlyx/Better_CRF.git
# wenlab  git@github.com:Wenlab/Better_CRF.git
```

需要手工同步时，从仓库根目录运行：

```powershell
.\scripts\sync_wenlab.ps1 -DryRun
.\scripts\sync_wenlab.ps1
```

如果当前网络对 SSH 22 端口限流或重置，可在上述命令中加入 `-UseSsh443`，
通过 GitHub 官方的 `ssh.github.com:443` 连接，继续使用原有 SSH 身份。

如果使用本机 HTTP 代理，可以选择 HTTPS 传输，例如：

```powershell
.\scripts\sync_wenlab.ps1 -DryRun -HttpsProxy http://127.0.0.1:7890
.\scripts\sync_wenlab.ps1 -HttpsProxy http://127.0.0.1:7890
```

代理参数只作用于脚本调用的 Git 命令，认证仍使用现有 Git 凭据管理器。

脚本用本地 Git 对象建立专用 bare 缓存 `outputs/mirrors/Better_CRF.git`，再以
远程个人主库为准获取/清理引用，按相同规则同步分支和标签。它使用当前
用户的 Git/SSH 权限；`-DryRun` 会读取、更新本地缓存并展示将要进行的推送，
不写入远程镜像。原始开发工作区的未提交改动不会进入同步。

## 验证

```powershell
git ls-remote --heads --tags origin
git ls-remote --heads --tags wenlab
```

比较同名分支和标签的 SHA；运行记录见个人主库的 Actions 页面。镜像所需的
仓库创建、组织写入权限和 Actions 凭据，独立于本地 `origin` 的配置。
