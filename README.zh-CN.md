<div align="center">

# rag-paper

**把本地 PDF 和 Zotero 藏书变成 Codex、Claude Code 可以检索和维护的论文库。**

[English](README.md) · [快速开始](#快速开始) · [从旧版升级](#从旧版升级) · [接入-agent](#接入-agent) · [命令速查](#命令速查)

<p>
  <a href="pyproject.toml"><kbd>v0.3.1</kbd></a> &nbsp;
  <a href="LICENSE"><kbd>MIT License</kbd></a> &nbsp;
  <a href="pyproject.toml"><kbd>Python 3.10+</kbd></a> &nbsp;
  <kbd>SQLite + Chroma</kbd> &nbsp; <kbd>MCP</kbd>
</p>

[部署与安全](#部署与安全) · [Bearer Token](#bearer-token-客户端配置) · [HTTPS](#https-证书) · [配置参数](#配置参数)

</div>

![正在导入 Attention Is All You Need，已完成 12 个文本块中的 7 个](assets/import.png)

把 PDF 放进目录，运行 `rag-paper index`。之后可以直接在终端搜索，也可以让 Agent 带着页码和原文回答问题。

> 对照《Attention Is All You Need》和 ResNet 论文，解释两种架构如何使用残差连接，标出原文页码，并给两篇论文加上“深度学习/残差连接”标签。

- **找论文**　向量检索匹配语义，BM25 保留模型名、缩写和专有名词的信号。可用 Qwen3 对候选片段重排。
- **读原文**　按页、章节或关键词定位证据，读取相邻片段，按预算比较多篇论文，或直接获取原始 PDF。
- **维护文库**　按内容哈希识别副本。Agent 可补齐元数据、整理标签、追踪引用。已有书目信息的改写进入本地审核。

## 快速开始

已有索引？请先看[旧版升级步骤](#从旧版升级)。首次安装需要 Git、Python 3.10+ 和运行中的 Ollama。

### 1. 安装

```bash
git clone https://github.com/i1ight/ragPaper.git
cd ragPaper
python -m venv .venv
```

| 终端 | 激活虚拟环境 |
| --- | --- |
| Linux / macOS | `source .venv/bin/activate` |
| Windows PowerShell | `.\.venv\Scripts\Activate.ps1` |

```bash
python -m pip install -e .
ollama pull qwen3-embedding:4b
ollama pull dengcao/Qwen3-Reranker-4B:Q5_K_M
rag-paper init-config
```

**新安装推荐使用 YAML。** `rag-paper init-config` 默认生成 `config.yaml`。本指南统一以 [config.example.yaml](config.example.yaml) 为配置模板，方便在一处查阅全部参数和默认值。已有 `config.json` 的用户可继续使用原文件，无需重新初始化。

### 2. 选择论文目录

新建 `papers/` 并放入 PDF，或在 `config.yaml` 里指定已有目录。按需修改以下示例中的路径。

```yaml
data_dir: ./rag_paper_data
papers:
  - root_path: [./papers]
    tags: [Local]
  - root_path: ['F:/Zotero/Database/storage']
    tags: [Zotero]
    skip_marker_file: .noindex
metadata_enrichment:
  enabled: false
mcp:
  allow_edits: true
  allow_pdf: true
```

**从 JSON 迁移（可选）**　原配置仍可用。升级安装后，运行 `rag-paper init-config --from-json ./config.json --path ./config.yaml` 将生效配置写入新文件，已有文件不会被覆盖。CLI 自动识别当前目录的 `config.yaml`、`config.yml` 或 `config.json`。若同时存在多份，请为每条命令指定 `--config ./config.yaml`，或核对后将旧文件移到安全的备份目录。

**隐私设置**　生成的默认配置会向 CrossRef、OpenAlex 查询 DOI 或标题。上面的配置关闭了外部补全。批量扫描会跳过包含 `.noindex` 的目录及其子目录。给目录补加标记不会清除之前的索引。显式指定 `--file` 可绕过标记，请留意警告。

### 3. 导入并搜索

```bash
rag-paper index
rag-paper list-indexed-papers --compact
rag-paper search "Transformer 如何计算缩放点积注意力？" --top-k 5
rag-paper search "How do residual connections help train deep networks?" --top-k 5
```

![ResNet、BERT、Attention Is All You Need 和 ViT 的索引列表，共 73 个文本块](assets/library-classics.png)

截图中的四篇论文均可从 arXiv 下载。[ResNet](https://arxiv.org/abs/1512.03385) · [Attention Is All You Need](https://arxiv.org/abs/1706.03762) · [BERT](https://arxiv.org/abs/1810.04805) · [Vision Transformer](https://arxiv.org/abs/2010.11929)

导入时，**PDFs** 显示本批已处理文件数，**Chunks** 显示当前 PDF 已完成的向量数。未变化的文件不进入进度条。失败、空文档也计入已处理数，成功数以最终摘要为准。用 `--yes` 跳过确认，`--no-progress` 隐藏进度条。进度输出到标准错误，非交互环境自动关闭。

## 从旧版升级

适用于使用 `paper_metadata.json`、Chroma 和 `index_manifest.json` 的旧库。**迁移会复用正文向量**，无需先执行全库 `index --force`。摘要内容发生变化时可能单独计算摘要向量。

### 1. 停止写入，备份旧库

先停止 MCP 服务、后台索引和其他写入进程。在原项目目录激活原虚拟环境，执行对应平台的备份命令。示例使用默认路径，若自定义了配置、数据库或元数据路径，请一并备份实际位置。保留原始 PDF 及目录结构。

<details>
<summary>Windows PowerShell</summary>

```powershell
$backup = Join-Path .. ("rag-paper-backup-" + (Get-Date -Format yyyyMMdd-HHmmss))
New-Item -ItemType Directory -Path $backup
Copy-Item -Path .\config.json, .\rag_paper_data -Destination $backup -Recurse -ErrorAction Stop
git rev-parse HEAD | Set-Content (Join-Path $backup "revision.txt")
```

</details>

<details>
<summary>Linux / macOS</summary>

```bash
backup="../rag-paper-backup-$(date +%Y%m%d-%H%M%S)"
mkdir "$backup" && cp -R config.json rag_paper_data "$backup/"
git rev-parse HEAD > "$backup/revision.txt"
```

</details>

### 2. 更新程序，预览迁移

确认备份完整。以下命令适用于从 Git 克隆安装的版本。先处理 `git status` 中需要保留的本地修改。下列命令沿用旧版 `config.json`。**迁移论文库时无需转换配置格式。**切换到 YAML 后请同步更换 `--config` 路径。

```bash
git status --short
git pull --ff-only
python -m pip install --upgrade -e .
rag-paper library migrate --config ./config.json
```

在能访问原 PDF 的机器上执行，保持原来的工作目录、Chroma 集合、向量模型和路径。预览会比对 PDF 的 SHA-256 与清单。先核对 `eligible` 和 `skipped`；若意外显示 0 份可迁移文件，先检查路径与集合。

### 3. 应用并验证

```bash
rag-paper library migrate --apply --config ./config.json
rag-paper library audit --config ./config.json
rag-paper list-indexed-papers --compact --config ./config.json
```

| 检查结果 | 处理方法 |
| --- | --- |
| `skipped` 或列表显示 `legacy` | 检查 PDF 是否移动、内容是否改变、清单是否缺失。需要时执行 `rag-paper index --file "papers/1706.03762.pdf" --force` |
| `pending` 非空 | 检查 Ollama、磁盘与数据库，执行 `rag-paper library retry`，再运行 `library audit` |
| `inconsistent_chunks` 非零 | 检查未迁移记录和失败任务。已管理记录可用 `rag-paper index --update-metadata-only` 重新同步 |
| `conflicts` 非空 | 核对首页、作者与标识符，避免仅按 DOI 合并不同论文 |

确认结果后重启 MCP 服务，刷新客户端工具列表。SQLite 文件位于 Chroma 目录下的 `<collection>.library.sqlite3`。后续备份应包含整个数据目录。若需回滚，先停止服务并保留迁移后的目录，再用备份中的 Git 版本、配置与数据副本一起恢复。

## 接入 Agent

默认运行 Streamable HTTP 服务。

```bash
rag-paper serve
```

在支持 MCP 的客户端中添加以下配置。若通过 MCPHub 转发，请使用网关实际提供的地址。

```json
{
  "mcpServers": {
    "rag-paper": {"url": "http://127.0.0.1:8765/mcp"}
  }
}
```

也可让客户端启动 `rag-paper serve --transport stdio --config /absolute/path/config.yaml`。工作目录不固定时，配置内的论文和数据路径也应使用绝对路径。用 `service_info` 确认文库，并查看 `permissions` 中的实际权限。

**默认允许编辑和下载原件。** 只向可信客户端开放。设 `mcp.allow_edits=false` 禁用写入，设 `mcp.allow_pdf=false` 关闭原件工具与资源。后者仍允许检索和阅读文本。

### 部署与安全

**默认仅监听本机，未启用令牌或 HTTPS。** 两者均为可选功能，程序允许只配置其中一项。Bearer Token 验证请求方是否持有共享令牌，HTTPS 加密流量并让客户端验证服务端身份。IP 规则决定来源能否接入、下载和编辑。三者分别生效。

| Agent 在哪里运行 | 推荐连接 | Bearer Token | HTTPS |
| --- | --- | --- | --- |
| 由客户端直接启动 rag-paper | `stdio` | 不适用 | 不适用 |
| 同一可信主机，或可通过回环连接的 WSL2 镜像模式 | `127.0.0.1` + `loopback` | 可选，多用户环境建议启用 | 纯回环可省略 |
| WSL2 默认 NAT、其他虚拟机或局域网设备 | 实际服务 IP + `allowlist` | 建议启用 | 跨网络直连时使用，避免明文传输令牌和论文 |
| 不可信网络 | 优先使用 VPN 或认证隧道，避免直接暴露端口 | 建议启用 | 保护全部链路，尤其是隧道外的部分 |

只要启用了令牌，每个 HTTP 或 SSE 请求都必须带 `Authorization: Bearer <令牌>`。任何拿到令牌的人都能在获准的来源上使用它。HTTPS 不会自动要求客户端提供证书。参阅 [Bearer Token 传输安全](https://www.rfc-editor.org/rfc/rfc6750#section-5)。

#### Windows 服务端与 WSL2 或虚拟机

1. **WSL2 镜像模式**　先试 `http://127.0.0.1:8765/mcp`，可达时保留默认监听。镜像模式下请用 IPv4 回环。Windows 和 WSL 的环境变量与证书信任分别配置。
2. **WSL2 默认 NAT**　在 WSL 运行下列命令。前两行给出 Windows 宿主机在虚拟网络上的地址，最后一行输出里的 `src` 是 WSL 预计使用的源地址。

```bash
WIN_HOST=$(ip route show default | awk 'NR==1 {print $3}')
echo "$WIN_HOST"
ip route get "$WIN_HOST"
```

3. 假设宿主机是 `172.28.96.1`，WSL 来源是 `172.28.101.24`，Windows 服务端可用以下只读配置。先按后文准备令牌和证书，客户端填写 `https://172.28.96.1:8765/mcp`。

```yaml
mcp:
  host: 172.28.96.1
  port: 8765
  transport: streamable-http
  access_mode: allowlist
  allowed_ips:
    - ip: 172.28.101.24
  bearer_token_env: RAG_PAPER_MCP_TOKEN
  tls_certfile: 'C:/rag-paper-tls/server.pem'
  tls_keyfile: 'C:/rag-paper-tls/server-key.pem'
```

其他虚拟机也按这个原则配置。桥接网络通常使用宿主机局域网 IP，NAT 请使用虚拟机可达的宿主机地址。按服务端实际看到的来源配置白名单和防火墙，只向所需来源开放 TCP 8765。共享 NAT 出口的客户端可能具有相同权限。重启后地址可能变化，来源变化要更新白名单，服务 IP 变化还要更新监听地址、客户端 URL 和证书。参阅 [Microsoft WSL 网络指南](https://learn.microsoft.com/zh-cn/windows/wsl/networking)。

### 直连 HTTP 的访问控制

如果原来由 MCPHub 以 stdio 启动，请先停止旧的 rag-paper 子进程或从网关移除该条目，避免同时使用同一文库。用原工作目录和同一份配置运行 `rag-paper serve --transport streamable-http --config ./config.yaml`，把客户端地址指向直连的 `/mcp`。不再需要 MCPHub 时，另行停止网关。下面的策略只管 rag-paper 自己的 HTTP 和 SSE 入口，不会改变 MCPHub、stdio 或对外查询的权限。

把下列字段合并到已有的 `mcp` 对象中，修改后重启服务。**默认仅本机访问**，旧配置若绑定了非回环地址，需要显式选择其他模式才能启动 HTTP。

```yaml
mcp:
  transport: streamable-http
  host: 127.0.0.1
  port: 8765
  access_mode: loopback
  allowed_ips: []
```

| access_mode | 允许的客户端 | 监听地址示例 |
| --- | --- | --- |
| `loopback`（默认） | IPv4 回环或 `::1` | `127.0.0.1` 或 `::1` |
| `lan` | 回环、`10.0.0.0/8`、`172.16.0.0/12`、`192.168.0.0/16`、`fc00::/7` | 服务器的内网 IP，例如 `192.168.1.20` |
| `allowlist` | 仅 `allowed_ips` 中的单个 IP 或 CIDR 网段，回环也需显式列出 | 服务器的内网 IP 或 `0.0.0.0` |

`host` 控制监听接口，`access_mode` 控制来源。改模式不会自动放宽监听范围。`0.0.0.0` 监听所有 IPv4 接口，客户端仍须填写实际服务器 IP。LAN 模式也可能放行经路由或 VPN 到达的私网地址。只允许某个子网时请用白名单。白名单禁止空列表和 `/0`，其他模式请保持 `allowed_ips` 为空。

IPv4 和 IPv6 都执行来源检查。IPv4 映射地址（如 `::ffff:192.168.1.35`）使用对应的 IPv4 规则。IPv6 白名单可写 `- ip: "fd12:3456::/64"`。仅监听 IPv6 回环时使用 `host: "::1"` 和 `http://[::1]:8765/mcp`。监听 `::` 时，IPv4 是否可达取决于系统与监听器设置。

**常驻服务**　Streamable HTTP 默认在 1800 秒没有新请求后回收会话（`mcp.session_idle_seconds`）。每种权限组合默认最多 128 个会话（`mcp.max_sessions`）。两个值均为正整数。达到上限时新会话返回 503，已过期的会话返回 404，需要重新初始化。耗时较长的检索请相应调高超时时间。

### 按 IP 分配权限

下例中，整个子网可检索和阅读文本。只有 `.35` 可额外下载 PDF，只有 `.36` 可编辑且不能下载。其他地址无法连接。

```yaml
mcp:
  transport: streamable-http
  host: 192.168.1.20
  port: 8765
  access_mode: allowlist
  bearer_token_env: RAG_PAPER_MCP_TOKEN
  tls_certfile: /path/to/server.crt
  tls_keyfile: /path/to/server.key
  allow_pdf: true
  allow_edits: true
  allowed_ips:
    - ip: 192.168.1.0/24
    - ip: 192.168.1.35
      allow_pdf: true
      allow_edits: false
    - ip: 192.168.1.36
      allow_edits: true
```

- 新的对象规则默认禁用下载和编辑。最具体的 IP 或网段独立生效，权限不叠加，重复网段会导致启动失败。全局关闭的权限无法通过单条规则开启。
- **兼容旧配置**　单纯的字符串条目（如 `- 192.168.1.35`）继承全局权限，默认可下载并编辑。只读请使用 `- ip: 192.168.1.35`。修改后重启服务并重新连接客户端。
- 服务按 TCP 对端地址检查来源，忽略代理转发头。Host 必须匹配实际服务地址和端口，Origin 如存在须同源。反向代理或隧道会改变服务看到的对端地址，需要在入口另行限制访问。IP 白名单不能隔离同机进程。参阅 [MCP 传输安全建议](https://modelcontextprotocol.io/specification/2025-11-25/basic/transports) 和 [Uvicorn 代理配置](https://uvicorn.dev/settings/)。

### Bearer Token 客户端配置

[加载令牌](#在服务端和客户端加载令牌) · [HTTPS 证书](#https-证书) · [Codex](#codex) · [Claude Code](#claude-code) · [DeepSeek Harness Desktop](#deepseek-harness-desktop)

**只生成一次，所有获准的客户端使用同一个值。** 在可信终端按平台任选一条命令，用 [Python secrets](https://docs.python.org/3/library/secrets.html#secrets.token_urlsafe) 生成 32 字节随机令牌。输出会显示在屏幕上，请直接存入密码管理器，避免录屏、日志和聊天记录。通过密码管理器的安全分享功能分发给 WSL2 或其他虚拟机。

| 平台 | 生成新令牌（仅首次或轮换时） |
| --- | --- |
| Windows PowerShell（已激活项目虚拟环境） | `python -c "import secrets; print(secrets.token_urlsafe(32))"` |
| Linux / WSL2 | `python3 -c "import secrets; print(secrets.token_urlsafe(32))"` |
| macOS | `python3 -c "import secrets; print(secrets.token_urlsafe(32))"` |

#### 在服务端和客户端加载令牌

在每个启动服务或 Agent 的终端中，按所在平台执行以下命令。按提示粘贴**同一串令牌**，不带 `Bearer ` 前缀。输入隐藏，令牌本身不会写入命令历史。

**Windows PowerShell**

```powershell
$secret = Read-Host 'rag-paper token' -AsSecureString
$env:RAG_PAPER_MCP_TOKEN = [System.Net.NetworkCredential]::new('', $secret).Password
Remove-Variable secret
```

**Linux / WSL2 / macOS** (Bash, Zsh)

```bash
RAG_PAPER_MCP_TOKEN="$(python3 -c 'import getpass; print(getpass.getpass("rag-paper token: "))')"
export RAG_PAPER_MCP_TOKEN
```

**服务端**　在现有 `mcp` 下合并以下字段。这里填写环境变量名，明文令牌不要写进 YAML、URL 或 Git。默认值 `null` 表示不验证令牌。设置后，变量缺失、为空、含空格或非可打印 ASCII 字符都会阻止 HTTP 服务启动。

```yaml
mcp:
  bearer_token_env: RAG_PAPER_MCP_TOKEN
```

在已加载令牌的服务端终端执行 `rag-paper serve --transport streamable-http --config ./config.yaml`。启用 HTTPS 时先完成下一节。终端变量只传给当前进程及之后启动的子进程。Windows 服务、systemd、launchd、IDE 和桌面程序需通过各自的启动环境或密钥管理器注入。轮换时更新服务和所有客户端的值，重启服务并重新连接。

### HTTPS 证书

只在可信本机使用 HTTP 时，可同时省略 `tls_certfile` 和 `tls_keyfile`。直连其他机器时，建议同时配置 HTTPS 和令牌。**服务端提供证书和私钥，客户端只需信任签发机构（CA）。** 不支持只填其中一个路径。两个路径都设置后，地址改为 `https://`，端口仍使用 `mcp.port`。

1. **准备证书。** 长期部署建议向组织 CA 申请服务器证书，要求 SAN 中包含 Agent 实际访问的 IP（类型为 IP Address）。使用 PEM 证书链和匹配的 PEM 私钥，限制私钥仅服务账号可读。当前直连模式校验 Host，使用实际 IP 和端口，不能直接改用自定义域名。
2. **本地开发或测试。** 如无组织证书，可按 [mkcert 安装指南](https://github.com/FiloSottile/mkcert) 安装工具。在仓库外的私有目录运行以下命令，地址替换为实际 IP。第一个地址用于上方局域网示例，第二个用于 WSL2 NAT。只保留需要的地址。

```bash
mkcert -cert-file server.pem -key-file server-key.pem 192.168.1.20 172.28.96.1
mkcert -CAROOT
```

3. **配置服务端。** 将生成的两个文件放到服务端私有目录。把下面两项合并到已有的 `mcp` 下，保留原有监听、白名单和令牌设置。Windows 可使用上例的 `C:/rag-paper-tls/` 路径。重启服务，证书到期或访问 IP 变化时重新签发并重启。

```yaml
mcp:
  tls_certfile: /etc/rag-paper/tls/server.pem
  tls_keyfile: /etc/rag-paper/tls/server-key.pem
```

4. **让每个客户端信任 CA。** 如果客户端已经信任签发机构，可跳过此步。使用 mkcert 时，只从 `mkcert -CAROOT` 输出的目录取出 **`rootCA.pem`**，安全复制到每个运行 Agent 的环境。不要复制 `rootCA-key.pem` 或 `server-key.pem`。先通过独立可信渠道核对 CA 文件的 SHA-256。信任根证书会影响其他 HTTPS 连接，优先限定在需要的应用。

<details>
<summary>按平台或客户端配置信任</summary>

在存放 `rootCA.pem` 的客户端目录操作。按需选择一种方法。Windows 的信任设置不会自动配置 WSL2 里的 Linux 工具。

- **Windows** — [certutil](https://learn.microsoft.com/en-us/windows-server/administration/windows-commands/certutil#-addstore) · 当前用户的受信任根证书存储

  ```powershell
  certutil.exe -user -addstore Root .\rootCA.pem
  ```

- **Ubuntu / Debian / WSL2** — [update-ca-certificates](https://manpages.debian.org/bookworm/ca-certificates/update-ca-certificates.8.en.html) · 系统级信任，其他发行版请使用各自的 CA 管理工具

  ```bash
  sudo install -m 0644 rootCA.pem /usr/local/share/ca-certificates/rag-paper.crt
  sudo update-ca-certificates
  ```

- **macOS** — 在“钥匙串访问”中将证书导入“登录”钥匙串，双击证书，按 [Apple 信任设置](https://support.apple.com/guide/keychain-access/change-the-trust-settings-of-a-certificate-kyca11871/mac) 配置 SSL 信任。
- **Agent** — 部分客户端有独立的信任库。启动前可为 [Codex](https://learn.chatgpt.com/docs/auth?surface=cli) 指定 `CODEX_CA_CERTIFICATE`，为使用 Node.js 默认 TLS 的客户端指定 [NODE_EXTRA_CA_CERTS](https://nodejs.org/api/cli.html#node_extra_ca_certsfile)。值均为客户端本地 CA PEM 文件的绝对路径。各客户端对 MCP 连接的支持可能不同，请重启后实际调用 `service_info` 验证。

</details>

**检查连接。** 在已放行的客户端目录执行下列命令，Windows PowerShell 请用 `curl.exe`。替换为实际地址。此命令故意不发送令牌，启用鉴权时预期收到 `401`，说明 HTTPS 握手和 IP 检查通过。系统已信任证书时可省略 `--cacert rootCA.pem`。

```bash
curl --cacert rootCA.pem --max-time 5 -i https://192.168.1.20:8765/mcp
```

| 现象 | 优先检查 |
| --- | --- |
| 超时或拒绝连接 | 服务是否在运行、监听地址、端口、虚拟机路由与防火墙 |
| 证书校验失败 | 签发机构、证书链、有效期和 SAN 中的 IP。不要关闭验证 |
| Agent 收到 `401` | 服务端和客户端的令牌是否一致，启动进程是否继承了变量 |
| `403` / `421` | `403` 检查实际来源 IP 和 Origin，`421` 检查 Host、端口和实际监听地址 |

### 连接 MCP 客户端

以下示例使用本机 HTTP 和已启用的令牌。跨设备时请先把示例 URL 全部换成实际的 HTTPS 地址，例如 `https://172.28.96.1:8765/mcp`。未启用令牌时使用本节开头的无鉴权配置。

#### Codex

```bash
codex mcp add rag-paper --url http://127.0.0.1:8765/mcp --bearer-token-env-var RAG_PAPER_MCP_TOKEN
codex mcp get rag-paper
```

从已设置变量的终端启动 Codex，用 `/mcp` 查看连接。 [Codex MCP](https://developers.openai.com/codex/mcp/)

#### Claude Code

以下命令使用 Bash 或 Zsh。Windows PowerShell 可直接将同等配置写入项目的 `.mcp.json`，避免命令行 JSON 引号差异。

```bash
claude mcp add-json --scope project rag-paper '{"type":"http","url":"http://127.0.0.1:8765/mcp","headers":{"Authorization":"Bearer ${RAG_PAPER_MCP_TOKEN}"}}'
claude mcp get rag-paper
```

保留外层单引号，让项目的 `.mcp.json` 仅保存变量引用。启动 Claude Code 后确认项目服务并用 `/mcp` 检查。 [Claude Code MCP](https://code.claude.com/docs/en/mcp#environment-variable-expansion-in-mcpjson)

<details>
<summary>Windows 或手动配置 · .mcp.json</summary>

合并到已有的 `mcpServers` 中，保留环境变量引用。

```json
{
  "mcpServers": {
    "rag-paper": {
      "type": "http",
      "url": "http://127.0.0.1:8765/mcp",
      "headers": {"Authorization": "Bearer ${RAG_PAPER_MCP_TOKEN}"}
    }
  }
}
```

</details>

#### DeepSeek Harness Desktop

使用官方 DSH 的 Cordis 补丁。将以下内容保存为 `rag-paper.cordis.yml`，先用 Desktop 提供的 `dsh` 命令在 Web 模式验证。

```yaml
- insert:
    - id: mcp-rag-paper
      name: '@deepseek-ai/dsh-mcp-client'
      config:
        serverName: rag-paper
        transport: streamable-http
        url: http://127.0.0.1:8765/mcp
        expandTemplates: true
        headers:
          Authorization: 'Bearer ${credential:RAG_PAPER_MCP_TOKEN}'
```

```bash
dsh --version
dsh web --patch "$PWD/rag-paper.cordis.yml"
```

验证后停止 Web 实例。要让桌面端加载，合并该条目到 `$DSH_HOME/cordis.patch.yml`（影响全部配置档），保留已有条目。确保桌面进程能读取同名环境变量或本地凭据，完全退出并重启 Desktop，检查 `mcp__rag-paper__service_info`。仅在终端 export 的变量可能对图形界面不可见。 [DSH MCP](https://github.com/deepseek-ai/deepseek-harness/blob/master/packages/mcp/mcp-client/README.md) · [Cordis](https://github.com/deepseek-ai/deepseek-harness/blob/master/docs/user/guide/mcp-memory.md)

<details>
<summary>查看 28 个 MCP 工具及调用方式</summary>

| 任务 | 工具 |
| --- | --- |
| 发现论文 | `list_papers`、`get_paper`、`list_indexed_papers`、`show_indexed_paper` |
| 检索片段 | `search_papers`、`search_by_metadata`、`get_chunk`、`get_chunk_neighbors`、`export_context` |
| 阅读与比较 | `get_paper_outline`、`read_paper`、`compare_papers`、`get_paper_pdf` |
| 元数据 | `suggest_paper_metadata`、`update_paper_metadata`、`batch_update_metadata`、`get_metadata_history`、`revert_metadata_change` |
| 标签 | `list_tags`、`suggest_tags`、`merge_tags` |
| 引用 | `get_paper_citations`、`get_citation_graph` |
| 运维 | `service_info`、`get_index_status`、`audit_library`、`repair_paper_index`、`retry_library_sync` |

**身份与筛选**　`paper_id` 是原始 PDF 字节的 SHA-256，支持至少 8 位的唯一前缀。相同文件副本共享 ID，修改文件内容会生成新 ID。`list_papers` 按哈希分页，可指定 `missing`、`all_tags`、`any_tags`、`exclude_tags`、`include_children`。标签层级用 `/` 表示。

**提交修改**　先用 `get_paper` 获取版本号，调用 `update_paper_metadata` 预览差异，核对后将 `dry_run` 改为 false。下例 ID 和版本号需替换。

```json
{
  "paper_id": "bdfaa68d8984",
  "expected_revision": 1,
  "updates": {"year": 2017},
  "add_tags": ["深度学习/残差连接"],
  "remove_tags": [],
  "clear": [],
  "reason": "已核对论文首页和出版记录",
  "dry_run": true
}
```

版本过期会拒绝写入。修改已有书目信息、删除已有书目字段或写入冲突 DOI 时需在 CLI 审核。新增 DOI 的依据由调用者提供，格式检查无法验证归属。批量操作最多 100 条，逐条独立提交。`sync_pending` 表示 SQLite 已保存但索引尚未同步。

**下载原件**　可读取资源 `paper://pdf/{paper_id}` 或调用 `get_paper_pdf`。逐段解码 `data_base64`，按 `next_offset` 继续直至 null，最后核对 SHA-256。默认每段 48 KiB，最大 1 MiB。服务会验证路径、跳过标记和文件哈希。

</details>

## 配置参数

[完整 YAML 示例](config.example.yaml) · [配置模型](src/rag_paper/config.py)

运行 `rag-paper init-config` 生成默认配置。下表按顺序列出各字段的默认值，参数组名中的 `[]` 表示列表元素，`D` 代指默认的 `./rag_paper_data`。相对路径从**进程工作目录**解析，服务进程建议用绝对路径。只修改 `data_dir` 时，已有的显式存储路径不会自动迁移。合并配置时每个键只写一次，改完重启服务。

### MCP 监听、权限与会话

| 参数组 | 字段 | 默认值 | 用途 |
| --- | --- | --- | --- |
| `mcp` | `transport` | `streamable-http` | streamable-http 使用 /mcp，sse 使用 /sse，stdio 由客户端启动。--transport 可覆盖 |
| `mcp` | `host`<br>`port` | `127.0.0.1`<br>`8765` | 监听 IP 或 localhost，端口范围 1–65535 |
| `mcp` | `access_mode` | `loopback` | loopback、lan 或 allowlist，见上方地址范围 |
| `mcp` | `allowed_ips` | `[]` | 仅 allowlist 可用，必须非空，接受 IP 或 CIDR 字符串及下列对象 |
| `mcp.allowed_ips[]` | `ip` | `必填` | 单个 IP 或网络地址加前缀长度 |
| `mcp.allowed_ips[]` | `allow_pdf`<br>`allow_edits` | `false`<br>`false` | 单独允许下载、修改，仍受全局开关限制 |
| `mcp` | `allow_pdf`<br>`allow_edits` | `true`<br>`true` | 全局 PDF 下载和编辑开关。关闭下载仍可读取文本 |
| `mcp` | `bearer_token_env` | `null` | 共享令牌的环境变量名，null 关闭鉴权 |
| `mcp` | `tls_certfile`<br>`tls_keyfile` | `null`<br>`null` | PEM 证书链和私钥路径，同时指定启用 HTTPS |
| `mcp` | `session_idle_seconds`<br>`max_sessions` | `1800`<br>`128` | Streamable HTTP 空闲秒数与每种权限组合的会话上限，均为正整数 |

<details>
<summary>论文目录、存储与导入</summary>

| 参数组 | 字段 | 默认值 | 用途 |
| --- | --- | --- | --- |
| 顶层 | `data_dir` | `./rag_paper_data` | 数据根目录，显式指定的子路径优先 |
| `papers[]` | `root_path` | `[./papers]` | 一个目录或目录列表，可配置多组 |
| `papers[]` | `skip_marker_file`<br>`tags` | `''`<br>`[]` | 目录排除标记文件名、该组的默认标签 |
| `chroma` | `persist_dir`<br>`collection` | `D/chroma_db`<br>`papers` | 向量库存储目录与集合名。SQLite 文库也在该目录中 |
| `indexing` | `chunk_size`<br>`chunk_overlap` | `1200`<br>`180` | 按 token 分块的目标大小及相邻重叠量 |
| `indexing` | `max_files`<br>`assume_yes` | `null`<br>`false` | 每次导入文件上限，null 不限。自动确认也影响删除等操作 |
| `indexing` | `metadata_path` | `D/paper_metadata.json` | 旧版论文元数据 JSON 路径 |
| `indexing` | `failed_path`<br>`status_path` | `D/logs/index_failed.jsonl`<br>`D/logs/index_status.json` | 导入失败与状态记录 |

</details>

<details>
<summary>向量、混合检索与重排</summary>

| 参数组 | 字段 | 默认值 | 用途 |
| --- | --- | --- | --- |
| `embedding` | `provider`<br>`dimension` | `ollama`<br>`2560` | ollama 或 openai。维度为预期值，实际由模型输出决定 |
| `ollama` | `base_url`<br>`model`<br>`timeout_seconds` | `http://127.0.0.1:11434`<br>`qwen3-embedding:4b`<br>`120` | Ollama 向量服务地址、模型和超时秒数 |
| `embedding.openai` | `base_url`<br>`model`<br>`api_key_env` | `https://api.openai.com/v1`<br>`text-embedding-3-large`<br>`OPENAI_API_KEY` | 兼容接口地址、向量模型与 API 密钥环境变量名。远端会收到文本 |
| `retrieval` | `vector_top_k`<br>`bm25_top_k`<br>`default_top_k` | `12`<br>`12`<br>`8` | 向量候选数、关键词候选数、默认返回数 |
| `retrieval` | `fusion`<br>`rrf_k` | `rrf`<br>`60` | rrf 按排名融合，rrf_k 是平滑常数。也可改用 linear |
| `retrieval` | `vector_weight`<br>`bm25_weight` | `0.65`<br>`0.35` | 仅 linear 模式使用的向量与关键词权重 |
| `reranker` | `enabled`<br>`provider` | `true`<br>`ollama` | 重排开关，目前支持 ollama |
| `reranker` | `base_url`<br>`model` | `http://127.0.0.1:11434`<br>`dengcao/Qwen3-Reranker-4B:Q5_K_M` | 独立的重排服务地址和模型 |
| `reranker` | `instruction` | `见示例` | 向模型说明相关性评分任务的提示词 |
| `reranker` | `top_k`<br>`timeout_seconds`<br>`concurrency`<br>`top_logprobs` | `20`<br>`60`<br>`4`<br>`10` | 候选数、单请求超时秒数、并发数和返回的候选词概率数 |

</details>

<details>
<summary>元数据补全与对外请求</summary>

| 参数组 | 字段 | 默认值 | 用途 |
| --- | --- | --- | --- |
| `metadata_enrichment` | `enabled`<br>`timing` | `true`<br>`per_file` | 默认启用。per_file 逐篇，after_index 导入后，manual 手动。关闭后不查询外部书目信息 |
| `metadata_enrichment` | `providers`<br>`provider` | `[crossref, openalex]`<br>`crossref` | 按 providers 顺序查询。旧字段 provider 仅在未写 providers 时决定优先级 |
| `metadata_enrichment` | `base_url`<br>`openalex_base_url` | `https://api.crossref.org`<br>`https://api.openalex.org` | Crossref 与 OpenAlex 接口地址 |
| `metadata_enrichment` | `user_agent`<br>`mailto`<br>`openalex_email` | `见示例`<br>`''`<br>`''` | 请求标识及联系邮箱。替换示例邮箱。OpenAlex 优先采用专用邮箱 |
| `metadata_enrichment` | `timeout_seconds`<br>`requests_per_second`<br>`max_query_chars` | `20`<br>`1.0`<br>`300` | 超时秒数、每秒请求上限、标题查询字符上限 |
| `metadata_enrichment` | `http_proxy`<br>`https_proxy`<br>`socks5_proxy` | `''`<br>`''`<br>`''` | 补全请求的出站代理，按 SOCKS5、HTTPS、HTTP 的优先级选择 |
| `metadata_enrichment` | `min_title_score`<br>`min_openalex_score` | `3.0`<br>`0.5` | Crossref 和 OpenAlex 各自的最低匹配分 |
| `metadata_enrichment` | `min_title_similarity`<br>`min_title_similarity_high` | `0.6`<br>`0.85` | 普通及高置信标题相似度阈值，范围 0–1 |
| `metadata_enrichment` | `cache_path`<br>`review_path` | `D/cache/metadata_enrichment.sqlite3`<br>`D/logs/enrichment_review.jsonl` | 查询缓存与待核对记录 |

</details>

<details>
<summary>去重、引用图、显示与日志</summary>

| 参数组 | 字段 | 默认值 | 用途 |
| --- | --- | --- | --- |
| `dedup` | `enabled`<br>`semantic_enabled`<br>`action` | `true`<br>`false`<br>`report` | 索引时检查重复，语义查重会额外计算向量。report 仅报告，skip 跳过重复项 |
| `dedup` | `similarity_threshold`<br>`signature_chars`<br>`max_files` | `0.92`<br>`3000`<br>`null` | 语义阈值、签名文本字符上限、查重文件数上限 |
| `dedup` | `report_path` | `D/logs/duplicate_papers.json` | 重复论文报告 |
| `citation_graph` | `path`<br>`mermaid_path`<br>`include_external_nodes` | `见示例`<br>`D/citation_graph/citation_graph.md`<br>`true` | JSON 和 Mermaid 导出位置，是否包含库外节点 |
| `display` | `datetime_timezone`<br>`datetime_format` | `local`<br>`''` | 支持 local、UTC 或 IANA 时区。时间格式使用 strftime，留空跟随系统 |
| `logging` | `level`<br>`json`<br>`stats_path` | `INFO`<br>`true`<br>`D/logs/retrieval_stats.jsonl` | 日志级别、JSON 输出和检索统计路径。统计可能包含查询内容 |

</details>

## 命令速查

| 操作 | 命令 |
| --- | --- |
| 增量扫描 / 仅新增 / 重试失败文件 | `rag-paper index` / `rag-paper index --only-new` / `rag-paper index --retry-failed` |
| 单篇导入 | `rag-paper index --file "papers/1706.03762.pdf"` |
| 按标签和年份搜索 | `rag-paper search "multi-head attention" --tag "Local" --year 2017` |
| 查看标题、文件名或 DOI 匹配项 | `rag-paper show-indexed-paper "Deep Residual Learning for Image Recognition" --all-chunks` |
| 预览 DOI 重新校验 | `rag-paper enrich-metadata --reverify --dry-run --max-files 10` |
| 生成去重报告 / 导出引用图 | `rag-paper dedupe-papers` / `rag-paper build-citation-graph` |
| 查看、批准、拒绝修改 | `rag-paper library reviews`、`rag-paper library approve --review-id 1`、`rag-paper library reject --review-id 2` |
| 锁定字段，传空字符串可解锁 | `rag-paper library lock --paper-id bdfaa68d8984 --fields doi,title` |
| 导出元数据快照 | `rag-paper library export --output metadata-export.json` |
| 删除索引，保留 PDF | `rag-paper delete-indexed-paper "完整标题"` |

<details>
<summary>配置、数据文件与调试</summary>

- **向量与重排**　默认使用本机 Ollama 的 11434 端口。资源有限时设 `reranker.enabled=false`，或运行 `rag-paper serve --no-rerank`。支持 OpenAI 兼容向量接口，远程提供方会收到待向量化文本。切换向量模型时请另建索引。
- **补全**　启用 `metadata_enrichment.enabled` 后可选择 `per_file`、`after_index` 或 `manual`。低置信候选进入审核队列。实际执行 `--reverify` 或 `--force` 可能清除无法验证的旧字段，先预览并备份。
- **存储**　SQLite 管理已迁移论文的元数据，Chroma 管理正文、摘要和向量。JSON 导出不包含历史和索引。引用图可在 `rag_paper_data/citation_graph/` 中找到，Mermaid 文件可用 Obsidian 打开。
- **更多参数**　参考 [配置示例](config.example.yaml)、[实际默认值](src/rag_paper/config.py) 和 `rag-paper index --help`。

</details>

<details>
<summary>开发与回归测试</summary>

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
python -m ruff check src tests
```

</details>
