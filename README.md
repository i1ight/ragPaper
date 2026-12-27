<div align="center">

# rag-paper

**Search your PDFs and Zotero library from the terminal. Give Codex and Claude Code access to the same papers, citations and metadata.**

[简体中文](README.zh-CN.md) · [Quick start](#quick-start) · [Live imports](#live-imports) · [Catalog maintenance](#catalog-quality-and-batch-reparsing) · [Connect an agent](#connect-an-agent) · [Server logs](#server-logs) · [CLI reference](#cli-reference)

<p>
  <a href="pyproject.toml"><kbd>v1.0.2</kbd></a> &nbsp;
  <a href="LICENSE"><kbd>MIT License</kbd></a> &nbsp;
  <a href="pyproject.toml"><kbd>Python 3.10+</kbd></a> &nbsp;
  <kbd>SQLite + Chroma</kbd> &nbsp; <kbd>MCP</kbd>
</p>

[Deployment and security](#deployment-and-security) · [Bearer token](#bearer-token-setup) · [HTTPS](#https-certificates) · [Configuration](#configuration-reference)

</div>

![Importing four PDFs with live file and embedding progress](assets/import.png)

Point rag-paper at a PDF folder, run `rag-paper index`, then search from the terminal or ask your agent a research question.

> Compare how the Transformer and ResNet use residual connections. Cite the relevant pages in each paper and tag both papers with “Deep Learning/Residual Connections”.

- **Find papers.** Combine semantic search with BM25 for exact names and acronyms. Optionally rerank passages with Qwen3.
- **Read the evidence.** Open a section, inspect neighboring chunks, compare papers within a token budget or retrieve the original PDF.
- **Maintain your catalog.** Identify copies by content hash. Let agents add tags and fill gaps, with local review for changes to existing bibliographic fields.

## Quick start

Start with Git, Python 3.10+ and a running Ollama server.

### 1. Install

```bash
git clone https://github.com/i1ight/ragPaper.git
cd ragPaper
python -m venv .venv
```

| Shell | Activate the environment |
| --- | --- |
| Linux / macOS | `source .venv/bin/activate` |
| Windows PowerShell | `.\.venv\Scripts\Activate.ps1` |

```bash
python -m pip install -e .
ollama pull qwen3-embedding:4b
ollama pull dengcao/Qwen3-Reranker-4B:Q5_K_M
rag-paper init-config
```

`rag-paper init-config` creates `config.yaml` by default. See [config.example.yaml](config.example.yaml) for all settings and defaults.

### 2. Choose your PDF folders

Create `papers/` and add PDFs, or point `config.yaml` at your existing folders. Adjust the paths in this example.

```yaml
data_dir: ./rag_paper_data
papers:
  - root_path: [./papers]
    tags: [Local]
  - root_path: [./zotero/storage]
    tags: [Zotero]
    skip_marker_file: .noindex
metadata_enrichment:
  enabled: false
mcp:
  allow_edits: true
  allow_pdf: true
```

The CLI detects `config.yaml`, `config.yml` or `config.json` in the working directory. If several exist, select one with `--config ./config.yaml`.

**Privacy.** The generated defaults query CrossRef and OpenAlex by DOI or title. The example above disables external enrichment. A bulk scan skips any directory containing the configured marker and its descendants. Adding a marker does not remove existing indexed text. Explicit `--file` imports can override the marker warning.

### 3. Import and search

```bash
rag-paper index
rag-paper list-indexed-papers --compact
rag-paper search "How does scaled dot-product attention work?" --top-k 5
rag-paper search "How do residual connections help train deep networks?" --top-k 5
```

![Indexed ResNet, BERT, Attention Is All You Need and ViT papers with 73 chunks](assets/library-classics.png)

Download the four papers shown above from arXiv. [ResNet](https://arxiv.org/abs/1512.03385) · [Attention Is All You Need](https://arxiv.org/abs/1706.03762) · [BERT](https://arxiv.org/abs/1810.04805) · [Vision Transformer](https://arxiv.org/abs/2010.11929)

**PDFs** counts processed files in the current plan. **Chunks** tracks completed embeddings for the current document. Unchanged files stay out of the plan. Empty and failed files count as processed, so check the final summary for successful imports. Use `--yes` to skip prompts and `--no-progress` to hide the bars. The live display writes to stderr and turns off automatically when stderr is not interactive.

Interactive terminals reserve five lines below the progress bars. New messages scroll in from the bottom during offline imports, live imports and `--update-metadata-only`. Use `--no-progress` to disable the panel. Full live import logs stay on the server.

`metadata.title_similarity_below_threshold` is informational. If Crossref returns a title similarity of 0.576 against a threshold of 0.6, ragPaper skips that candidate and tries OpenAlex by default. The text index remains available. Check the original PDF before adding a DOI manually.

### Find a paper by title or identifier

Search with a full title, DOI or arXiv ID. The CLI and MCP `search_papers` put the first body chunk of each matching paper first and mark the match type with `exact_match`. Year, author, tag and filename filters still apply.

```bash
rag-paper search "Attention Is All You Need" --top-k 1
rag-paper search "arXiv:1706.03762" --top-k 1
rag-paper search "10.48550/arXiv.1706.03762" --top-k 1
```

Exact DOI lookup requires a recorded DOI. During import, rag-paper joins split title words and extracts `arxiv_id`, `arxiv_version` and the first submission year (`preprint_year`) from a first-page stamp or filename when available. The stamp can also provide `arxiv_category`. The `--year` filter uses the publication year (`year`) independently.

Other candidates use vector and BM25 fusion. Within the rerank window, the model contributes 60% and normalized fusion contributes 40%. First-page and abstract passages get a boost. References receive less weight and remain searchable. Follow the returned order. The `score` and `rerank_score` fields report individual stages.

### Import a patent PDF

Replace the sample path with a patent in your configured directory. Skip Crossref and OpenAlex for this import to avoid assigning a paper DOI by mistake.

```bash
rag-paper index --file "papers/CN123456789B.pdf" --skip-enrichment
```

Patents with a text layer are searchable. For some Chinese invention patents with `(54)发明名称` on the first page, ragPaper attempts to extract the title, inventors and year, and reads `patent_id` from filenames such as `CN123456789B.pdf`. Review other layouts manually. Run OCR on image-only scans first. This flag applies only to this import and preserves existing metadata.

## Live imports

**Keep the server running and run `rag-paper index` in a second terminal.** Copy PDFs into a configured paper directory and start the import manually. There is no directory watcher. Once an import succeeds, connected agents can find the new content on the next `search_papers` call and inspect the latest run with `get_index_status`.

**Terminal A** — Start the server. Skip this step if a server is already running, including over stdio.

```bash
rag-paper serve --config ./config.yaml
```

**Terminal B** — Use the same OS, account, working directory and configuration. Choose one import command.

```bash
# Scan new and modified PDFs
rag-paper index --config ./config.yaml

# Only add new paths, skipping replacements at existing paths
rag-paper index --config ./config.yaml --only-new

# Import or refresh one PDF. Append --force to rebuild it
rag-paper index --config ./config.yaml --file "papers/1706.03762.pdf"

# Retry failed files or refresh metadata while reusing body vectors
rag-paper index --config ./config.yaml --retry-failed
rag-paper index --config ./config.yaml --update-metadata-only
```

Confirm the plan in terminal B and watch PDF and chunk progress from the server. Use `--yes` to skip confirmation or `--no-progress` to hide the bars. Check the result immediately.

```bash
rag-paper list-indexed-papers --config ./config.yaml --compact
rag-paper search "scaled dot-product attention" --config ./config.yaml --top-k 5
```

| Situation | Behavior |
| --- | --- |
| Server stopped | The CLI obtains the library lock, accesses the local database directly and releases the lock when done. |
| Server running | The CLI prints `Using the running rag-paper server.` The server uses its active configuration, database handles and retrieval cache. Online imports must stay within configured paper roots. |
| Concurrent tasks | Each Chroma directory supports one server and one local task at a time. MCP searches remain available during import. Retry conflicting writes after the job finishes. |
| Connection lost | A started import may continue. The CLI never replays the request or switches to direct writes. Check index status before retrying. |

**Local access** — The CLI uses the account's private `.rag-paper-run` directory under `%LOCALAPPDATA%` on Windows or the home directory on Linux and macOS. It needs no admin port or MCP Bearer token. MCP editing and download grants do not allow imports. Programs with shell access as the server user can administer the library. Keep untrusted agents out of that account.

**Windows + WSL2** — For a Windows server, run imports in a second Windows PowerShell window. Agents in WSL2 or other VMs can continue to search over MCP. Avoid opening the same Chroma data directory directly from multiple operating systems.

## Catalog quality and batch reparsing

Run these local commands on the server machine. The running server handles them when available. Otherwise the CLI opens the library directly. Neither command is exposed over MCP.

### Check metadata

`quality` checks the SQLite catalog without changing records, counting each indexed PDF hash once. It flags missing titles, authors, publication years and DOIs, possible title truncation, invalid years or identifiers, shared DOIs, pending reviews and pending syncs. These are review hints. Preprints may lack a publication year or DOI. Records with patent IDs do not require a DOI.

```bash
rag-paper library quality
rag-paper library quality --output quality.json
```

The report includes `checked`, `flagged` and per-issue `counts`. A paper may have several issues. Use a new filename for `--output` and keep the report private.

### Reparse PDF first pages

Preview changes for 20 papers and check the differences before adding `--apply`. Omit the limit for the entire library. Both commands accept `--offset` and `--limit` in SHA-256 order, or `--paper-id` with a full ID or a unique prefix of at least eight characters.

```bash
rag-paper library reparse --limit 20
rag-paper library reparse --limit 20 --apply
rag-paper library reparse --fields title,year,arxiv_id,preprint_year --output preview.json
rag-paper library quality
```

The default fields are `title`, `authors`, `year`, `arxiv_id`, `arxiv_version`, `arxiv_category`, `preprint_year` and `patent_id`. The parser verifies the PDF hash and uses the first page and document properties to fill gaps and repair identifiable truncated titles. It preserves locked fields, agent and reviewer changes, tags and DOIs. Papers awaiting review or sync are skipped. There are no online enrichment requests.

**No re-embedding.** Only SQLite and Chroma metadata change. Body and abstract text, chunk IDs and vectors stay intact, including any old title inside the abstract text. Inspect `failed`, `skipped` and `sync_pending` entries. Use `rag-paper library retry` to retry the entire sync queue.

## Connect an agent

This local example uses the default unauthenticated server. For authentication, go directly to [Bearer token setup](#bearer-token-setup).

```bash
rag-paper serve
```

For clients using MCP server JSON, add the following entry. When using MCPHub, substitute your gateway's endpoint.

```json
{
  "mcpServers": {
    "rag-paper": {"url": "http://127.0.0.1:8765/mcp"}
  }
}
```

For process-managed clients, launch `rag-paper serve --transport stdio --config /absolute/path/config.yaml`. Use absolute PDF and data paths if the client's working directory varies. Call `service_info` to verify the library and effective `permissions`.

**Edits and original downloads are enabled by default.** Restrict access to trusted clients. Set `mcp.allow_edits=false` to hide write tools and `mcp.allow_pdf=false` to disable PDF downloads and resources. Text retrieval remains available.

### Deployment and security

**The default listener is loopback only, with no token or HTTPS.** Both controls are optional and can be enabled independently. A Bearer token proves possession of a shared secret. HTTPS encrypts traffic and authenticates the server to the client. IP rules govern admission, downloads and edits.

| Where the agent runs | Recommended connection | Bearer token | HTTPS |
| --- | --- | --- | --- |
| Client launches rag-paper directly | `stdio` | Not applicable | Not applicable |
| Trusted host or WSL2 mirrored networking with working loopback | `127.0.0.1` + `loopback` | Optional, recommended on shared hosts | Optional on loopback |
| Default WSL2 NAT, another VM or LAN device | Actual server IP + `allowlist` | Recommended | Use for direct network access to protect tokens and papers |
| Untrusted network | Prefer a VPN or authenticated tunnel over exposing the port | Recommended | Protect the entire route, including hops outside the tunnel |

Once enabled, every HTTP or SSE request needs `Authorization: Bearer <token>`. Anyone holding the token can use it from an admitted address. Enabling HTTPS does not require client certificates. See [Bearer token security](https://www.rfc-editor.org/rfc/rfc6750#section-5).

#### Windows server with WSL2 or a VM

1. **WSL2 mirrored mode** — Try `http://127.0.0.1:8765/mcp` first. Keep the default bind if reachable. Use IPv4 loopback for this connection. Configure environment variables and CA trust separately in Windows and WSL.
2. **Default WSL2 NAT** — Run these commands in WSL. The first two commands print the Windows host address on the virtual network. Look for `src` in the last command’s output for the expected WSL source address.

```bash
WIN_HOST=$(ip route show default | awk 'NR==1 {print $3}')
echo "$WIN_HOST"
ip route get "$WIN_HOST"
```

3. For example, if the Windows host is `172.28.96.1` and the WSL source is `172.28.101.24`, use the following read-only setup on Windows. Prepare the token and certificate below first. Point the client at `https://172.28.96.1:8765/mcp`.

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

For bridged VMs, the host LAN address usually works. For NAT, use a host address reachable from the guest. Restrict inbound TCP 8765 and the allowlist to the source the server actually sees. Guests sharing one NAT address may share permissions. If the source changes after restart, update the allowlist. If the server IP changes, also update the bind, client URL and certificate. See [Microsoft WSL networking](https://learn.microsoft.com/en-us/windows/wsl/networking).

### Direct HTTP access controls

When switching from MCPHub, stop its rag-paper subprocess or remove that entry first. From the same working directory, run `rag-paper serve --transport streamable-http --config ./config.yaml` and point clients at the direct `/mcp` URL. Stop the gateway separately if no longer needed. These controls cover rag-paper's own HTTP and SSE listeners. They do not secure MCPHub, stdio or outbound provider calls.

Merge these fields into your existing `mcp` object and restart. **Loopback is the default.** Listeners bound to a non-loopback address need an explicit remote mode to start HTTP.

```yaml
mcp:
  transport: streamable-http
  host: 127.0.0.1
  port: 8765
  access_mode: loopback
  allowed_ips: []
```

| access_mode | Permitted clients | Example bind address |
| --- | --- | --- |
| `loopback` (default) | IPv4 loopback or `::1` | `127.0.0.1` or `::1` |
| `lan` | Loopback, `10.0.0.0/8`, `172.16.0.0/12`, `192.168.0.0/16`, `fc00::/7` | Server's LAN IP, e.g. `192.168.1.20` |
| `allowlist` | Only individual IPs or CIDRs in `allowed_ips`. Include loopback explicitly if needed. | Server's LAN IP or `0.0.0.0` |

`host` selects a listening interface. `access_mode` filters the source address. Changing the mode never widens the bind automatically. A bind of `0.0.0.0` listens on all IPv4 interfaces. Use the actual server IP in clients. LAN mode also admits routed private networks and private VPN addresses. Use an allowlist to restrict a specific subnet. Empty allowlists and `/0` are rejected. Leave `allowed_ips` empty in other modes.

Source checks cover IPv4 and IPv6. IPv4-mapped peers such as `::ffff:192.168.1.35` follow the corresponding IPv4 rules. Use `- ip: "fd12:3456::/64"` for an IPv6 subnet. For IPv6 loopback use `host: "::1"` and `http://[::1]:8765/mcp`. IPv4 reachability on `::` depends on the system and listener settings.

**Long-running servers.** Streamable HTTP expires sessions after 1800 seconds without a new request (`mcp.session_idle_seconds`) and allows up to 128 sessions per permission group (`mcp.max_sessions`). Both settings take positive integers. New sessions receive 503 at capacity. Reinitialize after a 404 for an expired session. Set the timeout above your longest tool call.

### Per-IP permissions

Everyone on this subnet can search and read text. Only `.35` can also download PDFs. Only `.36` can edit, with no PDF download permission. Other addresses are denied.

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

- Object rules default to no downloads and no edits. The longest matching prefix wins without merging. Duplicate networks fail startup. Global switches cap every grant.
- **String entries** like `- 192.168.1.35` inherit both global permissions, enabled by default. Use `- ip: 192.168.1.35` for read-only access. Restart the server and reconnect clients after changes.
- The server checks the TCP peer and ignores forwarded headers. Host must match the direct service address and port. Origin must be same-origin when present. Proxies and tunnels change the observed peer, so enforce access at their entry point too. IP rules cannot distinguish local processes. See [MCP transport security](https://modelcontextprotocol.io/specification/2025-11-25/basic/transports) and [Uvicorn proxy settings](https://uvicorn.dev/settings/).

### Bearer token setup

**Tokens are optional by default.** Run `rag-paper serve` on the default loopback address with `mcp.bearer_token_env: null` to start without authentication. When a variable name is configured, a missing or invalid token prevents HTTP and SSE startup to avoid silently disabling authentication.

For a single trusted local session, `rag-paper serve --no-bearer` overrides the token setting. This flag works only with HTTP or SSE in `loopback` mode. The startup banner shows `Bearer off` or `Bearer on`. Other local processes can access an unauthenticated service.

**Windows server and Codex in WSL2?** Follow the [Windows server](#server) and [WSL2 client](#client) steps, then [Codex](#codex). If the server already requires a token, start with Client.

[Multiple clients](#multiple-clients) · [Optional persistence](#optional-persistence) · [HTTPS certificates](#https-certificates)

These examples use Streamable HTTP. Use `http://127.0.0.1:8765/mcp` only on trusted loopback. For direct connections from WSL2 NAT, VMs or LAN devices, first configure [the address and allowlist](#windows-server-with-wsl2-or-a-vm) and [HTTPS](#https-certificates). Replace every example URL with the actual `https://SERVER_IP:8765/mcp`. Stdio and local `rag-paper index` need no token.

#### Server

**1. Configure once.** Stop the old server. In the existing `mcp` section of `config.yaml`, replace `bearer_token_env: null` with the variable name below. Keep the other settings and use a single `mcp` section.

```yaml
mcp:
  bearer_token_env: RAG_PAPER_MCP_TOKEN
```

**2. Choose the server platform.** Run from the project root using the `.venv` created in Quick start. Run the first block only at initial setup or rotation. [Python secrets](https://docs.python.org/3/library/secrets.html#secrets.token_urlsafe) prints the token on screen. Save it in a password manager. Skip generation if you already have one.

**3. Run the second block at each start.** Paste the saved token at the hidden prompt without the `Bearer ` prefix. HTTP startup fails for a missing or empty token, spaces or characters outside printable ASCII. Look for `Authentication  Bearer` and keep the terminal open.

##### Server Windows PowerShell

```powershell
.\.venv\Scripts\python.exe -c "import secrets; print(secrets.token_urlsafe(32))"
```

```powershell
& {
  $secret = Read-Host 'rag-paper token' -AsSecureString
  $env:RAG_PAPER_MCP_TOKEN = [System.Net.NetworkCredential]::new('', $secret).Password
  Remove-Variable secret
  .\.venv\Scripts\python.exe -m rag_paper.cli serve --transport streamable-http --config ./config.yaml
}
```

##### Server Linux WSL2 Bash

```bash
./.venv/bin/python -c "import secrets; print(secrets.token_urlsafe(32))"
```

```bash
{
  read -rsp 'rag-paper token: ' RAG_PAPER_MCP_TOKEN
  printf '\n'
  export RAG_PAPER_MCP_TOKEN
  ./.venv/bin/python -m rag_paper.cli serve --transport streamable-http --config ./config.yaml
}
```

##### Server macOS Zsh

```zsh
./.venv/bin/python -c "import secrets; print(secrets.token_urlsafe(32))"
```

```zsh
{
  read -rs 'RAG_PAPER_MCP_TOKEN?rag-paper token: '
  printf '\n'
  export RAG_PAPER_MCP_TOKEN
  ./.venv/bin/python -m rag_paper.cli serve --transport streamable-http --config ./config.yaml
}
```

#### Client

Open a terminal on the agent’s system. Windows and WSL2 have separate environments. **Use the same saved server token for every client. Generate it only on the server.**

Run the first block for your platform without a token. Expect `401 Unauthorized` from the authentication check. If unreachable, check [networking and certificates](#https-certificates). Run the second block and paste the raw token at the prompt. Use the same shell for [Codex](#codex), [Claude Code](#claude-code) or [DeepSeek Harness Desktop](#deepseek-harness-desktop).

##### Client Windows PowerShell

```powershell
curl.exe -i --max-time 5 http://127.0.0.1:8765/mcp
```

```powershell
& {
  $secret = Read-Host 'rag-paper token' -AsSecureString
  $env:RAG_PAPER_MCP_TOKEN = [System.Net.NetworkCredential]::new('', $secret).Password
  Remove-Variable secret
}
```

##### Client Linux WSL2 Bash

```bash
curl -i --max-time 5 http://127.0.0.1:8765/mcp
```

```bash
{
  read -rsp 'rag-paper token: ' RAG_PAPER_MCP_TOKEN
  printf '\n'
  export RAG_PAPER_MCP_TOKEN
}
```

##### Client macOS Zsh

```zsh
curl -i --max-time 5 http://127.0.0.1:8765/mcp
```

```zsh
{
  read -rs 'RAG_PAPER_MCP_TOKEN?rag-paper token: '
  printf '\n'
  export RAG_PAPER_MCP_TOKEN
}
```

#### Codex

Use these commands on Windows, Linux / WSL2 or macOS. Register once. If the server already exists, check its URL and variable name with `codex mcp get rag-paper`.

```bash
codex mcp add rag-paper --url http://127.0.0.1:8765/mcp --bearer-token-env-var RAG_PAPER_MCP_TOKEN
codex mcp get rag-paper
codex mcp list
```

Start or restart Codex from the shell with the variable set.

```bash
codex
```

Check `/mcp`, then verify actual access with the request below. Registration stores the variable name. Load the token again in a fresh shell. [Codex MCP](https://developers.openai.com/codex/mcp/)

> Call rag-paper’s `service_info` and `get_index_status`. Report PDF and edit permissions and the latest indexing result.

##### Codex daemon missing the token

If your shell has the token but Codex reports `Environment variable RAG_PAPER_MCP_TOKEN for MCP server 'rag-paper' is not set`, the shared Codex daemon may have started before you set the variable. Reopening the CLI can reuse that process. After rotation, the daemon may still use the old token and receive `401`.

Exit Codex and run the following command in the **client shell where you loaded the token**. If rag-paper runs on Windows and Codex runs in WSL2, use the WSL2 shell.

```bash
codex --no-daemon
```

To resume your latest session, use `codex --no-daemon resume --last` instead. Check `/mcp` and call `service_info`. If this works, you can keep using this mode without registering MCP again or restarting rag-paper.

To return to normal startup, wait for other Codex tasks to finish, then restart the **Codex daemon** from the shell with the token set. Restarting can interrupt other sessions.

```bash
codex app-server daemon restart
codex
```

Check `/mcp` again. If only [`--no-daemon`](https://developers.openai.com/codex/cli/reference/) works, keep using it and check whether the daemon receives the variable at startup. Keep the token out of diagnostic output.

#### Claude Code

Run in the target project using PowerShell, Bash or Zsh. Keep the single quotes so `.mcp.json` stores only the variable reference.

```bash
claude mcp add --transport http --scope project rag-paper http://127.0.0.1:8765/mcp --header 'Authorization: Bearer ${RAG_PAPER_MCP_TOKEN}'
claude mcp get rag-paper
claude
```

Approve the project server at launch and check `/mcp` and `service_info`. [Claude Code MCP](https://code.claude.com/docs/en/mcp#environment-variable-expansion-in-mcpjson)

#### DeepSeek Harness Desktop

Use the official DSH Cordis overlay. Save this as `rag-paper.cordis.yml` and verify it in Web mode with the desktop installation’s `dsh` command.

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
dsh web --patch ./rag-paper.cordis.yml
```

Stop the Web instance after testing. Merge the entry into `$DSH_HOME/cordis.patch.yml` for Desktop (all profiles), preserving existing entries. Make the environment variable or local credential available to the desktop process, quit fully, reopen Desktop and check `mcp__rag-paper__service_info`. GUI launches may not inherit terminal exports. [DSH MCP](https://github.com/deepseek-ai/deepseek-harness/blob/master/packages/mcp/mcp-client/README.md) · [Cordis](https://github.com/deepseek-ai/deepseek-harness/blob/master/docs/user/guide/mcp-memory.md)

#### Multiple clients

**One server reads one shared token.** Load it once per shell, even if you launch several clients there. Set it separately on each device. If Codex in WSL2 already connects, securely share the saved token with the new Mac, then follow the macOS Client and Claude Code steps. No server restart is needed if the listener and IP rules already admit that device.

- **Different IPs and permissions.** In the [per-IP YAML example](#per-ip-permissions), `.35` can download PDFs, `.36` can edit and other admitted addresses can only read text. A valid token cannot override a denied source. Restart the server after changing the listener or allowlist.
- **Same IP or shared NAT.** The server sees the TCP peer and cannot distinguish Codex from Claude Code at the same IP. It cannot issue or revoke individual tokens or assign rights by token. Do not combine several tokens in one variable.
- **Revocation or exposure.** Generate a replacement, update the server environment and restart. Give the new value only to remaining clients and reconnect them. No registration change is needed if the variable name and URL stay the same. For independent credentials and revocation, use a gateway with per-client authentication and restrict direct backend access.

#### Optional persistence

The variable applies to the current shell and its children. Prefer a password manager. For persistence, choose an option below after loading the token. Both store plaintext locally that other programs under the same account can read. Keep it out of projects, Git, chat and URLs.

##### Windows user environment

```powershell
[Environment]::SetEnvironmentVariable('RAG_PAPER_MCP_TOKEN', $env:RAG_PAPER_MCP_TOKEN, 'User')
```

Open a fresh PowerShell, then run the server launch command or start the client directly. Check the launch account and environment for Windows services and desktop apps. [PowerShell](https://learn.microsoft.com/en-us/powershell/module/microsoft.powershell.core/about/about_environment_variables)

##### Linux / WSL2 / macOS private file

```bash
(
  umask 077
  mkdir -p "$HOME/.config/rag-paper" &&
  chmod 700 "$HOME/.config/rag-paper" &&
  printf '%s\n' "${RAG_PAPER_MCP_TOKEN:?Load the token first}" > "$HOME/.config/rag-paper/token" &&
  chmod 600 "$HOME/.config/rag-paper/token"
)
```

In each new shell that needs access, run this line before launching the server or client. Configure systemd, launchd and GUI launchers separately.

```bash
export RAG_PAPER_MCP_TOKEN="$(cat "$HOME/.config/rag-paper/token")"
```

### HTTPS certificates

Omit both `tls_certfile` and `tls_keyfile` for HTTP on a trusted loopback interface. For direct connections across machines, use HTTPS and a token together. **The server holds the certificate and key. Clients trust the issuing certificate authority (CA).** Setting only one path prevents startup. With both paths set, switch to `https://` and keep the configured `mcp.port`.

1. **Obtain a certificate.** For long-term deployments, request a server certificate from your organization’s CA. Include the exact IP used by the agent as an IP Address entry in the Subject Alternative Name (SAN). Use a PEM certificate chain and matching PEM private key. Restrict key access to the service account. Direct connections validate Host against the service IP and port, so custom DNS names will fail.
2. **Local development or testing.** If you lack an organizational certificate, follow the [mkcert installation guide](https://github.com/FiloSottile/mkcert). Run these commands in a private directory outside the repository. Substitute the actual addresses. The first IP matches the LAN example and the second matches WSL2 NAT. Keep only the addresses you use.

```bash
mkcert -cert-file server.pem -key-file server-key.pem 192.168.1.20 172.28.96.1
mkcert -CAROOT
```

3. **Configure the server.** Put both files in a private directory on the server. Merge these two fields into the existing `mcp` section, preserving the listener, IP policy and token settings. On Windows, use the `C:/rag-paper-tls/` paths shown above. Restart the service. Renew and restart before expiry or after a change of server IP.

```yaml
mcp:
  tls_certfile: /etc/rag-paper/tls/server.pem
  tls_keyfile: /etc/rag-paper/tls/server-key.pem
```

4. **Establish client trust.** Skip this step if the issuer is already trusted. With mkcert, securely transfer **only `rootCA.pem`** from the directory printed by `mkcert -CAROOT` to each environment running an agent. Never distribute `rootCA-key.pem` or `server-key.pem`. Verify the CA file’s SHA-256 through a separate trusted channel. Root trust affects other HTTPS connections, so prefer application-specific trust where available.

<details>
<summary>Trust options by platform and client</summary>

Start in the client directory containing `rootCA.pem`. Choose the appropriate option. Windows trust settings do not configure Linux tools inside WSL2.

- **Windows** — [certutil](https://learn.microsoft.com/en-us/windows-server/administration/windows-commands/certutil#-addstore) · current user’s trusted roots

  ```powershell
  certutil.exe -user -addstore Root .\rootCA.pem
  ```

- **Ubuntu / Debian / WSL2** — [update-ca-certificates](https://manpages.debian.org/bookworm/ca-certificates/update-ca-certificates.8.en.html) · system-wide trust, use your distribution’s CA tools elsewhere

  ```bash
  sudo install -m 0644 rootCA.pem /usr/local/share/ca-certificates/rag-paper.crt
  sudo update-ca-certificates
  ```

- **macOS** — Import the certificate into the login keychain in Keychain Access. Double-click it and set SSL trust following [Apple’s trust settings](https://support.apple.com/guide/keychain-access/change-the-trust-settings-of-a-certificate-kyca11871/mac).
- **Agent** — Some clients have their own trust stores. Before launch, [Codex](https://learn.chatgpt.com/docs/auth?surface=cli) supports `CODEX_CA_CERTIFICATE`. Clients using Node.js default TLS can use [NODE_EXTRA_CA_CERTS](https://nodejs.org/api/cli.html#node_extra_ca_certsfile). Set the appropriate variable to the absolute path of the client’s CA PEM file. MCP transport support can vary. Restart and verify with `service_info`.

</details>

**Test connectivity.** Run this from an allowed client using the actual address. Use `curl.exe` in Windows PowerShell. This check deliberately sends no token. With authentication enabled, expect `401` after the TLS handshake and IP check succeed. Omit `--cacert rootCA.pem` if the system already trusts the issuer.

```bash
curl --cacert rootCA.pem --max-time 5 -i https://192.168.1.20:8765/mcp
```

| Symptom | Check first |
| --- | --- |
| Timeout or connection refused | Running service, bind address, port, VM route and firewall |
| Certificate verification fails | Issuer, chain, expiry and IP SAN. Keep verification enabled |
| Agent receives `401` | Same token on both sides and environment inherited at launch |
| Codex reports a missing token variable or still receives `401` after rotation | [Test without the shared Codex daemon](#codex-daemon-missing-the-token) |
| `403` / `421` | Check source IP and Origin for `403`, Host, port and listener address for `421` |

### MCP tools and examples

<details>
<summary>All 28 MCP tools and an example edit</summary>

| Task | Tools |
| --- | --- |
| Discover papers | `list_papers`, `get_paper`, `list_indexed_papers`, `show_indexed_paper` |
| Retrieve passages | `search_papers`, `search_by_metadata`, `get_chunk`, `get_chunk_neighbors`, `export_context` |
| Read and compare | `get_paper_outline`, `read_paper`, `compare_papers`, `get_paper_pdf` |
| Metadata | `suggest_paper_metadata`, `update_paper_metadata`, `batch_update_metadata`, `get_metadata_history`, `revert_metadata_change` |
| Tags | `list_tags`, `suggest_tags`, `merge_tags` |
| Citations | `get_paper_citations`, `get_citation_graph` |
| Maintenance | `service_info`, `get_index_status`, `audit_library`, `repair_paper_index`, `retry_library_sync` |

**Identity and filters.** A `paper_id` is the SHA-256 of the original PDF bytes. Unique prefixes of eight or more hex characters work. Copies share an ID. Changing the bytes creates a new ID. Page through distinct hashes with `list_papers` using `missing`, `all_tags`, `any_tags`, `exclude_tags` and `include_children`. Use `/` for tag hierarchy.

**Edits.** Fetch the revision with `get_paper`, preview a patch using `update_paper_metadata`, then set `dry_run` to false to submit it. Replace the example ID and revision.

```json
{
  "paper_id": "bdfaa68d8984",
  "expected_revision": 1,
  "updates": {"year": 2017},
  "add_tags": ["Deep Learning/Residual Connections"],
  "remove_tags": [],
  "clear": [],
  "reason": "Checked the first page and publisher record",
  "dry_run": true
}
```

Stale revisions are rejected. Replacing or clearing existing bibliographic fields and assigning a conflicting DOI require CLI review. Verify DOI ownership independently of format checks. Batches contain up to 100 independent edits. A `sync_pending` result means SQLite saved the change and Chroma still needs an update.

**Original files.** Read `paper://pdf/{paper_id}` or call `get_paper_pdf`. Decode each `data_base64` part, follow `next_offset` until null and verify SHA-256. The default range is 48 KiB and the maximum is 1 MiB. The server checks configured roots, skip markers and content hashes.

</details>

## Configuration reference

[Full YAML example](config.example.yaml) · [Configuration model](src/rag_paper/config.py)

Run `rag-paper init-config` to generate defaults. Values below follow field order. In group names, `[]` denotes a list entry. `D` stands for the default `./rag_paper_data`. Relative paths resolve from the **process working directory**. Prefer absolute paths for services. Changing `data_dir` does not move existing data or override explicit paths. Merge each key only once and restart after changes.

### MCP listener, permissions and sessions

| Group | Fields | Defaults | Purpose |
| --- | --- | --- | --- |
| `mcp` | `transport` | `streamable-http` | streamable-http uses /mcp, sse uses /sse, stdio is client-managed. Override with --transport |
| `mcp` | `host`<br>`port` | `127.0.0.1`<br>`8765` | Bind to a literal IP or localhost on port 1–65535 |
| `mcp` | `access_mode` | `loopback` | loopback, lan or allowlist. Address ranges are listed above |
| `mcp` | `allowed_ips` | `[]` | Nonempty for allowlist only. Accepts IP/CIDR strings and the objects below |
| `mcp.allowed_ips[]` | `ip` | `required` | One IP or network address with prefix length |
| `mcp.allowed_ips[]` | `allow_pdf`<br>`allow_edits` | `false`<br>`false` | Grant downloads and edits separately, subject to global switches |
| `mcp` | `allow_pdf`<br>`allow_edits` | `true`<br>`true` | Global PDF and edit switches. Text reading remains available without downloads |
| `mcp` | `bearer_token_env` | `null` | Environment variable name for the shared token. null disables authentication |
| `mcp` | `tls_certfile`<br>`tls_keyfile` | `null`<br>`null` | PEM chain and key paths. Set both for HTTPS |
| `mcp` | `session_idle_seconds`<br>`max_sessions` | `1800`<br>`128` | Positive idle timeout in seconds and session limit per permission group for Streamable HTTP |

<details>
<summary>PDF folders, storage and indexing</summary>

| Group | Fields | Defaults | Purpose |
| --- | --- | --- | --- |
| Root | `data_dir` | `./rag_paper_data` | Base data directory. Explicit paths take precedence |
| `papers[]` | `root_path` | `[./papers]` | One directory or a list of directories per group |
| `papers[]` | `skip_marker_file`<br>`tags` | `''`<br>`[]` | Directory exclusion marker filename and default tags for this group |
| `chroma` | `persist_dir`<br>`collection` | `D/chroma_db`<br>`papers` | Vector storage directory and collection. The SQLite catalog shares the directory |
| `indexing` | `chunk_size`<br>`chunk_overlap` | `1200`<br>`180` | Target chunk size and overlap in tokens |
| `indexing` | `max_files`<br>`assume_yes` | `null`<br>`false` | File cap per run, null for unlimited. Automatic confirmation also affects deletion |
| `indexing` | `metadata_path` | `D/paper_metadata.json` | Paper metadata JSON path |
| `indexing` | `failed_path`<br>`status_path` | `D/logs/index_failed.jsonl`<br>`D/logs/index_status.json` | Import failures and status history |

</details>

<details>
<summary>Embeddings, hybrid retrieval and reranking</summary>

| Group | Fields | Defaults | Purpose |
| --- | --- | --- | --- |
| `embedding` | `provider`<br>`dimension` | `ollama`<br>`2560` | ollama or openai. Dimension describes expected output. The model determines actual size |
| `ollama` | `base_url`<br>`model`<br>`timeout_seconds` | `http://127.0.0.1:11434`<br>`qwen3-embedding:4b`<br>`120` | Ollama embedding endpoint, model and timeout in seconds |
| `embedding.openai` | `base_url`<br>`model`<br>`api_key_env` | `https://api.openai.com/v1`<br>`text-embedding-3-large`<br>`OPENAI_API_KEY` | Compatible endpoint, model and API key variable name. Remote endpoints receive text |
| `retrieval` | `vector_top_k`<br>`bm25_top_k`<br>`default_top_k` | `12`<br>`12`<br>`8` | Vector candidates, BM25 candidates and default result count |
| `retrieval` | `fusion`<br>`rrf_k` | `rrf`<br>`60` | rrf combines ranks using the rrf_k smoothing constant. Alternative mode is linear |
| `retrieval` | `vector_weight`<br>`bm25_weight` | `0.65`<br>`0.35` | Vector and keyword weights for linear fusion only |
| `reranker` | `enabled`<br>`provider` | `true`<br>`ollama` | Enable reranking through ollama |
| `reranker` | `base_url`<br>`model` | `http://127.0.0.1:11434`<br>`dengcao/Qwen3-Reranker-4B:Q5_K_M` | Separate reranking endpoint and model |
| `reranker` | `instruction` | `see template` | Instruction for scoring passage relevance |
| `reranker` | `top_k`<br>`timeout_seconds`<br>`concurrency`<br>`top_logprobs` | `20`<br>`60`<br>`4`<br>`10` | Candidate cap, timeout in seconds, concurrency and token probability count |

</details>

<details>
<summary>Metadata enrichment and outbound requests</summary>

| Group | Fields | Defaults | Purpose |
| --- | --- | --- | --- |
| `metadata_enrichment` | `enabled`<br>`timing` | `true`<br>`per_file` | Enabled by default. Choose per_file, after_index or manual. Disable to stop external metadata lookups |
| `metadata_enrichment` | `providers`<br>`provider` | `[crossref, openalex]`<br>`crossref` | Query in providers order. The singular provider field sets priority only when providers is absent |
| `metadata_enrichment` | `base_url`<br>`openalex_base_url` | `https://api.crossref.org`<br>`https://api.openalex.org` | Crossref and OpenAlex endpoints |
| `metadata_enrichment` | `user_agent`<br>`mailto`<br>`openalex_email` | `see template`<br>`''`<br>`''` | Request identity and contact addresses. Replace the sample email. OpenAlex prefers its own address |
| `metadata_enrichment` | `timeout_seconds`<br>`requests_per_second`<br>`max_query_chars` | `20`<br>`1.0`<br>`300` | Timeout in seconds, requests per second and title query length limit |
| `metadata_enrichment` | `http_proxy`<br>`https_proxy`<br>`socks5_proxy` | `''`<br>`''`<br>`''` | Outbound proxy for metadata requests. Priority is SOCKS5, HTTPS, HTTP |
| `metadata_enrichment` | `min_title_score`<br>`min_openalex_score` | `3.0`<br>`0.5` | Minimum provider scores for Crossref and OpenAlex |
| `metadata_enrichment` | `min_title_similarity`<br>`min_title_similarity_high` | `0.6`<br>`0.85` | Normal and high-confidence title similarity thresholds from 0 to 1 |
| `metadata_enrichment` | `cache_path`<br>`review_path` | `D/cache/metadata_enrichment.sqlite3`<br>`D/logs/enrichment_review.jsonl` | Lookup cache and review records |

</details>

<details>
<summary>Deduplication, citation graphs, display and logs</summary>

| Group | Fields | Defaults | Purpose |
| --- | --- | --- | --- |
| `dedup` | `enabled`<br>`semantic_enabled`<br>`action` | `true`<br>`false`<br>`report` | Check duplicates at import. Semantic checks compute extra embeddings. Choose report or skip |
| `dedup` | `similarity_threshold`<br>`signature_chars`<br>`max_files` | `0.92`<br>`3000`<br>`null` | Semantic threshold, signature character limit and file cap |
| `dedup` | `report_path` | `D/logs/duplicate_papers.json` | Duplicate report |
| `citation_graph` | `path`<br>`mermaid_path`<br>`include_external_nodes` | `see template`<br>`D/citation_graph/citation_graph.md`<br>`true` | JSON and Mermaid paths and whether to include external nodes |
| `display` | `datetime_timezone`<br>`datetime_format` | `local`<br>`''` | local, UTC or IANA time zone. Use strftime formatting or leave empty for the locale |
| `logging` | `level`<br>`json`<br>`stats_path` | `INFO`<br>`true`<br>`D/logs/retrieval_stats.jsonl` | Console level, JSON logs for non-serve commands and retrieval statistics path. Statistics may contain queries |
| `logging` | `timezone`<br>`server_path` | `null`<br>`D/logs/server.jsonl` | Log timezone and server log path |
| `logging` | `max_bytes`<br>`backup_count` | `10485760`<br>`5` | Rotation size in bytes and number of backups |

</details>

### Server logs

Edit these fields under the existing `logging` key and restart the server. The timezone inherits `display.datetime_timezone` (process local time by default). Set `local`, `UTC` or an IANA zone explicitly to override it. Console and file logs use RFC 3339 timestamps such as `2026-12-20T23:05:24.689+08:00`.

```yaml
logging:
  level: INFO
  timezone: Asia/Shanghai
  server_path: ./rag_paper_data/logs/server.jsonl
  max_bytes: 10485760
  backup_count: 5
```

The `serve` startup table shows the endpoint, access policy, models, library directories and log destination. During operation, the console shows short messages. The UTF-8 JSONL file retains error types and reasons without stack traces.

On Windows, a `WinError 10054` reset in `_ProactorBasePipeTransport._call_connection_lost` during connection teardown is logged once as `asyncio.connection_reset`. By default it appears only in the file. Run `rag-paper serve --debug` for a single session or set `logging.level` to `DEBUG` and restart to see this callback traceback in the terminal. Other request errors still show summaries. Debug output may include local paths.

<details>
<summary>Sample local startup panel, console output and file record (abridged)</summary>

```text
rag-paper  v1.0.2  /  MCP Service
╭────────────────┬────────────────────────────────────╮
│ Transport      │ streamable-http                    │
│ Endpoint       │ http://127.0.0.1:8765/mcp          │
│ IP policy      │ loopback                           │
│ Authentication │ Bearer off                         │
│ Local imports  │ rag-paper index (same OS account)  │
├────────────────┼────────────────────────────────────┤
│ Log level      │ INFO                               │
│ Server log     │ ./rag_paper_data/logs/server.jsonl │
╰────────────────┴────────────────────────────────────╯
2026-12-27T11:08:41.122+08:00 INFO    Ready for connections
2026-12-27T11:08:41.208+08:00 INFO    list_papers completed in 0 ms
```

Search `server.jsonl` for `asyncio.connection_reset`. This example shows the key fields.

```json
{"level":"error","logger":"asyncio","event":"asyncio.connection_reset","winerror":10054}
```

</details>

`logging.json` controls the log format of other CLI commands. Files rotate at 10 MiB with five backups by default. Files retain INFO events at console levels WARNING and ERROR. Logs may contain IPs, filenames and error summaries. Retrieval statistics go to `stats_path` separately. Redact sensitive details before sharing.

| `logging.level` | Events shown, including higher levels |
| --- | --- |
| `DEBUG` | Successful HTTP requests, session deletions and skipped files |
| `INFO` (default) | Startup, shutdown, tool timings, import summaries and closed SSE streams |
| `WARNING` | HTTP 4xx, tool failures and recoverable problems |
| `ERROR` | HTTP 5xx and service errors |

Follow the default log file

**Windows PowerShell**

```powershell
Get-Content -LiteralPath .\rag_paper_data\logs\server.jsonl -Encoding UTF8 -Tail 30 -Wait
```

**Linux / macOS**

```bash
tail -n 30 -F ./rag_paper_data/logs/server.jsonl
```

## CLI reference

| Task | Command |
| --- | --- |
| Start the server / debug one session | `rag-paper serve` / `rag-paper serve --debug` |
| Disable token checks for one session (loopback HTTP or SSE only) | `rag-paper serve --no-bearer` |
| Disable reranking for one session | `rag-paper serve --no-rerank` |
| Incremental scan / new files only / retry failed files | `rag-paper index` / `rag-paper index --only-new` / `rag-paper index --retry-failed` |
| Import one PDF | `rag-paper index --file "papers/1706.03762.pdf"` |
| Search by tag and year | `rag-paper search "multi-head attention" --tag "Local" --year 2017` |
| Inspect a title, filename or DOI | `rag-paper show-indexed-paper "Deep Residual Learning for Image Recognition" --all-chunks` |
| Preview DOI verification | `rag-paper enrich-metadata --reverify --dry-run --max-files 10` |
| Report duplicates / export citations | `rag-paper dedupe-papers` / `rag-paper build-citation-graph` |
| Review, approve or reject edits | `rag-paper library reviews`, `rag-paper library approve --review-id 1`, `rag-paper library reject --review-id 2` |
| Lock fields, or pass an empty string to unlock | `rag-paper library lock --paper-id bdfaa68d8984 --fields doi,title` |
| Export metadata | `rag-paper library export --output metadata-export.json` |
| Remove indexed entries and keep PDFs | `rag-paper delete-indexed-paper "full title"` |

<details>
<summary>Configuration and storage</summary>

- **Models.** The default Ollama endpoint uses port 11434. Set `reranker.enabled=false` or run `rag-paper serve --no-rerank` to reduce compute. OpenAI-compatible embedding providers receive the text to embed. Use a separate index when changing models.
- **Enrichment.** When `metadata_enrichment.enabled` is true, choose `per_file`, `after_index` or `manual`. Low-confidence candidates go to review. Running `--reverify` or `--force` can clear unverifiable fields. Preview and back up first.
- **Storage.** SQLite manages catalog metadata. Chroma stores text and vectors. JSON snapshots omit history and indexes. Open the Mermaid file under `rag_paper_data/citation_graph/` in Obsidian.
- **More options.** See the [configuration example](config.example.yaml), [defaults](src/rag_paper/config.py) and `rag-paper index --help`.

</details>

<details>
<summary>Development and tests</summary>

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
python -m ruff check src tests
```

</details>
