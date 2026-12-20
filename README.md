<div align="center">

# rag-paper

**Search your PDFs and Zotero library from the terminal. Give Codex and Claude Code access to the same papers, citations and metadata.**

[简体中文](README.zh-CN.md) · [Quick start](#quick-start) · [Upgrade](#upgrade-an-existing-library) · [Connect an agent](#connect-an-agent) · [CLI reference](#cli-reference)

<p>
  <a href="pyproject.toml"><kbd>v0.3.1</kbd></a> &nbsp;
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

Already have an index? [Upgrade your library first](#upgrade-an-existing-library). For a new installation, start with Git, Python 3.10+ and a running Ollama server.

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

**Use YAML for new installations.** `rag-paper init-config` creates `config.yaml` by default. This guide uses [config.example.yaml](config.example.yaml) as its single reference for settings and defaults. If you already have a `config.json`, keep using it without running `init-config` again.

### 2. Choose your PDF folders

Create `papers/` and add PDFs, or point `config.yaml` at your existing folders. Adjust the paths in this example.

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

**Optional JSON migration.** Existing JSON still works. After upgrading, run `rag-paper init-config --from-json ./config.json --path ./config.yaml` to export the effective settings. Existing files are never overwritten. The CLI discovers `config.yaml`, `config.yml` or `config.json` in the working directory. If several exist, pass `--config ./config.yaml` to each command or move the old file to a secure backup after verification.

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

## Upgrade an existing library

For installations with `paper_metadata.json`, Chroma and `index_manifest.json`, the migration **reuses body embeddings**. You can skip a full `index --force`. Changed abstracts may need a separate embedding.

### 1. Stop writers and back up the library

Stop MCP, scheduled imports and any other writers. Activate your existing virtual environment from the original project directory. These commands assume default paths. Include any separately configured metadata and database locations in the backup. Keep the original PDFs and folder layout available.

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

### 2. Update the package and preview migration

Verify the backup first. For a Git installation, preserve any local changes shown by `git status` before pulling the release. The commands below use your existing `config.json`. **Library migration does not require converting your configuration to YAML.** Update `--config` after switching to YAML.

```bash
git status --short
git pull --ff-only
python -m pip install --upgrade -e .
rag-paper library migrate --config ./config.json
```

Use the original working directory, Chroma collection, embedding model and file paths on a host that can read the PDFs. The preview compares each PDF's SHA-256 with its manifest entry. Inspect `eligible` and `skipped`. If you unexpectedly see zero eligible files, check paths and collection settings before continuing.

### 3. Apply and verify

```bash
rag-paper library migrate --apply --config ./config.json
rag-paper library audit --config ./config.json
rag-paper list-indexed-papers --compact --config ./config.json
```

| Result | Next step |
| --- | --- |
| `skipped` or a `legacy` row | Check for moved files, changed contents or missing manifest entries. Reindex individual files with `rag-paper index --file "papers/1706.03762.pdf" --force` if needed. |
| Nonempty `pending` | Check Ollama, disk space and database access. Run `rag-paper library retry` and audit again. |
| Nonzero `inconsistent_chunks` | Check unmigrated files and failed jobs. Refresh managed metadata with `rag-paper index --update-metadata-only`. |
| Nonempty `conflicts` | Verify titles, authors and identifiers against the first pages before merging records. |

Restart the server and refresh tool discovery. Future backups should include the entire data directory, including `<collection>.library.sqlite3` inside the Chroma directory. To roll back, stop writers, keep the migrated folder aside and restore the recorded Git revision, old configuration and matching data backup together.

## Connect an agent

Start the default Streamable HTTP server.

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

Merge these fields into your existing `mcp` object and restart. **Loopback is the default.** Older configurations bound to a non-loopback address need an explicit remote mode to start HTTP.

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
- **Legacy strings** like `- 192.168.1.35` inherit both global permissions, enabled by default. Use `- ip: 192.168.1.35` for read-only access. Restart the server and reconnect clients after changes.
- The server checks the TCP peer and ignores forwarded headers. Host must match the direct service address and port. Origin must be same-origin when present. Proxies and tunnels change the observed peer, so enforce access at their entry point too. IP rules cannot distinguish local processes. See [MCP transport security](https://modelcontextprotocol.io/specification/2025-11-25/basic/transports) and [Uvicorn proxy settings](https://uvicorn.dev/settings/).

### Bearer token setup

[Load the token](#load-the-token-on-the-server-and-clients) · [HTTPS certificates](#https-certificates) · [Codex](#codex) · [Claude Code](#claude-code) · [DeepSeek Harness Desktop](#deepseek-harness-desktop)

**Generate once and give every authorized client the same value.** Choose one command for a trusted terminal. [Python secrets](https://docs.python.org/3/library/secrets.html#secrets.token_urlsafe) generates a token from 32 random bytes. The result is visible on screen. Save it directly in a password manager, away from recordings, logs and chat. Use secure sharing to transfer it to WSL2 or other VMs.

| Platform | Generate a new token once or during rotation |
| --- | --- |
| Windows PowerShell with the project virtual environment active | `python -c "import secrets; print(secrets.token_urlsafe(32))"` |
| Linux / WSL2 | `python3 -c "import secrets; print(secrets.token_urlsafe(32))"` |
| macOS | `python3 -c "import secrets; print(secrets.token_urlsafe(32))"` |

#### Load the token on the server and clients

In each terminal that launches the server or an agent, run the command for its platform. Paste **the same token** at the hidden prompt without the `Bearer ` prefix. This keeps the value out of shell history.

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

**Server** — Merge this field into your existing `mcp` section. Use the variable name. Keep the token itself out of YAML, URLs and Git. The default `null` disables authentication. Once configured, a missing or empty value, spaces or characters outside printable ASCII prevent HTTP startup.

```yaml
mcp:
  bearer_token_env: RAG_PAPER_MCP_TOKEN
```

Run `rag-paper serve --transport streamable-http --config ./config.yaml` in the prepared server shell. For HTTPS, complete the next section first. Shell variables apply to the current process and future children. Inject secrets separately for Windows services, systemd, launchd, IDEs and desktop launchers. To rotate, update the server and every client, restart the server and reconnect.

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
| `403` / `421` | Check source IP and Origin for `403`, Host, port and listener address for `421` |

### Connect MCP clients

These examples use local HTTP with token authentication. Across machines, replace every sample URL with the actual HTTPS endpoint, e.g. `https://172.28.96.1:8765/mcp`. If tokens are disabled, use the unauthenticated configuration at the start of this guide.

#### Codex

```bash
codex mcp add rag-paper --url http://127.0.0.1:8765/mcp --bearer-token-env-var RAG_PAPER_MCP_TOKEN
codex mcp get rag-paper
```

Start Codex from that shell and check `/mcp`. [Codex MCP](https://developers.openai.com/codex/mcp/)

#### Claude Code

Use Bash or Zsh for this command. In Windows PowerShell, you can edit the project’s `.mcp.json` directly to avoid shell quoting differences.

```bash
claude mcp add-json --scope project rag-paper '{"type":"http","url":"http://127.0.0.1:8765/mcp","headers":{"Authorization":"Bearer ${RAG_PAPER_MCP_TOKEN}"}}'
claude mcp get rag-paper
```

Keep the outer single quotes so the project’s `.mcp.json` stores a variable reference. Approve the project server in Claude Code and check `/mcp`. [Claude Code MCP](https://code.claude.com/docs/en/mcp#environment-variable-expansion-in-mcpjson)

<details>
<summary>Windows or manual configuration · .mcp.json</summary>

Merge with the existing `mcpServers` entries and keep the variable reference.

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
dsh web --patch "$PWD/rag-paper.cordis.yml"
```

Stop the Web instance after testing. Merge the entry into `$DSH_HOME/cordis.patch.yml` for Desktop (all profiles), preserving existing entries. Make the environment variable or local credential available to the desktop process, quit fully, reopen Desktop and check `mcp__rag-paper__service_info`. GUI launches may not inherit terminal exports. [DSH MCP](https://github.com/deepseek-ai/deepseek-harness/blob/master/packages/mcp/mcp-client/README.md) · [Cordis](https://github.com/deepseek-ai/deepseek-harness/blob/master/docs/user/guide/mcp-memory.md)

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
| `indexing` | `metadata_path` | `D/paper_metadata.json` | Legacy paper metadata JSON path |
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
| `metadata_enrichment` | `providers`<br>`provider` | `[crossref, openalex]`<br>`crossref` | Query in providers order. Legacy provider sets priority only when providers is absent |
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
| `logging` | `level`<br>`json`<br>`stats_path` | `INFO`<br>`true`<br>`D/logs/retrieval_stats.jsonl` | Log level, JSON output and retrieval statistics path. Statistics may contain queries |

</details>

## CLI reference

| Task | Command |
| --- | --- |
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
