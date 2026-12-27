"""Admission policy for direct MCP HTTP and SSE connections."""

from __future__ import annotations

import os
import secrets
import time
from collections.abc import Callable
from contextlib import AsyncExitStack, asynccontextmanager
from ipaddress import IPv4Address, IPv6Address, ip_address, ip_network
from typing import NamedTuple

import uvicorn
from mcp.server.fastmcp import FastMCP
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from starlette.applications import Starlette
from starlette.datastructures import Headers
from starlette.responses import PlainTextResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from rag_paper.config import McpConfig
from rag_paper.logging import logger

LAN_NETWORKS = tuple(
    ip_network(net) for net in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "fc00::/7")
)


def address(value: str) -> IPv4Address | IPv6Address:
    ip = ip_address(value)
    if isinstance(ip, IPv6Address) and ip.ipv4_mapped is not None:
        return ip.ipv4_mapped
    return ip


class Permissions(NamedTuple):
    pdf: bool
    edits: bool


class AccessPolicy:
    def __init__(self, config: McpConfig):
        self.mode = config.access_mode
        self.port = config.port
        self.host = config.host
        self.scheme = "https" if config.tls_certfile else "http"
        if self.host != "localhost":
            try:
                binding = ip_address(self.host)
            except ValueError as exc:
                raise ValueError("mcp.host must be localhost or a literal IP address") from exc
            self.host = str(binding)
            if self.mode == "loopback" and not binding.is_loopback:
                raise ValueError("loopback mode requires a loopback mcp.host")
        if (self.mode == "allowlist") != bool(config.allowed_ips):
            raise ValueError("Set a nonempty mcp.allowed_ips only in allowlist mode")
        self.defaults = Permissions(config.allow_pdf, config.allow_edits)
        rules = {}
        for entry in config.allowed_ips:
            legacy = isinstance(entry, str)
            net = ip_network(entry if legacy else entry.ip, strict=True)
            if net.version == 6 and net.network_address.ipv4_mapped is not None:
                net = ip_network((net.network_address.ipv4_mapped, net.prefixlen - 96))
            if net.prefixlen == 0:
                raise ValueError("A catch-all /0 is not an IP allowlist")
            if net in rules:
                raise ValueError(f"Duplicate IP rule: {net}")
            rules[net] = (
                self.defaults
                if legacy
                else Permissions(
                    config.allow_pdf and entry.allow_pdf, config.allow_edits and entry.allow_edits
                )
            )
        self.rules = sorted(rules.items(), key=lambda rule: -rule[0].prefixlen)
        if bool(config.tls_certfile) != bool(config.tls_keyfile):
            raise ValueError("Configure mcp.tls_certfile and mcp.tls_keyfile together")
        self._token = None
        if config.bearer_token_env:
            value = os.environ.get(config.bearer_token_env, "")
            if not value or not value.isascii() or not value.isprintable() or " " in value:
                name = config.bearer_token_env
                message = (
                    f"{name} is empty or unset. Set it to your access token."
                    if not value
                    else f"{name} must contain only printable ASCII characters without spaces."
                )
                if self.mode == "loopback":
                    message += " To disable authentication for this local session, add --no-bearer."
                raise ValueError(message)
            self._token = value.encode("ascii")

    def permissions(self, peer: str) -> Permissions | None:
        try:
            ip = address(peer)
        except ValueError:
            return None
        if self.mode == "allowlist":
            return next((grant for net, grant in self.rules if ip in net), None)
        if ip.is_loopback or (self.mode == "lan" and any(ip in net for net in LAN_NETWORKS)):
            return self.defaults
        return None

    def allows(self, peer: str) -> bool:
        return self.permissions(peer) is not None

    def authorities(self, scope: Scope) -> set[str]:
        # A wildcard listener accepts only the actual local socket address as Host.
        host = self.host
        if host in ("0.0.0.0", "::"):
            server = scope.get("server")
            if not server:
                return set()
            host = server[0]
        try:
            ip = address("127.0.0.1" if host == "localhost" else host)
        except ValueError:
            return set()
        return self.authorities_for_ip(ip, self.port, self.scheme)

    @staticmethod
    def authorities_for_ip(ip: IPv4Address | IPv6Address, port: int, scheme: str) -> set[str]:
        names = {"localhost", "127.0.0.1", "[::1]"} if ip.is_loopback else set()
        names.add(f"[{ip}]" if ip.version == 6 else str(ip))
        allowed = {f"{name}:{port}" for name in names}
        if port == (443 if scheme == "https" else 80):
            allowed.update(names)
        return allowed

    def authorize(self, scope: Scope) -> PlainTextResponse | Permissions:
        client = scope.get("client")
        grant = self.permissions(client[0]) if client else None
        if grant is None:
            return PlainTextResponse("Forbidden", status_code=403)
        headers = Headers(scope=scope)
        hosts = headers.getlist("host")
        if len(hosts) != 1 or hosts[0].lower() not in self.authorities(scope):
            return PlainTextResponse("Invalid Host", status_code=421)
        origins = headers.getlist("origin")
        if origins and (
            len(origins) != 1 or origins[0].lower() != f"{self.scheme}://{hosts[0].lower()}"
        ):
            return PlainTextResponse("Invalid Origin", status_code=403)
        if self._token is not None:
            auth = headers.getlist("authorization")
            scheme, _, token = auth[0].partition(" ") if len(auth) == 1 else ("", "", "")
            if scheme.lower() != "bearer" or not secrets.compare_digest(
                token.encode("latin-1"), self._token
            ):
                return PlainTextResponse(
                    "Unauthorized", status_code=401, headers={"WWW-Authenticate": "Bearer"}
                )
        return grant


class SessionLimits:
    """Bound stateful HTTP sessions per permission group, after authorization."""

    def __init__(self, app: ASGIApp, manager: StreamableHTTPSessionManager, limit: int):
        self.app = app
        self.manager = manager
        self.limit = limit
        self.pending = 0

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        session = Headers(scope=scope).get("mcp-session-id")
        # MCP 1.28.1 leaves terminated transports in these maps after DELETE.
        # Keep private SDK access here and test both DELETE and idle expiry.
        transports = self.manager._server_instances
        if session is None:
            if len(transports) + self.pending >= self.limit:
                await PlainTextResponse("Session limit reached", status_code=503)(
                    scope, receive, send
                )
                return
            self.pending += 1
        try:
            await self.app(scope, receive, send)
        finally:
            if session is None:
                self.pending -= 1
            else:
                transport = transports.get(session)
                if transport is not None and transport.is_terminated:
                    transports.pop(session, None)
                    self.manager._session_owners.pop(session, None)


class NetworkGuard:
    def __init__(self, app: ASGIApp, policy: AccessPolicy, apps: dict[Permissions, Starlette]):
        self.apps = apps
        self.app = app
        self.policy = policy

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            grant = self.policy.authorize(scope)
            if isinstance(grant, PlainTextResponse):
                await grant(scope, receive, send)
                return
            await self.apps[grant](scope, receive, send)
            return
        await self.app(scope, receive, send)


class PaperMCP(FastMCP):
    """Apply the same checks to every route, including SSE's separate POST endpoint."""

    def __init__(self, config: McpConfig, instructions: str):
        super().__init__("rag-paper", host=config.host, port=config.port, instructions=instructions)
        self.variant: Callable[[Permissions], PaperMCP] | None = None
        self.network_config = config.model_copy(deep=True)
        # FastMCP's loopback defaults only list HTTP origins.
        security = self.settings.transport_security
        if security:
            scheme = "https" if config.tls_certfile else "http"
            # Include authorities without a port when using HTTP(S)'s default port.
            authorities = AccessPolicy.authorities_for_ip(
                address("127.0.0.1" if config.host == "localhost" else config.host),
                config.port,
                scheme,
            )
            security.allowed_hosts = sorted(authorities)
            security.allowed_origins = [f"{scheme}://{name}" for name in security.allowed_hosts]

    async def call_tool(self, name, arguments):
        started = time.monotonic()
        try:
            result = await super().call_tool(name, arguments)
        except Exception as exc:
            logger.warning(
                "mcp.tool_failed",
                tool=name,
                error=type(exc).__name__,
                duration_ms=round((time.monotonic() - started) * 1000),
            )
            raise
        logger.info(
            "mcp.tool_complete", tool=name, duration_ms=round((time.monotonic() - started) * 1000)
        )
        return result

    def _guarded_app(self, build: Callable[[PaperMCP], Starlette]) -> Starlette:
        policy = AccessPolicy(self.network_config)
        # Separate SDK registries and session stores prevent an SSE POST or HTTP
        # session ID from crossing permission boundaries. At most four variants.
        apps = {}
        for grant in {g for _, g in policy.rules} or {policy.defaults}:
            server = self
            if grant != policy.defaults:
                if self.variant is None:
                    raise ValueError("Restricted MCP registrations are required")
                server = self.variant(grant)
            apps[grant] = build(server)

        @asynccontextmanager
        async def lifespan(_app):
            async with AsyncExitStack() as stack:
                for child in apps.values():
                    await stack.enter_async_context(child.router.lifespan_context(child))
                yield

        app = Starlette(lifespan=lifespan)
        app.add_middleware(NetworkGuard, policy=policy, apps=apps)
        return app

    def streamable_http_app(self) -> Starlette:
        def build(server: PaperMCP) -> Starlette:
            app = FastMCP.streamable_http_app(server)
            manager = server.session_manager
            manager.session_idle_timeout = self.network_config.session_idle_seconds
            app.add_middleware(
                SessionLimits, manager=manager, limit=self.network_config.max_sessions
            )
            return app

        return self._guarded_app(build)

    def sse_app(self, mount_path: str | None = None) -> Starlette:
        return self._guarded_app(lambda server: FastMCP.sse_app(server, mount_path))

    async def _serve(self, app: Starlette) -> None:
        cfg = self.network_config
        # Use the actual TCP peer. Forwarded headers must never select the client's ACL.
        settings = uvicorn.Config(
            app,
            host=cfg.host,
            port=cfg.port,
            proxy_headers=False,
            ssl_certfile=cfg.tls_certfile,
            ssl_keyfile=cfg.tls_keyfile,
            log_config=None,
            ws="none",
        )
        await uvicorn.Server(settings).serve()

    async def run_streamable_http_async(self) -> None:
        await self._serve(self.streamable_http_app())

    async def run_sse_async(self, mount_path: str | None = None) -> None:
        await self._serve(self.sse_app(mount_path))
