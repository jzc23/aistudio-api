"""Direct HTTP streaming and non-streaming transport layer.

Provides high-performance, browserless HTTP communication with Google AI Studio
using connection pooling and chunk streaming.
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import math
import os
import socket
import struct
import time
import uuid
from collections.abc import AsyncGenerator
from typing import TypedDict

import anyio
import httpcore
import httpx

from aistudio_api.config import settings
from aistudio_api.domain.errors import TransportError
from aistudio_api.infrastructure.account.cookie_parser import (
    apply_set_cookies,
    calculate_sapisid_hash,
    filter_minimal_cookies,
    get_cookie_id_from_meta,
    get_tier_header_value,
    load_cookies_from_auth_file,
)
from aistudio_api.infrastructure.gateway.headers import (
    merge_header_case_insensitive,
)
from aistudio_api.infrastructure.utils.logger import get_logger
from aistudio_api.infrastructure.utils.request_diagnostics import (
    log_request_event,
    request_diagnostic_id,
)

logger = get_logger("transport")

# 这些头由本层重新计算或由 httpx 自行填充，必须整条剔除后再重建。
_DROPPED_HEADER_NAMES = frozenset(
    {
        "host",
        "content-length",
        "authorization",
        "x-goog-authuser",
        "x-aistudio-g1-tier",
    }
)

# 上游长思考/长工具调用无数据时，周期性发送端到端 HTTP/2 PING 帧（穿透代理与 NAT），
# 防止中间代理或 Google GFE 在 60s~120s 静默期强制断连导致 502。
# 间隔可用 AISTUDIO_UPSTREAM_H2_PING_INTERVAL_SECONDS 调整（5..240，越界回退默认）。
# PING 只维持 HTTP/2 空闲连接，不会延长 Google 服务端的固定请求寿命。
_h2_ping_installed = False
_h2_pings_sent = 0
_h2_acks_received = 0
_h2_last_error: str | None = None


def _configured_ping_interval() -> float:
    global _h2_last_error
    interval = os.environ.get("AISTUDIO_UPSTREAM_H2_PING_INTERVAL_SECONDS", "25")
    try:
        parsed = float(interval)
        if math.isfinite(parsed) and 5.0 <= parsed <= 240.0:
            return parsed
    except ValueError:
        pass
    _h2_last_error = "Invalid HTTP/2 PING interval; using 25 seconds (range: 5..240)"
    logger.warning("%s", _h2_last_error)
    return 25.0


H2_PING_INTERVAL_SECONDS = _configured_ping_interval()


class UpstreamKeepaliveStatus(TypedDict):
    enabled: bool
    installed: bool
    interval_seconds: float
    pings_sent: int
    acks_received: int
    last_error: str | None


def get_upstream_keepalive_status() -> UpstreamKeepaliveStatus:
    """Process-local protocol counters, without request or credential details."""
    return {
        "enabled": True,
        "installed": _h2_ping_installed,
        "interval_seconds": H2_PING_INTERVAL_SECONDS,
        "pings_sent": _h2_pings_sent,
        "acks_received": _h2_acks_received,
        "last_error": _h2_last_error,
    }


def _build_keepalive_socket_options() -> list[tuple[int, int, int]]:
    """Build portable TCP SO_KEEPALIVE socket options for long-lived streams."""
    opts: list[tuple[int, int, int]] = [(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)]
    keepidle = getattr(socket, "TCP_KEEPIDLE", None) or getattr(
        socket, "TCP_KEEPALIVE", None
    )
    if isinstance(keepidle, int):
        opts.append((socket.IPPROTO_TCP, keepidle, 30))
    keepintvl = getattr(socket, "TCP_KEEPINTVL", None)
    if isinstance(keepintvl, int):
        opts.append((socket.IPPROTO_TCP, keepintvl, 10))
    keepcnt = getattr(socket, "TCP_KEEPCNT", None)
    if isinstance(keepcnt, int):
        opts.append((socket.IPPROTO_TCP, keepcnt, 6))
    return opts


def _install_http2_ping_keepalive() -> None:
    """Install RFC 9113 HTTP/2 PING keepalive into httpcore.AsyncHTTP2Connection.

    httpcore uses hyper-h2 but never emits HTTP/2 PING frames during long silent
    reads (such as deep thinking or large buffered tool calls >120s), causing
    proxies, NATs, and Google GFE to drop idle tunnels with RemoteProtocolError.
    Slicing network reads at H2_PING_INTERVAL_SECONDS and sending a PING frame
    through the TLS stream under `_write_lock` resets application-layer idle
    timers end-to-end without background tasks or thread-safety hazards.

    另配套每流读超时（_receive_stream_event 包装）:PING ACK 与其他流的控制帧会让
    `_read_incoming_data` 的整体读截止形同虚设(ACK 持续到达 → data 非空 → 循环
    返回,deadline 只在切片超时分支检查),挂死流永不超时且取消的流可能毒化同连接
    的多路复用请求;每流 deadline 覆盖控制帧与锁等待,保证业务读超时仍然生效。
    """
    global _h2_last_error, _h2_ping_installed
    if _h2_ping_installed:
        return
    try:
        import h2.config
        import h2.connection
        import h2.events
        from httpcore._async import http2 as hc_http2

        conn_cls = hc_http2.AsyncHTTP2Connection
        if getattr(conn_cls, "_aistudio_h2_ping_installed", False):
            _h2_ping_installed = True
            return
        # Private hooks must retain their contract. Fail open with the original
        # httpcore implementation if a dependency upgrade changes that contract.
        for method, parameters in (
            (conn_cls._read_incoming_data, ["self", "request"]),
            (conn_cls._receive_stream_event, ["self", "request", "stream_id"]),
        ):
            if list(inspect.signature(method).parameters) != parameters:
                raise RuntimeError("Unsupported httpcore HTTP/2 hook signature")
        # Exercise PING encoding/ACK decoding before altering any method.
        client = h2.connection.H2Connection()
        server = h2.connection.H2Connection(
            config=h2.config.H2Configuration(client_side=False)
        )
        client.initiate_connection()
        server.initiate_connection()
        server.receive_data(client.data_to_send())
        client.receive_data(server.data_to_send())
        client.ping(b"aistudio")
        server.receive_data(client.data_to_send())
        if not any(
            isinstance(event, h2.events.PingAckReceived)
            for event in client.receive_data(server.data_to_send())
        ):
            raise RuntimeError("HTTP/2 PING self-test failed")
    except Exception as exc:
        _h2_last_error = f"HTTP/2 keepalive unavailable ({type(exc).__name__})"
        logger.warning("%s; using original httpcore transport", _h2_last_error)
        return

    original_receive_stream_event = conn_cls._receive_stream_event

    async def _receive_stream_event_with_deadline(
        self: object,
        request: httpcore.Request,
        stream_id: int,
    ) -> object:
        global _h2_last_error
        read_timeout = request.extensions.get("timeout", {}).get("read")
        try:
            # Cancellation releases _read_lock without setting _read_exception.
            # A timed-out stream must not poison another multiplexed request.
            with anyio.fail_after(read_timeout):
                return await original_receive_stream_event(self, request, stream_id)
        except TimeoutError as exc:
            _h2_last_error = "HTTP/2 response data read timeout"
            raise httpcore.ReadTimeout(
                "Timed out waiting for HTTP/2 response data"
            ) from exc

    async def _read_incoming_data_with_ping(
        self: object, request: httpcore.Request
    ) -> list[object]:
        global _h2_acks_received, _h2_last_error, _h2_pings_sent
        timeouts = request.extensions.get("timeout", {})
        total_timeout = timeouts.get("read", None)
        write_timeout = timeouts.get("write", 30.0)

        read_exc = getattr(self, "_read_exception", None)
        if read_exc is not None:
            raise read_exc

        deadline = (
            time.monotonic() + float(total_timeout)
            if total_timeout is not None
            else None
        )
        ping_seq = int(getattr(self, "_aistudio_ping_seq", 0))

        try:
            while True:
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise httpcore.ReadTimeout("Timed out reading HTTP/2 stream")
                    slice_timeout: float | None = min(
                        remaining, H2_PING_INTERVAL_SECONDS
                    )
                else:
                    slice_timeout = H2_PING_INTERVAL_SECONDS

                try:
                    data = await self._network_stream.read(  # type: ignore[attr-defined]
                        self.READ_NUM_BYTES,  # type: ignore[attr-defined]
                        slice_timeout,
                    )
                except httpcore.ReadTimeout:
                    if deadline is not None and time.monotonic() >= deadline:
                        raise
                    if (
                        getattr(self, "_connection_terminated", None) is not None
                        or getattr(self, "_write_exception", None) is not None
                    ):
                        raise
                    ping_seq += 1
                    self._aistudio_ping_seq = ping_seq  # type: ignore[attr-defined]
                    opaque = struct.pack("!Q", ping_seq & 0xFFFFFFFFFFFFFFFF)
                    async with self._write_lock:  # type: ignore[attr-defined]
                        self._h2_state.ping(opaque)  # type: ignore[attr-defined]
                        outgoing = self._h2_state.data_to_send()  # type: ignore[attr-defined]
                        if outgoing:
                            await self._network_stream.write(  # type: ignore[attr-defined]
                                outgoing, write_timeout
                            )
                            _h2_pings_sent += 1
                    continue

                if data == b"":
                    raise httpcore.RemoteProtocolError("Server disconnected")
                break
        except Exception as exc:
            _h2_last_error = f"HTTP/2 read failed ({type(exc).__name__})"
            self._read_exception = exc  # type: ignore[attr-defined]
            self._connection_error = True  # type: ignore[attr-defined]
            raise exc

        events = list(self._h2_state.receive_data(data))  # type: ignore[attr-defined]
        _h2_acks_received += sum(
            isinstance(event, h2.events.PingAckReceived) for event in events
        )
        return events

    conn_cls._read_incoming_data = _read_incoming_data_with_ping  # type: ignore[method-assign]
    conn_cls._receive_stream_event = _receive_stream_event_with_deadline  # type: ignore[method-assign]
    conn_cls._aistudio_h2_ping_installed = True
    _h2_ping_installed = True


def _get_auth_cookies(auth_file: str | None = None) -> dict[str, str] | None:
    """Read credentials from the bound auth_file or active account."""
    if auth_file:
        cookies = load_cookies_from_auth_file(auth_file)
        if cookies:
            return cookies
    try:
        from aistudio_api.infrastructure.account.account_store import AccountStore

        store = AccountStore()
        active = store.get_active_account()
        if not active:
            return None
        auth_path = store.get_auth_path_optional(active.id, require_exists=True)
        if auth_path:
            cookies = load_cookies_from_auth_file(auth_path)
            if cookies:
                return cookies
    except Exception:
        pass
    return None


def _get_active_account_tier() -> str:
    """Read active account's subscription tier."""
    try:
        from aistudio_api.infrastructure.account.account_store import AccountStore

        store = AccountStore()
        active = store.get_active_account()
        if active and getattr(active, "tier", None):
            return str(active.tier)
    except Exception:
        pass
    return "Free"


def _sync_response_cookies(
    resp: httpx.Response,
    auth_file: str | None = None,
    cookies: dict[str, str] | None = None,
    expected_cookie_id: str | None = None,
) -> None:
    """捕获上游响应中的 Set-Cookie 并同步回内存与 AccountStore。"""
    set_cookies = resp.headers.get_list("set-cookie")
    if not set_cookies:
        return
    target_map = (
        cookies if cookies is not None else (_get_auth_cookies(auth_file) or {})
    )
    if not target_map:
        return
    updated = apply_set_cookies(target_map, set_cookies)
    if not updated:
        return
    logger.debug("捕获上游 Set-Cookie 更新: %s", updated)
    try:
        from aistudio_api.infrastructure.account.account_store import AccountStore

        AccountStore().update_account_cookies(
            auth_file=auth_file,
            new_cookies=target_map,
            expected_cookie_id=expected_cookie_id,
        )
    except Exception as e:
        logger.debug("持久化 Set-Cookie 失败: %s", e)


async def _ensure_authorization_header(
    headers: dict[str, str],
    auth_user: str = "0",
    tier: str | None = None,
    auth_file: str | None = None,
    cookies: dict[str, str] | None = None,
) -> dict[str, str]:
    """Ensure SAPISIDHASH Authorization, X-Goog-AuthUser, and X-AIStudio-G1-Tier are set."""
    incoming_auth = ""
    for k, v in headers.items():
        if k.lower() == "authorization" and v:
            incoming_auth = str(v)
            break

    # 大小写不敏感累积：HTTP/2 会把同名头压成同一个名字，若字典里残留仅大小写不同的
    # 两个键（如 -bin 与 -Bin），httpx 会把两条都发出去并触发上游 403。
    clean_headers: dict[str, str] = {}
    for k, v in headers.items():
        if k.lower() in _DROPPED_HEADER_NAMES:
            continue
        merge_header_case_insensitive(clean_headers, str(k), str(v))
    merge_header_case_insensitive(
        clean_headers, "X-Goog-AuthUser", str(auth_user or "0")
    )
    effective_tier = tier if tier is not None else _get_active_account_tier()
    tier_header = get_tier_header_value(effective_tier)
    if tier_header:
        merge_header_case_insensitive(clean_headers, "X-AIStudio-G1-Tier", tier_header)

    raw_cookie_dict = cookies or _get_auth_cookies(auth_file)
    cookie_dict = filter_minimal_cookies(raw_cookie_dict) if raw_cookie_dict else None

    if cookie_dict:
        fresh_auth = calculate_sapisid_hash(cookie_dict)
        if fresh_auth:
            merge_header_case_insensitive(clean_headers, "Authorization", fresh_auth)
        elif incoming_auth:
            merge_header_case_insensitive(clean_headers, "Authorization", incoming_auth)
        merge_header_case_insensitive(
            clean_headers,
            "Cookie",
            "; ".join(f"{k}={v}" for k, v in cookie_dict.items() if v),
        )
    elif incoming_auth:
        merge_header_case_insensitive(clean_headers, "Authorization", incoming_auth)

    return clean_headers


class HTTPStreamTransport:
    """Direct HTTP streaming and non-streaming transport layer."""

    def __init__(
        self,
        proxy_url: str | None = None,
        read_timeout: float | None = None,
    ) -> None:
        self.proxy_url = proxy_url or settings.proxy_url
        # 上游流式读超时:ATG 合成通道在整篇长文生成期间上游可能长时间不吐
        # 字节(下游已有 SSE 心跳保活,上游静默是合法状态),默认 600s,
        # 可用 AISTUDIO_UPSTREAM_READ_TIMEOUT 环境变量覆盖(上游 19fe769 用 900s)。
        if read_timeout is None:
            try:
                read_timeout = float(os.environ.get("AISTUDIO_UPSTREAM_READ_TIMEOUT", "600"))
            except ValueError:
                read_timeout = 600.0
        self.read_timeout = read_timeout
        self._client: httpx.AsyncClient | None = None
        self._inflight: dict[int, int] = {}
        self._stale_clients: dict[int, httpx.AsyncClient] = {}

    async def close(self) -> None:
        client = self._client
        self._client = None
        stale = list(self._stale_clients.values())
        self._stale_clients.clear()
        self._inflight.clear()
        if client is not None and not client.is_closed:
            await client.aclose()
        for old in stale:
            if old is not client and not old.is_closed:
                with contextlib.suppress(Exception):
                    await old.aclose()

    def _acquire_inflight(self, client: httpx.AsyncClient) -> None:
        cid = id(client)
        self._inflight[cid] = self._inflight.get(cid, 0) + 1

    async def _release_inflight(self, client: httpx.AsyncClient) -> None:
        cid = id(client)
        remaining = self._inflight.get(cid, 1) - 1
        if remaining <= 0:
            self._inflight.pop(cid, None)
            stale = self._stale_clients.pop(cid, None)
            if stale is not None and not stale.is_closed:
                with contextlib.suppress(Exception):
                    await stale.aclose()
        else:
            self._inflight[cid] = remaining

    async def _reset_stale_client(self, client: httpx.AsyncClient) -> None:
        """Detach a real pooled transport client after connection-level failure; close once in-flight requests drain."""
        transport = getattr(client, "_transport", None)
        if not isinstance(transport, httpx.AsyncHTTPTransport):
            return
        if self._client is client:
            self._client = None
        cid = id(client)
        if self._inflight.get(cid, 0) > 1:
            self._stale_clients[cid] = client
            return
        self._stale_clients.pop(cid, None)
        if not client.is_closed:
            with contextlib.suppress(Exception):
                await client.aclose()

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            # 不设总超时(timeout=None):长流式生成合法地超过任何整段上限;
            # 读超时独立可调,connect/write/pool 用短值快速暴露网络问题
            _install_http2_ping_keepalive()
            transport = httpx.AsyncHTTPTransport(
                proxy=self.proxy_url,
                http2=True,
                limits=httpx.Limits(
                    max_keepalive_connections=20,
                    max_connections=50,
                    keepalive_expiry=60.0,
                ),
                socket_options=_build_keepalive_socket_options(),
            )
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(
                    timeout=None,
                    connect=20.0,
                    read=self.read_timeout,
                    write=60.0,
                    pool=20.0,
                ),
                transport=transport,
            )
        return self._client

    async def send_request(
        self,
        *,
        url: str,
        headers: dict[str, str],
        body: str,
        auth_user: str = "0",
        tier: str | None = None,
        auth_file: str | None = None,
        cookies: dict[str, str] | None = None,
        expected_cookie_id: str | None = None,
    ) -> tuple[int, bytes]:
        """Execute non-streaming HTTP request directly."""
        t0 = time.perf_counter()
        if request_diagnostic_id.get() is None:
            request_diagnostic_id.set(uuid.uuid4().hex[:16])
        log_request_event("upstream_start", read_timeout_s=self.read_timeout)
        # 必须在网络等待前捕获 Cookie 与代际，不能用响应到达后的新凭据回填。
        request_cookies = (
            cookies if cookies is not None else (_get_auth_cookies(auth_file) or {})
        )
        cookie_id = (
            expected_cookie_id
            if expected_cookie_id is not None
            else get_cookie_id_from_meta(auth_file)
        )
        clean_headers = await _ensure_authorization_header(
            headers,
            auth_user=auth_user,
            tier=tier,
            auth_file=auth_file,
            cookies=request_cookies,
        )
        logger.debug(
            "发送请求: url=%s, body_len=%d, u/%s",
            url,
            len(body),
            auth_user,
        )

        client = await self._get_client()
        self._acquire_inflight(client)
        try:
            resp = await client.post(
                url,
                headers=clean_headers,
                content=body.encode("utf-8", errors="replace"),
            )
            _sync_response_cookies(
                resp,
                auth_file=auth_file,
                cookies=request_cookies,
                expected_cookie_id=cookie_id,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000
            log_request_event(
                "upstream_headers",
                status_code=resp.status_code,
                elapsed_ms=round(elapsed_ms, 2),
            )
            log_request_event(
                "upstream_end",
                reason="complete",
                status_code=resp.status_code,
                elapsed_ms=round(elapsed_ms, 2),
                received_bytes=len(resp.content),
            )
            logger.debug(
                "请求完成: status=%d, 耗时=%.1fms, 响应长度=%d",
                resp.status_code,
                elapsed_ms,
                len(resp.content),
            )
            return resp.status_code, resp.content
        except asyncio.CancelledError:
            log_request_event("upstream_cancelled")
            raise
        except Exception as exc:
            log_request_event(
                "upstream_error",
                exception_type=type(exc).__name__,
                errno=getattr(exc, "errno", None),
            )
            err_detail = (
                f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
            )
            if isinstance(
                exc,
                (
                    httpx.ConnectTimeout,
                    httpx.ConnectError,
                    httpx.PoolTimeout,
                    httpx.RemoteProtocolError,
                ),
            ):
                await self._reset_stale_client(client)
            logger.error(
                "HTTP 请求失败: url=%s, proxy=%s, error=%s",
                url,
                self.proxy_url or "none",
                err_detail,
            )
            raise TransportError(f"HTTP request failed: {err_detail}") from exc
        finally:
            await self._release_inflight(client)

    async def send_streaming_request(
        self,
        *,
        url: str,
        headers: dict[str, str],
        body: str,
        auth_user: str = "0",
        tier: str | None = None,
        auth_file: str | None = None,
        cookies: dict[str, str] | None = None,
        expected_cookie_id: str | None = None,
    ) -> AsyncGenerator[tuple[str, object], None]:
        """Stream HTTP response chunks directly."""
        started = time.perf_counter()
        received_bytes = 0
        received_chunks = 0
        last_byte_at: float | None = None
        outcome = "closed"
        if request_diagnostic_id.get() is None:
            request_diagnostic_id.set(uuid.uuid4().hex[:16])
        log_request_event("upstream_start", read_timeout_s=self.read_timeout)
        # 必须在网络等待前捕获 Cookie 与代际，不能用响应到达后的新凭据回填。
        request_cookies = (
            cookies if cookies is not None else (_get_auth_cookies(auth_file) or {})
        )
        cookie_id = (
            expected_cookie_id
            if expected_cookie_id is not None
            else get_cookie_id_from_meta(auth_file)
        )
        clean_headers = await _ensure_authorization_header(
            headers,
            auth_user=auth_user,
            tier=tier,
            auth_file=auth_file,
            cookies=request_cookies,
        )
        logger.debug("建立流式请求: url=%s, u/%s", url, auth_user)

        client = await self._get_client()
        self._acquire_inflight(client)

        resp = None
        try:
            req = client.build_request(
                "POST",
                url,
                headers=clean_headers,
                content=body.encode("utf-8", errors="replace"),
            )
            resp = await client.send(req, stream=True)
            _sync_response_cookies(
                resp,
                auth_file=auth_file,
                cookies=request_cookies,
                expected_cookie_id=cookie_id,
            )
            log_request_event(
                "upstream_headers",
                status_code=resp.status_code,
                elapsed_ms=round((time.perf_counter() - started) * 1000, 2),
            )
            yield ("status", resp.status_code)

            if resp.status_code != 200:
                err_body = await resp.aread()
                received_bytes += len(err_body)
                last_byte_at = time.perf_counter()
                outcome = "http_error"
                yield ("chunk", err_body)
                return

            async for chunk in resp.aiter_bytes():
                if chunk:
                    last_byte_at = time.perf_counter()
                    received_bytes += len(chunk)
                    received_chunks += 1
                    if received_chunks == 1:
                        log_request_event(
                            "upstream_first_byte",
                            elapsed_ms=round((last_byte_at - started) * 1000, 2),
                        )
                    yield ("chunk", chunk)

            outcome = "complete"
        except asyncio.CancelledError:
            outcome = "cancelled"
            log_request_event("upstream_cancelled")
            raise
        except GeneratorExit:
            outcome = "iterator_closed"
            log_request_event("upstream_iterator_closed")
            raise
        except Exception as exc:
            outcome = "error"
            log_request_event(
                "upstream_error",
                exception_type=type(exc).__name__,
                errno=getattr(exc, "errno", None),
            )
            err_detail = (
                f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
            )
            if isinstance(
                exc,
                (
                    httpx.ConnectTimeout,
                    httpx.ConnectError,
                    httpx.PoolTimeout,
                    httpx.RemoteProtocolError,
                ),
            ):
                await self._reset_stale_client(client)
            logger.warning(
                "流式传输异常 (proxy=%s): %s",
                self.proxy_url or "none",
                err_detail,
            )
            yield ("error", err_detail)
        finally:
            # 屏蔽外部取消:客户端断开/任务取消时仍必须确定性地释放上游响应,
            # 否则连接池泄漏(inflight 永不归还)。
            with anyio.CancelScope(shield=True):
                try:
                    if resp is not None:
                        await resp.aclose()
                finally:
                    await self._release_inflight(client)
            ended = time.perf_counter()
            log_request_event(
                "upstream_end",
                reason=outcome,
                elapsed_ms=round((ended - started) * 1000, 2),
                received_bytes=received_bytes,
                received_chunks=received_chunks,
                last_byte_age_ms=(
                    round((ended - last_byte_at) * 1000, 2)
                    if last_byte_at is not None
                    else None
                ),
            )
