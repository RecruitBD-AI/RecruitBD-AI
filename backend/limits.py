import asyncio
from collections import OrderedDict
import ipaddress
import time

from fastapi import HTTPException
from starlette.responses import JSONResponse


def parse_trusted_networks(entries: tuple[str, ...]) -> tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...]:
    networks = []
    for entry in entries:
        try:
            networks.append(ipaddress.ip_network(entry.strip(), strict=False))
        except ValueError:
            continue
    return tuple(networks)


def is_trusted_ip(raw_ip: str, networks: tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...]) -> bool:
    if not networks:
        return False
    try:
        address = ipaddress.ip_address(raw_ip.strip())
    except ValueError:
        return False
    return any(address in network for network in networks)


def resolve_client_ip(scope: dict, trusted_networks: tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...]) -> str:
    peer = (scope.get("client") or ("unknown", 0))[0]
    if not trusted_networks or not is_trusted_ip(peer, trusted_networks):
        return peer
    headers = {k.lower(): v for k, v in scope.get("headers", ())}
    forwarded = headers.get(b"x-forwarded-for", b"").decode("latin-1", errors="ignore")
    if not forwarded:
        return peer
    hops = [part.strip() for part in forwarded.split(",") if part.strip()]
    # Walk from right to left and return the first hop that is not itself a trusted proxy.
    for hop in reversed(hops):
        if not is_trusted_ip(hop, trusted_networks):
            return hop
    return hops[0] if hops else peer


async def run_blocking(function, *args):
    """Retain the request slot until the thread finishes, even after cancellation."""
    task = asyncio.create_task(asyncio.to_thread(function, *args))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        try:
            await task
        finally:
            raise


def problem(code: str, message: str, status: int, headers: dict | None = None) -> JSONResponse:
    return JSONResponse({"error": {"code": code, "message": message}}, status_code=status, headers=headers)


class RequestLimits:
    """Single-worker limits apply before multipart parsing starts."""

    def __init__(self, app, settings):
        self.app, self.settings = app, settings
        parse_slots = 2 if getattr(settings, "parser_provider", "local") == "local" else 1
        self.slots = {
            "/parse-cv": asyncio.Semaphore(parse_slots),
            "/match-jobs": asyncio.Semaphore(1),
            "/advise-match": asyncio.Semaphore(2),
        }
        self.clients = OrderedDict()
        self.trusted_networks = parse_trusted_networks(getattr(settings, "trusted_proxies", ()))

    async def __call__(self, scope, receive, send):
        path = scope.get("path", "")
        if scope["type"] != "http" or scope.get("method") != "POST" or path not in self.slots:
            return await self.app(scope, receive, send)
        ip = resolve_client_ip(scope, self.trusted_networks)
        now = time.monotonic()
        capacity = self.settings.rate_per_minute
        credit, previous = self.clients.pop(ip, (float(capacity), now))
        credit = min(float(capacity), credit + (now - previous) * capacity / 60)
        self.clients[ip] = (credit - 1 if credit >= 1 else credit, now)
        while len(self.clients) > 10_000:
            self.clients.popitem(last=False)
        if credit < 1:
            return await problem(
                "RATE_LIMITED", "Too many requests. Please try again shortly.", 429, {"Retry-After": "3"}
            )(scope, receive, send)
        limit = self.settings.max_upload_bytes + 64 * 1024 if path == "/parse-cv" else 128 * 1024
        headers = dict(scope["headers"])
        try:
            declared = int(headers.get(b"content-length", b"0"))
        except ValueError:
            return await problem("INVALID_LENGTH", "Invalid request length.", 400)(scope, receive, send)
        if declared > limit or declared < 0:
            return await problem("PAYLOAD_TOO_LARGE", "The request exceeds the upload limit.", 413)(
                scope, receive, send
            )
        slot = self.slots[path]
        if slot.locked():
            return await problem(
                "SERVER_BUSY", "The service is busy. Please retry shortly.", 503, {"Retry-After": "1"}
            )(scope, receive, send)
        received = 0

        async def limited_receive():
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > limit:
                    raise HTTPException(413, "The request exceeds the upload limit.")
            return message

        async with slot:
            await self.app(scope, limited_receive, send)
