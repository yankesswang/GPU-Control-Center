"""Session and persistent connections to loopback-only model APIs on authenticated hosts."""
import selectors
import socket
import socketserver
import threading
import time

from .connections import DEFAULT_PORTS

IDLE_TIMEOUT_SECONDS = 120.0
_lock = threading.Lock()
_sessions = {}


def _shutdown_write(stream) -> None:
    try:
        if hasattr(stream, 'shutdown_write'):
            stream.shutdown_write()
        else:
            stream.shutdown(socket.SHUT_WR)
    except OSError:
        pass


class RuntimeHandler(socketserver.BaseRequestHandler):
    def handle(self):
        if not self.client_address or self.client_address[0] not in ('127.0.0.1', '::1'):
            return
        transport = self.server.transport
        idle_timeout = float(getattr(self.server, 'idle_timeout', IDLE_TIMEOUT_SECONDS))
        try:
            with transport.open_channel('direct-tcpip', ('127.0.0.1', self.server.port),
                                        self.client_address, timeout=3) as channel:
                channel.settimeout(10)
                self.request.settimeout(10)
                with selectors.DefaultSelector() as selector:
                    selector.register(self.request, selectors.EVENT_READ, data='client')
                    selector.register(channel, selectors.EVENT_READ, data='channel')
                    open_streams = {self.request, channel}
                    last_activity = time.monotonic()
                    while open_streams and transport.is_active():
                        events = selector.select(timeout=5.0)
                        if not events:
                            if time.monotonic() - last_activity >= idle_timeout:
                                return
                            continue
                        for key, _ in events:
                            source = key.fileobj
                            peer = channel if source is self.request else self.request
                            data = source.recv(65536)
                            if not data:
                                selector.unregister(source)
                                open_streams.discard(source)
                                _shutdown_write(peer)
                                last_activity = time.monotonic()
                                continue
                            peer.sendall(data)
                            last_activity = time.monotonic()
        except (OSError, EOFError):
            return


class Bridge(socketserver.ThreadingTCPServer):
    daemon_threads = True
    request_queue_size = 32

    def handle_error(self, request, client_address):
        # A stopped server or disabled SSH forwarding is reported by runtime probes.
        request.close()


def disconnect(host):
    with _lock:
        lease = _sessions.pop(host, None)
    if lease:
        _close(lease)


def active_transport(host):
    with _lock:
        lease = _sessions.get(host)
        if lease and lease[3] > time.monotonic() and lease[0].is_active():
            return lease[0]


def persistent(host):
    with _lock:
        lease = _sessions.get(host)
        return bool(lease and lease[3] == float('inf') and lease[0].is_active())


def attach(host, transport, resources, providers, *, remember=False, ports=None):
    expires = float('inf') if remember else time.monotonic() + 1800
    # Remote port per runtime; a runtime may serve on a non-default port.
    wanted = {name: (ports or {}).get(name, DEFAULT_PORTS[name]) for name in providers if name in DEFAULT_PORTS}
    if set(endpoints(host)) == set(providers):
        with _lock:
            current = _sessions.get(host)
            if current and {k: srv.port for k, srv in current[2].items()} == wanted and (
                current[0].get_username() == transport.get_username()) and (
                current[0].get_remote_server_key() == transport.get_remote_server_key()
            ):
                _sessions[host] = (*current[:3], max(current[3], expires))
                return
    servers = {}
    try:
        for name, port in wanted.items():
            server = Bridge(('127.0.0.1', 0), RuntimeHandler)
            server.port = port
            server.transport = transport
            servers[name] = server
            threading.Thread(target=server.serve_forever, args=(.1,), daemon=True).start()
        transport.set_keepalive(30)
        lease = (transport, resources.pop_all(), servers, expires)
        with _lock:
            previous = _sessions.get(host)
            _sessions[host] = lease
        if previous:
            _close(previous)
    except Exception:
        for server in servers.values():
            try:
                server.shutdown()
            except Exception:
                pass
            server.server_close()
        raise


def _close(lease):
    lease[1].close()
    for server in lease[2].values():
        server.shutdown()
        server.server_close()


def endpoints(host):
    with _lock:
        lease = _sessions.get(host)
        if not lease:
            return {}
        if lease[0].is_active() and time.monotonic() < lease[3]:
            return {key: f'http://127.0.0.1:{srv.server_address[1]}' for key, srv in lease[2].items()}
        del _sessions[host]
    _close(lease)
    return {}


def close_unused(hosts):
    with _lock:
        stale = [_sessions.pop(key) for key in set(_sessions) - hosts]
    for lease in stale:
        _close(lease)
