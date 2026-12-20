"""Session and persistent connections to loopback-only model APIs on authenticated hosts."""
import select
import socketserver
import threading
import time

from .connections import DEFAULT_PORTS

_lock = threading.Lock()
_sessions = {}


class RuntimeHandler(socketserver.BaseRequestHandler):
    def handle(self):
        transport = self.server.transport
        try:
            with transport.open_channel('direct-tcpip', ('127.0.0.1', self.server.port),
                                        self.client_address, timeout=3) as channel:
                channel.settimeout(10)
                self.request.settimeout(10)
                while transport.is_active():
                    ready, _, _ = select.select([channel, self.request], [], [], 30)
                    for source in ready:
                        data = source.recv(65536)
                        if not data:
                            return
                        (channel if source is self.request else self.request).sendall(data)
        except (OSError, EOFError):
            return


class Bridge(socketserver.ThreadingTCPServer):
    daemon_threads = True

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


def attach(host, transport, resources, providers, *, remember=False):
    expires = float('inf') if remember else time.monotonic() + 1800
    if set(endpoints(host)) == set(providers):
        with _lock:
            current = _sessions.get(host)
            if current and current[0].get_username() == transport.get_username() and (
                current[0].get_remote_server_key() == transport.get_remote_server_key()
            ):
                _sessions[host] = (*current[:3], max(current[3], expires))
                return
    servers = {}
    try:
        for name in providers:
            if name not in DEFAULT_PORTS:
                continue
            server = Bridge(('127.0.0.1', 0), RuntimeHandler)
            server.port = DEFAULT_PORTS[name]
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
