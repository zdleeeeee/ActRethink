"""Opt-in, application-scoped DNS-over-HTTPS; normal application TLS stays verified."""
import functools
import http.client
import secrets
import socket
import ssl
import struct
import threading
import time
import urllib.request


def skip_name(data, pos):
    while True:
        length = data[pos]
        pos += 1
        if length & 0xc0 == 0xc0:
            return pos + 1
        if length == 0:
            return pos
        if length > 63:
            raise ValueError('invalid DNS label')
        pos += length


def parse_addresses(data):
    _, flags, questions, answers, _, _ = struct.unpack('!HHHHHH', data[:12])
    if flags & 15:
        raise socket.gaierror(socket.EAI_AGAIN, 'DNS resolver returned an error')
    pos = 12
    for _ in range(questions):
        pos = skip_name(data, pos) + 4
    addresses, ttl = [], 60
    for _ in range(answers):
        pos = skip_name(data, pos)
        kind, cls, lifetime, length = struct.unpack('!HHIH', data[pos:pos+10])
        pos += 10
        if kind == 1 and cls == 1 and length == 4:
            addresses.append(socket.inet_ntoa(data[pos:pos+4]))
            ttl = min(ttl, lifetime)
        pos += length
    if not addresses:
        raise socket.gaierror(socket.EAI_NONAME, 'No IPv4 DNS answer')
    return addresses, ttl


def exchange(query, upstream, timeout):
    class Connection(http.client.HTTPSConnection):
        def connect(self):
            raw = socket.create_connection((upstream['bootstrap_ip'], 443), timeout=self.timeout)
            try:
                self.sock = self._context.wrap_socket(raw, server_hostname=self.host)
            except BaseException:
                raw.close()
                raise
    conn = Connection(upstream['hostname'], timeout=timeout)
    try:
        conn.request('POST', upstream['path'], query, {'Content-Type':'application/dns-message', 'Accept':'application/dns-message'})
        response = conn.getresponse()
        data = response.read(65536)
        if response.status != 200 or len(data) < 12 or data[:2] != query[:2]:
            raise ValueError('invalid DNS-over-HTTPS response')
        return parse_addresses(data)
    finally:
        conn.close()


class Resolver:
    def __init__(self, config):
        self.config = config
        self.cache = {}
        self.lock = threading.Lock()

    def resolve(self, hostname):
        with self.lock:
            cached = self.cache.get(hostname)
            if cached and cached[0] > time.monotonic():
                return cached[1]
            labels = hostname.encode('idna').split(b'.')
            if any(not label or len(label) > 63 for label in labels):
                raise ValueError('invalid hostname')
            query = struct.pack('!HHHHHH', secrets.randbelow(65536), 256, 1, 0, 0, 0)
            query += b''.join(bytes([len(label)]) + label for label in labels) + b'\0' + struct.pack('!HH', 1, 1)
            for upstream in self.config['upstreams']:
                try:
                    addresses, ttl = exchange(query, upstream, self.config['timeout_seconds'])
                    self.cache[hostname] = (time.monotonic() + ttl, addresses)
                    return addresses
                except (OSError, ValueError, IndexError, struct.error, http.client.HTTPException):
                    continue
            raise socket.gaierror(socket.EAI_AGAIN, 'DNS-over-HTTPS resolvers unavailable')


class Connection(http.client.HTTPSConnection):
    def __init__(self, *args, resolver, **kwargs):
        super().__init__(*args, **kwargs)
        self.resolver = resolver

    def connect(self):
        if self._tunnel_host:
            raise ValueError('DNS-over-HTTPS transport requires a direct HTTPS connection')
        for address in self.resolver.resolve(self.host):
            try:
                raw = socket.create_connection((address, self.port), timeout=self.timeout)
                try:
                    self.sock = self._context.wrap_socket(raw, server_hostname=self.host)
                except BaseException:
                    raw.close()
                    raise
                return
            except OSError as exc:
                last = exc
        raise last


class Handler(urllib.request.HTTPSHandler):
    def __init__(self, resolver):
        super().__init__(context=ssl.create_default_context())
        self.resolver = resolver

    def https_open(self, req):
        return self.do_open(functools.partial(Connection, resolver=self.resolver), req, context=self._context)


def make_opener(config):
    return urllib.request.build_opener(urllib.request.ProxyHandler({}), Handler(Resolver(config)))
