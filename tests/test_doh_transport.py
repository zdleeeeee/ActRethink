"""DNS wire parsing, TTL cache, fallback and verified application TLS."""
import socket
import struct
from pathlib import Path
import sys
import unittest
from unittest.mock import patch, Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'evaluation-main'))
from eval.genshin.doh_transport import Resolver, Connection, parse_addresses


class Tests(unittest.TestCase):
    def test_compressed_answer_and_ttl(self):
        q = b'\x01a\x00' + struct.pack('!HH',1,1)
        answer = struct.pack('!HHHHHH',1,0x8180,1,1,0,0) + q
        answer += b'\xc0\x0c' + struct.pack('!HHIH',1,1,20,4) + socket.inet_aton('192.0.2.1')
        self.assertEqual(parse_addresses(answer), (['192.0.2.1'],20))

    def test_resolver_failure_fallback_and_cache(self):
        resolver = Resolver({'upstreams':[{},{}], 'timeout_seconds':4})
        with patch('eval.genshin.doh_transport.exchange', side_effect=[OSError(), (['192.0.2.1'],20)]) as query:
            self.assertEqual(resolver.resolve('example.org'), ['192.0.2.1'])
            self.assertEqual(resolver.resolve('example.org'), ['192.0.2.1'])
            self.assertEqual(query.call_count,2)

    def test_zero_ttl_is_not_reused(self):
        resolver = Resolver({'upstreams':[{}], 'timeout_seconds':4})
        with patch('eval.genshin.doh_transport.exchange', return_value=(['192.0.2.1'],0)) as query:
            resolver.resolve('example.org');resolver.resolve('example.org')
            self.assertEqual(query.call_count,2)

    def test_application_tls_uses_original_name(self):
        resolver=Mock();resolver.resolve.return_value=['192.0.2.1']
        conn=Connection('example.org',resolver=resolver,timeout=3)
        self.assertTrue(conn._context.check_hostname)
        context=Mock();conn._context=context
        with patch('eval.genshin.doh_transport.socket.create_connection') as connect:
            conn.connect()
            self.assertEqual(connect.call_args.args[0],('192.0.2.1',443))
            self.assertEqual(context.wrap_socket.call_args.kwargs['server_hostname'],'example.org')


if __name__ == '__main__':
    unittest.main()
