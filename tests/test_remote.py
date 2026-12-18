from argparse import Namespace
import shlex
import pytest
import remote


def test_tunnel_and_remote_launch():
    args = Namespace(port=8080, remote_port=9000, ssh_port=22, host='gpu', start=None, server_args=[])
    cmd = remote.command(args)
    assert '127.0.0.1:8080:127.0.0.1:9000' in cmd and cmd[-2:] == ['-N', 'gpu']
    args.start = '/workspace/path with spaces'
    args.server_args = ['--root', 'x; echo oops']
    assert shlex.split(remote.command(args)[-1]) == [
        'cd', '--', args.start, '&&', 'exec', 'python3', 'mn5.py', 'serve',
        '--port', '9000', '--root', 'x; echo oops']
    args.host = '-V'
    with pytest.raises(ValueError):
        remote.command(args)


def test_pi_uses_loopback_and_full_context():
    from pi_profile import profile
    provider = profile(8081)['providers']['mn5']
    assert provider['baseUrl'] == 'http://127.0.0.1:8081/v1'
    model, = provider['models']
    assert model['contextWindow'] - model['maxTokens'] == 262144
    with pytest.raises(ValueError):
        profile(65536)
