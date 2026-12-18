"""Start MN5 through SSH or forward an existing loopback server."""
import argparse
import os
import shlex


def command(args):
    port = args.port
    target = args.host
    if not target or target.startswith('-') or any(c.isspace() for c in target):
        raise ValueError('Specify a trusted SSH config alias or user@host')
    if not all(1 <= n <= 65535 for n in (port, args.remote_port, args.ssh_port if args.ssh_port is not None else 22)):
        raise ValueError('Invalid port')
    options = ['ssh', '-o', 'ExitOnForwardFailure=yes', '-o', 'ServerAliveInterval=20',
               '-o', 'ServerAliveCountMax=3', '-L', f'127.0.0.1:{port}:127.0.0.1:{args.remote_port}']
    if getattr(args, 'ssh_config', None):
        options += ['-F', args.ssh_config]
    if args.ssh_port:
        options += ['-p', str(args.ssh_port)]
    if not args.start:
        if args.server_args:
            raise ValueError('Server arguments need --start')
        return options + ['-N', target]
    cmd = ['python3', 'mn5.py', 'serve', '--port', str(args.remote_port), *args.server_args]
    return options + ['-tt', target, 'cd -- ' + shlex.quote(args.start) + ' && exec ' + shlex.join(cmd)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8080)
    parser.add_argument('--remote-port', type=int, default=8080)
    parser.add_argument('--ssh-config', help='OpenSSH config file for this connection')
    parser.add_argument('--ssh-port', type=int)
    parser.add_argument('--start', metavar='REMOTE_DIR', help='Launch the server in this checkout')
    parser.add_argument('host')
    parser.add_argument('server_args', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    try:
        cmd = command(args)
    except ValueError as error:
        parser.error(str(error))
    os.execvp('ssh', cmd)


if __name__ == '__main__':
    main()
