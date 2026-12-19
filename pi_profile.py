"""Write an isolated Pi models.json for local or SSH-forwarded MN5."""
import argparse
import json
from pathlib import Path
from mn5 import PROFILE


def profile(port):
    if not 1 <= port <= 65535:
        raise ValueError('Invalid port')
    return {'providers': {'mn5': {
        'baseUrl': f'http://127.0.0.1:{port}/v1',
        'api': 'openai-completions', 'apiKey': 'mn5-loopback',
        'compat': {'supportsStore': False, 'supportsDeveloperRole': False,
                   'supportsReasoningEffort': True, 'supportsUsageInStreaming': True,
                   'maxTokensField': 'max_tokens', 'supportsStrictMode': False},
        'models': [dict(id=PROFILE['model'], name='Mistral 5 Nano (MN5)', reasoning=True,
                        input=['text'], contextWindow=270336, maxTokens=8192,
                        cost=dict(input=0, output=0, cacheRead=0, cacheWrite=0))]
    }}}


def install_extension(directory):
    source = Path(__file__).with_name('mn5-context.ts')
    target = directory / 'extensions' / source.name
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if target.is_symlink() and target.resolve() == source.resolve():
        return target
    if target.is_symlink() or target.exists():
        raise FileExistsError(f'Refusing to overwrite {target}')
    target.symlink_to(source.resolve())
    return target


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8080)
    parser.add_argument('--dir', type=Path, default=Path.home()/'.mn5/pi')
    parser.add_argument('--extension-only', action='store_true',
                        help='Link the MN5 extension without touching models.json')
    args = parser.parse_args()
    if args.extension_only:
        print(install_extension(args.dir))
        raise SystemExit
    data = profile(args.port)
    args.dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    file = args.dir/'models.json'
    if file.exists() and json.loads(file.read_text()) != data:
        parser.error('Existing models.json differs. Choose a separate --dir.')
    if not file.exists():
        with file.open('x') as out:
            json.dump(data, out, indent=2)
    print(file)
    print(install_extension(args.dir))
