"""Replay public tool output through MN5's actual Pi extension, without a model."""
import argparse
import base64
import functools
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
TEKKEN = '27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c'
CORPUS = 'ea73a355522f0ee337924038b538fd2f8a0e0b280284b715b288cfd45412667d'
REPLAY = """
import {readFileSync} from "node:fs";
import {compactTools} from "./mn5-context.ts";
const messages = JSON.parse(readFileSync(0, "utf8")).map((text, i) => ({
  role: "toolResult", toolName: "read", toolCallId: String(i), content: [{type: "text", text}]
}));
function apply(ms) { return compactTools(ms).map(m => m.content[0].text); }
// With these artificial fillers, the old block gets exactly the extension's 12k cap.
const filler = {...messages[0], content: [{type:"text", text:"x".repeat(96000)}]};
const fixed = messages.map(m => apply([m, filler])[0]);
// Proposed hysteresis: append unchanged until a high-water mark, then repack.
let epoch = [];
const episodic = messages.map((m, i) => {
  epoch = [...epoch, m.content[0].text];
  if (epoch.reduce((n, text) => n + text.length, 0) > 384000) {
    epoch = apply(messages.slice(0, i+1));
  }
  return epoch;
});
console.log(JSON.stringify({
  current: messages.map((_, i) => apply(messages.slice(0, i+1))),
  episodic,
  fixed: messages.map((_, i) => fixed.slice(0, i+1))
}));
"""


def verified(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f'Unexpected file digest for {path}')
    return data.decode('utf-8')


def tokenizer(path):
    import tiktoken

    data = json.loads(verified(path, TEKKEN))
    config = data['config']
    offset = config['default_num_special_tokens']
    vocab = {base64.b64decode(t['token_bytes']): t['rank'] + offset for t in data['vocab']}
    bpe = tiktoken.Encoding('tekken-v15', pat_str=config['pattern'], mergeable_ranks=vocab,
                            special_tokens={})
    # Plain text fixture from upstream tests/models/mistral5/test_tekken.cpp.
    if bpe.encode_ordinary('ご飯 1234567. Привет!') != [
            27451, 12623, 1175, 1032, 1049, 16557, 28299, 1046, 161244, 1891, 1033]:
        raise ValueError('Tekken token mismatch')
    return bpe.encode_ordinary


def stats(steps, encode, blocks):
    """Only the tool text counts. A changed token ends the reusable prefix."""
    previous = []
    replay = fresh = total = changes = peak = intact = 0
    for step, original in zip(steps, blocks, strict=True):
        current = [encode(text) for text in step]
        old = sum(map(len, current[:-1]))
        matched = 0
        for before, after in zip(previous, current[:-1], strict=True):
            if before != after:
                matched += next((i for i, (a, b) in enumerate(zip(before, after)) if a != b),
                                min(len(before), len(after)))
                break
            matched += len(before)
        length = old + len(current[-1])
        replay += old - matched
        fresh += length - matched
        total += length
        peak = max(peak, length)
        intact += step[-1] == original
        changes += matched < old
        previous = current
    return sum(map(len, previous)), peak, total, changes, replay, fresh, intact


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tekken', type=Path)
    parser.add_argument('--corpus', type=Path, default=Path.home()/'.cache/mn5/corpus.txt')
    args = parser.parse_args()
    bpe = tokenizer(args.tekken)
    corpus = verified(args.corpus, CORPUS)
    print('corpus_tokens_128k_chunks', sum(len(bpe(corpus[i:i+128000]))
                                           for i in range(0, len(corpus), 128000)))
    print('blocks,size,policy,final,peak,uncached_sum,rewrites,old_suffix_sum,min_fresh_sum,intact_new')
    for count, size in [(24, 24000), (48, 12000), (16, 40000)]:
        blocks = [corpus[i*size:(i+1)*size] for i in range(count)]
        steps = json.loads(subprocess.check_output(
            ['node', '--experimental-strip-types', '--input-type=module', '-e', REPLAY],
            input=json.dumps(blocks), text=True, cwd=ROOT))
        steps['full'] = [blocks[:i+1] for i in range(count)]
        encode = functools.lru_cache(maxsize=256)(bpe)
        for policy, turns in steps.items():
            print(count, size, policy, *stats(turns, encode, blocks), sep=',')


if __name__ == '__main__':
    main()
