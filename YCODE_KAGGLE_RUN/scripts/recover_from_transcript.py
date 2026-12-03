"""Rebuild YCODE_KAGGLE_RUN from a Claude Code session transcript (JSONL): Write calls plus the file-writing shell steps
(Python patch heredocs, `cat >`/`cat >>` heredocs, `sed -i`), replayed in their original order.

    python recover_from_transcript.py TRANSCRIPT.jsonl [TARGET_ROOT]

This is how the folder was recovered on 2026-12-03 after its container was lost (see RECOVERY.md). Commands that the
transcript shows were denied are skipped; relative patch targets are resolved against the folder layout.
"""
import json, os, re, shlex, subprocess, sys
from pathlib import Path

T = sys.argv[1]
ROOT = Path(sys.argv[2] if len(sys.argv) > 2 else '/home/user/Code-agent/YCODE_KAGGLE_RUN')
CANDS = [ROOT / 'scripts/ycode_kaggle', ROOT / 'scripts', ROOT, Path('/home/user/Code-agent')]
recs = [json.loads(l) for l in open(T) if l.strip()]
results = {}
for o in recs:
    c = (o.get('message') or {}).get('content')
    if isinstance(c, list):
        for b in c:
            if isinstance(b, dict) and b.get('type') == 'tool_result':
                t = b.get('content')
                if isinstance(t, list):
                    t = ' '.join(x.get('text', '') for x in t if isinstance(x, dict))
                results[b.get('tool_use_id')] = (bool(b.get('is_error')), str(t))
log = []
HEREDOC = re.compile(r"(python3|cat\s*>>?\s*(\S+))\s+(?:-\s+)?<<'(\w+)'\n(.*?)\n\3(?:\n|$)", re.S)

def resolve_dir(block, cd):
    paths = re.findall(r"""\bp\s*=\s*['"]([^'"]+)['"]""", block)
    if not paths:
        return None
    if all(p.startswith('/') for p in paths):
        return Path('/')
    order = ([Path(cd)] if cd else []) + CANDS
    for d in order:
        # a file may be created by the block itself only if it is written after reading others; require existence
        if all((Path(p) if p.startswith('/') else d / p).exists() for p in paths):
            return d
    return None

n_w = n_py = n_cat = n_sed = 0
skipped = []
for o in recs:
    c = (o.get('message') or {}).get('content')
    if not isinstance(c, list):
        continue
    for b in c:
        if not (isinstance(b, dict) and b.get('type') == 'tool_use'):
            continue
        i = b.get('input') or {}
        err, res = results.get(b['id'], (False, ''))
        if b['name'] == 'Write' and str(i.get('file_path', '')).startswith(str(ROOT)):
            p = Path(i['file_path']); p.parent.mkdir(parents=True, exist_ok=True); p.write_text(i['content']); n_w += 1
            continue
        if b['name'] != 'Bash':
            continue
        cmd = i.get('command', '')
        if err and 'denied' in res:
            continue  # never ran
        m_cd = re.match(r"\s*cd\s+(\S+)\s*&&", cmd)
        cd = m_cd.group(1) if m_cd else None
        # sed -i edits (single-quoted script, then file), in command order, before/after heredocs is preserved by position
        events = []
        for m in HEREDOC.finditer(cmd):
            events.append((m.start(), 'here', m))
        for m in re.finditer(r"sed -i ('(?:[^'\\]|\\.)*')\s+(\S+)", cmd):
            events.append((m.start(), 'sed', m))
        for pos, kind, m in sorted(events, key=lambda e: e[0]):
            if kind == 'sed':
                target = m.group(2)
                base = Path(cd) if cd else None
                tp = Path(target) if target.startswith('/') else None
                if tp is None:
                    for d in ([base] if base else []) + CANDS:
                        if (d / target).exists():
                            tp = d / target; break
                if tp is None or not str(tp).startswith(str(ROOT)):
                    continue
                subprocess.run(['sed', '-i', shlex.split(m.group(1))[0], str(tp)], check=True); n_sed += 1
                continue
            body = m.group(4)
            if m.group(1).startswith('cat'):
                target = m.group(2)
                tp = Path(target)
                if not target.startswith('/'):
                    d = Path(cd) if cd else ROOT
                    tp = d / target
                if not str(tp).startswith(str(ROOT)):
                    continue
                tp.parent.mkdir(parents=True, exist_ok=True)
                mode = 'a' if '>>' in m.group(1) else 'w'
                with open(tp, mode) as fh:
                    fh.write(body + '\n')
                n_cat += 1
                continue
            if not re.search(r"open\(\s*p\s*,\s*['\"]w['\"]\)", body):
                continue
            d = resolve_dir(body, cd)
            touched = re.findall(r"""\bp\s*=\s*['"]([^'"]+)['"]""", body)
            if d is None:
                skipped.append((b['id'][-6:], touched)); continue
            if d == Path('/') and not all(t.startswith(str(ROOT)) for t in touched):
                continue  # e.g. /home/user/runs config: outside the harness
            r = subprocess.run([sys.executable, '-'], input=body, text=True, cwd=d, capture_output=True)
            n_py += 1
            if r.returncode != 0:
                log.append((b['id'][-6:], str(d), touched, r.stderr[-300:]))
print(f'writes {n_w}, python patches {n_py}, cat heredocs {n_cat}, sed {n_sed}')
print('skipped (unresolved):', skipped)
print('patch errors:', json.dumps(log, indent=1))
