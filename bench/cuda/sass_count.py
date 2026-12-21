"""Opcode histogram of the largest loop of the kernels in an object file. Usage: sass_count.py FILE.sass NAME_SUBSTRING..."""
import collections, re, sys

text = open(sys.argv[1], encoding='utf-8', errors='replace').read()
funcs = re.split(r'\n\s*Function : ', text)[1:]
for f in funcs:
    name = f.split('\n', 1)[0].strip()
    if not all(s in name for s in sys.argv[2:]):
        continue
    ins = [(int(a, 16), op) for a, op in re.findall(r'/\*([0-9a-f]{4,5})\*/\s+(.*?)\s*;', f)]
    # the largest backward branch is the main loop
    best = (0, 0, 0)
    for a, op in ins:
        m = re.search(r'BRA(?:\.\w+)*\s+(?:`\(.*?\)|(?:\w+, )?0x([0-9a-f]+))', op)
        if m and m.group(1):
            t = int(m.group(1), 16)
            if t < a and a - t > best[0]:
                best = (a - t, t, a)
    _, lo, hi = best
    body = [op for a, op in ins if lo <= a <= hi]
    c = collections.Counter()
    for op in body:
        op = re.sub(r'^@!?U?P\w+\s+', '', op)
        c[op.split()[0].rstrip(',')] += 1
    base = collections.Counter()
    for k, v in c.items():
        base[k.split('.')[0]] += v
    print(name[:150])
    print(f'  all {len(ins)} instructions, loop {lo:#x}..{hi:#x} has {len(body)}')
    print('  ' + ', '.join(f'{k} {v}' for k, v in base.most_common(26)))
    print('  memory: ' + ', '.join(f'{k} {v}' for k, v in c.most_common() if re.match(r'LD|ST|ATOM|MEMBAR', k)))
