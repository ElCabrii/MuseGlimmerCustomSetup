"""Chat API reliability, speed and time per reply. Usage: gtest2.py LABEL GRAMMAR|- SEEDS|edit [key=number ...request overrides]
'edit' sends one long "change this file" request (3 seeds) instead of the 8 prompts. Replies go to logs/LABEL.jsonl."""
import bisect, inspect, json, os, sys, time, urllib.error, urllib.request
D = r'C:\Users\gabde\AppData\Local\Temp\opencode\diag' + '\\'
label, gpath, mode = sys.argv[1:4]
extra = {k: float(v) for k, v in (x.split('=') for x in sys.argv[4:])}
g = open(gpath, encoding='utf-8').read() if gpath != '-' else None
if mode == 'edit':
    seeds = 3
    P = ['Rename the parameter `x` to `value` everywhere in this file and return the complete file.\n\n```python\n' + inspect.getsource(bisect) + '```']
else:
    seeds = int(mode)
    P = [t[1] for t in json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cfg6.json')))[0]['tests'][1:]]
ok = err = noans = cut = toks = acc = dr = 0; ms = wall = 0.0
with open(D + f'logs\\{label}.jsonl', 'w', encoding='utf-8') as out:
    for seed in range(1, seeds + 1):
        for i, q in enumerate(P):
            body = {'messages': [{'role': 'user', 'content': q}], 'max_tokens': 3000 if mode == 'edit' else 1500, 'seed': seed, 'reasoning_effort': 'low', **extra}
            if g: body['grammar'] = g
            r = urllib.request.Request('http://127.0.0.1:8090/v1/chat/completions', json.dumps(body).encode(), {'Content-Type': 'application/json'})
            t0 = time.time()
            try:
                with urllib.request.urlopen(r, timeout=300) as f: b = json.load(f)
            except urllib.error.HTTPError as e:
                err += 1; out.write(json.dumps({'seed': seed, 'q': i + 1, 'error': e.read().decode('utf-8', 'replace')[:300]}) + '\n'); continue
            wall += time.time() - t0
            c, t = b['choices'][0], b['timings']; a = c['message'].get('content') or ''
            toks += t['predicted_n']; ms += t['predicted_ms']; acc += t.get('draft_n_accepted') or 0; dr += t.get('draft_n') or 0
            if len(a) < 40: noans += 1
            elif c['finish_reason'] == 'length': cut += 1
            else: ok += 1
            out.write(json.dumps({'seed': seed, 'q': i + 1, 'finish': c['finish_reason'], 'n': t['predicted_n'], 'tps': t['predicted_per_second'],
                                  'think': c['message'].get('reasoning_content'), 'answer': a}, ensure_ascii=False) + '\n')
n = seeds * len(P); rounds = max(1, toks - acc)
print(f'{label}: complete={ok}/{n} cut_off={cut} no_answer={noans} http_errors={err} | {toks/ms*1000 if ms else 0:.1f} tok/s | {wall/max(1,n-err):.1f} s per reply '
      f'| {ms/rounds:.1f} ms/round, {toks/rounds:.2f} tok/round, accepted {100*acc/max(1,dr):.0f}% | avg {toks/max(1,n-err):.0f} tok')
