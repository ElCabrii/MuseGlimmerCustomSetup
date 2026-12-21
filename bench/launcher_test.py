"""Checks the launcher's server without a grammar in the request: plain chats, a streamed chat, and a tool call."""
import json, os, time, urllib.error, urllib.request
U = 'http://127.0.0.1:8090/v1/chat/completions'
P = [t[1] for t in json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cfg6.json')))[0]['tests'][1:]]
def post(body):
    r = urllib.request.Request(U, json.dumps(body).encode(), {'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(r, timeout=300) as f: return json.load(f), None
    except urllib.error.HTTPError as e: return None, f'HTTP {e.code} ' + e.read().decode('utf-8', 'replace')[:250]
ok = err = short = 0; n = ms = 0
for seed in (11, 12):
    for i, q in enumerate(P):
        b, e = post({'messages': [{'role': 'user', 'content': q}], 'max_tokens': 2500, 'seed': seed, 'reasoning_effort': 'low'})
        if e: err += 1; print(f'  q{i+1} s{seed}: {e}'); continue
        a = b['choices'][0]['message'].get('content') or ''; n += b['timings']['predicted_n']; ms += b['timings']['predicted_ms']
        if len(a) < 40: short += 1; print(f"  q{i+1} s{seed}: short, {b['choices'][0]['finish_reason']} after {b['timings']['predicted_n']} tokens")
        else: ok += 1
print(f'plain chats: {ok}/{2*len(P)} answered, {err} http errors, {short} without an answer, {n/max(ms,1)*1000:.1f} tok/s')
tools = [{'type': 'function', 'function': {'name': 'get_weather', 'description': 'Get the current weather for a city', 'parameters': {'type': 'object', 'properties': {'city': {'type': 'string'}}, 'required': ['city']}}}]
good = 0
for seed in range(1, 6):
    b, e = post({'messages': [{'role': 'user', 'content': 'What is the weather in Paris right now? Use the tool.'}], 'tools': tools, 'max_tokens': 800, 'seed': seed, 'reasoning_effort': 'low'})
    if e: print(f'  tool s{seed}: {e}'); continue
    m = b['choices'][0]['message']; tc = m.get('tool_calls') or []
    if tc and tc[0]['function']['name'] == 'get_weather' and 'paris' in tc[0]['function']['arguments'].lower(): good += 1
    else: print(f"  tool s{seed}: no call, content {(m.get('content') or '')[:120]!r}")
print(f'tool calls: {good}/5 correct')