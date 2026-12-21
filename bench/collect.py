"""Sends a varied set of chat requests to the server (importance matrix collection for the drafter). Usage: collect.py GRAMMAR|- MAX_TOKENS [ROUNDS]"""
import json, sys, time, urllib.error, urllib.request
g = open(sys.argv[1], encoding='utf-8').read() if sys.argv[1] != '-' else None
n_max, rounds = int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 1
P = [
    'Write a Rust function that merges overlapping intervals, with unit tests.',
    'Explain the difference between TCP and UDP to a teenager.',
    'Refactor this into a list comprehension and explain why it is equivalent:\n```python\nout = []\nfor row in rows:\n    for c in row:\n        if c is not None and c.strip():\n            out.append(c.strip().lower())\n```',
    'A train leaves at 14:20 and travels 210 km at 84 km/h, then waits 12 minutes and travels 95 km at 60 km/h. When does it arrive? Show the steps.',
    'Write a TypeScript React component for a searchable dropdown with keyboard navigation.',
    'Summarize the causes of the fall of the Western Roman Empire in five bullet points.',
    'Écris un court poème en français sur la pluie à Lyon.',
    'Give me a 7-day vegetarian meal plan as a markdown table with calories.',
    'Write a SQL query that returns the second highest salary per department, and explain it.',
    'What are the trade-offs between B-trees and LSM trees?',
    'Write a polite email declining a job offer while keeping the door open.',
    'Prove that the square root of 2 is irrational.',
    'Write a bash script that finds duplicate files by checksum and prints groups of duplicates.',
    'Describe how photosynthesis works, including the light-dependent reactions.',
    'Implement an LRU cache in C++ with O(1) get and put.',
    'Schreibe eine kurze Zusammenfassung über die Geschichte der Berliner Mauer.',
    'Plan a three-day trip to Kyoto for someone who dislikes crowds.',
    'Convert this JSON to a YAML document and add comments:\n{"server":{"port":8080,"host":"0.0.0.0","tls":{"enabled":true,"cert":"/etc/ssl/a.pem"}},"workers":[{"name":"a","cpu":2},{"name":"b","cpu":4}]}',
    'Write a dialogue between a skeptical detective and a talking cat who witnessed a crime.',
    'Explain gradient descent and why the learning rate matters, with a small numeric example.',
    'Write a Go HTTP server with graceful shutdown and a health endpoint.',
    'What is the capital of Australia, and why was it chosen over Sydney and Melbourne?',
    'Write CSS for a responsive three-column card grid with hover effects.',
    'Solve for x: 3x^2 - 12x + 7 = 0. Give exact and decimal answers.',
    'List ten uncommon English words with their definitions and an example sentence each.',
    'Explain what a mutex is and show a deadlock example in Python together with the fix.',
    'Escribe instrucciones claras para cambiar una rueda pinchada.',
    'Write a regular expression that validates IPv4 addresses and explain each part.',
    'Compare electric cars and hydrogen cars on cost, range, infrastructure and emissions.',
    'Write a PowerShell script that lists the ten largest files under a folder with sizes in MB.',
    'Tell me a bedtime story about a robot who is afraid of thunderstorms.',
    'Explain how a refrigerator, an air conditioner and a heat pump are related.',
    'Write a Kotlin data class for an invoice with validation, and a function that totals it.',
    'What should I check before buying a used car? Give a checklist.',
    'Translate into English and explain the idioms: "Il pleut des cordes et j\'ai un chat dans la gorge."',
    'Write a unit test suite with pytest for a function parse_duration("1h30m") that returns seconds.',
    'Explain general relativity in simple terms without equations.',
    'Design a REST API for a library: resources, endpoints, status codes, and one example request and response.',
    'Write a haiku, a limerick and a sonnet about coffee.',
    'Debug this C code and explain the bug:\n```c\nchar *join(const char *a, const char *b) {\n    char buf[64];\n    strcpy(buf, a);\n    strcat(buf, b);\n    return buf;\n}\n```',
    'How do vaccines train the immune system? Mention B cells and T cells.',
    'Write a Dockerfile and a compose file for a Node API with Postgres.',
    'Give arguments for and against a four-day work week.',
    'Write an HTML page with a canvas that animates a bouncing ball in plain JavaScript.',
    'What happened during the Cuban Missile Crisis? Give a short timeline.',
    'Write a Python class for a binary search tree with insert, delete and in-order traversal.',
    'Explain compound interest and compute the value of 5000 at 4.2% after 9 years.',
    'Draft release notes for a mobile app update with three features and four bug fixes.',
]
tok = acc = err = 0; t0 = time.time()
for seed in range(1, rounds + 1):
    for i, q in enumerate(P):
        body = {'messages': [{'role': 'user', 'content': q}], 'max_tokens': n_max, 'seed': 1000 * seed + i, 'reasoning_effort': 'low'}
        if g: body['grammar'] = g
        r = urllib.request.Request('http://127.0.0.1:8090/v1/chat/completions', json.dumps(body).encode(), {'Content-Type': 'application/json'})
        try:
            with urllib.request.urlopen(r, timeout=600) as f: t = json.load(f)['timings']
        except urllib.error.HTTPError as e:
            err += 1; continue
        tok += t['predicted_n']; acc += t.get('draft_n_accepted') or 0
        if i % 8 == 7: print(f'{seed}/{i+1}: {tok} tokens, {tok/max(1,tok-acc):.2f} per round, {err} errors, {time.time()-t0:.0f} s', flush=True)
print(f'done: {tok} tokens, {tok/max(1,tok-acc):.2f} per round, {err} errors, {time.time()-t0:.0f} s')
