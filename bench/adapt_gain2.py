"""Corrected gain of the adaptive length. adapt_gain.py compared with 'the tokens above 7 are lost', but with 7 drafted they are generated too, in extra rounds.
Those rounds are easy text: between (a - 7)/8 (every extra round is full) and 1 extra round per long round that paid off."""
import sys
SHORT, VERIFY, DRAFT, SWITCH = 26.6, 5.7, 1.1, 1.5 # ms: short round (fused, GPU tables), extra for 16 verified, for 16 drafted, per change of size
for name in sys.argv[1:]:
    n = tok = nl = nd = sw = 0; lo = hi = 0.0; prev = 0; last = False
    for l in open(name):
        if l.startswith('begin'): prev = 0; continue
        a, q = l.split('|'); a = int(a); k = len(q.split()); long = k == 15; drafted = prev >= 4
        n += 1; tok += a + 1; nl += long; nd += drafted; sw += long != last; last = long; prev = a
        if a > 7: lo += (a - 7)/8; hi += 1
    t = SHORT*n + VERIFY*nl + DRAFT*nd + SWITCH*sw
    old = (tok/n)/(1) ; wrong = None
    print(f'{name[-14:]}: {n} rounds, long {nl/n:.1%}, drafted 16 {nd/n:.1%}, {t/n:.1f} ms/round, {tok/t*1000:.1f} tok/s computed')
    for label, x in (('least', lo), ('most', hi)):
        base = tok/((n + x)*SHORT)*1000
        print(f'   7 only on the same text: {tok/(n + x):.3f} tok/round, {base:.1f} tok/s -> long drafts give {tok/t*1000/base - 1:+.1%} ({label})')
