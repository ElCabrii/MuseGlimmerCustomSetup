import struct, sys, collections
T = {0:'F32',1:'F16',2:'Q4_0',3:'Q4_1',8:'Q8_0',10:'Q2_K',11:'Q3_K',12:'Q4_K',13:'Q5_K',14:'Q6_K',16:'IQ2_XXS',17:'IQ2_XS',18:'IQ3_XXS',19:'IQ1_S',20:'IQ4_NL',21:'IQ3_S',22:'IQ2_S',23:'IQ4_XS',26:'I32',30:'BF16'}
S = {0:'<B',1:'<b',2:'<H',3:'<h',4:'<I',5:'<i',6:'<f',7:'<?',10:'<Q',11:'<q',12:'<d'}
def rd(f, fmt): return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
def rs(f): return f.read(rd(f, '<Q')).decode('utf-8', 'replace')
def rv(f, t):
    if t == 8: return rs(f)
    if t == 9:
        et, n = rd(f, '<I'), rd(f, '<Q')
        if et in S: f.seek(n*struct.calcsize(S[et]), 1); return None
        for _ in range(n): rv(f, et)
        return None
    return rd(f, S[t])
for p in sys.argv[1:]:
    with open(p, 'rb') as f:
        assert f.read(4) == b'GGUF'; rd(f, '<I'); nt, nk = rd(f, '<Q'), rd(f, '<Q')
        for _ in range(nk): rs(f); rv(f, rd(f, '<I'))
        h = collections.OrderedDict()
        ti = []
        for _ in range(nt):
            n = rs(f); nd = rd(f, '<I'); sh = tuple(rd(f, '<Q') for _ in range(nd)); ty = rd(f, '<I'); off = rd(f, '<Q')
            ti.append((off, n, ty, sh))
    ti.sort()
    for i, (off, n, ty, sh) in enumerate(ti):
        b = (ti[i+1][0] - off) if i + 1 < len(ti) else 0
        k = '.'.join(x for x in n.split('.') if not x.isdigit())
        a = h.setdefault((k, T.get(ty, str(ty)), sh), [0, 0]); a[0] += 1; a[1] += b
    print('==', p.split('\\')[-1])
    for (k, ty, sh), (c, b) in h.items():
        if b > 2**18 or len(sh) > 1: print(f'{k:40s} {ty:8s} {str(sh):18s} x{c:3d} {b/2**20:9.1f} MiB')