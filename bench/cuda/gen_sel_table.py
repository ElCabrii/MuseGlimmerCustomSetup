"""Writes the PRMT selector table of IQ2_XS and checks all 65536 codes against ggml's grid and sign tables.
Usage: gen_sel_table.py <ggml-common.h> <out.cuh>"""
import re, sys

src = open(sys.argv[1], encoding='utf-8').read()

def table(name, n):
    body = re.search(r'GGML_TABLE_BEGIN\(uint64_t, %s, %d\)(.*?)GGML_TABLE_END\(\)' % (name, n), src, re.S).group(1)
    vals = [int(x, 16) for x in re.findall(r'0x[0-9a-fA-F]+', body)]
    assert len(vals) == n, (name, len(vals))
    return vals

grid, signs = table('iq2xs_grid', 512), table('ksigns64', 128)
code = {8: 0, 25: 1, 43: 2}
sel = [sum(code[(v >> 8*j) & 255] << 4*j for j in range(8)) for v in grid]
sel += [sum((4 if (v >> 8*j) & 255 else 0) << 4*j for j in range(8)) for v in signs]

lut = [8, 25, 43, 0, 256 - 8, 256 - 25, 256 - 43, 0]
for q in range(65536):
    s = sel[q & 511] | sel[512 + (q >> 9)]
    for j in range(8):
        v = (grid[q & 511] >> 8*j) & 255
        want = (256 - v) if (signs[q >> 9] >> 8*j) & 255 else v
        assert lut[(s >> 4*j) & 7] == want, (q, j)

with open(sys.argv[2], 'w', newline='\n') as f:
    f.write('#pragma once\n\n#include "common.cuh"\n\n')
    f.write('// PRMT selectors for the 8 values of an IQ2_XS entry, one nibble each: iq2xs_grid as 0, 1, 2 for 8, 25, 43 [512], then the signs as 0 or 4 [128].\n')
    f.write('static const __device__ uint32_t iq2xs_sel[512 + 128] = {\n')
    for i in range(0, 640, 8):
        f.write('    ' + ', '.join('0x%08x' % x for x in sel[i:i + 8]) + ',\n')
    f.write('};\n')
print('selector table: all 65536 codes decode like the reference; low byte order', [hex(x) for x in lut])
