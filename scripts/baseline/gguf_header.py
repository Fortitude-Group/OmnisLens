"""Parse a GGUF header (metadata + tensor infos) from the first bytes of a file. No gguf-py needed.
Usage: python -I gguf_header.py <head.bin> [--tensors]"""
import struct, sys, collections

T = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}
QN = {0: 'F32', 1: 'F16', 2: 'Q4_0', 3: 'Q4_1', 6: 'Q5_0', 7: 'Q5_1', 8: 'Q8_0', 10: 'Q2_K', 11: 'Q3_K', 12: 'Q4_K',
      13: 'Q5_K', 14: 'Q6_K', 15: 'Q8_K', 16: 'IQ2_XXS', 17: 'IQ2_XS', 18: 'IQ3_XXS', 19: 'IQ1_S', 20: 'IQ4_NL',
      21: 'IQ3_S', 22: 'IQ2_S', 23: 'IQ4_XS', 24: 'I8', 30: 'BF16', 34: 'TQ1_0', 35: 'TQ2_0'}


class R:
    def __init__(s, b): s.b, s.p = b, 0
    def u(s, f):
        n = struct.calcsize('<' + f); v = struct.unpack_from('<' + f, s.b, s.p)[0]; s.p += n; return v
    def str(s):
        n = s.u('Q'); v = s.b[s.p:s.p + n].decode('utf8', 'replace'); s.p += n; return v
    def val(s, t):
        if t == 8: return s.str()
        if t == 9:
            et = s.u('I'); n = s.u('Q')
            if et == 8 or n > 64: [s.val(et) for _ in range(n)]; return f'<array of {n}>'
            return [s.val(et) for _ in range(n)]
        return s.u(T[t])


def parse(path):
    r = R(open(path, 'rb').read())
    assert r.b[:4] == b'GGUF'; r.p = 4
    ver, nt, nkv = r.u('I'), r.u('Q'), r.u('Q')
    kv = {}
    for _ in range(nkv):
        k = r.str(); t = r.u('I'); kv[k] = r.val(t)
    ts = []
    for _ in range(nt):
        n = r.str(); nd = r.u('I'); dims = [r.u('Q') for _ in range(nd)]; qt = r.u('I'); off = r.u('Q')
        ts.append((n, dims, QN.get(qt, qt), off))
    return ver, kv, ts, r.p


if __name__ == '__main__':
    ver, kv, ts, end = parse(sys.argv[1])
    print('GGUF version', ver, 'tensors', len(ts), 'kv', len(kv), 'header bytes', end)
    for k, v in kv.items(): print(k, '=', v)
    print('quant histogram', collections.Counter(t[2] for t in ts))
    if '--tensors' in sys.argv:
        for t in ts: print(t)
