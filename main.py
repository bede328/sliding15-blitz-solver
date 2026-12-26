"""Exact 15-puzzle solver: A* guided by additive pattern databases.

Three different partitions of the 15 tiles into three groups of five.
For every group a precomputed table (tables.txt) holds, for every
placement of the group's five tiles, how many moves of those tiles are
needed beyond their Manhattan distance (the disjoint/additive pattern
database value minus Manhattan, minimised over the blank position).
Summing the three groups of a partition plus the total Manhattan
distance is an admissible lower bound; each partition is also read on
the transposed board, giving six readings whose maximum guides A*.
The search expands deepest-first within each f value (bucket A*).
"""
import base64
import os
import sys
import zlib

PARTS = (
    ((7, 11, 12, 14, 15), (1, 2, 3, 4, 8), (5, 6, 9, 10, 13)),
    ((1, 2, 3, 5, 6), (4, 7, 8, 11, 12), (9, 10, 13, 14, 15)),
    ((1, 2, 3, 6, 7), (4, 8, 11, 12, 15), (5, 9, 10, 13, 14)),
)
GOAL = sum(t << (4 * (t - 1)) for t in range(1, 16))
PHI = [0] * 16          # tile whose home is the transpose of t's home
for _t in range(1, 16):
    _r, _c = divmod(_t - 1, 4)
    PHI[_t] = _c * 4 + _r + 1
TRANSP = [(p % 4) * 4 + p // 4 for p in range(16)]


def load_tables():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tables.txt")
    with open(path, "rb") as fh:
        data = zlib.decompress(base64.b64decode(fh.read()))
    return [data[i << 20:(i + 1) << 20] for i in range(9)]


TABS = load_tables()

# Per tile and partition: bit offsets of the tile's position nibble in
# the identity reading and in the transposed reading of the packed
# group-index integer (three 20-bit group fields per reading).
OFFSETS = []
for _part in PARTS:
    _slot = {}
    for _gi, _g in enumerate(_part):
        for _si, _t in enumerate(_g):
            _slot[_t] = (_gi, _si)
    _offs = [None] * 16
    for _t in range(1, 16):
        _gi, _si = _slot[_t]
        _gt, _st = _slot[PHI[_t]]
        _offs[_t] = (20 * _gi + 4 * _si, 60 + 20 * _gt + 4 * _st)
    OFFSETS.append(_offs)

# A slide's effect on the packed index integers depends only on the
# tile and the direction it moves (right, down, left, up = 0..3):
# DELTA[(tile << 2) | dir] = change of the three index integers.
DIRS = ((1, 4), (4, 1), (-1, -4), (-4, -1))  # (cell delta, transposed delta)
DELTA = [(0, 0, 0)] * 64
for _t in range(1, 16):
    _o = [OFFSETS[p][_t] for p in range(3)]
    for _dir, (_dc, _dt) in enumerate(DIRS):
        DELTA[(_t << 2) | _dir] = tuple(
            (_dc << _o[p][0]) + (_dt << _o[p][1]) for p in range(3))
# DMANH[(tile << 8) | (from << 4) | to] = Manhattan change + 1
DMANH = bytes(
    max(0, min(2, abs(b // 4 - (t - 1) // 4) + abs(b % 4 - (t - 1) % 4)
               - abs(q // 4 - (t - 1) // 4) - abs(q % 4 - (t - 1) % 4) + 1))
    if t else 1
    for t in range(16) for q in range(16) for b in range(16))

# MOVES[blank] = (cell, cell shift, direction, pack base, dmanh key low)
MOVES = []
for _b in range(16):
    _r, _c = divmod(_b, 4)
    _lst = []
    for _dir, (_dr, _dc) in enumerate(((0, -1), (-1, 0), (0, 1), (1, 0))):
        # tile at _q slides opposite: dir of tile movement
        _rr, _cc = _r + _dr, _c + _dc
        if 0 <= _rr < 4 and 0 <= _cc < 4:
            _q = _rr * 4 + _cc
            _lst.append((_q, _q << 2, _dir, _q | ((_b + 1) << 4),
                         (_q << 4) | _b))
    MOVES.append(tuple(_lst))


def solve(board):
    T0, T1, T2, T3, T4, T5, T6, T7, T8 = TABS
    pos = [0] * 16
    state = 0
    manh = 0
    for cell, t in enumerate(board):
        pos[t] = cell
        state |= t << (4 * cell)
        if t:
            manh += abs(cell // 4 - (t - 1) // 4) + abs(cell % 4 - (t - 1) % 4)
    blank = pos[0]
    idxs = []
    for part in PARTS:
        idx = 0
        for gi, g in enumerate(part):
            v = 0
            vt = 0
            for si, t in enumerate(g):
                v |= pos[t] << (4 * si)
                vt |= TRANSP[pos[PHI[t]]] << (4 * si)
            idx |= v << (20 * gi)
            idx |= vt << (60 + 20 * gi)
        idxs.append(idx)
    idxA, idxB, idxC = idxs
    M = 0xFFFFF
    a = T0[idxA & M] + T1[(idxA >> 20) & M] + T2[(idxA >> 40) & M]
    b = T0[(idxA >> 60) & M] + T1[(idxA >> 80) & M] + T2[idxA >> 100]
    c = T3[idxB & M] + T4[(idxB >> 20) & M] + T5[(idxB >> 40) & M]
    d = T3[(idxB >> 60) & M] + T4[(idxB >> 80) & M] + T5[idxB >> 100]
    e = T6[idxC & M] + T7[(idxC >> 20) & M] + T8[(idxC >> 40) & M]
    ff = T6[(idxC >> 60) & M] + T7[(idxC >> 80) & M] + T8[idxC >> 100]
    best = a if a > b else b
    if c > best:
        best = c
    if d > best:
        best = d
    if e > best:
        best = e
    if ff > best:
        best = ff
    h0 = manh + best
    buckets = [{} for _ in range(130)]
    maxg = [-1] * 130
    buckets[h0][0] = [(state, blank | (manh << 9), idxA, idxB, idxC)]
    maxg[h0] = 0
    seen = {state: 0}
    f = h0
    DELTAl = DELTA
    MOVESl = MOVES
    while f < 130:
        mg = maxg[f]
        if mg < 0:
            f += 1
            continue
        stack = buckets[f].get(mg)
        if not stack:
            maxg[f] = mg - 1
            continue
        state, pack, idxA, idxB, idxC = stack.pop()
        g = mg
        if seen.get(state) != g:
            continue
        if state == GOAL:
            return g
        ng = g + 1
        blank = pack & 15
        prev = ((pack >> 4) & 31) - 1
        manh = pack >> 9
        bshift = blank << 2
        for q, qshift, dirn, packbase, keylow in MOVESl[blank]:
            if q == prev:
                continue
            t = (state >> qshift) & 15
            ns = state ^ (t << qshift) ^ (t << bshift)
            old = seen.get(ns)
            if old is not None and old <= ng:
                continue
            seen[ns] = ng
            dA, dB, dC = DELTAl[(t << 2) | dirn]
            dm = DMANH[(t << 8) | keylow] - 1
            nidxA = idxA + dA
            nidxB = idxB + dB
            nidxC = idxC + dC
            nmanh = manh + dm
            a = T0[nidxA & M] + T1[(nidxA >> 20) & M] + T2[(nidxA >> 40) & M]
            b = T0[(nidxA >> 60) & M] + T1[(nidxA >> 80) & M] + T2[nidxA >> 100]
            c = T3[nidxB & M] + T4[(nidxB >> 20) & M] + T5[(nidxB >> 40) & M]
            d = T3[(nidxB >> 60) & M] + T4[(nidxB >> 80) & M] + T5[nidxB >> 100]
            e = T6[nidxC & M] + T7[(nidxC >> 20) & M] + T8[(nidxC >> 40) & M]
            ff = T6[(nidxC >> 60) & M] + T7[(nidxC >> 80) & M] + T8[nidxC >> 100]
            best = a if a > b else b
            if c > best:
                best = c
            if d > best:
                best = d
            if e > best:
                best = e
            if ff > best:
                best = ff
            nf = ng + nmanh + best
            bd = buckets[nf]
            stack2 = bd.get(ng)
            if stack2 is None:
                bd[ng] = stack2 = []
            stack2.append((ns, packbase | (nmanh << 9), nidxA, nidxB, nidxC))
            if ng > maxg[nf]:
                maxg[nf] = ng
            if nf < f:
                f = nf
    return -1


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = None
    if os.path.isdir(in_dir):
        for fn in sorted(os.listdir(in_dir)):
            if fn.endswith(".in"):
                name = fn
                break
    if name is None:
        nums = list(map(int, sys.stdin.read().split()))
        out = [str(solve(nums[i:i + 16])) for i in range(0, len(nums), 16)]
        sys.stdout.write("\n".join(out) + ("\n" if out else ""))
        return
    with open(os.path.join(in_dir, name)) as fh:
        nums = list(map(int, fh.read().split()))
    out = [str(solve(nums[i:i + 16])) for i in range(0, len(nums), 16)]
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, name[:-3] + ".out"), "w") as fh:
        fh.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
