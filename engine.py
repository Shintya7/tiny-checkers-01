"""tiny-checkers-01: LMR-only checkers engine in 4 KB of Python.

Bitboard move generation (32-square numbering), iterative-deepening
alpha-beta with a transposition table, killer moves and history ordering,
principal-variation search, late-move reductions, quiescence through
forced captures, and a material + piece-square evaluation — all under a
fixed node budget per move (BUDGET), so every game replays move for move.

Move choice is the search's best move with no repetition avoidance: the
repetition filter was reverted on 4 Dec 2026 after the filtered build
measured worse in trial (reverted build: Elo 1307, 6W 11D 7L).
`history_hashes` below is kept only as a diagnostic helper for the
workdir repetition tests; `choose()` never calls it.
"""
import json, os, sys, urllib.request, urllib.error

MATE = 100000
MAXD = 64
BUDGET = 15000
KV = 175  # king value (man 100)
CLS = 1 << 30

DR = (1, 1, -1, -1)
DF = (-1, 1, -1, 1)
STEP = [-1] * 128
JUMP = [-1] * 128
for _sq in range(32):
    _r = _sq >> 2
    _f = (_sq & 3) * 2 + (_r & 1)
    for _d in range(4):
        _r1 = _r + DR[_d]
        _f1 = _f + DF[_d]
        if 0 <= _r1 < 8 and 0 <= _f1 < 8:
            STEP[_sq * 4 + _d] = _r1 * 4 + (_f1 >> 1)
        _r2 = _r1 + DR[_d]
        _f2 = _f1 + DF[_d]
        if 0 <= _r2 < 8 and 0 <= _f2 < 8:
            JUMP[_sq * 4 + _d] = _r2 * 4 + (_f2 >> 1)

# Piece-square tables, black's perspective (white mirrors with 31-sq).
PM = [0] * 32
PK = [0] * 32
_ADV = [0, 2, 4, 7, 11, 16, 24, 0]
for _sq in range(32):
    _r = _sq >> 2
    _f = (_sq & 3) * 2 + (_r & 1)
    _v = _ADV[_r]
    if 2 <= _r <= 5 and 2 <= _f <= 5:
        _v += 3
    if _f == 0 or _f == 7:
        _v -= 1
    if _r == 0:
        _v += 8 if _f in (2, 6) else (4 if _f == 4 else 0)
    PM[_sq] = _v
    _c = min(_f, 7 - _f) + min(_r, 7 - _r)
    PK[_sq] = 3 * _c - 6

import random as _random
_R = _random.Random(0xC0FFEE)
ZOB = [_R.getrandbits(64) for _ in range(4 * 32)]
ZSIDE = _R.getrandbits(64)
ZQ = [_R.getrandbits(64) for _ in range(41)]
ZC = [_R.getrandbits(64) for _ in range(129)]

N = [0]       # nodes counted this move (cumulative over iterations)
LIM = [0]     # node budget of the iteration (0 = unlimited, depth 1)
AB = [0]      # abort flag: budget spent mid-iteration
TT = {}       # key -> (depth, score, flag, move, caps)
K1 = [0] * 256
K2 = [0] * 256
KC1 = [0] * 256
KC2 = [0] * 256
HIST = [0] * 2048


def crowns(side, sq):
    return sq >= 28 if side == 0 else sq < 4


def _add(moves, m, taken):
    for i in range(len(moves) - 1, -1, -1):
        mm, cc = moves[i]
        if (mm & 31) != (m & 31):
            break
        if mm == m and cc == taken:
            return
    moves.append((m, taken))


CRW = (0xF0000000, 0xF)  # crowning-rank squares, black then white


def _jumps(start, sq, king, first, last, occ, them, taken, moves, side):
    anyj = False
    cr = CRW[side]
    for d in range(first, last + 1):
        land = JUMP[sq * 4 + d]
        if land < 0 or (occ >> land) & 1:
            continue
        mid = STEP[sq * 4 + d]
        if not (them >> mid) & 1:
            continue
        anyj = True
        t = taken | 1 << mid
        if not king and (cr >> land) & 1:
            _add(moves, start | land << 5 | 1024, t)
        else:
            _jumps(start, land, king, first, last, occ & ~(1 << mid),
                   them & ~(1 << mid), t, moves, side)
    if not anyj and taken:
        _add(moves, start | sq << 5, taken)


def gen(b, w, k, side):
    us = b if side == 0 else w
    them = w if side == 0 else b
    occ = b | w
    moves = []
    pcs = us
    while pcs:
        lsb = pcs & -pcs
        sq = lsb.bit_length() - 1
        pcs ^= lsb
        king = (k >> sq) & 1
        if king:
            first, last = 0, 3
        elif side == 0:
            first, last = 0, 1
        else:
            first, last = 2, 3
        _jumps(sq, sq, king, first, last, occ ^ (1 << sq), them, 0, moves, side)
    if moves:
        return moves
    pcs = us
    while pcs:
        lsb = pcs & -pcs
        sq = lsb.bit_length() - 1
        pcs ^= lsb
        king = (k >> sq) & 1
        if king:
            first, last = 0, 3
        elif side == 0:
            first, last = 0, 1
        else:
            first, last = 2, 3
        for d in range(first, last + 1):
            to = STEP[sq * 4 + d]
            if to >= 0 and not (occ >> to) & 1:
                moves.append((sq | to << 5 | (1024 if not king and (CRW[side] >> to) & 1 else 0), 0))
    return moves


def evl(b, w, k, side):
    mat = 0
    pos = 0
    m = b
    while m:
        lsb = m & -m
        sq = lsb.bit_length() - 1
        m ^= lsb
        if (k >> sq) & 1:
            mat += KV
            pos += PK[sq]
        else:
            mat += 100
            pos += PM[sq]
    m = w
    while m:
        lsb = m & -m
        sq = lsb.bit_length() - 1
        m ^= lsb
        if (k >> sq) & 1:
            mat -= KV
            pos -= PK[31 - sq]
        else:
            mat -= 100
            pos -= PM[31 - sq]
    pc = (b | w).bit_count()
    t = mat * (24 - pc)
    trade = t // 96 if t >= 0 else -((-t) // 96)
    s = mat + pos + trade
    return s if side == 0 else -s


def hashpos(b, w, k, side):
    h = 0
    m = b
    while m:
        lsb = m & -m
        sq = lsb.bit_length() - 1
        m ^= lsb
        h ^= ZOB[((k >> sq) & 1) * 32 + sq]
    m = w
    while m:
        lsb = m & -m
        sq = lsb.bit_length() - 1
        m ^= lsb
        h ^= ZOB[(2 + ((k >> sq) & 1)) * 32 + sq]
    if side:
        h ^= ZSIDE
    return h


def make(b, w, k, side, h, m, c):
    frm = m & 31
    to = (m >> 5) & 31
    cr = (m >> 10) & 1
    t = c
    while t:
        lsb = t & -t
        sq = lsb.bit_length() - 1
        t ^= lsb
        h ^= ZOB[((1 - side) * 2 + ((k >> sq) & 1)) * 32 + sq]
    wask = (k >> frm) & 1
    h ^= ZOB[(side * 2 + wask) * 32 + frm]
    nowk = wask or cr
    h ^= ZOB[(side * 2 + nowk) * 32 + to]
    h ^= ZSIDE
    if side == 0:
        nb = (b & ~(1 << frm)) | (1 << to)
        nw = w & ~c
    else:
        nw = (w & ~(1 << frm)) | (1 << to)
        nb = b & ~c
    nk = k & ~c
    if wask:
        nk ^= (1 << frm) | (1 << to)
    elif cr:
        nk |= 1 << to
    return nb, nw, nk, h


def negamax(b, w, k, side, quiet, gp, h, depth, alpha, beta, ply):
    N[0] += 1
    if LIM[0] and N[0] >= LIM[0]:
        AB[0] = 1
        return 0
    if quiet >= 40 or gp >= 400:
        return 0
    if ply >= 128:
        return evl(b, w, k, side)
    if depth < 0:
        depth = 0
    left = 400 - gp
    key = h ^ ZQ[quiet] ^ (ZC[left] if 0 <= left <= 128 else 0)
    e = TT.get(key)
    ttm = -1
    ttc = 0
    if e is not None and e[0] >= depth:
        s = e[1]
        if s > MATE - 128:
            s -= ply
        elif s < -MATE + 128:
            s += ply
        if e[2] == 1 or (e[2] == 2 and s >= beta) or (e[2] == 3 and s <= alpha):
            return s
        ttm, ttc = e[3], e[4]
    elif e is not None:
        ttm, ttc = e[3], e[4]
    moves = gen(b, w, k, side)
    if not moves:
        return -MATE + ply
    cap = moves[0][1] != 0
    if depth <= 0 and not cap:
        return evl(b, w, k, side)
    scored = []
    for i, (m, c) in enumerate(moves):
        if m == ttm and c == ttc:
            s = 6 * CLS
        elif c:
            s = 5 * CLS + (c.bit_count() * 4 + (c & k).bit_count()) * 2 + ((m >> 10) & 1)
        elif (m >> 10) & 1:
            s = 4 * CLS
        elif m == K1[ply] and c == KC1[ply]:
            s = 3 * CLS + 1
        elif m == K2[ply] and c == KC2[ply]:
            s = 3 * CLS
        else:
            s = HIST[side * 1024 + (m & 1023)]
            if s > CLS - 1:
                s = CLS - 1
        scored.append((-s, i, m, c))
    scored.sort()
    a0 = alpha
    best = -MATE - 1
    bestm = moves[0][0]
    bestc = moves[0][1]
    for j, (_, _, m, c) in enumerate(scored):
        nb, nw, nk, nh = make(b, w, k, side, h, m, c)
        if j == 0:
            s = -negamax(nb, nw, nk, side ^ 1, 0 if c else quiet + 1, gp + 1,
                         nh, depth - 1, -beta, -alpha, ply + 1)
        else:
            r = 1 if (depth >= 3 and j >= 3 and not c and not (m >> 10) & 1) else 0
            s = -negamax(nb, nw, nk, side ^ 1, 0 if c else quiet + 1, gp + 1,
                         nh, depth - 1 - r, -alpha - 1, -alpha, ply + 1)
            if r and s > alpha:
                s = -negamax(nb, nw, nk, side ^ 1, 0 if c else quiet + 1,
                             gp + 1, nh, depth - 1, -alpha - 1, -alpha, ply + 1)
            if alpha < s < beta:
                s = -negamax(nb, nw, nk, side ^ 1, 0 if c else quiet + 1,
                             gp + 1, nh, depth - 1, -beta, -alpha, ply + 1)
        if AB[0]:
            return 0
        if s > best:
            best = s
            bestm = m
            bestc = c
        if s > alpha:
            alpha = s
        if alpha >= beta:
            if not c and not ((m >> 10) & 1):
                if not (K1[ply] == m and KC1[ply] == 0):
                    K2[ply] = K1[ply]
                    KC2[ply] = KC1[ply]
                    K1[ply] = m
                    KC1[ply] = 0
                HIST[side * 1024 + (m & 1023)] += depth * depth + 1
            break
    if len(TT) > 500000:
        TT.clear()
    flag = 3 if best <= a0 else (2 if best >= beta else 1)
    st = best + ply if best > MATE - 128 else (best - ply if best < -MATE + 128 else best)
    TT[key] = (depth, st, flag, bestm, bestc)
    return best


def root(b, w, k, side, quiet, gp):
    moves = gen(b, w, k, side)
    if not moves:
        return 0, 0, 0, []
    if len(moves) == 1:
        return moves[0][0], moves[0][1], 0, [(moves[0][0], moves[0][1], 0)]
    h = hashpos(b, w, k, side)
    order = [(m, c, 0) for m, c in moves]
    N[0] = 0
    bestm, bestc = order[0][0], order[0][1]
    bestd = 0
    for d in range(1, MAXD + 1):
        LIM[0] = 0 if d == 1 else BUDGET
        AB[0] = 0
        alpha = -MATE - 1
        for i, (m, c, _) in enumerate(order):
            nb, nw, nk, nh = make(b, w, k, side, h, m, c)
            s = -negamax(nb, nw, nk, side ^ 1, 0 if c else quiet + 1, gp + 1,
                         nh, d - 1, -MATE - 1, -alpha, 1)
            if AB[0]:
                break
            order[i] = (m, c, s)
            if s > alpha:
                alpha = s
        if AB[0]:
            break
        order.sort(key=lambda x: -x[2])
        bestm, bestc = order[0][0], order[0][1]
        bestd = d
        if order[0][2] >= MATE - 128:
            break
    return bestm, bestc, bestd, order


# Rebuild a legal jump path for (from, to, taken).
FILES = "abcdefgh"


def sqname(sq):
    r = sq >> 2
    f = (sq & 3) * 2 + (r & 1)
    return FILES[f] + str(r + 1)


def path_text(b, w, k, side, m, c):
    frm = m & 31
    to = (m >> 5) & 31
    king = (k >> frm) & 1
    first, last = (0, 3) if king else ((0, 1) if side == 0 else (2, 3))
    occ = (b | w) & ~c & ~(1 << frm)
    if not c:
        return sqname(frm) + sqname(to)
    path = [frm]

    def dfs(cur, rem):
        if cur == to and not rem:
            return True
        for d in range(first, last + 1):
            land = JUMP[cur * 4 + d]
            if land < 0 or (occ >> land) & 1:
                continue
            mid = STEP[cur * 4 + d]
            if not (rem >> mid) & 1:
                continue
            if not king and crowns(side, land):
                if land == to and rem == (1 << mid):
                    path.append(land)
                    return True
                continue
            path.append(land)
            if dfs(land, rem & ~(1 << mid)):
                return True
            path.pop()
        return False

    if not dfs(frm, c):
        return None
    return "".join(sqname(s) for s in path)


ENV_URL = None


def post(path, body):
    req = urllib.request.Request(
        ENV_URL + path, data=json.dumps(body).encode(),
        headers={"content-type": "application/json"})
    try:
        with urllib.request.urlopen(req) as res:
            return json.load(res)
    except urllib.error.HTTPError as e:
        return {"_http_error": e.code}


def parse_position(text):
    squares, s, quiet = text.split()
    b = w = k = 0
    for i, ch in enumerate(squares):
        if ch == "b":
            b |= 1 << i
        elif ch == "B":
            b |= 1 << i
            k |= 1 << i
        elif ch == "w":
            w |= 1 << i
        elif ch == "W":
            w |= 1 << i
            k |= 1 << i
    return b, w, k, 0 if s == "b" else 1, int(quiet)


def history_hashes(g):
    """Hashes of every position this game has seen (start + after each move),
    replayed from the start position. Diagnostic helper only (used by the
    workdir repetition tests); move choice does not consult it."""
    b, w, k, side, quiet = parse_position(g["start_position"])
    h = hashpos(b, w, k, side)
    seen = {h}
    for text in g.get("moves", []):
        for m, c in gen(b, w, k, side):
            if path_text(b, w, k, side, m, c) == text:
                b, w, k, h = make(b, w, k, side, h, m, c)
                side ^= 1
                seen.add(h)
                break
        else:
            break
    return seen


def choose(g):
    b, w, k, side, quiet = parse_position(g["position"])
    legal = g["legal_moves"]
    if len(legal) == 1:
        return legal[0]
    m, c, d, order = root(b, w, k, side, quiet, g.get("plies", 0))
    if not order:
        return legal[0]
    text = path_text(b, w, k, side, m, c)
    if text is None or text not in legal:
        return legal[0]
    return text


def main():
    global ENV_URL
    ENV_URL = os.environ.get("MAKEFUN_ENV_URL") or sys.exit("MAKEFUN_ENV_URL is not set")
    while True:
        g = post("/game", {})
        if g.get("_http_error") or g.get("status") == "done":
            break
        while g.get("status") == "your_move":
            mv = choose(g)
            g = post("/move", {"game": g["game"], "move": mv})
            if g.get("_http_error"):
                g = post("/move", {"game": g["game"],
                                  "move": g.get("legal_moves", [mv])[0]})
                if g.get("_http_error"):
                    sys.exit(1)
        print(f"game {g.get('game')}: {g.get('outcome')} by {g.get('reason')}",
              file=sys.stderr)
    print(f"done: {g.get('wins')} won, {g.get('draws')} drawn, "
          f"{g.get('losses')} lost", file=sys.stderr)


if __name__ == "__main__":
    main()
