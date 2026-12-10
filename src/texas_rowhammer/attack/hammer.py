import argparse
import ctypes
import os
import random
import struct
import sys
import time
import numpy as np

GiB  = 1 << 30
NROW = 4096
ROWB = 8192

# From Sudoku
BANK_BASIS = [0x4080, 0x48000, 0x90000, 0x120000, 0x1b300]
ROW_KEEP   = 0x3fe00c00

_lib = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hammerkit.so")
if not os.path.exists(_lib):
    sys.exit("hammerkit.so not found. Please build it: gcc -O2 -shared -fPIC -o hammerkit.so hammerkit.c")
K = ctypes.CDLL(_lib)
VP = ctypes.c_void_p
K.hk_mmap_1gib.restype = VP           
K.hk_mmap_1gib.argtypes = [ctypes.c_uint64]
K.hk_taccess.restype = ctypes.c_uint64
K.hk_taccess.argtypes = [VP, VP]
K.hk_med_access.restype = ctypes.c_uint64
K.hk_med_access.argtypes = [VP, VP, ctypes.c_int]
K.hk_hammer_seq.argtypes = [ctypes.POINTER(VP), ctypes.POINTER(ctypes.c_int),
                            ctypes.c_int, ctypes.c_uint64, ctypes.c_int]
K.hk_flush_range.argtypes = [VP, ctypes.c_uint64]
K.hk_flush_lines.argtypes = [ctypes.POINTER(VP), ctypes.c_int]

LINE = 64
LINES_PER_ROW = ROWB // LINE


def _parity(x):
    return bin(x).count("1") & 1


def _bank(pa):
    return sum(_parity(pa & m) << i for i, m in enumerate(BANK_BASIS))


def _vparity(arr, mask):
    x = arr & np.uint64(mask)
    p = np.zeros(len(arr), dtype=np.uint64)
    m = int(mask)
    while m:
        b = (m & -m).bit_length() - 1
        p ^= (x >> np.uint64(b)) & np.uint64(1)
        m &= m - 1
    return p


def _vgather(arr, keep):
    r = np.zeros(len(arr), dtype=np.uint64)
    o, m = 0, int(keep)
    while m:
        b = (m & -m).bit_length() - 1
        r |= ((arr >> np.uint64(b)) & np.uint64(1)) << np.uint64(o)
        o += 1
        m &= m - 1
    return r


def _build_row_lines(tbank):
    offs = np.arange(0, GiB, LINE, dtype=np.uint64)
    bank = np.zeros(len(offs), dtype=np.uint64)
    for i, m in enumerate(BANK_BASIS):
        bank |= _vparity(offs, m) << np.uint64(i)
    sel = offs[bank == np.uint64(tbank)]
    rl = (_vgather(sel, ROW_KEEP) & np.uint64(NROW - 1)).astype(np.int64)
    order = np.argsort(rl, kind="stable")
    rl_s, sel_s = rl[order], sel[order].astype(np.int64)
    uniq = np.unique(rl_s)
    lo = np.searchsorted(rl_s, uniq, "left")
    hi = np.searchsorted(rl_s, uniq, "right")
    out = [np.empty(0, dtype=np.int64)] * NROW
    for u, a, b in zip(uniq, lo, hi):
        out[int(u)] = sel_s[a:b]
    return out


class FlipResult:
    def __init__(self, diff, events, rounds):
        self.diff = diff
        self.events = events
        self.rounds = rounds
        self.total_bit_flips = _popsum(diff)
        self.flipped = bool(self.total_bit_flips)

    def __repr__(self):
        return (f"FlipResult(flipped={self.flipped}, "
                f"total_bit_flips={self.total_bit_flips}, "
                f"rows_touched={len(set(e['array_row'] for e in self.events))}, "
                f"rounds={self.rounds})")


_POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
def _popsum(a):
    return int(_POP[a].sum())


class Session:

    def __init__(self, bank=1, use_opt=True, verbose=True):
        self.bank = bank
        self.use_opt = 1 if use_opt else 0
        self.verbose = verbose
        base = K.hk_mmap_1gib(GiB)
        if not base:
            raise RuntimeError("mmap hugepage failed -- reserve a 1 GiB hugepage and run as root.")
        self.base = int(base)
        self._view = np.frombuffer((ctypes.c_uint8 * GiB).from_address(self.base), dtype=np.uint8)
        self._check_alignment()
        if bank < 0 or bank >= (1 << len(BANK_BASIS)):
            raise ValueError(f"bank {bank} out of range 0..{(1 << len(BANK_BASIS)) - 1}")
        self._log(f"[map] 2-stick dual-channel, {1 << len(BANK_BASIS)} banks, "
                  f"row=0x{ROW_KEEP:x}; target bank {bank}")
        self._verify()
        self.row_lines = _build_row_lines(bank)
        self._full = np.array([len(r) >= LINES_PER_ROW for r in self.row_lines])
        pop = int(self._full.sum())
        self._log(f"[map] bank {bank}: {pop}/{NROW} rows hold a full {ROWB}-byte array row "
                  f"({max((len(r) for r in self.row_lines), default=0)} lines max per row)")
        if pop < 16:
            raise RuntimeError("too few usable rows in this bank")

    def _row_line_addrs(self, r, n=LINES_PER_ROW):
        """ctypes array of absolute addresses of the first n cache lines of row r."""
        lines = self.row_lines[r][:n]
        return (VP * len(lines))(*[self.base + int(o) for o in lines])

    def _row_byte_index(self, r, n=LINES_PER_ROW):
        """(n*64,) index array into self._view for the first n lines of row r."""
        lines = self.row_lines[r][:n].astype(np.int64)
        return (lines[:, None] + np.arange(LINE, dtype=np.int64)).ravel()

    def _log(self, m):
        if self.verbose:
            sys.stderr.write(m + "\n"); sys.stderr.flush()

    def _check_alignment(self):
        try:
            with open("/proc/self/pagemap", "rb") as f:
                f.seek((self.base // 4096) * 8)
                entry = struct.unpack("<Q", f.read(8))[0]
            pfn = entry & ((1 << 55) - 1) if (entry & (1 << 63)) else 0
        except PermissionError:
            pfn = 0
        if not pfn:
            self._log("WARN: no pagemap PFN (need root); skipping alignment check")
            return
        phys = pfn * 4096
        self._log(f"buffer phys base = 0x{phys:x}")
        if phys & (GiB - 1):
            raise RuntimeError("phys base not 1 GiB-aligned")
        self._log("alignment OK")

    def _verify(self):
        """Confirm the installed mapping separates row conflicts from row hits."""
        rng = random.Random(0xD00D)
        b0 = None
        o = 0
        while o + ROWB < GiB:
            if _bank(o) == self.bank:
                b0 = o; break
            o += 64
        if b0 is None:
            self._log("[map] verify: no base offset; skipping"); return
        br = int(_vgather(np.array([b0], np.uint64), ROW_KEEP)[0])
        sb, db = [], []
        guard = 0
        while (len(sb) < 24 or len(db) < 24) and guard < 20_000_000:
            guard += 1
            x = rng.randrange(GiB - ROWB) & ~63
            if x == b0:
                continue
            rx = int(_vgather(np.array([x], np.uint64), ROW_KEEP)[0])
            if len(sb) < 24 and _bank(x) == self.bank and rx != br:
                sb.append(K.hk_med_access(self.base + b0, self.base + x, 200))
            elif len(db) < 24 and _bank(x) != self.bank:
                db.append(K.hk_med_access(self.base + b0, self.base + x, 200))
        if sb and db:
            sb.sort(); db.sort()
            gap = sb[len(sb)//2] - db[len(db)//2]
            self._log(f"[map] verify: same-bank {sb[len(sb)//2]} vs diff-bank "
                      f"{db[len(db)//2]} (gap {gap} cyc)")
            if gap < 40:
                self._log("[map] WARNING: weak separation -- mapping may be wrong for this box")


    def _place_cont(self, n, start_row, margin):
        """Place victims in a contiguous block"""
        def ok(start):
            vi = [start + i for i in range(n)]
            if start - margin < 0 or vi[-1] + margin >= NROW:
                return None
            if any(not self._full[v] for v in vi):
                return None
            vs = set(vi)
            below = [start - 1 - j for j in range(margin)]
            above = [vi[-1] + 1 + j for j in range(margin)]
            ai = [a for a in (below + above)
                  if 0 <= a < NROW and a not in vs and len(self.row_lines[a]) >= 1]
            if len(ai) < 2:
                return None
            return vi, ai

        if start_row is not None:
            r = ok(start_row)
            if r is None:
                raise RuntimeError(f"block at start={start_row} (+margin {margin}) isn't "
                                   "all full/usable; pick another start, fewer rows, or smaller margin")
            return r
        for start in range(margin, NROW - n - margin):
            r = ok(start)
            if r is not None:
                return r
        raise RuntimeError(f"no contiguous region of {n} full rows (+margin {margin}) "
                           f"found in bank {self.bank}")

    def _place_stepped(self, n, start_row):
            """Victims on even steps (start, start+2, ...)"""
            def ok(start):
                vi = [start + 2 * i for i in range(n)]
                if vi[-1] + 1 >= NROW or start - 1 < 0:
                    return None
                if any(self.table[v] < 0 for v in vi):
                    return None
                ai = [a for a in range(start - 1, vi[-1] + 2)
                      if a not in set(vi) and 0 <= a < NROW and self.table[a] >= 0]
                if len(ai) < 2:
                    return None
                return vi, ai
    
            if start_row is not None:
                r = ok(start_row)
                if r is None:
                    raise RuntimeError(f"rows at start={start_row} not all populated; "
                                       "pick another start or fewer rows")
                return r
            for start in range(1, NROW - 2 * n - 1):
                r = ok(start)
                if r is not None:
                    return r
            raise RuntimeError(f"no region of {n} populated victim rows found in bank {self.bank}")
    
    def hammer_array(self, array, start_row=None, rounds=200, iters=2_000_000,
                     margin=8, base_seed=None):
        array = np.ascontiguousarray(array, dtype=np.uint8)
        if array.ndim != 2 or array.shape[1] != ROWB:
            raise ValueError(f"array must have shape (N, {ROWB}); got {array.shape}")
        n = array.shape[0]

        if CONT:
            victim_idx, agg_cands = self._place_cont(n, start_row, margin)
        else:
            victim_idx, agg_cands = self._place_stepped(n, start_row, margin)

        v_bidx = [self._row_byte_index(v) for v in victim_idx]
        v_lines = [self._row_line_addrs(v) for v in victim_idx]
        a_bidx = {a: self._row_byte_index(a, min(LINES_PER_ROW, len(self.row_lines[a])))
                  for a in agg_cands}
        a_lines = {a: self._row_line_addrs(a, min(LINES_PER_ROW, len(self.row_lines[a])))
                   for a in agg_cands}
        a_hammer = {a: self.base + int(self.row_lines[a][0]) for a in agg_cands}
        agg_data = {}
        for a in agg_cands:
            edge = 0 if a < victim_idx[0] else n - 1
            comp = (~array[edge]) & 0xFF
            agg_data[a] = np.resize(comp, a_bidx[a].size).astype(np.uint8)

        if base_seed is None:
            base_seed = int(time.time())
        self._log(f"[bh] array {array.shape}: contiguous block rows "
                  f"{victim_idx[0]}..{victim_idx[-1]} (edges = array rows 0 and {n-1}), "
                  f"{len(agg_cands)} aggressors in a margin of {margin} outside the block; "
                  f"{rounds} rounds, {iters} iters/pattern, seed {base_seed}")

        diff = np.zeros_like(array)
        events = []
        MINA = 4
        MAXA = 24
        AMP = 4

        for rnd_i in range(rounds):
            seed = base_seed + rnd_i
            rng = random.Random(seed)
            for i, v in enumerate(victim_idx):
                self._view[v_bidx[i]] = array[i]
                K.hk_flush_lines(v_lines[i], len(v_lines[i]))
            for a in agg_cands:
                self._view[a_bidx[a]] = agg_data[a]
                K.hk_flush_lines(a_lines[a], len(a_lines[a]))

            want = rng.randint(MINA, min(MAXA, len(agg_cands)))
            agg = rng.sample(agg_cands, want)
            freq = [rng.randint(1, AMP) for _ in agg]
            phase = [rng.randrange(1 << 20) for _ in agg]
            seqlen = sum(freq)
            if seqlen < 2 or seqlen > 1024:
                continue
            seq = [-1] * seqlen
            for i in range(len(agg)):
                step = max(1, seqlen // freq[i])
                pos = phase[i] % seqlen
                for _ in range(freq[i]):
                    p, g = pos, 0
                    while seq[p] != -1 and g < seqlen:
                        p = (p + 1) % seqlen; g += 1
                    seq[p] = i
                    pos = (pos + step) % seqlen
            seq = [s if s >= 0 else 0 for s in seq]

            addrs = (VP * len(agg))(*[a_hammer[a] for a in agg])
            sq = (ctypes.c_int * seqlen)(*seq)
            K.hk_hammer_seq(addrs, sq, seqlen, iters, self.use_opt)

            # Read back and compare
            for i in range(n):
                K.hk_flush_lines(v_lines[i], len(v_lines[i]))
            any_flip = False
            for i in range(n):
                obs = self._view[v_bidx[i]]
                d = obs ^ array[i]
                if d.any():
                    any_flip = True
                    diff[i] |= d
                    for b in np.nonzero(d)[0]:
                        events.append({"round": rnd_i, "seed": seed, "array_row": i,
                                       "byte": int(b), "orig": int(array[i, b]),
                                       "obs": int(obs[b])})
            if any_flip:
                self._log(f"[bh] round {rnd_i} seed {seed} FLIPS. aggressors: "
                          + " ".join(f"{a}(x{freq[j]})" for j, a in enumerate(agg)))
            if rnd_i % 8 == 0:
                sys.stderr.write(f"\r[bh] round {rnd_i}/{rounds}"); sys.stderr.flush()
        sys.stderr.write(f"\r[bh] done {rounds} rounds\n")
        return FlipResult(diff, events, rounds)


def main():
    ap = argparse.ArgumentParser(description="Hammer a .npy array into DRAM and report flips.")
    ap.add_argument("npy", help="input array .npy, shape (N, 8192), uint8")
    ap.add_argument("-b", "--bank", type=int, default=1)
    ap.add_argument("-F", "--rounds", type=int, default=200)
    ap.add_argument("-i", "--iters", type=int, default=2_000_000)
    ap.add_argument("-s", "--start-row", type=int, default=None)
    ap.add_argument("-m", "--margin", type=int, default=8,
                    help="aggressor rows outside the block on each side (default 8)")
    ap.add_argument("-O", "--clflushopt", action="store_true")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out-diff", help="write the (N,8192) XOR diff array here (.npy)")
    args = ap.parse_args()

    array = np.load(args.npy)
    sess = Session(bank=args.bank, use_opt=args.clflushopt)
    res = sess.hammer_array(array, start_row=args.start_row, rounds=args.rounds,
                            iters=args.iters, margin=args.margin, base_seed=args.seed)
    print(f"flipped={res.flipped} total_bit_flips={res.total_bit_flips} "
          f"rows_with_flips={len(set(e['array_row'] for e in res.events))}")
    # print("array_row,byte,orig,obs,round,seed")
    # for e in res.events:
    #     print(f"{e['array_row']},{e['byte']},{e['orig']},{e['obs']},{e['round']},{e['seed']}")
    if args.out_diff:
        np.save(args.out_diff, res.diff)
        sys.stderr.write(f"wrote diff -> {args.out_diff}\n")


if __name__ == "__main__":
    CONT = True
    main()