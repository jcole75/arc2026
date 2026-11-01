import pickle, collections, statistics as st
RANKS = ["dp0_pp0_tp0_dcp0_ep0_rank0", "dp0_pp0_tp1_dcp0_ep1_rank1", "dp1_pp0_tp0_dcp0_ep2_rank0", "dp1_pp0_tp1_dcp0_ep3_rank1"]
SHORT = ["d0t0", "d0t1", "d1t0", "d1t1"]
DP_PAIRS = [(0, 2), (1, 3)]
TP_PAIRS = [(0, 1), (2, 3)]

def load(path):
    res = pickle.load(open(path, "rb"))
    out = []
    for n in RANKS:
        r = res[n]
        # occurrences per node -> step index
        occ = collections.defaultdict(list)
        for x in r:
            if x[8] in (23, 38):
                occ[(x[8], x[9])].append(x)
        out.append({"raw": r, "occ": occ, "ann": res[n + "__ann"]})
    return out

def kind(x):
    if x[2] == "_ag_kernel":
        return "ag"
    if x[2] == "_sum_kernel":
        return "rs" if x[4][0] == 8 else "ar"
    return None
