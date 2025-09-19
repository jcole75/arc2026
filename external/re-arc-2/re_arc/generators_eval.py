import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, Normalize


import os
import json
from .dsl import *
# from arc_constants import *
from random import choice, randint, sample, shuffle, uniform

from .verifiers_eval import *


global rng
rng = []



def format_grid(
    grid: List[List[int]]
) -> Grid:
    """
    type casting
    """
    return tuple(tuple(row) for row in grid)


def format_example(
    example: dict
) -> dict:
    """
    example data type
    """
    return {
        'input': format_grid(example['input']),
        'output': format_grid(example['output'])
    }


def format_task(
    task: dict
) -> dict:
    """
    task data type
    """
    return {
        'train': [format_example(example) for example in task['train']],
        'test': [format_example(example) for example in task['test']]
    }


def unifint(
    diff_lb: float,
    diff_ub: float,
    bounds: Tuple[int, int]
) -> int:
    """
    diff_lb: lower bound for difficulty, must be in range [0, diff_ub]
    diff_ub: upper bound for difficulty, must be in range [diff_lb, 1]
    bounds: interval [a, b] determining the integer values that can be sampled
    """
    a, b = bounds
    d = uniform(diff_lb, diff_ub)
    global rng
    rng.append(d)
    return min(max(a, round(a + (b - a) * d)), b)


################################################
################################################


def generate_00576224(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (1, 10))
    w = unifint(diff_lb, diff_ub, (1, 10))
    ns = unifint(diff_lb, diff_ub, (1, 10))
    syms = sample(interval(0, 10, 1), ns)
    gi = canvas(-1, (h, w))
    gi = paint(gi, {(choice(syms), ij) for ij in asindices(gi)})
    r1 = hconcat(hconcat(gi, gi), gi)
    vmi = vmirror(gi)
    r2 = hconcat(hconcat(vmi, vmi), vmi)
    go = vconcat(vconcat(r1, r2), r1)
    return {'input': gi, 'output': go}


def generate_009d5c81(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (7, 30))
    w = unifint(diff_lb, diff_ub, (7, 30))
    bgc, indicc, objc = sample(difference(interval(0, 10, 1), (2, 3, 7)), 3)
    gi = canvas(bgc, (h, w))
    tbt = asindices(canvas(-1, (3, 3)))
    mpr = (
        (tbt - corners(tbt), 2),
        (tbt - {(0, 1), (1, 0), (1, 2)}, 3),
        (tbt - {(1, 1), (2, 0), (2, 2)}, 7),
    )
    loci = randint(0, h-3)
    locj = randint(0, w-3)
    loc = (loci, locj)
    shp, col = choice(mpr)
    augm = choice((identity, cmirror, dmirror, hmirror, vmirror))
    plcdind = shift(augm(shp), loc)
    gi = fill(gi, indicc, plcdind)
    inds = (asindices(gi) - plcdind) - mapply(neighbors, plcdind)
    ncells = unifint(diff_lb, diff_ub, (7, len(inds)//2-1))
    obj = {choice(totuple(inds))}
    for k in range(ncells-1):
        obj.add(choice(totuple((inds-obj)&mapply(neighbors, obj))))
    gi = fill(gi, objc, obj)
    go = fill(gi, col, obj)
    go = fill(go, bgc, plcdind)
    return {'input': gi, 'output': go}


def generate_00dbd492(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (7, 30))
    w = unifint(diff_lb, diff_ub, (7, 30))
    nobjs = unifint(diff_lb, diff_ub, (1, (h * w) // 50))
    succ = 0
    tr = 0
    maxtr = 10 * nobjs
    bgc = choice(difference(interval(0, 10, 1), (3, 4, 8)))
    remc = difference(interval(0, 10, 1), (3, 4, 8, bgc))
    numc = unifint(diff_lb, diff_ub, (1, len(remc)))
    ccols = sample(remc, numc)
    gi = canvas(bgc, (h, w))
    go = canvas(bgc, (h, w))
    inds = asindices(gi)
    while succ < nobjs and tr < maxtr:
        tr += 1
        dim = choice((5, 7, 9))
        col = choice(ccols)
        cands = sfilter(inds, lambda ij: ij[0] <= h-dim and ij[1] <= w-dim)
        if len(cands) == 0:
            break
        loc = choice(totuple(cands))
        ring = box({loc, add(loc, dim-1)})
        if ring.issubset(inds) and center(ring) in inds:
            succ += 1
            inds = inds - (backdrop(ring) | mapply(neighbors, ring))
            go = fill(go, [8, 4, 3][dim//2-2], backdrop(ring))
            gi = fill(gi, col, ring | {center(ring)})
            go = fill(go, col, ring | {center(ring)})
    return {'input': gi, 'output': go}


def generate_03560426(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (6, 30))
    w = unifint(diff_lb, diff_ub, (6, 30))
    nc = unifint(diff_lb, diff_ub, (1, 9))
    bgc = randint(0, 9)
    cols = sample(remove(bgc, interval(0, 10, 1)), nc)
    nlocs = unifint(diff_lb, diff_ub, (1, min(h, w)//3))
    gi = canvas(bgc, (h, w))
    itv = interval(1, w-1, 1)
    locs = []
    for k in range(nlocs):
        if len(itv) == 0:
            break
        ch = choice(itv)
        locs.append(ch)
        itv = difference(itv, ((ch-1, ch, ch+1)))
    locs = sorted(locs)
    spep = []
    for sp, ep in zip([-1] + locs, locs + [w]):
        spep.append((sp+1, ep-1))
    toth = unifint(diff_lb, diff_ub, (2*len(spep), h+len(spep)-1))
    heights = [2 for k in range(len(spep))]
    while sum(heights) < toth:
        loc = randint(0, len(spep)-1)
        heights[loc] += 1
    for (sp, ep), hh in zip(spep, heights):
        gi = fill(gi, choice(cols), backdrop({(h-hh, sp), (h-1, ep)}))
    go = canvas(bgc, (h, w))
    objs = objects(gi, T, F, T)
    objsx = apply(normalize, order(objs, leftmost))
    sp = (0, 0)
    for o in objsx:
        go = paint(go, shift(o, sp))
        sp = add(sp, decrement(shape(o)))
    return {'input': gi, 'output': go}


def generate_05a7bcf2(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (10, 30))
    w = unifint(diff_lb, diff_ub, (5, 30))
    a, b, x, c, d = sorted(sample(interval(0, h-1, 1), 5))
    bgc, linc, scatterc, objc = sample(remove(3, interval(0, 10, 1)), 4)
    gi = canvas(bgc, (h, w))
    gi = fill(gi, linc, hfrontier((x, 0)))
    for j in sample(range(w), w):
        if j == 1:
            hh = d-1
        else:
            hh = randint(c, d)
        gi = fill(gi, scatterc, connect((d, j), (hh, j)))
    nobjs = unifint(diff_lb, diff_ub, (1, (w-2)//3))
    abcs = sorted(sample(interval(1, w-1, 1), nobjs * 3))
    for lm, rm in zip(abcs[::3], abcs[1::3]):
        bx = backdrop({(a, lm), (b, rm)})
        ncd = unifint(diff_lb, diff_ub, (0, len(bx)//2))
        nc = (len(bx)//2 + choice((+1, -1)) * ncd)
        nc = min(max(1, nc), len(bx))
        obj = {choice(totuple(bx))}
        for k in range(nc-1):
            obj.add(choice(totuple((bx-obj)&mapply(dneighbors, obj))))
        gi = fill(gi, objc, obj)
    objs = colorfilter(objects(gi, T, F, T), objc)
    go = identity(gi)
    brr = ofcolor(gi, linc)
    for obj in objs:
        bd = backdrop({ulcorner(obj), (x-1, rightmost(obj))})
        gox = fill(go, -1, bd - toindices(obj))
        mxo = mfilter(colorfilter(objects(gox, T, F, F), -1), rbind(adjacent, brr))
        go = fill(go, objc, mxo)
        go = fill(go, 3, obj)
    go = dmirror(go)
    gox = []
    for r in go:
        if 3 in r:
            r2 = r[:r.index(linc)] + repeat(linc, h - r.index(linc) - r.count(scatterc)) + repeat(scatterc, r.count(scatterc)) 
        else:
            r2 = r
        gox.append(r2)
    go = dmirror(tuple(gox))
    mf = choice((identity, rot90, rot180, rot270))
    gi = mf(gi)
    go = mf(go)
    return {'input': gi, 'output': go}


def generate_0607ce86(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (8, 30))
    w = unifint(diff_lb, diff_ub, (8, 30))
    oh = randint(2, h//2-1)
    ow = randint(2, w//2-1)
    nh = unifint(diff_lb, diff_ub, (2, h//(oh+1)))
    nw = unifint(diff_lb, diff_ub, (2, w//(ow+1)))
    nc = unifint(diff_lb, diff_ub, (2, min(8, oh * ow)))
    bgc = randint(0, 9)
    cols = sample(remove(bgc, interval(0, 10, 1)), nc)
    c = canvas(-1, (oh, ow))
    obj = {(choice(cols), ij) for ij in asindices(c)}
    loci = randint(0, h-((oh+1)*nh-1))
    locj = randint(0, w-((ow+1)*nw-1))
    loc = (loci, locj)
    gi = canvas(bgc, (h, w))
    for i in range(nh):
        for j in range(nw):
            ofs = multiply((i, j), (oh+1, ow+1))
            gi = paint(gi, shift(obj, add(loc, ofs)))
    go = identity(gi)
    ofc = ofcolor(gi, bgc)
    for pc, ij in obj:
        nfaults = unifint(diff_lb, diff_ub, (1, (nh * nw) // 2 - 1))
        locs = sample(totuple(asindices(canvas(-1, (nh, nw)))), nfaults)
        copts = totuple(remove(pc, frozenset(cols)))
        for nloc in locs:
            gi = fill(gi, choice(copts), {
                add(add(loc, ij), multiply(nloc, (oh+1, ow+1)))
            })
    nperts = unifint(diff_lb, diff_ub, (1, len(ofc) // 4))
    pobj = {(choice(cols), ij) for ij in sample(totuple(ofc), nperts)}
    gi = paint(gi, pobj)
    return {'input': gi, 'output': go}


def generate_0692e18c(diff_lb, diff_ub):
    fgc = randint(1, 9)
    h = unifint(diff_lb, diff_ub, (2, 5))
    w = unifint(diff_lb, diff_ub, (2, 5))
    gi = canvas(0, (h, w))
    dev = unifint(diff_lb, diff_ub, (0, (h*w)//2))
    nc = ((h*w)//2+choice((+1, -1))*dev)
    nc = min(max(1, dev), (h*w)-1)
    locs = frozenset(sample(asindices(gi), nc))
    gi = fill(gi, fgc, locs)
    go = canvas(0, (h**2, w**2))
    dlt = asindices(gi) - locs
    for loc in locs:
        go = fill(go, fgc, shift(dlt, multiply(loc, (h, w))))
    return {'input': gi, 'output': go}


def generate_070dd51e(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (5, 30))
    w = unifint(diff_lb, diff_ub, (5, 30))
    bgc = randint(0, 9)
    nc = unifint(diff_lb, diff_ub, (1, 9))
    cols = sample(remove(bgc, interval(0, 10, 1)), nc)
    gi = canvas(bgc, (h, w))
    go = canvas(bgc, (h, w))
    coblockm = {c: set() for c in cols}
    noccs = unifint(diff_lb, diff_ub, (1, (h * w) // 5))
    succ = 0
    tr = 0
    maxtr = 5 * noccs
    inds = asindices(gi)
    def isvalid(ij):
        a = connect(ij, add(ij, (0, 2))).issubset(inds)
        b = connect(ij, add(ij, (2, 0))).issubset(inds)
        c = connect(ij, add(ij, (0, -2))).issubset(inds)
        d = connect(ij, add(ij, (-2, 0))).issubset(inds)
        return a or b or c or d
    vlines = set()
    hlines = set()
    allns = set()
    while tr < maxtr and succ < noccs:
        tr += 1
        cands = sfilter(inds, isvalid)
        if len(cands) == 0:
            break
        copts = sfilter(cols, lambda c: len(cands - coblockm[c]) > 0)
        if len(copts) == 0:
            break
        sp = choice(totuple(cands))
        res = []
        for direc in dneighbors(ORIGIN):
            ofs = 0
            while add(sp, multiply(direc, ofs)) in inds:
                ofs += 1
            res.append((direc, ofs - 1))
        res2 = sfilter(res, lambda xy: xy[1] >= 2)
        direc, maxofs = choice(res2)
        ofs = randint(2, maxofs)
        ep = add(sp, multiply(direc, ofs))
        ln = connect(sp, ep)
        if any(ln.issubset(al) for al in allns):
            continue
        col = choice(copts)
        if sp in coblockm[col] or ep in coblockm[col]:
            continue
        gi = fill(gi, col, {sp, ep})
        inds = (inds - {sp, ep}) - (neighbors(sp) | neighbors(ep))
        hfvf = fork(combine, hfrontier, vfrontier)
        coblockm[col] |= hfvf(sp) | hfvf(ep)
        succ += 1
        if hline(ln):
            hlines |= recolor(col, ln)
        else:
            vlines |= recolor(col, ln)
        allns.add(ln)
    go = paint(go, hlines)
    go = paint(go, vlines)
    return {'input': gi, 'output': go}


def generate_08573cc6(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (3, 30))
    w = unifint(diff_lb, diff_ub, (3, 30))
    bgc, dotc, c1, c2 = sample(interval(0, 10, 1), 4)
    gi = canvas(bgc, (h, w))
    loci = randint(0, h-1)
    locj = randint(0, w-2)
    loc = (loci, locj)
    gi = fill(gi, c1, {loc})
    gi = fill(gi, c2, {add(loc, (0, 1))})
    occ = {loc, add(loc, (0, 1))}
    opts = asindices(gi) - (occ | outbox(occ))
    loc2 = choice(totuple(opts))
    gi = fill(gi, dotc, {loc2})
    go = fill(canvas(bgc, (h, w)), dotc, {loc2})
    direc = (0, -1)
    dist = 2
    mpr = {(0, -1): (1, 0), (1, 0): (0, 1), (0, 1): (-1, 0), (-1, 0): (0, -1)}
    sp = loc2
    inds = asindices(gi)
    while True:
        ep = add(sp, multiply(direc, dist))
        ln = connect(sp, ep)
        direc = mpr[direc]
        dist += 1
        go = fill(go, (c1, c2)[dist%2==0], ln - {sp})
        sp = ep
        if not ln.issubset(inds):
            break
    return {'input': gi, 'output': go}


def generate_0934a4d8(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (5, 15))
    w = unifint(diff_lb, diff_ub, (5, 15))
    oh = unifint(diff_lb, diff_ub, (3, (2*h)//3))
    ow = unifint(diff_lb, diff_ub, (3, (2*w)//3))
    gi = canvas(-1, (max(h, w)+1, max(h, w)+1))
    inds = asindices(gi)
    nc = unifint(diff_lb, diff_ub, (1, 8))
    bgc, patc = sample(interval(0, 10, 1), 2)
    remc = difference(interval(0, 10, 1), (bgc, patc))
    cols = sample(remc, nc)
    obj = {(choice(cols), ij) for ij in inds}
    gi = paint(gi, obj)
    gi = crop(gi, (0, 0), (h, w))
    gi = hconcat(gi, vmirror(gi))
    gi = vconcat(gi, hmirror(gi))
    gi = tuple(r[:-2] for r in gi[:-2])
    loci = randint(2, h-oh)
    locj = randint(2, w-ow)
    ptch = shift(asobject(canvas(patc, (oh, ow))), (loci, locj))
    go = subgrid(ptch, gi)
    gi = paint(gi, ptch)
    return {'input': gi, 'output': go}


def generate_09c534e7(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (6, 30))
    w = unifint(diff_lb, diff_ub, (6, 30))
    bgc = randint(0, 9)
    gi = canvas(bgc, (h, w))
    go = canvas(bgc, (h, w))
    nc = unifint(diff_lb, diff_ub, (2, 9))
    cols = sample(remove(bgc, interval(0, 10, 1)), nc)
    noccs = unifint(diff_lb, diff_ub, (1, (h*w)//25))
    inds = asindices(gi)
    tr = 0
    succ = 0
    maxtr = 10 * noccs
    while tr < maxtr and succ < noccs:
        tr += 1
        if len(inds) == 0:
            break
        oh = randint(3, h//2)
        ow = randint(3, w//2)
        loc = choice(totuple(inds))
        obj = backdrop({loc, add(loc, (oh-1, ow-1))})
        if obj.issubset(inds) and len(inds) - len(obj) > (h*w)//2+1:
            succ += 1
            gi = fill(gi, cols[0], obj)
            inds = inds - backdrop(outbox(obj))
    ofc = ofcolor(gi, cols[0])
    ofc = sfilter(ofc, lambda ij: neighbors(ij).issubset(ofc))
    pats = set()
    for hh in range(3, h//2+1):
        cc = canvas(bgc, (hh, 3))
        cc = fill(cc, cols[0], hfrontier((0, 0)) | hfrontier((hh-1, 0)))
        pats.add(asobject(cc))
    for ww in range(3, w//2+1):
        cc = canvas(bgc, (3, ww))
        cc = fill(cc, cols[0], vfrontier((0, 0)) | vfrontier((0, ww-1)))
        pats.add(asobject(cc))
    links = set()
    for pat in pats:
        occs = occurrences(gi, pat)
        links |= apply(compose(inbox, lbind(shift, pat)), occs)
    choslinks = []
    nlinks = randint(0, len(links))
    for k in range(nlinks):
        if len(links) == 0:
            break
        link = choice(totuple(links))
        choslinks.append(link)
        links = remove(link, links)
        links = sfilter(links, lambda l: flip(adjacent(l, link)))
    go = fill(gi, cols[0], merge(frozenset(choslinks)))
    objs = colorfilter(objects(go, T, F, F), cols[0])
    for obj in objs:
        outc, inc = sample(cols, 2)
        gi = fill(gi, outc, obj)
        go = fill(go, outc, obj)
        inds = toindices(obj)
        insides = sfilter(inds, lambda ij: neighbors(ij).issubset(inds)) & ofc
        loc = choice(totuple(insides))
        gi = fill(gi, inc, {loc})
        go = fill(go, inc, insides)
    return {'input': gi, 'output': go}


def generate_0a1d4ef5(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (8, 30))
    w = unifint(diff_lb, diff_ub, (8, 30))
    oh = randint(3, h//2)
    ow = randint(3, w//2)
    nh = unifint(diff_lb, diff_ub, (2, h//(oh+1)))
    nw = unifint(diff_lb, diff_ub, (2, w//(ow+1)))
    ncols = unifint(diff_lb, diff_ub, (3, 10))
    cols = sample(interval(0, 10, 1), ncols)
    nbgcs = randint(2, ncols-1)
    bgcs = cols[:nbgcs]
    fgcs = cols[nbgcs:]
    gi = canvas(-1, (h, w))
    bgobj = {(choice(bgcs), ij) for ij in asindices(gi)}
    go = canvas(-1, (nh, nw))
    goinds = asindices(go)
    gobj = {(choice(fgcs), ij) for ij in goinds}
    go = paint(go, gobj)
    gi = paint(gi, bgobj)
    loci = randint(0, h-(oh+1)*nh)
    locj = randint(0, w-(ow+1)*nw)
    loc = (loci, locj)
    indsx = asindices(canvas(-1, (oh, ow)))
    for col, ij in gobj:
        plcd = shift(indsx, add(loc, multiply(ij, (oh+1, ow+1))))
        hh = randint(3, oh)
        ww = randint(3, ow)
        locix = randint(0, oh-hh)
        locjx = randint(0, ow-ww)
        bd = backdrop({add(ulcorner(plcd), (locix, locjx)), add(ulcorner(plcd), (locix+hh-1, locjx+ww-1))})
        gi = fill(gi, col, bd)
    return {'input': gi, 'output': go}


def generate_0a2355a6(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (5, 30))
    w = unifint(diff_lb, diff_ub, (5, 30))
    bgc = choice(interval(5, 10, 1) + (0,))
    remc = remove(bgc, interval(0, 10, 1))
    gi = canvas(bgc, (h, w))
    go = canvas(bgc, (h, w))
    nc = unifint(diff_lb, diff_ub, (1, 9))
    cols = sample(remc, nc)
    inds = asindices(gi)
    noccs = max(1, unifint(diff_lb, diff_ub, (1, (h * w) // 30)))
    succ = 0
    tr = 0
    maxtr = 5 * noccs
    while tr < maxtr and succ < noccs:
        tr += 1
        cands = sfilter(inds, lambda ij: neighbors(ij).issubset(inds))
        if len(cands) == 0:
            break
        sp = choice(totuple(cands))
        obj = backdrop(neighbors(sp))
        ncells = unifint(diff_lb, diff_ub, (1, 15))
        for k in range(ncells):
            lc = choice(totuple(obj))
            if neighbors(lc).issubset(inds):
                obj |= backdrop(neighbors(lc))
        if obj.issubset(inds):
            succ += 1
            col = choice(cols)
            nholes = randint(randint(1, 4), 4)
            holes = []
            remobj = obj
            for k in range(nholes):
                holecands = sfilter(remobj, lambda ij: neighbors(ij).issubset(remobj))
                if len(holecands) == 0:
                    break
                hole = initset(choice(totuple(holecands)))
                holesize = randint(1, randint(1, 4))
                for k2 in range(holesize-1):
                    ccands = mapply(dneighbors, hole) & remobj
                    ccands = sfilter(ccands, lambda ij: neighbors(ij).issubset(remobj))
                    if len(ccands) == 0:
                        break
                    hole = insert(choice(totuple(ccands)), hole)
                holes.append(hole)
                remobj = difference(remobj, hole)
            resobj = obj - merge(frozenset(holes))
            gi = fill(gi, col, resobj)
            go = fill(go, [1, 3, 2, 4][len(holes)-1], resobj)
            inds = (inds - obj) - mapply(neighbors, obj)
    return {'input': gi, 'output': go}


def generate_0b17323b(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (5, 30))
    w = unifint(diff_lb, diff_ub, (5, 30))
    cols = remove(2, interval(0, 10, 1))
    bgc = choice(cols)
    remc = remove(bgc, cols)
    gi = canvas(bgc, (h, w))
    cands = totuple(connect((0, 0), (h-3, 0)) | connect((0, 0), (0, w-3)))
    cands = order(cands, lambda ij: manhattan({ij}, {(0, 0)}))
    pos = unifint(diff_lb, diff_ub, (0, len(cands)-1))
    sp = cands[pos]
    ln = shoot(sp, (1, 1)) & asindices(gi)
    period = randint(1, len(ln)//3)
    ln = order(ln, first)[::period]
    nout = unifint(diff_lb, diff_ub, (1, len(ln)-2))
    gi = paint(gi, {(choice(remc), ij) for ij in ln[:len(ln)-nout]})
    go = fill(gi, 2, ln[len(ln)-nout:])
    rf = choice((identity, rot90, rot180, rot270, dmirror, cmirror, hmirror, vmirror))
    gi = rf(gi)
    go = rf(go)
    return {'input': gi, 'output': go}


def generate_0bb8deee(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (5, 30))
    w = unifint(diff_lb, diff_ub, (5, 30))
    oh = unifint(diff_lb, diff_ub, (2, (h-1)//2))
    ow = unifint(diff_lb, diff_ub, (2, (w-1)//2))
    bgc, linc, c1, c2, c3, c4 = sample(interval(0, 10, 1), 6)
    gi = canvas(bgc, (h, w))
    loci = randint(oh, h-oh-1)
    locj = randint(ow, w-ow-1)
    gi = fill(gi, linc, hfrontier((loci, 0)))
    gi = fill(gi, linc, vfrontier((0, locj)))
    objs = []
    goc = canvas(bgc, (oh, ow))
    inds = asindices(goc)
    for k in range(4):
        obj = {choice(totuple(inds))}
        nc = unifint(diff_lb, diff_ub, (1, (oh * ow) - 1))
        for k in range(nc-1):
            obj.add(choice(totuple((inds-obj)&mapply(neighbors, obj))))
        while shape(obj) != (oh, ow):
            obj.add(choice(totuple((inds-obj)&mapply(neighbors, obj))))
        objs.append(frozenset(obj))
    go1 = fill(goc, c1, objs[0])
    go2 = fill(goc, c2, objs[1])
    go3 = fill(goc, c3, objs[2])
    go4 = fill(goc, c4, objs[3])
    go = vconcat(hconcat(go1, go2), hconcat(go3, go4))
    loc1 = (randint(0, loci-oh), randint(0, locj-ow))
    loc2 = (randint(0, loci-oh), randint(locj+1, w-ow))
    loc3 = (randint(loci+1, h-oh), randint(0, locj-ow))
    loc4 = (randint(loci+1, h-oh), randint(locj+1, w-ow))
    gi = fill(gi, c1, shift(objs[0], loc1))
    gi = fill(gi, c2, shift(objs[1], loc2))
    gi = fill(gi, c3, shift(objs[2], loc3))
    gi = fill(gi, c4, shift(objs[3], loc4))
    return {'input': gi, 'output': go}


def generate_0becf7df(diff_lb, diff_ub):
    bgc, c1, c2, c3, c4 = sample(interval(0, 10, 1), 5)
    h = unifint(diff_lb, diff_ub, (5, 30))
    w = unifint(diff_lb, diff_ub, (5, 30))
    gi = canvas(bgc, (h, w))
    loci = randint(0, h-2)
    locj = randint(0, w-2)
    loc = (loci, locj)
    gi = fill(gi, c1, {add(loc, (0, 0))})
    gi = fill(gi, c2, {add(loc, (0, 1))})
    gi = fill(gi, c3, {add(loc, (1, 0))})
    gi = fill(gi, c4, {add(loc, (1, 1))})
    bd = backdrop({loc, increment(loc)})
    inds = ofcolor(gi, bgc) - outbox(bd)
    nc = unifint(diff_lb, diff_ub, (1, len(inds)//2-1))
    cells = {choice(totuple(inds))}
    for k in range(nc-1):
        cells.add(choice(totuple((inds-cells)&mapply(neighbors, cells))))
    if len(cells) == 4:
        while shape(cells) == (2, 2):
            cells = {choice(totuple(inds))}
            for k in range(nc-1):
                cells.add(choice(totuple((inds-cells)&mapply(neighbors, cells))))
    obj = {(choice((c1, c2, c3, c4)), ij) for ij in cells}
    gi = paint(gi, obj)
    mp = {c1: c2, c2: c1, c3: c4, c4: c3}
    obj2 = {(mp[c], ij) for c, ij in obj}
    go = paint(gi, obj2)
    return {'input': gi, 'output': go}


def generate_0c786b71(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (1, 15))
    w = unifint(diff_lb, diff_ub, (1, 15))
    nc = unifint(diff_lb, diff_ub, (1, 10))
    cols = sample(interval(0, 10, 1), nc)
    gi = canvas(-1, (h, w))
    obj = {(choice(cols), ij) for ij in asindices(gi)}
    gi = paint(gi, obj)
    go = hconcat(vmirror(gi), gi)
    go = vconcat(hmirror(go), go)
    return {'input': gi, 'output': go}


def generate_0c9aba6e(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (2, 14))
    w = unifint(diff_lb, diff_ub, (2, 30))
    bgc, linc, c1, c2 = sample(remove(8, interval(0, 10, 1)), 4)
    cc = canvas(bgc, (h, w))
    mp = (h*w)//2
    n1d = unifint(diff_lb, diff_ub, (0, mp))
    n1 = max(1, min(h*w-1, choice((+1, -1))*n1d + mp))
    n2d = unifint(diff_lb, diff_ub, (0, mp))
    n2 = max(1, min(h*w-1, choice((+1, -1))*n2d + mp))
    locs1 = sample(totuple(asindices(cc)), n1)
    locs2 = sample(totuple(asindices(cc)), n2)
    g1 = fill(cc, c1, locs1)
    g2 = fill(cc, c2, locs2)
    br = canvas(linc, (1, w))
    gi = vconcat(vconcat(g1, br), g2)
    go = fill(cc, 8, asindices(cc) - (set(locs1) | set(locs2)))
    if choice((True, False)):
        gi = dmirror(gi)
        go = dmirror(go)
    return {'input': gi, 'output': go}


def generate_0d87d2a6(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (5, 30))
    w = unifint(diff_lb, diff_ub, (5, 30))
    bgc, dotc = sample(interval(0, 10, 1), 2)
    remc = difference(interval(0, 10, 1), (bgc, dotc))
    nc = unifint(diff_lb, diff_ub, (1, 8))
    remc = sample(remc, nc)
    gi = canvas(bgc, (h, w))
    go = canvas(bgc, (h, w))
    ilocs = sample(interval(1, h-1, 1), randint(1, h//5))
    jlocs = sample(interval(1, w-1, 1), randint(1, w//5))
    fronts = set()
    for i in ilocs:
        gi = fill(gi, dotc, {(i, 0), (i, w-1)})
        f = hfrontier((i, 0))
        go = fill(go, dotc, f)
        fronts |= f
    for j in jlocs:
        gi = fill(gi, dotc, {(0, j), (h-1, j)})
        f = vfrontier((0, j))
        go = fill(go, dotc, f)
        fronts |= f
    nobjs = unifint(diff_lb, diff_ub, (1, (h*w)//10))
    tr = 0
    succ = 0
    maxtr = 10 * nobjs
    inds = ofcolor(gi, bgc)
    while tr < maxtr and succ < nobjs:
        tr += 1
        oh = randint(2, h//2)
        ow = randint(2, w//2)
        cands = sfilter(inds, lambda ij: ij[0] <= h - oh and ij[1] <= w - ow)
        if len(cands) == 0:
            break
        loc = choice(totuple(cands))
        obj = backdrop({loc, add(loc, (oh-1, ow-1))})
        if obj.issubset(inds):
            succ += 1
            col = choice(remc)
            gi = fill(gi, col, obj)
            inds = inds - backdrop(outbox(obj))
            if len(outbox(obj) & fronts) > 0:
                go = fill(go, dotc, obj)
            else:
                go = fill(go, col, obj)
    return {'input': gi, 'output': go}


def generate_0e671a1a(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (3, 30))
    w = unifint(diff_lb, diff_ub, (3, 30))
    nbgcs = unifint(diff_lb, diff_ub, (1, 6))
    bgcs = sample(difference(interval(0, 10, 1), (2, 3, 4, 5)), nbgcs)
    gi = canvas(-1, (h, w))
    inds = asindices(gi)
    bgobj = {(choice(bgcs), ij) for ij in inds}
    gi = paint(gi, bgobj)
    yloc = choice(totuple(inds))
    gi = fill(gi, 4, {yloc})
    go = identity(gi)
    noccs = unifint(diff_lb, diff_ub, (1, min(h, w) - 1))
    inds = inds - (hfrontier(yloc) | vfrontier(yloc))
    for k in range(noccs):
        if len(inds) == 0:
            break
        loc = choice(totuple(inds))
        col = choice((2, 3))
        bx = box({yloc, loc}) - {yloc, loc}
        if col == 2:
            go = fill(go, 5, hfrontier(loc) & bx)
            go = fill(go, 5, vfrontier(yloc) & bx)
        else:
            go = fill(go, 5, vfrontier(loc) & bx)
            go = fill(go, 5, hfrontier(yloc) & bx)
        gi = fill(gi, col, {loc})
        go = fill(go, col, {loc})
        inds = inds - (hfrontier(loc) | vfrontier(loc))
    return {'input': gi, 'output': go}


def generate_0f63c0b9(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (3, 30))
    w = unifint(diff_lb, diff_ub, (3, 30))
    noccs = unifint(diff_lb, diff_ub, (1, h//3))
    opts = interval(0, h, 1)
    ilocs = sorted(sample(interval(0, h, 1), noccs))
    bgc = randint(0, 9)
    copts = remove(bgc, interval(0, 10, 1))
    ncs = unifint(diff_lb, diff_ub, (1, 9))
    copts = sample(copts, ncs)
    gi = canvas(bgc, (h, w))
    go = canvas(bgc, (h, w))
    objs = []
    inds = asindices(gi)
    for i in ilocs:
        col = choice(copts)
        loc = (i, randint(0, w-1))
        gi = fill(gi, col, {loc})
        obj = recolor(col, hfrontier(loc) & inds)
        objs.append(obj)
        go = paint(go, obj)
    toass = ofcolor(go, bgc) & box(asindices(go))
    for ij in toass:
        vm = valmin(objs, lambda o: manhattan(o, {ij}))
        ofvm = sfilter(objs, lambda o: manhattan(o, {ij}) == vm)
        sel = color(argmin(ofvm, lowermost))
        go = fill(go, sel, {ij})
    return {'input': gi, 'output': go}


def generate_103eff5b(diff_lb, diff_ub):
    while True:
        h = unifint(diff_lb, diff_ub, (6, 30))
        w = unifint(diff_lb, diff_ub, (6, 30))
        bgc, fgc = sample(interval(0, 10, 1), 2)
        remc = difference(interval(0, 10, 1), (bgc, fgc))
        ncols = unifint(diff_lb, diff_ub, (2, 8))
        remc = sample(remc, ncols)
        oh = randint(2, h//2)
        ow = randint(2, w//2)
        loci = choice((randint(0, h//2-oh), randint(h//2, h-oh)))
        locj = choice((randint(0, w//2-ow), randint(w//2, w-ow)))
        loc = (loci, locj)
        lrc = add(loc, (oh-1, ow-1))
        bd = backdrop({loc, lrc})
        gi = canvas(bgc, (h, w))
        mp = (oh*ow)//2
        ncd = unifint(diff_lb, diff_ub, (0, mp))
        nc = max(2, min(oh*ow-1, mp + choice((+1, -1)) * ncd))
        obj = {choice(totuple(bd))}
        for k in range(nc-1):
            obj.add(choice(totuple((bd-obj)&mapply(neighbors, obj))))
        if obj == hmirror(obj) and obj == vmirror(obj):
            continue
        if obj == dmirror(obj) and obj == cmirror(obj):
            continue
        objc = sorted(obj)
        objc = {(remc[0], objc[0]), (remc[1], objc[1])} | {(choice(remc), ij) for ij in objc[2:]}
        gi = paint(gi, objc)
        ofc = ofcolor(gi, bgc) - mapply(neighbors, obj)
        orient = choice((identity, rot90, rot180, rot270))
        wg = orient(paint(canvas(bgc, shape(objc)), normalize(objc)))
        ub = max(1, min(h, w)//max(oh, ow))
        fac = unifint(diff_lb, diff_ub, (1, ub))
        wg = upscale(wg, fac)
        reso = toobject(asindices(wg) - ofcolor(wg, bgc), wg)
        resn = toindices(reso)
        go = None
        for k in range(20):
            loc = choice(totuple(ofc))
            plcd = shift(resn, loc)
            if plcd.issubset(ofc):
                gi = fill(gi, fgc, plcd)
                go = paint(gi, shift(reso, loc))
                break
        if go is not None:
            break
    return {'input': gi, 'output': go}


def generate_11e1fe23(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (5, 30))
    w = unifint(diff_lb, diff_ub, (5, 30))
    d = unifint(diff_lb, diff_ub, (5, min(h, w)))
    if d % 2 == 0:
        d -= 1
    bgc, c1, c2, c3, c4 = sample(remove(5, interval(0, 10, 1)), 5)
    gi = canvas(bgc, (h, w))
    loci = randint(0, h-d)
    locj = randint(0, w-d)
    loc = (loci, locj)
    bx = box({loc, add(loc, d-1)})
    plcs = sample(totuple(corners(bx)), randint(3, 4))
    cp = center(bx)
    nb = ineighbors(cp)
    for cor, col in zip(plcs, (c1, c2, c3, c4)):
        gi = fill(gi, col, {cor})
    go = fill(gi, 5, {cp})
    for cor, col in zip(plcs, (c1, c2, c3, c4)):
        go = fill(go, col, {argmin(nb, lambda x: manhattan({x}, {cor}))})
    return {'input': gi, 'output': go}


def generate_12422b43(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (4, 30))
    w = unifint(diff_lb, diff_ub, (4, 30))
    nc = unifint(diff_lb, diff_ub, (2, 8))
    cols = sample(remove(5, interval(0, 10, 1)), nc+1)
    bgc = cols[0]
    cols = cols[1:]
    oh = unifint(diff_lb, diff_ub, (2, h//3*2))
    p = unifint(diff_lb, diff_ub, (1, oh-1))
    jloc = randint(0, w-1)
    gi = canvas(bgc, (h, w))
    ln = connect((0, jloc), (p-1, jloc))
    gi = fill(gi, 5, ln)
    inds = ofcolor(gi, bgc) & asindices(canvas(-1, (oh, w))) & (backdrop(inbox(asindices(gi))) | connect((0, 1), (0, w-2)))
    nc = unifint(diff_lb, diff_ub, (1, len(inds)//2))
    obj = {choice(totuple(sfilter(inds, matcher(first, 0))))}
    for k in range(nc):
        cands = (inds-obj)&mapply(neighbors, obj)
        if len(cands) == 0:
            break
        obj.add(choice(totuple(cands)))
    while lowermost(obj) < p:
        cands = (inds-obj)&mapply(neighbors, obj)
        if len(cands) == 0:
            break
        obj.add(choice(totuple(cands)))
    obj = {(choice(cols), ij) for ij in obj}
    gi = paint(gi, obj)
    pobj = sfilter(obj, lambda cij: cij[1][0] < p)
    go = identity(gi)
    oh = lowermost(obj)+1
    for k in range(h//p+1):
        go = paint(go, shift(pobj, (oh+k*p, 0)))
    rf = choice((identity, rot90, rot180, rot270))
    gi = rf(gi)
    go = rf(go)
    return {'input': gi, 'output': go}


def generate_12997ef3(diff_lb, diff_ub):
    bgc, objc = sample(interval(0, 10, 1), 2)
    h = unifint(diff_lb, diff_ub, (6, 30))
    w = unifint(diff_lb, diff_ub, (6, 30))
    oh = unifint(diff_lb, diff_ub, (2, h//3))
    ow = unifint(diff_lb, diff_ub, (2, w//3))
    loci = randint(0, h-oh)
    locj = randint(0, w-ow)
    loc = (loci, locj)
    bd = backdrop({loc, add(loc, (oh-1, ow-1))})
    nc = unifint(diff_lb, diff_ub, (1, oh*ow-1))
    obj = {choice(totuple(bd))}
    for k in range(nc-1):
        obj.add(choice(totuple((bd-obj)&mapply(neighbors, obj))))
    while shape(obj) != (oh, ow):
        obj.add(choice(totuple((bd-obj)&mapply(neighbors, obj))))
    numc = unifint(diff_lb, diff_ub, (2, 8))
    remc = sample(difference(interval(0, 10, 1), (bgc, objc)), numc)
    gi = canvas(bgc, (h, w))
    gi = fill(gi, objc, obj)
    maxn = 30//ow
    cands = set(interval(0, h, 1)) - apply(first, obj)
    cands = remove(uppermost(obj)-1, cands)
    cands = remove(lowermost(obj)+1, cands)
    iloc = choice(totuple(cands))
    maxn = min(maxn, w//2)
    nreps = unifint(diff_lb, diff_ub, (2, maxn))
    locs = sorted(sample(interval(0, w, 1), nreps))
    gos = []
    canv = canvas(bgc, shape(obj))
    no = normalize(obj)
    forbc = -1
    for jloc in locs:
        col = choice(remove(forbc, remc))
        gi = fill(gi, col, {(iloc, jloc)})
        go = fill(canv, col, no)
        gos.append(go)
        forbc = col
    go = canvas(-1, (oh, 1))
    for gox in gos:
        go = hconcat(go, gox)
    go = dmirror(dmirror(go)[1:])
    mf = choice((identity, rot90, rot180, rot270))
    gi = mf(gi)
    go = mf(go)
    return {'input': gi, 'output': go}


def generate_12eac192(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (3, 30))
    w = unifint(diff_lb, diff_ub, (3, 30))
    nc = unifint(diff_lb, diff_ub, (2, 8))
    cols = sample(difference(interval(0, 10, 1), (0, 3)), nc)
    gi = canvas(0, (h, w))
    go = canvas(0, (h, w))
    nobjs = unifint(diff_lb, diff_ub, (1, (h*w)//4))
    inds = asindices(gi)
    for k in range(nobjs):
        if len(inds) == 0:
            break
        loc = choice(totuple(inds))
        obj = {loc}
        ncells = randint(1, 4)
        for k in range(ncells-1):
            cands = (inds-obj)&mapply(dneighbors, obj)
            if len(cands) == 0:
                break
            obj.add(choice(totuple(cands)))
        siz = len(obj)
        col = choice(cols)
        gi = fill(gi, col, obj)
    objs = objects(gi, T, F, F)
    objs = objs - colorfilter(objs, 0)
    res = mfilter(objs, lambda o: size(o) < 3)
    go = fill(gi, 3, res)
    return {'input': gi, 'output': go}


def generate_136b0064(diff_lb, diff_ub):
    while True:
        nh = unifint(diff_lb, diff_ub, (1, 5))
        nw = unifint(diff_lb, diff_ub, (1, 3))
        bgc, dotc, frontc = sample(interval(0, 10, 1), 3)
        remc = difference(interval(0, 10, 1), (bgc, dotc, frontc))
        nc = unifint(diff_lb, diff_ub, (1, 7))
        remc = sample(remc, nc)
        gi = canvas(bgc, decrement(multiply(4, (nh, nw))))
        gi2 = canvas(bgc, decrement(multiply(4, (nh, nw))))
        mpr = {
            frozenset({(0, 0), (0, 1), (1, 0), (1, 2), (2, 1)}): frozenset({(0, 0), (0, 1), (0, 2)}),
            frozenset({(0, 0), (1, 0), (2, 0), (2, 1), (2, 2), (1, 2), (0, 2)}): frozenset({(0, 0), (0, -1)}),
            frozenset({(0, 0), (0, 2), (1, 1), (2, 1)}): frozenset({(0, 0), (1, 0)}),
            frozenset({(0, 0), (0, 1), (0, 2), (1, 1), (2, 0), (2, 2)}): frozenset({(0, 0), (0, -1), (0, -2), (0, -3)})
        }
        mpr2 = {
            frozenset({(0, 0), (0, 1), (1, 0), (1, 2), (2, 1)}): (1, 2),
            frozenset({(0, 0), (1, 0), (2, 0), (2, 1), (2, 2), (1, 2), (0, 2)}): (1, -1),
            frozenset({(0, 0), (0, 2), (1, 1), (2, 1)}): (2, 0),
            frozenset({(0, 0), (0, 1), (0, 2), (1, 1), (2, 0), (2, 2)}): (1, -3)
        }
        mpr = [(k, v) for k, v in mpr.items()]
        obj = {(dotc, (0, 0))}
        sp = (1, 0)
        for j in range(nw):
            for i in range(nh):
                loc = multiply((i, j), 4)
                col = choice(remc)
                io, oo = choice(mpr)
                gi = fill(gi, col, shift(io, loc))
                obj |= shift(recolor(col, oo), sp)
                sp = add(sp, mpr2[io])
        obj = normalize(obj)
        shp = shape(obj)
        hh, ww = shape(obj)
        h, w = shape(gi)
        if hh > h or ww > w:
            continue
        loci = randint(0, h-hh)
        locj = randint(0, w-ww)
        locc = (loci, locj)
        plcd = shift(obj, locc)
        gi2 = fill(gi2, dotc, sfilter(plcd, matcher(first, dotc)))
        br = canvas(frontc, (h, 1))
        a, b = sample((gi, gi2), 2)
        gi = hconcat(hconcat(a, br), b)
        go = paint(gi2, plcd)
        break
    return {'input': gi, 'output': go}


def generate_13713586(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (3, 30))
    w = unifint(diff_lb, diff_ub, (3, 30))
    bgc, barc = sample(interval(0, 10, 1), 2)
    remc = difference(interval(0, 10, 1), (bgc, barc))
    gi = canvas(bgc, (h, w))
    br = hfrontier(toivec(h-1))
    gi = fill(gi, barc, br)
    go = identity(gi)
    nobjs = unifint(diff_lb, diff_ub, (1, min(8, h-1, w-2)))
    remc = sample(remc, nobjs)
    objszes = sorted(sample(interval(1, w-1, 1), nobjs))[::-1]
    objlocs = sorted(sample(interval(0, h-1, 1), nobjs))
    for iloc, sz, col in zip(objlocs, objszes, remc):
        locj = randint(0, w-sz)
        ln = connect((iloc, locj), (iloc, locj+sz-1))
        gi = fill(gi, col, ln)
        go = fill(go, col, mapply(rbind(shoot, DOWN), ln) - br)
    rf = choice((identity, rot90, rot180, rot270))
    gi = rf(gi)
    go = rf(go)
    return {'input': gi, 'output': go}


def generate_137f0df0(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (5, 30))
    w = unifint(diff_lb, diff_ub, (5, 30))
    oh = unifint(diff_lb, diff_ub, (3, h))
    ow = unifint(diff_lb, diff_ub, (3, w))
    dlth = unifint(diff_lb, diff_ub, (0, h//3))
    dltw = unifint(diff_lb, diff_ub, (0, w//3))
    oh -= dlth
    ow -= dltw
    oh = max(oh, 3)
    ow = max(ow, 3)
    cols = difference(interval(0, 10, 1), (1, 2))
    bgc = choice(cols)
    remc = remove(bgc, cols)
    nc = unifint(diff_lb, diff_ub, (1, 7))
    remc = sample(remc, nc)
    wg = canvas(remc[0], (oh, ow))
    nhfronts = unifint(diff_lb, diff_ub, (1, oh//2))
    nwfronts = unifint(diff_lb, diff_ub, (1, ow//2))
    ilocs = sample(interval(1, oh-1, 1), nhfronts)
    jlocs = sample(interval(1, ow-1, 1), nwfronts)
    for i in ilocs:
        wg = fill(wg, bgc, hfrontier(toivec(i)))
    for j in jlocs:
        wg = fill(wg, bgc, vfrontier(tojvec(j)))
    obj = ofcolor(wg, remc[0])
    loci = randint(0, h-oh)
    locj = randint(0, w-ow)
    loc = (loci, locj)
    gi = canvas(bgc, (h, w))
    plcd = shift(obj, loc)
    gi = fill(gi, remc[0], plcd)
    objs = colorfilter(objects(gi, T, F, F), remc[0])
    for obj in objs:
        gi = fill(gi, choice(remc), obj)
    go = identity(gi)
    for i in ilocs:
        go = fill(go, 1, hfrontier(add(loc, toivec(i))))
    for j in jlocs:
        go = fill(go, 1, vfrontier(add(loc, tojvec(j))))
    go = fill(go, 2, backdrop(plcd) - plcd)
    return {'input': gi, 'output': go}


def generate_140c817e(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (3, 30))
    w = unifint(diff_lb, diff_ub, (3, 30))
    nobjs = unifint(diff_lb, diff_ub, (1, (h*w)//(h+w)))
    bgc, objc = sample(difference(interval(0, 10, 1), (2, 3)), 2)
    gi = canvas(bgc, (h, w))
    inds = asindices(gi)
    succ = 0
    tr = 0
    maxtr = 10 * nobjs
    forb = set()
    locs = set()
    while succ < nobjs and tr < maxtr:
        tr += 1
        if len(inds) == 0:
            break
        loc = choice(totuple(inds))
        bd = insert(loc, neighbors(loc))
        if len(forb & bd) == 0:
            succ += 1
            locs.add(loc)
            forb |= bd
    gi = fill(gi, objc, locs)
    ff = fork(combine, hfrontier, vfrontier)
    res = mapply(ff, locs)
    go = fill(gi, objc, res)
    go = fill(go, 2, locs)
    go = fill(go, 3, mapply(ineighbors, locs))
    return {'input': gi, 'output': go}


def generate_14754a24(diff_lb, diff_ub):
    while True:
        h = unifint(diff_lb, diff_ub, (6, 30))
        w = unifint(diff_lb, diff_ub, (6, 30))
        bgc, crossc = sample(difference(interval(0, 10, 1), (2, 5)), 2)
        gi = canvas(bgc, (h, w))
        noccs = unifint(diff_lb, diff_ub, (1, (h*w)//25))
        inds = asindices(gi)
        inds = inds | outbox(inds)
        succ = 0
        tr = 0
        maxtr = 10 * noccs
        objs = []
        while tr < maxtr and succ < noccs:
            tr += 1
            if len(inds) == 0:
                break
            loc = choice(totuple(inds))
            obj = insert(loc, dneighbors(loc))
            if obj.issubset(inds):
                succ += 1
                inds = inds - (obj | mapply(neighbors, obj))
                objs.append(obj)
        ofc = ofcolor(gi, bgc) - mapply(neighbors, ofcolor(gi, crossc))
        nnoise = unifint(diff_lb, diff_ub, (1, len(ofc)//4*3))
        noise = sample(totuple(ofc), nnoise)
        gi = fill(gi, 5, noise)
        go = identity(gi)
        fullind = asindices(gi)
        for obj in objs:
            ndec = unifint(diff_lb, diff_ub, (1, 3))
            noccl = 5 - ndec
            obj2 = frozenset(sample(obj, noccl))
            gi = fill(gi, 5, obj)
            go = fill(go, 5, obj)
            isgrey = ofcolor(gi, 5)
            if obj2.issubset(fullind) and (max(shape(obj2)) > 2 or all(not shift(obj, ij).issubset(isgrey) for ij in apply(double, ineighbors((0, 0))))):
                gi = fill(gi, crossc, obj2)
                go = fill(go, crossc, obj2)
                go = fill(go, 2, obj - obj2)
                if len(obj2) == 2:
                    if hline(obj2):
                        if add(LEFT, ulcorner(obj2)) in obj:
                            gi = fill(gi, bgc, {add(RIGHT, lrcorner(obj2))})
                            go = fill(go, bgc, {add(RIGHT, lrcorner(obj2))})
                        else:
                            gi = fill(gi, bgc, {add(LEFT, ulcorner(obj2))})
                            go = fill(go, bgc, {add(LEFT, ulcorner(obj2))})
                    elif vline(obj2):
                        if add(UP, ulcorner(obj2)) in obj:
                            gi = fill(gi, bgc, {add(DOWN, lrcorner(obj2))})
                            go = fill(go, bgc, {add(DOWN, lrcorner(obj2))})
                        else:
                            gi = fill(gi, bgc, {add(UP, ulcorner(obj2))})
                            go = fill(go, bgc, {add(UP, ulcorner(obj2))})
                    elif shape(obj2) == (2, 2):
                        gi = fill(gi, bgc, delta(obj2) - obj)
                        go = fill(go, bgc, delta(obj2) - obj)
        if crossc in palette(gi):
            break
    return {'input': gi, 'output': go}


def generate_15113be4(diff_lb, diff_ub):
    oh = randint(2, 4)
    ow = randint(2, 4)
    noccsh = unifint(diff_lb, diff_ub, (3, 30//(oh+1)))
    noccsw = unifint(diff_lb, diff_ub, (3, 30//(ow+1)))
    inds = asindices(canvas(-1, (oh, ow)))
    bgc, linc, indicc, objc = sample(interval(1, 10, 1), 4)
    h, w = (oh+1)*noccsh-1, (ow+1)*noccsw-1
    gi = canvas(bgc, (h, w))
    nc = randint(1, oh*ow-1)
    objX = frozenset(sample(totuple(inds), nc))
    for i in range(oh, h, oh+1):
        gi = fill(gi, linc, hfrontier(toivec(i)))
    for j in range(ow, w, ow+1):
        gi = fill(gi, linc, vfrontier(tojvec(j)))
    go = identity(gi)
    marklocs = sample(totuple(asindices(canvas(-1, (noccsh, noccsw)))), unifint(diff_lb, diff_ub, (1, (noccsh*noccsw)//2)))
    for i, j in asindices(canvas(-1, (noccsh, noccsw))):
        ncels = randint(1, oh*ow-1)
        obj = frozenset(sample(totuple(inds), ncels))
        if (i, j) in marklocs:
            obj |= objX
        plcd = shift(obj, multiply((i, j), (oh+1, ow+1)))
        gi = fill(gi, objc, plcd)
        go = fill(go, objc, plcd)
        if objX.issubset(obj):
            go = fill(go, indicc, shift(objX, multiply((i, j), (oh+1, ow+1))))
    loci = choice((0, noccsh-2))
    locj = choice((0, noccsw-2))
    ulc = multiply((loci, locj), (oh+1, ow+1))
    lrc = add(ulc, (2*oh, 2*ow))
    bd = backdrop({ulc, lrc})
    xx = apply(double, objX)
    xx = xx | shift(xx, (0, 1)) | shift(xx, (1, 0)) | shift(xx, (1, 1))
    bd2 = bd & box(asindices(gi))
    ulcF = ulcorner(bd - box(asindices(gi)))
    gi = fill(gi, bgc, bd)
    go = fill(go, bgc, bd)
    gi = fill(gi, linc, bd2)
    go = fill(go, linc, bd2)
    gi = fill(gi, indicc, shift(xx, ulcF))
    go = fill(go, indicc, shift(xx, ulcF))
    return {'input': gi, 'output': go}


def generate_15663ba9(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (6, 30))
    w = unifint(diff_lb, diff_ub, (6, 30))
    bgc = choice(difference(interval(0, 10, 1), (2, 4)))
    remc = remove(bgc, difference(interval(0, 10, 1), (2, 4)))
    nc = unifint(diff_lb, diff_ub, (1, 7))
    remc = sample(remc, nc)
    gi = canvas(bgc, (h, w))
    go = canvas(bgc, (h, w))
    nobjs = unifint(diff_lb, diff_ub, (1, (h*w)//36))
    succ = 0
    tr = 0
    maxtr = 5 * nobjs
    inds = asindices(gi)
    while succ < nobjs and tr < maxtr:
        tr += 1
        if len(inds) == 0:
            break
        loc = choice(totuple(inds))
        obj = {loc}
        nadds = randint(2, 12)
        for k in range(nadds):
            cands = sfilter(obj, lambda ij: neighbors(ij).issubset(inds))
            if len(cands) == 0:
                break
            chloc = choice(totuple(cands))
            obj |= insert(chloc, neighbors(chloc))
        if obj.issubset(inds) and len(obj) > 1:
            succ += 1
            col = choice(remc)
            remo = sfilter(obj, lambda ij: not neighbors(ij).issubset(obj))
            gi = fill(gi, col, remo)
            go = fill(go, col, remo)
            inds = (inds - obj) - mapply(neighbors, obj)
    objs = objects(gi, T, F, F)
    bgo = colorfilter(objs, bgc)
    inobjsb = sfilter(bgo, compose(flip, rbind(bordering, gi)))
    outobjs = merge(bgo - inobjsb)
    inobjs = merge(inobjsb)
    remos = objs - bgo
    A = mapply(toindices, remos) - mapply(dneighbors, toindices(inobjs))
    B = mapply(toindices, remos) - mapply(dneighbors, toindices(outobjs) | outbox(asindices(gi)))
    go = fill(gi, 4, A)
    go = fill(go, 2, B)
    return {'input': gi, 'output': go}


def generate_15696249(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (2, 5))
    w = unifint(diff_lb, diff_ub, (2, 5))
    ncols = unifint(diff_lb, diff_ub, (3, 9))
    cols = sample(interval(1, 10, 1), ncols)
    frontc = cols[0]
    remc = cols[1:]
    gi = canvas(-1, (h, w))
    nilocs = unifint(diff_lb, diff_ub, (0, h//2))
    njlocs = unifint(diff_lb, diff_ub, (0, w//2))
    if nilocs == 0 and njlocs == 0:
        nilocs, njlocs = sample((0, 1), 2)
    ilocs = sample(interval(0, h, 1), nilocs)
    jlocs = sample(interval(0, w, 1), njlocs)
    for iloc in ilocs:
        gi = fill(gi, frontc, hfrontier((iloc, 0)))
    for jloc in jlocs:
        gi = fill(gi, frontc, vfrontier((0, jloc)))
    ofc = ofcolor(gi, -1)
    obj = {(choice(remc), ij) for ij in ofc}
    gi = paint(gi, obj)
    while len(frontiers(gi)) > len(ilocs) + len(jlocs):
        obj = {(choice(remc), ij) for ij in ofc}
        gi = paint(gi, obj)
    locs = mapply(toindices, frontiers(gi))
    go = canvas(0, (h*h, w*w))
    gio = asobject(gi)
    for ij in locs:
        go = paint(go, shift(gio, multiply(ij, (h, w))))
    return {'input': gi, 'output': go}


def generate_16b78196(diff_lb, diff_ub):
    while True:
        bgc, frontc = sample(interval(0, 10, 1), 2)
        remc = difference(interval(0, 10, 1), (bgc, frontc))
        h = unifint(diff_lb, diff_ub, (20, 30))
        w = unifint(diff_lb, diff_ub, (20, 30))
        gi = canvas(bgc, (h, w))
        def makepieces(hh, ww):
            inds = shift(asindices(canvas(1, (hh-2, ww))), (1, 0))
            A = connect((0, 0), (0, ww-1))
            B = connect((hh-1, 0), (hh-1, ww-1))
            while len(inds) > 0:
                acands = sfilter(inds, lambda ij: ij in shift(A, (1, 0)))
                bcands = sfilter(inds, lambda ij: ij in shift(B, (-1, 0)))
                if len(acands) > 0 and len(bcands) > 0:
                    if choice((True, False)):
                        A = insert(choice(totuple(acands)), A)
                    else:
                        B = insert(choice(totuple(bcands)), B)
                elif len(acands) > 0:
                    A = insert(choice(totuple(acands)), A)
                else:
                    B = insert(choice(totuple(bcands)), B)
                inds = inds - (A | B)
            if A == backdrop(A) or B == backdrop(B):
                return makepieces(hh, ww)
            return A, B
        def makegroup(npieces, hh, ww, cols):
            group = []
            pws = [3 for k in range(npieces-1)]
            while sum(pws) < hh + npieces - 1:
                iloc = randint(0, npieces-2)
                pws[iloc] += 1
            ofs = 0
            for hh2 in pws:
                A, B = makepieces(hh2, ww)
                if len(group) == 0:
                    group.append(A)
                else:
                    group[-1] |= shift(A, (ofs, 0))
                group.append(shift(B, (ofs, 0)))
                ofs += hh2-1
            return frozenset(frozenset(recolor(c, o) for c, o in zip(cols, group)))
        loci = randint(4, h//3*2-3)
        locib = loci
        fh = randint(5, max(5, min(6, h//4)))
        locic = loci+fh-1
        for i in range(loci, loci+fh):
            gi = fill(gi, frontc, hfrontier((i, 0)))
        objs = colorfilter(objects(gi, T, F, F), bgc)
        cands = sfilter(objs, lambda o: height(o) >= 6)
        nc = unifint(diff_lb, diff_ub, (1, len(cands)))
        dests = sample(totuple(cands), nc)
        blckd = tuple()
        go = identity(gi)
        allobjs = set()
        for d in dests:
            oh = height(d)
            hh = unifint(diff_lb, diff_ub, (3, oh-1))
            ww = unifint(diff_lb, diff_ub, (3, 5))
            npieces = unifint(diff_lb, diff_ub, (3, max(3, hh//3)))
            cols = sample(remc, npieces)
            objsx = makegroup(npieces, hh, ww, cols)
            loci = randint(0, oh-hh)
            opts = difference(interval(0, w-ww+1, 1), blckd)
            opts = sfilter(opts, lambda kk: set(interval(kk, kk+ww, 1)).issubset(set(opts)))
            locj = choice(opts)
            blckd = interval(locj, locj+ww, 1)
            if uppermost(d) == 0:
                oflc = first(colorfilter(objsx, cols[-1]))
                loc = (lowermost(d) - height(merge(objsx)) + 2, leftmost(d)+locj)
                while(uppermost(shift(oflc, loc))) < locib:
                    loc = add(loc, (1, 0))
                loc = add(loc, (1, 0))
                objsx = remove(oflc, objsx)
            else:
                ofuc = first(colorfilter(objsx, cols[0]))
                loc = (uppermost(d)-1, leftmost(d)+locj)
                while(lowermost(shift(ofuc, loc))) > locic:
                    loc = add(loc, (-1, 0))
                loc = add(loc, (-1, 0))
                objsx = remove(ofuc, objsx)
            allobjs |= set(objsx)
            plcd = shift(merge(objsx), loc)
            go = paint(go, plcd)
        gi = fill(gi, bgc, asindices(gi) - ofcolor(go, frontc))
        inds = ofcolor(gi, bgc) - mapply(dneighbors, ofcolor(gi, frontc))
        succ = True
        for obj in order(allobjs, size)[::-1]:
            objn = normalize(obj)
            cands = sfilter(inds, lambda ij: toindices(shift(objn, ij)).issubset(inds))
            if len(cands) == 0:
                succ = False
                break
            loc = choice(totuple(cands))
            plcd = shift(objn, loc)
            gi = paint(gi, plcd)
            plcdi = toindices(plcd)
            inds = (inds - plcdi) - mapply(neighbors, plcdi)
        if not succ:
            continue
        ndist = unifint(diff_lb, diff_ub, (1, w//2))
        for k in range(ndist):
            ofbgc = ofcolor(gi, bgc) & ofcolor(go, bgc)
            offgc = ofcolor(gi, frontc)
            if choice((True, False)):
                cands = mapply(dneighbors, offgc) & ofbgc
                if len(cands) == 0:
                    break
                loc = choice(totuple(cands))
                gi = fill(gi, frontc, {loc})
                go = fill(go, frontc, {loc})
            else:
                cands = mapply(dneighbors, ofbgc) & offgc
                if len(cands) == 0:
                    break
                loc = choice(totuple(cands))
                gi = fill(gi, bgc, {loc})
                go = fill(go, bgc, {loc})
        if size(colorfilter(objects(gi, T, F, F), frontc)) > 1:
            continue
        rf = choice((identity, rot90, rot180, rot270))
        gi = rf(gi)
        go = rf(go)
        break
    return {'input': gi, 'output': go}


def generate_17b80ad2(diff_lb, diff_ub):
    bgc = choice(remove(5, interval(0, 10, 1)))
    remc = difference(interval(0, 10, 1), (bgc, 5))
    h = unifint(diff_lb, diff_ub, (3, 30))
    w = unifint(diff_lb, diff_ub, (3, 30))
    gi = canvas(bgc, (h, w))
    nl = unifint(diff_lb, diff_ub, (1, w//2))
    jlocs = sample(interval(1, w-1, 1), nl)
    for j in jlocs:
        gi = fill(gi, 5, {(0, j)})
    inds = ofcolor(gi, bgc)
    noccs = unifint(diff_lb, diff_ub, (1, len(inds)//4))
    locs = sample(totuple(inds), noccs)
    nc = unifint(diff_lb, diff_ub, (1, 8))
    remc = sample(remc, nc)
    obj = {(choice(remc), ij) for ij in locs}
    gi = paint(gi, obj)
    go = identity(gi)
    for j in jlocs:
        lastc = 5
        for i in range(h):
            col = index(gi, (i, j))
            if col == bgc:
                go = fill(go, lastc, {(i, j)})
            else:
                lastc = col
    rf = choice((identity, rot90, rot180, rot270))
    gi = rf(gi)
    go = rf(go)
    return {'input': gi, 'output': go}


def generate_17cae0c1(diff_lb, diff_ub):
    nh = unifint(diff_lb, diff_ub, (1, 10))
    nw = unifint(diff_lb, diff_ub, (1, 10))
    nc = unifint(diff_lb, diff_ub, (1, 9))
    cols = sample(interval(1, 10, 1), nc)
    gi = canvas(0, (3*nh, 3*nw))
    mpr = {
        3: neighbors(UNITY),
        4: initset(UNITY),
        9: connect(TWO_BY_ZERO, ZERO_BY_TWO),
        1: connect(TWO_BY_ZERO, TWO_BY_TWO),
        6: connect(ORIGIN, ZERO_BY_TWO)
    }
    ocols = list(mpr.keys())
    go = canvas(0, (nh, nw))
    obj = {(choice(ocols), ij) for ij in asindices(go)}
    go = paint(go, obj)
    for col, ij in obj:
        col2 = choice(cols)
        shp = mpr[col]
        gi = fill(gi, col2, shift(shp, multiply(3, ij)))
    go = upscale(go, 3)
    return {'input': gi, 'output': go}


def generate_18419cfa(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (10, 30))
    w = unifint(diff_lb, diff_ub, (10, 30))
    bgc = randint(0, 9)
    nc = unifint(diff_lb, diff_ub, (1, 9))
    cols = sample(remove(bgc, interval(0, 10, 1)), nc)
    nobjs = unifint(diff_lb, diff_ub, (1, (h*w)//30))
    succ = 0
    tr = 0
    maxtr = 5 * nobjs
    gi = canvas(bgc, (h, w))
    go = canvas(bgc, (h, w))
    inds = asindices(gi)
    while tr < maxtr and succ < nobjs:
        tr += 1
        oh = unifint(diff_lb, diff_ub, (7, 9))
        ow = unifint(diff_lb, diff_ub, (7, 9))
        cands = sfilter(inds, lambda ij: 0 < ij[0] < h - oh and 0 < ij[1] < w - ow)
        if len(cands) == 0:
            continue
        loc = choice(totuple(cands))
        obj = box({loc, add(loc, (oh-1, ow-1))})
        bd = backdrop(obj)
        if bd.issubset(inds) and mapply(dneighbors, bd).issubset(inds):
            col = choice(cols)
            col2 = choice(cols)
            gg = canvas(bgc, (oh-4, ow-4))
            indsx = asindices(gg)
            nc = unifint(diff_lb, diff_ub, (1, len(indsx)//2))
            indsy = sample(totuple(indsx), nc)
            mirf = choice((vmirror, hmirror))
            gg = fill(gg, col2, indsy)
            gg2 = fill(gg, col2, ofcolor(mirf(gg), col2))
            if choice((True, False)):
                gg = mirf(gg)
                gg2 = mirf(gg2)
            inobj = asobject(gg)
            outobj = asobject(gg2)
            lloc = add(2, loc)
            if mirf == vmirror:
                ln1 = connect(add(DOWN, ulcorner(obj)), add(UP, llcorner(obj)))
                ofss = (0, ow-1)
            else:
                ln1 = connect(add(RIGHT, ulcorner(obj)), add(LEFT, urcorner(obj)))
                ofss = (oh-1, 0)
            ln1 = ln1 - corners(ln1)
            ln1 = ln1 - corners(ln1)
            while True:
                ln12 = ln1 - corners(ln1)
                if len(ln12) == 0 or choice((True, False)):
                    break
                else:
                    ln1 = ln12
            ln2 = shift(ln1, ofss)
            if mirf == vmirror:
                res = shift(ln1, (0, -1)) | shift(ln2, (0, 1))
                res = shift(res, (-1, 0)) | shift(res, (1, 0)) | res
            else:
                res = shift(ln1, (-1, 0)) | shift(ln2, (1, 0))
                res = shift(res, (0, -1)) | shift(res, (0, 1)) | res
            obj = (obj | res) - (ln1 | ln2)
            if obj.issubset(inds):
                succ += 1
                gi = fill(gi, col, obj)
                go = fill(go, col, obj)
                gi = paint(gi, shift(inobj, lloc))
                go = paint(go, shift(outobj, lloc))
                inds = inds - (mapply(dneighbors, obj) | backdrop(inbox(obj)))
    return {'input': gi, 'output': go}


def generate_184a9768(diff_lb, diff_ub):
    while True:
        h = unifint(diff_lb, diff_ub, (15, 30))
        w = unifint(diff_lb, diff_ub, (15, 30))
        nobjs = unifint(diff_lb, diff_ub, (1, (h*w)//100))
        succ = 0
        tr = 0
        maxtr = 5 * nobjs
        bgc = choice(remove(5, interval(0, 10, 1)))
        remc = difference(interval(0, 10, 1), (bgc, 5))
        nc = unifint(diff_lb, diff_ub, (2, 8))
        remc = sample(remc, nc)
        gi = canvas(bgc, (h, w))
        inds = asindices(gi)
        while tr < maxtr and succ < nobjs:
            tr += 1
            oh = randint(8, 13)
            ow = randint(8, 13)
            cands = sfilter(inds, lambda ij: ij[0] <= h - oh and ij[1] <= w - ow)
            if len(cands) == 0:
                break
            loc = choice(totuple(cands))
            obj = backdrop({loc, add(loc, (oh-1, ow-1))})
            if obj.issubset(inds):
                succ += 1
                col = choice(remc)
                gi = fill(gi, col, obj)
                inds = inds - backdrop(outbox(obj))
        objs = sfilter(objects(gi, T, F, F), lambda o: len(o) == height(o) * width(o))
        smobjs = []
        fullsuc = True
        for obj in objs:
            oh, ow = shape(obj)
            objc = color(obj)
            wg = canvas(objc, (oh, ow))
            nsobjs = randint(1, 5)
            indsx = asindices(wg) - box(asindices(wg))
            ssucc = 0
            for k in range(nsobjs):
                oh2 = randint(1, oh//2+1)
                ow2 = randint(1, ow//2+1)
                cands = sfilter(indsx, lambda ij: ij[0] <= oh - oh2 and ij[1] <= ow - ow2)
                if len(cands) == 0:
                    break
                locx = choice(totuple(cands))
                objx = backdrop({locx, add(locx, (oh2-1, ow2-1))})
                if objx.issubset(indsx):
                    ssucc += 1
                    inc = choice(remove(objc, remc))
                    wg = fill(wg, inc, objx)
                    smobjs.append(recolor(inc, shift(objx, ulcorner(obj))))
                    indsx = indsx - objx
            if ssucc == 0:
                fullsuc = False
            gi = paint(gi, shift(asobject(wg), ulcorner(obj)))
        if not fullsuc:
            continue
        go = identity(gi)
        gi = fill(gi, bgc, merge(frozenset(smobjs)))
        plocs = ofcolor(go, bgc) - mapply(neighbors, asindices(go) - ofcolor(go, bgc))
        succ = True
        for smobj in smobjs:
            smobj = normalize(smobj)
            smobji = toindices(smobj)
            cands = sfilter(plocs, lambda ij: shift(smobji, ij).issubset(plocs))
            if len(cands) == 0:
                succ = False
                break
            loc = choice(totuple(cands))
            gi = paint(gi, shift(smobj, loc))
            plocs = plocs - (shift(smobji, loc) | mapply(neighbors, shift(smobji, loc)))
        plocs = ofcolor(gi, bgc) - mapply(neighbors, asindices(gi) - ofcolor(gi, bgc))
        if len(plocs) > 3:
            ndists = unifint(diff_lb, diff_ub, (1, len(plocs)//3))
        else:
            ndists = 0
        gi = fill(gi, 5, sample(totuple(plocs), ndists))
        if succ:
            break
    return {'input': gi, 'output': go}


def generate_195ba7dc(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (2, 30))
    w = unifint(diff_lb, diff_ub, (2, 14))
    linc, fgc = sample(interval(2, 10, 1), 2)
    c = canvas(0, (h, w))
    ncs = []
    for k in range(2):
        ncd = unifint(diff_lb, diff_ub, (0, (h*w)//2))
        nc = (h*w)//2 + choice((+1, -1)) * ncd
        nc = max(1, min(h*w-1, nc))
        ncs.append(nc)
    nc1, nc2 = ncs
    locs1 = sample(asindices(c), nc1)
    locs2 = sample(asindices(c), nc2)
    lh = fill(c, fgc, locs1)
    rh = fill(c, fgc, locs2)
    br = canvas(linc, (h, 1))
    gi = hconcat(hconcat(lh, br), rh)
    go = fill(c, 1, set(locs1) | set(locs2))
    if choice((True, False)):
        gi = dmirror(gi)
        go = dmirror(go)
    return {'input': gi, 'output': go}


def generate_1990f7a8(diff_lb, diff_ub):
    oh = unifint(diff_lb, diff_ub, (2, 5))
    ow = unifint(diff_lb, diff_ub, (2, 5))
    h = unifint(diff_lb, diff_ub, (3*oh, 30))
    w = unifint(diff_lb, diff_ub, (3*ow, 30))
    nc = unifint(diff_lb, diff_ub, (1, 9))
    bgc = randint(0, 9)
    cols = sample(remove(bgc, interval(0, 10, 1)), nc)
    gi = canvas(bgc, (h, w))
    inds = asindices(canvas(-1, (oh, ow)))
    while True:
        objs = []
        for k in range(4):
            obj = {choice(totuple(inds))}
            while shape(obj) != (oh, ow):
                obj.add(choice(totuple((inds-obj)&mapply(neighbors, obj))))
            for k in range(randint(0, len(inds) - len(obj))):
                obj.add(choice(totuple((inds-obj)&mapply(neighbors, obj))))
            obj = frozenset({(choice(cols), ij) for ij in obj})
            objs.append(obj)
        if len(frozenset(objs)) == 4:
            break
    o1, o2, o3, o4 = objs
    go = canvas(bgc, (oh*2+1, ow*2+1))
    go = paint(go, shift(o1, (0, 0)))
    go = paint(go, shift(o2, (0, ow+1)))
    go = paint(go, shift(o3, (oh+1, 0)))
    go = paint(go, shift(o4, (oh+1, ow+1)))
    loci = randint(0, h-2*oh-1)
    locj = randint(0, w-2*ow-1)
    loc = (loci, locj)
    plcd = shift(asobject(go), loc)
    gi = paint(gi, plcd)
    oc1 = first(occurrences(gi, o1 | recolor(bgc, delta(o1))))
    oc2 = first(occurrences(gi, o2 | recolor(bgc, delta(o2))))
    oc3 = first(occurrences(gi, o3 | recolor(bgc, delta(o3))))
    oc4 = first(occurrences(gi, o4 | recolor(bgc, delta(o4))))
    l1 = choice(totuple(backdrop({(0, 0), oc1})))
    l2 = choice(totuple(backdrop({(0, oc2[1]), (oc2[0], w-ow)})))
    l3 = choice(totuple(backdrop({(oc3[0], 0), (h-oh, oc3[1])})))
    l4 = choice(totuple(backdrop({oc4, (h-oh, w-ow)})))
    gi = paint(fill(gi, bgc, shift(o1, oc1)), shift(o1, l1))
    gi = paint(fill(gi, bgc, shift(o2, oc2)), shift(o2, l2))
    gi = paint(fill(gi, bgc, shift(o3, oc3)), shift(o3, l3))
    gi = paint(fill(gi, bgc, shift(o4, oc4)), shift(o4, l4))
    return {'input': gi, 'output': go}


def generate_19bb5feb(diff_lb, diff_ub):
    goh = unifint(diff_lb, diff_ub, (2, 10))
    gow = unifint(diff_lb, diff_ub, (2, 10))
    bgc, sqc = sample(interval(0, 10, 1), 2)
    remc = difference(interval(0, 10, 1), (bgc, sqc))
    gi = canvas(sqc, (goh*2+1, gow*2+1))
    go = canvas(bgc, (goh, gow))
    ndists = unifint(diff_lb, diff_ub, (0, min(goh, gow)))
    dists = set()
    opts = asindices(go)
    for k in range(ndists):
        loc = choice(totuple(opts))
        dists.add(loc)
        opts = opts - (hfrontier(loc) | vfrontier(loc))
    for i in range(goh):
        for j in range(gow):
            if (i, j) not in dists:
                col = choice(remc)
                go = fill(go, col, {(i, j)})
                gi = fill(gi, col, {(2*i+1, 2*j+1)})
    h, w = shape(gi)
    fullinh = randint(h+1, 29)
    fullinw = randint(w+1, 29)
    for k in range(fullinh-h):
        idx = randint(0, h-1+k)
        gi = gi[:idx] + gi[idx:idx+1] + gi[idx:]
    gi = dmirror(gi)
    for k in range(fullinw-w):
        idx = randint(0, w-1+k)
        gi = gi[:idx] + gi[idx:idx+1] + gi[idx:]
    gi = dmirror(gi)
    hh = unifint(diff_lb, diff_ub, (fullinh+1, 30))
    ww = unifint(diff_lb, diff_ub, (fullinw+1, 30))
    gix = canvas(bgc, (hh, ww))
    loci = randint(0, hh-fullinh)
    locj = randint(0, ww-fullinw)
    loc = (loci, locj)
    gi = paint(gix, shift(asobject(gi), loc))
    return {'input': gi, 'output': go}


def generate_1a2e2828(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (3, 30))
    w = unifint(diff_lb, diff_ub, (3, 30))
    nfronts = unifint(diff_lb, diff_ub, (2, 9))
    cols = sample(interval(0, 10, 1), nfronts+1)
    bgc = cols[0]
    cols = cols[1:]
    gi = canvas(bgc, (h, w))
    for col in cols:
        sp = randint(1, len(gi)-2)
        ep = randint(1, len(gi)-2)
        sp, ep = sorted((sp, ep))
        for i in range(sp, ep+1):
            gi = fill(gi, col, hfrontier((i, 0)))
        gi = dmirror(gi)
    go = canvas(col, (1, 1))
    return {'input': gi, 'output': go}


def generate_1a6449f1(diff_lb, diff_ub):
    while True:
        h = unifint(diff_lb, diff_ub, (10, 30))
        w = unifint(diff_lb, diff_ub, (10, 30))
        nobjs = unifint(diff_lb, diff_ub, (1, (h*w)//25))
        bgc = randint(0, 9)
        remc = remove(bgc, interval(0, 10, 1))
        nc = unifint(diff_lb, diff_ub, (2, 9))
        remc = sample(remc, nc)
        gi = canvas(bgc, (h, w))
        succ = 0
        tr = 0
        maxtr = 5 * nobjs
        maxdim = -1
        inds = asindices(gi)
        while succ < nobjs and tr < maxtr:
            tr += 1
            oh = randint(4, h//2)
            ow = randint(4, w//2)
            dim = oh * ow
            if dim == maxdim:
                continue
            cands = sfilter(inds, lambda ij: ij[0] <= h-oh and ij[1] <= w-ow)
            if len(cands) == 0:
                break
            loc = choice(totuple(cands))
            obj = box({loc, add(loc, (oh-1, ow-1))})
            if obj.issubset(inds):
                col = choice(remc)
                succ += 1
                gi = fill(gi, col, obj)
                maxdim = max(dim, maxdim)
                if dim == maxdim:
                    gobj = obj
                inds = (inds - backdrop(obj)) - mapply(dneighbors, obj)
        ofc = ofcolor(gi, bgc)
        namt = unifint(diff_lb, diff_ub, (0, len(ofc)//2))
        nlocs = sample(totuple(ofc), namt)
        nobj = {(choice(remc), ij) for ij in nlocs}
        gi = paint(gi, nobj)
        go = trim(subgrid(gobj, gi))
        if gobj.issubset(toindices(argmax(objects(gi, T, F, T), size))):
            break
    return {'input': gi, 'output': go}


def generate_1acc24af(diff_lb, diff_ub):
    while True:
        h = unifint(diff_lb, diff_ub, (10, 30))
        w = unifint(diff_lb, diff_ub, (10, 30))
        nobjs = unifint(diff_lb, diff_ub, (2, w//4))
        loci = randint(2, h//2)
        maxoh = h//3
        maxow = w//3
        objs = []
        bgc, linc = sample(remove(2, interval(0, 10, 1)), 2)
        remc = difference(interval(0, 10, 1), (2, bgc, linc))
        nc = unifint(diff_lb, diff_ub, (1, len(remc)))
        remc = sample(remc, nc)
        for k in range(nobjs):
            oh = randint(2, maxoh)
            ow = randint(1, maxow)
            inds = asindices(canvas(-1, (oh, ow)))
            nc = randint(2, oh*ow)
            obj = {choice(totuple(inds))}
            for k2 in range(nc-1):
                obj.add(choice(totuple((inds-obj)&mapply(dneighbors, obj))))
            obj = normalize(obj)
            objs.append(obj)
        gi = canvas(bgc, (h, w))
        gi = fill(gi, linc, mapply(rbind(shoot, UP), hfrontier((loci, 0))))
        ofs = randint(0, 2)
        chobjs = []
        finds = asindices(gi)
        for obj in objs:
            plcd = shift(obj, (randint(loci+2, h-height(obj)), ofs))
            if not plcd.issubset(finds):
                break
            chobjs.append(plcd)
            gi = fill(gi, choice(remc), plcd)
            ofs += width(obj) + choice((1, 2))
        nobjs2 = randint(1, len(chobjs)-1)
        chobjs2 = sample(chobjs, nobjs2)
        go = identity(gi)
        freeinds = interval(1, w-1, 1)
        def fits(obj, marker):
            for B in (identity, vmirror):
                for A in (identity, dmirror, cmirror, hmirror):
                    xx = normalize(B(A(obj)))
                    res = sfilter(xx, lambda ij: ij[0] < height(marker))
                    if normalize(res) == marker:
                        return True
            return False
        for obj in chobjs2:
            aumf = compose(choice((identity, vmirror)), choice((identity, dmirror, cmirror, hmirror)))
            obj2 = normalize(aumf(obj))
            inset = randint(1, min(loci-1, height(obj2)))
            kinds = normalize(sfilter(obj2, lambda ij: ij[0] < inset))
            www = width(inds)
            cands = sfilter(freeinds, lambda x: set(interval(x, x+www, 1)).issubset(set(freeinds)))
            if len(cands) > 0:
                ll = choice(cands)
                plcdx = shift(kinds, (loci-inset+1, ll))
                gix = fill(gi, bgc, plcdx)
                gox = fill(go, bgc, plcdx)
                res = mfilter(frozenset(chobjs), lambda oo: fits(oo, kinds))
                gox = fill(gox, 2, res)
                if len(set(remc) & palette(gox)) > 0:
                    freeinds = difference(freeinds, interval(ll-1, ll+www+1, 1))
                    gi = gix
                    go = gox
        pal = palette(go)
        ofc = ofcolor(gi, linc) | outbox(asindices(gi))
        tof = sfilter(ofc, lambda ij: neighbors(ij).issubset(ofc))
        gi = fill(gi, bgc, tof)
        go = fill(go, bgc, tof)
        if uppermost(ofcolor(gi, linc)) == 0:
            continue
        rf = choice((identity, rot90, rot180, rot270, dmirror, cmirror, hmirror, vmirror))
        gi = rf(gi)
        go = rf(go)
        if len(colorfilter(objects(gi, T, F, T), linc)) > 1 or 2 not in pal:
            continue
        break
    return {'input': gi, 'output': go}


def generate_1c02dbbe(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (5, 30))
    w = unifint(diff_lb, diff_ub, (5, 30))
    bgc, sqc = sample(interval(0, 10, 1), 2)
    remc = difference(interval(0, 10, 1), (bgc, sqc))
    gi = canvas(bgc, (h, w))
    oh = unifint(diff_lb, diff_ub, (3, h-2))
    ow = unifint(diff_lb, diff_ub, (3, w-2))
    loci = randint(1, h-oh-1)
    locj = randint(1, w-ow-1)
    loc = (loci, locj)
    sq = backdrop({loc, add(loc, (oh-1, ow-1))})
    gi = fill(gi, sqc, sq)
    ncrns = unifint(diff_lb, diff_ub, (1, 4))
    cnrs = sample(totuple(corners(sq)), ncrns)
    cols = sample(remc, ncrns)
    remsq = sq
    pts = sample(totuple(sq), ncrns)
    ob = outbox(sq)
    cob = corners(ob)
    go = identity(gi)
    for cr, co in zip(cnrs, cols):
        p = argmin(pts, lambda po: (po[0] - cr[0]) ** 2 + (po[1] - cr[1]) ** 2)
        p1 = argmin(cob, lambda po: manhattan({po}, {cr}))
        bdx = backdrop({cr, p})
        if bdx.issubset(remsq):
            gi = fill(gi, co, {cr, *sfilter(ob, lambda ij: ij in (hfrontier(p) | vfrontier(p)) & (hfrontier(p1) | vfrontier(p1)))})
            go = fill(go, co, sfilter(sq, lambda ij: ij in bdx))
            remsq = remsq - bdx
    return {'input': gi, 'output': go}


def generate_1c0d0a4b(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (1, 7))
    w = unifint(diff_lb, diff_ub, (1, 7))
    bgc = choice(remove(2, interval(0, 10, 1)))
    gi = canvas(bgc, (h*4+1, w*4+1))
    go = canvas(bgc, (h*4+1, w*4+1))
    inds = asindices(canvas(-1, (3, 3)))
    for i in range(h):
        for j in range(w):
            nc = randint(1, 8)
            ofs = (1+4*i, 1+4*j)
            obj = shift(sample(totuple(inds), nc), ofs)
            col = choice(remove(bgc, interval(0, 10, 1)))
            gi = fill(gi, col, obj)
            go = fill(go, 2, shift(inds, ofs) - obj)
    return {'input': gi, 'output': go}


def generate_1c56ad9f(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (4, 30))
    w = unifint(diff_lb, diff_ub, (4, 30))
    oh = unifint(diff_lb, diff_ub, (2, h-2))
    ow = unifint(diff_lb, diff_ub, (2, w-2))
    bgc = randint(0, 9)
    loci = randint(1, h-oh-1)
    locj = randint(1, w-ow-1)
    loc = (loci, locj)
    bd = backdrop({loc, add(loc, (oh-1, ow-1))})
    nc = unifint(diff_lb, diff_ub, (1, 9))
    cols = sample(remove(bgc, interval(0, 10, 1)), nc)
    c = canvas(bgc, (h, w))
    ncels = unifint(diff_lb, diff_ub, (1, len(bd)))
    obj = {choice(totuple(bd))}
    for k in range(ncels-1):
        obj.add(choice(totuple((bd-obj)&mapply(dneighbors, obj))))
    obj = {(choice(cols), ij) for ij in obj}
    gi = paint(c, obj)
    go = canvas(bgc, (h, w))
    for i, idx in enumerate(range(lowermost(obj), uppermost(obj)-1, -1)):
        row = sfilter(obj, lambda cij: cij[1][0] == idx)
        if (i % 2) == 0:
            ofs = 0
        if (i % 4) == 1:
            ofs = -1
        if (i % 4) == 3:
            ofs = 1
        go = paint(go, shift(row, (0, ofs)))
    return {'input': gi, 'output': go}


def generate_1d0a4b61(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (10, 30))
    w = unifint(diff_lb, diff_ub, (10, 30))
    fdh = unifint(diff_lb, diff_ub, (2, h//4))
    fdw = unifint(diff_lb, diff_ub, (2, w//4))
    gi = canvas(-1, (h, w))
    frontc = choice(interval(1, 10, 1))
    noisec = 0
    remc = remove(noisec, interval(0, 10, 1))
    spi = randint(0, fdh-1)
    spj = randint(0, fdw-1)
    for i in range(spi, h, fdh):
        gi = fill(gi, frontc, hfrontier(toivec(i)))
    for j in range(spj, w, fdw):
        gi = fill(gi, frontc, vfrontier(tojvec(j)))
    objs = colorfilter(objects(gi, T, F, F), -1)
    resobjs = sfilter(objs, matcher(shape, (fdh-1, fdw-1)))
    objb = asindices(canvas(-1, (fdh-1, fdw-1)))
    nc = unifint(diff_lb, diff_ub, (1, 8))
    cols = sample(remc, nc)
    while set(cols) == {frontc}:
        cols = sample(remc, nc)
    obj = {(choice(cols), ij) for ij in objb}
    while palette(obj) == {frontc}:
        obj = {(choice(cols), ij) for ij in objb}
    obj = frozenset(obj)
    res = apply(lbind(shift, obj), apply(ulcorner, resobjs))
    gi = paint(gi, merge(res))
    noccs = unifint(diff_lb, diff_ub, (1, min(h, w) // 2))
    tr = 0
    succ = 0
    maxtr = 5 * noccs
    inds = asindices(gi)
    for i in range(spi+1-fdh, h, fdh):
        for j in range(spj+1-fdw, w, fdw):
            gi = paint(gi, shift(obj, (i, j)))
    go = identity(gi)
    while tr < maxtr and succ < noccs:
        tr += 1
        loc = choice(totuple(inds))
        oh = unifint(diff_lb, diff_ub, (2, h//4))
        ow = unifint(diff_lb, diff_ub, (2, w//4))
        bd = backdrop({loc, add(loc, (oh-1, ow-1))})
        gi2 = fill(gi, noisec, bd)
        gi2o = asobject(gi2)
        f = frontiers(gi2)
        if len(f) == 0:
            continue
        if sum([r.issubset(gi2o) for r in res]) > 1 and palette(merge(f)) == {frontc}:
            succ += 1
            gi = gi2
    return {'input': gi, 'output': go}


def generate_1d398264(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (5, 30))
    w = unifint(diff_lb, diff_ub, (5, 30))
    bgc = randint(0, 9)
    nc = unifint(diff_lb, diff_ub, (1, 9))
    cols = sample(remove(bgc, interval(0, 10, 1)), nc)
    inds = asindices(canvas(-1, (3, 3)))
    obj = {(choice(cols), ij) for ij in inds}
    loci = randint(0, h-3)
    locj = randint(0, w-3)
    loc = (loci, locj)
    gi = canvas(bgc, (h, w))
    gi = paint(gi, shift(obj, loc))
    go = identity(gi)
    cc = index(gi, add(loc, 1))
    for ij in neighbors(ORIGIN):
        loc2 = add(1, add(ij, loc))
        col = index(gi, loc2)
        go = fill(go, col, shoot(loc2, ij))
    return {'input': gi, 'output': go}


def generate_1da012fc(diff_lb, diff_ub):
    oh = unifint(diff_lb, diff_ub, (3, 7))
    ow = unifint(diff_lb, diff_ub, (3, 7))
    bgc, objc, sqc = sample(interval(0, 10, 1), 3)
    gix = canvas(bgc, (oh*2, ow*2))
    wgx = canvas(bgc, (oh*2, ow*2))
    nobjs = unifint(diff_lb, diff_ub, (1, 7))
    succ = 0
    tr = 0
    maxtr = 5 * nobjs
    inds = asindices(gix) - box(asindices(gix))
    cols = sample(difference(interval(0, 10, 1), (bgc, objc, sqc)), nobjs)
    while tr < maxtr and succ < nobjs:
        tr += 1
        ohx = unifint(diff_lb, diff_ub, (2, (2*oh)//3))
        owx = unifint(diff_lb, diff_ub, (2, (2*ow)//3))
        cands = sfilter(inds, lambda ij: ij[0] <= 2*oh-ohx and ij[1] <= 2*ow-owx)
        if len(cands) == 0:
            break
        loc = choice(totuple(cands))
        xx = asindices(canvas(-1, (ohx, owx)))
        objxx = {choice(totuple(xx))}
        nc = randint(4, len(xx))
        for k in range(nc-1):
            objxx.add(choice(totuple((xx-objxx)&mapply(neighbors, objxx))))
        objxx = normalize(objxx)
        objxx = shift(objxx, loc)
        if objxx.issubset(inds):
            gix = fill(gix, cols[succ], objxx)
            wgx = fill(wgx, cols[succ], backdrop(objxx))
            succ += 1
            inds = inds - backdrop(outbox(objxx))
    go = downscale(wgx, 2)
    go = paint(canvas(bgc, shape(go)), apply(lambda c: (c, choice(totuple(ofcolor(go, c)))), remove(bgc, palette(go))))
    go = replace(go, bgc, sqc)
    rs = paint(canvas(bgc, shape(gix)), shift(asobject(go), (randint(0, oh), randint(0, ow))))
    resinds = asindices(gix) - ofcolor(gix, bgc)
    gi = hconcat(fill(gix, objc, resinds), rs)
    go = hconcat(gix, rs)
    mf = choice((identity, rot90, rot180, rot270))
    gi = mf(gi)
    go = mf(go)
    return {'input': gi, 'output': go}


def generate_1e81d6f9(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (6, 30))
    w = unifint(diff_lb, diff_ub, (6, 30))
    bgc, linc, destc = sample(interval(0, 10, 1), 3)
    remc = difference(interval(0, 10, 1), (bgc, destc))
    nc = unifint(diff_lb, diff_ub, (1, len(remc)))
    remc = sample(remc, nc)
    gi = canvas(bgc, (h, w))
    loci = randint(2, h//3)
    locj = randint(2, w//3)
    loc = (loci, locj)
    gi = fill(gi, linc, shoot(loc, UP) | shoot(loc, LEFT))
    gi = fill(gi, destc, {(randint(0, loci-1), randint(0, locj-1))})
    reml = asindices(gi) - backdrop(ofcolor(gi, linc))
    nn1 = unifint(diff_lb, diff_ub, (1, len(reml)//4))
    nn2 = unifint(diff_lb, diff_ub, (1, len(reml)//4))
    locs1 = sample(totuple(reml), nn1)
    nobj = {(choice(remc), ij) for ij in locs1}
    reminds = reml - set(locs1)
    locs2 = sample(totuple(reminds), nn2)
    go = paint(gi, nobj)
    gi = fill(go, destc, locs2)
    rf = choice((identity, rot90, rot180, rot270))
    gi = rf(gi)
    go = rf(go)
    return {'input': gi, 'output': go}


def generate_1e97544e(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (5, 30))
    w = unifint(diff_lb, diff_ub, (h, 30))
    go = canvas(-1, (h, w))
    noisec = randint(0, 9)
    nc = unifint(diff_lb, diff_ub, (1, 9))
    cols = sample(remove(noisec, interval(0, 10, 1)), nc)
    inds = asindices(go)
    lns = set()
    for j in range(w):
        col = choice(cols)
        ln = (shoot((j, j), (-1, 0)) | shoot((j, j-1), (1, 0))) & inds
        go = fill(go, col, ln)
        lns.add(recolor(col, ln))
    nn = unifint(diff_lb, diff_ub, (1, min(h, w)//2))
    gi = identity(go)
    for k in range(nn):
        loci = randint(0, h-1)
        locj = randint(0, w-1)
        oh = randint(1, h//2)
        ow = randint(1, w//2)
        loc = (loci, locj)
        bd = backdrop({loc, add(loc, (oh-1, ow-1))})
        gi2 = fill(gi, noisec, bd)
        obj = asobject(gi2)
        if all(len(ln & obj) > 0 for ln in lns):
            if all(mostcolor(toobject(ln, gi2)) == color(ln) for ln in lns):
                gi = gi2
    return {'input': gi, 'output': go}


def generate_2037f2c7(diff_lb, diff_ub):
    oh = unifint(diff_lb, diff_ub, (3, 14))
    ow = unifint(diff_lb, diff_ub, (3, 14))
    h = unifint(diff_lb, diff_ub, (2*oh, 30))
    w = unifint(diff_lb, diff_ub, (2*ow+1, 30))
    bgc = choice(remove(8, interval(0, 10, 1)))
    nc = unifint(diff_lb, diff_ub, (1, 8))
    cols = sample(difference(interval(0, 10, 1), (bgc, 8)), nc)
    inds = asindices(canvas(-1, (oh, ow)))
    obj = {choice(totuple(inds))}
    ncels = unifint(diff_lb, diff_ub, (oh+ow-1, oh*ow))
    for k in range(ncels-1):
        obj.add(choice(totuple((inds-obj)&mapply(dneighbors, obj))))
    while shape(obj) != (oh, ow):
        obj.add(choice(totuple((inds-obj)&mapply(dneighbors, obj))))
    obj = {(choice(cols), ij) for ij in obj}
    j1 = randint(0, w-2*ow-1)
    j2 = randint(j1+ow+1, w-ow)
    i1 = randint(0, h-oh)
    i2 = randint(0, h-oh)
    l1 = (i1, j1)
    l2 = (i2, j2)
    dlt = randint(len(obj)//2, len(obj)-1)
    obj2 = frozenset(sample(totuple(obj), dlt))
    while shape(obj2) != (oh, ow):
        obj2 = frozenset(sample(totuple(obj), dlt))
    gi = canvas(bgc, (h, w))
    gi = paint(gi, shift(obj, l1))
    gi = paint(gi, shift(obj2, l2))
    robj = normalize(toindices(obj - obj2))
    go = canvas(bgc, shape(robj))
    go = fill(go, 8, robj)
    return {'input': gi, 'output': go}


def generate_20818e16(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (3, 30))
    w = unifint(diff_lb, diff_ub, (3, 30))
    noccs = unifint(diff_lb, diff_ub, (1, min(9, h//2, w//2)))
    heights = sorted(sample(interval(1, h//2+1, 1), noccs))[::-1]
    widths = sorted(sample(interval(1, w//2+1, 1), noccs))[::-1]
    bgc = randint(0, 9)
    cols = sample(remove(bgc, interval(0, 10, 1)), noccs)
    gi = canvas(bgc, (h, w))
    inds = asindices(gi)
    go = canvas(-1, (heights[0], widths[0]))
    lasthh = heights[0]
    lastww = widths[0]
    for hhx, wwx, col in zip(heights, widths, cols):
        hh = choice((hhx, hhx, lasthh))
        ww = choice((wwx, wwx, lastww))
        cands = sfilter(inds, lambda ij: ij[0] <= h-hh and ij[1] <= w-ww)
        if len(cands) == 0:
            continue
        loc = choice(totuple(cands))
        bd = backdrop({loc, add(loc, (hh-1, ww-1))})
        if bd.issubset(inds):
            gi = fill(gi, col, bd)
            go = fill(go, col, normalize(bd))
            if min(hh, ww) > 1:
                prot = set(sample(totuple(corners(bd)), 3))
            else:
                prot = corners(bd)
            inds = inds - prot
        lasthh = hhx
        lastww = wwx
    return {'input': gi, 'output': go}


def generate_20981f0e(diff_lb, diff_ub):
    oh = unifint(diff_lb, diff_ub, (5, 9))
    ow = unifint(diff_lb, diff_ub, (5, 9))
    nh = unifint(diff_lb, diff_ub, (2, 30//(oh+1)))
    nw = unifint(diff_lb, diff_ub, (2, 30//(ow+1)))
    h = unifint(diff_lb, diff_ub, (oh*nh-1, 30))
    w = unifint(diff_lb, diff_ub, (ow*nw-1, 30))
    bgc, dotc = sample(interval(0, 10, 1), 2)
    remc = difference(interval(0, 10, 1), (bgc, dotc))
    nc = unifint(diff_lb, diff_ub, (1, len(remc)))
    remc = sample(remc, nc)
    locs = asindices(canvas(-1, (nh, nw)))
    locsx = apply(rbind(multiply, (oh, ow)), locs)
    hx, wx = shape(locsx)
    loci = randint(0, h-hx)
    locj = randint(0, w-wx)
    loc = (loci, locj)
    gi = canvas(bgc, (h, w))
    locsx = shift(locsx, loc)
    gi = fill(gi, dotc, locsx)
    go = identity(gi)
    lm, rm = lrcorner(locsx)
    for objulc in apply(increment, sfilter(locsx, lambda ij: ij[0] != lm and ij[1] != rm)):
        col = choice(remc)
        ohh = choice(interval(oh-3, 1, -2))
        oww = choice(interval(ow-3, 1, -2))
        bd = backdrop(inbox({objulc, add(objulc, (ohh-1, oww-1))}))
        locii = randint(0, oh-ohh-1)
        locjj = randint(0, ow-oww-1)
        locij = (locii, locjj)
        bd = shift(bd, locij)
        obj = {choice(totuple(bd))}
        shp = shape(bd)
        while shape(obj) != shp:
            obj.add(choice(totuple(((bd-obj)&mapply(neighbors, obj)))))
        gi = fill(gi, col, obj)
        go = fill(go, col, shift(normalize(obj), add(objulc, halve((oh-1-shp[0], ow-1-shp[1])))))
    return {'input': gi, 'output': go}


def generate_212895b5(diff_lb, diff_ub):
    copts = difference(interval(0, 10, 1), (2, 4))
    bgc, noisec, sqc = sample(copts, 3)
    h = unifint(diff_lb, diff_ub, (9, 30))
    w = unifint(diff_lb, diff_ub, (9, 30))
    loci = randint(0, h-3)
    locj = randint(0, w-3)
    loc = (loci, locj)
    bd = backdrop({loc, add(loc, (2, 2))})
    gi = canvas(bgc, (h, w))
    gi = fill(gi, sqc, bd)
    ub = (h * w - 9) // 5
    namt = unifint(diff_lb, diff_ub, (1, ub))
    noise = sample(totuple(ofcolor(gi, bgc)), namt)
    gi = fill(gi, noisec, noise)
    go = identity(gi)
    for k in range(4):
        go = rot90(go)
        ofc = ofcolor(go, sqc)
        ofbgc = ofcolor(go, bgc)
        lrc = lrcorner(ofc)
        mpx = add(lrc, UP_RIGHT)
        while True:
            lrc2 = increment(lrc)
            if lrc2 in ofbgc:
                go = fill(go, 2, {lrc2})
                lrc = lrc2
            else:
                break
        while True:
            c = 0
            for ofs in [RIGHT, DOWN, DOWN, RIGHT]:
                if mpx in ofbgc:
                    go = fill(go, 4, {mpx})
                    c += 1
                    mpx = add(mpx, ofs)
                else:
                    break
            if c < 4:
                break
    return {'input': gi, 'output': go}


def generate_21f83797(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (5, 30))
    w = unifint(diff_lb, diff_ub, (5, 30))
    ilocs = sample(interval(0, h, 1), 2)
    jlocs = sample(interval(0, w, 1), 2)
    copts = remove(1, interval(0, 10, 1))
    bgc, fgc = sample(copts, 2)
    gi = canvas(bgc, (h, w))
    dots = {(i, j) for i, j in zip(ilocs, jlocs)}
    gi = fill(gi, fgc, dots)
    ff = fork(combine, hfrontier, vfrontier)
    go = fill(gi, fgc, mapply(ff, dots))
    go = fill(go, 1, delta(box(dots)))
    return {'input': gi, 'output': go}


def generate_22a4bbc2(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (3, 30))
    w = unifint(diff_lb, diff_ub, (2, 30))
    bgc = 0
    gi = canvas(bgc, (h, w))
    nc = unifint(diff_lb, diff_ub, (2, 8))
    copts = difference(interval(0, 10, 1), (0, 2))
    cols = sample(copts, nc)
    nobjs = unifint(diff_lb, diff_ub, (1, h))
    istarts = [0] + sorted(sample(interval(1, h, 1), nobjs-1))
    iends = istarts[1:] + [h]
    forbc = -1
    go = identity(gi)
    for ii, (a, b) in enumerate(zip(istarts, iends)):
        b -= 1
        col = choice(remove(forbc, cols))
        jstart, jend = sorted(sample(interval(0, w, 1), 2))
        gi = fill(gi, col, backdrop({(a, jstart), (b, jend)}))
        go = fill(go, 2 if ii % 3 == 0 else col, backdrop({(a, jstart), (b, jend)}))
        forbc = col
    return {'input': gi, 'output': go}


def generate_25094a63(diff_lb, diff_ub):
    while True:
        h = unifint(diff_lb, diff_ub, (8, 30))
        w = unifint(diff_lb, diff_ub, (8, 30))
        copts = remove(4, interval(0, 10, 1))
        nc = unifint(diff_lb, diff_ub, (2, 9))
        cols = sample(copts, nc)
        gi = canvas(-1, (h, w))
        inds = asindices(gi)
        obj = {(choice(cols), ij) for ij in inds}
        gi = paint(gi, obj)
        nobjs = unifint(diff_lb, diff_ub, (1, (h*w)//25))
        succ = 0
        tr = 0
        maxtr = nobjs * 10
        go = identity(gi)
        while tr < maxtr and succ < nobjs:
            tr += 1
            oh = randint(4, h//2)
            ow = randint(4, w//2)
            cands = sfilter(inds, lambda ij: ij[0] <= h - oh and ij[1] <= w - ow)
            if len(cands) == 0:
                break
            loc = choice(totuple(cands))
            obj = backdrop({loc, add(loc, (oh-1, ow-1))})
            if obj.issubset(inds):
                succ += 1
                cc = choice(cols)
                gi = fill(gi, cc, obj)
                go = fill(go, 4, obj)
                inds = (inds - obj) - outbox(obj)
                for direc in dneighbors(ORIGIN):
                    dlt = shift(obj, direc) - obj
                    lc = choice(totuple(dlt))
                    oc = choice(remove(cc, cols))
                    gi = fill(gi, oc, {lc})
                    go = fill(go, oc, {lc})
        yobjs = colorfilter(objects(go, T, F, F), 4)
        if all(toindices(o) == backdrop(o) for o in yobjs):
            break
    return {'input': gi, 'output': go}


def generate_2546ccf6(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (8, 30))
    w = unifint(diff_lb, diff_ub, (8, 30))
    oh = randint(2, h//4)
    ow = randint(2, w//4)
    copts = interval(0, 10, 1)
    bgc, linc = sample(copts, 2)
    copts = difference(copts, (bgc, linc))
    gi = canvas(bgc, (h, w))
    ist = randint(0, oh)
    for i in range(ist, h, oh+1):
        gi = fill(gi, linc, hfrontier((i, 0)))
    jst = randint(0, ow)
    for j in range(jst, w, ow+1):
        gi = fill(gi, linc, vfrontier((0, j)))
    objx = asobject(subgrid(frozenset({(ist+1, jst+1), (ist+oh*2+1, jst+ow*2+1)}), gi))
    loccands = occurrences(gi, objx)
    nobjs = unifint(diff_lb, diff_ub, (1, len(loccands)//4))
    nobjs = max(1, nobjs)
    succ = 0
    tr = 0
    maxtr = 10 * nobjs
    go = identity(gi)
    while tr < maxtr and succ < nobjs:
        tr += 1
        if len(loccands) == 0:
            break
        loc = choice(totuple(loccands))
        plcd = shift(objx, loc)
        if plcd.issubset(asobject(go)):
            nc = unifint(diff_lb, diff_ub, (2, (oh*ow)//2))
            occ = canvas(bgc, (oh, ow))
            cc = asindices(occ)
            obj = {choice(totuple(cc))}
            for k in range(nc-1):
                obj.add(choice(totuple((cc-obj)&mapply(neighbors, obj))))
            nco = unifint(diff_lb, diff_ub, (1, min(8, len(obj))))
            coo = sample(copts, nco)
            obj = {(choice(coo), ij) for ij in obj}
            obj = asobject(paint(occ, obj))
            obj1 = shift(obj, loc)
            obj2 = shift(hmirror(obj1), (oh+1, 0))
            obj3 = shift(vmirror(obj1), (0, ow+1))
            obj4 = shift(hmirror(vmirror(obj1)), (oh+1, ow+1))
            obja = [obj1, obj2, obj3, obj4]
            inobjs = merge(sample(obja, 3))
            gi = paint(gi, inobjs)
            go = paint(go, merge(obja))
            succ += 1
    return {'input': gi, 'output': go}


def generate_256b0a75(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (8, 30))
    w = unifint(diff_lb, diff_ub, (8, 30))
    bgc, mc, lc = sample(interval(0, 10, 1), 3)
    gi = canvas(bgc, (h, w))
    loci1 = randint(1, h-7)
    loci2 = randint(loci1+4, h-3)
    locj1 = randint(1, w-7)
    locj2 = randint(locj1+4, w-3)
    ulc = (loci1, locj1)
    lrc = (loci2, locj2)
    rng = box({ulc, lrc})
    crns = corners({ulc, lrc})
    pieces = [insert(c, dneighbors(c) & rng) for c in crns]
    lcp = choice(pieces)
    mcp = remove(lcp, pieces)
    gi = fill(gi, lc, lcp)
    gi = fill(gi, mc, merge(mcp))
    ofc = ofcolor(gi, bgc)
    ofc = ofc - mapply(dneighbors, asindices(gi) - ofc)
    ofc = ofc - rng
    namt = unifint(diff_lb, diff_ub, (1, len(ofc) // 5))
    noiseB = sample(totuple(ofc), namt)
    copts = remove(bgc, interval(0, 10, 1))
    nc = unifint(diff_lb, diff_ub, (1, 9))
    copts = sample(copts, nc)
    noise = {(choice(copts), ij) for ij in noiseB}
    gi = paint(gi, noise)
    ofbgc = ofcolor(gi, bgc)
    lr = mapply(hfrontier, connect(ulc, (loci2, locj1)))
    td = mapply(vfrontier, connect(ulc, (loci1, locj2)))
    go = fill(gi, lc, lr & ofbgc)
    go = fill(go, lc, td & ofbgc)
    go = fill(go, mc, rng)
    L = sfilter(noise, lambda cij: cij[1] in lr and cij[1][1] < locj1)
    R = sfilter(noise, lambda cij: cij[1] in lr and cij[1][1] > locj2)
    T = sfilter(noise, lambda cij: cij[1] in td and cij[1][0] < loci1)
    D = sfilter(noise, lambda cij: cij[1] in td and cij[1][0] > loci2)
    for lr, pm, vf in [(L, -1, tojvec), (R, +1, tojvec), (T, -1, toivec), (D, +1, toivec)]:
        for c, ij in order(lr, lambda cij: pm * cij[1][vf == tojvec]):
            go = fill(go, c, shoot(ij, vf(pm)))
    return {'input': gi, 'output': go}


def generate_2685904e(diff_lb, diff_ub):
    bgc, linc, indicc = sample(interval(0, 10, 1), 3)
    h = unifint(diff_lb, diff_ub, (5, 30))
    w = unifint(diff_lb, diff_ub, (2, 30))
    gi = canvas(bgc, (h, w))
    n = randint(1, min(w-1, h-3))
    lj = randint(0, w-n)
    ln1 = connect((0, lj), (0, lj+n-1))
    gi = fill(gi, indicc, ln1)
    lineloci = randint(n+1, h-2)
    gi = fill(gi, linc, hfrontier((lineloci, 0)))
    lnx = connect((h-1, 0), (h-1, w-1))
    basex = sample(totuple(lnx), n)
    remc = difference(interval(0, 10, 1), (bgc, linc))
    numc = min(randint(2, w-n+1), 8)
    cols = sample(remc, numc)
    reml = difference(totuple(lnx), basex)
    chos = sample(reml, len(cols)-1)
    remlocs = [[loc] for loc in chos]
    remaining = difference(reml, chos)
    for r in remaining:
        ii = randint(0, numc-2)
        remlocs[ii].append(r)
    go = identity(gi)
    for cc, ll in zip(cols, [basex] + remlocs):
        gi = fill(gi, cc, ll)
        go = fill(go, cc, ll)
        if len(ll) == n:
            for l in ll:
                go = fill(go, cc, connect((lineloci-1, l[1]), (lineloci-n, l[1])))
    rf = choice((identity, rot90, rot180, rot270))
    gi = rf(gi)
    go = rf(go)
    return {'input': gi, 'output': go}


def generate_2697da3f(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (3, 30))
    w = unifint(diff_lb, diff_ub, (3, 30))
    bgc = randint(0, 9)
    remc = remove(bgc, interval(0, 10, 1))
    nc = unifint(diff_lb, diff_ub, (1, 9))
    cols = sample(remc, nc)
    gi = canvas(bgc, (h, w))
    oh = unifint(diff_lb, diff_ub, (1, min(h, 10)))
    ow = unifint(diff_lb, diff_ub, (1, min(w, 10)))
    loci = randint(0, h-oh)
    locj = randint(0, w-ow)
    cands = asindices(canvas(-1, (oh, ow)))
    nc = unifint(diff_lb, diff_ub, (1, (oh * ow - 1)))
    nc = min(nc, (h * w)//2-1)
    obj = {choice(totuple(cands))}
    for k in range(nc-1):
        obj.add(choice(totuple((cands-obj)&mapply(neighbors, obj))))
    obj = normalize(obj)
    obj = {(choice(cols), ij) for ij in obj}
    loc = (loci, locj)
    objp = shift(obj, loc)
    gi = paint(gi, objp)
    oh, ow = shape(obj)
    go = canvas(bgc, (oh+2*ow, oh+2*ow))
    go = paint(go, shift(obj, (ow, 0)))
    r90 = chain(normalize, dmirror, vmirror)
    go = paint(go, shift(chain(r90, r90, r90)(obj), (0, ow)))
    go = paint(go, shift(r90(obj), (oh+ow, ow)))
    go = paint(go, shift(compose(r90, r90)(obj), (ow, oh+ow)))
    return {'input': gi, 'output': go}


def generate_2753e76c(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (4, 30))
    w = unifint(diff_lb, diff_ub, (4, 30))
    bgc = randint(0, 9)
    remc = remove(bgc, interval(0, 10, 1))
    nobjs = unifint(diff_lb, diff_ub, (1, min(54, (h * w) // 10)))
    succ = 0
    tr = 0
    maxtr = 10 * nobjs
    gi = canvas(bgc, (h, w))
    inds = asindices(gi)
    while tr < maxtr and succ < nobjs:
        tr += 1
        oh = randint(1, h//2)
        ow = randint(1, w//2)
        cands = sfilter(inds, lambda ij: ij[0] <= h-oh and ij[1] <= w-ow)
        if len(cands) == 0:
            continue
        loc = choice(totuple(cands))
        obj = backdrop({loc, add(loc, (oh-1, ow-1))})
        if obj.issubset(inds):
            gi2 = fill(gi, remc[0], obj)
            if colorcount(gi2, bgc) > (h * w) // 2 + 1:
                succ += 1
                inds = inds - (obj | mapply(dneighbors, obj))
                gi = fill(gi, remc[0], obj)
    objs = colorfilter(objects(gi, T, F, F), remc[0])
    n = len(objs)
    lb = n // 30 + (1 if n//30<n/30 else 0)
    c = 0
    ub = 1
    while c < n:
        ub += 1
        c += ub
    ub -= 1
    ngroups = unifint(diff_lb, diff_ub, (lb, ub))
    groupsizes = list(interval(1, ngroups+1, 1))
    while sum(groupsizes) < n:
        cands = [i for i in range(ngroups) if (groupsizes[i] < groupsizes[i+1] - 1 if i < ngroups-1 else True)]
        idx = choice(cands)
        groupsizes[idx] += 1
    ccols = sample(remc, ngroups)
    go = canvas(bgc, (ngroups, groupsizes[-1]))
    for ii, (gs, col) in enumerate(zip(groupsizes[::-1], ccols)):
        group = sample(totuple(objs), gs)
        objs = difference(objs, group)
        gi = fill(gi, col, merge(group))
        go = fill(go, col, connect((ii, 0), (ii, gs-1)))
    go = vmirror(go)
    return {'input': gi, 'output': go}


def generate_27a77e38(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (3, 30))
    w = unifint(diff_lb, diff_ub, (1, 14))
    w = w * 2 + 1
    loci = unifint(diff_lb, diff_ub, (1, h-2))
    bgc, linc = sample(interval(0, 10, 1), 2)
    gi = canvas(bgc, (h, w))
    gi = fill(gi, linc, hfrontier(toivec(loci)))
    inds = sfilter(asindices(gi), lambda ij: ij[0] < loci)
    nc = unifint(diff_lb, diff_ub, (2, min(8, len(inds)-1)))
    counts = [2] + [1 for k in range(nc-1)]
    while sum(counts) < len(inds):
        cands = sfilter(interval(0, nc, 1), lambda i: i == 0 or counts[i] < counts[0] - 1)
        ii = choice(cands)
        counts[ii] += 1
    remc = difference(interval(0, 10, 1), (bgc, linc))
    cols = sample(remc, nc)
    for count, col in zip(counts, cols):
        ss = sample(totuple(inds), count)
        gi = fill(gi, col, ss)
        inds = difference(inds, ss)
    mc = cols[0]
    go = fill(gi, mc, {(h-1, w//2)})
    mf = choice((identity, rot90, rot180, rot270))
    gi = mf(gi)
    go = mf(go)
    return {'input': gi, 'output': go}


def generate_27f8ce4f(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (2, 5))
    w = unifint(diff_lb, diff_ub, (2, 5))
    gi = canvas(-1, (h, w))
    inds = asindices(gi)
    nc = unifint(diff_lb, diff_ub, (1, min(9, h * w - 1)))
    counts = [2] + [1 for k in range(nc-1)]
    while sum(counts) < len(inds):
        cands = sfilter(interval(0, nc, 1), lambda i: i == 0 or counts[i] < counts[0] - 1)
        ii = choice(cands)
        counts[ii] += 1
    cols = sample(interval(1, 10, 1), nc)
    for col, count in zip(cols, counts):
        locs = sample(totuple(inds), count)
        inds = difference(inds, locs)
        gi = fill(gi, col, locs)
    go = canvas(0, (h**2, w**2))
    o = asobject(gi)
    for ij in asindices(gi):
        if index(gi, ij) == cols[0]:
            go = paint(go, shift(o, multiply(ij, (h, w))))
    return {'input': gi, 'output': go}


def generate_281123b4(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (2, 30))
    wx = unifint(diff_lb, diff_ub, (1, 6))
    bgc, linc, c1, c2, c3, c4 = sample(interval(0, 10, 1), 6)
    cc = canvas(bgc, (h, wx))
    inds = asindices(cc)
    n1 = randint(1, h*wx-1)
    n2 = randint(1, h*wx-1)
    n3 = randint(1, h*wx-1)
    n4 = randint(1, h*wx-1)
    br = canvas(linc, (h, 1))
    l1 = sample(totuple(inds), n1)
    l2 = sample(totuple(inds), n2)
    l3 = sample(totuple(inds), n3)
    l4 = sample(totuple(inds), n4)
    g1 = fill(cc, c1, l1)
    g2 = fill(cc, c2, l2)
    g3 = fill(cc, c3, l3)
    g4 = fill(cc, c4, l4)
    gi1 = hconcat(hconcat(g1, br), g2)
    gi2 = hconcat(hconcat(g3, br), g4)
    gi = hconcat(hconcat(gi1, br), gi2)
    go = fill(cc, c2, l2)
    go = fill(go, c1, l1)
    go = fill(go, c4, l4)
    go = fill(go, c3, l3)
    return {'input': gi, 'output': go}


def generate_292dd178(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (5, 30))
    w = unifint(diff_lb, diff_ub, (5, 30))
    bgc = choice(remove(2, interval(0, 10, 1)))
    nc = unifint(diff_lb, diff_ub, (1, 8))
    cols = sample(difference(interval(0, 10, 1), (2, bgc)), nc)
    nobjs = unifint(diff_lb, diff_ub, (1, (h * w) // 20))
    succ = 0
    tr = 0
    maxtr = 5 * nobjs
    gi = canvas(bgc, (h, w))
    go = canvas(bgc, (h, w))
    inds = asindices(gi)
    fullinds = asindices(gi)
    while tr < maxtr and succ < nobjs:
        tr += 1
        oh = randint(3, 5)
        ow = randint(3, 5)
        cands = sfilter(inds, lambda ij: ij[0] <= h-oh and ij[1] <= w-ow)
        if len(cands) == 0:
            continue
        loc = choice(totuple(cands))
        rng = box({loc, add(loc, (oh-1, ow-1))})
        hole = choice(totuple(rng - corners(rng)))
        ib = inbox(rng)
        ll = {hole}
        ln = shoot(hole, (
            vmatching(ll, ib) * (1 if uppermost(ll) > lowermost(ib) else -1),
            hmatching(ll, ib) * (1 if leftmost(ll) > rightmost(ib) else -1)
        ))
        col = choice(cols)
        bxs = remove(hole, rng)
        redp = (ln | backdrop(inbox(rng))) & fullinds
        obj = bxs | redp
        if obj.issubset(inds):
            succ += 1
            gi = fill(gi, col, bxs)
            go = fill(go, col, bxs)
            go = fill(go, 2, redp)
            inds = inds - (obj | mapply(dneighbors, obj))
    return {'input': gi, 'output': go}


def generate_29700607(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (3, 30))
    w = unifint(diff_lb, diff_ub, (3, 30))
    nlns = unifint(diff_lb, diff_ub, (1, min(9, w-2)))
    bgc = randint(0, 9)
    gi = canvas(bgc, (h, w))
    jlocs = sorted(sample(interval(1, w-1, 1), nlns))
    cols = sample(remove(bgc, interval(0, 10, 1)), nlns)
    locarrL = apply(toivec, interval(1, h, 1))
    locarrB = apply(lambda j: (h-1, j), jlocs)
    locarrR = apply(lambda i: (i, w-1), interval(1, h, 1))[::-1]
    nLBR = [0, 0, 0]
    bounds = [len(locarrL), len(locarrB), len(locarrR)]
    while sum(nLBR) < nlns:
        cands = [i for i in range(3) if nLBR[i] < bounds[i]]
        idx = choice(cands)
        nLBR[idx] += 1
    Linds = sample(interval(0, len(locarrL), 1), nLBR[0])
    L = [e for i, e in enumerate(locarrL) if i in Linds]
    Binds = sample(interval(0, len(locarrB), 1), nLBR[1])
    B = [e for i, e in enumerate(locarrB) if i in Binds]
    Rinds = sample(interval(0, len(locarrR), 1), nLBR[2])
    R = [e for i, e in enumerate(locarrR) if i in Rinds]
    lbr = L + B + R
    go = identity(gi)
    for j, c, ep in zip(jlocs, cols, lbr):
        if ep[0] == h-1:
            ep = (h-1, j)
            gi = fill(gi, c, {(0, j)})
        else:
            gi = fill(gi, c, {(0, j), ep})
        ln = connect((0, j), (ep[0], j)) | connect((ep[0], j), ep)
        go = fill(go, c, ln)
    rf = choice((identity, rot90, rot180, rot270))
    gi = rf(gi)
    go = rf(go)
    return {'input': gi, 'output': go}


def generate_2a5f8217(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (8, 30))
    w = unifint(diff_lb, diff_ub, (8, 30))
    bgc = choice(remove(1, interval(0, 10, 1)))
    gi = canvas(bgc, (h, w))
    go = canvas(bgc, (h, w))
    inds = asindices(gi)
    nobjs = unifint(diff_lb, diff_ub, (1, 8))
    succ = 0
    tr = 0
    maxtr = 10 * nobjs
    cols = sample(difference(interval(0, 10, 1), (1, bgc)), nobjs)
    seen = set()
    while (succ < nobjs and tr < maxtr) or succ == 0:
        tr += 1
        oh = randint(1, h//2)
        ow = randint(1, w//2)
        bx = asindices(canvas(-1, (oh, ow)))
        nc = randint(1, oh * ow)
        obj = {choice(totuple(bx))}
        for k in range(nc-1):
            obj.add(choice(totuple((bx-obj)&mapply(dneighbors, obj))))
        obj = normalize(obj)
        if hash(obj) in seen:
            continue
        seen.add(hash(obj))
        oh, ow = shape(obj)
        cands = sfilter(inds, lambda ij: ij[0] <= h-oh and ij[1] <= w-ow)
        loc1, loc2 = sample(totuple(cands), 2)
        p1 = shift(obj, loc1)
        p2 = shift(obj, loc2)
        if p1.issubset(inds) and p2.issubset(inds) and len(mapply(dneighbors, p1) & p2) == 0:
            succ += 1
            pp = p1 | p2
            inds = inds - (pp | mapply(dneighbors, pp))
            gi = fill(gi, 1, p1)
            gi = fill(gi, cols[succ-1], p2)
            go = fill(go, cols[succ-1], pp)
    return {'input': gi, 'output': go}


def generate_2b01abd0(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (4, 30))
    w = unifint(diff_lb, diff_ub, (4, 30))
    loci = randint(1, h//2-1)
    bgc, frontc = sample(interval(0, 10, 1), 2)
    gi = canvas(bgc, (h, w))
    gi = fill(gi, frontc, hfrontier((loci, 0)))
    inds = sfilter(asindices(gi), lambda ij: ij[0] < loci)
    ncells = unifint(diff_lb, diff_ub, (2, min(len(inds), ((h-1)*w)//4)))
    obj = {choice(totuple(inds))}
    for k in range(ncells-1):
        obj.add(choice(totuple((inds-obj)&mapply(neighbors, obj))))
    ncols = 2
    cols = sample(difference(interval(0, 10, 1), (bgc, frontc)), ncols)
    c1, c2 = cols
    srtdi = sorted(obj)
    obj = {(cols[0], srtdi[0]), (cols[1], srtdi[1])} | {(choice(cols), ij) for ij in srtdi[2:]}
    obj = frozenset(obj)
    obj2 = shift(hmirror(obj), (height(obj)+2*(loci-lowermost(obj)-1)+1, 0))
    gi = paint(gi, obj)
    objp = {(c1 if c == c2 else c2, ij) for c, ij in obj}
    go = paint(gi, obj2 | objp)
    mf = choice((identity, rot90, rot180, rot270))
    gi = mf(gi)
    go = mf(go)
    return {'input': gi, 'output': go}


def generate_2c0b0aff(diff_lb, diff_ub):
    while True:
        h = unifint(diff_lb, diff_ub, (8, 30))
        w = unifint(diff_lb, diff_ub, (8, 30))
        bgc = randint(0, 9)
        remc = remove(bgc, interval(0, 10, 1))
        gi = canvas(bgc, (h, w))
        nobjs = unifint(diff_lb, diff_ub, (1, (h*w)//20))
        succ = 0
        tr = 0
        maxtr = 10 * nobjs
        crs = insert((1, 1), dneighbors((1, 1)))
        inds = asindices(gi)
        while tr < maxtr and succ < nobjs:
            tr += 1
            oh = randint(randint(4, h//2), h//2)
            ow = randint(randint(4, w//2), w//2)
            cands = sfilter(inds, lambda ij: ij[0] <= h-oh and ij[1] <= w-ow)
            if len(cands) == 0:
                continue
            loc = choice(totuple(cands))
            bd = backdrop({loc, add(loc, (oh-1, ow-1))})
            if bd.issubset(inds):
                succ += 1
                inds = inds - (bd | mapply(dneighbors, bd))
                bgc2 = choice(remc)
                gi = fill(gi, bgc2, bd)
                bnds = asindices(canvas(-1, (3, 3)))
                noo = unifint(diff_lb, diff_ub, (1, len(bd)//5))
                succ2 = 0
                tr2 = 0
                maxtr2 = 5 * noo
                while tr2 < maxtr2 and succ2 < noo:
                    tr2 += 1
                    nc = randint(1, 4)
                    otho = {choice(totuple(bnds))}
                    for k in range(nc-1):
                        otho.add(choice(totuple((bnds-otho)&mapply(dneighbors, otho))))
                    otho = normalize(otho)
                    obj = choice((crs, crs, otho))
                    oh2, ow2 = shape(obj)
                    lm, rm = lrcorner(bd)
                    cands2 = sfilter(bd, lambda ij: ij[0] <= lm-oh2 and ij[1] <= rm-ow2)
                    if len(cands2) == 0:
                        continue
                    ofs = choice(totuple(cands2))
                    plcd = shift(obj, ofs)
                    if plcd.issubset(bd):
                        succ2 += 1
                        gi = fill(gi, choice(remove(bgc2, remc)), plcd)
                        bd = bd - (plcd | mapply(dneighbors, plcd))
        objs = objects(gi, F, F, T)
        fifu = lambda o: len(sfilter(objects(subgrid(o, gi), T, F, T), matcher(compose(toindices, normalize), crs)))
        vm = valmax(objs, fifu)
        if size(sfilter(objs, matcher(fifu, vm))) == 1:
            break
    r = argmax(objs, fifu)
    go = subgrid(r, gi)
    return {'input': gi, 'output': go}


def generate_2c737e39(diff_lb, diff_ub):
    while True:
        h = unifint(diff_lb, diff_ub, (4, 30))
        w = unifint(diff_lb, diff_ub, (4, 30))
        bgc, indicc = sample(interval(0, 10, 1), 2)
        remc = difference(interval(0, 10, 1), (bgc, indicc))
        gi = canvas(bgc, (h, w))
        oh = randint(2, h//2)
        ow = randint(2, w//2)
        nc = unifint(diff_lb, diff_ub, (2, oh*ow))
        bnds = asindices(canvas(-1, (oh, ow)))
        obj = {choice(totuple(bnds))}
        for k in range(nc-1):
            obj.add(choice(totuple((bnds-obj)&mapply(dneighbors, obj))))
        obj = normalize(obj)
        oh, ow = shape(obj)
        nco = unifint(diff_lb, diff_ub, (1, min(len(obj)-1, 8)))
        cols = sample(remc, nco)
        objo = sorted(obj)
        obj = {(indicc, objo[0])} | {(choice(cols), ij) for ij in objo[1:]}
        loci = randint(0, h-oh)
        locj = randint(0, w-ow)
        loc = (loci, locj)
        plcd = shift(obj, loc)
        gi = paint(gi, plcd)
        inds = ofcolor(gi, bgc) - (toindices(plcd) | mapply(neighbors, toindices(plcd)))
        noccs = unifint(diff_lb, diff_ub, (1, len(inds)//len(obj)))
        succ = 0
        tr = 0
        maxtr = 10 * noccs
        go = identity(gi)
        while tr < maxtr and succ < noccs:
            tr += 1
            if len(inds) == 0:
                break
            loc2 = choice(totuple(inds))
            plcd2 = shift(obj, loc2)
            if toindices(plcd2).issubset(inds):
                succ += 1
                gi = paint(gi, sfilter(plcd2, matcher(first, indicc)))
                go = paint(go, sfilter(plcd2, compose(flip, matcher(first, indicc))))
                inds = inds - toindices(plcd2)
        if succ > 0:
            break
    return {'input': gi, 'output': go}


def generate_2f0c5170(diff_lb, diff_ub):
    h1 = unifint(diff_lb, diff_ub, (4, 10))
    w1 = unifint(diff_lb, diff_ub, (4, 10))
    h2 = unifint(diff_lb, diff_ub, (4, 10))
    w2 = unifint(diff_lb, diff_ub, (4, 10))
    bgc, bgc2, indicc = sample(interval(0, 10, 1), 3)
    remc = difference(interval(0, 10, 1), (bgc, bgc2, indicc))
    gi1 = canvas(bgc2, (h1, w1))
    gi2 = canvas(bgc2, (h2, w2))
    a1, b1 = subtract((h1, w1), choice(((0, 1), (1, 0))))
    a2, b2 = subtract((h2, w2), choice(((0, 1), (1, 0))))
    a = min(a1, a2)
    b = min(b1, b2)
    oh = unifint(diff_lb, diff_ub, (2, a))
    ow = unifint(diff_lb, diff_ub, (2, b))
    nc = unifint(diff_lb, diff_ub, (2, oh*ow-1))
    bnds = asindices(canvas(-1, (oh, ow)))
    obj = {choice(totuple(bnds))}
    for k in range(nc-1):
        obj.add(choice(totuple((bnds-obj)&mapply(dneighbors, obj))))
    obj = normalize(obj)
    oh, ow = shape(obj)
    nco = unifint(diff_lb, diff_ub, (1, min(len(obj)-1, 7)))
    cols = sample(remc, nco)
    objo = sorted(obj)
    obj = {(indicc, objo[0])} | {(choice(cols), ij) for ij in objo[1:]}
    loci1 = randint(0, h1-oh)
    locj1 = randint(0, w1-ow)
    loci2 = randint(0, h2-oh)
    locj2 = randint(0, w2-ow)
    loc1 = (loci1, locj1)
    loc2 = (loci2, locj2)
    g1 = paint(gi1, shift(obj, loc1))
    g2 = paint(gi2, shift(obj, loc2))
    fullh = unifint(diff_lb, diff_ub, (h1+h2+2, 30))
    fullw = unifint(diff_lb, diff_ub, (w1+w2+2, 30))
    gix = canvas(bgc, (fullh, fullw))
    l1i = randint(0, fullh-h1-h2-1)
    l1j = randint(0, fullw-w1-w2-1)
    if choice((True, False)):
        l2i = randint(l1i+h1+1, fullh-h2)
        l2j = randint(0, fullw-w2)
    else:
        l2i = randint(0, fullh-h2)
        l2j = randint(l1j+w1+1, fullw-w2)
    l1 = (l1i, l1j)
    l2 = (l2i, l2j)
    gix2 = paint(gix, shift(asobject(g1), l1))
    gi = paint(gix2, shift(asobject(paint(gi2, sfilter(shift(obj, loc2), matcher(first, indicc)))), l2))
    go = g2
    mf = choice((identity, dmirror, cmirror, vmirror, hmirror, rot90, rot180, rot270))
    gi = mf(gi)
    go = mf(go)
    return {'input': gi, 'output': go}


def generate_310f3251(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (2, 10))
    w = unifint(diff_lb, diff_ub, (2, 10))
    bgc = choice(remove(2, interval(0, 10, 1)))
    remc = difference(interval(0, 10, 1), (bgc, 2))
    nc = unifint(diff_lb, diff_ub, (1, 8))
    cols = sample(remc, nc)
    nlocs = unifint(diff_lb, diff_ub, (1, (h*w)//2-1))
    gi = canvas(bgc, (h, w))
    inds = asindices(gi)
    chos = sample(totuple(inds), nlocs)
    obj = {(choice(cols), ij) for ij in chos}
    gi = paint(gi, obj)
    go = hconcat(hconcat(gi, gi), gi)
    go = vconcat(vconcat(go, go), go)
    ofc = ofcolor(go, bgc)
    dlt = asindices(go) - ofc
    go = fill(go, 2, shift(dlt, (-1, -1)) & ofc)
    return {'input': gi, 'output': go}


def generate_3194b014(diff_lb, diff_ub):
    while True:
        h = unifint(diff_lb, diff_ub, (10, 30))
        w = unifint(diff_lb, diff_ub, (10, 30))
        nbgcs = unifint(diff_lb, diff_ub, (2, 4))
        bgcs = sample(interval(0, 10, 1), nbgcs)
        gi = canvas(-1, (h, w))
        bgco = {(choice(bgcs), ij) for ij in asindices(gi)}
        gi = paint(gi, bgco)
        nobjs = unifint(diff_lb, diff_ub, (1, 10-nbgcs))
        remc = difference(interval(0, 10, 1), bgcs)
        ccols = sample(remc, nobjs)
        objsizes = [2] + [2 for k in range(nobjs-1)]
        totobjsz = unifint(diff_lb, diff_ub, (nobjs+1, (h*w)//2-2))
        while sum(objsizes) < totobjsz:
            icands = [i for i in range(nobjs) if i == 0 or objsizes[i] < objsizes[0] - 1]
            i = choice(icands)
            objsizes[i] += 1
        destc = None
        inds = asindices(gi)
        for col, siz in zip(ccols, objsizes):
            obj = {(0, 0)}
            for k in range(siz-1):
                obj.add(choice(totuple(mapply(dneighbors, obj)-obj)))
            obj = normalize(obj)
            oh, ow = shape(obj)
            cands = sfilter(inds, lambda ij: ij[0] <= h-oh and ij[1] <= w-ow)
            if len(cands) == 0:
                continue
            locc = choice(totuple(cands))
            plcd = shift(obj, locc)
            for k in range(10):
                if plcd.issubset(inds):
                    break
                locc = choice(totuple(cands))
                plcd = shift(obj, locc)
            if not plcd.issubset(inds):
                continue
            gi = fill(gi, col, plcd)
            inds = inds-plcd
            if destc is None:
                destc = col
        if destc is not None:
            break
    go = canvas(destc, (3, 3))
    return {'input': gi, 'output': go}


def generate_319f2597(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (3, 30))
    w = unifint(diff_lb, diff_ub, (3, 30))
    nblacks = unifint(diff_lb, diff_ub, (1, (h*w)//9))
    gi = canvas(-1, (h, w))
    ncols = unifint(diff_lb, diff_ub, (2, 9))
    cols = [2] + list(sample(remove(2, interval(1, 10, 1)), ncols-1))
    inds = asindices(gi)
    while True:
        obj = {(choice(cols), ij) for ij in inds}
        gi = paint(gi, obj)
        reds = ofcolor(gi, 2)
        blacks = frozenset(sample(totuple(inds), nblacks))
        if len(reds - blacks) > 0 or len(blacks - reds) > 0:
            break
    gi = fill(gi, 0, blacks)
    go = fill(gi, 0, mapply(fork(combine, hfrontier, vfrontier), blacks) - reds)
    return {'input': gi, 'output': go}


def generate_31adaf00(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (4, 30))
    w = unifint(diff_lb, diff_ub, (4, 30))
    copts = interval(2, 10, 1)
    ncols = unifint(diff_lb, diff_ub, (1, 8))
    cols = sample(copts, ncols)
    gi = canvas(-1, (h, w))
    inds = asindices(gi)
    obj = {(choice(cols), ij) for ij in inds}
    gi = paint(gi, obj)
    nblacks = unifint(diff_lb, diff_ub, (1, (h*w)//4*3))
    blacks = sample(totuple(inds), nblacks)
    gi = fill(gi, 0, blacks)
    noccs = unifint(diff_lb, diff_ub, (1, min((h-2)*(w-2), (h*w)//9)))
    cands = asindices(canvas(-1, (h-2, w-2)))
    blocs = sample(totuple(cands), noccs)
    ii = asindices(canvas(-1, (3, 3)))
    ii2 = asindices(canvas(-1, (2, 2)))
    f = lbind(shift, ii)
    f2 = lbind(shift, ii2)
    res = mapply(lambda x: choice((f, f2))(x), blocs)
    gi = fill(gi, 0, res)
    occs = occurrences(gi, recolor(0, ii))
    go = fill(gi, 1, mapply(f, occs))
    occs2 = occurrences(go, recolor(0, ii2))
    go = fill(go, 1, mapply(f2, occs2))
    rf = choice((identity, rot90, rot180, rot270))
    gi = rf(gi)
    go = rf(go)
    return {'input': gi, 'output': go}


def generate_31d5ba1a(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (1, 15))
    w = unifint(diff_lb, diff_ub, (2, 30))
    bgc, c1, c2 = sample(remove(6, interval(0, 10, 1)), 3)
    gi = canvas(bgc, (h, w))
    inds = totuple(asindices(gi))
    n1 = randint(1, (h*w-1))
    n2 = randint(1, (h*w-1))
    l1 = sample(inds, n1)
    l2 = sample(inds, n2)
    th = fill(gi, c1, l1)
    bh = fill(gi, c2, l2)
    gi = vconcat(th, bh)
    a = difference(l1, l2)
    b = difference(l2, l1)
    c = combine(a, b)
    go = fill(canvas(bgc, (h, w)), SIX, c)
    return {'input': gi, 'output': go}


def generate_32e9702f(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (2, 30))
    w = unifint(diff_lb, diff_ub, (2, 30))
    bgc = choice(remove(5, interval(0, 10, 1)))
    gi = canvas(bgc, (h, w))
    go = canvas(bgc, (h, w))
    ncells = unifint(diff_lb, diff_ub, (1, (h*w)//2-1))
    ncols = unifint(diff_lb, diff_ub, (1, 8))
    ccols = sample(difference(interval(0, 10, 1), (bgc, 5)), ncols)
    inds = asindices(gi)
    obj = {(choice(ccols), ij) for ij in sample(totuple(inds), ncells)}
    gi = paint(gi, obj)
    go = paint(go, shift(obj, (0, -1)))
    go = replace(go, bgc, 5)
    return {'input': gi, 'output': go}


def generate_332efdb3(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (1, 14)) * 2 + 1
    w = unifint(diff_lb, diff_ub, (1, 14)) * 2 + 1
    ccols = remove(1, interval(0, 10, 1))
    nc = unifint(diff_lb, diff_ub, (1, 9))
    cols = sample(ccols, nc)
    gi = canvas(-1, (h, w))
    obj = {(choice(cols), ij) for ij in asindices(gi)}
    gi = paint(gi, obj)
    go = identity(gi)
    for i in range(0, h, 2):
        go = fill(go, 1, hfrontier(toivec(i)))
    for j in range(0, w, 2):
        go = fill(go, 1, vfrontier(tojvec(j)))
    return {'input': gi, 'output': go}


def generate_3391f8c0(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (6, 30))
    w = unifint(diff_lb, diff_ub, (6, 30))
    bgc, c1, c2 = sample(interval(0, 10, 1), 3)
    oh = randint(1, h//2-1)
    ow = randint(1, w//2-1)
    bnds = asindices(canvas(-1, (oh, ow)))
    objs = []
    gi = canvas(bgc, (h, w))
    inds = asindices(gi)
    for k in range(2):
        nc = randint(1, (oh * ow))
        obj = {choice(totuple(bnds))}
        for k2 in range(nc-1):
            obj.add(choice(totuple((bnds-obj)&mapply(neighbors, obj))))
        while shape(obj) != (oh, ow):
            obj.add(choice(totuple((bnds-obj)&mapply(neighbors, obj))))
        obj = normalize(obj)
        objs.append(recolor((c1, c2)[k], obj))
    o1, o2 = objs
    li1 = randint(0, h-2*oh-1)
    lj1 = randint(0, w-2*ow-1)
    li2 = randint(li1+oh+1, h-oh)
    lj2 = randint(lj1+ow+1, w-ow)
    p1 = shift(o1, (li1, lj1))
    p2 = shift(o2, (li2, lj2))
    inds = inds - (backdrop(p1) | mapply(dneighbors, backdrop(p1)))
    inds = inds - (backdrop(p2) | mapply(dneighbors, backdrop(p2)))
    gi = paint(gi, p1 | p2)
    noccs = unifint(diff_lb, diff_ub, (1, (h*w)//(2*oh*ow)))
    succ = 0
    tr = 0
    maxtr = 5 * noccs
    while tr < maxtr and succ < noccs:
        tr += 1
        if len(inds) == 0:
            break
        loc = choice(totuple(inds))
        o = choice((o1, o2))
        p = shift(o, loc)
        if backdrop(p).issubset(inds) and color(o) not in toobject(mapply(neighbors, toindices(p)), gi):
            succ += 1
            inds = inds - (backdrop(p) | mapply(dneighbors, backdrop(p)))
            gi = paint(gi, p)
    oc1 = occurrences(gi, o1)
    oc2 = occurrences(gi, o2)
    r1 = mapply(lbind(shift, o2), oc1)
    r2 = mapply(lbind(shift, o1), oc2)
    go = paint(canvas(bgc, (h, w)), r1 | r2)
    return {'input': gi, 'output': go}


def generate_33b52de3(diff_lb, diff_ub):
    while True:
        h = unifint(diff_lb, diff_ub, (9, 30))
        w = unifint(diff_lb, diff_ub, (9, 30))
        oh = randint(2, (h-3)//3)
        ow = randint(2, (w-3)//3)
        bgc, indicc = sample(interval(0, 10, 1), 2)
        remc = difference(interval(0, 10, 1), (bgc, indicc))
        nc = unifint(diff_lb, diff_ub, (1, 8))
        cols = sample(remc, nc)
        sc = canvas(-1, (oh, ow))
        obj = {(choice(cols), ij) for ij in asindices(sc)}
        sc = paint(sc, obj)
        oh2 = unifint(diff_lb, diff_ub, (1, (h-oh-3)//(oh+1)))
        ow2 = unifint(diff_lb, diff_ub, (1, (w-ow-3)//(ow+1)))
        xx = asindices(canvas(-1, (oh2, ow2)))
        objx = {choice(totuple(xx))}
        nc = randint(0, oh2*ow2)
        for k in range(nc-1):
            objx.add(choice(totuple((xx-objx)&mapply(neighbors, objx))))
        while shape(objx) != (oh2, ow2):
            objx.add(choice(totuple((xx-objx)&mapply(neighbors, objx))))
        tmpg = canvas(bgc, ((oh2+1)*oh-1, (ow2+1)*ow-1))
        tmpg2 = canvas(bgc, ((oh2+1)*oh-1, (ow2+1)*ow-1))
        hh, ww = shape(tmpg)
        for ii, i in enumerate(range(0, hh, oh2+1)):
            for jj, j in enumerate(range(0, ww, ow2+1)):
                tmpg = fill(tmpg, indicc, shift(objx, (i, j)))
                tmpg2 = fill(tmpg2, index(sc, (ii, jj)), shift(objx, (i, j)))
        srco = asobject(sc)
        plaino = asobject(tmpg)
        reso = asobject(tmpg2)
        ubh = h-height(plaino)-height(srco)-1
        ubw = w-width(plaino)-width(srco)-1
        if ubh < 0 or ubw < 0:
            continue
        loci = randint(0, ubh)
        locj = randint(0, ubw)
        if choice((True, False)):
            loci2 = randint(loci+height(plaino)+1, h-height(srco))
            locj2 = randint(0, w-width(srco))
        else:
            loci2 = randint(0, h-height(srco))
            locj2 = randint(locj+width(plaino)+1, w-width(srco))
        loc = (loci, locj)
        loc2 = (loci2, locj2)
        gi = canvas(bgc, (h, w))
        go = canvas(bgc, (h, w))
        gi = paint(gi, shift(plaino, loc))
        go = paint(go, shift(reso, loc))
        gi = paint(gi, shift(srco, loc2))
        go = paint(go, shift(srco, loc2))
        rf = choice((identity, rot90, rot180, rot270, dmirror, cmirror, hmirror, vmirror))
        gi = rf(gi)
        go = rf(go)
        break
    return {'input': gi, 'output': go}


def generate_3490cc26(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (5, 30))
    w = unifint(diff_lb, diff_ub, (5, 30))
    bgc, linc, startc = sample(remove(7, interval(0, 10, 1)), 3)
    gi = canvas(bgc, (h, w))
    go = canvas(bgc, (h, w))
    sp = (randint(0, h-1), randint(1, w-1))
    ln = [sp]
    nelems = unifint(diff_lb, diff_ub, (2, (h*w)//20))
    cands = remove(sp, asindices(gi))
    dotarr = [sp]
    succ = 0
    tr = 0
    maxtr = 5 * nelems
    while tr < maxtr and succ < nelems:
        tr += 1
        sp = ln[-1]
        ep = add(sp, multiply(choice(totuple(dneighbors((0, 0)))), randint(2, 5)))
        ab = connect(sp, ep)
        if not remove(sp, ab).issubset(cands):
            continue
        succ += 1
        ab = sorted(ab, key=lambda ij: manhattan({ij}, {sp}))
        ln.extend(ab[1:])
        dotarr.append(ep)
        cands = cands - (set(ab) & dneighbors(ep))
    gi = fill(gi, linc, dotarr)
    gi = fill(gi, startc, {dotarr[0]})
    go = fill(gi, 7, set(ln) & ofcolor(gi, bgc))
    forb = mapply(fork(combine, hfrontier, vfrontier), set(dotarr))
    forb = forb & mapply(dneighbors, set(dotarr))
    forsureg = (asindices(gi) - forb) & ofcolor(go, bgc)
    nobs = unifint(diff_lb, diff_ub, (0, len(forsureg)//20))
    noise = {choice(totuple(forsureg))}
    for k in range(nobs-1):
        if len(forsureg) == 0:
            break
        loc = choice(totuple(forsureg))
        noise.add(loc)
        forsureg = forsureg - insert(loc, dneighbors(loc))
    gi = fill(gi, linc, noise)
    go = fill(go, linc, noise)
    sf = unifint(diff_lb, diff_ub, (1, 30//max(shape(gi))))
    gi = upscale(gi, sf)
    go = upscale(go, sf)
    return {'input': gi, 'output': go}


def generate_34b99a2b(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (2, 30))
    w = unifint(diff_lb, diff_ub, (1, 14))
    bgc, frontc, c1, c2 = sample(remove(2, interval(0, 10, 1)), 4)
    gi = canvas(bgc, (h, w))
    n1 = randint(1, h*w-1)
    n2 = randint(1, h*w-1)
    inds = asindices(gi)
    l1 = sample(totuple(inds), n1)
    l2 = sample(totuple(inds), n2)
    g1 = fill(gi, c1, l1)
    g2 = fill(gi, c2, l2)
    br = canvas(frontc, (h, 1))
    gi = hconcat(hconcat(g1, br), g2)
    l1, l2 = set(l1), set(l2)
    res = combine(l1, l2) - intersection(l1, l2)
    go = fill(canvas(bgc, (h, w)), 2, res)
    return {'input': gi, 'output': go}


def generate_351d6448(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (3, 6))
    w = unifint(diff_lb, diff_ub, (6, 30))
    bgc, linc = sample(interval(0, 10, 1), 2)
    basec = canvas(bgc, (h, w))
    oh = unifint(diff_lb, diff_ub, (1, h-2))
    ow = unifint(diff_lb, diff_ub, (1, (w-2)//4))
    bnds = asindices(canvas(-1, (oh, ow)))
    obj = {choice(totuple(bnds))}
    nc = randint(1, oh * ow)
    for k in range(nc-1):
        obj.add(choice(totuple((bnds-obj)&mapply(dneighbors, obj))))
    oh, ow = shape(obj)
    remc = difference(interval(0, 10, 1), (bgc, linc))
    nc = unifint(diff_lb, diff_ub, (1, 8))
    cols = sample(remc, nc)
    obj = {(choice(cols), ij) for ij in obj}
    loci = randint(1, h-oh-1)
    obj = shift(obj, (loci, 0))
    gi = paint(basec, obj)
    nrows = randint(2, 4)
    br = canvas(linc, (1, w))
    wofs = 1
    for k in range(nrows-1):
        gi = vconcat(vconcat(gi, br), paint(basec, shift(obj, (0, (k+1)*wofs))))
    go = paint(basec, shift(obj, (0, nrows*wofs)))
    return {'input': gi, 'output': go}


def generate_358ba94e(diff_lb, diff_ub):
    while True:
        h = unifint(diff_lb, diff_ub, (12, 30))
        w = unifint(diff_lb, diff_ub, (12, 30))
        bgc = randint(0, 9)
        nobjs = unifint(diff_lb, diff_ub, (3, (h*w)//20))
        succ = 0
        tr = 0
        maxtr = 5 * nobjs
        gi = canvas(bgc, (h, w))
        remc = remove(bgc, interval(0, 10, 1))
        inds = asindices(gi)
        nholes = []
        while tr < maxtr and succ < nobjs:
            tr += 1
            if len(inds) == 0:
                break
            loc = choice(totuple(inds))
            ncells = unifint(diff_lb, diff_ub, (16, 36))
            obj = {loc}
            for k in range(ncells-1):
                opts = mapply(dneighbors, obj) - obj
                opts = opts & inds
                if len(opts) == 0:
                    break
                loc2 = choice((choice(totuple(opts)), argmin(opts, lambda ij: manhattan({ij}, {center(obj)}))))
                obj.add(loc2)
            col = choice(remc)
            gi2 = fill(gi, col, obj)
            if colorcount(gi, bgc) > (h * w) // 2 + 1:
                gi = gi2
                succ += 1
                inds = inds - (obj | mapply(neighbors, obj))
        objs = objects(gi, T, F, F)
        if len(objs) < 3:
            continue
        bgo = colorfilter(objs, bgc)
        outs = sfilter(bgo, compose(flip, rbind(bordering, gi)))
        robjs = difference(objs, bgo)
        res = mapply(lambda o: recolor(color(argmin(robjs, lambda o2: manhattan(o, o2))), o), outs)
        gi = paint(gi, res)
        objs2 = objects(gi, T, F, T)
        holef = lambda o: len(sfilter(toindices(o), lambda ij: neighbors(ij).issubset(toindices(o))))
        objs2 = order(objs2, lambda o: -holef(o))
        maxs = apply(holef, objs2)
        if len([e for e in maxs if e > 0]) < 3 or max(set(maxs)) < 2:
            continue
        holesarr = []
        mi = min([ee for ee in maxs if ee > 0])
        if len([e for e in maxs if e > min([ee for ee in maxs if ee > 0])]) > 1 and choice((True, False)):
            maxidx = maxs.index(mi)
            holecounts = [mi+1 if e > mi else 0 for e in maxs]
        else:
            ma = max(maxs)
            maxidx = maxs.index(ma)
            holecounts = [mi if e >= mi else 0 for e in maxs]
        holecounts[maxidx] = maxs[maxidx]
        for cnt, o in zip(holecounts, objs2):
            if cnt == 0:
                gi = fill(gi, bgc, o)
            hcands = sfilter(toindices(o), lambda ij: neighbors(ij).issubset(toindices(o)))
            holes = sample(totuple(hcands), cnt)
            gi = fill(gi, bgc, holes)
            holesarr.append(holes)
        goo = objs2[maxidx]
        go = paint(canvas(bgc, shape(goo)), normalize(goo))
        go = fill(go, bgc, shift(holesarr[maxidx], invert(ulcorner(goo))))
        break
    return {'input': gi, 'output': go}


def generate_37d3e8b2(diff_lb, diff_ub):
    while True:
        h = unifint(diff_lb, diff_ub, (12, 30))
        w = unifint(diff_lb, diff_ub, (12, 30))
        bgc = choice(difference(interval(0, 10, 1), (1, 2, 3, 7)))
        nobjs = unifint(diff_lb, diff_ub, (3, (h*w)//20))
        succ = 0
        tr = 0
        maxtr = 5 * nobjs
        gi = canvas(bgc, (h, w))
        remc = remove(bgc, interval(0, 10, 1))
        inds = asindices(gi)
        nholes = []
        while tr < maxtr and succ < nobjs:
            tr += 1
            if len(inds) == 0:
                break
            loc = choice(totuple(inds))
            ncells = unifint(diff_lb, diff_ub, (16, 42))
            obj = {loc}
            for k in range(ncells-1):
                opts = mapply(dneighbors, obj) - obj
                opts = opts & inds
                if len(opts) == 0:
                    break
                loc2 = choice((choice(totuple(opts)), argmin(opts, lambda ij: manhattan({ij}, {center(obj)}))))
                obj.add(loc2)
            col = choice(remc)
            gi2 = fill(gi, col, obj)
            if colorcount(gi, bgc) > (h * w) // 2 + 1:
                gi = gi2
                succ += 1
                inds = inds - (obj | mapply(neighbors, obj))
        objs = objects(gi, T, F, F)
        if len(objs) < 3:
            continue
        bgo = colorfilter(objs, bgc)
        outs = sfilter(bgo, compose(flip, rbind(bordering, gi)))
        robjs = difference(objs, bgo)
        res = mapply(lambda o: recolor(color(argmin(robjs, lambda o2: manhattan(o, o2))), o), outs)
        gi = paint(gi, res)
        objs2 = objects(gi, T, F, T)
        holef = lambda o: len(sfilter(toindices(o), lambda ij: neighbors(ij).issubset(toindices(o))))
        objs2 = order(objs2, lambda o: -holef(o))
        maxs = apply(holef, objs2)
        holesarr = []
        holecounts = [randint(0, m) for m in maxs]
        for cnt, o in zip(holecounts, objs2):
            if cnt == 0:
                gi = fill(gi, bgc, o)
            hcands = sfilter(toindices(o), lambda ij: neighbors(ij).issubset(toindices(o)))
            holes = sample(totuple(hcands), cnt)
            gi = fill(gi, bgc, holes)
            holesarr.append(holes)
        objs = objects(gi, T, F, F)
        bgobjs = colorfilter(objs, bgc)
        remo = difference(objs, bgobjs)
        if len(remo) == 0:
            continue
        reso = sfilter(bgobjs, lambda o: flip(bordering(o, gi)))
        if len(reso) == 0:
            continue
        ofs1 = mfilter(remo, lambda o: size(sfilter(reso, lambda o2: adjacent(o, o2))) == 1)
        ofs2 = mfilter(remo, lambda o: size(sfilter(reso, lambda o2: adjacent(o, o2))) == 2)
        ofs3 = mfilter(remo, lambda o: size(sfilter(reso, lambda o2: adjacent(o, o2))) == 3)
        ofs4 = mfilter(remo, lambda o: size(sfilter(reso, lambda o2: adjacent(o, o2))) == 4)
        go = fill(gi, 1, ofs1)
        go = fill(go, 2, ofs2)
        go = fill(go, 3, ofs3)
        go = fill(go, 7, ofs4)
        break
    return {'input': gi, 'output': go}


def generate_3979b1a8(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (5, 25))
    w = unifint(diff_lb, diff_ub, (5, 25))
    c1, c2, c3 = sample(interval(0, 10, 1), 3)
    cpart = {(h//2, w//2)}
    gi = canvas(c3, (h, w))
    copts = backdrop(inbox(inbox(asindices(gi))))
    cs = randint(1, len(copts))
    for k in range(cs-1):
        cpart.add(choice(totuple((copts-cpart)&mapply(dneighbors, cpart))))
    seen = cpart
    colo = [c1, c2, c3]
    gi = fill(gi, c1, cpart)
    go = canvas(-1, (h+5, w+5))
    go = fill(go, c1, cpart)
    for k in range(1, max(h, w)+5):
        nres = mapply(neighbors, seen) - seen
        gi = fill(gi, colo[k%3], nres)
        go = fill(go, colo[k%3], nres)
        seen |= nres
    return {'input': gi, 'output': go}


def generate_3a301edc(diff_lb, diff_ub):
    bgc, c1, c2 = sample(interval(0, 10, 1), 3)
    g1 = canvas(c1, (1, 1))
    hfac = unifint(diff_lb, diff_ub, (1, 8))
    wfac = unifint(diff_lb, diff_ub, (1, 8))
    g1 = vupscale(hupscale(g1, wfac), hfac)
    marg = unifint(diff_lb, diff_ub, (1, min(30-3*hfac, 30-3*wfac)//2))
    hh = hfac + 2 * marg
    ww = wfac + 2 * marg
    g2 = canvas(c2, (hh, ww))
    gx = paint(g2, shift(asobject(g1), (marg, marg)))
    h = 3*hfac+2*marg
    w = 3*wfac+2*marg
    g3 = canvas(c1, (h, w))
    gx2 = paint(g3, shift(asobject(gx), (hfac, wfac)))
    obj = asobject(gx2)
    h = unifint(diff_lb, diff_ub, (height(gx2), 30))
    w = unifint(diff_lb, diff_ub, (width(gx2), 30))
    go = canvas(bgc, (h, w))
    loci = randint(0, h-height(gx2))
    locj = randint(0, w-width(gx2))
    loc = (loci, locj)
    go = paint(go, shift(obj, loc))
    gobj = ofcolor(go, bgc) | outbox(asindices(go))
    objs = objects(go, T, F, F)
    res = mfilter(objs, lambda o: adjacent(o, gobj))
    gi = fill(go, bgc, res)
    return {'input': gi, 'output': go}


def generate_3b4c2228(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (3, 30))
    w = unifint(diff_lb, diff_ub, (3, 30))
    bgc = choice(difference(interval(0, 10, 1), (1, 3)))
    remc = remove(bgc, remove(3, interval(0, 10, 1)))
    gi = canvas(bgc, (h, w))
    nobjs = unifint(diff_lb, diff_ub, (1, (h*w)//6))
    succ = 0
    tr = 0
    maxtr = 5 * nobjs
    inds = asindices(gi)
    objs = []
    while tr < maxtr and succ < nobjs:
        tr += 1
        loci = randint(0, h-2)
        locj = randint(0, w-2)
        loc = (loci, locj)
        bd = backdrop({loc, add(loc, 1)})
        if bd.issubset(inds):
            succ += 1
            inds = inds - (bd | mapply(dneighbors, bd))
            gi = fill(gi, choice(remc), bd)
            objs.append(bd)
    ngo = randint(1, min(len(objs), 3))
    greeno = objs[:ngo]
    gi = fill(gi, 3, merge(frozenset(greeno)))
    go = canvas(bgc, (3, 3))
    for k in range(ngo):
        go = fill(go, 1, {(k, k)})
    ofc = ofcolor(gi, bgc)
    namt = randint(0, max(0, len(ofc)//2-1))
    noise = sample(totuple(ofc), namt)
    noise = {(choice(remc + (3,)), ij) for ij in noise}
    gi = paint(gi, noise)
    return {'input': gi, 'output': go}


def generate_3d31c5b3(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (1, 7))
    w = unifint(diff_lb, diff_ub, (2, 30))
    bgc, c1, c2, c3, c4 = sample(interval(0, 10, 1), 5)
    c = canvas(bgc, (h, w))
    inds = []
    for k in range(4):
        nn = randint(1, h*w-1)
        locs = sample(totuple(asindices(c)), nn)
        inds.append(locs)
    grids = []
    for col, locs in zip((c1, c2, c3, c4), inds):
        grids.append(fill(c, col, locs))
    gi = vconcat(vconcat(grids[0], grids[1]), vconcat(grids[2], grids[3]))
    go = canvas(bgc, (h, w))
    arr = list(zip((c1, c2, c3, c4), inds))
    for col, locs in [arr[idx] for idx in [2, 3, 1, 0]]:
        go = fill(go, col, locs)
    return {'input': gi, 'output': go}


def generate_3ee1011a(diff_lb, diff_ub):
    while True:
        success = True
        h = unifint(diff_lb, diff_ub, (6, 30))
        w = unifint(diff_lb, diff_ub, (6, 30))
        bgc = randint(0, 9)
        gi = canvas(bgc, (h, w))
        maxd = min(h, w)-1
        dim = unifint(diff_lb, diff_ub, (3, maxd))
        nc = unifint(diff_lb, diff_ub, (2, min(9, 1+(dim-1)//2)))
        cols = sample(remove(bgc, interval(0, 10, 1)), nc)
        margs = [1 for k in range(nc)]
        while margs[0] + sum(margs[1:]) * 2 < dim:
            if margs[0] + sum(margs[1:]) * 2 == dim - 1:
                margs[0] += 1
            else:
                i = randint(0, nc-1)
                margs[i] += 1
        god = sum(margs[1:])*2+margs[0]
        go = canvas(cols[-1], (god, god))
        bx = outbox(asindices(go))
        for col, marg in zip(cols[:-1], margs[::-1][:-1]):
            for k in range(marg):
                bx = inbox(bx)
                go = fill(go, col, bx)
        inds = asindices(gi)
        for col in cols:
            dd = height(ofcolor(go, col))
            obj = connect((0, 0), (0, dd-1)[::choice((+1, -1))])
            cands = occurrences(gi, recolor(bgc, obj))
            if len(cands) == 0:
                success = False
                break
            loc = choice(totuple(cands))
            plcd = shift(obj, loc)
            gi = fill(gi, col, plcd)
        if success:
            break
    return {'input': gi, 'output': go}


def generate_3f23242b(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (4, 30))
    w = unifint(diff_lb, diff_ub, (4, 30))
    forbc = (2, 5, 8)
    copts = difference(interval(0, 10, 1), forbc)
    bgc = choice(copts)
    remc = remove(bgc, copts)
    noccs = unifint(diff_lb, diff_ub, (1, (h*w)//(20+w)))
    gi = canvas(bgc, (h, w))
    go = canvas(bgc, (h, w))
    inds = asindices(gi)
    tr = 0
    succ = 0
    maxtr = 5 * noccs
    fullinds = asindices(gi)
    while tr < maxtr and succ < noccs:
        tr += 1
        if len(inds) == 0:
            break
        loc = choice(totuple(inds))
        bx = outbox(outbox({loc}))
        ln = hfrontier(add(loc, (2, 0)))
        obj = (bx | ln) & fullinds
        if obj.issubset(inds) and backdrop(bx).issubset(inds):
            succ += 1
            inds = inds - mapply(hfrontier, connect((loc[0]-4, 0), (loc[0]+4, 0)))
            col = choice(remc)
            gi = fill(gi, col, {loc})
            go = fill(go, col, {loc})
            grey = insert(add(loc, UP), connect(add(loc, (-2, -2)), add(loc, (-2, 2))))
            blue = connect(add(loc, (2, -2)), add(loc, (2, 2)))
            go = fill(go, 2, obj)
            go = fill(go, 5, grey)
            go = fill(go, 8, blue)
    return {'input': gi, 'output': go}


def generate_40f6cd08(diff_lb, diff_ub):
    nc = unifint(diff_lb, diff_ub, (2, 4))
    bgc = randint(0, 9)
    remc = remove(bgc, interval(0, 10, 1))
    cols = sample(remc, nc)
    objs = []
    dims = [choice((1, 2)) for k in range(nc-1)]
    for no in range(10):
        d1 = randint(1, 4 if nc < 4 else 3)
        d2 = randint(1, 4 if nc < 4 else 3)
        baseo = canvas(cols[0], (d1, d2))
        for i, col in enumerate(cols[1:]):
            for k in range(dims[i]):
                baseo = paint(canvas(col, add(2, shape(baseo))), shift(asobject(baseo), (1, 1)))
        objs.append(baseo)
    ff1 = choice((
        identity,
        lambda g: crop(g, (0, 0), add((1, 1), choice(totuple(ofcolor(g, cols[0]))))),
        lambda g: crop(g, (0, 0), (choice(totuple(apply(first, ofcolor(g, cols[0]))))+1, width(g))),
        lambda g: crop(g, (uppermost(ofcolor(g, cols[0])), 0), (height(ofcolor(g, cols[0])), width(g)))
    ))
    ff2 = choice((identity, rot90, rot180, rot270))
    ff = compose(ff2, ff1)
    objs = apply(ff, objs)
    gio = asobject(objs[0])
    goos = apply(asobject, objs[1:])
    noo = unifint(diff_lb, diff_ub, (2, 10))
    goos = goos[:noo]
    h = unifint(diff_lb, diff_ub, (valmax(objs, height)*2, 30))
    w = unifint(diff_lb, diff_ub, (valmax(objs, width)*2, 30))
    gi = canvas(bgc, (h, w))
    go = canvas(bgc, (h, w))
    loci = randint(0, h-height(gio))
    locj = randint(0, w-width(gio))
    loc = (loci, locj)
    gi = paint(gi, shift(gio, loc))
    go = paint(go, shift(gio, loc))
    locs = asindices(gi) - mapply(neighbors, asindices(gi) - ofcolor(gi, bgc))
    for remo in goos:
        hh, ww = shape(remo)
        cands = sfilter(locs, lambda ij: ij[0] <= h-hh and ij[1] <= w-ww)
        if len(cands) == 0:
            continue
        for k in range(5):
            loc = choice(totuple(cands))
            plcd = shift(remo, loc)
            plcdi = toindices(plcd)
            if plcdi.issubset(locs):
                gi = fill(gi, cols[-1], plcd)
                go = paint(go, plcd)
                locs = locs - (plcdi | mapply(neighbors, plcdi))
                break
    return {'input': gi, 'output': go}


def generate_414297c0(diff_lb, diff_ub):
    inh = unifint(diff_lb, diff_ub, (6, 12))
    inw = unifint(diff_lb, diff_ub, (6, 12))
    h = unifint(diff_lb, diff_ub, (inh+inh//2, 30))
    w = unifint(diff_lb, diff_ub, (inw+inw//2, 30))
    bgc, sqc, indicc = sample(interval(0, 10, 1), 3)
    remc = difference(interval(0, 10, 1), (bgc, sqc, indicc))
    nobjs = unifint(diff_lb, diff_ub, (1, min(7, (inh*inw)//9)))
    loci = randint(1, h-inh-1)
    locj = randint(1, w-inw-1)
    loc = (loci, locj)
    sq = asobject(canvas(sqc, (inh, inw)))
    sqp = shift(sq, loc)
    gi = canvas(bgc, (h, w))
    gi = paint(gi, sqp)
    sqinds = toindices(sqp) - box(sqp)
    bginds = ofcolor(gi, bgc) - outbox(sqp)
    go = identity(gi)
    tr = 0
    maxtr = 10 * nobjs
    succ = 0
    while tr < maxtr and succ < nobjs:
        tr += 1
        if len(sqinds) == 0:
            break
        if len(bginds) == 0:
            break
        l1 = choice(totuple(sqinds))
        l2 = choice(totuple(bginds))
        obj1 = {l1}
        obj2 = {l2}
        ncells = unifint(diff_lb, diff_ub, (3, 16))
        for k in range(ncells-1):
            cands1 = shift((mapply(neighbors, obj1) - obj1) & sqinds, invert(l1))
            cands2 = shift((mapply(neighbors, obj2) - obj2) & bginds, invert(l2))
            cands = cands1 & cands2
            if len(cands) == 0:
                break
            loc = choice(totuple(cands))
            l1p = add(loc, l1)
            l2p = add(loc, l2)
            obj1.add(l1p)
            obj2.add(l2p)
        if len(obj1) > 2:
            cc = choice(remc)
            remc = remove(cc, remc)
            succ += 1
            if choice((True, True, False)):
                go = fill(go, indicc, obj1)
                go = fill(go, cc, {l1})
                gi = fill(gi, indicc, obj2)
                gi = fill(gi, cc, {l1})
                gi = fill(gi, cc, {l2})
                sqinds = sqinds - (obj1 | mapply(neighbors, obj1))
                bginds = bginds - (obj2 | mapply(neighbors, obj2))
            else:
                gi = fill(gi, indicc, obj2)
                gi = fill(gi, cc, {l2})
                bginds = bginds - (obj2 | mapply(neighbors, obj2))
    go = subgrid(sqp, go)
    return {'input': gi, 'output': go}


def generate_423a55dc(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (4, 30))
    w = unifint(diff_lb, diff_ub, (4, 30))
    oh = unifint(diff_lb, diff_ub, (1, h-2))
    ow = unifint(diff_lb, diff_ub, (1, w-2))
    bgc = randint(0, 9)
    gi = canvas(bgc, (h, w))
    cands = backdrop(inbox(asindices(gi)))
    ncells = unifint(diff_lb, diff_ub, (1, min(oh*ow, (h*w)//2-1)))
    obj = {choice(totuple(cands))}
    for k in range(ncells-1):
        obj.add(choice(totuple((cands-obj)&mapply(dneighbors, obj))))
    nc = unifint(diff_lb, diff_ub, (1, 9))
    remc = remove(bgc, interval(0, 10, 1))
    cols = sample(remc, nc)
    obj = {(choice(cols), ij) for ij in obj}
    gi = paint(gi, obj)
    go = canvas(bgc, (h, w))
    for ofs, idx in enumerate(range(lowermost(obj), decrement(uppermost(obj)), -1)):
        oo = sfilter(obj, lambda cij: cij[1][0] == idx)
        go = paint(go, shift(oo, (0, -ofs)))
    return {'input': gi, 'output': go}


def generate_42918530(diff_lb, diff_ub):
    oh = unifint(diff_lb, diff_ub, (4, 8))
    ow = unifint(diff_lb, diff_ub, (4, 8))
    nh = unifint(diff_lb, diff_ub, (2, 29//(oh+1)))
    nw = unifint(diff_lb, diff_ub, (2, 29//(ow+1)))
    h = (oh + 1) * nh + 1
    w = (ow + 1) * nw + 1
    bgc = randint(0, 9)
    gi = canvas(bgc, (h, w))
    go = canvas(bgc, (h, w))
    nc = unifint(diff_lb, diff_ub, (1, min(9, nh*nw)))
    cols = sample(remove(bgc, interval(0, 10, 1)), nc)
    bobj = box(asindices(canvas(-1, (oh, ow))))
    bobji = delta(bobj)
    mpr = dict()
    for i in range(1, h, oh+1):
        for j in range(1, w, ow+1):
            plcd = shift(bobj, (i, j))
            col = choice(cols)
            gi = fill(gi, col, plcd)
            go = fill(go, col, plcd)
            if col in mpr:
                inp = mpr[col]
                inpp = shift(inp, (i, j))
                go = fill(go, col, inpp)
            else:
                ncc = randint(0, len(bobji))
                inp = frozenset(sample(totuple(bobji), ncc))
                inpp = shift(inp, (i, j))
                mpr[col] = inp
                gi = fill(gi, col, inpp)
                go = fill(go, col, inpp)
    return {'input': gi, 'output': go}


def generate_42a15761(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (5, 30))
    w = unifint(diff_lb, diff_ub, (3, 9))
    ub1 = (h-2)*(w-2)
    ub2 = 31//(w+1)
    ub = min(ub1, ub2)
    nobjs = unifint(diff_lb, diff_ub, (3, ub))
    fullw = nobjs * (w+1) - 1
    bgc = randint(0, 9)
    remc = remove(bgc, interval(0, 10, 1))
    gi = canvas(bgc, (h, fullw))
    go = canvas(bgc, (h, fullw))
    bd = asindices(canvas(-1, (h, w)))
    ninc = sample(interval(1, nobjs+1, 1), nobjs)
    objs = []
    for i, j in enumerate(range(0, fullw, w+1)):
        fullo = shift(bd, (0, j))
        cands = fullo - box(fullo)
        holes = frozenset(sample(totuple(cands), ninc[i]))
        col = choice(remc)
        obj = fullo - holes
        gi = fill(gi, col, obj)
        objs.append(recolor(col, normalize(obj)))
    objso = order(objs, compose(invert, size))
    for i, j in enumerate(range(0, fullw, w+1)):
        obj = objso[i]
        go = paint(go, shift(obj, (0, j)))
    return {'input': gi, 'output': go}


def generate_4364c1c4(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (5, 30))
    w = unifint(diff_lb, diff_ub, (5, 30))
    nobjs = unifint(diff_lb, diff_ub, (1, (h*w)//25))
    bgc = randint(0, 9)
    remc = remove(bgc, interval(0, 10, 1))
    gi = canvas(bgc, (h, w))
    go = canvas(bgc, (h, w))
    inds = asindices(gi)
    succ = 0
    tr = 0
    maxtr = 5 * nobjs
    while tr < maxtr and succ < nobjs:
        tr += 1
        oh = unifint(diff_lb, diff_ub, (1, h//4))
        ow = unifint(diff_lb, diff_ub, (3, w//2))
        cands = sfilter(inds, lambda ij: ij[0] <= h-2*oh and ij[1] < h-ow)
        if len(cands) == 0:
            continue
        ulc = choice(totuple(cands))
        bnds = asindices(canvas(-1, (oh, ow)))
        o1 = set(connect((oh-1, 0), (oh-1, ow-1)))
        o2 = set(connect((0, 0), (0, ow-1)))
        nc1 = unifint(diff_lb, diff_ub, (0, (oh-1)*ow))
        nc2 = unifint(diff_lb, diff_ub, (0, (oh-1)*ow))
        for k in range(nc1):
            o1.add(choice(totuple((bnds-o1)&mapply(neighbors, o1))))
        for k in range(nc2):
            o2.add(choice(totuple((bnds-o2)&mapply(neighbors, o2))))
        o1 = shift(o1, ulc)
        o2 = shift(o2, add(ulc, (oh, 0)))
        c1, c2 = sample(remc, 2)
        o1s = shift(o1, LEFT)
        o2s = shift(o2, RIGHT)
        fbl = (o1 | o2) | (o1s | o2s)
        if fbl.issubset(inds):
            succ += 1
            inds = inds - (fbl | mapply(neighbors, fbl))
            gi = fill(gi, c1, o1)
            gi = fill(gi, c2, o2)
            go = fill(go, c1, o1s)
            go = fill(go, c2, o2s)
    return {'input': gi, 'output': go}


def generate_456873bc(diff_lb, diff_ub):
    oh = unifint(diff_lb, diff_ub, (2, 5))
    ow = unifint(diff_lb, diff_ub, (2, 5))
    nh, nw = oh, ow
    h = (oh+1)*nh-1
    w = (ow+1)*nw-1
    bgc, frontc, objc = sample(remove(8, interval(0, 10, 1)), 3)
    bnds = asindices(canvas(-1, (oh, ow)))
    ncells = unifint(diff_lb, diff_ub, (oh+ow-1, oh*ow-1))
    obj = {choice(totuple(bnds))}
    for k in range(ncells-1):
        obj.add(choice(totuple(bnds-obj)))
    while len(apply(first, obj)) != oh or len(apply(last, obj)) != ow:
        obj.add(choice(totuple(bnds-obj)))
    locs = {((oh+1)*i, (ow+1)*j) for i, j in obj}
    plcd = mapply(lbind(shift, obj), locs)
    gi = canvas(bgc, (h, w))
    gi = fill(gi, objc, plcd)
    go = identity(gi)
    if choice((True, False)):
        iloc = randint(0, oh-1)
        sp = (oh+1)*iloc
        for ii in range(sp, sp+oh):
            gi = fill(gi, frontc, hfrontier((ii, 0)))
    else:
        jloc = randint(0, ow-1)
        sp = (ow+1)*jloc
        for jj in range(sp, sp+ow):
            gi = fill(gi, frontc, vfrontier((0, jj)))
    for i, j in obj:
        i2 = (oh+1)*i+i
        j2 = (ow+1)*j+j
        go = fill(go, 8, {(i2, j2)})
    return {'input': gi, 'output': go}


def generate_45737921(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (5, 30))
    w = unifint(diff_lb, diff_ub, (5, 30))
    bgc = randint(0, 9)
    remc = remove(bgc, interval(0, 10, 1))
    nc = unifint(diff_lb, diff_ub, (2, 9))
    remc = sample(remc, nc)
    gi = canvas(bgc, (h, w))
    go = canvas(bgc, (h, w))
    inds = asindices(gi)
    succ = 0
    tr = 0
    nobjs = unifint(diff_lb, diff_ub, (1, (h*w)//16))
    maxtr = 5 * nobjs
    while tr < maxtr and succ < nobjs:
        tr += 1
        oh = unifint(diff_lb, diff_ub, (2, 5))
        ow = unifint(diff_lb, diff_ub, (2, 5))
        cands = sfilter(inds, lambda ij: ij[0] <= h-oh and ij[1] <= w-ow)
        if len(cands) == 0:
            continue
        loc = choice(totuple(cands))
        bnds = asindices(canvas(-1, (oh, ow)))
        bnds = shift(bnds, loc)
        nc = unifint(diff_lb, diff_ub, (2, oh*ow))
        c1, c2 = sample(remc, 2)
        obj = {choice(totuple(bnds))}
        for k in range(nc-1):
            obj.add(choice(totuple((bnds-obj)&mapply(dneighbors, obj))))
        if len(obj) < 2:
            continue
        if obj.issubset(inds):
            obj1 = frozenset(sample(totuple(obj), randint(1, len(obj)-1)))
            obj2 = obj - obj1
            succ += 1
            gi = fill(gi, c1, obj1)
            gi = fill(gi, c2, obj2)
            go = fill(go, c2, obj1)
            go = fill(go, c1, obj2)
            inds = inds - (obj | mapply(neighbors, obj))
    return {'input': gi, 'output': go}


def generate_45bbe264(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (3, 30))
    w = unifint(diff_lb, diff_ub, (3, 30))
    copts = remove(2, interval(0, 10, 1))
    bgc = choice(copts)
    nc = unifint(diff_lb, diff_ub, (1, 8))
    cols = sample(remove(bgc, copts), nc)
    ndots = unifint(diff_lb, diff_ub, (1, min(h, w)))
    ilocs = sample(interval(0, h, 1), ndots)
    jlocs = sample(interval(0, w, 1), ndots)
    locs = pair(ilocs, jlocs)
    gi = canvas(bgc, (h, w))
    go = canvas(bgc, (h, w))
    counter = dict()
    for ij in locs:
        col = choice(cols)
        crs = hfrontier(ij) | vfrontier(ij)
        for ij2 in crs:
            if ij2 in counter:
                counter[ij2] += 1
            else:
                counter[ij2] = 1
        gi = fill(gi, col, {ij})
        go = fill(go, col, crs)
    res = {k for k, v in counter.items() if v > 1}
    go = fill(go, 2, res)
    return {'input': gi, 'output': go}


def generate_48131b3c(diff_lb, diff_ub):
    bgc, fgc = sample(interval(0, 10, 1), 2)
    h = unifint(diff_lb, diff_ub, (2, 15))
    w = unifint(diff_lb, diff_ub, (2, 15))
    ncd = randint(0, (h*w)//2)
    nc = choice((ncd, h*w-ncd))
    nc = max(1, min(nc, h*w-1))
    gi = canvas(bgc, (h, w))
    inds = asindices(gi)
    cels = sample(totuple(inds), nc)
    gi = fill(gi, fgc, cels)
    gox = switch(gi, bgc, fgc)
    go = hconcat(gox, gox)
    go = vconcat(go, go)
    return {'input': gi, 'output': go}


def generate_4852f2fa(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (6, 30))
    w = unifint(diff_lb, diff_ub, (6, 30))
    oh = unifint(diff_lb, diff_ub, (2, h//2))
    ow = unifint(diff_lb, diff_ub, (2, min(5, w-2)))
    bnds = asindices(canvas(-1, (oh, ow)))
    obj = {choice(totuple(bnds))}
    nc = randint(3, oh*ow-1)
    for k in range(nc-1):
        obj.add(choice(totuple((bnds-obj)&mapply(neighbors, obj))))
    while backdrop(obj) == obj:
        obj.add(choice(totuple((bnds-obj)&mapply(neighbors, obj))))
    obj = normalize(obj)
    oh, ow = shape(obj)
    noccs = unifint(diff_lb, diff_ub, (1, 30//ow))
    loci = randint(0, h-oh)
    locj = randint(0, w-ow)
    loc = (loci, locj)
    bgc, objc, indic = sample(interval(0, 10, 1), 3)
    gi = canvas(bgc, (h, w))
    gi = fill(gi, objc, shift(obj, loc))
    ofc = ofcolor(gi, bgc)
    occs = 0
    for k in range(noccs):
        if len(ofc) == 0:
            break
        occs += 1
        locc = choice(totuple(ofc))
        gi = fill(gi, indic, {locc})
        ofc = remove(locc, ofc) - neighbors(locc)
    go = gi
    gox = canvas(bgc, shape(obj))
    gox = fill(gox, objc, obj)
    go = identity(gox)
    for k in range(occs-1):
        go = hconcat(go, gox)
    return {'input': gi, 'output': go}


def generate_48f8583b(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (2, 5))
    w = unifint(diff_lb, diff_ub, (2, 5))
    ncols = unifint(diff_lb, diff_ub, (2, min(9, (h*w+1)//2)))
    ccols = sample(interval(1, 10, 1), ncols)
    ccounts = [1] + [2 for k in range(ncols-1)]
    while sum(ccounts) < h * w:
        cands = [i for i in range(ncols) if i != 0 or min(ccounts[1:]) > ccounts[0] + 1]
        loc = choice(cands)
        ccounts[loc] += 1
    gi = canvas(-1, (h, w))
    inds = asindices(gi)
    for co, cnt in zip(ccols, ccounts):
        locs = sample(totuple(inds), cnt)
        gi = fill(gi, co, locs)
        inds = inds - set(locs)
    go = canvas(0, (h*h, w*w))
    o = asobject(gi)
    for ij in ofcolor(gi, ccols[0]):
        ij2 = multiply(ij, (h, w))
        go = paint(go, shift(o, ij2))
    return {'input': gi, 'output': go}


def generate_4aab4007(diff_lb, diff_ub):
    h1 = unifint(diff_lb, diff_ub, (4, 28))
    w1 = unifint(diff_lb, diff_ub, (4, 28))
    dd = unifint(diff_lb, diff_ub, (1, min(30-h1, 30-w1)))
    h, w = add(dd, (h1, w1))
    c1 = canvas(-1, (h1, w1))
    sps = apply(toivec, interval(0, h1, 1))
    sps += apply(lambda x: (h1-1, x), interval(1, w1, 1))
    nlc = unifint(diff_lb, diff_ub, (2, min(9, len(sps))))
    nrc = unifint(diff_lb, diff_ub, (1, min(9, dd)))
    cx, bgc = sample(interval(0, 10, 1), 2)
    remc = remove(bgc, interval(0, 10, 1))
    lincs = sample(remc, nlc)
    ringcs = sample(remc, nrc)
    lincsx = [choice(remove(cx, lincs))]
    for k in range(len(sps)-1):
        lincsx.append(choice(remove(lincsx[-1], lincs)))
    lincs = lincsx
    ringcs = [choice(ringcs) for k in range(dd-1)] + [cx]
    c1inds = asindices(c1)
    objs = []
    for cc, ij in zip(lincs, sps):
        ln = shoot(ij, (-1, 1))
        c1 = fill(c1, cc, ln)
        objs.append(shift(recolor(cc, ln & c1inds), (dd, dd)))
    gi = canvas(-1, (h, w))
    ginds = asindices(gi)
    for i, cc in enumerate(ringcs):
        ij = (i, i)
        ln1 = shoot(ij, (1, 0))
        ln2 = shoot(ij, (0, 1))
        ln = ln1 | ln2
        gi = fill(gi, cc, ln)
        objs.append(recolor(cc, ln1 & ginds))
        objs.append(recolor(cc, ln2 & ginds))
    gi = paint(gi, shift(asobject(c1), (dd, dd)))
    go = identity(gi)
    noccs = unifint(diff_lb, diff_ub, (1, max(1, (h*w)//30)))
    succ = 0
    tr = 0
    maxtr = 5 * noccs
    finds = asindices(gi)
    while tr < maxtr and succ < noccs:
        tr += 1
        oh = randint(2, randint(2, min(h, w)//2))
        ow = randint(2, randint(2, min(h, w)//2))
        loci = randint(0, h-oh)
        locj = randint(0, w-ow)
        loc = (loci, locj)
        bd = backdrop({loc, add(loc, (oh-1, ow-1))}) & finds
        wg = fill(gi, bgc, bd)
        ofc = ofcolor(wg, bgc)
        if all([len(toindices(o) - ofc) > 0 for o in objs]):
            succ += 1
            gi = wg
    return {'input': gi, 'output': go}


def generate_4b6b68e5(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (8, 30))
    w = unifint(diff_lb, diff_ub, (8, 30))
    bgc = randint(0, 9)
    remc = remove(bgc, interval(0, 10, 1))
    nobjs = unifint(diff_lb, diff_ub, (1, (h*w)//30))
    succ = 0
    tr = 0
    maxtr = 5 * nobjs
    gi = canvas(bgc, (h, w))
    finds = asindices(gi)
    ncy = unifint(diff_lb, diff_ub, (3, 9))
    remc = sample(remc, ncy)
    go = identity(gi)
    while tr < maxtr and succ < nobjs:
        tr += 1
        oh = unifint(diff_lb, diff_ub, (4, h//2-2))
        ow = unifint(diff_lb, diff_ub, (4, w//2-2))
        bnds = asindices(canvas(-1, (oh, ow)))
        obj = {choice(totuple(bnds))}
        ncells = unifint(diff_lb, diff_ub, (oh+ow, oh*ow-1))
        for k in range(ncells):
            obj.add(choice(totuple((bnds-obj)&mapply(dneighbors, obj))))
        obj = normalize(mapply(neighbors, obj) - obj)
        wg = canvas(0, shape(obj))
        wg = fill(wg, 1, obj)
        objsx = objects(wg, T, F, F)
        obj = normalize(toindices(argmax(colorfilter(objsx, 1), size)))
        wg2 = fill(canvas(0, shape(obj)), 1, obj)
        inside = mapply(toindices, sfilter(objects(wg, T, F, F), lambda o: not bordering(o, wg2)))
        oh, ow = shape(obj)
        cands = sfilter(finds, lambda ij: ij[0] <= h-oh and ij[1] <= w-ow)
        if len(cands) == 0:
            continue
        loc = choice(totuple(cands))
        plcd = shift(obj, loc)
        inside = shift(inside, loc)
        if plcd.issubset(finds) and len(inside) > 1:
            succ += 1
            linc = choice(remc)
            remc2 = remove(linc, remc)
            gi = fill(gi, linc, plcd)
            go = fill(go, linc, plcd)
            maxnc = min(len(remc)-1, len(inside) // 2 - 1)
            ninsc = unifint(diff_lb, diff_ub, (1, maxnc))
            insidecols = sample(remc2, ninsc)
            counts = [1] + [0 for k in range(ninsc-1)]
            nince = unifint(diff_lb, diff_ub, (ninsc+1, len(inside)-1))
            while sum(counts) < nince:
                candsx = [i for i in range(ninsc) if i == 0 or counts[i] + 1 < counts[0]]
                idx = choice(candsx)
                counts[idx] += 1
            finside = identity(inside)
            for col, cou in zip(insidecols, counts):
                locsx = sample(totuple(finside), cou)
                gi = fill(gi, col, locsx)
                finside = finside - set(locsx)
            opening = choice((True, False))
            opnc = sfilter(plcd, lambda ij: size(sfilter(remove(ij, plcd), lambda ij2: adjacent({ij}, {ij2}))) == 2)
            opnc = sfilter(plcd, lambda ij: dneighbors(ij) & plcd in [
                {add(ij, (-1, 0)), add(ij, (1, 0))},
                {add(ij, (0, -1)), add(ij, (0, 1))}
            ])
            if len(opnc) == 0:
                opening = False
            if not opening:
                go = fill(go, insidecols[0], inside)
            else:
                inso = toobject(inside, gi)
                go = fill(go, bgc, inso)
                openingh = {choice(totuple(opnc))}
                for k in range(randint(0, (len(plcd)-1)//4)):
                    openingh.add(choice(totuple((plcd-openingh)&mapply(dneighbors, openingh))))
                gi = fill(gi, bgc, openingh)
                go = fill(go, bgc, openingh)
            finds = finds - ((plcd | inside) | mapply(neighbors, plcd))
    return {'input': gi, 'output': go}


def generate_4c177718(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (13, 30))
    w = unifint(diff_lb, diff_ub, (16, 30))
    bgc, barc, srcc, indicc, toplc = sample(interval(0, 10, 1), 5)
    gi = canvas(bgc, (h, w))
    loci = randint(5, h-6)
    gi = fill(gi, barc, hfrontier((loci, 0)))
    oh = unifint(diff_lb, diff_ub, (2, min(loci-2, (h-loci-3)//2)))
    ow = unifint(diff_lb, diff_ub, (2, (w-7)//2))
    bnds = asindices(canvas(-1, (oh, ow)))
    arrow = connect((0, 0), (0, 2)) | connect((0, 1), (2, 1))
    objs = []
    for k in range(2):
        obj = {choice(totuple(bnds))}
        ncels = unifint(diff_lb, diff_ub, (oh+ow-1, oh*ow-1))
        for k2 in range(ncels-1):
            obj.add(choice(totuple((bnds-obj)&mapply(neighbors, obj))))
        while shape(obj) != (oh, ow):
            obj.add(choice(totuple((bnds-obj)&mapply(neighbors, obj))))
        if len(obj) == 5:
            if any([f(obj) == arrow for f in [identity, dmirror, cmirror, hmirror]]):
                obj.add(choice(totuple((bnds-obj)&mapply(neighbors, obj))))
        objs.append(obj)
    srco, topo = objs
    srcoli = randint(0, loci-oh)
    topoli = randint(0, loci-oh)
    indici = randint(0, loci-3)
    srcolj = randint(0, w-3-2*ow)
    topolj = randint(srcolj+ow+3, w-ow)
    indicj = randint(srcolj+ow, topolj-3)
    if choice((True, False)):
        srcolj, topolj = topolj, srcolj
    srcop = shift(srco, (srcoli, srcolj))
    topop = shift(topo, (topoli, topolj))
    orient, ofs = choice([
        (identity, (oh, 0)),
        (dmirror, (0, ow)),
        (hmirror, (-oh, 0)),
        (cmirror, (0, -ow))
    ])
    arrow = orient(arrow)
    indc = shift(arrow, (indici, indicj))
    gi = fill(gi, srcc, srcop)
    gi = fill(gi, toplc, topop)
    gi = fill(gi, indicc, indc)
    gobj = recolor(srcc, normalize(srco)) | shift(recolor(toplc, topo), ofs)
    gobj = normalize(gobj)
    ohh, oww = shape(gobj)
    loci2 = randint(loci+1, h-ohh)
    locj2 = randint(0, w-oww)
    loc2 = (loci2, locj2)
    gobjp = shift(gobj, loc2)
    go = gi
    gi = paint(gi, sfilter(gobjp, matcher(first, srcc)))
    go = paint(go, gobjp)
    go = go[loci+1:]
    mf = choice((identity, rot90, rot180, rot270))
    gi = mf(gi)
    go = mf(go)
    return {'input': gi, 'output': go}


def generate_4cd1b7b2(diff_lb, diff_ub):
    nc = unifint(diff_lb, diff_ub, (2, 8))
    cols = sample(interval(1, 10, 1), nc)
    go = canvas(0, (nc, nc))
    for i in range(nc):
        for j in range(nc):
            go = fill(go, cols[(i+j)%nc], {(i, j)})
    go = tuple(tuple(r) for r in sample(go, nc))
    go = tuple(tuple(r) for r in sample(dmirror(go), nc))
    gi = identity(go)
    for col in cols:
        ofc = ofcolor(go, col)
        nmiss = unifint(diff_lb, diff_ub, (1, nc//2))
        miss = sample(totuple(ofc), nmiss)
        gi = fill(gi, 0, miss)
    return {'input': gi, 'output': go}


def generate_4e45f183(diff_lb, diff_ub):
    bgc1, bgc2, indic = sample(interval(0, 10, 1), 3)
    d = unifint(diff_lb, diff_ub, (2, 8))
    oh, ow = d, d
    h = 3 * d + 4
    w = 3 * d + 4
    gi = canvas(bgc1, (h, w))
    cc = canvas(bgc2, (oh, ow))
    ulco = asindices(canvas(-1, (oh//2, ow//2)))
    nulcc = unifint(diff_lb, diff_ub, (1, len(ulco)))
    ulco = sample(totuple(ulco), nulcc)
    ulco = set(ulco) | {(j, i) for i, j in ulco}
    c00 = fill(cc, indic, ulco)
    c01 = fill(vmirror(c00), indic, ulco)
    c20 = hmirror(c00)
    c02 = vmirror(c00)
    c22 = cmirror(c00)
    c10 = rot270(c01)
    c12 = rot90(c01)
    c21 = rot180(c01)
    c11 = fill(hmirror(c01), indic, ofcolor(c01, indic))
    locs = [
        (1, 1), (1, d+2), (1, 2*d+3),
        (d+2, 1), (d+2, d+2), (d+2, 2*d+3),
        (2*d+3, 1), (2*d+3, d+2), (2*d+3, 2*d+3)
    ]
    grids = [c00, c01, c02, c10, c11, c12, c20, c21, c22]
    for g, l in zip(grids, locs):
        gi = paint(gi, shift(asobject(g), l))
    go = canvas(bgc1, (h, w))
    locs2 = sample(locs, 9)
    for g, l in zip(grids, locs2):
        go = paint(go, shift(asobject(g), l))
    gi, go = go, gi
    return {'input': gi, 'output': go}


def generate_4e469f39(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (8, 30))
    w = unifint(diff_lb, diff_ub, (8, 30))
    nobjs = unifint(diff_lb, diff_ub, (1, (h*w)//25))
    copts = remove(2, interval(0, 10, 1))
    nc = unifint(diff_lb, diff_ub, (1, 7))
    bgc = choice(copts)
    cols = sample(remove(bgc, copts), nc)
    succ = 0
    tr = 0
    maxtr = 5 * nobjs
    gi = canvas(bgc, (h, w))
    go = canvas(bgc, (h, w))
    inds = asindices(gi)
    funds = asindices(gi)
    while tr < maxtr and succ < nobjs:
        tr += 1
        oh = randint(4, h//2)
        ow = randint(4, w//2)
        cands = sfilter(inds, lambda ij: ij[0] <= h-oh and ij[1] <= w-ow)
        if len(cands) == 0:
            continue
        loc = choice(totuple(cands))
        bd = backdrop({loc, add(loc, (oh-1, ow-1))})
        if bd.issubset(inds):
            col = choice(cols)
            hole = choice(totuple(mapply(dneighbors, corners(bd)) & bd))
            rr = remove(hole, box(bd))
            minc = argmin(corners(bd), lambda c: manhattan({c}, {hole}))
            direc = subtract(hole, minc)
            startp = first(outbox(bd) & dneighbors(hole))
            ln = shoot(startp, direc) & funds
            if ln.issubset(inds):
                succ += 1
                gi = fill(gi, col, rr)
                go = fill(go, col, rr)
                go = fill(go, 2, delta(rr) | ln)
                inds = inds - (bd | outbox(bd) | ln)
    return {'input': gi, 'output': go}


def generate_4f537728(diff_lb, diff_ub):
    oh = unifint(diff_lb, diff_ub, (1, 4))
    ow = unifint(diff_lb, diff_ub, (1, 4))
    nh = unifint(diff_lb, diff_ub, (2, 29//(oh+1)))
    nw = unifint(diff_lb, diff_ub, (2, 29//(ow+1)))
    h = unifint(diff_lb, diff_ub, ((oh+1)*nh, 30))
    w = unifint(diff_lb, diff_ub, ((ow+1)*nw, 30))
    bgc, dotc = sample(interval(0, 10, 1), 2)
    remc = difference(interval(0, 10, 1), (bgc, dotc))
    gi = canvas(bgc, (h, w))
    ofsi = randint(0, 2)
    ofsj = randint(0, 2)
    ofs = (ofsi, ofsj)
    cc = canvas(-1, (oh, ow))
    sinds = asindices(cc)
    nc = unifint(diff_lb, diff_ub, (1, min(7, oh*ow)))
    obj = {(choice(remc), ij) for ij in sinds}
    ii = choice(list(range(ofsi, h-oh, oh+1)))
    jj = choice(list(range(ofsj, w-ow, ow+1)))
    go = identity(gi)
    for i in range(ofsi-oh-1, h, oh+1):
        for j in range(ofsj-ow-1, w, ow+1):
            plcd = shift(obj, (i, j))
            gi = fill(gi, dotc, plcd)
            go = fill(go, dotc, plcd)
            if i == ii or j == jj:
                go = paint(go, plcd)
            if i == ii and j == jj:
                gi = paint(gi, plcd)
    rf = choice((identity, rot90, rot180, rot270))
    gi = rf(gi)
    go = rf(go)
    return {'input': gi, 'output': go}


def generate_505fff84(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, ((4, 30)))
    w = unifint(diff_lb, diff_ub, ((6, 30)))
    bgc1, bgc2, lc, rc = sample(interval(0, 10, 1), 4)
    gi = canvas(-1, (h, w))
    bgo = {(choice((bgc1, bgc2)), ij) for ij in asindices(gi)}
    gi = paint(gi, bgo)
    nr = unifint(diff_lb, diff_ub, (1, h-1))
    ilocs = sorted(sample(interval(0, h, 1), nr))
    ow = unifint(diff_lb, diff_ub, (1, w-4))
    jlocs = [randint(0, w-ow-2) for k in range(nr)]
    go = []
    for i, j in zip(ilocs, jlocs):
        gi = fill(gi, lc, {(i, j)})
        gi = fill(gi, rc, {(i, j+ow+1)})
        go.append(gi[i][j+1:j+ow+1])
    go = tuple(go)
    return {'input': gi, 'output': go}


def generate_506d28a5(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (1, 14))
    w = unifint(diff_lb, diff_ub, (2, 30))
    bgc, linc, c1, c2 = sample(remove(3, interval(0, 10, 1)), 4)
    wg = canvas(bgc, (h, w))
    n1 = randint(1, h*w-1)
    n2 = randint(1, h*w-1)
    l1 = sample(totuple(asindices(wg)), n1)
    l2 = sample(totuple(asindices(wg)), n2)
    th = fill(wg, c1, l1)
    bh = fill(wg, c2, l2)
    br = canvas(linc, (1, w))
    gi = vconcat(vconcat(th, br), bh)
    go = fill(wg, 3, combine(l1, l2))
    return {'input': gi, 'output': go}


def generate_50a16a69(diff_lb, diff_ub):
    hp = unifint(diff_lb, diff_ub, (2, 14))
    wp = unifint(diff_lb, diff_ub, (2, 14))
    h = unifint(diff_lb, diff_ub, (2*hp+1, 30))
    w = unifint(diff_lb, diff_ub, (2*wp+1, 30))
    bnds = asindices(canvas(-1, (hp, wp)))
    nc = unifint(diff_lb, diff_ub, (2, 9))
    bgc = randint(0, 9)
    cols = sample(remove(bgc, interval(0, 10, 1)), nc)
    obj = {(choice(cols), ij) for ij in bnds}
    while (vperiod(obj), hperiod(obj)) != (hp, wp):
        obj = {(choice(cols), ij) for ij in bnds}
    gi = canvas(bgc, (h, w))
    nh = 1
    while nh * hp < h:
        nh += 1
    nw = 1
    while nw * wp < w:
        nw += 1
    for i in range(nh-1):
        for j in range(nw-1):
            gi = paint(gi, shift(obj, (i*hp, j*wp)))
    go = canvas(-1, (h, w))
    for i in range(nh+1):
        for j in range(nw+1):
            go = paint(go, shift(obj, (i*hp, j*wp-1)))
    return {'input': gi, 'output': go}


def generate_50aad11f(diff_lb, diff_ub):
    oh = unifint(diff_lb, diff_ub, (2, 6))
    ow = unifint(diff_lb, diff_ub, (2, 15))
    maxno = 29 // (oh+1)
    nobjs = unifint(diff_lb, diff_ub, (1, maxno))
    w = unifint(diff_lb, diff_ub, (ow*2, 30))
    h = unifint(diff_lb, diff_ub, (oh*nobjs+nobjs+1, 30))
    objs = []
    bnds = asindices(canvas(-1, (oh, ow)))
    for k in range(nobjs):
        obj = {choice(totuple(bnds))}
        nc = unifint(diff_lb, diff_ub, (oh+ow-1, oh*ow-1))
        for k2 in range(nc-1):
            obj.add(choice(totuple((bnds-obj)&mapply(neighbors, obj))))
        while shape(obj) != (oh, ow):
            obj.add(choice(totuple((bnds-obj)&mapply(neighbors, obj))))
        objs.append(obj)
    spacings = [1 for k in range(nobjs+1)]
    while sum(spacings) + nobjs * oh < h:
        loc = randint(0, len(spacings)-1)
        spacings[loc] += 1
    jlocs = [randint(1, w-ow-1) for k in range(nobjs)]
    ilocs = []
    for k in range(nobjs):
        iloc = k*oh+sum(spacings[:k+1])
        ilocs.append(iloc)
    bgc, indicc = sample(interval(0, 10, 1), 2)
    remc = difference(interval(0, 10, 1), (bgc, indicc))
    gi = canvas(bgc, (h, w))
    go = canvas(bgc, (nobjs*oh, ow))
    ofs = 0
    for i, j, o in zip(ilocs, jlocs, objs):
        plcd = shift(o, (i, j))
        gi = fill(gi, indicc, plcd)
        iopts = interval(i, i+oh, 1)
        jopts = interval(0, j, 1) + interval(j+ow, w, 1)
        ij = (choice(iopts), choice(jopts))
        col = choice(remc)
        gi = fill(gi, col, {ij})
        go = fill(go, col, shift(o, (ofs, 0)))
        ofs += oh
    if choice((True, False)):
        gi = dmirror(gi)
        go = dmirror(go)
    return {'input': gi, 'output': go}


def generate_50f325b5(diff_lb, diff_ub):
    oh = unifint(diff_lb, diff_ub, (2, 5))
    ow = unifint(diff_lb, diff_ub, (2, 5))
    h = unifint(diff_lb, diff_ub, (3*oh, 30))
    w = unifint(diff_lb, diff_ub, (3*ow, 30))
    bnds = asindices(canvas(-1, (oh, ow)))
    obj = {choice(totuple(bnds))}
    nc = unifint(diff_lb, diff_ub, (3, oh*ow-1))
    for k in range(nc-1):
        obj.add(choice(totuple((bnds-obj)&mapply(neighbors, obj))))
    obj = normalize(obj)
    oh, ow = shape(obj)
    nbgcs = unifint(diff_lb, diff_ub, (1, 5))
    copts = remove(3, interval(0, 10, 1))
    cols = sample(copts, nbgcs+1)
    objc = cols[0]
    bgcs = cols[1:]
    gi = canvas(-1, (h, w))
    bgo = {(choice(bgcs), ij) for ij in asindices(gi)}
    gi = paint(gi, bgo)
    ng = unifint(diff_lb, diff_ub, (2*len(obj), (h*w)//3))
    greens = sample(totuple(asindices(gi)), ng)
    gi = fill(gi, 3, greens)
    cnt = 0
    objs = set()
    arr = (identity, dmirror, cmirror, hmirror, vmirror)
    for mf1 in arr:
        for mf2 in arr:
            f = compose(mf1, mf2)
            objs.add(normalize(f(obj)))
    noccs = unifint(diff_lb, diff_ub, (2, 8))
    for k in range(noccs):
        xx = choice(totuple(objs))
        loci = randint(0, h-height(xx))
        locj = randint(0, w-width(xx))
        locx = (loci, locj)
        gi = fill(gi, objc if k == noccs-1 else 3, shift(xx, locx))
    res = set()
    for o in objs:
        o2 = recolor(3, o)
        occs = occurrences(gi, o2)
        cnt += len(occs)
        resx = mapply(lbind(shift, o), occs)
        res = combine(res, resx)
    go = fill(gi, objc, res)
    return {'input': gi, 'output': go}


def generate_516b51b7(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (6, 30))
    w = unifint(diff_lb, diff_ub, (6, 30))
    copts = difference(interval(0, 10, 1), (2, 3))
    bgc = choice(copts)
    remc = remove(bgc, copts)
    gi = canvas(bgc, (h, w))
    inds = asindices(gi)
    succ = 0
    tr = 0
    nobjs = unifint(diff_lb, diff_ub, (1, (h*w)//25))
    maxtr = 5 * nobjs
    go = canvas(bgc, (h, w))
    while tr < maxtr and succ < nobjs:
        tr += 1
        oh = randint(3, h//3*2)
        ow = randint(3, w//3*2)
        cands = sfilter(inds, lambda ij: ij[0] <= h-oh and ij[1] <= w-ow)
        if len(cands) == 0:
            continue
        loc = choice(totuple(cands))
        bd = backdrop({loc, add(loc, (oh-1, ow-1))})
        if bd.issubset(inds):
            succ += 1
            col = choice(remc)
            gi = fill(gi, col, bd)
            inds = inds - (bd | outbox(bd))
            idx = 0
            bx = inbox(bd)
            go = fill(go, col, box(bd))
            while True:
                go = fill(go, 2 if idx % 2 == 0 else 3, bx)
                if min(shape(bx)) < 3:
                    break
                idx += 1
                bx = inbox(bx)
    return {'input': gi, 'output': go}


def generate_5207a7b5(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (5, 30))
    w = unifint(diff_lb, diff_ub, (5, 30))
    loci = randint(2, h-2)
    locj = randint(1, w-2)
    loc = (loci, locj)
    ln = shoot(loc, UP)
    cols = difference(interval(0, 10, 1), (6, 8))
    bgc, linc = sample(cols, 2)
    gi = canvas(bgc, (h, w))
    gi = fill(gi, linc, ln)
    go = identity(gi)
    for k in range(1, 16):
        go = fill(go, 6, shift(ln, (-2*k, k)))
        go = fill(go, 8, connect(add(loc, (2*k, -k)), (0, loc[1]-k)))
    rf = choice((identity, rot90, rot180, rot270))
    gi = rf(gi)
    go = rf(go)
    return {'input': gi, 'output': go}


def generate_5289ad53(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (3, 30))
    w = unifint(diff_lb, diff_ub, (3, 30))
    cols = difference(interval(0, 10, 1), (2, 3))
    bgc = choice(cols)
    gi = canvas(bgc, (h, w))
    nobjs = unifint(diff_lb, diff_ub, (1, 6))
    inds = asindices(gi)
    succ = 0
    tr = 0
    maxtr = 5 * nobjs
    rc, gc = 0, 0
    while tr < maxtr and succ < nobjs:
        tr += 1
        oh = randint(1, h//3*2)
        ow = randint(1, w//3*2)
        cands = sfilter(inds, lambda ij: ij[0] <= h-oh and ij[1] <= w-ow)
        if len(cands) == 0:
            continue
        loc = choice(totuple(cands))
        bounds = asindices(canvas(-1, (oh, ow)))
        obj = {choice(totuple(bounds))}
        ncells = randint(1, oh*ow)
        for k in range(ncells-1):
            obj.add(choice(totuple((bounds-obj)&mapply(neighbors, obj))))
        obj = shift(obj, loc)
        if obj.issubset(inds):
            succ += 1
            inds = (inds - obj) - mapply(neighbors, obj)
            col = choice((2, 3))
            if col == 2:
                rc += 1
            if col == 3:
                gc += 1
            gi = fill(gi, col, obj)
    go = tuple([3 for k in range(gc)] + [2 for k2 in range(rc)] + [0 for k3 in range(6-gc-rc)])
    go = (go[:3], go[3:])
    return {'input': gi, 'output': go}


def generate_52fd389e(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (6, 30))
    w = unifint(diff_lb, diff_ub, (6, 30))
    bgc = randint(0, 9)
    remc = remove(bgc, interval(0, 10, 1))
    gi = canvas(bgc, (h, w))
    go = canvas(bgc, (h, w))
    nobjs = unifint(diff_lb, diff_ub, (1, (h*w)//36))
    maxtr = 5 * nobjs
    tr = 0
    succ = 0
    inds = asindices(gi)
    while tr < maxtr and succ < nobjs:
        tr += 1
        oh = randint(3, h//2)
        ow = randint(3, w//2)
        cands = sfilter(inds, lambda ij: ij[0] <= h-oh and ij[1] <= w-ow)
        if len(cands) == 0:
            continue
        loc = choice(totuple(cands))
        nd = randint(1, min((oh*ow)//2 - 1, max(oh, ow), (oh-2)*(ow-2)))
        bd = backdrop({loc, add(loc, (oh-1, ow-1))})
        rings = outbox(bd)
        for k in range(nd-1):
            rings = combine(rings, outbox(rings))
        fobj = bd | rings
        if fobj.issubset(inds):
            succ += 1
            inds = inds - fobj
            dcands = totuple(backdrop(inbox(bd)))
            dots = sample(dcands, nd)
            objc, dotc = sample(remc, 2)
            gi = fill(gi, objc, bd)
            gi = fill(gi, dotc, dots)
            go = fill(go, objc, bd)
            go = fill(go, dotc, dots)
            go = fill(go, dotc, rings)
    return {'input': gi, 'output': go}


def generate_54db823b(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (8, 30))
    w = unifint(diff_lb, diff_ub, (8, 30))
    bgc = randint(0, 9)
    remc = remove(bgc, interval(0, 10, 1))
    nc = unifint(diff_lb, diff_ub, (2, 9))
    remc = sample(remc, nc)
    gi = canvas(bgc, (h, w))
    inds = asindices(gi)
    nobjs = unifint(diff_lb, diff_ub, (1, (h*w)//30))
    succ = 0
    tr = 0
    maxtr = 5 * nobjs
    objs = []
    mcs = []
    while tr < maxtr and succ < nobjs:
        tr += 1
        oh = randint(3, h//2)
        ow = randint(3, w//2)
        cands = sfilter(inds, lambda ij: ij[0] <= h-oh and ij[1] <= w-ow)
        if len(cands) == 0:
            continue
        loc = choice(totuple(cands))
        nc = unifint(diff_lb, diff_ub, (6, oh*ow))
        bnds = backdrop({loc, add(loc, (oh-1, ow-1))})
        obj = {choice(totuple(bnds))}
        for k in range(nc-1):
            obj.add(choice(totuple((bnds-obj)&mapply(neighbors, obj))))
        if obj.issubset(inds):
            nc = len(obj)
            succ += 1
            inds = (inds - obj) - mapply(neighbors, obj)
            mc = choice(remc)
            gi = fill(gi, mc, obj)
            objs.append(obj)
            mcs.append(mc)
    leastcols = [choice(remove(mc, remc)) for mc in mcs]
    maxnleastcols = [len(o)//2-1 for o in objs]
    if len(objs) == 1:
        lcidx = 0
        nlc = randint(1, maxnleastcols[0])
    else:
        lcidx = randint(0, len(objs)-1)
        nlc = unifint(diff_lb, diff_ub, (1, min(maxnleastcols[:lcidx]+maxnleastcols[lcidx+1:])-1))
    counts = [randint(nlc+1, xx) if idx != lcidx else nlc for idx, xx in enumerate(maxnleastcols)]
    for cnt, obj, lc in zip(counts, objs, leastcols):
        gi = fill(gi, lc, sample(totuple(obj), cnt))
    go = fill(gi, bgc, objs[lcidx])
    return {'input': gi, 'output': go}


def generate_55059096(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (6, 30))
    w = unifint(diff_lb, diff_ub, (6, 30))
    cols = remove(2, interval(0, 10, 1))
    bgc = choice(cols)
    remc = remove(bgc, cols)
    nc = unifint(diff_lb, diff_ub, (1, 8))
    remc = sample(remc, nc)
    gi = canvas(bgc, (h, w))
    itv = interval(1, min(h, w)-1, 1)
    a, b = sorted(sample(itv, 2))
    if b - a < 2:
        if a > 1:
            a -= 1
        if b < min(h, w) - 2:
            b += 1
    a = insert((a, a), dneighbors((a, a)))
    b = insert((b, b), dneighbors((b, b)))
    ab = recolor(choice(remc), a) | recolor(choice(remc), b)
    ab = normalize(ab)
    hh, ww = shape(ab)
    loci = randint(0, h-hh)
    locj = randint(0, w-ww)
    loc = (loci, locj)
    gi = paint(gi, shift(ab, loc))
    inds = ofcolor(gi, bgc) - mapply(dneighbors, toindices(shift(ab, loc)))
    nobjs = unifint(diff_lb, diff_ub, (0, len(inds)//12))
    succ = 0
    tr = 0
    maxtr = 5 * nobjs
    obj = insert(UNITY, dneighbors(UNITY))
    while tr < maxtr and succ < nobjs:
        tr += 1
        loc = (randint(0, h-3), randint(0, w-3))
        plcd = shift(obj, loc)
        if plcd.issubset(inds):
            inds = inds - (plcd | mapply(dneighbors, plcd))
            succ += 1
            gi = fill(gi, choice(remc), plcd)
    objs = objects(gi, T, F, T)
    lns = set()
    ofc = ofcolor(gi, bgc)
    for o1, o2 in product(objs, objs):
        if o1 != o2:
            c1, c2 = center(o1), center(o2)
            y1, x1 = c1
            y2, x2 = c2
            if x1-x2 != 0 and (y1-y2)/(x1-x2) in (-1, +1):
                ln = difference(connect(c1, c2), {c1, c2})
                if ln.issubset(ofc):
                    lns |= set(ln)
    go = fill(gi, 2, lns)
    mf = choice((identity, rot90, rot180, rot270, dmirror, cmirror, hmirror, vmirror))
    gi = mf(gi)
    go = mf(go)
    return {'input': gi, 'output': go}


def generate_551d5bf1(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (6, 30))
    w = unifint(diff_lb, diff_ub, (6, 30))
    cols = remove(8, interval(0, 10, 1))
    bgc = choice(cols)
    nc = unifint(diff_lb, diff_ub, (1, 8))
    remc = sample(remove(bgc, cols), nc)
    gi = canvas(bgc, (h, w))
    inds = asindices(gi) - box(asindices(gi))
    nobjs = unifint(diff_lb, diff_ub, (1, (h*w)//25))
    succ = 0
    tr = 0
    maxtr = 5 * nobjs
    finds = asindices(gi) - box(asindices(gi))
    go = canvas(bgc, (h, w))
    while tr < maxtr and succ < nobjs:
        tr += 1
        oh = randint(3, h//3+1)
        ow = randint(3, w//3+1)
        cands = sfilter(inds, lambda ij: ij[0] <= h-oh-1 and ij[1] <= w-ow-1)
        if len(cands) == 0:
            continue
        loc = choice(totuple(cands))
        bd = backdrop({loc, add(loc, (oh-1, ow-1))})
        hole = choice(totuple(box(bd)-corners(bd)))
        direci = 1 if hole[0] >= loc[0] + oh - 1 else (-1 if hole[0] <= loc[0] else 0)
        direcj = 1 if hole[1] >= loc[1] + ow - 1 else (-1 if hole[1] <= loc[1] else 0)
        direc = (direci, direcj)
        lnb = shoot(hole, direc)
        ln = lnb & finds
        flg = choice((True, True))
        bdln = bd
        if flg:
            bdln |= ln
        if bdln.issubset(inds):
            succ += 1
            inds = inds - (bdln | outbox(bd))
            col = choice(remc)
            if flg:
                r = box(bd) - {hole}
            else:
                r = box(bd)
            gi = fill(gi, col, r)
            go = fill(go, col, r)
            if flg:
                go = fill(go, 8, backdrop(inbox(bd)) | lnb)
            else:
                go = fill(go, 8, backdrop(inbox(bd)))
    return {'input': gi, 'output': go}


def generate_55783887(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (4, 30))
    w = unifint(diff_lb, diff_ub, (4, 30))
    cols = difference(interval(0, 10, 1), (1, 6))
    bgc = choice(cols)
    a = (0, 0)
    b = unifint(diff_lb, diff_ub, (2, min(h, w)-1))
    b = (b, b)
    ln = connect(a, b)
    loci = randint(0, h-height(ln))
    locj = randint(0, w-width(ln))
    ln = shift(ln, (loci, locj))
    gi = canvas(bgc, (h, w))
    gi = fill(gi, 1, ln & corners(ln))
    rf = choice((identity, rot90, rot180, rot270, dmirror, hmirror, vmirror, cmirror))
    gi = rf(gi)
    h, w = shape(gi)
    noccs = unifint(diff_lb, diff_ub, (1, max(h, w)))
    locs = sample(totuple(asindices(gi)), noccs)
    gi = fill(gi, 1, locs)
    ofc = ofcolor(gi, 1)
    go = identity(gi)
    for a, b in product(ofc, ofc):
        y1, x1 = a
        y2, x2 = b
        if (x1-x2) != 0 and (y1-y2)/(x1-x2) in {1, -1}:
            go = fill(go, 1, connect(a, b))
    ofc2 = ofcolor(go, 1)
    cands = ofc2 - ofc
    cands2 = sfilter(cands, lambda ij: len(ineighbors(ij) & ofc2) == 2)
    np = unifint(diff_lb, diff_ub, (0, len(cands2)//3))
    p = sample(totuple(cands2), np)
    ofcx = ofcolor(go, bgc)
    np2 = unifint(diff_lb, diff_ub, (0, len(ofcx)//10))
    noth = sample(totuple(ofcx), np2)
    gi = fill(gi, 6, combine(p, noth))
    p1 = sfilter(p, lambda ij: connect(decrement(ij), increment(ij)).issubset(ofc2))
    p2 = difference(p, p1)
    plns1 = mapply(fork(combine, rbind(shoot, UNITY), rbind(shoot, NEG_UNITY)), p2)
    plns2 = mapply(fork(combine, rbind(shoot, DOWN_LEFT), rbind(shoot, UP_RIGHT)), p1)
    go = fill(go, 6, combine(plns1, plns2))
    go = fill(go, 6, combine(p, noth))
    return {'input': gi, 'output': go}


def generate_575b1a71(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (3, 30))
    w = unifint(diff_lb, diff_ub, (4, 30))
    jlocs = sorted(sample(interval(0, w, 1), 4))
    cols = difference(interval(0, 10, 1), (1, 2, 3, 4))
    bgc = choice(cols)
    gi = canvas(bgc, (h, w))
    go = canvas(bgc, (h, w))
    remc = remove(bgc, cols)
    nc = unifint(diff_lb, diff_ub, (1, 5))
    colsx = sample(remc, nc)
    for i, j in enumerate(jlocs):
        ncc = unifint(diff_lb, diff_ub, (1, h//2-1))
        ilocs = sample(interval(0, h, 1), ncc)
        obj = {(choice(remc), (ii, j)) for ii in ilocs}
        gi = paint(gi, obj)
        go = fill(go, i+1, obj)
    return {'input': gi, 'output': go}


def generate_5783df64(diff_lb, diff_ub):
    hh = unifint(diff_lb, diff_ub, (2, 10))
    ww = unifint(diff_lb, diff_ub, (2, 10))
    bgc = randint(0, 9)
    remc = remove(bgc, interval(0, 10, 1))
    gi = canvas(bgc, (hh*3, ww*3))
    go = canvas(-1, (3, 3))
    nc = unifint(diff_lb, diff_ub, (1, 9))
    cols = sample(remc, nc)
    for i in range(3):
        for j in range(3):
            col = choice(cols)
            go = fill(go, col, {(i, j)})
            ofsi = randint(0, hh-1)
            ofsj = randint(0, ww-1)
            loc = (hh*i+ofsi, ww*j+ofsj)
            gi = fill(gi, col, {loc})
    return {'input': gi, 'output': go}


def generate_58743b76(diff_lb, diff_ub):
    oh = unifint(diff_lb, diff_ub, (2, 5))
    ow = unifint(diff_lb, diff_ub, (2, 5))
    maxh = (30-oh)//oh
    maxw = (30-ow)//ow
    oh2b = unifint(diff_lb, diff_ub, (2, maxh))
    ow2b = unifint(diff_lb, diff_ub, (2, maxw))
    oh2 = oh2b * oh
    ow2 = ow2b * ow
    bgc1, bgc2 = sample(interval(0, 10, 1), 2)
    remc = difference(interval(0, 10, 1), (bgc1, bgc2))
    nc = unifint(diff_lb, diff_ub, (1, 8))
    remc = sample(remc, nc)
    g1 = canvas(-1, (oh, ow))
    obj = {(choice(remc), ij) for ij in asindices(g1)}
    g1 = paint(g1, obj)
    g2 = canvas(bgc2, (oh2, ow2))
    g2o = canvas(bgc2, (oh2, ow2))
    binds = totuple(asindices(canvas(-1, (oh2b, ow2b))))
    for i in range(oh):
        for j in range(ow):
            nc = unifint(diff_lb, diff_ub, (1, (oh2b*ow2b)//2-1))
            locs = sample(binds, nc)
            objx = {(choice(remc), ij) for ij in locs}
            ofs = (i*oh2b, j*ow2b)
            g2 = paint(g2, shift(objx, ofs))
            g2o = fill(g2o, g1[i][j], shift(locs, ofs))
    h = unifint(diff_lb, diff_ub, (oh*oh2, 30))
    w = unifint(diff_lb, diff_ub, (ow*ow2, 30))
    gi = canvas(bgc1, (h, w))
    l1i = randint(0, h-oh2-oh)
    l1j = randint(0, w-ow2-ow)
    l2i = randint(l1i+oh, h-oh2)
    l2j = randint(l1j+ow, w-ow2)
    l1 = (l1i, l1j)
    l2 = (l2i, l2j)
    so = shift(asobject(g1), l1)
    gio = shift(asobject(g2), l2)
    goo = shift(asobject(g2o), l2)
    gi = paint(gi, so)
    gi = paint(gi, gio)
    go = paint(gi, goo)
    return {'input': gi, 'output': go}


def generate_58e15b12(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (5, 30))
    w = unifint(diff_lb, diff_ub, (5, 30))
    cols = remove(6, interval(0, 10, 1))
    bgc = choice(cols)
    gi = canvas(bgc, (h, w))
    go = canvas(bgc, (h, w))
    nobjs = randint(1, 8)
    succ = 0
    tr = 0
    maxtr = 5 * nobjs
    remc = remove(bgc, cols)
    lincs = sample(remc, nobjs)
    pic = dict()
    while tr < maxtr and succ < nobjs:
        mf = choice((identity, dmirror))
        gi = mf(gi)
        go = mf(go)
        if mf == dmirror:
            pic = {(j, i): v for (i, j), v in pic.items()}
        inds = ofcolor(gi, bgc)
        h, w = shape(gi)
        tr += 1
        oh = unifint(diff_lb, diff_ub, (1, h//4))
        ow = unifint(diff_lb, diff_ub, (1, w//4))
        spac = randint(1, w//4)
        loci = randint(0, h-oh)
        locj = randint(0, w-ow-ow-spac)
        loc = (loci, locj)
        bd1 = backdrop({loc, add(loc, (oh-1, ow-1))})
        bd2 = shift(bd1, (0, ow+spac))
        bd = bd1 | bd2
        if bd.issubset(inds):
            succ += 1
            col = lincs[succ-1]
            gi = fill(gi, col, bd)
            go = fill(go, col, bd)
            ofsets1 =[(oh, -ow), (-oh, -ow)]
            ofsets2 = [(oh, ow), (-oh, ow)]
            for ofsg, bdx in [(ofsets1, bd1), (ofsets2, bd2)]:
                for ofs in ofsg:
                    for i in range(30):
                        plcd = shift(bdx, multiply(i, ofs))
                        go = fill(go, col, plcd)
                        for ij in plcd:
                            if ij in pic:
                                pic[ij] += 1
                            else:
                                pic[ij] = 1
            for ij in bd:
                pic[ij] -= 1
    go = fill(go, 6, {k for k, v in pic.items() if v > 1})
    return {'input': gi, 'output': go}


def generate_59341089(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (1, 30))
    w = unifint(diff_lb, diff_ub, (1, 7))
    gi = canvas(-1, (h, w))
    nc = unifint(diff_lb, diff_ub, (1, 10))
    cols = sample(interval(0, 10, 1), nc)
    gi = paint(gi, {(choice(cols), ij) for ij in asindices(gi)})
    go = hconcat(vmirror(gi), gi)
    go = hconcat(go, go)
    return {'input': gi, 'output': go}


def generate_5a5a2103(diff_lb, diff_ub):
    oh = unifint(diff_lb, diff_ub, (1, 5))
    ow = unifint(diff_lb, diff_ub, (1, 5))
    numh = unifint(diff_lb, diff_ub, (3, min(7, 31//(oh+1))))
    numw = unifint(diff_lb, diff_ub, (3, 31//(ow+1)))
    h = oh * numh + numh - 1
    w = ow * numw + numw - 1
    bgc, linc, indic = sample(interval(0, 10, 1), 3)
    remc = difference(interval(0, 10, 1), (bgc, linc, indic))
    gi = canvas(bgc, (h, w))
    for i in range(oh, h, oh+1):
        gi = fill(gi, linc, hfrontier((i, 0)))
    for j in range(ow, w, ow+1):
        gi = fill(gi, linc, vfrontier((0, j)))
    go = identity(gi)
    colcol = randint(0, numw-1)
    indcol = choice(remove(colcol, interval(0, numw, 1)))
    bnds = asindices(canvas(-1, (oh, ow)))
    colsx = sample(remc, numh)
    for i, c in enumerate(colsx):
        locx = sample(totuple(bnds), randint(1, oh*ow))
        locx = shift(locx, (i*(oh+1), colcol*(ow+1)))
        gi = fill(gi, c, locx)
    obj = sample(totuple(bnds), randint(1, oh*ow))
    objp = shift(obj, multiply((oh+1, ow+1), (randint(0, numh-1), indcol)))
    gi = fill(gi, indic, objp)
    for i in range(numh):
        for j in range(numw):
            objx = shift(obj, multiply((oh+1, ow+1), (i, j)))
            go = fill(go, colsx[i], objx)
    rf = choice((identity, rot90, rot180, rot270))
    gi = rf(gi)
    go = rf(go)
    return {'input': gi, 'output': go}


def generate_5af49b42(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (5, 30))
    w = unifint(diff_lb, diff_ub, (5, 30))
    bgc = randint(0, 9)
    remc = remove(bgc, interval(0, 10, 1))
    remc = sample(remc, len(remc))
    gi = canvas(bgc, (h, w))
    nobjs = unifint(diff_lb, diff_ub, (1, 4))
    cols = [[remc[i], remc[nobjs+i]] for i in range(nobjs)]
    remc = remc[nobjs+nobjs:]
    ncp = unifint(diff_lb, diff_ub, (0, len(remc)))
    for k in range(ncp):
        idx = randint(0, len(cols)-1)
        cc = choice(remc)
        cols[idx].append(cc)
        remc = remove(cc, remc)
    objs = []
    for cs in cols:
        obj = {(0, 0)}
        for k in range(len(cs)-1):
            obj.add(choice(totuple(mapply(dneighbors, obj)-obj)))
        obj = normalize(obj)
        obj = {(c, ij) for c, ij in zip(cs, obj)}
        objs.append(obj)
    objsu = []
    inds = asindices(gi)
    for obj in objs:
        oi = toindices(obj)
        cands = sfilter(inds, lambda ij: shift(oi, ij).issubset(inds))
        if len(cands) == 0:
            continue
        loc = choice(totuple(cands))
        objp = shift(obj, loc)
        gi = paint(gi, objp)
        oi = toindices(objp)
        inds = inds - (oi | mapply(neighbors, oi))
        objsu.append(obj)
    noccs = unifint(diff_lb, diff_ub, (1, len(inds)//(9/len(objsu))))
    succ = 0
    tr = 0
    maxtr = 5 * noccs
    go = identity(gi)
    while tr < maxtr and succ < noccs:
        tr += 1
        o = choice(objsu)
        if len(inds) == 0:
            break
        ij = choice(totuple(inds))
        op = shift(o, ij)
        opi = toindices(op)
        if opi.issubset(inds): 
            succ += 1
            go = paint(go, op)
            col = choice(totuple(palette(op)))
            gi = paint(gi, sfilter(op, matcher(first, col)))
            inds = inds - (opi | mapply(neighbors, opi))
    return {'input': gi, 'output': go}


def generate_5b526a93(diff_lb, diff_ub):
    while True:
        h = unifint(diff_lb, diff_ub, (6, 30))
        w = unifint(diff_lb, diff_ub, (6, 30))
        oh = randint(2, h//3)
        ow = randint(2, w//3)
        cols = remove(8, interval(0, 10, 1))
        bgc = choice(cols)
        remc = remove(bgc, cols)
        nc = unifint(diff_lb, diff_ub, (1, 8))
        remc = sample(remc, nc)
        gi = canvas(bgc, (h, w))
        bnds = asindices(canvas(-1, (oh, ow)))
        ncells = randint(oh+ow-1, oh*ow)
        obj = {choice(totuple(bnds))}
        for k in range(ncells-1):
            obj.add(choice(totuple((bnds-obj)&mapply(neighbors, obj))))
        obj = normalize(obj)
        oh, ow = shape(obj)
        numh = unifint(diff_lb, diff_ub, (2, 29//(oh+1)))
        numw = unifint(diff_lb, diff_ub, (2, 29//(ow+1)))
        ilocs = []
        jlocs = []
        iopts = interval(0, h-oh+1, 1)
        jopts = interval(0, w-ow+1, 1)
        for k in range(numh):
            if len(iopts) == 0:
                break
            loc = choice(iopts)
            ilocs.append(loc)
            iopts = difference(iopts, interval(loc-oh-1, loc+oh+1, 1))
        for k in range(numw):
            if len(jopts) == 0:
                break
            loc = choice(jopts)
            jlocs.append(loc)
            jopts = difference(jopts, interval(loc-ow-1, loc+ow+1, 1))
        ii = choice(ilocs)
        jj = choice(jlocs)
        go = identity(gi)
        for i in ilocs:
            for j in jlocs:
                objp = shift(obj, (i, j))
                go = fill(go, 8, objp)
        for i in ilocs:
            col = choice(remc)
            objp = shift(obj, (i, jj))
            gi = fill(gi, col, objp)
            go = fill(go, col, objp)
        for j in jlocs:
            col = choice(remc)
            objp = shift(obj, (ii, j))
            gi = fill(gi, col, objp)
            go = fill(go, col, objp)
        if 8 in palette(go):
            break
    return {'input': gi, 'output': go}


def generate_5b6cbef5(diff_lb, diff_ub):
    bgc = 0
    h = unifint(diff_lb, diff_ub, (2, 5))
    w = unifint(diff_lb, diff_ub, (2, 5))
    gi = canvas(bgc, (h, w))
    nlocs = unifint(diff_lb, diff_ub, (0, (h*w)//2))
    nlocs = choice((nlocs, h*w-nlocs))
    nlocs = min(max(1, nlocs), h*w-1)
    locs = sample(totuple(asindices(gi)), nlocs)
    nc = unifint(diff_lb, diff_ub, (1, 9))
    cols = sample(interval(1, 10, 1), nc)
    obj = {(choice(cols), ij) for ij in locs}
    gi = paint(gi, obj)
    go = canvas(bgc, (h*h, w*w))
    for ij in locs:
        go = paint(go, shift(obj, multiply(ij, (h, w))))
    return {'input': gi, 'output': go}


def generate_5d2a5c43(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (2, 30))
    w = unifint(diff_lb, diff_ub, (2, 14))
    barc = randint(1, 9)
    remc = remove(barc, interval(1, 10, 1))
    lc = choice(remc)
    rc = choice(remc)
    c = canvas(0, (h, w))
    n1 = randint(1, h*w-1)
    n2 = randint(1, h*w-1)
    inds = totuple(asindices(c))
    l1 = sample(inds, n1)
    l2 = sample(inds, n2)
    ls = fill(c, lc, l1)
    rs = fill(c, rc, l2)
    br = canvas(barc, (h, 1))
    gi = hconcat(hconcat(ls, br), rs)
    go = fill(c, 8, set(l1) | set(l2))
    return {'input': gi, 'output': go}


def generate_604001fa(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (8, 30))
    w = unifint(diff_lb, diff_ub, (8, 30))
    cols = (0, 1, 2, 5, 7, 9)
    bgc = choice(cols)
    nc = unifint(diff_lb, diff_ub, (2, 9))
    remc = sample(remove(bgc, interval(0, 10, 1)), nc)
    gi = canvas(bgc, (h, w))
    go = canvas(bgc, (h, w))
    mpr = (
        (frozenset({(0, 0), (0, 1), (1, 0)}), 6),
        (frozenset({(0, 0), (1, 1), (1, 0)}), 8),
        (frozenset({(1, 1), (0, 1), (1, 0)}), 3),
        (frozenset({(0, 0), (0, 1), (1, 1)}), 4)
    )
    noccs = unifint(diff_lb, diff_ub, (1, (h*w)//20))
    tr = 0
    succ = 0
    maxtr = 5 * noccs
    inds = asindices(gi)
    while tr < maxtr and succ < noccs:
        tr += 1
        indic, resc = choice(mpr)
        oh = randint(3, h//3+1)
        ow = randint(3, w//3+1)
        cands = sfilter(inds, lambda ij: ij[0] <= h - oh and ij[1] <= w - ow)
        loc = choice(totuple(cands))
        if len(cands) == 0:
            continue
        bnds = asindices(canvas(-1, (oh, ow)))
        obj = {choice(totuple(bnds))}
        while shape(obj) != (oh, ow):
            obj.add(choice(totuple((bnds-obj)&mapply(neighbors, obj))))
        obj = shift(obj, loc)
        objc, indicc = sample(remc, 2)
        indiculccands1 = connect(add(loc, (-2, 0)), add(loc, (-2, ow-1)))
        indiculccands2 = connect(add(loc, (0, -2)), add(loc, (oh-1, -2)))
        indiculccands = indiculccands1 | indiculccands2
        indiculccands = sfilter(indiculccands, lambda ij: ij in inds and increment(ij) in inds)
        if len(indiculccands) == 0:
            continue
        indiculc = choice(totuple(indiculccands))
        indico = shift(indic, indiculc)
        fobji = backdrop(outbox(obj)) | backdrop(outbox(indico))
        if fobji.issubset(inds):
            succ += 1
            inds = inds - fobji
            gi = fill(gi, objc, obj)
            gi = fill(gi, indicc, indico)
            go = fill(go, resc, obj)
    return {'input': gi, 'output': go}


def generate_60c09cac(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (1, 15))
    w = unifint(diff_lb, diff_ub, (1, 15))
    nc = unifint(diff_lb, diff_ub, (1, 10))
    cols = sample(interval(0, 10, 1), nc)
    gi = canvas(-1, (h, w))
    obj = {(choice(cols), ij) for ij in asindices(gi)}
    gi = paint(gi, obj)
    go = upscale(gi, 2)
    return {'input': gi, 'output': go}


def generate_62ab2642(diff_lb, diff_ub):
    while True:
        h = unifint(diff_lb, diff_ub, (4, 30))
        w = unifint(diff_lb, diff_ub, (4, 30))
        nobjs = unifint(diff_lb, diff_ub, (3, max(h, w)//2+1))
        copts = difference(interval(0, 10, 1), (7, 8))
        fgc = choice(copts)
        remc = remove(fgc, copts)
        nc = unifint(diff_lb, diff_ub, (1, len(remc)))
        remc = sample(remc, nc)
        gi = canvas(fgc, (h, w))
        bx = box(asindices(gi))
        sps = []
        for k in range(nobjs):
            if len(bx) == 0:
                break
            sp = choice(totuple(bx))
            sps.append(sp)
            bx = remove(sp, bx) - neighbors(sp)
        objs = [set({sp}) for sp in sps]
        inds = asindices(gi) - set(sps)
        while True:
            canbefilled = inds & mapply(dneighbors, {ij for o in objs for ij in o})
            hulls = [mapply(neighbors, o) - o for o in objs]
            canbefilled = sfilter(canbefilled, lambda ij: len(sfilter(hulls, lambda h: ij in h)) == 1)
            if len(canbefilled) == 0:
                break
            ocands = [i for i, h in enumerate(hulls) if len(h & canbefilled) > 0]
            i = choice(ocands)
            cands = mapply(neighbors, objs[i]) & canbefilled
            loc = choice(totuple(cands))
            objs[i].add(loc)
            inds = remove(loc, inds)
        for o in objs:
            col = choice(remc)
            gi = fill(gi, col, o)
        vma = valmax(objs, size)
        vmi = valmin(objs, size)
        vmar = sfilter(objs, matcher(size, vma))
        vmir = sfilter(objs, matcher(size, vmi))
        if len(vmar) > 1 or len(vmir) > 1:
            continue
        go = fill(gi, 7, merge(vmir))
        go = fill(go, 8, merge(vmar))
        break
    return {'input': gi, 'output': go}


def generate_62b74c02(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (2, 30))
    w = unifint(diff_lb, diff_ub, (4, 30))
    ow = unifint(diff_lb, diff_ub, (1, w//2-1))
    bgc = randint(0, 9)
    remc = remove(bgc, interval(0, 10, 1))
    nc = unifint(diff_lb, diff_ub, (1, 9))
    remc = sample(remc, nc)
    bnds = asindices(canvas(-1, (h, ow)))
    obj = {(choice(remc), ij) for ij in bnds}
    obj = sfilter(obj, lambda cij: cij[1][1] != 0) | normalize(sfilter(obj, lambda cij: cij[1][1] == ow-1))
    gi = canvas(bgc, (h, w))
    gi = paint(gi, obj)
    gox = dmirror(dmirror(gi)[:ow])
    xx = dmirror(repeat(dmirror(gi)[ow-1], w-ow-ow))
    go = hconcat(hconcat(gox, xx), gox)
    return {'input': gi, 'output': go}


def generate_639f5a19(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (6, 30))
    w = unifint(diff_lb, diff_ub, (6, 30))
    copts = (0, 5, 7, 8, 9)
    bgc = choice(copts)
    remc = remove(bgc, copts)
    nc = unifint(diff_lb, diff_ub, (1, len(remc)))
    remc = sample(remc, nc)
    gi = canvas(bgc, (h, w))
    go = canvas(bgc, (h, w))
    inds = asindices(gi)
    nobjs = unifint(diff_lb, diff_ub, (1, (h*w)//16))
    tr = 0
    maxtr = 5 * nobjs
    succ = 0
    while tr < maxtr and succ < nobjs:
        tr += 1
        oh = randint(2, h//2-1) * 2
        ow = randint(2, w//2-1) * 2
        cands = sfilter(inds, lambda ij: ij[0] <= h-oh and ij[1] <= w-ow)
        if len(cands) == 0:
            continue
        loc = choice(totuple(cands))
        bd = backdrop({loc, add(loc, (oh-1, ow-1))})
        if bd.issubset(inds):
            succ += 1
            col = choice(remc)
            gi = fill(gi, col, bd)
            bx = box(bd)
            inds = inds - (bd | outbox(bx))
            go = fill(go, 4, bd)
            for bx in [bx, inbox(bx)]:
                ulc = ulcorner(bx)
                llc = llcorner(bx)
                urc = urcorner(bx)
                lrc = lrcorner(bx)
                cc = apply(initset, corners(bx))
                go = fill(go, 6, sfilter(bx, lambda ij: argmin(cc, lambda c: manhattan(c, {ij})) == {ulc}))
                go = fill(go, 2, sfilter(bx, lambda ij: argmin(cc, lambda c: manhattan(c, {ij})) == {llc}))
                go = fill(go, 1, sfilter(bx, lambda ij: argmin(cc, lambda c: manhattan(c, {ij})) == {urc}))
                go = fill(go, 3, sfilter(bx, lambda ij: argmin(cc, lambda c: manhattan(c, {ij})) == {lrc}))
    return {'input': gi, 'output': go}


def generate_642248e4(diff_lb, diff_ub):
    while True:
        h = unifint(diff_lb, diff_ub, (5, 30))
        w = unifint(diff_lb, diff_ub, (3, 30))
        bgc, c1, c2, c3 = sample(interval(0, 10, 1), 4)
        gi = canvas(bgc, (h, w))
        gi = fill(gi, c1, connect((0, 0), (0, w-1)))
        gi = fill(gi, c2, connect((h-1, 0), (h-1, w-1)))
        go = identity(gi)
        cands = ofcolor(gi, bgc)
        if h % 2 == 1:
            cands = sfilter(cands, lambda ij: ij[0] != h//2)
        noccs = unifint(diff_lb, diff_ub, (1, len(cands)//2-1))
        tr = 0
        maxtr = 5 * noccs
        succ = 0
        while tr < maxtr and succ < noccs:
            tr += 1
            loc = choice(totuple(cands))
            flg = loc[0] < h//2
            if flg:
                loc2 = add(loc, UP)
            else:
                loc2 = add(loc, DOWN)
            obj = {loc, loc2}
            if obj.issubset(cands):
                succ += 1
                gi = fill(gi, c3, {loc})
                go = fill(go, c3, {loc})
                go = fill(go, c1 if flg else c2, {loc2})
                cands = cands - obj
        if choice((True, False)):
            gi = dmirror(gi)
            go = dmirror(go)
        if succ > 0:
            break
    return {'input': gi, 'output': go}


def generate_64a7c07e(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (3, 30))
    w = unifint(diff_lb, diff_ub, (3, 30))
    bgc = randint(0, 9)
    remc = remove(bgc, interval(0, 10, 1))
    nc = unifint(diff_lb, diff_ub, (1, 9))
    remc = sample(remc, nc)
    nobjs = unifint(diff_lb, diff_ub, (1, (h*w)//9))
    succ = 0
    tr = 0
    maxtr = 5 * nobjs
    gi = canvas(bgc, (h, w))
    go = canvas(bgc, (h, w))
    inds = asindices(gi)
    while tr < maxtr and succ < nobjs:
        tr += 1
        oh = randint(1, h//2)
        ow = randint(1, w//2)
        bnds = asindices(canvas(-1, (oh, ow)))
        obj = {choice(totuple(bnds))}
        nc = randint(1, oh*ow)
        for k in range(nc-1):
            obj.add(choice(totuple((bnds-obj)&mapply(neighbors, obj))))
        obj = normalize(obj)
        oh, ow = shape(obj)
        cands = sfilter(inds, lambda ij: ij[0]<=h-oh and ij[1]<=w-ow)
        if len(cands) == 0:
            continue
        loc = choice(totuple(cands))
        obj = shift(obj, loc)
        obj2 = shift(obj, (0, ow))
        fobj = obj2 | obj
        if obj.issubset(inds) and fobj.issubset(inds):
            succ += 1
            inds = inds - (fobj | mapply(neighbors, fobj))
            inobj = {(choice(remc), ij) for ij in obj}
            outobj = shift(inobj, (0, ow))
            gi = paint(gi, inobj)
            go = paint(go, outobj)
    return {'input': gi, 'output': go}


def generate_66e6c45b(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (2, 15)) * 2
    w = unifint(diff_lb, diff_ub, (2, 15)) * 2
    bgc, c1, c2, c3, c4 = sample(interval(0, 10, 1), 5)
    gi = canvas(bgc, (h, w))
    go = canvas(bgc, (h, w))
    ln = order(connect((0, 0), multiply((1, 1), min(h, w)//2-1)), sum)
    for c in (c1, c2, c3, c4):
        idx = randint(1, len(ln)-1)
        gi = fill(gi, c, {ln[idx]})
        go = fill(go, c, {ln[idx-1]})
        gi = rot90(gi)
        go = rot90(go)
    return {'input': gi, 'output': go}


def generate_66f2d22f(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (2, 30))
    w = unifint(diff_lb, diff_ub, (2, 15))
    copts = remove(5, interval(0, 10, 1))
    bgc, c1, c2 = sample(copts, 3)
    g = canvas(bgc, (h, w))
    n1 = randint(1, h*w-1)
    n2 = randint(1, h*w-1)
    inds = totuple(asindices(g))
    l1 = sample(inds, n1)
    l2 = sample(inds, n2)
    ll = fill(g, c1, l1)
    rr = fill(g, c2, l2)
    gi = hconcat(ll, rr)
    go = fill(g, 5, asindices(g) - (set(l1) | set(l2)))
    return {'input': gi, 'output': go}


def generate_67636eac(diff_lb, diff_ub):
    while True:
        h = unifint(diff_lb, diff_ub, (3, 30))
        w = unifint(diff_lb, diff_ub, (4, 30))
        oh = randint(1, h//3)
        no = randint(1, w//3)
        ow = unifint(diff_lb, diff_ub, (1, w//(no+1)))
        bnds = asindices(canvas(-1, (oh, ow)))
        objs = []
        for k in range(no):
            obj = {choice(totuple(bnds))}
            nc = randint(oh+ow-1, oh*ow)
            for kk in range(nc-1):
                obj.add(choice(totuple((bnds-obj)&mapply(neighbors, obj))))
            while shape(obj) != (oh, ow):
                obj.add(choice(totuple((bnds-obj)&mapply(neighbors, obj))))
            objs.append(obj)
        bgc = randint(0, 9)
        remc = remove(bgc, interval(0, 10, 1))
        nc = unifint(diff_lb, diff_ub, (1, 9))
        remc = sample(remc, nc)
        gi = canvas(bgc, (h, w))
        go = canvas(bgc, (oh, ow*no))
        cntr = [0 for k in range(h)]
        Lspacs = [0] + [1 for k in range(no-1)] + [0]
        while sum(Lspacs) + no * ow < w:
            idx = randint(0, len(Lspacs)-1)
            Lspacs[idx] += 1
        ofs = 0
        for i, obj in enumerate(objs):
            ofs += Lspacs[i]
            c = choice(remc)
            j = randint(0, h-oh)
            gi = fill(gi, c, shift(obj, (j, ofs)))
            ofs += ow
            go = fill(go, c, shift(obj, (0, i*ow)))
            for jj in range(j, j+oh):
                cntr[jj] += 1
        if no == 0 or max(cntr) > 1:
            break
    if choice((True, False)):
        gi = dmirror(gi)
        go = dmirror(go)
    return {'input': gi, 'output': go}


def generate_68b67ca3(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (1, 15)) * 2
    w = unifint(diff_lb, diff_ub, (1, 15)) * 2
    bgc = randint(0, 9)
    gi = canvas(bgc, (h, w))
    oh = unifint(diff_lb, diff_ub, (1, h//2))
    ow = unifint(diff_lb, diff_ub, (1, w//2))
    bnds = asindices(canvas(-1, (oh, ow)))
    obj = {choice(totuple(bnds))}
    nc = randint(oh+ow-1, oh*ow)
    for k in range(nc-1):
        obj.add(choice(totuple((bnds-obj)&mapply(neighbors, obj))))
    obj = normalize(obj)
    nc = unifint(diff_lb, diff_ub, (1, 9))
    remc = remove(bgc, interval(0, 10, 1))
    remc = sample(remc, nc)
    obj = {(choice(remc), ij) for ij in obj}
    go = paint(canvas(bgc, shape(obj)), obj)
    obj2 = {(c, (i*2, j*2)) for c, (i, j) in obj}
    oh2, ow2 = shape(obj2)
    loci = randint(0, h-oh2)
    locj = randint(0, w-ow2)
    loc = (loci, locj)
    obj2 = shift(obj2, loc)
    gi = paint(gi, obj2)
    return {'input': gi, 'output': go}


def generate_69889d6e(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (3, 30))
    w = unifint(diff_lb, diff_ub, (3, 30))
    bgc, c1, c2 = sample(interval(0, 10, 1), 3)
    gi = canvas(bgc, (h, w))
    if choice((True, False)):
        sp = (unifint(diff_lb, diff_ub, (1, h-1)), 0)
    else:
        sp = (h-1, h-2-unifint(diff_lb, diff_ub, (0, h-2)))
    gi = fill(gi, c1, {sp})
    cands = shift(asindices(canvas(-1, (h-2, w-2))), (1, 1))
    nn = unifint(diff_lb, diff_ub, (0, len(cands)//3))
    no = sample(totuple(cands), nn)
    gi = fill(gi, c2, no)
    go = identity(gi)
    finds = asindices(gi)
    direc = (-1, 0)
    mpr = {(-1, 0): (0, 1), (0, 1): (-1, 0)}
    while True:
        wantto1 = add(sp, direc)
        if wantto1 not in finds:
            break
        wantto2 = add(sp, mpr[direc])
        if index(go, wantto1) == bgc:
            go = fill(go, c1, {wantto1})
            sp = wantto1
            direc = mpr[direc]
        elif index(go, wantto2) == bgc:
            go = fill(go, c1, {wantto2})
            sp = wantto2
        else:
            break
    return {'input': gi, 'output': go}


def generate_6a11f6da(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (2, 10))
    w = unifint(diff_lb, diff_ub, (2, 30))
    bgc, c1, c2, c3 = sample(interval(0, 10, 1), 4)
    g = canvas(bgc, (h, w))
    n1 = randint(1, h*w-1)
    n2 = randint(1, h*w-1)
    n3 = randint(1, h*w-1)
    inds = totuple(asindices(g))
    l1 = sample(inds, n1)
    l2 = sample(inds, n2)
    l3 = sample(inds, n3)
    g1 = fill(g, c1, l1)
    g2 = fill(g, c2, l2)
    g3 = fill(g, c3, l3)
    gi = vconcat(vconcat(g1, g2), g3)
    go = fill(fill(fill(g, c2, l2), c1, l1), c3, l3)
    return {'input': gi, 'output': go}


def generate_6df30ad6(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (5, 30))
    w = unifint(diff_lb, diff_ub, (5, 30))
    oh = randint(2, h//2)
    ow = randint(2, w//2)
    bnds = asindices(canvas(-1, (oh, ow)))
    obj = {choice(totuple(bnds))}
    nc = randint(oh+ow-1, oh*ow)
    for k in range(nc-1):
        obj.add(choice(totuple((bnds-obj)&mapply(dneighbors, obj))))
    obj = normalize(obj)
    oh, ow = shape(obj)
    loci = randint(0, h-oh)
    locj = randint(0, w-ow)
    loc = (loci, locj)
    obj = shift(obj, loc)
    bgc, objc = sample(interval(0, 10, 1), 2)
    remc = difference(interval(0, 10, 1), (bgc, objc))
    numc = unifint(diff_lb, diff_ub, (1, 8))
    remc = sample(remc, numc)
    gi = canvas(bgc, (h, w))
    gi = fill(gi, objc, obj)
    cands = ofcolor(gi, bgc) - mapply(neighbors, obj)
    nc = unifint(diff_lb, diff_ub, (1, len(cands)//4))
    cellsi = sample(totuple(cands), nc)
    cells = {(choice(remc), ij) for ij in cellsi}
    gi = paint(gi, cells)
    vm = valmin(cellsi, lambda a: valmin(obj, lambda b: ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5))
    ofvm = sfilter(cellsi, matcher(lambda a: valmin(obj, lambda b: ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5), vm))
    gi = fill(gi, bgc, ofvm)
    ch = choice(totuple(ofvm))
    chc = sfilter(cells, lambda cij: cij[1] == ch)
    gi = paint(gi, chc)
    go = fill(canvas(bgc, (h, w)), color(chc), obj)
    return {'input': gi, 'output': go}


def generate_6ea4a07e(diff_lb, diff_ub):
    bgc = 0
    h = unifint(diff_lb, diff_ub, (2, 30))
    w = unifint(diff_lb, diff_ub, (2, 30))
    ncd = unifint(diff_lb, diff_ub, (0, (h*w)//2+1))
    nc = choice((ncd, h*w-ncd))
    nc = min(max(1, nc), h*w-1)
    gi = canvas(bgc, (h, w))
    locs = sample(totuple(asindices(gi)), nc)
    mpr = ((8, 2), (3, 1), (5, 4))
    inc, out = choice(mpr)
    gi = fill(gi, inc, locs)
    go = fill(canvas(out, (h, w)), bgc, locs)
    return {'input': gi, 'output': go}


def generate_6f473927(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (3, 30))
    w = unifint(diff_lb, diff_ub, (3, 15))
    bgc = 0
    lh = canvas(bgc, (h, w))
    fgc = choice(difference(interval(0, 10, 1), (bgc, 8)))
    inds = asindices(lh)
    forb = connect((0, 0), (h-1, 0))
    rem = inds - forb
    nc = randint(1, h*(w-1))
    obj = {(randint(0, h-1), w-1)}
    for k in range(nc-1):
        obj.add(choice(totuple((rem-obj)&mapply(neighbors, obj))))
    gi = fill(lh, fgc, obj)
    rh = vmirror(fill(canvas(8, (h, w)), 0, obj))
    go = hconcat(gi, rh)
    if choice((True, False)):
        gi = vmirror(gi)
        go = vmirror(go)
    return {'input': gi, 'output': go}


def generate_7039b2d7(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (4, 30))
    w = unifint(diff_lb, diff_ub, (4, 30))
    nh = unifint(diff_lb, diff_ub, (1, h//2-1))
    nw = unifint(diff_lb, diff_ub, (1, w//2-1))
    nc = unifint(diff_lb, diff_ub, (1, 9))
    bgc = randint(0, 9)
    gi = canvas(bgc, (h, w))
    remc = remove(bgc, interval(0, 10, 1))
    remc = sample(remc, nc)
    icands = interval(0, h, 1)
    jcands = interval(0, w, 1)
    ichos = []
    jchos = []
    for k in range(nh):
        if len(icands) == 0:
            break
        ii = choice(icands)
        ichos.append(ii)
        icands = difference(icands, (ii-1, ii, ii+1))
    for k in range(nw):
        if len(jcands) == 0:
            break
        jj = choice(jcands)
        jchos.append(jj)
        jcands = difference(jcands, (jj-1, jj, jj+1))
    ff = combine(apply(compose(hfrontier, toivec), ichos), apply(compose(vfrontier, tojvec), jchos))
    for f in sample(ff, len(ff)):
        gi = fill(gi, choice(remc), f)
    go = canvas(bgc, (len(ichos)+1, len(jchos)+1))
    return {'input': gi, 'output': go}


def generate_705a3229(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (2, 15)) * 2
    w = unifint(diff_lb, diff_ub, (2, 15)) * 2
    bgc = randint(0, 9)
    remc = remove(bgc, interval(0, 10, 1))
    gi = canvas(bgc, (h, w))
    go = canvas(bgc, (h, w))
    nobjs = unifint(diff_lb, diff_ub, (1, min(h, w)*2-1))
    inds = asindices(gi) - corners(asindices(gi))
    succ = 0
    tr = 0
    maxtr = 5 * nobjs
    finds = asindices(gi)
    while succ < nobjs and tr < maxtr:
        tr += 1
        if len(inds) == 0:
            break
        loc = choice(totuple(inds))
        d1 = UP if loc[0] < h//2 else DOWN
        d2 = LEFT if loc[1] < w//2 else RIGHT
        ln = shoot(loc, d1) | shoot(loc, d2)
        ln = ln & finds
        if ln.issubset(inds):
            succ += 1
            inds = inds - ln
            col = choice(remc)
            gi = fill(gi, col, {loc})
            go = fill(go, col, ln)
    return {'input': gi, 'output': go}


def generate_712bf12e(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (4, 30))
    w = unifint(diff_lb, diff_ub, (4, 30))
    bgc, sc, oc = sample(interval(0, 10, 1), 3)
    gi = canvas(bgc, (h, w))
    nc = unifint(diff_lb, diff_ub, (1, w//3))
    locs = sorted(sample(interval(1, w-1, 1), nc))
    for j in locs:
        gi = fill(gi, sc, {(h-1, j)})
    rems = ofcolor(gi, bgc)
    noth = unifint(diff_lb, diff_ub, (1, len(rems)//3))
    safep = choice(totuple(backdrop(inbox(asindices(gi)))))
    oth = sample(remove(safep, totuple(rems)), noth-1)
    oth = insert(safep, set(oth))
    gi = fill(gi, oc, oth)
    go = identity(gi)
    plocs = ofcolor(gi, bgc)
    for j in locs:
        sp = (h-1, j)
        while True:
            if sp[0] == 0:
                break
            elif add(sp, UP) in plocs:
                go = fill(go, sc, {add(sp, UP)})
                sp = add(sp, UP)
            elif add(sp, RIGHT) in plocs:
                go = fill(go, sc, {add(sp, RIGHT)})
                sp = add(sp, RIGHT)
            else:
                break
    rf = choice((identity, rot90, rot180, rot270))
    gi = rf(gi)
    go = rf(go)
    return {'input': gi, 'output': go}


def generate_72207abc(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (3, 30))
    w = unifint(diff_lb, diff_ub, (5, 30))
    bgc = randint(0, 9)
    remc = remove(bgc, interval(0, 10, 1))
    nc = unifint(diff_lb, diff_ub, (1, 9))
    remc = sample(remc, nc)
    gi = canvas(bgc, (h, w))
    go = canvas(bgc, (h, w))
    itv = interval(1, h-1, 1)
    nrows = unifint(diff_lb, diff_ub, (1, min(len(itv), max(1, h//2-1))))
    ilocs = sorted(sample(itv, nrows))
    ofs = 1
    jlocs = [0]
    while jlocs[-1] <= w:
        jlocs.append(jlocs[-1]+ofs)
        ofs += 1
    jlocs = [j for j in jlocs if j < w]
    for i in ilocs:
        nocc = randint(1, len(jlocs)-1)
        cols = [choice(remc) for k in range(nocc)]
        obj = set()
        obj2 = set()
        for idx, j in enumerate(jlocs):
            if idx < nocc:
                obj.add((cols[idx%len(cols)], (i, j)))
            else:
                obj2.add((cols[idx%len(cols)], (i, j)))
        gi = paint(gi, obj)
        go = paint(go, obj | obj2)
    rf = choice((identity, rot90, rot180, rot270))
    gi = rf(gi)
    go = rf(go)
    return {'input': gi, 'output': go}


def generate_72a961c9(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (5, 30))
    w = unifint(diff_lb, diff_ub, (3, 30))
    copts = difference(interval(0, 10, 1), (2, 8))
    bgc = choice(copts)
    remc = remove(bgc, copts)
    nc = unifint(diff_lb, diff_ub, (1, len(remc)))
    remc = sample(remc, nc)
    gi = canvas(bgc, (h, w))
    go = canvas(bgc, (h, w))
    nl = unifint(diff_lb, diff_ub, (1, h//5))
    lopts = interval(4, h, 1)
    llocs = []
    for k in range(nl):
        if len(lopts) == 0:
            break
        lloc = choice(lopts)
        llocs.append(lloc)
        lopts = difference(lopts, interval(lloc-4, lloc+6, 1))
    for i in llocs:
        col = choice(remc)
        gi = fill(gi, col, hfrontier((i, 0)))
        go = fill(go, col, hfrontier((i, 0)))
        nd = unifint(diff_lb, diff_ub, (1, w//2))
        jlocs = sample(interval(0, w, 1), nd)
        for j in jlocs:
            col2 = choice((2, 8))
            sp = (i, j)
            ep = (i-(3 if col2 == 8 else 4), j)
            gi = fill(gi, col2, {sp})
            go = fill(go, col, connect(sp, ep))
            go = fill(go, col2, {sp})
            go = fill(go, col2, {ep})
    return {'input': gi, 'output': go}


def generate_73182012(diff_lb, diff_ub):
    d = unifint(diff_lb, diff_ub, (1, 14))
    h = unifint(diff_lb, diff_ub, (2*d+1, 30))
    w = unifint(diff_lb, diff_ub, (2*d+1, 30))
    bnds = asindices(canvas(-1, (d, d)))
    nc = randint(d+d-1, d*d)
    locs = sample(totuple(bnds), nc)
    locs = sfilter(locs, lambda ij: ij[0] <= ij[1])
    bgc = randint(0, 9)
    nc = unifint(diff_lb, diff_ub, (1, 9))
    remc = remove(bgc, interval(0, 10, 1))
    remc = sample(remc, nc)
    obj = {(choice(remc), ij) for ij in locs}
    obj = obj | {(col, (j, i)) for col, (i, j) in obj}
    obj = normalize(obj)
    d = max(shape(obj))
    go = paint(canvas(bgc, shape(obj)), obj)
    obj = obj | shift(vmirror(obj), (0, d)) | shift(hmirror(obj), (d, 0)) | shift(cmirror(obj), (d, d))
    loci = randint(0, h-d-d)
    locj = randint(0, w-d-d)
    loc = (loci, locj)
    objp = shift(obj, loc)
    gi = canvas(bgc, (h, w))
    gi = paint(gi, objp)
    return {'input': gi, 'output': go}


def generate_73c3b0d8(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (4, 30))
    w = unifint(diff_lb, diff_ub, (2, 30))
    iloc = randint(2, h-1)
    bgc, linc = sample(interval(0, 10, 1), 2)
    remc = difference(interval(0, 10, 1), (bgc, linc))
    nc = unifint(diff_lb, diff_ub, (1, 8))
    remc = sample(remc, nc)
    icands = interval(0, iloc-1, 1) + interval(iloc+1, h, 1)
    ndots = unifint(diff_lb, diff_ub, (1, len(icands)))
    fixd = choice(interval(0, iloc-1, 1))
    dots = sorted([fixd] + sample(remove(fixd, icands), ndots-1))
    gi = canvas(bgc, (h, w))
    gi = fill(gi, linc, hfrontier((iloc, 0)))
    maxl = max(sfilter(dots, lambda i: i < iloc))
    cols = []
    go = identity(gi)
    for i in dots:
        col = choice(remc)
        cols.append(col)
        j = randint(0, w-1)
        gi = fill(gi, col, {(i, j)})
        go = fill(go, col, {(i+1, j)})
        if i == maxl:
            jj = j
    go = fill(go, cols[dots.index(maxl)], shoot((maxl+1, jj), (-1, -1)) | shoot((maxl+1, jj), (-1, 1)))
    return {'input': gi, 'output': go}


def generate_73ccf9c2(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (5, 30))
    w = unifint(diff_lb, diff_ub, (5, 30))
    bgc = randint(0, 9)
    remc = remove(bgc, interval(0, 10, 1))
    nc = unifint(diff_lb, diff_ub, (1, 9))
    remc = sample(remc, nc)
    noccs = unifint(diff_lb, diff_ub, (1, (h*w)//25))
    succ = 0
    tr = 0
    maxtr = 5 * noccs
    gi = canvas(bgc, (h, w))
    inds = asindices(gi)
    oh = unifint(diff_lb, diff_ub, (2, h//2))
    ow = unifint(diff_lb, diff_ub, (2, w//2))
    bnds = asindices(canvas(-1, (oh, ow)))
    nc = randint(oh+ow-1, oh*ow)
    nsobj = {choice(totuple(bnds))}
    for k in range(nc-1):
        nsobj.add(choice(totuple((bnds-nsobj)&mapply(neighbors, nsobj))))
    nsobj = {(choice(remc), ij) for ij in nsobj}
    if nsobj == vmirror(nsobj):
        while len(nsobj) < oh * ow:
            nsobji = toindices(nsobj)
            nsobj.add((choice(remc), choice(totuple((bnds-nsobji)&mapply(neighbors, nsobji)))))
            if nsobji != vmirror(nsobji):
                break
        if nsobj == vmirror(nsobj) and len(nsobj) == oh * ow:
            cands = sfilter(nsobj, lambda cij: cij[1][1] != ow//2)
            nsobj = remove(choice(totuple(cands)), nsobj)
    nsobj = normalize(nsobj)
    go = paint(canvas(bgc, shape(nsobj)), nsobj)
    loci = randint(0, h-height(nsobj))
    locj = randint(0, w-width(nsobj))
    loc = (loci, locj)
    nsobjp = shift(nsobj, loc)
    gi = paint(gi, nsobjp)
    nsobjpi = toindices(nsobjp)
    inds = inds - (nsobjpi | mapply(neighbors, nsobjpi))
    while tr < maxtr and succ < noccs:
        tr += 1
        oh = unifint(diff_lb, diff_ub, (1, h//2))
        ow = unifint(diff_lb, diff_ub, (1, w//4))
        bnds = asindices(canvas(-1, (oh, ow)))
        nc = randint(oh+ow-1, oh*ow)
        obj = {choice(totuple(bnds))}
        for k in range(nc-1):
            obj.add(choice(totuple((bnds-obj)&mapply(neighbors, obj))))
        obj = normalize(obj)
        obj = {(choice(remc), ij) for ij in obj}
        oh, ow = shape(obj)
        obj = combine(obj, shift(vmirror(obj), (0, -ow+choice((0, 1)))))
        obj = normalize(obj)
        oh, ow = shape(obj)
        cands = sfilter(inds, lambda ij: ij[0] <= h-oh and ij[1] <= w-ow)
        if len(cands) == 0:
            continue
        loc = choice(totuple(cands))
        objp = shift(obj, loc)
        objpi = toindices(objp)
        if objpi.issubset(inds):
            succ += 1
            inds = inds - (objpi | mapply(neighbors, objpi))
            gi = paint(gi, objp)
    return {'input': gi, 'output': go}


def generate_759f3fd3(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (4, 30))
    w = unifint(diff_lb, diff_ub, (4, 30))
    copts = remove(4, interval(0, 10, 1))
    bgc, linc = sample(copts, 2)
    gi = canvas(bgc, (h, w))
    go = canvas(bgc, (h, w))
    loc = choice(totuple(asindices(gi)))
    fs = hfrontier(loc) | vfrontier(loc)
    gi = fill(gi, linc, fs)
    bx = {loc}
    for k in range(30):
        go = fill(go, 4, bx)
        bx = outbox(outbox(bx))
    go = fill(go, linc, fs)
    return {'input': gi, 'output': go}


def generate_762cd429(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (4, 30))
    w = unifint(diff_lb, diff_ub, (4, 30))
    oh = randint(1, h//4) * 2
    ow = randint(1, w//2-1)
    bnds = asindices(canvas(-1, (oh, ow)))
    bgc = randint(0, 9)
    gi = canvas(bgc, (h, w))
    remc = remove(bgc, interval(0, 10, 1))
    nc = unifint(diff_lb, diff_ub, (1, 9))
    remc = sample(remc, nc)
    obj = {(choice(remc), ij) for ij in bnds}
    loci = randint(1, h-oh-1)
    locj = 0
    loc = (loci, locj)
    obj = shift(obj, loc)
    gi = paint(gi, obj)
    go = identity(gi)
    while True:
        obj = upscale(obj, 2)
        obj = shift(obj, (-halve(halve(height(obj))), halve(width(obj))))
        go = paint(go, obj)
        if rightmost(obj) > w:
            break
    rf = choice((identity, rot90, rot180, rot270))
    gi = rf(gi)
    go = rf(go)
    return {'input': gi, 'output': go}


def generate_770cc55f(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (5, 30))
    w = unifint(diff_lb, diff_ub, (3, 30))
    loci = randint(2, h-3)
    uloc = randint(0, loci-2)
    lloc = randint(loci+2, h-1)
    copts = remove(4, interval(0, 10, 1))
    bgc, frontc, barc = sample(copts, 3)
    gi = canvas(bgc, (h, w))
    gi = fill(gi, frontc, hfrontier((loci, 0)))
    smalls, bigs = sorted(sample(interval(1, w+1, 1), 2))
    overlap = randint(bigs+smalls-w if bigs+smalls>w else 1, smalls)
    jloc1 = 0
    jloc2 = bigs-overlap
    ofs = randint(0, w-jloc2-smalls)
    jloc1 += ofs
    jloc2 += ofs
    ln1 = connect((uloc, jloc1), (uloc, jloc1+bigs-1))
    ln2 = connect((lloc, jloc2), (lloc, jloc2+smalls-1))
    gi = fill(gi, barc, ln1 | ln2)
    p = backdrop({(uloc+1, jloc2), (loci-1, jloc1+bigs-1)})
    go = fill(gi, 4, p)
    rf = choice((identity, rot90, rot180, rot270, dmirror, cmirror, vmirror, hmirror))
    gi = rf(gi)
    go = rf(go)
    return {'input': gi, 'output': go}


def generate_782b5218(diff_lb, diff_ub):
    while True:
        h = unifint(diff_lb, diff_ub, (6, 30))
        w = unifint(diff_lb, diff_ub, (6, 30))
        bgc = 0
        linc, othc = sample(interval(1, 10, 1), 2)
        lino = {(0, 0)}
        bnds = asindices(canvas(-1, (2, 4)))
        for k in range(randint(1, 7)):
            lino.add(choice(totuple((bnds-lino)&mapply(neighbors, lino))))
        lino = normalize(lino)
        locii = randint(1, h-3)
        lino = shift(lino, (locii, 0))
        io = randint(0, height(lino))
        jo = randint(1, width(lino))
        ofs = (io, jo)
        gi = canvas(bgc, (h, w))
        for k in range(-4, 30):
            gi = fill(gi, linc, shift(lino, multiply(k, ofs)))
        mf = compose(choice((identity, vmirror)), choice((identity, hmirror)))
        gi = mf(gi)
        objs2 = colorfilter(objects(gi, T, F, F), 0)
        if len(colorfilter(objects(gi, T, T, T), linc)) != 1 or len(objs2) != 2:
            continue
        a, b = order(objs2, compose(first, centerofmass))
        l1 = choice(totuple(toindices(a)))
        l2 = choice(totuple(toindices(b)))
        go = fill(gi, othc, b)
        gi = fill(gi, othc, {l1, l2})
        ofc = ofcolor(gi, 0)
        ncells = randint(len(ofc)//4, len(ofc)//4*3)
        cells = sample(totuple(ofc), ncells)
        gi = fill(gi, othc, cells)
        break
    return {'input': gi, 'output': go}


def generate_7953d61e(diff_lb, diff_ub):
    d = unifint(diff_lb, diff_ub, (1, 15))
    nc = unifint(diff_lb, diff_ub, (1, 10))
    cols = sample(interval(0, 10, 1), nc)
    gi = canvas(-1, (d, d))
    obj = {(choice(cols), ij) for ij in asindices(gi)}
    gi = paint(gi, obj)
    go = vconcat(hconcat(gi, rot270(gi)), hconcat(rot180(gi), rot90(gi)))
    return {'input': gi, 'output': go}


def generate_7bb29440(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (6, 30))
    w = unifint(diff_lb, diff_ub, (6, 30))
    bgc = randint(0, 9)
    remc = remove(bgc, interval(0, 10, 1))
    nc = unifint(diff_lb, diff_ub, (2, 9))
    remc = sample(remc, nc)
    gi = canvas(bgc, (h, w))
    inds = asindices(gi)
    nobjs = unifint(diff_lb, diff_ub, (1, (h*w)//25))
    tr = 0
    succ = 0
    maxtr = 5 * nobjs
    objs = []
    cols = []
    while tr < maxtr and succ < nobjs:
        tr += 1
        oh = randint(3, h//2)
        ow = randint(3, w//2)
        cands = sfilter(inds, lambda ij: ij[0] <= h-oh and ij[1] <= w-ow)
        if len(cands) == 0:
            break
        loc = choice(totuple(cands))
        bd = backdrop({loc, add(loc, (oh-1, ow-1))})
        if bd.issubset(inds):
            succ += 1
            bgc2 = choice(remc)
            objs.append(bd)
            cols.append(bgc2)
            gi = fill(gi, bgc2, bd)
            inds = inds - (bd | outbox(bd))
    maxsizes = [len(obj)//3 for obj in objs]
    minn = unifint(diff_lb, diff_ub, (1, min(maxsizes)-1))
    loc = randint(0, len(objs)-1)
    ndots = [randint(minn+1, mxs) for mxs in maxsizes]
    ndots[loc] = minn
    for obj, col, nd in zip(objs, cols, ndots):
        dlocs = sample(totuple(obj), nd)
        copt = remove(col, remc)
        dots = {(choice(copt), ij) for ij in dlocs}
        gi = paint(gi, dots)
    go = subgrid(objs[loc], gi)
    return {'input': gi, 'output': go}


def generate_7c8af763(diff_lb, diff_ub):
    while True:
        h = unifint(diff_lb, diff_ub, (5, 30))
        w = unifint(diff_lb, diff_ub, (5, 30))
        nh = unifint(diff_lb, diff_ub, (1, h//3))
        nw = unifint(diff_lb, diff_ub, (1, w//3))
        bgc, fc = sample(interval(0, 10, 1), 2)
        remc = difference(interval(0, 10, 1), (bgc, fc))
        gi = canvas(bgc, (h, w))
        ilocs = []
        iopts = interval(0, h, 1)
        for k in range(nh):
            if len(iopts) == 0:
                break
            ch = choice(iopts)
            ilocs.append(ch)
            iopts = difference(iopts, (ch-2, ch-1, ch, ch+1, ch+2))
        jlocs = []
        jopts = interval(0, w, 1)
        for k in range(nw):
            if len(jopts) == 0:
                break
            ch = choice(jopts)
            jlocs.append(ch)
            jopts = difference(jopts, (ch-2, ch-1, ch, ch+1, ch+2))
        for i in ilocs:
            gi = fill(gi, fc, hfrontier((i, 0)))
        for j in jlocs:
            gi = fill(gi, fc, vfrontier((0, j)))
        coco1 = colorcount(gi, fc)
        nc = unifint(diff_lb, diff_ub, (1, 8))
        remc = sample(remc, nc)
        ofc = ofcolor(gi, bgc)
        flocs = (mapply(dneighbors, ofc) - ofc) & asindices(gi)
        wg = fill(gi, remc[0], flocs)
        flobjs = apply(toindices, colorfilter(objects(wg, T, F, F), remc[0]))
        for flobj in flobjs:
            xx = sample(totuple(flobj), randint(1, max(1, len(flobj)//2)))
            yy = {(choice(remc), ij) for ij in xx}
            gi = paint(gi, yy)
        coco2 = colorcount(gi, fc)
        if coco2 * 2 <= coco1:
            continue
        tmpo = colorfilter(objects(gi, T, F, F), bgc)
        def ff(oo):
            outo = sfilter(toobject(outbox(oo), gi), compose(flip, matcher(first, fc)))
            carr = apply(first, list(outo))
            vm = carr.count(mostcommon(carr))
            if len(sfilter(palette(outo), lambda c: colorcount(outo, c) == vm)) > 1:
                return oo
            mc = mostcolor(outo)
            return recolor(mc, oo)
        res = mapply(ff, tmpo)
        go = paint(gi, res)
        break
    return {'input': gi, 'output': go}


def generate_7c9b52a0(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (6, 30))
    w = unifint(diff_lb, diff_ub, (6, 30))
    oh = unifint(diff_lb, diff_ub, (2, h//3))
    ow = unifint(diff_lb, diff_ub, (2, w//3))
    bgc, bgc2 = sample(interval(0, 10, 1), 2)
    remc = difference(interval(0, 10, 1), (bgc, bgc2))
    nc = unifint(diff_lb, diff_ub, (1, 8))
    remc = sample(remc, nc)
    gi = canvas(bgc, (h, w))
    go = canvas(bgc2, (oh, ow))
    noccs = unifint(diff_lb, diff_ub, (1, (h*w)//(2*oh*ow)))
    tr = 0
    succ = 0
    maxtr = 5 * noccs
    indslarge = asindices(gi)
    indssmall = asindices(go)
    objs = []
    while tr < maxtr and succ < noccs:
        tr += 1
        cands = sfilter(indslarge, lambda ij: ij[0]<=h-oh and ij[1]<=w-ow)
        if len(cands) == 0:
            continue
        loc = choice(totuple(cands))
        obj = shift(indssmall, loc)
        if obj.issubset(indslarge):
            succ += 1
            indslarge = indslarge - (obj | outbox(obj))
            objs.append(obj)
            gi = fill(gi, bgc2, obj)
    ncells = unifint(diff_lb, diff_ub, (1, oh*ow))
    cands = asindices(go)
    ncpo = [0 for k in range(len(objs))]
    while sum(ncpo) < ncells:
        opts = [i for i in range(len(objs)) if ncpo[i] < (oh*ow)//2-1]
        if len(opts) == 0:
            break
        idx = choice(opts)
        ncpo[idx] += 1
    fobj = {(choice(remc), ij) for ij in list(cands)[:sum(ncpo)]}
    go = paint(go, fobj)
    for obj, cnt in zip(objs, ncpo):
        subs = sample(totuple(fobj), cnt)
        fobj = difference(fobj, subs)
        gi = paint(gi, shift(subs, ulcorner(obj)))
    return {'input': gi, 'output': go}


def generate_7d1f7ee8(diff_lb, diff_ub):
    while True:
        h = unifint(diff_lb, diff_ub, (6, 30))
        w = unifint(diff_lb, diff_ub, (6, 30))
        bgc = randint(0, 9)
        remc = remove(bgc, interval(0, 10, 1))
        nc = unifint(diff_lb, diff_ub, (2, 9))
        remc = sample(remc, nc)
        nrings = unifint(diff_lb, diff_ub, (2, min(h, w)//2))
        tr = 0
        succ = 0
        maxtr = 5 * nrings
        gi = canvas(bgc, (h, w))
        inds = asindices(gi)
        rings = []
        while tr < maxtr and succ < nrings:
            tr += 1
            oh = randint(randint(1, h//3*2), h//3*2)
            ow = randint(randint(1, w//3*2), w//3*2)
            loci = randint(0, h-oh)
            locj = randint(0, w-ow)
            r = box({(loci, locj), (loci+oh-1, locj+ow-1)})
            col = choice(remc)
            if r.issubset(inds) and col not in palette(toobject(outbox(r) | delta(r), gi)):
                succ += 1
                inds = inds - r
                rings.append(recolor(col, r))
                gi = fill(gi, col, r)
                if oh > 3 and ow > 3:
                    oh2 = randint(1, oh-2)
                    ow2 = randint(1, ow-2)
                    loci2 = randint(loci+1, loci+oh-oh2)
                    locj2 = randint(locj+1, locj+ow-ow2)
                    r2 = box({(loci2, locj2), (loci2+oh2-1, locj2+ow2-1)})
                    col2 = choice(remove(col, remc))
                    if r2.issubset(inds) and col2 not in palette(toobject(outbox(r2) | delta(r2), gi)):
                        rings.append(recolor(col2, r2))
                        succ += 1
                        inds = inds - r2
                        gi = fill(gi, col2, r2)
        cnt = 0
        go = identity(gi)
        for r in rings:
            rcands = [r2 for r2 in rings if toindices(r).issubset(backdrop(r2))]
            resc = argmax(rcands, fork(multiply, height, width))
            if resc != r and color(resc) != color(r):
                cnt += 1
                go = fill(go, color(resc), r)
        if cnt > 0:
            break
    return {'input': gi, 'output': go}


def generate_7e02026e(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (4, 30))
    w = unifint(diff_lb, diff_ub, (4, 30))
    copts = difference(interval(0, 10, 1), (0, 3))
    fgc = choice(copts)
    nfgc = randint((h*w)//3, (h*w)//5*4)
    noccs = unifint(diff_lb, diff_ub, (1, max(h, w)))
    gi = canvas(0, (h, w))
    inds = asindices(gi)
    locs = sample(totuple(inds), nfgc)
    gi = fill(gi, fgc, locs)
    locsx = sample(totuple(backdrop(inbox(inds))), noccs)
    gi = fill(gi, 0, set(locsx) | mapply(dneighbors, set(locsx)))
    obj = insert((1, 1), dneighbors((1, 1)))
    occs = occurrences(gi, recolor(0, obj))
    res = mapply(lbind(shift, obj), occs)
    go = fill(gi, 3, res)
    return {'input': gi, 'output': go}


def generate_7ee1c6ea(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (6, 30))
    w = unifint(diff_lb, diff_ub, (6, 30))
    oh = unifint(diff_lb, diff_ub, (4, h-2))
    ow = unifint(diff_lb, diff_ub, (4, w-2))
    ringc, c1, c2 = sample(interval(1, 10, 1), 3)
    gi = canvas(0, (h, w))
    loci = randint(0, h-oh)
    locj = randint(0, w-ow)
    loc = (loci, locj)
    ring = box({loc, add(loc, (oh-1, ow-1))})
    gi = fill(gi, ringc, ring)
    outs = asindices(gi) - backdrop(ring)
    ins = delta(ring)
    nc = unifint(diff_lb, diff_ub, (2, len(outs) + len(ins)))
    insp, outsp = sample(totuple(ins), 2)
    locs = sample(totuple(outs | ins), nc)
    obj = {(choice((c1, c2)), ij) for ij in locs}
    obj = sfilter(obj, lambda cij: cij[1] != insp and cij[1] != outsp)
    obj = combine(obj, {(c1, insp), (c2, outsp)})
    gi = paint(gi, obj)
    inobj = sfilter(obj, lambda cij: cij[1] in ins)
    obj2 = {(c1 if c == c2 else c2, ij) for c, ij in inobj}
    go = paint(gi, obj2)
    return {'input': gi, 'output': go}


def generate_817e6c09(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (3, 30))
    w = unifint(diff_lb, diff_ub, (3, 30))
    copts = remove(8, interval(0, 10, 1))
    bgc = choice(copts)
    remc = remove(bgc, copts)
    nc = unifint(diff_lb, diff_ub, (1, 8))
    remc = sample(remc, nc)
    gi = canvas(bgc, (h, w))
    nobjs = unifint(diff_lb, diff_ub, (2, w))
    succ = 0
    tr = 0
    maxtr = 5 * nobjs
    inds = asindices(gi)
    jforb = []
    objs = []
    while tr < maxtr and succ < nobjs:
        tr += 1
        oh = randint(1, h//3)
        ow = randint(1, w//3)
        obj = asindices(canvas(-1, (oh, ow)))
        loci = randint(0, h-oh)
        locj = randint(0, w-ow)
        loc = (loci, locj)
        plcd = shift(obj, loc)
        if locj not in jforb and plcd.issubset(inds):
            objs.append(plcd)
            succ += 1
            inds = inds - (plcd | mapply(dneighbors, box(plcd)))
            jforb.append(locj)
            col = choice(remc)
            gi = fill(gi, col, plcd)
    go = identity(gi)
    objso = order(objs, leftmost)
    for obj in objso[::2]:
        go = fill(go, 8, obj)
    gi = vmirror(gi)
    go = vmirror(go)
    return {'input': gi, 'output': go}


def generate_81c0276b(diff_lb, diff_ub):
    oh = unifint(diff_lb, diff_ub, (3, 5))
    ow = unifint(diff_lb, diff_ub, (3, 5))
    h = unifint(diff_lb, diff_ub, (2*oh+1, 30))
    w = unifint(diff_lb, diff_ub, (2*ow+1, 30))
    bgc, linc = sample(interval(0, 10, 1), 2)
    remc = difference(interval(0, 10, 1), (bgc, linc))
    gi = canvas(bgc, (h, w))
    for i in range(oh, h, oh+1):
        gi = fill(gi, linc, hfrontier((i, 0)))
    for j in range(ow, w, ow+1):
        gi = fill(gi, linc, vfrontier((0, j)))
    bd = shift(asindices(canvas(-1, (oh-2, ow-2))), (1, 1))
    inds = asindices(gi)
    objs = []
    for i in range(0, h, oh+1):
        for j in range(0, w, ow+1):
            obj = shift(bd, (i, j))
            if len(obj & inds) > 0:
                objs.append(obj & inds)
    nc = unifint(diff_lb, diff_ub, (2, 8))
    remc = [bgc] + list(sample(remc, nc))
    ccounter = [0 for k in range(len(remc))]
    while sum(ccounter) < len(objs):
        idxopts = [0] + [i+1 for i, c in enumerate(ccounter[1:]) if c+1 not in ccounter[1:]]
        if len(idxopts) > 1:
            idx = choice(idxopts[1:])
        else:
            idx = 0
        ccounter[idx] += 1
    for col, cnt in zip(remc, ccounter):
        objss = sample(objs, cnt)
        res = mapply(lambda o: sample(totuple(o), randint(1, len(o))), objss)
        gi = fill(gi, col, res)
        objs = difference(objs, objss)
    prd = pair(remc[1:], ccounter[1:])
    go = canvas(bgc, (len([e for e in ccounter[1:] if e != 0]), max(ccounter[1:])))
    for idx, (col, wi) in enumerate(sfilter(order(prd, last), lambda ab: ab[1] != 0)):
        go = fill(go, col, connect((idx, 0), (idx, wi-1)))
    rf = choice((identity, rot90, rot180, rot270, dmirror, cmirror, hmirror, vmirror))
    gi = rf(gi)
    return {'input': gi, 'output': go}


def generate_833dafe3(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (1, 15))
    w = unifint(diff_lb, diff_ub, (1, 15))
    nc = unifint(diff_lb, diff_ub, (1, 10))
    cols = sample(interval(0, 10, 1), nc)
    gi = canvas(-1, (h, w))
    obj = {(choice(cols), ij) for ij in asindices(gi)}
    gi = paint(gi, obj)
    go = hconcat(vmirror(gi), gi)
    go = vconcat(hmirror(go), go)
    return {'input': gi, 'output': go}


def generate_84db8fc4(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (3, 30))
    w = unifint(diff_lb, diff_ub, (3, 30))
    nc = unifint(diff_lb, diff_ub, (1, 7))
    remc = difference(interval(0, 10, 1), (0, 2, 5))
    remc = sample(remc, nc)
    nblcs = unifint(diff_lb, diff_ub, (1, (h*w)//2))
    gi = canvas(0, (h, w))
    inds = asindices(gi)
    blocs = sample(totuple(inds), nblcs)
    rem = difference(inds, blocs)
    obj = {(choice(remc), ij) for ij in rem}
    gi = paint(gi, obj)
    bobjs = colorfilter(objects(gi, T, F, F), 0)
    go = replace(gi, 0, 5)
    go = fill(go, 2, mfilter(bobjs, rbind(bordering, gi)))
    return {'input': gi, 'output': go}


def generate_84f2aca1(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (5, 30))
    w = unifint(diff_lb, diff_ub, (5, 30))
    copts = difference(interval(0, 10, 1), (5, 7))
    bgc = choice(copts)
    gi = canvas(bgc, (h, w))
    go = canvas(bgc, (h, w))
    nobjs = unifint(diff_lb, diff_ub, (1, (h*w)//12))
    remc = remove(bgc, copts)
    nc = unifint(diff_lb, diff_ub, (1, len(remc)))
    remc = sample(remc, nc)
    succ = 0
    tr = 0
    maxtr = 5 * nobjs
    inds = asindices(gi)
    while tr < maxtr and succ < nobjs:
        tr += 1
        oh, ow = choice(((3, 3), (3, 4), (4, 3)))
        loci = randint(0, h-oh)
        locj = randint(0, w-ow)
        bx = box({(loci, locj), (loci+oh-1, locj+ow-1)})
        if bx.issubset(inds):
            succ += 1
            inds = inds - backdrop(outbox(bx))
            col = choice(remc)
            gi = fill(gi, col, bx)
            go = fill(go, col, bx)
            go = fill(go, 7 if oh*ow==12 else 5, delta(bx))
    return {'input': gi, 'output': go}


def generate_8597cfd7(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (4, 30))
    w = unifint(diff_lb, diff_ub, (4, 30))
    remc = difference(interval(0, 10, 1), (2, 4))
    bgc, barc = sample(remc, 2)
    gi = canvas(bgc, (h, w))
    iloc = randint(1, h-3)
    gi = fill(gi, barc, hfrontier((iloc, 0)))
    inds = asindices(gi)
    tpart = sfilter(inds, lambda ij: ij[0] < iloc)
    bpart = sfilter(inds, lambda ij: ij[0] > iloc)
    maxnt = iloc*w
    maxnb = (h-iloc-1)*w
    nc = unifint(diff_lb, diff_ub, (4, min(maxnt, maxnb)*2-1))
    nt = len(tpart)
    nb = len(bpart)
    at, ab, bt, bb = 1, 2, 1, 3
    arr = [at, ab, bt, bb]
    while sum(arr) < nc:
        at, ab, bt, bb = arr
        atflg = at + bt < nt and at < ab - 1
        btflg = at + bt < nt and bt < bb - 1 and ab - at < bb - bt - 1
        abflg = ab + bb < nb and ab - at < bb - bt - 1
        bbflg = ab + bb < nb
        flgs = [atflg, abflg, btflg, bbflg]
        opts = [i for i, f in enumerate(flgs) if f]
        if len(opts) == 0:
            break
        idx = choice(opts)
        arr[idx] += 1
    at, ab, bt, bb = arr
    ati = sample(totuple(tpart), at)
    bti = sample(totuple(difference(tpart, ati)), bt)
    abi = sample(totuple(bpart), ab)
    bbi = sample(totuple(difference(bpart, abi)), bb)
    mostc, leastc = sample((2, 4), 2)
    gi = fill(gi, leastc, combine(ati, abi))
    gi = fill(gi, mostc, combine(bti, bbi))
    go = canvas(mostc, (2, 2))
    return {'input': gi, 'output': go}


def generate_85b81ff1(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (3, 30))
    ow = randint(2, 4)
    nw = unifint(diff_lb, diff_ub, (3, 31//(ow+1)))
    bgc = randint(0, 9)
    nc = unifint(diff_lb, diff_ub, (1, 9))
    remc = remove(bgc, interval(0, 10, 1))
    remc = sample(remc, nc)
    bnds = asindices(canvas(-1, (h, ow)))
    ndiff = unifint(diff_lb, diff_ub, (3, min(nw, h+1)))
    nholes = sorted(sample(interval(0, h, 1), ndiff))[::-1]
    nw = len(nholes)
    cols = [choice(remc) for k in range(nw)]
    holes = [{(i, randint(0, ow-1)) for i in sample(interval(0, h, 1), nh)} for nh in nholes]
    w = nw * (ow+1) - 1
    gi = canvas(bgc, (h, w))
    go = canvas(bgc, (h, w))
    for k in range(nw):
        col = cols[k]
        ofs = (0, k*(ow+1))
        go = fill(go, col, shift(bnds, ofs) - shift(holes[k], ofs))
    cols, holes = zip(*sample(list(zip(cols, holes)), nw))
    for k in range(nw):
        col = cols[k]
        ofs = (0, k*(ow+1))
        gi = fill(gi, col, shift(bnds, ofs) - shift(holes[k], ofs))
    return {'input': gi, 'output': go}


def generate_85fa5666(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (6, 30))
    w = unifint(diff_lb, diff_ub, (6, 30))
    copts = remove(2, interval(0, 10, 1))
    bgc = choice(copts)
    gi = canvas(bgc, (h, w))
    go = canvas(bgc, (h, w))
    remc = difference(interval(0, 10, 1), (bgc, 2))
    nc = unifint(diff_lb, diff_ub, (1, len(remc)))
    remc = sample(remc, nc)
    nobjs = unifint(diff_lb, diff_ub, (1, (h*w)//8))
    tr = 0
    succ = 0
    maxtr = 5 * nobjs
    inds = asindices(gi)
    finds = asindices(gi)
    while tr < maxtr and succ < nobjs:
        tr += 1
        oh = randint(2, h//3)
        ow = randint(2, w//3)
        loci = randint(0, h-oh)
        locj = randint(0, w-ow)
        loc = (loci, locj)
        bd = backdrop({loc, add(loc, (oh-1, ow-1))})
        crns = corners(outbox(bd))
        fobj = bd | crns
        c1, c2, c3, c4 = [choice(remc) for k in range(4)]
        co1 = add(loc, (-1, -1))
        co2 = add(loc, (-1, ow))
        co3 = add(loc, (oh, ow))
        co4 = add(loc, (oh, -1))
        ln1 = shoot(co1, (-1, -1))
        ln2 = shoot(co2, (-1, 1))
        ln3 = shoot(co3, (1, 1))
        ln4 = shoot(co4, (1, -1))
        lns = (ln1 | ln2 | ln3 | ln4) & finds
        if (backdrop(fobj) | lns).issubset(inds):
            succ += 1
            inds = inds - (backdrop(fobj) | lns)
            gi = fill(gi, 2, bd)
            go = fill(go, 2, bd)
            gi = fill(gi, c1, {co1})
            gi = fill(gi, c2, {co2})
            gi = fill(gi, c3, {co3})
            gi = fill(gi, c4, {co4})
            go = fill(go, c1, ln2)
            go = fill(go, c2, ln3)
            go = fill(go, c3, ln4)
            go = fill(go, c4, ln1)
    return {'input': gi, 'output': go}


def generate_8719f442(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (2, 4))
    w = unifint(diff_lb, diff_ub, (2, 4))
    nlocs = unifint(diff_lb, diff_ub, (1, h*w-1))
    gi = canvas(0, (h, w))
    locs = sample(totuple(asindices(gi)), nlocs)
    nc = unifint(diff_lb, diff_ub, (1, 9))
    remc = interval(1, 10, 1)
    remc = sample(remc, nc)
    obj = {(choice(remc), ij) for ij in locs}
    gi = paint(gi, obj)
    go = canvas(0, (h*(h+2), w*(w+2)))
    gob = shift(asobject(vupscale(hupscale(gi, w), h)), (h, w))
    go = paint(go, gob)
    bx = box(asindices(gi))
    pout = outbox(bx) - corners(outbox(bx))
    flocs = shift(pout & mapply(dneighbors, set(locs)), (1, 1))
    for ij in flocs:
        go = paint(go, shift(obj, multiply(ij, (h, w))))
    return {'input': gi, 'output': go}


def generate_88207623(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (7, 30))
    w = unifint(diff_lb, diff_ub, (7, 30))
    bgc = randint(0, 9)
    remc = remove(bgc, interval(0, 10, 1))
    nc = unifint(diff_lb, diff_ub, (3, 9))
    remc = sample(remc, nc)
    gi = canvas(bgc, (h, w))
    go = canvas(bgc, (h, w))
    nobjs = unifint(diff_lb, diff_ub, (1, (h*w)//30))
    tr = 0
    succ = 0
    maxtr = 5 * nobjs
    inds = asindices(gi)
    while tr < maxtr and succ < nobjs:
        tr += 1
        mf = choice((identity, dmirror))
        gi = mf(gi)
        h, w = shape(gi)
        go = mf(go)
        if mf == dmirror:
            inds = {(j, i) for i, j in inds}
        oh = randint(3, h//2)
        ow = randint(2, (w-3)//2)
        bnds = asindices(canvas(-1, (oh, ow)))
        obj1 = {(randint(0, oh-1), ow-1)}
        nc = unifint(diff_lb, diff_ub, (oh+1, oh*ow-1))
        for k in range(nc-1):
            obj1.add(choice(totuple((bnds-obj1)&mapply(neighbors, obj1))))
        obj2 = shift(vmirror(obj1), (0, width(obj1)+1))
        bar = connect((0, ow), (oh-1, ow))
        loci = randint(0, h-oh)
        locj = randint(0, w-ow-ow-1)
        loc = (loci, locj)
        obj1 = shift(obj1, loc)
        bar = shift(bar, loc)
        obj2 = shift(obj2, loc)
        c1, barc, c2 = sample(remc, 3)
        fobj = obj1 | obj2 | bar
        chhalf, othhalf = sample((obj1, obj2), 2)
        brr = mapply(neighbors, bar | chhalf)
        pt = choice(totuple(othhalf - mapply(neighbors, bar)))
        if fobj.issubset(inds) and brr.issubset(inds) and neighbors(pt).issubset(inds):
            succ += 1
            inds = inds - (fobj | brr | neighbors(pt))
            gi = fill(gi, c1, chhalf)
            gi = fill(gi, barc, bar)
            gi = fill(gi, c2, {pt})
            go = fill(go, c1, chhalf)
            go = fill(go, barc, bar)
            go = fill(go, c2, othhalf)
        gi = mf(gi)
        go = mf(go)
        if mf == dmirror:
            inds = {(j, i) for i, j in inds}
    return {'input': gi, 'output': go}


def generate_8a371977(diff_lb, diff_ub):
    while True:
        h = unifint(diff_lb, diff_ub, (7, 30))
        w = unifint(diff_lb, diff_ub, (7, 30))
        cols = difference(interval(0, 10, 1), (2, 3))
        bgc = choice(cols)
        gi = canvas(-1, (h, w))
        remc = remove(bgc, cols)
        nc = unifint(diff_lb, diff_ub, (1, len(remc)))
        remc = sample(remc, nc)
        nhf = randint(4, h-3)
        nwf = randint(4, w-3)
        for i in sample(interval(0, h, 1), nhf):
            gi = fill(gi, bgc, hfrontier((i, 0)))
        for j in sample(interval(0, w, 1), nwf):
            gi = fill(gi, bgc, vfrontier((0, j)))
        objs = colorfilter(objects(gi, T, F, F), -1)
        ob = outbox(ofcolor(gi, -1))
        for o in objs:
            c = choice(remc)
            gi = fill(gi, c, o)
        go = fill(gi, 3, merge(objs))
        go = fill(go, 2, mfilter(objs, lbind(adjacent, ob)))
        if 3 in palette(go):
            break
    return {'input': gi, 'output': go}


def generate_8b28cd80(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (2, 5))
    w = unifint(diff_lb, diff_ub, (2, 5))
    bgc, fgc = sample(interval(0, 10, 1), 2)
    loci = randint(0, h-1)
    locj = randint(0, w-1)
    loc = (loci, locj)
    gi = canvas(bgc, (h, w))
    gi = fill(gi, fgc, {loc})
    go = canvas(bgc, (h*h, w*w))
    loc2 = add(loc, multiply(loc, (h, w)))
    go = fill(go, fgc, {loc2})
    sp = loc2
    ll1 = 2
    ll2 = 2
    mpr = {UP: RIGHT, RIGHT: DOWN, DOWN: LEFT, LEFT: UP}
    direc = UP
    for k in range(60):
        ll = ll1 if direc in (UP, DOWN) else ll2
        ep = add(sp, multiply(ll, direc))
        ln = connect(sp, ep)
        go = fill(go, fgc, ln)
        if direc in (UP, DOWN):
            ll1 += 2
        else:
            ll2 += 2
        direc = mpr[direc]
        sp = ep
    return {'input': gi, 'output': go}


def generate_8ba14f53(diff_lb, diff_ub):
    nst1 = unifint(diff_lb, diff_ub, (1, 5))
    nst2 = unifint(diff_lb, diff_ub, (1, 2))
    obj1 = {(0, 0)}
    for k in range(nst1-1):
        obj1.add(choice(totuple(mapply(dneighbors, obj1) - obj1)))
    obj1 = mapply(neighbors, obj1) - obj1
    obj1 = normalize(obj1)
    obj2 = {(0, 0)}
    for k in range(nst2-1):
        obj2.add(choice(totuple(mapply(dneighbors, obj2) - obj2)))
    obj2 = mapply(neighbors, obj2) - obj2
    obj2 = normalize(obj2)
    bgc, c1, c2 = sample(interval(0, 10, 1), 3)
    (lobj, lc), (robj, rc) = sample(((obj1, nst1), (obj2, nst2)), 2)
    hl, wl = shape(lobj)
    hr, wr = shape(robj)
    h = unifint(diff_lb, diff_ub, (max(4, hl, hr), 30))
    w = unifint(diff_lb, diff_ub, (wl + wr+1, 30))
    gi = canvas(bgc, (h, w))
    go = canvas(bgc, (3, 3))
    lociL = randint(0, h-hl)
    locjL = randint(0, w-wr-wl)
    lociR = randint(0, h-hr)
    locjR = randint(locjL+wl, w-wr)
    locL = (lociL, locjL)
    locR = (lociR, locjR)
    lobj = shift(lobj, locL)
    robj = shift(robj, locR)
    gi = fill(gi, c1, lobj)
    gi = fill(gi, c2, robj)
    lobj2 = frozenset([(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)][:lc])
    robj2 = frozenset([(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)][:rc])
    robj2 = shift(robj2, (height(lobj2), 0))
    go = fill(go, c1, lobj2)
    go = fill(go, c2, robj2)
    return {'input': gi, 'output': go}


def generate_8cb8642d(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (7, 30))
    w = unifint(diff_lb, diff_ub, (7, 30))
    bgc = randint(0, 9)
    remc = remove(bgc, interval(0, 10, 1))
    nc = unifint(diff_lb, diff_ub, (2, len(remc)))
    remc = sample(remc, nc)
    gi = canvas(bgc, (h, w))
    go = canvas(bgc, (h, w))
    nobjs = unifint(diff_lb, diff_ub, (1, (h*w)//30))
    tr = 0
    succ = 0
    maxtr = 5 * nobjs
    inds = asindices(gi) - box(asindices(gi))
    while tr < maxtr and succ < nobjs:
        tr += 1
        oh = randint(5, max(5, h-4))
        ow = randint(5, max(5, w-4))
        loci = randint(1, h-oh-1)
        locj = randint(1, w-ow-1)
        loc = (loci, locj)
        bd = backdrop({loc, add(loc, (oh-1, ow-1))})
        if bd.issubset(inds):
            succ += 1
            inds = inds - backdrop(outbox(bd))
            c1, c2 = sample(remc, 2)
            gi = fill(gi, c1, bd)
            go = fill(go, c1, box(bd))
            gi = fill(gi, c2, {choice(totuple(bd - box(bd)))})
            ln1 = shoot(add(ulcorner(bd), (1, 1)), (1, 1))
            ln2 = shoot(add(lrcorner(bd), (-1, -1)), (-1, -1))
            ln3 = shoot(add(urcorner(bd), (1, -1)), (1, -1))
            ln4 = shoot(add(llcorner(bd), (-1, 1)), (-1, 1))
            ln1 = sfilter(ln1, lambda ij: ij[0] <= loci + oh//2 and ij[1] <= locj + ow//2)
            ln2 = sfilter(ln2, lambda ij: ij[0] >= loci + oh//2 and ij[1] >= locj + ow//2)
            ln3 = sfilter(ln3, lambda ij: ij[0] <= loci + oh//2 and ij[1] >= locj + ow//2)
            ln4 = sfilter(ln4, lambda ij: ij[0] >= loci + oh//2 and ij[1] <= locj + ow//2)
            bx = box(bd)
            while min(shape(bx)) > 2:
                bx = inbox(bx)
            go = fill(go, c2, ln1 | ln2 | ln3 | ln4 | bx)
    return {'input': gi, 'output': go}


def generate_8dae5dfc(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (5, 30))
    w = unifint(diff_lb, diff_ub, (5, 30))
    bgc = randint(0, 9)
    remc = remove(bgc, interval(0, 10, 1))
    nc = unifint(diff_lb, diff_ub, (2, len(remc)))
    remc = sample(remc, nc)
    gi = canvas(bgc, (h, w))
    go = canvas(bgc, (h, w))
    nobjs = unifint(diff_lb, diff_ub, (1, (h*w)//25))
    inds = asindices(gi)
    tr = 0
    maxtr = 5 * nobjs
    succ = 0
    finds = asindices(gi)
    while tr < maxtr and succ < nobjs:
        tr += 1
        oh = randint(3, h-2)
        ow = randint(3, w-2)
        loci = randint(0, h-oh)
        locj = randint(0, w-ow)
        loc = (loci, locj)
        bx = box({loc, add(loc, (oh-1, ow-1))})
        bd = backdrop(outbox(bx)) & finds
        if bd.issubset(inds):
            succ += 1
            inds = inds - bd
            rings = [bx]
            while min(shape(bx)) > 2:
                bx = inbox(bx)
                rings.append(bx)
                
            nrings = unifint(diff_lb, diff_ub, (2, len(rings)))
            while len(rings) > nrings:
                idx = randint(0, len(rings)-2)
                rings = rings[:idx] + [rings[idx] | rings[idx+1]] + rings[idx+2:]
            cols = [choice(remc)]
            while len(cols) < len(rings):
                cols.append(choice(remove(cols[-1], remc)))
            for c, r in zip(cols, rings):
                gi = fill(gi, c, r)
            for c, r in zip(cols[::-1], rings):
                go = fill(go, c, r)
    return {'input': gi, 'output': go}


def generate_8e2edd66(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (2, 5))
    w = unifint(diff_lb, diff_ub, (2, 5))
    bgc = 0
    fgc = randint(1, 9)
    gi = canvas(bgc, (h, w))
    go = canvas(bgc, (h*h, w*w))
    nl = randint(1, h*w-1)
    inds = asindices(gi)
    locs = set(sample(totuple(inds), nl))
    gi = fill(gi, fgc, locs)
    locsinv = inds - locs
    for ij in locsinv:
        ofs = multiply(ij, (h, w))
        go = fill(go, fgc, shift(locsinv, ofs))
    return {'input': gi, 'output': go}


def generate_8ee62060(diff_lb, diff_ub):
    oh = unifint(diff_lb, diff_ub, (2, 5))
    ow = unifint(diff_lb, diff_ub, (2, 5))
    num = unifint(diff_lb, diff_ub, (3, 30//max(oh, ow)))
    h = oh * num
    w = ow * num
    bnds = asindices(canvas(-1, (oh, ow)))
    bgc = randint(0, 9)
    remc = remove(bgc, interval(0, 10, 1))
    nc = unifint(diff_lb, diff_ub, (1, 9))
    remc = sample(remc, nc)
    gi = canvas(bgc, (h, w))
    go = canvas(bgc, (h, w))
    nc = unifint(diff_lb, diff_ub, (oh+ow-1, oh*ow))
    obj = {choice(totuple(bnds))}
    for k in range(nc-1):
        obj.add(choice(totuple((bnds-obj)&mapply(dneighbors, obj))))
    while shape(obj) != (oh, ow):
        obj.add(choice(totuple((bnds-obj)&mapply(dneighbors, obj))))
    obj = {(choice(remc), ij) for ij in obj}
    obj2 = shift(obj, (h-oh, 0))
    for k in range(num):
        gi = paint(gi, shift(obj, multiply(k, (oh, ow))))
        go = paint(go, shift(obj2, multiply(k, (-oh, ow))))
    go, gi = sample((gi, go), 2)
    return {'input': gi, 'output': go}


def generate_90347967(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (3, 30))
    w = unifint(diff_lb, diff_ub, (3, 30))
    copts = remove(5, interval(0, 10, 1))
    bgc = choice(copts)
    remc = remove(bgc, copts)
    nc = unifint(diff_lb, diff_ub, (1, len(remc)))
    remc = sample(remc, nc)
    gi = canvas(bgc, (h, w))
    go = canvas(bgc, (h, w))
    ncells = unifint(diff_lb, diff_ub, (1, (h*w)//2-1))
    cp = (randint(1, h-2), randint(1, w-2))
    obj = {cp}
    inds = asindices(gi)
    for k in range(ncells-1):
        obj.add(choice(totuple((inds-obj)&mapply(neighbors, obj))))
    robj = remove(cp, obj)
    obj = insert((5, cp), {(choice(remc), ij) for ij in robj})
    gi = paint(gi, obj)
    objx = sfilter(asobject(rot180(gi)), compose(flip, matcher(first, bgc)))
    objx = shift(objx, invert(last(extract(objx, matcher(first, 5)))))
    objx = shift(objx, cp)
    go = paint(go, objx)
    return {'input': gi, 'output': go}


def generate_9110e3c5(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (3, 30))
    w = unifint(diff_lb, diff_ub, (3, 30))
    bgc = 0
    gi = canvas(bgc, (h, w))
    mc = choice((1, 2, 3))
    o1 = {(1, 0), (1, 1), (2, 1), (0, 2)}
    o2 = {(1, 0), (1, 1), (1, 2)}
    o3 = {(0, 1), (0, 2), (1, 1), (2, 1)}
    o = (o1, o2, o3)[mc-1]
    go = fill(canvas(0, (3, 3)), 8, o)
    nc = unifint(diff_lb, diff_ub, (1, 9))
    remc = difference(interval(0, 10, 1), (0, mc))
    carr = [mc] + sample(remc, nc-1)
    ccounts = [1] + [0 for k in range(nc-1)]
    ncels = unifint(diff_lb, diff_ub, (1, h*w))
    while sum(ccounts) < ncels:
        cands = [0] + [i+1 for i, cc in enumerate(ccounts[1:]) if cc < ccounts[0] - 1]
        idx = choice(cands)
        ccounts[idx] += 1
    inds = asindices(gi)
    for col, cnt in zip(carr, ccounts):
        locs = sample(totuple(inds), cnt)
        gi = fill(gi, col, locs)
        inds = inds - set(locs)
    return {'input': gi, 'output': go}


def generate_917bccba(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (5, 30))
    w = unifint(diff_lb, diff_ub, (5, 30))
    oh = unifint(diff_lb, diff_ub, (3, h-2))
    ow = unifint(diff_lb, diff_ub, (3, w-2))
    loci = randint(0, h-oh)
    locj = randint(0, w-ow)
    loc = (loci, locj)
    ring = box({loc, add(loc, (oh-1, ow-1))})
    bgc, ringc, crossc = sample(interval(0, 10, 1), 3)
    ccp = choice(totuple(delta(ring)))
    crs = hfrontier(ccp) | vfrontier(ccp)
    urc = urcorner(ring)
    crs2 = hfrontier(urc) | vfrontier(urc)
    gi = canvas(bgc, (h, w))
    gi = fill(gi, crossc, crs)
    gi = fill(gi, ringc, ring)
    go = canvas(bgc, (h, w))
    go = fill(go, crossc, crs2)
    go = fill(go, ringc, ring)
    return {'input': gi, 'output': go}


def generate_92e50de0(diff_lb, diff_ub):
    oh = unifint(diff_lb, diff_ub, (2, 5))
    ow = unifint(diff_lb, diff_ub, (2, 5))
    nh = unifint(diff_lb, diff_ub, (4, 30//(oh+1)))
    nw = unifint(diff_lb, diff_ub, (4, 30//(ow+1)))
    h = unifint(diff_lb, diff_ub, ((oh+1)*nh, 30))
    w = unifint(diff_lb, diff_ub, ((ow+1)*nw, 30))
    bgc, fgc = sample(interval(0, 10, 1), 2)
    remc = difference(interval(0, 10, 1), (bgc, fgc))
    nc = unifint(diff_lb, diff_ub, (1, len(remc)))
    remc = sample(remc, nc)
    gi = canvas(bgc, (h, w))
    for i in range(oh, h, oh+1):
        gi = fill(gi, fgc, hfrontier((i, 0)))
    for j in range(ow, w, ow+1):
        gi = fill(gi, fgc, vfrontier((0, j)))
    iloc = choice(interval(0, h-oh-1, oh+1))
    jloc = choice(interval(0, w-ow-1, ow+1))
    bnds = asindices(canvas(-1, (oh, ow)))
    nc = unifint(diff_lb, diff_ub, (1, oh*ow-1))
    obj = {(choice(totuple(bnds)))}
    for k in range(nc-1):
        obj.add(choice(totuple((bnds-obj)&mapply(neighbors, obj))))
    obj = {(choice(remc), ij) for ij in obj}
    loc = (iloc, jloc)
    obj = shift(obj, loc)
    gi = paint(gi, obj)
    go = identity(gi)
    for i in range(0, h, oh+oh+2):
        for j in range(0, w, ow+ow+2):
            for s1 in [+1, -1]:
                for s2 in [+1, -1]:
                    go = paint(go, shift(obj, (s1*i, s2*j)))
    rf = choice((identity, rot90, rot180, rot270))
    gi = rf(gi)
    go = rf(go)
    return {'input': gi, 'output': go}


def generate_93b4f4b3(diff_lb, diff_ub):
    while True:
        h = unifint(diff_lb, diff_ub, (3, 30))
        w = unifint(diff_lb, diff_ub, (3, 15))
        bgc1, bgc2 = sample(interval(0, 10, 1), 2)
        remc = difference(interval(0, 10, 1), (bgc1, bgc2))
        nc = unifint(diff_lb, diff_ub, (1, len(remc)))
        remc = sample(remc, nc)
        lh = canvas(bgc2, (h, w))
        go = canvas(bgc2, (h, w))
        rh = canvas(bgc1, (h, w))
        inds1 = asindices(lh) - box(asindices(lh))
        inds2 = asindices(rh) - box(asindices(rh))
        nobjs = unifint(diff_lb, diff_ub, (1, (h*w)//9))
        tr = 0
        succ = 0
        maxtr = 10 * nobjs
        seen = []
        while tr < maxtr and succ < nobjs:
            tr += 1
            oh = randint(1, h//3)
            ow = randint(1, w-2)
            bnds = asindices(canvas(-1, (oh, ow)))
            nc = randint(1, oh*ow)
            obj = {choice(totuple(bnds))}
            for k in range(nc-1):
                obj.add(choice(totuple((bnds-obj)&mapply(dneighbors, obj))))
            objn = normalize(obj)
            oh, ow = shape(objn)
            loci1 = randint(1, h-oh-1)
            locj1 = randint(1, w-ow-1)
            loc1 = (loci1, locj1)
            obj1 = shift(objn, loc1)
            loci2 = randint(0, h-oh)
            locj2 = randint(0, w-ow)
            loc2 = (loci2, locj2)
            obj2 = shift(objn, loc2)
            if obj1.issubset(inds1) and obj2.issubset(inds2) and (objn not in seen):
                succ += 1
                inds1 = inds1 - (obj1 | mapply(neighbors, obj1))
                inds2 = inds2 - (obj2 | mapply(neighbors, obj2))
                seen.append(objn)
                objc = {(choice(remc), ij) for ij in objn}
                lh = fill(lh, bgc1, obj1)
                rh = paint(rh, shift(objc, loc2))
                go = paint(go, shift(objc, loc1))
        if len(seen) > 0:
            break
    gi = hconcat(lh, rh)
    mf = choice((identity, rot90, rot180, rot270))
    gi = mf(gi)
    go = mf(go)
    return {'input': gi, 'output': go}


def generate_94414823(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (6, 30))
    w = unifint(diff_lb, diff_ub, (6, 30))
    nobjs = unifint(diff_lb, diff_ub, (1, (h*w)//30))
    bgc = randint(0, 9)
    remc = remove(bgc, interval(0, 10, 1))
    nc = unifint(diff_lb, diff_ub, (3, len(remc)))
    remc = sample(remc, nc)
    tr = 0
    maxtr = 5 * nobjs
    succ = 0
    gi = canvas(bgc, (h, w))
    go = canvas(bgc, (h, w))
    inds = asindices(gi)
    while tr < maxtr and succ < nobjs:
        tr += 1
        ringc, c1, c2 = sample(remc, 3)
        oh = unifint(diff_lb, diff_ub, (2, (h-2)//2)) * 2
        ow = unifint(diff_lb, diff_ub, (2, (w-2)//2)) * 2
        loci = randint(1, h-oh-1)
        locj = randint(1, w-ow-1)
        loc = (loci, locj)
        ring = box({loc, add(loc, (oh-1, ow-1))})
        ob = outbox(ring)
        co1 = choice((ulcorner(ob), lrcorner(ob)))
        co2 = choice((llcorner(ob), urcorner(ob)))
        fobj = insert(co1, insert(co2, ring))
        if fobj.issubset(inds) and backdrop(ring).issubset(inds):
            succ += 1
            inds = inds - (fobj | mapply(neighbors, fobj) | backdrop(ring))
            gi = fill(gi, ringc, ring)
            gi = fill(gi, c1, {co1})
            gi = fill(gi, c2, {co2})
            go = fill(go, ringc, ring)
            go = fill(go, c1, {co1})
            go = fill(go, c2, {co2})
            dlt = delta(ring)
            cpi, cpj = center(ring)
            diag1 = sfilter(dlt, lambda ij: ij[0] < cpi and ij[1] < cpj)
            diag2 = sfilter(dlt, lambda ij: ij[0] >= cpi and ij[1] >= cpj)
            go = fill(go, c2, dlt)
            go = fill(go, c1, diag1 | diag2)
    return {'input': gi, 'output': go}


def generate_963f59bc(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (6, 30))
    w = unifint(diff_lb, diff_ub, (6, 30))
    oh = unifint(diff_lb, diff_ub, (2, h//3))
    ow = unifint(diff_lb, diff_ub, (2, w//3))
    bnds = asindices(canvas(-1, (oh, ow)))
    nc = unifint(diff_lb, diff_ub, (oh+ow-1, oh*ow-min(oh, ow)+1))
    obj = {choice(totuple(bnds))}
    for k in range(nc-1):
        obj.add(choice(totuple((bnds-obj)&mapply(neighbors, obj))))
    while min(shape(obj)) == 1:
        obj.add(choice(totuple((bnds-obj)&mapply(neighbors, obj))))
    obj = normalize(obj)
    oh, ow = shape(obj)
    bgc, objc, c1, c2 = sample(interval(0, 10, 1), 4)
    gi = canvas(bgc, (h, w))
    go = canvas(bgc, (h, w))
    gi = fill(gi, objc, obj)
    go = fill(go, objc, obj)
    nlocs = randint(1, 2)
    jloc = randint(ow+1, w-ow)
    jloci = randint(0, oh-1)
    gi = fill(gi, c1, sfilter(shift(vmirror(obj), (0, jloc)), lambda ij: ij[0] == jloci))
    go = fill(go, c1, shift(vmirror(obj), (0, jloc)))
    if nlocs == 2:
        iloc = randint(oh+1, h-oh)
        ilocj = randint(0, ow-1)
        gi = fill(gi, c2, sfilter(shift(hmirror(obj), (iloc, 0)), lambda ij: ij[1] == ilocj))
        go = fill(go, c2, shift(hmirror(obj), (iloc, 0)))
    gio = merge(fgpartition(gi))
    goo = merge(fgpartition(go))
    gi = canvas(bgc, (h, w))
    go = canvas(bgc, (h, w))
    fullh, fullw = shape(gio)
    loci = randint(0, h-fullh)
    locj = randint(0, w-fullw)
    loc = (loci, locj)
    gio = shift(gio, loc)
    goo = shift(goo, loc)
    gi = paint(gi, gio)
    go = paint(go, goo)
    mf = choice((identity, rot90, rot180, rot270, dmirror, cmirror, vmirror, hmirror))
    gi = mf(gi)
    go = mf(go)
    return {'input': gi, 'output': go}


def generate_96a8c0cd(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (6, 30))
    w = unifint(diff_lb, diff_ub, (6, 30))
    copts = difference(interval(0, 10, 1), (1, 3))
    bgc, linc = sample(copts, 2)
    gi = canvas(bgc, (h, w))
    locjb = randint(1, w-2)
    gi = fill(gi, linc, {(0, locjb)})
    inds = shift(asindices(canvas(-1, (h-2, w))), (2, 0))
    nobjs = unifint(diff_lb, diff_ub, (1, (h*w)//4))
    tr = 0
    maxtr = 5 * nobjs
    succ = 0
    while len(inds) > (h*w)//2 and tr < maxtr and succ < nobjs:
        tr += 1
        oh = randint(1, min(h-2, 3))
        ow = randint(2, min(w//2, 6))
        loci = randint(2, h-oh)
        locj = randint(0, w-ow)
        loc = (loci, locj)
        obj = backdrop({loc, add(loc, (oh-1, ow-1))})
        if obj.issubset(inds):
            succ += 1
            inds = inds - backdrop(outbox(obj))
            col = choice((1, 3))
            gi = fill(gi, col, obj)
    sp = (0, locjb)
    go = identity(gi)
    while True:
        if index(gi, add(sp, (1, 0))) == bgc:
            go = fill(go, linc, {add(sp, (1, 0))})
            sp = add(sp, (1, 0))
        elif index(gi, add(sp, (1, 0))) == 1:
            go = fill(go, linc, {add(sp, (0, 1))})
            sp = add(sp, (0, 1))
        elif index(gi, add(sp, (1, 0))) == 3:
            go = fill(go, linc, {add(sp, ((0, -1)))})
            sp = add(sp, (0, -1))
        else:
            break
    return {'input': gi, 'output': go}


def generate_97239e3d(diff_lb, diff_ub):
    nh = unifint(diff_lb, diff_ub, (2, 5))
    nw = unifint(diff_lb, diff_ub, (2, 5))
    oh = unifint(diff_lb, diff_ub, (2, 29//(nh+1)))
    ow = unifint(diff_lb, diff_ub, (2, 29//(nw+1)))
    h = nh*oh+nh+1
    w = nw*ow+nw+1
    bgc, objc = sample(interval(0, 10, 1), 2)
    remc = difference(interval(0, 10, 1), (bgc, objc))
    numco = unifint(diff_lb, diff_ub, (1, 8))
    remc = sample(remc, numco)
    gi = canvas(bgc, (h, w))
    bnds = asindices(canvas(-1, (oh, ow)))
    inds = asindices(gi)
    objs = []
    for i in range(1, h, oh+1):
        for j in range(1, w, ow+1):
            obj = {choice(totuple(bnds))}
            nc = randint(oh+ow-1, oh*ow-1)
            for k in range(nc-1):
                obj.add(choice(totuple((bnds-obj)&mapply(dneighbors, obj))))
            while shape(obj) != (oh, ow):
                obj.add(choice(totuple((bnds-obj)&mapply(dneighbors, obj))))
            obj = shift(obj, (i, j))
            objs.append(obj)
            gi = fill(gi, objc, obj)
            inds = inds - backdrop(obj)
    ff = mapply(toindices, frontiers(fill(gi, -1, inds)))
    insinds = ofcolor(gi, bgc) - ff
    tr = 0
    maxtr = 5 * numco
    succ = 0
    go = identity(gi)
    while tr < maxtr and succ < numco:
        tr += 1
        if len(ff) < 2 or len(remc) == 0:
            break
        c1, c2 = sample(totuple(ff), 2)
        if min(shape({c1, c2})) == 1:
            continue
        bdd = backdrop({c1, c2})
        bx = outbox(mfilter(objs, lambda o: len(backdrop(o) & bdd) > 0))
        if bx.issubset(inds):
            succ += 1
            inds = inds - backdrop(bx)
            ff = ff - backdrop(bx)
            col = choice(remc)
            remc = remove(col, remc)
            bd = backdrop(bx)
            indxx = insinds & bd
            obj = bd - insinds 
            gi = fill(gi, col, {c1, c2})
            nx = unifint(diff_lb, diff_ub, (0, len(indxx)))
            nx = min(max(0, len(indxx) - nx), len(indxx))
            indxx2 = {e for e in obj}
            for k in range(nx):
                indxx2.add(choice(totuple((bd - indxx2) & mapply(dneighbors, indxx2))))
            gi = fill(gi, col, indxx2 - obj)
            go = fill(go, col, bx | indxx)
    return {'input': gi, 'output': go}


def generate_9772c176(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (8, 30))
    w = unifint(diff_lb, diff_ub, (8, 30))
    nobjs = unifint(diff_lb, diff_ub, (1, (h*w)//25))
    copts = remove(4, interval(0, 10, 1))
    bgc = choice(copts)
    remc = remove(bgc, copts)
    nc = unifint(diff_lb, diff_ub, (1, len(remc)))
    remc = sample(remc, nc)
    gi = canvas(bgc, (h, w))
    go = canvas(bgc, (h, w))
    inds = asindices(gi)
    tr = 0
    maxtr = 5 * nobjs
    succ = 0
    finds = asindices(gi)
    while tr < maxtr and succ < nobjs:
        tr += 1
        od = unifint(diff_lb, diff_ub, (3, min(h, w)//3+1))
        xx = od//2+1
        loci = randint(xx, h-xx)
        locj = randint(xx, w-xx)
        loc = (loci, locj)
        obj = {loc}
        for k in range(od):
            obj = obj | mapply(dneighbors, obj)
        d1 = randint(od//2+1, od-1)
        d2 = randint(od//2+1, od-1)
        d3 = randint(od//2+1, od-1)
        d4 = randint(od//2+1, od-1)
        obj2 = sfilter(obj, lambda ij: loci+d2 >= ij[0] >= loci-d1 and locj+d4 >= ij[1] >= locj-d3)
        obj = obj & finds
        if obj.issubset(inds):
            succ += 1
            inds = inds - (obj | mapply(neighbors, obj))
            col = choice(remc)
            gi = fill(gi, col, obj2)
            go = fill(go, 4, obj)
            go = fill(go, col, obj2)
    return {'input': gi, 'output': go}


def generate_992798f6(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (6, 30))
    w = unifint(diff_lb, diff_ub, (6, 30))
    copts = difference(interval(0, 10, 1), (1, 2, 3))
    bgc = choice(copts)
    gi = canvas(bgc, (h, w))
    loci1 = randint(0, h//2)
    locj1 = randint(0, w//2)
    loci2 = unifint(diff_lb, diff_ub, (loci1+2, h-1))
    locj2 = unifint(diff_lb, diff_ub, (locj1+2, w-1))
    loc1 = (loci1, locj1)
    loc2 = (loci2, locj2)
    loc1p = loc1
    while min(subtract(loc2, loc1p)) > 1:
        loc1p = increment(loc1p)
    ln1 = connect(increment(loc1), loc1p)
    ln2 = connect(loc1p, decrement(loc2))
    gi = fill(gi, 1, {loc1})
    gi = fill(gi, 2, {loc2})
    go = fill(gi, 3, ln1 | ln2)
    mf = choice((identity, rot90, rot180, rot270, dmirror, cmirror, hmirror, vmirror))
    gi = mf(gi)
    go = mf(go)
    return {'input': gi, 'output': go}


def generate_99306f82(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (5, 30))
    w = unifint(diff_lb, diff_ub, (5, 30))
    copts = interval(0, 10, 1)
    bgc, ringc = sample(copts, 2)
    gi = canvas(bgc, (h, w))
    remc = difference(copts, (bgc, ringc))
    nc = unifint(diff_lb, diff_ub, (1, 8))
    remc = sample(remc, nc)
    oh = unifint(diff_lb, diff_ub, (1, (h-2)//2))
    ow = unifint(diff_lb, diff_ub, (1, (w-2)//2))
    n = min(oh, ow) - min(oh, ow) // 2
    ncc = unifint(diff_lb, diff_ub, (1, n))
    cols = [choice(remc) for k in range(ncc)]
    fullh = oh + oh + 2
    fullw = ow + ow + 2
    loci = randint(0, h-fullh)
    locj = randint(0, w-fullw)
    loc = (loci, locj)
    inds = asindices(gi)
    if choice((True, False)):
        locx = choice(totuple(shoot(loc, (-1, -1)) & inds))
        for i, col in enumerate(cols):
            gi = fill(gi, col, {add(locx, (i, i))})
    else:
        if choice((True, False)):
            locx = (randint(0, loci), randint(locj+n, locj+n+ow+1))
            for i, col in enumerate(cols):
                gi = fill(gi, col, {add(locx, (i, 0))})
        else:
            locx = (randint(loci+n, loci+n+oh+1), randint(0, locj))
            for i, col in enumerate(cols):
                gi = fill(gi, col, {add(locx, (0, i))})
    loc = add(loc, (n, n))
    bx = box({loc, add(loc, (oh+1, ow+1))})
    gi = fill(gi, ringc, bx)
    go = identity(gi)
    for i, col in enumerate(cols):
        bx = inbox(bx)
        go = fill(go, col, bx)
    go = fill(go, last(cols), backdrop(bx))
    rf = choice((identity, rot90, rot180, rot270))
    gi = rf(gi)
    go = rf(go)
    return {'input': gi, 'output': go}


def generate_9a4bb226(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (6, 30))
    w = unifint(diff_lb, diff_ub, (6, 30))
    bgc = randint(0, 9)
    remc = remove(bgc, interval(0, 10, 1))
    ncols = unifint(diff_lb, diff_ub, (2, 9))
    remc = sample(remc, ncols)
    nobjs = unifint(diff_lb, diff_ub, (2, (h*w)//20))
    succ = 0
    tr = 0
    maxtr = 5 * nobjs
    gi = canvas(bgc, (h, w))
    inds = asindices(gi)
    objs = []
    while tr < maxtr and succ < nobjs:
        tr += 1
        if len(inds) == 0:
            break
        loc = choice(totuple(inds))
        obj = {loc}
        nc = unifint(diff_lb, diff_ub, (ncols, 2*ncols))
        for k in range(nc):
            candsx = (inds-obj)&mapply(dneighbors, obj)
            if len(candsx) == 0:
                break
            obj.add(choice(totuple(candsx)))
        if len(obj) < ncols:
            break
        succ += 1
        inds = inds - (obj | mapply(neighbors, obj))
        objs.append(obj)
    objs = sample(objs, len(objs))
    obj0 = list(objs[0])
    objs = objs[1:]
    obj0 = {(c, ij) for c, ij in zip(remc, obj0[:ncols])} | {(choice(remc), ij) for ij in obj0[ncols:]}
    gi = paint(gi, obj0)
    go = canvas(bgc, shape(obj0))
    go = paint(go, normalize(obj0))
    for oo in objs:
        subsetc = sample(remc, ncols-1)
        objx = {(choice(subsetc), ij) for ij in oo}
        gi = paint(gi, objx)
    return {'input': gi, 'output': go}


def generate_9b365c51(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (3, 30))
    w = unifint(diff_lb, diff_ub, (4, 30))
    copts = interval(0, 10, 1)
    bgc, indicc = sample(copts, 2)
    gi = canvas(bgc, (h, w))
    go = canvas(bgc, (h, w))
    nc = unifint(diff_lb, diff_ub, (1, 8))
    remc = difference(copts, (bgc, indicc))
    remc = sample(remc, nc)
    nobjs = unifint(diff_lb, diff_ub, (1, (w-1)//3))
    cols = [choice(remc) for k in range(nobjs)]
    for i, c in enumerate(cols):
        gi = fill(gi, c, vfrontier((0, 2*i+1)))
    j = nobjs * 2 + 1
    objws = unifint(diff_lb, diff_ub, (nobjs, w-2*nobjs-1))
    objwarr = [1 for k in range(nobjs)]
    while sum(objwarr) < objws:
        i = randint(0, nobjs-1)
        objwarr[i] += 1
    lasthh = -1
    lastii = -1
    for c, ww in zip(cols, objwarr):
        hh = randint(2, h-1)
        ii = randint(0, h-hh)
        if hh == lasthh and ii == lastii:
            ii = choice(remove(ii, interval(0, h-hh+1, 1)))
        ulc = (ii, j)
        lrc = (ii+hh-1, j+ww-1)
        o = backdrop({ulc, lrc})
        gi = fill(gi, indicc, o)
        go = fill(go, c, o)
        lasthh = hh
        lastii = ii
        j += ww
    rf = choice((identity, rot90, rot180, rot270))
    gi = rf(gi)
    go = rf(go)
    return {'input': gi, 'output': go}


def generate_9b4c17c4(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (4, 30))
    w = unifint(diff_lb, diff_ub, (4, 30))
    if choice((True, False)):
        h1 = randint(2, h-2)
        h2 = h - h1
        w1 = w
        w2 = w
        concatf = vconcat
    else:
        w1 = randint(2, w-2)
        w2 = w - w1
        h1 = h
        h2 = h
        concatf = hconcat
    remc = difference(interval(0, 10, 1), (1, 8))
    nc = unifint(diff_lb, diff_ub, (1, len(remc)))
    remc = sample(remc, nc)
    g1 = canvas(1, (h1, w1))
    g2 = canvas(8, (h2, w2))
    n1 = unifint(diff_lb, diff_ub, (1, (h1*w1)//4))
    inds1 = asindices(g1)
    objs1 = []
    for k in range(n1):
        oh = randint(1, h1//2)
        ow = randint(1, w1//2)
        loci = randint(0, h1-oh)
        locj = randint(0, w1-ow)
        loc = (loci, locj)
        obj = backdrop({loc, add(loc, (oh-1, ow-1))})
        if obj.issubset(inds1):
            col = choice(remc)
            objc = recolor(col, obj)
            g1 = paint(g1, objc)
            objs1.append(objc)
            inds1 = inds1 - (obj | mapply(dneighbors, obj))
    n2 = unifint(diff_lb, diff_ub, (1, (h2*w2)//4))
    inds2 = asindices(g2)
    objs2 = []
    for k in range(n2):
        oh = randint(1, h2//2)
        ow = randint(1, w2//2)
        loci = randint(0, h2-oh)
        locj = randint(0, w2-ow)
        loc = (loci, locj)
        obj = backdrop({loc, add(loc, (oh-1, ow-1))})
        if obj.issubset(inds2):
            col = choice(remc)
            objc = recolor(col, obj)
            g2 = paint(g2, objc)
            objs2.append(objc)
            inds2 = inds2 - (obj | mapply(dneighbors, obj))
    g1o = canvas(1, (h1, w1))
    g2o = canvas(8, (h2, w2))
    res1 = recolor(1, connect((0, w1), (h1-1, w1)))
    for o in order(objs1, compose(invert, rightmost)):
        o2 = {e for e in o}
        while True:
            if positive(size(
                toindices(shift(o2, RIGHT)) & toindices(res1)
            )):
                break
            o2 = shift(o2, RIGHT)
        res1 = combine(res1, o2)
    g1o = paint(g1o, res1)
    res2 = recolor(8, connect((0, -1), (h2-1, -1)))
    for o in order(objs2, leftmost):
        o2 = {e for e in o}
        while True:
            if positive(size(
                toindices(shift(o2, LEFT)) & toindices(res2)
            )):
                break
            o2 = shift(o2, LEFT)
        res2 = combine(res2, o2)
    g2o = paint(g2o, res2)
    if choice((True, False)):
        g1, g2 = g2, g1
        g1o, g2o = g2o, g1o
    gi = concatf(g1, g2)
    go = concatf(g1o, g2o)
    return {'input': gi, 'output': go}


def generate_9bebae7a(diff_lb, diff_ub):
    oh = unifint(diff_lb, diff_ub, (3, 25))
    ow = unifint(diff_lb, diff_ub, (3, 12))
    h = unifint(diff_lb, diff_ub, (oh+5, 30))
    w = unifint(diff_lb, diff_ub, (ow+ow+5, 30))
    copts = interval(0, 10, 1)
    bgc, indicc = sample(copts, 2)
    remc = difference(copts, (bgc, indicc))
    bnds = asindices(canvas(-1, (oh, ow)))
    obj = {choice(totuple(connect((0, ow-1), (oh-1, ow-1))))}
    ncells = randint(oh+ow-1, oh*ow)
    while ncells <= 6:
        ncells += 1
    for k in range(ncells-1):
        obj.add(choice(totuple((bnds-obj)&mapply(neighbors, obj))))
    nc = unifint(diff_lb, diff_ub, (1, len(remc)))
    remc = sample(remc, nc)
    obj = {(choice(remc), ij) for ij in obj}
    obj = normalize(obj)
    oh, ow = shape(obj)
    loci = randint(0, h-oh-5)
    locj = randint(0, w-ow-max(ow, 5))
    loc = (loci, locj)
    obj = shift(obj, loc)
    gi = canvas(bgc, (h, w))
    gi = paint(gi, obj)
    if choice((True, False)):
        shp = insert(UNITY, dneighbors(UNITY))
        if choice((True, False)):
            mf = compose(hmirror, dmirror)
            shp = insert((1, 3), shp)
        else:
            mf = dmirror
            shp = insert((1, 0), shift(shp, (0, 1)))
        shp = dmirror(shp)
    else:
        shp = {(0, 0), (0, 1), (0, 2), (1, 1), (2, 1)}
        if choice((True, False)):
            mf = identity    
        else:
            mf = vmirror
            shp = hmirror(shp)
    shp = normalize(shp)
    loci2 = randint(loci+oh+1, h-4)
    locj2 = randint(locj+ow+1, w-4)
    loc2 = choice(((loci2, randint(0, h-4)), (randint(0, w-4), locj2)))
    shp = shift(shp, loc2)
    go = paint(gi, shift(vmirror(obj), (0, width(obj))))
    gi = fill(gi, indicc, shp)
    gi = mf(gi)
    go = mf(go)
    return {'input': gi, 'output': go}


def generate_9c1e755f(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (5, 30))
    w = unifint(diff_lb, diff_ub, (5, 30))
    bgc = randint(0, 9)
    remc = remove(bgc, interval(0, 10, 1))
    nc = unifint(diff_lb, diff_ub, (2, len(remc)))
    remc = sample(remc, nc)
    nobjs = unifint(diff_lb, diff_ub, (1, (h*w)//25))
    succ = 0
    tr = 0
    maxtr = 5 * nobjs
    gi = canvas(bgc, (h, w))
    go = canvas(bgc, (h, w))
    inds = asindices(gi)
    while tr < maxtr and succ < nobjs:
        tr += 1
        oh = randint(2, h-2)
        ow = randint(2, w-2)
        loci = randint(1, h-oh-1)
        locj = randint(1, w-ow-1)
        loc = (loci, locj)
        bd = backdrop({loc, add(loc, (oh-1, ow-1))})
        if bd.issubset(inds):
            succ += 1
            inds = inds - backdrop(outbox(bd))
            linc = choice(remc)
            patc = remove(linc, remc)
            oh2, ow2 = sample((oh, ow), 2)
            wg = canvas(bgc, (oh2, ow2))
            ln = connect((0, 0), (h-1, 0))
            wg = fill(wg, linc, ln)
            p = randint(1, oh2//2)
            bnds = backdrop({(0, 1), (p-1, ow2-1)})
            obj = {(choice(patc), ij) for ij in bnds}
            wg = paint(wg, obj)
            wgo = identity(wg)
            for k in range(0, 2*oh2, p):
                wgo = paint(wgo, shift(obj, (k, 0)))
            mf = choice((dmirror, vmirror, hmirror, cmirror, identity, rot90, rot180, rot270))
            wg2 = mf(wg)
            wgo = mf(wgo)
            if shape(wg2) != (oh, ow):
                mf2 = choice((dmirror, cmirror))
                wg2 = mf2(wg2)
                wgo = mf2(wgo)
            obj = asobject(wg2)
            objo = asobject(wgo)
            obj = shift(obj, loc)
            objo = shift(objo, loc)
            gi = paint(gi, obj)
            go = paint(go, objo)
    return {'input': gi, 'output': go}


def generate_9c56f360(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (3, 30))
    w = unifint(diff_lb, diff_ub, (3, 30))
    ngreens = unifint(diff_lb, diff_ub, (1, (h*w)//3))
    gi = canvas(0, (h, w))
    locs = sample(totuple(asindices(gi) - connect((0, 0), (h-1, 0))), ngreens)
    gi = fill(gi, 3, locs)
    reml = asindices(gi) - set(locs)
    fixloc = choice(totuple(shift(set(locs), (0, -1)) - set(locs)))
    namt = randint(1, len(reml)-1)
    noise = sample(totuple(remove(fixloc, reml)), namt)
    nc = unifint(diff_lb, diff_ub, (1, 8))
    remc = sample((1, 2, 4, 5, 6, 7, 8, 9), nc)
    noise = {(choice(remc), ij) for ij in noise}
    gi = paint(gi, noise)
    go = identity(gi)
    a = frozenset({(0, (0, 0)), (3, (0, 1))})
    b = frozenset({(3, (0, 0)), (0, (0, 1))})
    while True:
        occs = occurrences(go, a)
        if len(occs) == 0:
            break
        res = mapply(lbind(shift, b), occs)
        go = paint(go, res)
    return {'input': gi, 'output': go}


def generate_9ddd00f0(diff_lb, diff_ub):
    oh = unifint(diff_lb, diff_ub, (2, 5))
    ow = unifint(diff_lb, diff_ub, (2, 5))
    bgc = randint(0, 9)
    remc = remove(bgc, interval(0, 10, 1))
    nc = unifint(diff_lb, diff_ub, (1, 9))
    remc = sample(remc, nc)
    bounds = asindices(canvas(-1, (oh, ow)))
    obj = {choice(totuple(bounds))}
    ncells = randint(oh+ow-1, oh*ow)
    for k in range(ncells-1):
        obj.add(choice(totuple((bounds-obj)&mapply(neighbors, obj))))
    while shape(obj) != (oh, ow):
        obj.add(choice(totuple((bounds-obj)&mapply(neighbors, obj))))
    obj = {(choice(remc), ij) for ij in obj}
    h = oh*oh+oh-1
    w = ow*ow+ow-1
    gi = canvas(bgc, (h, w))
    go = canvas(bgc, (h, w))
    nlocs = randint(2, oh*ow)
    locs = sample(totuple(bounds), nlocs)
    for i in range(oh):
        for j in range(ow):
            go = paint(go, shift(obj, (i*(oh+1), j*(ow+1))))
            go = fill(go, bgc, shift({(i, j)}, (i*(oh+1), j*(ow+1))))
            if (i, j) in locs:
                gi = paint(gi, shift(obj, (i*(oh+1), j*(ow+1))))
                gi = fill(gi, bgc, shift({(i, j)}, (i*(oh+1), j*(ow+1))))
    return {'input': gi, 'output': go}


def generate_9def23fe(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (4, 30))
    w = unifint(diff_lb, diff_ub, (4, 30))
    oh = unifint(diff_lb, diff_ub, (2, h//2))
    ow = unifint(diff_lb, diff_ub, (2, w//2))
    bgc, linc = sample(interval(0, 10, 1), 2)
    remc = difference(interval(0, 10, 1), (bgc, linc))
    nc = unifint(diff_lb, diff_ub, (1, len(remc)))
    remc = sample(remc, nc)
    gi = canvas(bgc, (h, w))
    loci = randint(0, h-oh)
    locj = randint(0, w-ow)
    loc = (loci, locj)
    bd = backdrop({loc, add(loc, (oh-1, ow-1))})
    gi = fill(gi, linc, bd)
    ofc = ofcolor(gi, bgc)
    namt = unifint(diff_lb, diff_ub, (1, len(ofc)//4-1))
    noisei = sample(totuple(ofc), namt)
    noise = {(choice(remc), ij) for ij in noisei}
    gi = paint(gi, noise)
    ilocs = interval(loci, loci+oh, 1)
    jlocs = interval(locj, locj+ow, 1)
    lr = sfilter(noisei, lambda ij: loci <= ij[0] < loci+oh)
    td = sfilter(noisei, lambda ij: locj <= ij[1] < locj+ow)
    l = sfilter(lr, lambda ij: ij[1] < locj)
    r = sfilter(lr, lambda ij: ij[1] >= locj + ow)
    t = sfilter(td, lambda ij: ij[0] < loci)
    d = sfilter(td, lambda ij: ij[0] >= loci + oh)
    go = identity(gi)
    for i in set(ilocs) - set(apply(first, l)):
        go = fill(go, linc, shoot((i, locj), (0, -1)))
    for i in set(ilocs) - set(apply(first, r)):
        go = fill(go, linc, shoot((i, locj+ow), (0, 1)))
    for j in set(jlocs) - set(apply(last, t)):
        go = fill(go, linc, shoot((loci, j), (-1, 0)))
    for j in set(jlocs) - set(apply(last, d)):
        go = fill(go, linc, shoot((loci+oh, j), (1, 0)))
    return {'input': gi, 'output': go}


def generate_9f27f097(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (6, 30))
    w = unifint(diff_lb, diff_ub, (6, 30))
    bgc, indic = sample(interval(0, 10, 1), 2)
    remc = difference(interval(0, 10, 1), (bgc, indic))
    nc = unifint(diff_lb, diff_ub, (2, len(remc)))
    remc = sample(remc, nc)
    oh = unifint(diff_lb, diff_ub, (2, h//2-1))
    ow = unifint(diff_lb, diff_ub, (2, w//2-1))
    noccs = unifint(diff_lb, diff_ub, (1, (h*w)//(oh*ow)))
    ncels = randint(oh+ow-1, oh*ow)
    bounds = asindices(canvas(-1, (oh, ow)))
    obj = {choice(totuple(bounds))}
    for k in range(ncels-1):
        obj.add(choice(totuple((bounds-obj)&mapply(neighbors, obj))))
    obj = normalize(obj)
    obj = {(choice(remc), ij) for ij in obj}
    while numcolors(obj) == 1:
        obj = {(choice(remc), ij) for ij in obj}
    loci = randint(0, h-oh)
    locj = randint(0, w-ow)
    loc = (loci, locj)
    objp = shift(obj, loc)
    gi = canvas(bgc, (h, w))
    gi = paint(gi, objp)
    go = identity(gi)
    inds = asindices(gi)
    inds = inds - (toindices(objp) | mapply(neighbors, toindices(objp)))
    tr = 0
    succ = 0
    maxtr = 5 * noccs
    otho = vmirror(obj)
    while tr < maxtr and succ < noccs:
        tr += 1
        loci = randint(0, h-oh)
        locj = randint(0, w-ow)
        loc = (loci, locj)
        othop = shift(otho, loc)
        othopi = toindices(othop)
        if othopi.issubset(inds):
            succ += 1
            inds = inds - (othopi | mapply(neighbors, othopi))
            gi = fill(gi, indic, othopi)
            go = paint(go, othop)
    return {'input': gi, 'output': go}


def generate_a04b2602(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (6, 30))
    w = unifint(diff_lb, diff_ub, (6, 30))
    copts = remove(1, interval(0, 10, 1))
    bgc = choice(copts)
    remc = remove(bgc, copts)
    nc = unifint(diff_lb, diff_ub, (2, len(remc)))
    remc = sample(remc, nc)
    gi = canvas(bgc, (h, w))
    noccs = unifint(diff_lb, diff_ub, (1, (h*w)//20))
    tr = 0
    maxtr = 5 * noccs
    succ = 0
    inds = asindices(gi)
    lookupt = dict()
    while tr < maxtr and succ < noccs:
        tr += 1
        oh = randint(3, (h//3)*2)
        ow = randint(3, (w//3)*2)
        loci = randint(0, h-oh)
        locj = randint(0, w-ow)
        loc = (loci, locj)
        bx = backdrop({loc, add(loc, (oh-1, ow-1))})
        if bx.issubset(inds):
            succ += 1
            bx2 = backdrop(outbox(bx))
            inds = inds - bx2
            col = choice(remc)
            gi = fill(gi, col, bx)
            for ij in bx2:
                lookupt[ij] = col
    ofc = ofcolor(gi, bgc)
    namt = unifint(diff_lb, diff_ub, (1, (h*w)//10))
    noise = sample(totuple(asindices(gi)), namt)
    while len(set(noise) & set(ofc)) == namt:
        noise = sample(totuple(asindices(gi)), namt)
    noisecc = set()
    for ij in noise:
        if ij in lookupt:
            remc2 = remove(lookupt[ij], remc)
            c = choice(remc2)
        else:
            c = bgc
        noisecc.add((c, ij))
    gi = paint(gi, noisecc)
    noiseres = sfilter(noise, lambda ij: ij not in ofc)
    res = mapply(neighbors, noiseres)
    res2 = set(res) - set(noiseres)
    go = fill(gi, 1, res2)
    return {'input': gi, 'output': go}


def generate_a3f84088(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (4, 30))
    w = unifint(diff_lb, diff_ub, (4, 30))
    oh = unifint(diff_lb, diff_ub, (4, h))
    ow = unifint(diff_lb, diff_ub, (4, w))
    loci = randint(0, h-oh)
    locj = randint(0, w-ow)
    loc = (loci, locj)
    bx = box({loc, add(loc, (oh-1, ow-1))})
    copts = remove(2, interval(0, 10, 1))
    bgc, othc = sample(copts, 2)
    gi = canvas(bgc, (h, w))
    gi = fill(gi, othc, bx)
    colo = [2, othc, bgc, othc]
    idx = 0
    go = identity(gi)
    while min(shape(bx)) > 2:
        col = colo[idx%4]
        bx = inbox(bx)
        idx += 1
        go = fill(go, col, bx)
    return {'input': gi, 'output': go}


def generate_a406ac07(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (3, 30))
    w = unifint(diff_lb, diff_ub, (3, 30))
    bgc = randint(0, 9)
    gi = canvas(bgc, (h, w))
    remc = remove(bgc, interval(0, 10, 1))
    nc = unifint(diff_lb, diff_ub, (1, min(9, h, w)))
    cols = sample(remc, nc)
    countsh = [1 for k in range(nc)]
    countsw = [1 for k in range(nc)]
    while sum(countsh) < h:
        idx = randint(0, nc-1)
        countsh[idx] += 1
    while sum(countsw) < w:
        idx = randint(0, nc-1)
        countsw[idx] += 1
    harr = set()
    warr = set()
    hofs = 0
    wofs = 0
    for col, cnt in zip(cols, countsh):
        for k in range(cnt):
            harr.add((col, (hofs, 0)))
            hofs += 1
    for col, cnt in zip(cols, countsw):
        for k in range(cnt):
            warr.add((col, (0, wofs)))
            wofs += 1
    gi = paint(gi, harr | warr)
    go = identity(gi)
    for c in cols:
        l = sfilter(harr, matcher(first, c))
        r = sfilter(warr, matcher(first, c))
        ulc = (uppermost(l), leftmost(r))
        lrc = (lowermost(l), rightmost(r))
        bd = backdrop({ulc, lrc})
        go = fill(go, c, bd)
    rf = choice((identity, rot90, rot180, rot270))
    gi = rf(gi)
    go = rf(go)
    return {'input': gi, 'output': go}


def generate_a57f2f04(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (6, 30))
    w = unifint(diff_lb, diff_ub, (6, 30))
    noccs = unifint(diff_lb, diff_ub, (1, (h*w)//20))
    succ = 0
    tr = 0
    maxtr = 5 * noccs
    bgc = randint(0, 9)
    remc = remove(bgc, interval(0, 10, 1))
    nc = unifint(diff_lb, diff_ub, (2, len(remc)))
    remc = sample(remc, nc)
    gi = canvas(bgc, (h, w))
    go = canvas(bgc, (h, w))
    inds = asindices(gi)
    while tr < maxtr and succ < noccs:
        tr += 1
        oh = randint(2, h//3*2)
        ow = randint(2, w//3*2)
        loci = randint(0, h-oh)
        locj = randint(0, w-ow)
        loc = (loci, locj)
        bd = backdrop({loc, add(loc, (oh-1, ow-1))})
        if bd.issubset(inds):
            succ += 1
            inds = inds - backdrop(outbox(bd))
            sqc = choice(remc)
            oh2 = randint(1, oh//2)
            ow2 = randint(1, ow//2)
            bnds = asindices(canvas(-1, (oh2, ow2)))
            obj = {choice(totuple(bnds))}
            nc = randint(oh2+ow2-1, oh2*ow2)
            for k in range(nc-1):
                obj.add(choice(totuple((bnds-obj)&mapply(neighbors, obj))))
            obj = normalize(obj)
            oh2, ow2 = shape(obj)
            remc2 = remove(sqc, remc)
            obj = {(choice(remc2), ij) for ij in obj}
            gi = fill(gi, sqc, bd)
            go = fill(go, sqc, bd)
            objp = shift(obj, loc)
            gi = paint(gi, objp)
            res = set()
            for i in range(loci, loci+oh, oh2):
                for j in range(locj, locj+ow, ow2):
                    res = combine(res, shift(obj, (i, j)))
            res = sfilter(res, lambda cij: cij[1] in bd)
            go = paint(go, res)
            rf = choice((identity, vmirror, hmirror, compose(vmirror, hmirror)))
            obji = rf(toobject(bd, gi))
            objo = rf(toobject(bd, go))
            gi = paint(gi, obji)
            go = paint(go, objo)
    return {'input': gi, 'output': go}


def generate_a59b95c0(diff_lb, diff_ub):
    nc = unifint(diff_lb, diff_ub, (2, 10))
    cols = sample(interval(0, 10, 1), nc)
    h = unifint(diff_lb, diff_ub, (2, 30//nc))
    w = unifint(diff_lb, diff_ub, (2, 30//nc))
    gi = canvas(-1, (h, w))
    obj = {(choice(cols), ij) for ij in asindices(gi)}
    gi = paint(gi, obj)
    n = numcolors(gi)
    go = canvas(-1, (h*n, w*n))
    for i in range(n):
        for j in range(n):
            go = paint(go, shift(obj, multiply((h, w), (i, j))))
    return {'input': gi, 'output': go}


def generate_a8610ef7(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (1, 15))
    w = unifint(diff_lb, diff_ub, (1, 30))
    remc = difference(interval(0, 10, 1), (2, 5))
    nc = unifint(diff_lb, diff_ub, (1, 8))
    remc = sample(remc, nc)
    gi = canvas(0, (h, w))
    sharedp = (randint(0, h-1), randint(0, w-1))
    npixa = randint(1, h*w)
    npixb = randint(1, h*w)
    locs = totuple(asindices(gi))
    alocs = sample(remove(sharedp, locs), npixa-1)
    blocs = sample(remove(sharedp, locs), npixb-1)
    a = {(choice(remc), ij) for ij in insert(sharedp, set(alocs))}
    b = {(choice(remc), ij) for ij in insert(sharedp, set(blocs))}
    gi1 = paint(gi, a)
    gi2 = hmirror(paint(gi, b))
    gi = vconcat(gi1, gi2)
    ls = asindices(gi) - ofcolor(gi, 0)
    ls2 = asindices(gi) - ofcolor(hmirror(gi), 0)
    go = fill(gi, 5, ls)
    go = fill(go, 2, ls & ls2)
    return {'input': gi, 'output': go}


def generate_a934301b(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (6, 30))
    w = unifint(diff_lb, diff_ub, (6, 30))
    bgc = randint(0, 9)
    copts = remove(bgc, interval(0, 10, 1))
    nc = unifint(diff_lb, diff_ub, (2, len(copts)))
    remc = sample(copts, nc)
    noccs = unifint(diff_lb, diff_ub, (1, (h*w)//30))
    tr = 0
    succ = 0
    maxtr = 5 * noccs
    gi = canvas(bgc, (h, w))
    go = canvas(bgc, (h, w))
    inds = asindices(gi)
    while tr < maxtr and succ < noccs:
        tr += 1
        oh = randint(2, h//2+1)
        ow = randint(2, w//2+1)
        loci = randint(0, h-oh)
        locj = randint(0, w-ow)
        loc = (loci, locj)
        bd = backdrop({loc, add(loc, (oh-1, ow-1))})
        if bd.issubset(inds):
            succ += 1
            inds = inds - backdrop(outbox(bd))
            c1 = choice(remc)
            remc2 = remove(c1, remc)
            namt = randint(0, min(4, (oh*ow)//2-1))
            noise = sample(totuple(bd), namt)
            noise = {(choice(remc2), ij) for ij in noise}
            gi = fill(gi, c1, bd)
            gi = paint(gi, noise)
            if namt in (0, 1):
                go = fill(go, c1, bd)
                go = paint(go, noise)
    return {'input': gi, 'output': go}


def generate_aa300dc3(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (5, 30))
    w = unifint(diff_lb, diff_ub, (5, 30))
    copts = remove(8, interval(0, 10, 1))
    inc = choice(copts)
    remc = remove(inc, copts)
    nc = unifint(diff_lb, diff_ub, (1, len(remc)))
    remc = sample(remc, nc)
    gi = canvas(inc, (h, w))
    bounds = asindices(gi) - box(asindices(gi))
    ncells = unifint(diff_lb, diff_ub, (1, len(backdrop(inbox(bounds)))))
    obj = {(choice(totuple(bounds)))}
    for k in range(ncells-1):
        obj.add(choice(totuple((bounds-obj)&mapply(dneighbors, obj))))
    fgo = {(choice(remc), ij) for ij in obj}
    gi = paint(gi, fgo)
    lines = set()
    for ij in obj:
        if add(ij, (-1, -1)) not in obj:
            line = {ij}
            while True:
                ij2 = add(ij, (1, 1))
                if ij2 not in obj:
                    break
                line.add(ij2)
                ij = ij2
            lines.add(frozenset(line))
    for ij in obj:
        if add(ij, (-1, 1)) not in obj:
            line = {ij}
            while True:
                ij2 = add(ij, (1, -1))
                if ij2 not in obj:
                    break
                line.add(ij2)
                ij = ij2
            lines.add(frozenset(line))
    vm = valmax(lines, size)
    res = mfilter(lines, matcher(size, vm))
    go = fill(gi, 8, res)
    return {'input': gi, 'output': go}


def generate_aa4ec2a5(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (5, 30))
    w = unifint(diff_lb, diff_ub, (5, 30))
    copts = difference(interval(0, 10, 1), (2, 6, 8))
    bgc = choice(copts)
    remc = remove(bgc, copts)
    nc = unifint(diff_lb, diff_ub, (1, len(remc)))
    remc = sample(remc, nc)
    noccs = unifint(diff_lb, diff_ub, (1, (h*w)//20))
    succ = 0
    tr = 0
    maxtr = 5 * noccs
    gi = canvas(bgc, (h, w))
    go = canvas(bgc, (h, w))
    inds = asindices(gi)
    while tr < maxtr and succ < noccs:
        tr += 1
        oh = randint(1, h//2)
        ow = randint(1, w//2)
        loci = randint(0, h-oh)
        locj = randint(0, w-ow)
        loc = (loci, locj)
        bd = backdrop({loc, add(loc, (oh-1, ow-1))})
        col = choice(remc)
        wg = fill(gi, col, bd)
        if mostcolor(wg) != bgc:
            continue
        if succ % 2 == 0 and not bd.issubset(inds):
            continue
        inds = inds - backdrop(outbox(bd))
        gi = wg
        succ += 1
    wg = fill(gi, -1, asindices(gi) - ofcolor(gi, bgc))
    noccs2 = unifint(diff_lb, diff_ub, (1, (h*w)//20))
    succ = 0
    tr = 0
    maxtr = 3 * noccs
    inds = asindices(gi) - ofcolor(gi, bgc)
    pinks = set()
    while tr < maxtr and succ < noccs:
        tr += 1
        oh = randint(1, h//4)
        ow = randint(1, w//4)
        cands = occurrences(wg, asobject(canvas(-1, (oh+2, ow+2))))
        if len(cands) == 0:
            continue
        loc = choice(totuple(cands))
        bd = backdrop({increment(loc), add(loc, (oh, ow))})
        if bd.issubset(inds):
            succ += 1
            inds = inds - backdrop(outbox(bd))
            gi = fill(gi, bgc, bd)
            pinks.add(bd)
    go = fill(gi, 6, merge(pinks))
    objs = objects(go, F, F, T)
    res = sfilter(objs, lambda o: 6 in palette(o))
    res2 = sfilter(merge(res), lambda cij: cij[0] != 6)
    go = fill(go, 8, res2)
    res3 = mapply(lambda o: mapply(neighbors, toindices(o)), objs) & ofcolor(go, bgc)
    go = fill(go, 2, res3)
    return {'input': gi, 'output': go}


def generate_aab50785(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (3, 30))
    w = unifint(diff_lb, diff_ub, (3, 30))
    nc = unifint(diff_lb, diff_ub, (1, 9))
    copts = remove(8, interval(0, 10, 1))
    cols = sample(copts, nc)
    gi = canvas(-1, (h, w))
    bgo = {(choice(cols), ij) for ij in asindices(gi)}
    gi = paint(gi, bgo)
    outh = unifint(diff_lb, diff_ub, (1, h-2))
    outw = unifint(diff_lb, diff_ub, (1, w-2))
    ilocs = sorted(sample(interval(0, h, 1), outh))
    jlocs = [randint(0, w-outw-2) for k in range(outh)]
    go = []
    for i, j in zip(ilocs, jlocs):
        j0 = randint(0, j)
        ln1 = connect((i, j0), (i, j))
        j2 = j+outw+1
        j3 = randint(j2, w-1)
        ln2 = connect((i, j2), (i, j3))
        lns = ln1 | ln2
        o = subgrid(delta(lns), gi)
        go.append(o[0])
        gi = fill(gi, 8, lns)
    go = tuple(go)
    return {'input': gi, 'output': go}


def generate_ac0c5833(diff_lb, diff_ub):
    while True:
        h = unifint(diff_lb, diff_ub, (9, 30))
        w = unifint(diff_lb, diff_ub, (9, 30))
        copts = interval(0, 10, 1)
        bgc, indic = sample(copts, 2)
        remc = difference(copts, (bgc, indic))
        nc = unifint(diff_lb, diff_ub, (1, len(remc)))
        remc = sample(remc, nc)
        oh = unifint(diff_lb, diff_ub, (3, h//3))
        ow = unifint(diff_lb, diff_ub, (3, w//3))
        bnds = asindices(canvas(0, (oh, ow)))
        a = recolor(indic, {(0, 0), (2, 0), (0, 2)})
        bnds = bnds - toindices(a)
        nc = unifint(diff_lb, diff_ub, (4, oh*ow-oh-ow+1))
        b = {(choice(remc), ij) for ij in sample(totuple(bnds), nc)}
        b = sfilter(b, lambda cij: cij[1][0] <= cij[1][1])
        b2 = {(c, (j, i)) for c, (i, j) in b}
        b = b | b2
        o = a | b
        o2 = vmirror(o)
        o3 = hmirror(o)
        o4 = cmirror(o)
        gi = canvas(bgc, (h, w))
        oh, ow = shape(o)
        loci = randint(0, h-oh)
        locj = randint(0, w-ow)
        loc = (loci, locj)
        op = shift(o, loc)
        gi = paint(gi, op)
        go = identity(gi)
        inds = ofcolor(go, bgc) - mapply(neighbors, toindices(op))
        noccs = unifint(diff_lb, diff_ub, (1, (h*w)//(len(o)*2)))
        tr = 0
        maxtr = 5 * noccs
        succ = 0
        while tr < maxtr and succ < noccs:
            tr += 1
            oo = choice((o, o2, o3, o4))
            ohx, owx = shape(oo)
            locix = randint(0, h-ohx)
            locjx = randint(0, w-owx)
            locx = (locix, locjx)
            plcd = shift(oo, locx)
            plcdi = toindices(plcd)
            if plcdi.issubset(inds):
                succ += 1
                inds = inds - (plcdi | mapply(neighbors, plcdi))
                gi = paint(gi, sfilter(plcd, matcher(first, indic)))
                go = paint(go, plcd)
        if succ > 0:
            break
    return {'input': gi, 'output': go}


def generate_ac3e2b04(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (4, 30))
    w = unifint(diff_lb, diff_ub, (4, 30))
    copts = remove(1, interval(0, 10, 1))
    bgc = choice(copts)
    remc = remove(bgc, copts)
    nc = unifint(diff_lb, diff_ub, (2, len(remc)))
    remc = sample(remc, nc)
    nlns = unifint(diff_lb, diff_ub, (1, h//3))
    lns = []
    iopts = interval(1, h-1, 1)
    for k in range(nlns):
        if len(iopts) == 0:
            break
        ch = choice(iopts)
        lns.append(ch)
        iopts = difference(iopts, (ch-3, ch-2, ch-1, ch, ch+1, ch+2, ch+3))
    gi = canvas(bgc, (h, w))
    ndts = unifint(diff_lb, diff_ub, (1, w//3))
    dts = []
    jopts = interval(1, w-1, 1)
    for k in range(ndts):
        if len(jopts) == 0:
            break
        ch = choice(jopts)
        dts.append(ch)
        jopts = difference(jopts, (ch-3, ch-2, ch-1, ch, ch+1, ch+2, ch+3))
    for i in lns:
        col = choice(remc)
        gi = fill(gi, col, hfrontier((i, 0)))
    dots = []
    lineindices = asindices(gi) - ofcolor(gi, bgc)
    rings = []
    for j in dts:
        i = choice(lns)
        dots.append((i, j))
        fc = index(gi, (i, j))
        col = choice(remove(fc, remc))
        gi = fill(gi, col, neighbors((i, j)))
        rings.append(recolor(col, neighbors((i, j))))
    go = identity(gi)
    for ij in dots:
        vf = vfrontier(ij)
        ln = vf - lineindices
        dots2 = vf & lineindices
        go = fill(go, 1, ln | mapply(neighbors, dots2))
    go = paint(go, merge(rings))
    if choice((True, False)):
        gi = dmirror(gi)
        go = dmirror(go)
    return {'input': gi, 'output': go}


def generate_ac605cbb(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (7, 30))
    w = unifint(diff_lb, diff_ub, (5, 30))
    copts = (0, 7, 8, 9)
    nc = unifint(diff_lb, diff_ub, (1, len(copts)))
    remc = sample(copts, nc)
    gi = canvas(-1, (h, w))
    bgo = {(choice(remc), ij) for ij in asindices(gi)}
    gi = paint(gi, bgo)
    blueoi = {(1, 0), (0, 2)}
    redoi = {(0, 0), (0, 4)}
    greenoi = {(0, 0), (3, 0)}
    pinkoi = {(0, 0), (6, 0)}
    blueoo = {(1, 1), (1, 2)}
    redoo = delta(redoi)
    greenoo = delta(greenoi)
    pinkoo = delta(pinkoi)
    bluesp = (1, 0)
    redsp = (0, 4)
    greensp = (0, 0)
    pinksp = (6, 0)
    prs = (
        (1, blueoi, blueoo, bluesp),
        (2, redoi, redoo, redsp),
        (3, greenoi, greenoo, greensp),
        (6, pinkoi, pinkoo, pinksp)
    )
    noccs = unifint(diff_lb, diff_ub, (1, (h*w)//20))
    succ = 0
    tr = 0
    maxtr = 5 * noccs
    inds = asindices(gi)
    go = identity(gi)
    greyc = dict()
    while tr < maxtr and succ < noccs:
        tr += 1
        c, io, oo, sp = choice(prs)
        loci = randint(0, h-height(io))
        locj = randint(0, w-width(io))
        loc = (loci, locj)
        io = shift(io, loc)
        oo = shift(oo, loc)
        sp = add(loc, sp)
        o = io | oo
        if o.issubset(inds):
            inds = inds - io
            succ += 1
            gi = fill(gi, c, {sp})
            go = fill(go, c, io)
            go = fill(go, 5, oo & inds)
            for ij in oo:
                if ij in greyc:
                    greyc[ij] += 1
                else:
                    greyc[ij] = 1
    yellocs = {ij for ij, c in greyc.items() if c > 1}
    ff = rbind(shoot, (1, -1))
    res = mapply(ff, yellocs)
    go = fill(go, 4, res)
    return {'input': gi, 'output': go}


def generate_ad7e01d0(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (2, 5))
    w = unifint(diff_lb, diff_ub, (2, 5))
    gi = canvas(5, (h, w))
    nc = unifint(diff_lb, diff_ub, (1, 9))
    cols = sample(remove(5, interval(0, 10, 1)), nc)
    nnongreys = randint(1, h*w-1)
    locs = sample(totuple(asindices(gi)), nnongreys)
    greys = difference(asindices(gi), locs)
    obj = {(choice(cols), ij) for ij in locs}
    gi = paint(gi, obj)
    go = canvas(0, (h*h, w*w))
    io = asobject(gi)
    for i in range(h):
        for j in range(w):
            if (i, j) in greys:
                loc = multiply((i, j), (h, w))
                go = paint(go, shift(io, loc))
    return {'input': gi, 'output': go}


def generate_ae58858e(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (5, 30))
    w = unifint(diff_lb, diff_ub, (5, 30))
    copts = remove(6, interval(0, 10, 1))
    bgc = choice(copts)
    remc = remove(bgc, copts)
    nc = unifint(diff_lb, diff_ub, (1, len(remc)))
    remc = sample(remc, nc)
    gi = canvas(bgc, (h, w))
    go = canvas(bgc, (h, w))
    nobjs = unifint(diff_lb, diff_ub, (1, (h*w)//5))
    inds = asindices(gi)
    succ = 0
    tr = 0
    maxtr = 5 * nobjs
    while tr < maxtr and succ < nobjs:
        tr += 1
        bnds = asindices(canvas(-1, (4, 4)))
        if choice((True, False)) or succ == 0:
            nc = choice((1, 2, 3))
        else:
            nc = choice((4, 5, 6, 7))
        obj = {choice(totuple(bnds))}
        for k in range(nc-1):
            obj.add(choice(totuple((bnds-obj)&mapply(neighbors, obj))))
        obj = normalize(obj)
        oh, ow = shape(obj)
        loci = randint(0, h-oh)
        locj = randint(0, w-ow)
        loc = (loci, locj)
        obj = shift(obj, loc)
        if obj.issubset(inds):
            succ += 1
            inds = inds - (obj | mapply(neighbors, obj))
            col = choice(remc)
            gi = fill(gi, col, obj)
            col2 = 6 if len(obj) > 3 else col
            go = fill(go, col2, obj)
    return {'input': gi, 'output': go}


def generate_aee291af(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (12, 30))
    w = unifint(diff_lb, diff_ub, (12, 30))
    bgc, indic = sample(interval(0, 10, 1), 2)
    remc = difference(interval(0, 10, 1), (bgc, indic))
    nc = unifint(diff_lb, diff_ub, (1, len(remc)))
    remc = sample(remc, nc)
    gi = canvas(bgc, (h, w))
    oh = unifint(diff_lb, diff_ub, (4, h//3))
    ow = unifint(diff_lb, diff_ub, (4, w//3))
    bnds = asindices(canvas(-1, (oh, ow)))
    bnds2 = shift(asindices(canvas(-1, (oh-2, ow-2))), (1, 1))
    nc1 = randint(oh-2+ow-2-1, len(bnds2))
    nc2 = randint(oh-2+ow-2-1, len(bnds2))
    obj1 = frozenset(sample(bnds2, nc1))
    obj2 = frozenset(sample(bnds2, nc2))
    while obj1 == obj2 or {shape(obj1), shape(obj2)} != {(oh-2, ow-2)}:
        nc1 = randint(oh-2+ow-2-1, len(bnds2))
        nc2 = randint(oh-2+ow-2-1, len(bnds2))
        obj1 = frozenset(sample(bnds2, nc1))
        obj2 = frozenset(sample(bnds2, nc2))
    iloc1 = randint(0, h-oh-oh-1)
    jloc1 = randint(0, w-ow-ow-1)
    iloc2 = randint(iloc1+oh+1, h-oh)
    jloc2 = randint(0, jloc1)
    iloc3 = randint(0, iloc1)
    jloc3 = randint(jloc1+ow+1, w-ow)
    loc1 = (iloc1, jloc1)
    loc2 = (iloc2, jloc2)
    loc3 = (iloc3, jloc3)
    locs = (loc1, loc2, loc3)
    a, b1, b2 = sample(locs, 3)
    n1 = {(choice(remc), ij) for ij in bnds}
    n2 = {(choice(remc), ij) for ij in bnds}
    n3 = {(choice(remc), ij) for ij in bnds}
    gi = paint(gi, shift(n1, a))
    gi = paint(gi, shift(n2, b1))
    gi = paint(gi, shift(n3, b2))
    gi = fill(gi, indic, shift(obj1, a))
    gi = fill(gi, indic, shift(obj2, b1))
    gi = fill(gi, indic, shift(obj2, b2))
    fbnds = mapply(lbind(shift, backdrop(outbox(bnds))), frozenset({a, b1, b2}))
    inds = asindices(gi) - fbnds
    noccs = unifint(diff_lb, diff_ub, (0, len(inds) // (oh*ow)))
    tr = 0
    succ = 0
    maxtr = 5 * noccs
    go = subgrid(shift(n1, a), gi)
    while tr < maxtr and succ < noccs:
        tr += 1
        loci = randint(0, h-oh)
        locj = randint(0, w-ow)
        loc = (loci, locj)
        bndsp = shift(bnds, loc)
        if bndsp.issubset(inds):
            succ += 1
            inds = inds - backdrop(outbox(bndsp))
            nx = {(choice(remc), ij) for ij in bndsp}
            gi = paint(gi, nx)
            gi = fill(gi, indic, shift(obj2, loc))
    inds = ofcolor(gi, bgc)
    namt = unifint(diff_lb, diff_ub, (1, len(inds)//3))
    noise = sample(totuple(inds), namt)
    noise = {(choice(remc), ij) for ij in noise}
    gi = paint(gi, noise)
    mf = choice((identity, rot90, rot180, rot270, dmirror, cmirror, hmirror, vmirror))
    gi = mf(gi)
    go = mf(go)
    return {'input': gi, 'output': go}


def generate_af24b4cc(diff_lb, diff_ub):
    nh = unifint(diff_lb, diff_ub, (1, 9))
    nw = unifint(diff_lb, diff_ub, (1, 9))
    oh = unifint(diff_lb, diff_ub, (2, 29//nh-1))
    ow = unifint(diff_lb, diff_ub, (2, 29//nw-1))
    h = nh * (oh+1) + 1
    w = nw * (ow+1) + 1
    bgc = randint(0, 9)
    nc = unifint(diff_lb, diff_ub, (2, 9))
    remc = remove(bgc, interval(0, 10, 1))
    remc = sample(remc, nc)
    gi = canvas(bgc, (h, w))
    go = canvas(bgc, (nh+2, nw+2))
    bnds = asindices(canvas(-1, (oh, ow)))
    for i in range(nh):
        for j in range(nw):
            col, col2 = sample(remc, 2)
            nlc = unifint(diff_lb, diff_ub, (0, (oh*ow)//2-1))
            ii = i * (oh + 1) + 1
            jj = j * (ow + 1) + 1
            plcd = shift(bnds, ((ii, jj)))
            locs = sample(totuple(plcd), nlc)
            gi = fill(gi, col, plcd)
            gi = fill(gi, col2, locs)
            go = fill(go, col, {(i+1, j+1)})
    return {'input': gi, 'output': go}


def generate_b0722778(diff_lb, diff_ub):
    nh = unifint(diff_lb, diff_ub, (2, 10))
    oh = unifint(diff_lb, diff_ub, (2, 31//nh-1))
    ow = unifint(diff_lb, diff_ub, (2, 9))
    bnds = asindices(canvas(-1, (oh, ow)))
    h = nh*(oh+1)-1
    w = unifint(diff_lb, diff_ub, (ow*3+2, 30))
    bgc = randint(0, 9)
    nc = unifint(diff_lb, diff_ub, (3, 9))
    remc = remove(bgc, interval(0, 10, 1))
    remc = sample(remc, nc)
    gi = canvas(bgc, (h, w))
    go = canvas(bgc, (h, ow))
    for i in range(nh):
        iloc = (oh+1) * i
        c1, c2 = sample(remc, 2)
        c3, c4 = sample(remc, 2)
        while {c3, c4} == {c1, c2}:
            c3, c4 = sample(remc, 2)
        spacings = [0, 1, 1, 0]
        while sum(spacings) < w-ow*3:
            idx = randint(0, 3)
            spacings[idx] += 1
        a, b, c, _ = spacings
        jloc1 = a
        jloc2 = a + b + ow
        jloc3 = a + b + c + ow + ow
        p1 = frozenset(sample(bnds, randint(1, oh*ow-1)))
        p2 = bnds - p1
        p3 = frozenset(sample(bnds, randint(1, oh*ow-1)))
        p4 = bnds - p3
        while {p1, p2} == {p3, p4}:
            p3 = frozenset(sample(bnds, randint(1, oh*ow-1)))
            p4 = bnds - p3
        loc1 = (iloc, jloc1)
        loc2 = (iloc, jloc2)
        loc3 = (iloc, jloc3)
        loc4 = (iloc, 0)
        o1 = recolor(c1, p1) | recolor(c2, p2)
        o2 = recolor(c1, p3) | recolor(c2, p4)
        o3 = recolor(c3, p1) | recolor(c4, p2)
        o4 = recolor(c3, p3) | recolor(c4, p4)
        o1, o2, o3, o4 = sample((o1, o2, o3, o4), 4)
        gi = paint(gi, shift(o1, loc1))
        gi = paint(gi, shift(o2, loc2))
        gi = paint(gi, shift(o3, loc3))
        go = paint(go, shift(o4, loc4))
    return {'input': gi, 'output': go}


def generate_b7fb29bc(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (8, 30))
    w = unifint(diff_lb, diff_ub, (8, 30))
    copts = difference(interval(0, 10, 1), (2, 4))
    indic = choice(copts)
    remc = remove(indic, copts)
    nc = unifint(diff_lb, diff_ub, (1, len(remc)))
    remc = sample(remc, nc)
    gi = canvas(-1, (h, w))
    bgco = {(choice(remc), ij) for ij in asindices(gi)}
    gi = paint(gi, bgco)
    oh = unifint(diff_lb, diff_ub, (7, h-1))
    ow = unifint(diff_lb, diff_ub, (7, w-1))
    loci = randint(0, h-oh)
    locj = randint(0, w-ow)
    loc = (loci, locj)
    bx = box({loc, add(loc, (oh-1, ow-1))})
    gi = fill(gi, indic, bx)
    dlt = delta(bx)
    sp = choice(totuple(dlt))
    gi = fill(gi, indic, {sp})
    go = identity(gi)
    bx2 = {sp}
    for k in range(max(shape(bx))):
        bx2 = outbox(bx2)
        col = 4 if k % 2 == 0 else 2
        go = fill(go, col, bx2 & dlt)
    return {'input': gi, 'output': go}


def generate_ba9d41b8(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (6, 30))
    w = unifint(diff_lb, diff_ub, (6, 30))
    bgc = randint(0, 9)
    gi = canvas(bgc, (h, w))
    go = canvas(bgc, (h, w))
    remc = remove(bgc, interval(0, 10, 1))
    nc = unifint(diff_lb, diff_ub, (1, len(remc)))
    remc = sample(remc, nc)
    noccs = unifint(diff_lb, diff_ub, (1, (h*w)//25))
    tr = 0
    maxtr = 5 * noccs
    succ = 0
    inds = asindices(gi)
    while tr < maxtr and succ < noccs:
        tr += 1
        oh = randint(3, h//3*2)
        ow = randint(3, w//3*2)
        loci = randint(0, h-oh)
        locj = randint(0, w-ow)
        loc = (loci, locj)
        bd = backdrop({loc, add(loc, (oh-1, ow-1))})
        if bd.issubset(inds):
            succ += 1
            inds = inds - backdrop(outbox(bd))
            col = choice(remc)
            gi = fill(gi, col, bd)
            go = fill(go, col, box(bd) | sfilter(bd, lambda ij: (ij[0]-loci+ij[1]-locj) % 2 == 1))
    return {'input': gi, 'output': go}


def generate_baf41dbf(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (6, 30))
    w = unifint(diff_lb, diff_ub, (6, 30))
    ohs = unifint(diff_lb, diff_ub, (3, h//2))
    ows = unifint(diff_lb, diff_ub, (3, w//2))
    ohb = unifint(diff_lb, diff_ub, (ohs+1, h-2))
    owb = unifint(diff_lb, diff_ub, (ows+1, w-2))
    locib = randint(1, h-ohb-1)
    locjb = randint(1, w-owb-1)
    locb = (locib, locjb)
    bxb = box({locb, add(locb, (ohb-1, owb-1))})
    locis = randint(locib, locib+ohb-ohs)
    locjs = randint(locjb, locjb+owb-ows)
    locs = (locis, locjs)
    bxs = box({locs, add(locs, (ohs-1, ows-1))})
    bgc, bxc, dotc = sample(interval(0, 10, 1), 3)
    remc = difference(interval(0, 10, 1), (bgc, dotc))
    nc = unifint(diff_lb, diff_ub, (1, len(remc)))
    remc = sample(remc, nc)
    gi = canvas(bgc, (h, w))
    go = canvas(bgc, (h, w))
    gi = fill(gi, bxc, bxs)
    go = fill(go, bxc, bxb)
    nn = mapply(fork(combine, hfrontier, vfrontier), bxs) & outbox(bxb)
    wg = fill(gi, dotc, nn)
    nn2 = sfilter(colorfilter(objects(wg, T, F, F), dotc), lambda o: not adjacent(o, bxs))
    dots = {choice(totuple(br)) for br in nn2}
    gi = fill(gi, dotc, dots)
    go = fill(go, dotc, dots)
    ds = delta(bxs)
    db = delta(bxb)
    nlns = unifint(diff_lb, diff_ub, (1, (height(ds) + width(ds)) // 2))
    iopts = interval(locis+2, locis+ohs-2, 1)
    jopts = interval(locjs+2, locjs+ows-2, 1)
    for k in range(nlns):
        if choice((True, False)):
            if len(iopts) == 0:
                continue
            i = choice(iopts)
            col = choice(remc)
            ln = hfrontier((i, 0))
            lni = ln & ds
            lno = ln & db
            gi = fill(gi, col, lni)
            go = fill(go, col, lno)
            iopts = difference(iopts, (i-1, i, i+1))
        else:
            if len(jopts) == 0:
                continue
            j = choice(jopts)
            col = choice(remc)
            ln = vfrontier((0, j))
            lni = ln & ds
            lno = ln & db
            gi = fill(gi, col, lni)
            go = fill(go, col, lno)
            jopts = difference(jopts, (j-1, j, j+1))
    return {'input': gi, 'output': go}
    

def generate_bbb1b8b6(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (2, 30))
    w = unifint(diff_lb, diff_ub, (2, 14))
    bgc, sepc, c1, c2 = sample(interval(0, 10, 1), 4)
    c = canvas(bgc, (h, w))
    inds = asindices(c)
    ls = frozenset(sample(inds, randint(1, h*w-1)))
    rs = inds - ls
    flg = choice((True, False))
    if flg:
        rs = frozenset(sample(inds, randint(1, h*w-1)))
        while inds - rs == ls:
            rs = frozenset(sample(inds, randint(1, h*w-1)))
    lh = fill(c, c1, ls)
    rh = fill(c, c2, rs)
    br = canvas(sepc, (h, 1))
    gi = hconcat(hconcat(lh, br), rh)
    go = lh
    if not flg:
        go = fill(go, c2, rs)
    return {'input': gi, 'output': go}


def generate_bc4146bd(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (1, 30))
    w = unifint(diff_lb, diff_ub, (1, 6))
    nc = unifint(diff_lb, diff_ub, (1, 10))
    cols = sample(interval(0, 10, 1), nc)
    gi = canvas(-1, (h, w))
    obj = {(choice(cols), ij) for ij in asindices(gi)}
    gi = paint(gi, obj)
    wg = hconcat(gi, vmirror(gi))
    wg2 = hconcat(wg, wg)
    go = hconcat(wg2, gi)
    return {'input': gi, 'output': go}


def generate_bcb3040b(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (3, 30))
    w = unifint(diff_lb, diff_ub, (3, 30))
    copts = difference(interval(0, 10, 1), (0, 3))
    othc, dotc = sample(copts, 2)
    gi = canvas(0, (h, w))
    xx = h*w-2
    nothc = randint(xx//3, xx//3*2)
    d = unifint(diff_lb, diff_ub, (3, min(h, w)))
    ep = choice(((0, d-1), (d-1, 0), (d-1, d-1)))
    ln = connect((0, 0), ep)
    sps = {(0, 0), ep}
    oh, ow = shape(ln)
    loci = randint(0, h-oh)
    locj = randint(0, w-ow)
    loc = (loci, locj)
    ln = shift(ln, loc)
    sps = shift(sps, loc)
    gi = fill(gi, dotc, sps)
    cands = asindices(gi) - sps
    fglocs = sample(totuple(cands), nothc)
    gi = fill(gi, othc, fglocs)
    go = fill(gi, dotc, ln)
    go = fill(go, 3, (ln & set(fglocs)) - sps)
    mf = choice((identity, dmirror, cmirror, hmirror, vmirror, rot90, rot180, rot270))
    gi = mf(gi)
    go = mf(go)
    return {'input': gi, 'output': go}


def generate_be03b35f(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (2, 14))
    w = h
    bgc, covc = sample(interval(0, 10, 1), 2)
    remc = difference(interval(0, 10, 1), (bgc, covc))
    ca = canvas(bgc, (h, w))
    nc = unifint(diff_lb, diff_ub, (1, len(remc)))
    remc = sample(remc, nc)
    ncells = unifint(diff_lb, diff_ub, (1, h*w-1))
    cells = sample(totuple(asindices(ca)), ncells)
    obj = {(choice(remc), ij) for ij in cells}
    wg = paint(ca, obj)
    while wg == rot90(wg):
        cells = sample(totuple(asindices(ca)), ncells)
        obj = {(choice(remc), ij) for ij in cells}
        wg = paint(ca, obj)
    objs = (wg, rot90(wg), rot180(wg), rot270(wg))
    objs = apply(asobject, objs)
    gobj = choice(objs)
    remo = tuple(e for i, e in enumerate(objs) if i != objs.index(gobj))
    newo = asobject(canvas(covc, (h, w)))
    arr = (newo,) + remo
    a, b, c, d = sample(arr, 4)
    l1 = (0, 0)
    l2 = (h+1, 0)
    l3 = (0, w+1)
    l4 = (h+1, w+1)
    gi = canvas(bgc, (h+h+1, w+w+1))
    gi = paint(gi, shift(a, l1))
    gi = paint(gi, shift(b, l2))
    gi = paint(gi, shift(c, l3))
    gi = paint(gi, shift(d, l4))
    go = paint(ca, gobj)
    return {'input': gi, 'output': go}


def generate_bf32578f(diff_lb, diff_ub):
    while True:
        h = unifint(diff_lb, diff_ub, (5, 30))
        w = unifint(diff_lb, diff_ub, (6, 30))
        oh = unifint(diff_lb, diff_ub, (2, h//2-1))
        ow = unifint(diff_lb, diff_ub, (2, w//2))
        bnds = asindices(canvas(-1, (oh, ow)))
        bgc, objc = sample(interval(0, 10, 1), 2)
        gi = canvas(bgc, (h, w))
        go = canvas(bgc, (h, w))
        obj = {urcorner(bnds)}
        bnds = bnds - shoot(urcorner(bnds), DOWN)
        nc = unifint(diff_lb, diff_ub, (2, (oh*ow)//2))
        for k in range(nc-1):
            obj.add(choice(totuple((bnds-obj)&mapply(neighbors, obj))))
        while height(obj) < oh:
            obj.add(choice(totuple((bnds-obj)&mapply(neighbors, obj))))
        obj = normalize(obj)
        obj2 = shift(hmirror(obj), toivec(height(obj)))
        if choice((True, False)):
            obj2 = shift(obj2, (-1, 0))
        fobj = obj | obj2
        oh, ow = shape(fobj)
        loci = randint(0, h-oh)
        locj = randint(0, w-ow-ow)
        loc = (loci, locj)
        fobj = shift(fobj, loc)
        gi = fill(gi, objc, fobj)
        dlt = merge(prapply(connect, fobj, fobj)) - fobj
        if len(dlt) == 0:
            continue
        dlt2 = shift(vmirror(dlt), (0, width(dlt)))
        fdlt = dlt | dlt2
        go = fill(go, objc, fdlt)
        break
    return {'input': gi, 'output': go}


def generate_c074846d(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (3, 30))
    w = unifint(diff_lb, diff_ub, (3, 30))
    bgc, indicc = sample(difference(interval(0, 10, 1), (3, 5)), 2)
    gi = canvas(bgc, (h, w))
    go = canvas(bgc, (h, w))
    lnl = unifint(diff_lb, diff_ub, (2, min(h, w)))
    loci = randint(0, h-lnl)
    locj = randint(0, w-lnl)
    sp = (loci, locj)
    lni = connect(sp, add(sp, (0, lnl-1)))
    lno = connect(sp, add(sp, (lnl-1, 0)))
    gi = fill(gi, indicc, lni)
    gi = fill(gi, 5, {sp})
    go = fill(go, 3, lni)
    go = fill(go, indicc, lno)
    go = fill(go, 5, {sp})
    rf = choice((identity, rot90, rot180, rot270))
    gi = rf(gi)
    go = rf(go)
    return {'input': gi, 'output': go}


def generate_c1990cce(diff_lb, diff_ub):
    w = unifint(diff_lb, diff_ub, (3, 30))
    h = randint(1, w-1)
    bgc, fgc = sample(remove(1, interval(0, 10, 1)), 2)
    gi = canvas(bgc, (h, w))
    j = randint(0, w-1)
    i = randint(0, h-1)
    sp = (i, j)
    gi = fill(gi, fgc, {sp})
    go = canvas(bgc, (w, w))
    go = fill(go, fgc, {sp})
    lns = shoot(sp, (1, -1)) | shoot(sp, (1, 1))
    ln1 = shoot(sp, (1, -1))
    for ij in order(ln1, first):
        if (ij[0] - i) % 2 == 0:
            go = fill(go, 1, shoot(ij, (1, 1)))
    go = fill(go, fgc, lns)
    return {'input': gi, 'output': go}


def generate_c3202e5a(diff_lb, diff_ub):
    nh = unifint(diff_lb, diff_ub, (2, 10))
    nw = unifint(diff_lb, diff_ub, (2, 10))
    oh = unifint(diff_lb, diff_ub, (2, 31//nh-1))
    ow = unifint(diff_lb, diff_ub, (2, 31//nw-1))
    bnds = asindices(canvas(-1, (oh, ow)))
    h = nh * (oh+1) - 1
    w = nw * (ow+1) - 1
    bgc, fgc = sample(interval(0, 10, 1), 2)
    remc = remove(bgc, interval(0, 10, 1))
    nc = unifint(diff_lb, diff_ub, (2, len(remc)))
    remc = sample(remc, nc)
    gi = canvas(bgc, (h, w))
    for i in range(oh, h, oh+1):
        gi = fill(gi, fgc, hfrontier((i, 0)))
    for j in range(ow, w, ow+1):
        gi = fill(gi, fgc, vfrontier((0, j)))
    ij = choice(totuple(asindices(canvas(-1, (nh, nw)))))
    for i in range(nh):
        for j in range(nw):
            ii = i * (oh+1)
            jj = j * (ow+1)
            plcd = shift(bnds, (ii, jj))
            ncells = randint(2, oh*ow-1)
            obj = sample(totuple(plcd), ncells)
            if (i, j) == ij:
                obj = recolor(choice(remc), obj)
            else:
                obj = list(obj)
                remcx = sample(remc, randint(2, len(remc)))
                objx = {(remcx[0], obj[0])} | {(remcx[1], obj[1])}
                obj = objx | {(choice(remcx), ij) for ij in obj[2:]}
            gi = paint(gi, obj)
            if (i, j) == ij:
                go = subgrid(plcd, gi)
    return {'input': gi, 'output': go}


def generate_c35c1b4c(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (5, 30))
    w = unifint(diff_lb, diff_ub, (5, 30))
    fgc = randint(0, 9)
    remc = remove(fgc, interval(0, 10, 1))
    nc = unifint(diff_lb, diff_ub, (3, 9))
    remc = sample(remc, nc)
    gi = canvas(-1, (h, w))
    inds = asindices(gi)
    bgo = {(choice(remc), ij) for ij in inds}
    gi = paint(gi, bgo)
    cands = backdrop(inbox(inbox(inds)))
    sp = choice(totuple(cands))
    obj = {sp}
    ncells = unifint(diff_lb, diff_ub, ((h*w)//4+4, (h*w)//2))
    for k in range(ncells-1):
        if choice((True, False, False, False)):
            obj.add(choice(totuple(inds-obj)))
        else:
            obj.add(choice(totuple((inds-obj)&mapply(neighbors, obj))))
    gi = fill(gi, fgc, obj)
    go = fill(gi, fgc, ofcolor(vmirror(gi), fgc))
    return {'input': gi, 'output': go}


def generate_c48954c1(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (1, 10))
    w = unifint(diff_lb, diff_ub, (1, 10))
    nc = unifint(diff_lb, diff_ub, (1, 10))
    cols = sample(interval(0, 10, 1), nc)
    gi = canvas(-1, (h, w))
    bgo = {(choice(cols), ij) for ij in asindices(gi)}
    gi = paint(gi, bgo)
    gi2 = hconcat(gi, vmirror(gi))
    gi3 = hconcat(gi2, gi)
    gi4 = vconcat(gi3, hmirror(gi3))
    go = rot180(vconcat(gi4, gi3))
    return {'input': gi, 'output': go}


def generate_c7d4e6ad(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (5, 30))
    w = unifint(diff_lb, diff_ub, (5, 30))
    oh = unifint(diff_lb, diff_ub, (2, h-2))
    ow = unifint(diff_lb, diff_ub, (2, w-2))
    ncells = unifint(diff_lb, diff_ub, (oh, min(oh*ow, (h*w-oh)//2-1)))
    ncols = unifint(diff_lb, diff_ub, (2, min(8, oh)))
    bgc, linc = sample(interval(0, 10, 1), 2)
    remc = difference(interval(0, 10, 1), (bgc, linc))
    remc = sample(remc, ncols)
    gi = canvas(bgc, (h, w))
    bnds = asindices(canvas(-1, (oh, ow)))
    obj = {choice(totuple(bnds))}
    for k in range(ncells-1):
        obj.add(choice(totuple((bnds-obj)&mapply(dneighbors, obj))))
    while width(obj) < 2:
        obj.add(choice(totuple((bnds-obj)&mapply(dneighbors, obj))))
    obj = normalize(obj)
    spacs = [0, 1, 0]
    while sum(spacs) < w-ow-1:
        idx = choice((0, 1, 2))
        spacs[idx] += 1
    cspacs = [1 for k in range(ncols)]
    while sum(cspacs) < oh:
        idx = randint(0, len(cspacs)-1)
        cspacs[idx] += 1
    ln = connect((0, 0), (oh-1, 0))
    loci = randint(0, h-oh)
    lnloc = (loci, spacs[0])
    objloci = loci
    objlocj = randint(sum(spacs)+1, w-width(obj))
    objloc = (objloci, objlocj)
    cspacs2 = [sum(cspacs[:i+1]) for i in range(len(cspacs))]
    gi = fill(gi, linc, shift(obj, objloc))
    go = identity(gi)
    for c, cs, cs2 in zip(remc, cspacs, cspacs2):
        lno = sfilter(ln, lambda ij: cs2-cs <= ij[0] <= cs2)
        ooo = sfilter(obj, lambda ij: cs2-cs <= ij[0] <= cs2)
        gi = fill(gi, c, shift(lno, lnloc))
        go = fill(go, c, shift(ooo, objloc) | shift(lno, lnloc))
    mf = choice((identity, dmirror, cmirror, hmirror, vmirror, rot90, rot180, rot270))
    gi = mf(gi)
    go = mf(go)
    return {'input': gi, 'output': go}


def generate_c8b7cc0f(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (6, 30))
    w = unifint(diff_lb, diff_ub, (6, 30))
    oh = unifint(diff_lb, diff_ub, (5, h-1))
    ow = unifint(diff_lb, diff_ub, (5, w-1))
    loci = randint(0, h-oh)
    locj = randint(0, w-ow)
    loc = (loci, locj)
    bx = box({loc, add(loc, (oh-1, ow-1))})
    bgc, bxc, noisec = sample(interval(0, 10, 1), 3)
    gi = canvas(bgc, (h, w))
    gi = fill(gi, bxc, bx)
    ncells = randint(0, 9)
    locs = sample(totuple(delta(bx)), ncells)
    ofc = asindices(gi) - backdrop(bx)
    namt = unifint(diff_lb, diff_ub, (0, len(ofc)//3))
    noise = sample(totuple(ofc), namt)
    gi = fill(gi, noisec, set(locs) | set(noise))
    go = repeat(noisec, ncells) + repeat(bgc, 9-ncells)
    go = (go[:3], go[3:6], go[6:])
    return {'input': gi, 'output': go}


def generate_c92b942c(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (2, 10))
    w = unifint(diff_lb, diff_ub, (2, 10))
    copts = difference(interval(0, 10, 1), (1, 3))
    bgc = choice(copts)
    remc = remove(bgc, copts)
    nc = unifint(diff_lb, diff_ub, (1, len(remc)))
    remc = sample(remc, nc)
    gi = canvas(bgc, (h, w))
    ncells = unifint(diff_lb, diff_ub, (1, (h*w)//2-1))
    inds = asindices(gi)
    locs = set()
    for k in range(ncells):
        if len(inds) == 0:
            break
        ij = choice(totuple(inds))
        inds = difference(inds, hfrontier((ij[0]-1, 0)))
        inds = difference(inds, hfrontier((ij[0]+1, 0)))
        locs.add(ij)
    obj = {(choice(remc), ij) for ij in locs}
    gi = paint(gi, obj)
    go = hconcat(hconcat(gi, gi), gi)
    go = vconcat(vconcat(go, go), go)
    ofc = ofcolor(go, bgc)
    res = asindices(go) - ofc
    go = fill(go, 3, shift(res, (-1, -1)) & ofc)
    go = fill(go, 3, shift(res, (1, 1)) & ofc)
    go = fill(go, 1, mapply(hfrontier, res) & ofc)
    return {'input': gi, 'output': go}


def generate_cb227835(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (3, 30))
    w = unifint(diff_lb, diff_ub, (3, 30))
    copts = remove(3, interval(0, 10, 1))
    bgc = choice(copts)
    remc = remove(bgc, copts)
    c1 = choice(remc)
    c2 = choice(remc)
    gi = canvas(bgc, (h, w))
    oh = unifint(diff_lb, diff_ub, (3, min(h, w)))
    ow = unifint(diff_lb, diff_ub, (3, oh-1))
    loci = randint(0, h-oh)
    locj = randint(0, w-ow)
    loc = (loci, locj)
    loc2 = add(loc, (oh-1, ow-1))
    gi = fill(gi, c1, {loc})
    gi = fill(gi, c2, {loc2})
    ln1 = connect(loc, add(loc, (oh-ow, 0)))
    ln2 = shoot(loc, UNITY)
    ln3 = connect(loc2, add(loc2, (-oh+ow, 0)))
    ln4 = shoot(loc2, NEG_UNITY)
    lns = ln1 | ln2 | ln3 | ln4
    bd = backdrop({loc, loc2})
    go = underfill(gi, 3, lns & bd)
    mf = choice((identity, rot90, rot180, rot270, dmirror, hmirror, cmirror, vmirror))
    gi = mf(gi)
    go = mf(go)
    return {'input': gi, 'output': go}


def generate_ccd554ac(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (2, 5))
    w = unifint(diff_lb, diff_ub, (2, 5))
    gi = canvas(-1, (h, w))
    nc = unifint(diff_lb, diff_ub, (1, 10))
    cols = sample(interval(0, 10, 1), nc)
    inds = asindices(gi)
    obj = {(choice(cols), ij) for ij in inds}
    gi = paint(gi, obj)
    go = identity(gi)
    for k in range(w-1):
        go = hconcat(go, gi)
    gix = identity(go)
    for k in range(h-1):
        go = vconcat(go, gix)
    return {'input': gi, 'output': go}


def generate_ce039d91(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (3, 30))
    w = unifint(diff_lb, diff_ub, (3, 15))
    copts = remove(1, interval(0, 10, 1))
    bgc = choice(copts)
    remc = remove(bgc, copts)
    nc = unifint(diff_lb, diff_ub, (1, len(remc)))
    remc = sample(remc, nc)
    ncells = unifint(diff_lb, diff_ub, (2, h*w-1))
    gi = canvas(bgc, (h, w*2))
    fixloc = (randint(0, h-1), randint(0, w-1))
    fixloc2 = (fixloc[0], 2*w-1-fixloc[1])
    flocs = (fixloc, fixloc2)
    locs = sample(totuple(difference(asindices(gi), flocs)), ncells)
    locs = combine(locs, flocs)
    A = set(locs)
    B = {(i, w+w-1-j) for i, j in A}
    obj = {(choice(remc), ij) for ij in locs}
    gi = paint(gi, obj)
    go = fill(gi, 1, A & B)
    return {'input': gi, 'output': go}


def generate_ce8d95cc(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (3, 30))
    w = unifint(diff_lb, diff_ub, (3, 30))
    bgc = randint(0, 9)
    remc = remove(bgc, interval(0, 10, 1))
    nc = unifint(diff_lb, diff_ub, (1, len(remc)))
    remc = sample(remc, nc)
    nh = unifint(diff_lb, diff_ub, (1, h//3*2))
    nw = unifint(diff_lb, diff_ub, (1, w//3*2))
    icands = interval(1, h-1, 1)
    jcands = interval(1, w-1, 1)
    ilocs = []
    jlocs = []
    for k in range(nh):
        if len(icands) == 0:
            break
        i = choice(icands)
        icands = difference(icands, (i-1, i, i+1))
        ilocs.append(i)
    for k in range(nw):
        if len(jcands) == 0:
            break
        j = choice(jcands)
        jcands = difference(jcands, (j-1, j, j+1))
        jlocs.append(j)
    nh = len(ilocs)
    nw = len(jlocs)
    ilocs = apply(toivec, ilocs)
    jlocs = apply(tojvec, jlocs)
    arr1 = [recolor(choice(remc), hfrontier(ij)) for ij in ilocs]
    arr2 = [recolor(choice(remc), vfrontier(ij)) for ij in jlocs]
    arr = sample(arr1 + arr2, nh+nw)
    gi = canvas(bgc, (h, w))
    for ln in arr:
        gi = paint(gi, ln)
    prev = None
    go = []
    for r in gi:
        if r != prev:
            go.append(r)
        prev = r
    go = tuple(go)
    go = dmirror(go)
    go2 = []
    prev = None
    for r in go:
        if r != prev:
            go2.append(r)
        prev = r
    go = dmirror(tuple(go2))
    return {'input': gi, 'output': go}
    

def generate_cfb2ce5a(diff_lb, diff_ub):
    oh = unifint(diff_lb, diff_ub, (2, 14))
    ow = oh
    bgc = randint(0, 9)
    remc = remove(bgc, interval(0, 10, 1))
    c = canvas(bgc, (oh, ow))
    ncells = unifint(diff_lb, diff_ub, (3, (oh*ow)))
    nc = unifint(diff_lb, diff_ub, (2, min(9, ncells-1)))
    locs = sample(totuple(asindices(c)), ncells)
    remc1 = sample(remc, nc)
    remc2 = sample(remc, nc)
    remc3 = sample(remc, nc)
    remc4 = sample(remc, nc)
    locs = set(locs) | {(j, i) for i, j in locs}
    obj1 = {(choice(remc1), ij) for ij in locs}
    obj1 = sfilter(obj1, lambda cij: cij[1][1] <= cij[1][0])
    obj1 = set(obj1) | {(cc, (j, i)) for cc, (i, j) in obj1}
    obj2 = set()
    obj3 = set()
    obj4 = set()
    for c1, c2, c3, c4 in zip(remc1, remc2, remc3, remc4):
        subs = sfilter(obj1, matcher(first, c1))
        obj2 = combine(obj2, recolor(c2, subs))
        obj3 = combine(obj3, recolor(c3, subs))
        obj4 = combine(obj4, recolor(c4, subs))
    obj1i = obj1
    obj2i = {choice(totuple(sfilter(obj2, matcher(first, col)))) for col in palette(obj2)}
    obj3i = {choice(totuple(sfilter(obj3, matcher(first, col)))) for col in palette(obj3)}
    obj4i = {choice(totuple(sfilter(obj4, matcher(first, col)))) for col in palette(obj4)}
    gi1 = paint(c, obj1i)
    go1 = paint(c, obj1)
    gi2 = vmirror(paint(c, obj2i))
    go2 = vmirror(paint(c, obj2))
    gi3 = hmirror(paint(c, obj3i))
    go3 = hmirror(paint(c, obj3))
    gi4 = vmirror(hmirror(paint(c, obj4i)))
    go4 = vmirror(hmirror(paint(c, obj4)))
    gi = vconcat(hconcat(gi1, gi2), hconcat(gi3, gi4))
    go = vconcat(hconcat(go1, go2), hconcat(go3, go4))
    cc = canvas(bgc, (2*oh+2, 2*ow+2))
    gi = paint(cc, shift(asobject(gi), (1, 1)))
    go = paint(cc, shift(asobject(go), (1, 1)))
    mf = choice((identity, rot90, rot180, rot270))
    gi = mf(gi)
    go = mf(go)
    return {'input': gi, 'output': go}

    
def generate_d19f7514(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (2, 15))
    w = unifint(diff_lb, diff_ub, (2, 30))
    copts = remove(4, interval(0, 10, 1))
    c1, c2, bgc = sample(copts, 3)
    c = canvas(bgc, (h, w))
    n1 = randint(1, h*w-1)
    n2 = randint(1, h*w-1)
    locs = totuple(asindices(c))
    l1 = sample(locs, n1)
    l2 = sample(locs, n2)
    th = fill(c, c1, l1)
    bh = fill(c, c2, l2)
    gi = vconcat(th, bh)
    go = fill(c, 4, combine(l1, l2))
    return {'input': gi, 'output': go}


def generate_d304284e(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (5, 30))
    w = unifint(diff_lb, diff_ub, (5, 30))
    oh = unifint(diff_lb, diff_ub, (1, h//3))
    ow = unifint(diff_lb, diff_ub, (1, w//3))
    loci = randint(0, h//2-oh)
    locj = randint(0, w//3)
    loc = (loci, locj)
    bnds = asindices(canvas(-1, (oh, ow)))
    ncells = randint(oh+ow-1, oh*ow)
    copts = remove(6, interval(0, 10, 1))
    bgc = choice(copts)
    remc = remove(bgc, copts)
    nc = unifint(diff_lb, diff_ub, (1, len(remc)))
    remc = sample(remc, nc)
    obj = sample(totuple(bnds), ncells)
    obj = normalize(obj)
    oh, ow = shape(obj)
    obj = {(choice(remc), ij) for ij in obj}
    obj = shift(obj, loc)
    gi = canvas(bgc, (h, w))
    go = canvas(bgc, (h, w))
    for i, j in enumerate(range(0, w, ow+1)):
        if i == 0:
            gi = paint(gi, shift(obj, (0, j)))
        go = paint(go, shift(obj, (0, j)))
        if i % 3 == 2:
            for ii in range(0, h, oh+1):
                go = fill(go, 6, shift(obj, (ii, j)))
    return {'input': gi, 'output': go}


def generate_d37a1ef5(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (7, 30))
    w = unifint(diff_lb, diff_ub, (7, 30))
    bgc, bxc = sample(interval(0, 10, 1), 2)
    remc = difference(interval(0, 10, 1), (bgc, bxc))
    nc = unifint(diff_lb, diff_ub, (1, len(remc)))
    remc = sample(remc, nc)
    gi = canvas(bgc, (h, w))
    oh = unifint(diff_lb, diff_ub, (4, h-1))
    ow = unifint(diff_lb, diff_ub, (4, w-1))
    oh2 = randint(1, oh-3)
    ow2 = randint(1, ow-3)
    loci = randint(0, h-oh)
    locj = randint(0, w-ow)
    loci2 = randint(loci+1, loci+oh-oh2-1)
    locj2 = randint(locj+1, locj+ow-ow2-1)
    loc = (loci, locj)
    loc2 = (loci2, locj2)
    bx = box({loc, add(loc, (oh-1, ow-1))})
    bx2 = box({loc2, add(loc2, (oh2-1, ow2-1))})
    gi = fill(gi, bxc, bx)
    noise = frozenset()
    dlt = backdrop(bx2)
    while shape(noise) != (oh2, ow2):
        noise = insert(choice(totuple(dlt-noise)), noise)
    noise = {(choice(remc), ij) for ij in noise}
    gi = paint(gi, noise)
    go = fill(gi, bxc, backdrop(bx) - dlt)
    return {'input': gi, 'output': go}


def generate_d47aa2ff(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (2, 30))
    w = unifint(diff_lb, diff_ub, (2, 14))
    copts = difference(interval(0, 10, 1), (1, 2))
    bgc, barc = sample(copts, 2)
    remc = difference(copts, (bgc, barc))
    nc = unifint(diff_lb, diff_ub, (1, len(remc)))
    remc = sample(remc, nc)
    nlocs = unifint(diff_lb, diff_ub, (1, (h*w)//2-1))
    c = canvas(bgc, (h, w))
    locs = sample(totuple(asindices(c)), nlocs)
    obj = {(choice(remc), ij) for ij in locs}
    sloc = choice(totuple(obj))
    rlocs = remove(sloc, obj)
    nl = randint(0, nlocs-1)
    nr = randint(0, nlocs-1)
    l = insert(sloc, set(sample(totuple(rlocs), nl)))
    r = insert(sloc, set(sample(totuple(rlocs), nr)))
    lh = paint(c, l)
    rh = paint(c, r)
    br = canvas(barc, (h, 1))
    gi = hconcat(hconcat(lh, br), rh)
    go = paint(c, l | r)
    go = fill(go, 1, r - l)
    go = fill(go, 2, l - r)
    return {'input': gi, 'output': go}


def generate_d492a647(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (7, 30))
    w = unifint(diff_lb, diff_ub, (7, 30))
    bgc, indic, noisec = sample(interval(0, 10, 1), 3)
    gi = canvas(noisec, (h, w))
    loci = randint(2, h-3)
    locj = randint(2, w-3)
    sp = (loci, locj)
    bgcnamt = unifint(diff_lb, diff_ub, ((h*w)//4, (h*w)//4*3))
    noise = sample(totuple(asindices(gi)), bgcnamt)
    gi = fill(gi, bgc, noise)
    saff = neighbors(sp)
    for k in range(randint(0, (min(h, w)-3)//2)):
        saff = combine(saff, outbox(saff))
    gi = fill(gi, bgc, saff)
    gi = fill(gi, indic, {sp})
    ofc = ofcolor(gi, bgc)
    res = sfilter(ofc, lambda ij: (ij[0] - loci) % 2 == 0 and (ij[1] - locj) % 2 == 0)
    go = fill(gi, indic, res)
    return {'input': gi, 'output': go}


def generate_d4b1c2b1(diff_lb, diff_ub):
    nc = unifint(diff_lb, diff_ub, (2, 9))
    h = unifint(diff_lb, diff_ub, (3, 30//nc))
    w = unifint(diff_lb, diff_ub, (3, 30//nc))
    cols = sample(interval(0, 10, 1), nc)
    gi = canvas(-1, (h, w))
    cells = list(asindices(gi))
    obj = {(co, ij) for co, ij in zip(cols, cells[:nc])} | {(choice(cols), ij) for ij in cells[nc:]}
    gi = paint(gi, obj)
    go = upscale(gi, nc)
    return {'input': gi, 'output': go}


def generate_d5c634a2(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (4, 30))
    w = unifint(diff_lb, diff_ub, (6, 30))
    copts = difference(interval(0, 10, 1), (1, 3))
    bgc = choice(copts)
    remc = remove(bgc, copts)
    nc = unifint(diff_lb, diff_ub, (1, len(remc)))
    remc = sample(remc, nc)
    nb = randint(1, 4)
    ng = randint(1, 4)
    gi = canvas(bgc, (h, w))
    nbs = 0
    ngs = 0
    inds = asindices(gi)
    tr = 0
    maxtr = 5 * nb + ng
    while tr < maxtr and (nbs < nb and ngs < ng):
        tr += 1
        oh = randint(2, h//2)
        ow = randint(3, w//2)
        loci = randint(0, h-oh)
        locj = randint(0, w-ow)
        xx = randint(locj+1, locj+ow-2)
        vl = connect((loci, xx), (loci+oh-1, xx))
        col1 = 1
        hl1 = connect((loci, locj), (loci, locj+ow-1))
        col2 = 3
        hl2 = connect((loci+oh-1, locj), (loci+oh-1, locj+ow-1))
        opts = []
        if ngs < ng:
            opts.append((col1, hl1))
        if nbs < nb:
            opts.append((col2, hl2))
        col, hl = choice(opts)
        fobj = hl | vl
        if fobj.issubset(inds):
            if col == 1:
                nbs += 1
            else:
                ngs += 1
            inds = inds - (fobj | mapply(dneighbors, fobj))
            gi = fill(gi, choice(remc), fobj)
    locs = [(0, 0), (2, 0), (0, 2), (2, 2)]
    blocs = locs[:nbs]
    glocs = locs[:ngs]
    ls = fill(canvas(bgc, (3, 3)), 3, glocs)
    rs = fill(canvas(bgc, (3, 3)), 1, blocs)
    go = hconcat(ls, rs)
    return {'input': gi, 'output': go}


def generate_d94c3b52(diff_lb, diff_ub):
    nh = unifint(diff_lb, diff_ub, (3, 9))
    nw = unifint(diff_lb, diff_ub, (3, 9))
    oh = unifint(diff_lb, diff_ub, (2, 29//nh-1))
    ow = unifint(diff_lb, diff_ub, (2, 29//nw-1))
    h = nh * (oh+1) + 1
    w = nw * (ow+1) + 1
    copts = remove(7, interval(0, 10, 1))
    bgc, indic, otherc = sample(copts, 3)
    gi = canvas(bgc, (h, w))
    go = canvas(bgc, (h, w))
    bnds = asindices(canvas(-1, (oh, ow)))
    obj = {choice(totuple(bnds))}
    nc = randint(oh+ow-1, oh*ow)
    for k in range(nc-1):
        obj.add(choice(totuple((bnds-obj)&mapply(neighbors, obj))))
    while shape(obj) != (oh, ow):
        obj.add(choice(totuple((bnds-obj)&mapply(neighbors, obj))))
    iis = randint(0, nh-1)
    jjs = randint(0, nw-1)
    while nh == nw == 3 and iis == jjs == 1:
        iis = randint(0, nh-1)
        jjs = randint(0, nw-1)
    othc = (vfrontier((iis, jjs)) | hfrontier((iis, jjs))) - backdrop(outbox({(iis, jjs)}))
    oth = choice(totuple(asindices(canvas(-1, (nh, nw))) & othc))
    srcos = dict()
    otheros = dict()
    for ii, i in enumerate(range(1, h, oh+1)):
        for jj, j in enumerate(range(1, w, ow+1)):
            if (ii, jj) in {(iis, jjs), oth} or choice([False]*8+[True]):
                objx = obj
            else:
                objx = {choice(totuple(bnds))}
                nc = randint(oh+ow-1, oh*ow)
                for k in range(nc-1):
                    objx.add(choice(totuple((bnds-objx)&mapply(neighbors, objx))))
            if (ii, jj) == (iis, jjs):
                icol = indic
            else:
                icol = otherc
            ocol = otherc
            if objx == obj:
                ocol = indic
            if objx == obj:
                srcos[(ii, jj)] = shift(objx, (i, j))
            else:
                otheros[(ii, jj)] = shift(objx, (i, j))
            gi = fill(gi, icol, shift(objx, (i, j)))
            go = fill(go, ocol, shift(objx, (i, j)))
    kk = set(srcos.keys())
    lns = mfilter(prapply(connect, kk, kk), fork(either, hline, vline))
    res = merge({v for k, v in otheros.items() if k in lns}) - merge(set(srcos.values()))
    go = fill(go, 7, res)
    return {'input': gi, 'output': go}


def generate_da2b0fe3(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (5, 30))
    w = unifint(diff_lb, diff_ub, (5, 30))
    oh = unifint(diff_lb, diff_ub, (3, h-2))
    ow = unifint(diff_lb, diff_ub, (3, w-2))
    copts = remove(3, interval(0, 10, 1))
    bgc = choice(copts)
    remc = remove(bgc, copts)
    nc = unifint(diff_lb, diff_ub, (1, len(remc)))
    remc = sample(remc, nc)
    loci = randint(1, h-oh-1)
    locj = randint(1, w-ow-1)
    loc = (loci, locj)
    bnds = asindices(canvas(-1, (oh, ow)))
    obj = {choice(totuple(bnds))}
    ncells = randint(oh+ow-1, oh*ow)
    for k in range(ncells-1):
        obj.add(choice(totuple((bnds-obj)&mapply(neighbors, obj))))
    while shape(obj) != (oh, ow):
        obj.add(choice(totuple((bnds-obj)&mapply(neighbors, obj))))
    obj = shift(obj, loc)
    obj = {(choice(remc), ij) for ij in obj}
    gi = canvas(bgc, (h, w))
    gi = paint(gi, obj)
    go = identity(gi)
    loc = choice(totuple(backdrop(inbox(obj))))
    ff = choice((hfrontier, vfrontier))
    ln = ff(loc)
    gi = fill(gi, bgc, ln)
    go = fill(go, 3, ln)
    return {'input': gi, 'output': go}


def generate_dc2aa30b(diff_lb, diff_ub):
    nh = unifint(diff_lb, diff_ub, (2, 5))
    nw = unifint(diff_lb, diff_ub, (2, 5))
    oh = unifint(diff_lb, diff_ub, (nh, 31//nh-1))
    ow = unifint(diff_lb, diff_ub, (nw, 31//nw-1))
    h = nh * (oh+1) - 1
    w = nw * (ow+1) - 1
    copts = remove(1, interval(0, 10, 1))
    bgc = choice(copts)
    remc = remove(bgc, copts)
    c = canvas(1, (oh, ow))
    bnds = asindices(c)
    nnonreds = sorted(sample(interval(0, oh*ow+1, 1), nh*nw))
    nc = unifint(diff_lb, diff_ub, (1, len(remc)))
    remc = sample(remc, nc)
    grids = []
    gi = canvas(bgc, (h, w))
    go = canvas(bgc, (h, w))
    ijob = asindices(canvas(-1, (nh, nw)))
    ijo = sorted(ijob, key=lambda ij: ij[0]*100+ij[1])
    for idx in range(nh*nw):
        nn = nnonreds[idx]
        lcs = sample(totuple(bnds), nn)
        obj = {(choice(remc), ij) for ij in lcs}
        g = paint(c, obj)
        o = asobject(g)
        i, j = ijo[idx]
        grids.append(o)
        o2 = shift(o, (i*(oh+1), j*(ow+1)))
        go = paint(go, o2)
    ijo2 = sample(totuple(ijob), len(ijob))
    for (i, j), o in zip(ijo2, grids):
        o2 = shift(o, (i*(oh+1), j*(ow+1)))
        gi = paint(gi, o2)
    gi = vmirror(gi)
    go = vmirror(go)
    return {'input': gi, 'output': go}


def generate_e0fb7511(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (5, 30))
    w = unifint(diff_lb, diff_ub, (5, 30))
    copts = remove(8, interval(0, 10, 1))
    bgc = choice(copts)
    remc = remove(bgc, copts)
    nc = unifint(diff_lb, diff_ub, (1, len(remc)))
    remc = sample(remc, nc)
    namt = unifint(diff_lb, diff_ub, (0, (h*w)//4))
    if choice((True, False)):
        loc1 = (randint(0, h), randint(0, w-2))
        loc2 = add(loc1, (0, 1))
    else:
        loc1 = (randint(0, h-2), randint(0, w))
        loc2 = add(loc1, (1, 0))
    locs = {loc1, loc2}
    gi = canvas(bgc, (h, w))
    locs = combine(locs, sample(totuple(asindices(gi)), namt))
    noise = {(choice(remc), ij) for ij in locs}
    gi = paint(gi, noise)
    res = mfilter(objects(gi, F, F, T), lambda o: size(o) > 1)
    go = fill(gi, 8, res)
    return {'input': gi, 'output': go}


def generate_e133d23d(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (2, 30))
    w = unifint(diff_lb, diff_ub, (2, 14))
    bgc, barc, c1, c2 = sample(remove(2, interval(0, 10, 1)), 4)
    c = canvas(bgc, (h, w))
    n1 = randint(1, (h*w-1))
    n2 = randint(1, (h*w-1))
    lcs = totuple(asindices(c))
    l1 = sample(lcs, n1)
    l2 = sample(lcs, n2)
    l = fill(c, c1, l1)
    r = fill(c, c2, l2)
    br = canvas(barc, (h, 1))
    gi = hconcat(hconcat(l, br), r)
    go = fill(c, 2, set(l1) | set(l2))
    return {'input': gi, 'output': go}


def generate_e21a174a(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (6, 30))
    w = unifint(diff_lb, diff_ub, (4, 30))
    nobjs = unifint(diff_lb, diff_ub, (2, (h-2)//2))
    bgc = randint(0, 9)
    remc = remove(bgc, interval(0, 10, 1))
    nc = unifint(diff_lb, diff_ub, (2, len(remc)))
    remc = sample(remc, nc)
    heights = [1 for k in range(nobjs)]
    toadd = unifint(diff_lb, diff_ub, (0, h-nobjs-2))
    for k in range(toadd):
        idx = randint(0, nobjs-1)
        heights[idx] += 1
    widths = [unifint(diff_lb, diff_ub, (2, w-2)) for k in range(nobjs)]
    forb = -1
    objs = []
    for k in range(nobjs):
        oh, ow = heights[k], widths[k]
        bnds = asindices(canvas(-1, (oh, ow)))
        ncells = randint(oh+ow-1, oh*ow)
        obj = {choice(totuple(bnds))}
        for k2 in range(ncells-1):
            obj.add(choice(totuple((bnds-obj)&mapply(neighbors, obj))))
        while shape(obj) != (oh, ow):
            obj.add(choice(totuple((bnds-obj)&mapply(neighbors, obj))))
        col = choice(remove(forb, remc))
        objs.append(recolor(col, obj))
        forb = col
    iloc = randint(0, h-sum(heights))
    iloc2 = iloc
    gi = canvas(bgc, (h, w))
    go = canvas(bgc, (h, w))
    jlocs = []
    for o in objs:
        oh, ow = shape(o)
        locj = randint(0, w-ow)
        jlocs.append(locj)
        gi = paint(gi, shift(o, (iloc, locj)))
        iloc += oh
    for (o, jloc) in zip(objs[::-1], jlocs[::-1]):
        oh, ow = shape(o)
        go = paint(go, shift(o, (iloc2, jloc)))
        iloc2 += oh
    return {'input': gi, 'output': go}


def generate_e345f17b(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (2, 30))
    w = unifint(diff_lb, diff_ub, (2, 15))
    copts = remove(4, interval(0, 10, 1))
    bgc, c1, c2 = sample(copts, 3)
    c = canvas(bgc, (h, w))
    n1 = randint(1, h*w-1)
    n2 = randint(1, h*w-1)
    lcs = totuple(asindices(c))
    l1 = sample(lcs, n1)
    l2 = sample(lcs, n2)
    lh = fill(c, c1, l1)
    rh = fill(c, c2, l2)
    gi = hconcat(lh, rh)
    go = fill(c, 4, asindices(c) - (set(l1) | set(l2)))
    return {'input': gi, 'output': go}


def generate_e4075551(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (5, 30))
    w = unifint(diff_lb, diff_ub, (5, 30))
    copts = remove(5, interval(0, 10, 1))
    bgc, cc, lc, tc, rc, bc = sample(copts, 6)
    gi = canvas(bgc, (h, w))
    oh = unifint(diff_lb, diff_ub, (5, h))
    ow = unifint(diff_lb, diff_ub, (5, w))
    loci = randint(0, h-oh)
    locj = randint(0, w-ow)
    loc = (loci, locj)
    bx = box({loc, add(loc, (oh-1, ow-1))})
    cp = choice(totuple(delta(bx)))
    gi = fill(gi, cc, {cp})
    go = fill(gi, 5, remove(cp, (hfrontier(cp) | vfrontier(cp)) & delta(bx)))
    topl = connect(ulcorner(bx), urcorner(bx))
    botl = connect(llcorner(bx), lrcorner(bx))
    lefl = connect(add(ulcorner(bx), (1, 0)), add(llcorner(bx), (-1, 0)))
    rigl = connect(add(urcorner(bx), (1, 0)), add(lrcorner(bx), (-1, 0)))
    crns = corners(bx)
    gi = fill(gi, tc, {choice(totuple(topl - crns))})
    gi = fill(gi, bc, {choice(totuple(botl - crns))})
    gi = fill(gi, lc, {choice(totuple(lefl))})
    gi = fill(gi, rc, {choice(totuple(rigl))})
    go = fill(go, tc, topl)
    go = fill(go, bc, botl)
    go = fill(go, lc, lefl)
    go = fill(go, rc, rigl)
    return {'input': gi, 'output': go}


def generate_e41c6fd3(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (3, 30))
    w = unifint(diff_lb, diff_ub, (6, 30))
    copts = remove(8, interval(0, 10, 1))
    bgc = choice(copts)
    remc = remove(bgc, copts)
    oh = unifint(diff_lb, diff_ub, (1, h//3*2))
    nobjs = unifint(diff_lb, diff_ub, (2, w//3))
    objws = [1 for k in range(nobjs)]
    totobjw = unifint(diff_lb, diff_ub, (nobjs, w))
    while sum(objws) < totobjw:
        idx = randint(0, nobjs-1)
        objws[idx] += 1
    spacs = [0 for k in range(nobjs+1)]
    while sum(spacs) + totobjw < w:
        idx = randint(0, len(spacs)-1)
        spacs[idx] += 1
    cols = []
    forb = -1
    for k in range(nobjs):
        col = choice(remove(forb, remc))
        cols.append(col)
        forb = col
    idx = randint(0, nobjs-1)
    cols[idx] = 8
    hlocblue = randint(0, h-oh)
    gi = canvas(bgc, (h, w))
    go = canvas(bgc, (h, w))
    jloc = 0
    for col, ow, lspac in zip(cols, objws, spacs):
        jloc += lspac
        bnds = asindices(canvas(-1, (oh, ow)))
        ncells = randint(oh+ow-1, oh*ow)
        obj = {choice(totuple(bnds))}
        for k in range(ncells-1):
            obj.add(choice(totuple((bnds-obj)&mapply(neighbors, obj))))
        while shape(obj) != (oh, ow):
            obj.add(choice(totuple((bnds-obj)&mapply(neighbors, obj))))
        iloc = randint(0, h-oh)
        if col == 8:
            iloc = hlocblue
        gi = fill(gi, col, shift(obj, (iloc, jloc)))
        go = fill(go, col, shift(obj, (hlocblue, jloc)))
        jloc += ow
    return {'input': gi, 'output': go}


def generate_e57337a4(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (2, 5))
    w = unifint(diff_lb, diff_ub, (2, 5))
    fh = h * 5
    fw = w * 5
    bgc = randint(0, 9)
    remc = remove(bgc, interval(0, 10, 1))
    nc = unifint(diff_lb, diff_ub, (1, len(remc)))
    remc = sample(remc, nc)
    gi = canvas(bgc, (fh, fw))
    go = canvas(bgc, (h, w))
    nlocs = unifint(diff_lb, diff_ub, (1, h*w))
    locs = sample(totuple(asindices(go)), nlocs)
    obj = {(choice(remc), ij) for ij in locs}
    go = paint(go, obj)
    cc = totuple(asindices(canvas(-1, (5, 5))))
    for col, ij in obj:
        loc = multiply(ij, 5)
        loc = add(loc, choice(cc))
        gi = fill(gi, col, {loc})
    return {'input': gi, 'output': go}


def generate_e619ca6e(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (5, 30))
    w = unifint(diff_lb, diff_ub, (5, 30))
    bgc, objc = sample(interval(0, 10, 1), 2)
    gi = canvas(bgc, (h, w))
    go = canvas(bgc, (h, w))
    nobjs = unifint(diff_lb, diff_ub, (1, (h*w)//25))
    succ = 0
    tr = 0
    maxtr = 5 * nobjs
    inds = asindices(gi)
    while tr < maxtr and succ < nobjs:
        oh = randint(1, h//4)
        ow = randint(1, w//4)
        loci = randint(0, h-oh)
        locj = randint(0, w-ow)
        loc = (loci, locj)
        obj = backdrop({loc, add(loc, (oh-1, ow-1))})
        if obj.issubset(inds):
            succ += 1
            inds = inds - (obj | mapply(dneighbors, obj))
            gi = fill(gi, objc, obj)
            for ii, i in enumerate(range(0, h, oh)):
                go = fill(go, objc, shift(obj, (i, ii*ow)))
                go = fill(go, objc, shift(obj, (i, -ii*ow)))
    return {'input': gi, 'output': go}


def generate_e633a9e5(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (1, 28))
    w = unifint(diff_lb, diff_ub, (1, 28))
    numc = unifint(diff_lb, diff_ub, (1, 10))
    cols = sample(interval(0, 10, 1), numc)
    gi = canvas(-1, (h, w))
    inds = asindices(gi)
    obj = {(choice(cols), ij) for ij in inds}
    gi = paint(gi, obj)
    go = canvas(-1, (h+2, w+2))
    for d in ineighbors((0, 0)):
        go = paint(go, shift(obj, add(1, d)))
    for d in dneighbors((0, 0)):
        go = paint(go, shift(obj, add(1, d)))
    go = paint(go, shift(obj, (1, 1)))
    return {'input': gi, 'output': go}


def generate_e74e1818(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (6, 30))
    w = unifint(diff_lb, diff_ub, (4, 30))
    nobjs = unifint(diff_lb, diff_ub, (2, (h-2)//2))
    bgc = randint(0, 9)
    remc = remove(bgc, interval(0, 10, 1))
    nc = unifint(diff_lb, diff_ub, (2, len(remc)))
    remc = sample(remc, nc)
    heights = [1 for k in range(nobjs)]
    toadd = unifint(diff_lb, diff_ub, (0, h-nobjs-2))
    for k in range(toadd):
        idx = randint(0, nobjs-1)
        heights[idx] += 1
    widths = [unifint(diff_lb, diff_ub, (2, w-2)) for k in range(nobjs)]
    forb = -1
    objs = []
    for k in range(nobjs):
        oh, ow = heights[k], widths[k]
        bnds = asindices(canvas(-1, (oh, ow)))
        ncells = randint(oh+ow-1, oh*ow)
        obj = set(sample(totuple(bnds), ncells))
        while len(apply(first, obj)) < oh:
            obj.add(choice(totuple((bnds-obj)&mapply(neighbors, obj))))
        col = choice(remove(forb, remc))
        objs.append(recolor(col, obj))
        forb = col
    iloc = randint(0, h-sum(heights))
    gi = canvas(bgc, (h, w))
    go = canvas(bgc, (h, w))
    jlocs = []
    for o in objs:
        oh, ow = shape(o)
        locj = randint(0, w-ow)
        jlocs.append(locj)
        op = shift(o, (iloc, locj))
        gi = paint(gi, op)
        go = paint(go, hmirror(op))
        iloc += oh
    return {'input': gi, 'output': go}


def generate_e7639916(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (4, 30))
    w = unifint(diff_lb, diff_ub, (4, 30))
    nobjs = unifint(diff_lb, diff_ub, (1, min(8, (h*w)//16)))
    copts = remove(1, interval(0, 10, 1))
    bgc = choice(copts)
    remc = remove(bgc, copts)
    cols = sample(remc, nobjs)
    tr = 0
    maxtr = 5 * nobjs
    succ = 0
    gi = canvas(bgc, (h, w))
    go = canvas(bgc, (h, w))
    inds = asindices(gi)
    while tr < maxtr and succ < nobjs:
        tr += 1
        oh = unifint(diff_lb, diff_ub, (3, h))
        ow = unifint(diff_lb, diff_ub, (3, w))
        loci = randint(0, h-oh)
        locj = randint(0, w-ow)
        loc = (loci, locj)
        bx = box({loc, add(loc, (oh-1, ow-1))})
        if bx.issubset(inds):
            col = cols[succ]
            succ += 1
            inds = inds - bx
            crns = corners(bx)
            c1 = choice(totuple(crns))
            opts = bx - (hfrontier(c1) | vfrontier(c1))
            c4 = argmax(crns, lambda cc: manhattan({cc}, {c1}))
            p1 = remove(c4, hfrontier(c4) & opts)
            p2 = remove(c4, vfrontier(c4) & opts)
            c2 = choice(totuple(p1))
            c3 = choice(totuple(p2))
            gi = fill(gi, col, {c1, c2, c3})
            go = fill(go, 1, bx)
            go = fill(go, col, {c1, c2, c3})
    return {'input': gi, 'output': go}


def generate_e7a25a18(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (5, 30))
    w = unifint(diff_lb, diff_ub, (5, 30))
    oh = unifint(diff_lb, diff_ub, (4, h)) // 2 * 2
    ow = unifint(diff_lb, diff_ub, (4, w)) // 2 * 2
    bgc, ringc, c1, c2, c3, c4 = sample(interval(0, 10, 1), 6)
    gi = canvas(bgc, (h, w))
    loci = randint(0, h-oh)
    locj = randint(0, w-ow)
    loc = (loci, locj)
    bx = box({loc, add(loc, (oh-1, ow-1))})
    gi = fill(gi, ringc, bx)
    loci2 = randint(loci+1, loci+oh-3)
    locj2 = randint(locj+1, locj+ow-3)
    o1 = sfilter(delta(bx), lambda ij: ij[0] <= loci2 and ij[1] <= locj2)
    o2 = sfilter(delta(bx), lambda ij: ij[0] <= loci2 and ij[1] > locj2)
    o3 = sfilter(delta(bx), lambda ij: ij[0] > loci2 and ij[1] <= locj2)
    o4 = sfilter(delta(bx), lambda ij: ij[0] > loci2 and ij[1] > locj2)
    o1 = sample(totuple(o1), randint(1, randint(1, len(o1))))
    o2 = sample(totuple(o2), randint(1, randint(1, len(o2))))
    o3 = sample(totuple(o3), randint(1, randint(1, len(o3))))
    o4 = sample(totuple(o4), randint(1, randint(1, len(o4))))
    gi = fill(gi, c1, o1)
    gi = fill(gi, c2, o2)
    gi = fill(gi, c3, o3)
    gi = fill(gi, c4, o4)
    go1 = canvas(c1, (oh//2, ow//2))
    go2 = canvas(c2, (oh//2, ow//2))
    go3 = canvas(c3, (oh//2, ow//2))
    go4 = canvas(c4, (oh//2, ow//2))
    go = vconcat(hconcat(go1, go2), hconcat(go3, go4))
    go = fill(go, ringc, normalize(bx))
    rf = choice((identity, rot90, rot180, rot270))
    gi = rf(gi)
    go = rf(go)
    return {'input': gi, 'output': go}


def generate_e7dd8335(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (5, 30))
    w = unifint(diff_lb, diff_ub, (5, 30))
    nobjs = unifint(diff_lb, diff_ub, (1, (h*w)//25))
    copts = difference(interval(0, 10, 1), (1, 2))
    bgc = choice(copts)
    remc = remove(bgc, copts)
    nc = unifint(diff_lb, diff_ub, (1, len(remc)))
    remc = sample(remc, nc)
    tr = 0
    succ = 0
    maxtr = 5 * nobjs
    gi = canvas(bgc, (h, w))
    go = canvas(bgc, (h, w))
    inds = asindices(gi)
    while tr < maxtr and succ < nobjs:
        tr += 1
        oh = randint(2, h-1) // 2 * 2
        ow = randint(2, w-1)
        bnds = asindices(canvas(-1, (oh, ow)))
        obj = {(choice(totuple(bnds)))}
        ncells = randint(oh+ow-1, oh*ow)
        for k in range(ncells-1):
            obj.add(choice(totuple((bnds-obj)&mapply(neighbors, obj))))
        while height(obj) % 2 == 1:
            obj.add(choice(totuple((bnds-obj)&mapply(neighbors, obj))))
        obj = normalize(obj)
        loci = randint(0, h-oh)
        locj = randint(0, w-ow)
        loc = (loci, locj)
        obj = shift(obj, loc)
        oh, ow = shape(obj)
        if obj.issubset(inds):
            succ += 1
            inds = inds - (obj | mapply(neighbors, obj))
            objc = {(choice(remc), ij) for ij in obj}
            gi = paint(gi, objc)
            th = sfilter(obj, lambda ij: ij[0] < loci + oh//2)
            go = fill(go, 2, obj)
            go = fill(go, 1, th)
    return {'input': gi, 'output': go}


def generate_e99362f0(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (2, 14))
    w = unifint(diff_lb, diff_ub, (2, 14))
    bgc, linc, c1, c2, c3, c4 = sample(interval(0, 10, 1), 6)
    c = canvas(bgc, (h, w))
    n1 = randint(1, h*w-1)
    n2 = randint(1, h*w-1)
    n3 = randint(1, h*w-1)
    n4 = randint(1, h*w-1)
    locs = totuple(asindices(c))
    l1 = sample(locs, n1)
    l2 = sample(locs, n2)
    l3 = sample(locs, n3)
    l4 = sample(locs, n4)
    o1 = recolor(c1, shift(l1, (0, 0)))
    o2 = recolor(c2, shift(l2, (0, w+1)))
    o3 = recolor(c3, shift(l3, (h+1, 0)))
    o4 = recolor(c4, shift(l4, (h+1, w+1)))
    gi = canvas(bgc, (h*2+1, w*2+1))
    cp = (h, w)
    gi = fill(gi, linc, hfrontier(cp) | vfrontier(cp))
    gi = paint(gi, o1)
    gi = paint(gi, o2)
    gi = paint(gi, o3)
    gi = paint(gi, o4)
    go = paint(paint(paint(paint(c, shift(o3, (-h-1, 0))), shift(o2, (0, -w-1))), o1), shift(o4, (-h-1, -w-1)))
    return {'input': gi, 'output': go}


def generate_e9ac8c9e(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (5, 30))
    w = unifint(diff_lb, diff_ub, (5, 30))
    bgc = randint(0, 9)
    remc = remove(bgc, interval(0, 10, 1))
    nc = unifint(diff_lb, diff_ub, (2, len(remc)))
    remc = sample(remc, nc)
    nobjs = unifint(diff_lb, diff_ub, (1, (h*w)//25))
    tr = 0
    succ = 0
    maxtr = 5 * nobjs
    gi = canvas(bgc, (h, w))
    go = canvas(bgc, (h, w))
    inds = asindices(gi)
    while tr < maxtr and succ < nobjs:
        tr += 1
        oh = randint(1, (h-2)//2)*2
        ow = randint(1, (w-2)//2)*2
        loci = randint(1, h-oh-1)
        locj = randint(1, w-ow-1)
        loc = (loci, locj)
        bd = backdrop({loc, add(loc, (oh-1, ow-1))})
        crns = corners(outbox(bd))
        fobj = bd | crns
        if fobj.issubset(inds):
            succ += 1
            inds = inds - (fobj | mapply(neighbors, fobj))
            indicc = choice(remc)
            c1, c2, c3, c4 = [choice(remove(indicc, remc)) for k in range(4)]
            gi = fill(gi, indicc, bd)
            gi = fill(gi, c1, {ulcorner(crns)})
            gi = fill(gi, c2, {urcorner(crns)})
            gi = fill(gi, c3, {llcorner(crns)})
            gi = fill(gi, c4, {lrcorner(crns)})
            th = sfilter(bd, lambda ij: ij[0] < loci + oh//2)
            bh = sfilter(bd, lambda ij: ij[0] >= loci + oh//2)
            lh = sfilter(bd, lambda ij: ij[1] < locj + ow//2)
            rh = sfilter(bd, lambda ij: ij[1] >= locj + ow//2)
            go = fill(go, c1, th & lh)
            go = fill(go, c2, th & rh)
            go = fill(go, c3, bh & lh)
            go = fill(go, c4, bh & rh)
    return {'input': gi, 'output': go}


def generate_e9c9d9a1(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (6, 30))
    w = unifint(diff_lb, diff_ub, (6, 30))
    copts = difference(interval(0, 10, 1), (1, 2, 4, 7, 8))
    bgc = choice(copts)
    gi = canvas(bgc, (h, w))
    remc = remove(bgc, copts)
    nc = unifint(diff_lb, diff_ub, (1, len(remc)))
    remc = sample(remc, nc)
    ni = unifint(diff_lb, diff_ub, (2, h//3))
    nj = unifint(diff_lb, diff_ub, (2, w//3))
    icands = interval(1, h-1, 1)
    jcands = interval(1, w-1, 1)
    ilocs = []
    for k in range(ni):
        if len(icands) == 0:
            break
        i = choice(icands)
        ilocs.append(i)
        icands = difference(icands, (i-1, i, i+1))
    jlocs = []
    for k in range(nj):
        if len(jcands) == 0:
            break
        j = choice(jcands)
        jlocs.append(j)
        jcands = difference(jcands, (j-1, j, j+1))
    objs = []
    for i in ilocs:
        col = choice(remc)
        objs.append(recolor(col, hfrontier((i, 0))))
    for j in jlocs:
        col = choice(remc)
        objs.append(recolor(col, vfrontier((0, j))))
    objs = sample(objs, len(objs))
    for o in objs:
        gi = paint(gi, o)
    objx = colorfilter(objects(gi, T, F, F), bgc)
    ro = extract(objx, matcher(ulcorner, (0, 0)))
    bo = extract(objx, matcher(llcorner, (h-1, 0)))
    yo = extract(objx, matcher(urcorner, (0, w-1)))
    lbo = extract(objx, matcher(lrcorner, (h-1, w-1)))
    go = fill(gi, 2, ro)
    go = fill(go, 1, bo)
    go = fill(go, 4, yo)
    go = fill(go, 8, lbo)
    mobjs = mfilter(objx, compose(flip, rbind(bordering, gi)))
    go = fill(go, 7, mobjs)
    return {'input': gi, 'output': go}


def generate_ea9794b1(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (2, 15))
    w = unifint(diff_lb, diff_ub, (2, 15))
    bgc, linc, c1, c2, c3, c4 = sample(interval(0, 10, 1), 6)
    c = canvas(bgc, (h, w))
    n1 = randint(1, h*w-1)
    n2 = randint(1, h*w-1)
    n3 = randint(1, h*w-1)
    n4 = randint(1, h*w-1)
    locs = totuple(asindices(c))
    l1 = sample(locs, n1)
    l2 = sample(locs, n2)
    l3 = sample(locs, n3)
    l4 = sample(locs, n4)
    o1 = recolor(c1, shift(l1, (0, 0)))
    o2 = recolor(c2, shift(l2, (0, w)))
    o3 = recolor(c3, shift(l3, (h, 0)))
    o4 = recolor(c4, shift(l4, (h, w)))
    gi = canvas(bgc, (h*2, w*2))
    gi = paint(gi, o1)
    gi = paint(gi, o2)
    gi = paint(gi, o3)
    gi = paint(gi, o4)
    o2 = shift(o2, (0, -w))
    o3 = shift(o3, (-h, 0))
    o4 = shift(o4, (-h, -w))
    go = paint(paint(paint(paint(c, o1), o4), o3), o2)
    return {'input': gi, 'output': go}


def generate_ecaa0ec1(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (5, 30))
    w = unifint(diff_lb, diff_ub, (5, 30))
    d = unifint(diff_lb, diff_ub, (2, min(h, w)-3))
    oh, ow = d, d
    copts = interval(0, 10, 1)
    bgc, indic = sample(copts, 2)
    remc = difference(copts, (bgc, indic))
    nc = unifint(diff_lb, diff_ub, (2, len(remc)))
    remc = sample(remc, nc)
    bnds = asindices(canvas(-1, (oh, ow)))
    nc = randint(oh+ow-1, oh*ow)
    obj = {choice(totuple(bnds))}
    for k in range(nc-1):
        obj.add(choice(totuple((bnds-obj)&mapply(dneighbors, obj))))
    while shape(obj) != (oh, ow):
        obj.add(choice(totuple((bnds-obj)&mapply(dneighbors, obj))))
    obj = {(choice(remc), ij) for ij in obj}
    loci = randint(2, h-oh-1)
    locj = randint(2, w-ow-1)
    loc = (loci, locj)
    indics1 = {add(loc, (-2, -2)), add(loc, (-2, 0)), add(loc, (0, -2))}
    indic2, rf = choice((
        (add(loc, (oh, ow)), rot180),
        (add(loc, (oh, -1)), rot90),
        (add(loc, (-1, ow)), rot270)
    ))
    obj = shift(obj, loc)
    gi = canvas(bgc, (h, w))
    go = canvas(bgc, (h, w))
    gi = paint(gi, obj)
    gi = fill(gi, indic, insert(indic2, indics1))
    sg = subgrid(obj, gi)
    sg2 = rf(sg)
    sgo = shift(asobject(sg2), loc)
    go = paint(go, sgo)
    go = fill(go, indic, {center(indics1)})
    return {'input': gi, 'output': go}


def generate_ed98d772(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (1, 15))
    w = h
    nc = unifint(diff_lb, diff_ub, (1, 10))
    cols = sample(interval(0, 10, 1), nc)
    gi = canvas(-1, (h, w))
    obj = {(choice(cols), ij) for ij in asindices(gi)}
    gi = paint(gi, obj)
    go = vconcat(hconcat(gi, rot270(gi)), hconcat(rot180(gi), rot90(gi)))
    return {'input': gi, 'output': go}

    
def generate_f0afb749(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (2, 15))
    w = unifint(diff_lb, diff_ub, (2, 15))
    copts = remove(1, interval(0, 10, 1))
    bgc = choice(copts)
    remc = remove(bgc, copts)
    nc = unifint(diff_lb, diff_ub, (1, len(remc)))
    remc = sample(remc, nc)
    nobjs = unifint(diff_lb, diff_ub, (1, (h*w)//15))
    tr = 0
    succ = 0
    maxtr = 5 * nobjs
    gi = canvas(bgc, (h, w))
    go = canvas(bgc, (h*2, w*2))
    inds = asindices(go)
    finds = asindices(go)
    while tr < maxtr and succ < nobjs:
        tr += 1
        oh = randint(1, h//2)
        ow = randint(1, w//2)
        loci = randint(0, h-oh)
        locj = randint(0, w-ow)
        loc = (loci, locj)
        bd = backdrop({loc, add(loc, (oh-1, ow-1))})
        bd2 = backdrop({double(loc), add(double(loc), (oh*2-1, ow*2-1))})
        ln1 = shoot(decrement(ulcorner(bd2)), (-1, -1)) & finds
        ln2 = shoot(increment(lrcorner(bd2)), (1, 1)) & finds
        fobj = bd2 | ln1 | ln2
        if fobj.issubset(inds):
            succ += 1
            inds = inds - (fobj | mapply(dneighbors, fobj))
            col = choice(remc)
            gi = fill(gi, col, bd)
            go = fill(go, col, bd2)
            go = fill(go, 1, ln1 | ln2)
    return {'input': gi, 'output': go}


def generate_f3cdc58f(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (4, 30))
    w = unifint(diff_lb, diff_ub, (5, 30))
    copts = difference(interval(0, 10, 1), (1, 2, 3, 4))
    bgc = choice(copts)
    ncells = [unifint(diff_lb, diff_ub, (1, h)) for k in range(4)]
    gi = canvas(bgc, (h, w))
    go = canvas(bgc, (h, w))
    inds = asindices(gi)
    for idx, c in enumerate(ncells):
        locs = sample(totuple(inds), c)
        inds = difference(inds, locs)
        gi = fill(gi, idx+1, locs)
        go = fill(go, idx+1, connect((h-1, idx), (h-c, idx)))
    return {'input': gi, 'output': go}


def generate_f3e62deb(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (3, 30))
    w = unifint(diff_lb, diff_ub, (3, 30))
    copts = difference(interval(0, 10, 1), (3, 4, 6, 8))
    bgc = choice(copts)
    gi = canvas(bgc, (h, w))
    remc = remove(bgc, copts)
    ncc = unifint(diff_lb, diff_ub, (1, len(remc)))
    remc = sample(remc, ncc)
    indicc = choice((3, 4, 6, 8))
    oh = unifint(diff_lb, diff_ub, (1, h//2))
    ow = unifint(diff_lb, diff_ub, (1, w//2))
    bnds = asindices(canvas(-1, (oh, ow)))
    nc = randint(oh+ow-1, oh*ow)
    obj = {(choice(totuple(bnds)))}
    for k in range(nc-1):
        obj.add(choice(totuple((bnds-obj)&mapply(neighbors, obj))))
    obj = normalize(obj)
    oh, ow = shape(obj)
    loci = randint(1, h-oh-1)
    locj = randint(1, w-ow-1)
    loc = (loci, locj)
    obj = list(shift(obj, loc))
    cll = totuple(insert(indicc, frozenset(remc)))
    obj = {(indicc, obj[0])} | {(choice(cll), ij) for ij in obj[1:]}
    gi = paint(gi, obj)
    if indicc == 6:
        obj = shift(obj, (-uppermost(obj), 0))
    if indicc == 3:
        obj = shift(obj, (0, -leftmost(obj)))
    if indicc == 8:
        obj = shift(obj, (0, w-1-rightmost(obj)))
    if indicc == 4:
        obj = shift(obj, (h-1-lowermost(obj), 0))
    go = canvas(bgc, (h, w))
    go = paint(go, obj)
    return {'input': gi, 'output': go}


def generate_f45f5ca7(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (4, 30))
    w = unifint(diff_lb, diff_ub, (4, 30))
    copts = difference(interval(0, 10, 1), (2, 3, 4, 8))
    bgc = choice(copts)
    gi = canvas(bgc, (h, w))
    go = canvas(bgc, (h, w))
    noccs = unifint(diff_lb, diff_ub, (1, (h*w)//2-1))
    tr = 0
    succ = 0
    maxtr = 5 * noccs
    iinds = asindices(gi)
    oinds = asindices(go)
    while tr < maxtr and succ < noccs:
        tr += 1
        if len(iinds) == 0:
            break
        loc = choice(totuple(iinds))
        col = choice((2, 3, 4, 8))
        oi = {loc}
        ofsg = {2: 2, 3: 4, 4: 3, 8: 1}
        oo = {add(loc, (0, ofsg[col]))}
        if oo.issubset(oinds):
            succ += 1
            iinds = iinds - oi
            oinds = oinds - oo
            gi = fill(gi, col, oi)
            go = fill(go, col, oo)
    return {'input': gi, 'output': go}


def generate_f5c89df1(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (5, 30))
    w = unifint(diff_lb, diff_ub, (5, 30))
    copts = difference(interval(0, 10, 1), (2, 3))
    bgc, objc = sample(copts, 2)
    gi = canvas(bgc, (h, w))
    oh = unifint(diff_lb, diff_ub, (2, h//2))
    ow = unifint(diff_lb, diff_ub, (2, w//2))
    bnds = asindices(canvas(-1, (oh, ow)))
    nc = randint(oh+ow-1, oh*ow)
    obj = {(choice(totuple(bnds)))}
    for k in range(nc-1):
        obj.add(choice(totuple((bnds-obj)&mapply(neighbors, obj))))
    obj = normalize(obj)
    oh, ow = shape(obj)
    loci = randint(0, h-oh)
    locj = randint(0, w-ow)
    loc = (loci, locj)
    obj = shift(obj, loc)
    gi = fill(gi, objc, obj)
    go = canvas(bgc, (h, w))
    refp = choice(totuple(asindices(gi) & (mapply(neighbors, obj) - obj)))
    gi = fill(gi, 3, {refp})
    ofc = ofcolor(gi, bgc)
    noth = unifint(diff_lb, diff_ub, (1, max(1, len(ofc)//(2*len(obj)))))
    oths = sample(totuple(ofc), noth)
    gi = fill(gi, 2, oths)
    objn = shift(obj, invert(refp))
    res = mapply(lbind(shift, objn), frozenset(oths))
    go = fill(go, objc, res)
    return {'input': gi, 'output': go}


def generate_fc754716(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (3, 30))
    w = unifint(diff_lb, diff_ub, (3, 30))
    lc, mc = sample(interval(0, 10, 1), 2)
    gi = canvas(mc, (h, w))
    go = canvas(mc, (h, w))
    go = fill(go, lc, box(asindices(go)))
    nc = randint(1, (h*w)//2-1)
    locs = sample(totuple(asindices(gi)), nc)
    gi = fill(gi, lc, locs)
    return {'input': gi, 'output': go}


def generate_fe9372f3(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (4, 30))
    w = unifint(diff_lb, diff_ub, (4, 30))
    copts = difference(interval(0, 10, 1), (1, 4, 8))
    bgc, indic = sample(copts, 2)
    gi = canvas(bgc, (h, w))
    loci = randint(1, h-2)
    locj = randint(1, w-2)
    loc = (loci, locj)
    crs = insert(loc, dneighbors(loc))
    lblns = hfrontier(loc) | vfrontier(loc)
    dblns = mapply(lbind(shoot, loc), ineighbors(ORIGIN))
    gi = fill(gi, indic, crs)
    go = fill(gi, 1, dblns - crs)
    go = fill(go, 8, lblns - crs)
    res = sfilter(lblns, lambda ij: manhattan({ij}, {loc}) % 3 == 1)
    go = fill(go, 4, res - crs)
    return {'input': gi, 'output': go}


def generate_d2acf2cb(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (5, 30))
    w = unifint(diff_lb, diff_ub, (5, 30))
    copts = difference(interval(0, 10, 1), (5, 7, 8, 0))
    fgc, dotc = sample(copts, 2)
    sp1, sp2 = sample((0, 1), 2)
    nilocs = unifint(diff_lb, diff_ub, (sp1, h//3))
    njlocs = unifint(diff_lb, diff_ub, (sp2, w//3))
    ilocs = sorted(sample(interval(1, h-1, 1), nilocs))
    jlocs = sorted(sample(interval(1, w-1, 1), njlocs))
    gi = canvas(0, (h, w))
    namt = randint((h*w)//4, (h*w)//4*3)
    noise = frozenset(sample(totuple(asindices(gi)), namt))
    fixp = (randint(1, h-2), randint(1, w-2))
    noise = insert(fixp, noise)
    gi = fill(gi, fgc, noise)
    for i in ilocs:
        gi = fill(gi, dotc, {(i, 0), (i, w-1)})
    for j in jlocs:
        gi = fill(gi, dotc, {(0, j), (h-1, j)})
    ofbgc = ofcolor(gi, 0)
    offgc = ofcolor(gi, fgc)
    go = identity(gi)
    for i in ilocs:
        f = hfrontier((i, 0))
        gi = fill(gi, 8, f & ofbgc)
        gi = fill(gi, 7, f & offgc)
    for j in jlocs:
        f = vfrontier((0, j))
        gi = fill(gi, 8, f & ofbgc)
        gi = fill(gi, 7, f & offgc)
    if choice((True, False)):
        gi, go = go, gi
    return {'input': gi, 'output': go}


def generate_60a26a3e(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (7, 30))
    w = unifint(diff_lb, diff_ub, (7, 30))
    copts = remove(1, interval(0, 10, 1))
    bgc = choice(copts)
    remc = remove(bgc, copts)
    nc = unifint(diff_lb, diff_ub, (1, len(remc)))
    remc = sample(remc, nc)
    gi = canvas(bgc, (h, w))
    if choice((True, False)):
        i = randint(1, h-2)
        i1, i2 = i, i
        j1 = randint(1, w-6)
        j2 = randint(j1+4, w-2)
    else:
        j = randint(1, w-2)
        j1, j2 = j, j
        i1 = randint(1, h-6)
        i2 = randint(i1+4, h-2)
    pts = {(i1, j1), (i2, j2)}
    for pt in pts:
        col = choice(remc)
        gi = fill(gi, col, dneighbors(pt))
    noccs = unifint(diff_lb, diff_ub, (0, (h*w)//20))
    tr = 0
    succ = 0
    maxtr = 5 * noccs
    inds = ofcolor(gi, bgc) - mapply(neighbors, mapply(dneighbors, pts))
    while tr < maxtr and succ < noccs:
        tr += 1
        loci = randint(1, h-2)
        locj = randint(1, w-2)
        loc = (loci, locj)
        crs = dneighbors(loc)
        fobj = insert(loc, crs)
        if fobj.issubset(inds):
            succ += 1
            inds = inds - (fobj | mapply(neighbors, fobj))
            col = choice(remc)
            gi = fill(gi, col, crs)
            pts.add(loc)
    res = prapply(connect, pts, pts)
    res = mfilter(res, fork(either, hline, vline))
    res = (res - pts) & ofcolor(gi, bgc)
    go = fill(gi, 1, res)
    return {'input': gi, 'output': go}


def generate_2072aba6(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (2, 15))
    w = unifint(diff_lb, diff_ub, (2, 15))
    copts = difference(interval(0, 10, 1), (5, 1, 2))
    nc = unifint(diff_lb, diff_ub, (1, len(copts)))
    remc = sample(copts, nc)
    nnong = randint(1, h*w-1)
    gi = canvas(5, (h, w))
    locs = sample(totuple(asindices(gi)), nnong)
    obj = {(choice(remc), ij) for ij in locs}
    gi = paint(gi, obj)
    go = upscale(gi, 2)
    xx = recolor(1, {ORIGIN, UNITY}) | recolor(2, {DOWN, RIGHT})
    for ij in asindices(gi) - set(locs):
        go = paint(go, shift(xx, double(ij)))
    return {'input': gi, 'output': go}


def generate_ed74f2f2(diff_lb, diff_ub):
    mpr = (
        (1, connect((0, 0), (0, 2)) | connect((0, 1), (2, 1))),
        (2, frozenset({(0, 0), (2, 2)}) | connect((0, 1), (2, 1))),
        (3, frozenset({(0, 2), (2, 0)}) | connect((0, 1), (2, 1)))
    )
    col, shp = choice(mpr)
    h = unifint(diff_lb, diff_ub, (5, 30))
    w = unifint(diff_lb, diff_ub, (5, 30))
    loci = randint(0, h-3)
    locj = randint(0, w-3)
    loc = (loci, locj)
    copts = difference(interval(0, 10, 1), (1, 2, 3))
    bgc, indic = sample(copts, 2)
    remc = remove(bgc, copts)
    nc = unifint(diff_lb, diff_ub, (1, len(remc)))
    remc = sample(remc, nc)
    gi = canvas(bgc, (h, w))
    locp = shift(shp, loc)
    gi = fill(gi, indic, locp)
    inds = asindices(gi) - (locp | mapply(neighbors, locp))
    obj = {choice(totuple(inds))}
    ncells = unifint(diff_lb, diff_ub, (1, len(inds)//5))
    for k in range(ncells-1):
        obj.add(choice(totuple((inds-obj)&mapply(neighbors, obj))))
    obj = {(choice(remc), ij) for ij in obj}
    gi = paint(gi, obj)
    obj2 = normalize(obj)
    go = canvas(bgc, shape(obj))
    go = fill(go, col, obj2)
    return {'input': gi, 'output': go}


def generate_e69241bd(diff_lb, diff_ub):
    while True:
        h = unifint(diff_lb, diff_ub, (4, 30))
        w = unifint(diff_lb, diff_ub, (4, 30))
        copts = interval(1, 10, 1)
        fgc = choice(copts)
        remc = remove(fgc, copts)
        gi = canvas(0, (h, w))
        n = randint((h*w)//4, (h*w)//4*3)
        locs = sample(totuple(asindices(gi)), n)
        gi = fill(gi, fgc, locs)
        objs = colorfilter(objects(gi, T, F, F), 0)
        ocands = sfilter(objs, lambda o: size(o) > 1)
        if len(ocands) == 0:
            continue
        nobjs = unifint(diff_lb, diff_ub, (1, min(8, len(ocands))))
        cols = sample(remc, nobjs)
        objsx = sample(totuple(ocands), nobjs)
        go = identity(gi)
        for col, obj in zip(cols, objsx):
            sp = choice(totuple(obj))
            gi = fill(gi, col, {sp})
            go = fill(go, col, obj)
        break
    return {'input': gi, 'output': go}


def generate_e5c44e8f(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (4, 30))
    w = unifint(diff_lb, diff_ub, (4, 30))
    bgc, fgc = sample(remove(3, interval(0, 10, 1)), 2)
    loci = randint(1, h-2)
    locj = randint(1, w-2)
    loc = (loci, locj)
    gi = canvas(bgc, (h, w))
    gi = fill(gi, 3, {loc})
    go = canvas(bgc, (h, w))
    namt = unifint(diff_lb, diff_ub, (0, (h*w)//10))
    noise = sample(totuple(ofcolor(gi, bgc)), namt)
    gi = fill(gi, fgc, noise)
    go = fill(go, fgc, noise)
    sp = loc
    ll1 = 2
    ll2 = 2
    mpr = {UP: RIGHT, RIGHT: DOWN, DOWN: LEFT, LEFT: UP}
    direc = UP
    ofcx = ofcolor(go, fgc)
    for k in range(60):
        ll = ll1 if direc in (UP, DOWN) else ll2
        ep = add(sp, multiply(ll, direc))
        ln = connect(sp, ep)
        if len(ln & ofcx) > 0:
            xp = argmin(ofcx & ln, lambda ij: manhattan({ij}, {sp}))
            reml = connect(sp, xp)
            go = fill(go, 3, remove(xp, reml))
            break
        go = fill(go, 3, ln)
        if direc in (UP, DOWN):
            ll1 += 2
        else:
            ll2 += 2
        direc = mpr[direc]
        sp = ep
    return {'input': gi, 'output': go}


def generate_ef26cbf6(diff_lb, diff_ub):
    oh = unifint(diff_lb, diff_ub, (2, 5))
    nh = unifint(diff_lb, diff_ub, (3, 31//(oh+1)))
    ow = unifint(diff_lb, diff_ub, (2, 14))
    h = nh * (oh+1) - 1
    w = ow * 2 + 1
    bgc, linc = sample(interval(0, 10, 1), 2)
    remc = difference(interval(0, 10, 1), (bgc, linc))
    nc = unifint(diff_lb, diff_ub, (2, len(remc)))
    remc = sample(remc, nc)
    gi = canvas(bgc, (h, w))
    gi = fill(gi, linc, vfrontier((0, ow)))
    for i in range(oh, h, oh+1):
        gi = fill(gi, linc, hfrontier((i, 0)))
    bnds = asindices(canvas(-1, (oh, ow)))
    go = identity(gi)
    for k in range(nh):
        c1 = choice(remc)
        remc2 = remove(c1, remc)
        cloc = choice(totuple(bnds))
        j1, j2 = sample((0, ow+1), 2)
        dot = recolor(c1, shift({cloc}, (k*(oh+1), j1)))
        ncells = randint(2, (oh*ow)-2)
        obj = sample(totuple(bnds), ncells)
        obj = {(choice(remc2), ij) for ij in obj}
        obj = shift(obj, (k*(oh+1), j2))
        gi = paint(gi, dot)
        go = paint(go, dot)
        gi = paint(gi, obj)
        go = fill(go, c1, obj)
    if choice((True, False)):
        gi = dmirror(gi)
        go = dmirror(go)
    return {'input': gi, 'output': go}


def generate_fd096ab6(diff_lb, diff_ub):
    while True:
        h = unifint(diff_lb, diff_ub, (6, 30))
        w = unifint(diff_lb, diff_ub, (6, 30))
        bgc, indic = sample(interval(0, 10, 1), 2)
        remc = remove(bgc, interval(0, 10, 1))
        nc = unifint(diff_lb, diff_ub, (1, len(remc)))
        remc = sample(remc, nc)
        gi = canvas(bgc, (h, w))
        oh = unifint(diff_lb, diff_ub, (2, h//3))
        ow = unifint(diff_lb, diff_ub, (2, w//3))
        bnds = asindices(canvas(-1, (oh, ow)))
        ncells = randint(oh+ow-1, oh*ow)
        obj = {(choice(totuple(bnds)))}
        for k in range(ncells-1):
            obj.add(choice(totuple((bnds-obj)&mapply(neighbors, obj))))
        obj = normalize(obj)
        oh, ow = shape(obj)
        loci = randint(0, h-oh)
        locj = randint(0, w-ow)
        loc = (loci, locj)
        objp = shift(obj, loc)
        gi = fill(gi, indic, objp)
        noccs = unifint(diff_lb, diff_ub, (1, (h*w)//(2*oh*ow)))
        tr = 0
        maxtr = 5 * noccs
        succ = 0
        inds = asindices(gi) - (objp | mapply(neighbors, mapply(neighbors, objp)))
        wg = fill(canvas(bgc, shape(obj)), indic, obj)
        go = identity(gi)
        while tr < maxtr and succ < noccs:
            tr += 1
            loci = randint(0, h-oh)
            locj = randint(0, w-ow)
            loc = (loci, locj)
            objp = shift(obj, loc)
            if objp.issubset(inds):
                subss = randint(1, len(objp)-1)
                subs = sample(totuple(objp), subss)
                subswg = fill(canvas(-1, shape(subs)), 0, subs)
                objssubs = colorfilter(objects(subswg, T, T, F), 0)
                ffx = lambda o: mfilter(objssubs, lambda o2: manhattan(o2, o) <= 3)
                if len(apply(ffx, objssubs)) > 1:
                    continue
                if len(occurrences(wg, recolor(indic, normalize(subs)))) > 1:
                    continue
                succ += 1
                inds = inds - (objp | mapply(neighbors, mapply(neighbors, objp)))
                col = choice(remc)
                gi = fill(gi, col, subs)
                go = fill(go, col, objp)
        if succ > 0:
            break
    return {'input': gi, 'output': go}


def generate_fea12743(diff_lb, diff_ub):
    oh = unifint(diff_lb, diff_ub, (3, 5))
    ow = unifint(diff_lb, diff_ub, (3, 5))
    nh = unifint(diff_lb, diff_ub, (2, 29//(oh+1)))
    nw = unifint(diff_lb, diff_ub, (2, 29//(ow+1)))
    copts = difference(interval(0, 10, 1), (3, 8))
    bgc = choice(copts)
    remc = remove(bgc, copts)
    nc = unifint(diff_lb, diff_ub, (1, len(remc)))
    remc = sample(remc, nc)
    fullh = nh * (oh+1) + 1
    fullw = nw * (ow+1) + 1
    gi = canvas(bgc, (fullh, fullw))
    go = canvas(bgc, (fullh, fullw))
    bnds = asindices(canvas(-1, (oh, ow)))
    obj = {choice(totuple(bnds))}
    nc = randint(oh+ow-1, oh*ow-1)
    for k in range(nc-1):
        obj.add(choice(totuple((bnds-obj)&mapply(neighbors, obj))))
    maxno = len(obj) - 1
    ii = randint(0, nh-1)
    jj = randint(0, nw-1)
    for ix, i in enumerate(range(1, fullh, oh+1)):
        for jx, j in enumerate(range(1, fullw, ow+1)):
            col = choice(remc)
            if (ix, jx) == (ii, jj):
                gi = fill(gi, col, shift(obj, (i, j)))
                go = fill(go, 3, shift(obj, (i, j)))
            else:
                obj2 = {choice(totuple(bnds))}
                nc2 = randint(oh+ow-2, maxno)
                for k in range(nc2-1):
                    obj2.add(choice(totuple((bnds-obj2)&mapply(neighbors, obj2))))
                if choice((True, False)):
                    obj2 = obj2 & obj
                gi = fill(gi, col, shift(obj2, (i, j)))
                go = fill(go, 8 if obj2.issubset(obj) else col, shift(obj2, (i, j)))
    return {'input': gi, 'output': go}


def generate_f0df5ff0(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (5, 30))
    w = unifint(diff_lb, diff_ub, (5, 30))
    copts = remove(1, interval(0, 10, 1))
    bgc = choice(copts)
    remc = remove(bgc, copts)
    gi = canvas(bgc, (h, w))
    nbls = unifint(diff_lb, diff_ub, (1, (h*w)//25))
    bls = sample(totuple(asindices(gi)), nbls)
    gi = fill(gi, 1, bls)
    ofc = ofcolor(gi, bgc)
    nc = unifint(diff_lb, diff_ub, (1, len(remc)))
    remc = sample(remc, nc)
    namt = unifint(diff_lb, diff_ub, (0, max(0, len(ofc)//2-1)))
    noise = sample(totuple(ofc), namt)
    noise = {(choice(remc), ij) for ij in noise}
    gi = paint(gi, noise)
    res = mapply(neighbors, frozenset(bls))
    go = fill(gi, 1, res & ofcolor(gi, bgc))
    return {'input': gi, 'output': go}


def generate_ff72ca3e(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (3, 30))
    w = unifint(diff_lb, diff_ub, (3, 30))
    copts = difference(interval(0, 10, 1), (2, 4))
    bgc = choice(copts)
    remc = remove(bgc, copts)
    gi = canvas(bgc, (h, w))
    nc = unifint(diff_lb, diff_ub, (1, len(remc)))
    remc = sample(remc, nc)
    namt = randint(0, (h*w)//30)
    remcs = frozenset(remc)
    ny = unifint(diff_lb, diff_ub, (1, max(1, (h*w)//60)))
    noise = sample(totuple(asindices(gi)), namt)
    noise = {(choice(remc), ij) for ij in noise}
    gi = paint(gi, noise)
    y = sample(totuple(ofcolor(gi, bgc)), ny)
    gi = fill(gi, bgc, mapply(neighbors, set(y)) - set(y))
    gi = fill(gi, 4, y)
    finds = asindices(gi)
    go = identity(gi)
    for yp in y:
        bx = neighbors(yp)
        while True:
            o = toobject(bx, gi)
            p = palette(o)
            if len(p & remcs) > 0:
                break
            if len(bx & finds) == 0:
                break
            go = fill(go, 2, bx)
            bx = outbox(bx)
    go = fill(go, 4, y)
    return {'input': gi, 'output': go}


def generate_cd3c21df(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (5, 30))
    w = unifint(diff_lb, diff_ub, (5, 30))
    nobjs = unifint(diff_lb, diff_ub, (2, (h*w)//25))
    bgc = randint(0, 9)
    remc = remove(bgc, interval(0, 10, 1))
    nc = unifint(diff_lb, diff_ub, (1, len(remc)))
    remc = sample(remc, nc)
    gi = canvas(bgc, (h, w))
    tr = 0
    maxtr = 5 * nobjs
    succ = 0
    inds = asindices(gi)
    seenobjs = []
    allobjs = []
    while tr < maxtr and succ < nobjs:
        tr += 1
        oh = randint(1, h//3)
        ow = randint(1, w//3)
        nce = randint(oh+ow-1, oh*ow)
        bnds = asindices(canvas(-1, (oh, ow)))
        obj = {(choice(totuple(bnds)))}
        for k in range(nce-1):
            obj.add(choice(totuple((bnds-obj)&mapply(neighbors, obj))))
        obji = normalize(obj)
        obj = {(choice(remc), ij) for ij in obji}
        if obj in seenobjs:
            continue
        locs = sfilter(inds, lambda ij: shift(obji, ij).issubset(inds))
        if len(locs) < 2:
            continue
        l1, l2 = sample(totuple(locs), 2)
        o1 = shift(obj, l1)
        o2 = shift(obj, l2)
        fo = o1 | o2
        foi = toindices(fo)
        if foi.issubset(inds) and len(foi) == 2 * len(obj) and manhattan(o1, o2) > 2:
            succ += 1
            inds = inds - (foi | mapply(neighbors, foi))
            gi = paint(gi, fo)
            seenobjs.append(obj)
            allobjs.extend([o1, o2])
    idx = randint(0, len(allobjs)//2-1)*2
    gi = fill(gi, bgc, allobjs[idx])
    go = paint(canvas(bgc, shape(allobjs[idx+1])), normalize(allobjs[idx+1]))
    return {'input': gi, 'output': go}


def generate_ca8de6ea(diff_lb, diff_ub):
    nc = unifint(diff_lb, diff_ub, (1, 10))
    cols = sample(interval(0, 10, 1), nc)
    gi = canvas(-1, (5, 5))
    obj = {(choice(cols), ij) for ij in asindices(gi)}
    gi = paint(gi, obj)
    go = canvas(-1, (3, 3))
    go = fill(go, index(gi, (0, 0)), {(0, 0)})
    go = fill(go, index(gi, (0, 4)), {(0, 2)})
    go = fill(go, index(gi, (4, 4)), {(2, 2)})
    go = fill(go, index(gi, (4, 0)), {(2, 0)})
    go = fill(go, index(gi, (2, 2)), {(1, 1)})
    go = fill(go, index(gi, (1, 1)), {(0, 1)})
    go = fill(go, index(gi, (3, 1)), {(1, 0)})
    go = fill(go, index(gi, (3, 3)), {(2, 1)})
    go = fill(go, index(gi, (1, 3)), {(1, 2)})
    return {'input': gi, 'output': go}


def generate_f21745ec(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (10, 30))
    w = unifint(diff_lb, diff_ub, (10, 30))
    bgc = randint(0, 9)
    remc = remove(bgc, interval(0, 10, 1))
    oh = unifint(diff_lb, diff_ub, (3, h//2-1))
    ow = unifint(diff_lb, diff_ub, (3, w//2-1))
    ginds = asindices(canvas(-1, (oh, ow)))
    bx = box(ginds)
    obj = {e for e in bx}
    ncells = randint(1, (oh-2)*(ow-2))
    for k in range(ncells):
        obj.add(choice(totuple((ginds-obj)&mapply(neighbors, obj))))
    gi = canvas(bgc, (h, w))
    loci = randint(0, h-oh)
    locj = randint(0, w-ow)
    loc = (loci, locj)
    obj = shift(obj, loc)
    gi = fill(gi, remc[0], obj)
    go = identity(gi)
    inds = ofcolor(gi, bgc) - mapply(neighbors, obj)
    noccs = unifint(diff_lb, diff_ub, (1, (h*w)//(oh*ow)))
    tr = 0
    maxtr = 5 * noccs
    succ = 0
    while tr < maxtr and succ < noccs:
        tr += 1
        if choice((True, False)) or succ == 0:
            ohx = unifint(diff_lb, diff_ub, (3, h//2))
            owx = unifint(diff_lb, diff_ub, (3, w//2))
        else:
            ohx, owx = oh, ow
        loci = randint(0, h-ohx)
        locj = randint(0, w-owx)
        loc = (loci, locj)
        bx = box({loc, add(loc, (ohx-1, owx-1))})
        bxbd = backdrop(bx)
        if bxbd.issubset(inds):
            succ += 1
            inds = inds - (bxbd | outbox(bxbd))
            col = choice(remc)
            gi = fill(gi, col, bx)
            if (ohx,  owx) == (oh, ow):
                go = fill(go, col, shift(normalize(obj), loc))
    return {'input': gi, 'output': go}


def generate_f5aa3634(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (5, 30))
    w = unifint(diff_lb, diff_ub, (5, 30))
    nobjs = unifint(diff_lb, diff_ub, (2, (h*w)//25))
    bgc = randint(0, 9)
    remc = remove(bgc, interval(0, 10, 1))
    nc = unifint(diff_lb, diff_ub, (1, len(remc)))
    remc = sample(remc, nc)
    gi = canvas(bgc, (h, w))
    tr = 0
    maxtr = 5 * nobjs
    succ = 0
    inds = asindices(gi)
    seenobjs = []
    gobj = None
    while tr < maxtr and succ < nobjs:
        tr += 1
        oh = randint(1, h//3)
        ow = randint(1, w//3)
        nce = randint(oh+ow-1, oh*ow)
        bnds = asindices(canvas(-1, (oh, ow)))
        obj = {(choice(totuple(bnds)))}
        for k in range(nce-1):
            obj.add(choice(totuple((bnds-obj)&mapply(neighbors, obj))))
        obji = normalize(obj)
        obj = {(choice(remc), ij) for ij in obji}
        if obj in seenobjs:
            continue
        if succ == 0:
            locs = sfilter(inds, lambda ij: shift(obji, ij).issubset(inds))
            if len(locs) < 2:
                continue
            l1, l2 = sample(totuple(locs), 2)
            o1 = shift(obj, l1)
            o2 = shift(obj, l2)
            fo = o1 | o2
            foi = toindices(fo)
            if foi.issubset(inds) and len(foi) == 2 * len(obj) and manhattan(o1, o2) > 2:
                succ += 1
                inds = inds - (foi | mapply(neighbors, foi))
                gi = paint(gi, fo)
                seenobjs.append(obj)
                gobj = normalize(obj)
        else:
            loc = choice(totuple(inds))
            fo = shift(obj, loc)
            foi = toindices(fo)
            if foi.issubset(inds):
                succ += 1
                inds = inds - (foi | mapply(neighbors, foi))
                gi = paint(gi, fo)
                seenobjs.append(obj)
    go = paint(canvas(bgc, shape(gobj)), normalize(gobj))
    return {'input': gi, 'output': go}


def generate_fd4b2b02(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (4, 30))
    w = unifint(diff_lb, diff_ub, (4, 30))
    oh = randint(1, h//4)
    ow = randint(1, w//4)
    loci = randint(0, h-oh)
    locj = randint(0, w-ow)
    loc = (loci, locj)
    copts = difference(interval(0, 10, 1), (3, 6))
    nc = unifint(diff_lb, diff_ub, (1, len(copts)))
    remc = sample(copts, nc)
    gi = canvas(-1, (h, w))
    bgo = {(choice(remc), ij) for ij in asindices(gi)}
    gi = paint(gi, bgo)
    bd = asindices(canvas(-1, (oh, ow)))
    bd = shift(bd, loc)
    gi = fill(gi, 3, bd)
    go = identity(gi)
    for i in range(0, 2*h, oh+ow):
        go = fill(go, 3, shift(bd, (i, i)))
        go = fill(go, 3, shift(bd, (i, -i)))
        go = fill(go, 3, shift(bd, (-i, i)))
        go = fill(go, 3, shift(bd, (-i, -i)))
    for i in range(0, 2*h, oh+ow):
        go = fill(go, 6, shift(shift(dmirror(bd), (oh, ow)), (i, i)))
        go = fill(go, 6, shift(shift(dmirror(bd), (oh, -oh)), (i, -i)))
        go = fill(go, 6, shift(shift(dmirror(bd), (oh, -oh)), (-i, i)))
        go = fill(go, 6, shift(shift(dmirror(bd), (oh, ow)), (-i, -i)))
    if choice((True, False)):
        gi = switch(gi, 3, 6)
        go = switch(go, 3, 6)
    return {'input': gi, 'output': go}


def generate_e88171ec(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (6, 30))
    w = unifint(diff_lb, diff_ub, (6, 30))
    copts = difference(interval(0, 10, 1), (0, 8))
    gi = canvas(0, (h, w))
    namt = randint((h*w)//4, (h*w)//5*4)
    nc = unifint(diff_lb, diff_ub, (1, len(copts)))
    remc = sample(copts, nc)
    noise = sample(totuple(asindices(gi)), namt)
    noise = {(choice(remc), ij) for ij in noise}
    gi = paint(gi, noise)
    oh = randint(3, h//2)
    ow = randint(3, w//2)
    loci = randint(1, h-oh-1)
    locj = randint(1, w-ow-1)
    loc = (loci, locj)
    bd = backdrop({loc, add(loc, (oh-1, ow-1))})
    gi = fill(gi, 0, bd)
    focsc = frozenset()
    for i in range(3, h//2+1):
        for j in range(3, w//2+1):
            obj = asobject(canvas(0, (i, j)))
            occs = occurrences(gi, obj)
            focsc = combine(focsc, apply(lbind(shift, obj), occs))
    vm = valmax(focsc, size)
    res = mapply(compose(backdrop, inbox), sfilter(focsc, matcher(size, vm)))
    go = fill(gi, 8, res)
    return {'input': gi, 'output': go}
    

def generate_9b2a60aa(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (4, 30))
    w = unifint(diff_lb, diff_ub, (8, 30))
    oh = unifint(diff_lb, diff_ub, (2, h//2))
    ow = unifint(diff_lb, diff_ub, (2, w//4))
    bnds = asindices(canvas(-1, (oh, ow)))
    obj = {(choice(totuple(bnds)))}
    nce = randint(oh+ow-1, oh*ow)
    for k in range(nce-1):
        obj.add(choice(totuple((bnds-obj)&mapply(neighbors, obj))))
    obj = normalize(obj)
    oh, ow = shape(obj)
    bgc, indic = sample(interval(0, 10, 1), 2)
    gi = canvas(bgc, (h, w))
    remc = difference(interval(0, 10, 1), (bgc, indic))
    nc = unifint(diff_lb, diff_ub, (1, len(remc)))
    remc = sample(remc, nc)
    nj = unifint(diff_lb, diff_ub, (2, w//(ow+1)))
    jcands = interval(0, w-ow, 1)
    jlocs = []
    for k in range(nj):
        if len(jcands) == 0:
            break
        j = choice(jcands)
        jlocs.append(j)
        jcands = difference(jcands, interval(j-ow-1, j+ow+1, 1))
    jlocs = sorted(jlocs)
    iloc = randint(2, h-oh)
    cols = [indic] + [choice(remc) for k in range(len(jlocs) - 1)]
    jlocsn = [j-jlocs[0]-((ow-1)*jlocs.index(j)) for j in jlocs]
    go = identity(gi)
    jch = choice([j for j, c in zip(jlocs, cols) if cols.count(c) == 1])
    for j, col in zip(jlocs, cols):
        if j == jch:
            gi = fill(gi, col, shift(obj, (iloc, j)))
        go = fill(go, col, shift(obj, (iloc, j)))
    iloc2 = randint(0, iloc-2)
    for j, col in zip(jlocsn, cols):
        gi = fill(gi, col, {(iloc2, j)})
        go = fill(go, col, {(iloc2, j)})
    mf = choice((identity, dmirror, cmirror, hmirror, vmirror, rot90, rot180, rot270))
    gi = mf(gi)
    go = mf(go)
    return {'input': gi, 'output': go}


def generate_f83cb3f6(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (7, 30))
    w = unifint(diff_lb, diff_ub, (7, 30))
    bgc, linc = sample(interval(0, 10, 1), 2)
    gi = canvas(bgc, (h, w))
    loci = randint(3, h-4)
    ln = connect((loci, 0), (loci, w-1))
    nlocs = randint(len(ln)//2+1, len(ln))
    ln = frozenset(sample(totuple(ln), nlocs))
    gi = fill(gi, linc, ln)
    remc = difference(interval(0, 10, 1), (bgc, linc))
    nc = unifint(diff_lb, diff_ub, (1, len(remc)))
    remc = sample(remc, nc)
    go = identity(gi)
    njlocs1 = randint(w//4, w//4*3)
    njlocs2 = randint(w//4, w//4*3)
    jocc = apply(last, ln)
    jlocs1 = sample(interval(0, w, 1), njlocs1)
    jlocs2 = sample(interval(0, w, 1), njlocs2)
    for j in jlocs1:
        nh = randint(1, loci//3)
        ilocs = sample(interval(0, loci, 1), nh)
        col = choice(remc)
        gi = fill(gi, col, {(ii, j) for ii in ilocs})
        if j in jocc:
            go = fill(go, col, {(loci-1, j)})
    for j in jlocs2:
        nh = randint(1, (h-loci-1)//3)
        ilocs = sample(interval(loci+1, h, 1), nh)
        col = choice(remc)
        gi = fill(gi, col, {(ii, j) for ii in ilocs})
        if j in jocc:
            go = fill(go, col, {(loci+1, j)})
    if choice((True, False)):
        gi = dmirror(gi)
        go = dmirror(go)
    return {'input': gi, 'output': go}


def generate_df8cc377(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (6, 30))
    w = unifint(diff_lb, diff_ub, (6, 30))
    bgc = randint(0, 9)
    remc = remove(bgc, interval(0, 10, 1))
    seencounts = []
    gi = canvas(bgc, (h, w))
    go = canvas(bgc, (h, w))
    inds = asindices(gi)
    nobjs = unifint(diff_lb, diff_ub, (1, 4))
    tr = 0
    maxtr = 10 * nobjs
    succ = 0
    noise = dict()
    while tr < maxtr and succ < nobjs:
        tr += 1
        oh = randint(3, h//2)
        ow = randint(3, w//2)
        loci = randint(0, h-oh)
        locj = randint(0, w-ow)
        loc = (loci, locj)
        bx = box({loc, add(loc, (oh-1, ow-1))})
        bxb = backdrop(bx)
        if bxb.issubset(inds):
            ins = sfilter(delta(bx), lambda ij: manhattan({ij}, {increment(loc)}) % 2 == 0)
            nn = len(ins)
            if nn not in seencounts and len(inds-bxb) > sum(seencounts) + nn:
                succ += 1
                seencounts.append(nn)
                inds = inds - bxb
                c1, c2 = sample(remc, 2)
                noise[c2] = nn
                remc = difference(remc, (c1, c2))
                gi = fill(gi, c1, bx)
                go = fill(go, c1, bx)
                go = fill(go, c2, ins)
    ofc = ofcolor(gi, bgc)
    for col, cnt in noise.items():
        subs = sample(totuple(ofc), cnt)
        gi = fill(gi, col, subs)
        ofc = difference(ofc, subs)
    return {'input': gi, 'output': go}


def generate_e7b06bea(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (3, 30))
    w = unifint(diff_lb, diff_ub, (3, 30))
    bgc, indic = sample(interval(0, 10, 1), 2)
    gi = canvas(bgc, (h, w))
    p = randint(1, h//2)
    nc = unifint(diff_lb, diff_ub, (1, min(8, w-2)))
    remc = difference(interval(0, 10, 1), (bgc, indic))
    cols = sample(remc, nc)
    bobj = connect((0, 0), (p-1, 0))
    gi = fill(gi, indic, bobj)
    go = identity(gi)
    for i, c in enumerate(cols[::-1]):
        lc = (0, w-1-i)
        gi  = fill(gi, c, vfrontier(lc))
    obj = frozenset()
    for i, c in enumerate(cols):
        obj = combine(obj, shift(recolor(c, bobj), (i*p, 0)))
    for j in range(0, h, height(obj)):
        obj = combine(obj, shift(obj, (j, 0)))
    go = paint(go, shift(obj, (0, w-nc-1)))
    mf = choice((identity, rot90, rot180, rot270, dmirror, cmirror, vmirror, hmirror))
    gi = mf(gi)
    go = mf(go)
    return {'input': gi, 'output': go}


def generate_9356391f(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (5, 30))
    w = unifint(diff_lb, diff_ub, (5, 30))
    bgc, linc, cenc = sample(interval(0, 10, 1), 3)
    remc = difference(interval(0, 10, 1), (bgc, linc, cenc))
    nc = unifint(diff_lb, diff_ub, (1, len(remc)))
    remc = sample(remc, nc)
    gi = canvas(bgc, (h, w))
    d = unifint(diff_lb, diff_ub, (1, min(h-3, w-1)//2))
    cols = [cenc] + [choice(totuple(insert(bgc, frozenset(remc)))) for k in range(d)]
    while cols.count(bgc) == len(cols)-1:
        cols = [cenc] + [choice(totuple(insert(bgc, frozenset(remc)))) for k in range(d)]
    spi = randint(h-d-1, h-1)
    spj = randint(0, w-1)
    sp = (spi, spj)
    lnloci = randint(1, spi-d-1)
    gi = fill(gi, linc, hfrontier((lnloci, 0)))
    collocj = randint(0, w-len(cols))
    collci = randint(0, lnloci-1)
    for i, c in enumerate(cols):
        gi = fill(gi, c, {(collci, i+collocj)})
    gi = fill(gi, cenc, {sp})
    go = identity(gi)
    bx = initset(sp)
    for c in cols:
        go = fill(go, c, bx)
        bx = outbox(bx)
    mf = choice((identity, rot90, rot180, rot270, dmirror, cmirror, vmirror, hmirror))
    gi = mf(gi)
    go = mf(go)
    return {'input': gi, 'output': go}


def generate_fb791726(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (3, 15))
    w = unifint(diff_lb, diff_ub, (3, 15))
    copts = remove(3, interval(0, 10, 1))
    bgc = choice(copts)
    remc = remove(bgc, copts)
    gi = canvas(bgc, (h, w))
    nc = unifint(diff_lb, diff_ub, (1, len(remc)))
    remc = sample(remc, nc)
    noccs = unifint(diff_lb, diff_ub, (1, h//2))
    noccs = min(noccs, (h*w)//4-1)
    opts = interval(1, h-1, 1)
    ilocs = []
    for k in range(noccs):
        if len(opts) == 0:
            break
        i = choice(opts)
        ilocs.append(i)
        opts = difference(opts, (i-1, i, i+1))
    ilocs = sorted(ilocs)
    jforb = -1
    jlocs = []
    for k in range(len(ilocs)):
        j = choice(remove(jforb, interval(0, w, 1)))
        jlocs.append(j)
        jforb = j
    for i, j in zip(ilocs, jlocs):
        col = choice(remc)
        gi = fill(gi, col, {(i-1, j), (i+1, j)})
    go = canvas(bgc, (h*2, w*2))
    go = paint(go, asobject(gi) | shift(asobject(gi), (h, w)))
    for i in ilocs:
        go = fill(go, 3, hfrontier((i, 0)))
        go = fill(go, 3, hfrontier((i+h, 0)))
    return {'input': gi, 'output': go}


def generate_e9b4f6fc(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (8, 30))
    w = unifint(diff_lb, diff_ub, (8, 30))
    copts = interval(0, 10, 1)
    bgc, indic = sample(copts, 2)
    gi = canvas(bgc, (h, w))
    remc = difference(copts, (bgc, indic))
    nc = unifint(diff_lb, diff_ub, (1, len(remc)//2))
    remc = sample(remc, nc*2)
    cmap = {k: v for k, v in zip(remc[:nc], remc[nc:])}
    cmap[indic] = indic
    oh = unifint(diff_lb, diff_ub, (3, h-5))
    ow = unifint(diff_lb, diff_ub, (3, w-5))
    loci = randint(0, h-oh)
    locj = randint(0, w-ow)
    loc = (loci, locj)
    wg = canvas(indic, (oh, ow))
    ncc = randint(1, oh*ow-1)
    locs = sample(totuple(asindices(wg)), ncc)
    obj = {(choice(remc[:nc]), ij) for ij in locs}
    wg = paint(wg, obj)
    plcd = shift(asobject(wg), loc)
    gi = paint(gi, plcd)
    go = tuple(tuple(cmap[c] for c in r) for r in wg)
    inds = ofcolor(gi, bgc) - outbox(plcd)
    for k, v in cmap.items():
        if k != indic:
            cands = (inds & shift(inds, (0, 1))) | (inds & shift(inds, (1, 0)))
            l1 = choice(totuple(cands))
            l2 = choice(totuple(dneighbors(l1) & cands))
            o = {(k, l1), (v, l2)}
            gi = paint(gi, o)
            inds = inds - backdrop(outbox({l1, l2}))
    return {'input': gi, 'output': go}


def generate_fafd9572(diff_lb, diff_ub):
    while True:
        oh = unifint(diff_lb, diff_ub, (2, 4))
        ow = unifint(diff_lb, diff_ub, (2, 4))
        bnds = asindices(canvas(-1, (oh, ow)))
        nc = unifint(diff_lb, diff_ub, (2, oh*ow-1))
        obj = {(choice(totuple(bnds)))}
        for k in range(nc-1):
            obj.add(choice(totuple((bnds-obj)&mapply(neighbors, obj))))
        obj = normalize(obj)
        oh, ow = shape(obj)
        minh = (oh + 1) * oh - 1
        minw = (ow + 1) * ow - 1
        if choice((True, False)):
            minhf = minh + oh + 1
            minwf = minw
        else:
            minwf = minw + ow + 1
            minhf = minh
        h = unifint(diff_lb, diff_ub, (minhf, 30))
        w = unifint(diff_lb, diff_ub, (minwf, 30))
        bgc = randint(0, 9)
        gi = canvas(bgc, (h, w))
        go = canvas(bgc, (h, w))
        wgi = canvas(bgc, (minh, minw))
        wgo = canvas(bgc, (minh, minw))
        numc = unifint(diff_lb, diff_ub, (2, 9))
        remc = remove(bgc, interval(0, 10, 1))
        remc = sample(remc, numc)
        objl = list(obj)
        objc = {(remc[0], objl[0]), (remc[1], objl[1])} | {(choice(remc), ij) for ij in objl[2:]}
        for c, (i, j) in objc:
            wgi = fill(wgi, choice(remc), shift(obj, (i*(oh+1), j*(ow+1))))
            wgo = fill(wgo, c, shift(obj, (i*(oh+1), j*(ow+1))))
        wgio = asobject(wgi)
        wgoo = asobject(wgo)
        loci = randint(0, h-height(wgio))
        locj = randint(0, w-width(wgio))
        loc = (loci, locj)
        gi = paint(gi, shift(wgio, loc))
        go = paint(go, shift(wgoo, loc))
        objbgc = recolor(bgc, mapply(neighbors, obj) | obj)
        occs = occurrences(gi, objbgc)
        if len(occs) == 0:
            continue
        loc = increment(choice(totuple(occs)))
        gi = paint(gi, shift(objc, loc))
        go = paint(go, shift(objc, loc))
        if gi == go:
            continue
        break
    return {'input': gi, 'output': go}
    

def generate_67b4a34d(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (3, 15))
    w = h
    copts = remove(3, interval(0, 10, 1))
    nc = unifint(diff_lb, diff_ub, (1, len(copts)))
    remc = sample(copts, nc)
    wg = canvas(-1, (h, w))
    inds = asindices(wg)
    obj = {(choice(remc), ij) for ij in inds}
    obj = sfilter(obj, lambda cij: cij[1][0] >= cij[1][1])
    obj = obj | dmirror(obj)
    wg = paint(wg, obj)
    gi = hconcat(wg, vmirror(wg))
    gi = vconcat(gi, hmirror(gi))
    oh = unifint(diff_lb, diff_ub, (1, h))
    ow = unifint(diff_lb, diff_ub, (1, w))
    loci = randint(0, h-oh)
    locj = randint(0, w-ow)
    if choice((True, False)):
        loc = (loci, randint(0, 2*w-ow))
    else:
        loc = (randint(0, 2*h-oh), locj)
    bd = backdrop({loc, add(loc, (oh-1, ow-1))})
    go = subgrid(bd, gi)
    gi = fill(gi, 3, bd)
    mf = choice((identity, rot90, rot180, rot270, dmirror, cmirror, vmirror, hmirror))
    gi = mf(gi)
    go = mf(go)
    return {'input': gi, 'output': go}


def generate_e66aafb8(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (3, 15))
    w = h
    copts = remove(0, interval(0, 10, 1))
    nc = unifint(diff_lb, diff_ub, (1, len(copts)))
    remc = sample(copts, nc)
    wg = canvas(-1, (h, w))
    inds = asindices(wg)
    obj = {(choice(remc), ij) for ij in inds}
    obj = sfilter(obj, lambda cij: cij[1][0] >= cij[1][1])
    obj = obj | dmirror(obj)
    wg = paint(wg, obj)
    gi = hconcat(wg, vmirror(wg))
    gi = vconcat(gi, hmirror(gi))
    oh = unifint(diff_lb, diff_ub, (1, h))
    ow = unifint(diff_lb, diff_ub, (1, w))
    loci = randint(0, h-oh)
    locj = randint(0, w-ow)
    if choice((True, False)):
        loc = (loci, randint(0, 2*w-ow))
    else:
        loc = (randint(0, 2*h-oh), locj)
    bd = backdrop({loc, add(loc, (oh-1, ow-1))})
    go = subgrid(bd, gi)
    gi = fill(gi, 0, bd)
    mf = choice((identity, rot90, rot180, rot270, dmirror, cmirror, vmirror, hmirror))
    gi = mf(gi)
    go = mf(go)
    return {'input': gi, 'output': go}


def generate_f4081712(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (3, 15))
    w = h
    copts = remove(3, interval(0, 10, 1))
    nc = unifint(diff_lb, diff_ub, (1, len(copts)))
    remc = sample(copts, nc)
    wg = canvas(-1, (h, w))
    inds = asindices(wg)
    obj = {(choice(remc), ij) for ij in inds}
    obj = sfilter(obj, lambda cij: cij[1][0] >= cij[1][1])
    obj = obj | dmirror(obj)
    wg = paint(wg, obj)
    gi = hconcat(wg, vmirror(wg))
    gi = vconcat(gi, hmirror(gi))
    oh = unifint(diff_lb, diff_ub, (1, h))
    ow = unifint(diff_lb, diff_ub, (1, w))
    loci = randint(0, h-oh)
    locj = randint(0, w-ow)
    if choice((True, False)):
        loc = (loci, randint(0, 2*w-ow))
    else:
        loc = (randint(0, 2*h-oh), locj)
    bd = backdrop({loc, add(loc, (oh-1, ow-1))})
    go = subgrid(bd, gi)
    gi = fill(gi, 3, bd)
    mf = choice((identity, rot90, rot180, rot270, dmirror, cmirror, vmirror, hmirror))
    gi = mf(gi)
    go = mf(go)
    return {'input': gi, 'output': go}


def generate_95a58926(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (5, 30))
    w = unifint(diff_lb, diff_ub, (5, 30))
    bgc, noisec = sample(interval(0, 10, 1), 2)
    remc = difference(interval(0, 10, 1), (bgc, noisec))
    nc = unifint(diff_lb, diff_ub, (1, len(remc)))
    remc = sample(remc, nc)
    gi = canvas(bgc, (h, w))
    nhf = unifint(diff_lb, diff_ub, (1, h//4))
    nwf = unifint(diff_lb, diff_ub, (1, w//4))
    ilocs = []
    icands = interval(1, h-1, 1)
    for k in range(nhf):
        if len(icands) == 0:
            break
        i = choice(icands)
        ilocs.append(i)
        icands = difference(icands, (i-1, i, i+1))
    jlocs = []
    jcands = interval(1, w-1, 1)
    for k in range(nwf):
        if len(jcands) == 0:
            break
        j = choice(jcands)
        jlocs.append(j)
        jcands = difference(jcands, (j-1, j, j+1))
    for i in ilocs:
        col = choice(remc)
        gi = fill(gi, col, hfrontier((i, 0)))
    for j in jlocs:
        col = choice(remc)
        gi = fill(gi, col, vfrontier((0, j)))
    ofc = ofcolor(gi, bgc)
    namt = unifint(diff_lb, diff_ub, (1, len(ofc)//4))
    noise = sample(totuple(asindices(gi)), namt)
    go = identity(gi)
    gi = fill(gi, noisec, noise)
    go = fill(go, noisec, product(ilocs, jlocs))
    return {'input': gi, 'output': go}


def generate_e2092e0c(diff_lb, diff_ub):
    while True:
        h = unifint(diff_lb, diff_ub, (8, 30))
        w = unifint(diff_lb, diff_ub, (8, 30))
        oh = randint(2, h//3)
        ow = randint(2, w//3)
        bgc, linc = sample(interval(0, 10, 1), 2)
        remc = difference(interval(0, 10, 1), (bgc, linc))
        nc = unifint(diff_lb, diff_ub, (2, (len(remc))))
        remc = sample(remc, nc)
        gi = canvas(bgc, (h, w))
        ncells = randint(1, (oh*ow)-1)
        wg = canvas(-1, (oh, ow))
        obj = sample(totuple(asindices(wg)), ncells)
        obj = {(choice(remc), ij) for ij in obj}
        gi = paint(gi, obj)
        namt = unifint(diff_lb, diff_ub, (1, (h*w-((oh+1)*(ow+1)))//2-1))
        noise = sample(totuple(asindices(gi) - asindices(wg)), namt)
        remc2 = [linc] + remc
        noise = {(choice(remc2), ij) for ij in noise}
        ob = outbox(outbox(asindices(wg))) & toindices(noise)
        gi = paint(gi, noise)
        gi = paint(gi, {(choice(remc), ij) for ij in ob})
        cp = (oh, ow)
        gi = fill(gi, linc, shoot(cp, UP) | shoot(cp, LEFT))
        if choice((True, False)):
            loci = randint(oh+1, h-oh)
            locj = randint(0, w-ow)
        else:
            loci = randint(0, h-oh)
            locj = randint(ow+1, w-ow)
        loc = (loci, locj)
        sgo = asobject(subgrid(asindices(wg), gi))
        gi = paint(gi, shift(sgo, loc))
        occs = occurrences(gi, sgo)
        if len(occs) > 2:
            continue
        res = mapply(lbind(shift, outbox(sgo)), occs)
        go = fill(gi, linc, res)
        mf = choice((identity, rot90, rot180, rot270, dmirror, cmirror, vmirror, hmirror))
        gi = mf(gi)
        go = mf(go)
        break
    return {'input': gi, 'output': go}


def generate_b1fc8b8e(diff_lb, diff_ub):
    while True:
        h = unifint(diff_lb, diff_ub, (6, 30))
        w = unifint(diff_lb, diff_ub, (6, 30))
        bgc = 0
        remc = remove(bgc, interval(0, 10, 1))
        nc = unifint(diff_lb, diff_ub, (1, len(remc)))
        remc = sample(remc, nc)
        oh = randint(1, h//3)
        ow = randint(1, w//3)
        nc = unifint(diff_lb, diff_ub, (1, oh*ow))
        bnds = asindices(canvas(-1, (oh, ow)))
        obji = {choice(totuple(bnds))}
        for k in range(nc-1):
            obji.add(choice(totuple((bnds-obji)&mapply(dneighbors, obji))))
        obji = normalize(obji)
        oh, ow = shape(obji)
        obj = {(choice(remc), ij) for ij in obji}
        gi = canvas(bgc, (h, w))
        loci = randint(0, h-oh)
        locj = randint(0, w-ow)
        loc = (loci, locj)
        gi = paint(gi, shift(obj, loc))
        succ = 1
        for k in range(3):
            ofc = ofcolor(gi, bgc)
            nonbgc = asindices(gi) - ofc
            cands = sfilter(ofc, lambda ij: shift(obji, ij).issubset(ofc))
            cands = sfilter(cands, lambda ij: adjacent(shift(obji, ij), nonbgc))
            if len(cands) == 0:
                break
            loc = choice(totuple(cands))
            gi = paint(gi, shift(obj, loc))
            succ += 1
        if succ < 4:
            continue
        go = canvas(0, (oh+oh+1, ow+ow+1))
        go = paint(go, obj | shift(obj, (0, ow+1)) | shift(obj, (oh+1, 0)) | shift(obj, (oh+1, ow+1)))
        break
    return {'input': gi, 'output': go}


def generate_c97c0139(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (5, 30))
    w = unifint(diff_lb, diff_ub, (5, 30))
    nobjs = unifint(diff_lb, diff_ub, (1, (h*w)//25))
    tr = 0
    succ = 0
    maxtr = 5 * nobjs
    copts = remove(8, interval(0, 10, 1))
    bgc = choice(copts)
    remc = remove(bgc, copts)
    nc = unifint(diff_lb, diff_ub, (1, len(remc)))
    remc = sample(remc, nc)
    gi = canvas(bgc, (h, w))
    go = canvas(bgc, (h, w))
    inds = asindices(gi)
    while tr < maxtr and succ < nobjs:
        tr += 1
        flg = choice((True, False))
        if flg:
            oh = randint(3, h-2)
            ow = 1
        else:
            oh = 1
            ow = randint(3, w-2)
        loci = randint(1, h-oh-1)
        locj = randint(1, w-ow-1)
        loc = (loci, locj)
        lnf = backdrop({loc, add(loc, (oh-1, ow-1))})
        ln = {e for e in lnf}
        if ln.issubset(inds):
            col = choice(remc)
            bl = set()
            vecf = branch(flg, tojvec, toivec)
            cx = 1
            while True:
                ln = ln - corners(ln)
                bl = combine(bl, shift(ln, vecf(cx)) | shift(ln, vecf(-cx)))
                cx += 1
                if len(ln) < 3:
                    break
            if (lnf | bl).issubset(inds):
                succ += 1
                inds = inds - backdrop(outbox(lnf))
                gi = fill(gi, col, lnf)
                go = fill(go, col, lnf)
                go = fill(go, 8, bl)
    return {'input': gi, 'output': go}


def generate_b7999b51(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (5, 30))
    w = unifint(diff_lb, diff_ub, (5, 30))
    bgc = randint(0, 9)
    remc = remove(bgc, interval(0, 10, 1))
    nobjs = unifint(diff_lb, diff_ub, (1, 9))
    cols = sample(remc, nobjs)
    tr = 0
    succ = 0
    maxtr = 5 * nobjs
    hcands = interval(1, h//2+2, 1)
    gi = canvas(bgc, (h, w))
    inds = asindices(gi)
    res = []
    while tr < maxtr and succ < nobjs:
        tr += 1
        if len(hcands) == 0:
            break
        hh = choice(hcands)
        ww = randint(1, w//3*2)
        loci = randint(0, h-hh)
        locj = randint(0, w-ww)
        loc = (loci, locj)
        obj = backdrop({loc, add(loc, (hh-1, ww-1))})
        obji = obj & inds
        if height(obji) == hh:
            hcands = remove(hh, hcands)
            succ += 1
            inds = inds - obji
            col = choice(cols)
            cols = remove(col, cols)
            gi = fill(gi, col, obji)
            res.append((hh, col))
    go = canvas(bgc, (maximum(apply(first, res)), len(res)))
    for i, (hh, col) in enumerate(sorted(res, key=lambda ab: -ab[0])):
        go = fill(go, col, connect((0, i), (hh-1, i)))
    return {'input': gi, 'output': go}


def generate_e872b94a(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (6, 30))
    w = unifint(diff_lb, diff_ub, (6, 30))
    bgc = randint(1, 9)
    remc = remove(bgc, interval(1, 10, 1))
    nc = unifint(diff_lb, diff_ub, (1, len(remc)))
    remc = sample(remc, nc)
    gi = canvas(bgc, (h, w))
    nobjs = unifint(diff_lb, diff_ub, (1, min(30, (h*w)//25)))
    tr = 0
    succ = 0
    maxtr = 5 * nobjs
    inds = asindices(gi)
    while tr < maxtr and succ < nobjs:
        tr += 1
        if len(inds) == 0:
            break
        sp = choice(totuple(inds))
        ncells = unifint(diff_lb, diff_ub, (1, (h*w)//nobjs))
        obj = {sp}
        for k in range(ncells):
            opts = totuple((inds-obj)&mapply(dneighbors, obj))
            if len(opts) == 0:
                break
            obj.add(choice(opts))
        succ += 1
        inds = inds - (obj | mapply(neighbors, obj))
        gi = fill(gi, remc[0], obj)
    objs = colorfilter(objects(gi, T, F, F), remc[0])
    nn = randint(1, len(objs))
    blobjs = sample(totuple(objs), nn)
    remobjs = difference(objs, blobjs)
    for ro in remobjs:
        col = choice(remc)
        gi = fill(gi, col, ro)
    gi = fill(gi, 0, merge(blobjs))
    go = canvas(0, (nn, 1))
    return {'input': gi, 'output': go}


def generate_f9a67cb5(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (5, 30))
    w = unifint(diff_lb, diff_ub, (5, 30))
    bgc, watc, noisec = sample(interval(0, 10, 1), 3)
    j = randint(1, w-2)
    sp = (0, j)
    gi = canvas(bgc, (h, w))
    gi = fill(gi, watc, {sp})
    namt = unifint(diff_lb, diff_ub, (2, (h*w)//3))
    noise = sample(totuple(ofcolor(gi, bgc) - neighbors(sp)), namt)
    gi = fill(gi, noisec, noise)
    go = identity(gi)
    while True:
        occs1 = occurrences(go, {(watc, ORIGIN), (bgc, DOWN)})
        occs2 = occurrences(go, {(watc, ORIGIN), (noisec, DOWN), (bgc, RIGHT)})
        occs3 = occurrences(go, {(watc, RIGHT), (noisec, UNITY), (bgc, ORIGIN)})
        if len(occs1) == 0 and len(occs2) == 0 and len(occs3) == 0:
            break
        go = fill(go, watc, shift(occs1, DOWN) | shift(occs2, RIGHT) | occs3)
    rf = choice((identity, rot90, rot180, rot270))
    gi = rf(gi)
    go = rf(go)
    return {'input': gi, 'output': go}


def generate_e1baa8a4(diff_lb, diff_ub):
    cols = interval(0, 10, 1)
    h = unifint(diff_lb, diff_ub, (2, 15))
    w = unifint(diff_lb, diff_ub, (2, 15))
    nc = unifint(diff_lb, diff_ub, (2, 10))
    gi = canvas(-1, (h, w))
    inds = totuple(asindices(gi))
    colss = sample(cols, nc)
    for ij in inds:
        gi = fill(gi, choice(colss), {ij})
    gi = dmirror(dedupe(dmirror(dedupe(gi))))
    go = tuple(e for e in gi)
    h, w = shape(gi)
    inh = unifint(diff_lb, diff_ub, (h, 30))
    inw = unifint(diff_lb, diff_ub, (w, 30))
    while h < inh or w < inw:
        opts = []
        if h < inh:
            opts.append((h, identity))
        elif w < inw:
            opts.append((w, dmirror))
        dim, mirrf = choice(opts)
        idx = randint(0, dim - 1)
        gi = mirrf(gi)
        gi = gi[:idx+1] + gi[idx:]
        gi = mirrf(gi)
        h, w = shape(gi)
    return {'input': gi, 'output': go}


def generate_f823c43c(diff_lb, diff_ub):
    oh = randint(2, 5)
    ow = randint(2, 5)
    oh2 = randint(1, oh-1)
    ow2 = randint(1, ow-1)
    nh = unifint(diff_lb, diff_ub, (3, 29//oh))
    nw = unifint(diff_lb, diff_ub, (3, 29//ow))
    h = (nh-1) * oh + oh2 + 2
    w = (nw-1) * ow + ow2 + 2
    bgc, fgc, noisec = sample(interval(0, 10, 1), 3)
    gi = canvas(bgc, (h, w))
    obj = asindices(canvas(-1, (oh2, ow2)))
    for i in range(1, h, oh):
        for j in range(1, w, ow):
            gi = fill(gi, fgc, shift(obj, (i, j)))
    go = identity(gi)
    namt = unifint(diff_lb, diff_ub, (1, (h*w)//5))
    noise = sample(totuple(asindices(gi)), namt)
    gi = fill(gi, noisec, noise)
    return {'input': gi, 'output': go}


def generate_c64f1187(diff_lb, diff_ub):
    while True:
        oh = unifint(diff_lb, diff_ub, (2, 5))
        ow = unifint(diff_lb, diff_ub, (2, 5))
        nh = unifint(diff_lb, diff_ub, (2, (30-oh-1)//(oh+1)))
        nw = unifint(diff_lb, diff_ub, (2, (30-ow-1)//(ow+1)))
        bgc, sqc, indic = sample(interval(0, 10, 1), 3)
        remc = difference(interval(0, 10, 1), (bgc, sqc, indic))
        nc = unifint(diff_lb, diff_ub, (1, len(remc)))
        remc = sample(remc, nc)
        wgh = (oh+1)*nh-1
        wgw = (ow+1)*nw-1
        wg = canvas(bgc, (wgh, wgw))
        sq = asindices(canvas(-1, (oh, ow)))
        flocs = set()
        for i in range(0, wgh, oh+1):
            for j in range(0, wgw, ow+1):
                wg = fill(wg, sqc, shift(sq, (i, j)))
                flocs.add((i, j))
        go = wg
        h = unifint(diff_lb, diff_ub, (wgh+oh+oh+1, 30))
        w = unifint(diff_lb, diff_ub, (wgw+ow+ow+1, 30))
        gi = canvas(bgc, (h, w))
        wgo = asobject(wg)
        loci = randint(oh+1, h-wgh)
        locj = randint(ow+1, w-wgw)
        loc = (loci, locj)
        plcd = shift(wgo, loc)
        gi = paint(gi, plcd)
        inds = asindices(gi) - backdrop(outbox(plcd))
        res = []
        for col in remc:
            occs = occurrences(gi, recolor(bgc, sq))
            if len(occs) == 0:
                break
            locx = choice(totuple(occs))
            obj = {choice(totuple(sq))}
            ncells = randint(oh+ow-1, oh*ow)
            for k in range(ncells-1):
                obj.add(choice(totuple((sq-obj)&mapply(neighbors, obj))))
            while shape(obj) != (oh, ow):
                obj.add(choice(totuple((sq-obj)&mapply(neighbors, obj))))
            plcd = shift(obj, locx)
            cands = (mapply(neighbors, plcd) - plcd) & inds
            if len(cands) == 0:
                break
            anch = choice(totuple(cands))
            blck = insert(anch, plcd)
            if blck.issubset(inds):
                inds = inds - (blck | mapply(neighbors, blck))
                gi = fill(gi, indic, shift(obj, locx))
                gi = fill(gi, col, {anch})
                res.append((col, obj))
        if len(res) == 0:
            continue
        nl = unifint(diff_lb, diff_ub, (1, len(flocs)))
        lcs = sample(totuple(flocs), nl)
        for ij in lcs:
            c, o = choice(res)
            ofsi = randint(0, oh-1)
            ofsj = randint(0, ow-1)
            ofs = (ofsi, ofsj)
            pti = add(add(ij, loc), ofs)
            gi = fill(gi, c, {pti})
            go = fill(go, c, shift(o, ij))
        go = replace(go, sqc, bgc)
        break
    return {'input': gi, 'output': go}


def generate_dc2e9a9d(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (9, 30))
    w = unifint(diff_lb, diff_ub, (9, 30))
    copts = difference(interval(0, 10, 1), (1, 8))
    bgc = choice(copts)
    remc = remove(bgc, copts)
    nobjs = unifint(diff_lb, diff_ub, (1, (h*w)//30))
    tr = 0
    succ = 0
    maxtr = 5 * nobjs
    gi = canvas(bgc, (h, w))
    go = canvas(bgc, (h, w))
    nc = unifint(diff_lb, diff_ub, (1, len(remc)))
    remc = sample(remc, nc)
    inds = asindices(gi)
    while tr < maxtr and succ < nobjs:
        tr += 1
        oh = randint(3, (h-3)//2)
        ow = randint(3, (w-3)//2)
        bx = box({(0, 0), (oh-1, ow-1)})
        if choice((True, False)):
            col = 1
            loci = randint(0, h-oh)
            locj = randint(1, w-ow-ow-2)
            ofs = (0, ow+2)
            mf = vmirror
            dt = lambda bx: add(choice(totuple(sfilter(bx, lambda ij: ij[1] == leftmost(bx)) - corners(bx))), (0, -1))
        else:
            col = 8
            loci = randint(1, h-oh-oh-2)
            locj = randint(0, w-ow)
            ofs = (oh+2, 0)
            mf = hmirror
            dt = lambda bx: add(choice(totuple(sfilter(bx, lambda ij: ij[0] == uppermost(bx)) - corners(bx))), (-1, 0))
        loc = (loci, locj)
        o1 = shift(bx, loc)
        dtx = dt(o1)
        o1 = insert(dtx, o1)
        o2 = shift(mf(o1), ofs)
        o = o1 | o2
        if o.issubset(inds):
            succ += 1
            inds = inds - (o | mapply(neighbors, o))
            c = choice(remc)
            o1, o2 = sample((o1, o2), 2)
            gi = fill(gi, c, o1)
            go = fill(go, c, o1)
            go = fill(go, col, o2)
    return {'input': gi, 'output': go}


def generate_94be5b80(diff_lb, diff_ub):
    oh = unifint(diff_lb, diff_ub, (2, 5))
    ow = unifint(diff_lb, diff_ub, (2, 10))
    nh = unifint(diff_lb, diff_ub, (2, min(9, 30//(oh+2))))
    w = unifint(diff_lb, diff_ub, (max(nh, ow)+1, max(nh+1, ow+ow//2)))
    h = unifint(diff_lb, diff_ub, (oh*nh+3, 30))
    bgc = randint(0, 9)
    remc = remove(bgc, interval(0, 10, 1))
    bnds = asindices(canvas(-1, (oh, ow)))
    ncells = randint(oh+ow-1, oh*ow)
    obj = {choice(totuple(bnds))}
    for k in range(ncells-1):
        obj.add(choice(totuple((bnds-obj)&mapply(neighbors, obj))))
    while shape(obj) != (oh, ow):
        obj.add(choice(totuple((bnds-obj)&mapply(neighbors, obj))))
    loci = randint(0, h-nh*oh)
    locj = randint(0, w-ow)
    loc = (loci, locj)
    cols = sample(remc, nh)
    gi = canvas(bgc, (h, w))
    go = canvas(bgc, (h, w))
    plcd = shift(obj, loc)
    rems = []
    for i, c in enumerate(cols):
        plcdds = shift(plcd, (i*oh, 0))
        go = fill(go, c, plcdds)
        gi = fill(gi, c, plcdds)
        rems.append(plcdds)
    clocj = randint(0, w-nh)
    if loci > 1:
        cloci1 = randint(0, loci-2)
        cloci2 = randint(0, loci-2)
    else:
        cloci1 = randint(loci+oh*nh+1, h-1)
        cloci2 = randint(loci+oh*nh+1, h-1)
    sp = (cloci1, clocj)
    ep = (cloci2, clocj)
    ln = connect(sp, ep)
    for i, c in enumerate(cols):
        gi = fill(gi, c, shift(ln, (0, i)))
    ntooc = unifint(diff_lb, diff_ub, (1, len(rems)-1))
    tooc = merge(frozenset(sample(rems, ntooc)))
    gi = fill(gi, bgc, tooc)
    return {'input': gi, 'output': go}


def generate_7d18a6fb(diff_lb, diff_ub):
    while True:
        oh = randint(2, 5)
        ow = randint(2, 5)
        nh = unifint(diff_lb, diff_ub, (1, 30//(2*oh)))
        nw = unifint(diff_lb, diff_ub, (1, 30//(2*ow)))
        bgc, sqc = sample(interval(0, 10, 1), 2)
        remc = difference(interval(0, 10, 1), (bgc, sqc))
        wg = canvas(sqc, (nh*oh+nh-1, nw*ow+nw-1))
        go = canvas(bgc, (nh*oh+nh-1, nw*ow+nw-1))
        loccands = asindices(canvas(-1, (nh, nw)))
        nobjs = unifint(diff_lb, diff_ub, (1, min(8, nh*nw)))
        locs = sample(totuple(loccands), nobjs)
        cols = sample(remc, nobjs)
        bd = asindices(canvas(-1, (oh, ow)))
        objs = []
        for k in range(nobjs):
            obj = {choice(totuple(bd))}
            nc = randint(oh+ow-1, oh*ow-1)
            for k in range(nc-1):
                obj.add(choice(totuple((bd-obj)&mapply(neighbors, obj))))
            while shape(obj) != (oh, ow):
                obj.add(choice(totuple((bd-obj)&mapply(neighbors, obj))))
            objs.append(obj)
        for c, (i, j), o in zip(cols, locs, objs):
            ii = i * (oh+1) + randint(0, oh-1)
            jj = j * (ow+1) + randint(0, ow-1)
            wg = fill(wg, c, {(ii, jj)})
            go = fill(go, c, shift(o, (i*(oh+1), j*(ow+1))))
        wgo = asobject(wg)
        h = unifint(diff_lb, diff_ub, (height(wg)*2, 30))
        w = unifint(diff_lb, diff_ub, (width(wg)*2, 30))
        gi = canvas(bgc, (h, w))
        loci = randint(0, h-height(wgo))
        locj = randint(0, w-width(wgo))
        loc = (loci, locj)
        wgop = shift(wgo, loc)
        gi = paint(gi, wgop)
        succ = 0
        for c, o in zip(cols, objs):
            cands = occurrences(gi, recolor(bgc, o))
            if len(cands) == 0:
                gi = replace(gi, c, sqc)
                go = replace(go, c, bgc)
                continue
            lc = choice(totuple(cands))
            pc = shift(o, lc)
            if len(mapply(dneighbors, toindices(pc)) & toindices(wgop)) > 0:
                gi = replace(gi, c, sqc)
                go = replace(go, c, bgc)
                continue
            gi = fill(gi, c, pc)
            succ += 1
        if succ > 0:
            break
    return {'input': gi, 'output': go}


def generate_94133066(diff_lb, diff_ub):
    oh = unifint(diff_lb, diff_ub, (5, 14))
    ow = unifint(diff_lb, diff_ub, (5, 14))
    h = unifint(diff_lb, diff_ub, (2*max(oh, ow)+1, 30))
    w = unifint(diff_lb, diff_ub, (max(oh, ow)+1, 30))
    bgc, sqc, indic, c1, c2, c3 = sample(interval(0, 10, 1), 6)
    wg = canvas(sqc, (oh, ow))
    crns = corners(inbox(asindices(wg)))
    cr3 = sample(totuple(crns), 3)
    for col, cor in zip((c1, c2, c3), list(cr3)):
        wg = fill(wg, col, {cor})
    bnds = backdrop(inbox(asindices(wg))) & ofcolor(wg, sqc)
    nc = unifint(diff_lb, diff_ub, (2, len(bnds)//2))
    obj = sample(totuple(bnds), nc)
    wg = fill(wg, indic, obj)
    loci = randint(0, h-2*oh-1)
    locj = randint(0, w-ow)
    loc = (loci, locj)
    wgo = asobject(wg)
    gi = canvas(bgc, (h, w))
    gi = paint(gi, shift(wgo, loc))
    mf = choice((dmirror, cmirror, vmirror, hmirror, rot90, rot180, rot270))
    go = mf(wg)
    gobj = sfilter(asobject(go), lambda cij: cij[0] in (c1, c2, c3))
    gobjn = normalize(gobj)
    loci2 = randint(loci+oh+1, h-height(gobjn))
    locj2 = randint(0, w-width(gobjn))
    loc2 = (loci2, locj2)
    gi = paint(gi, shift(gobjn, loc2))
    mf2 = choice((identity, dmirror, cmirror, vmirror, hmirror, rot90, rot180, rot270))
    gi = mf2(gi)
    go = mf2(go)
    return {'input': gi, 'output': go}


def generate_d56f2372(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (6, 30))
    w = unifint(diff_lb, diff_ub, (6, 30))
    oh = randint(2, h//2)
    ow = randint(2, w//3)
    bnds = asindices(canvas(-1, (oh, ow)))
    bgc = randint(0, 9)
    remc = remove(bgc, interval(0, 10, 1))
    gi = canvas(bgc, (h, w))
    obj = {(choice(totuple(bnds)))}
    nce = randint(oh+ow-1, oh*ow)
    for k in range(nce-1):
        obj.add(choice(totuple((bnds-obj)&mapply(neighbors, obj))))
    while shape(obj) != (oh, ow):
        obj.add(choice(totuple((bnds-obj)&mapply(neighbors, obj))))
    nc = unifint(diff_lb, diff_ub, (2, len(remc)))
    remc = sample(remc, nc)
    obj = {(choice(remc), ij) for ij in obj}
    obj = obj | shift(vmirror(obj), (0, width(obj) + choice((0, -1))))
    oh, ow = shape(obj)
    loci = randint(0, h-oh)
    locj = randint(0, w-ow)
    loc = (loci, locj)
    gi = paint(gi, shift(obj, loc))
    go = paint(canvas(bgc, shape(obj)), obj)
    noccs = unifint(diff_lb, diff_ub, (1, (h*w)//(30)))
    tr = 0
    succ = 0
    maxtr = 5 * noccs
    inds = ofcolor(gi, bgc) - mapply(neighbors, toindices(shift(obj, loc)))
    while tr < maxtr and succ < noccs:
        tr += 1
        oh = randint(2, h//2)
        ow = randint(2, w//3)
        bnds = asindices(canvas(-1, (oh, ow)))
        obj = {(choice(totuple(bnds)))}
        nce = randint(oh+ow-1, oh*ow)
        for k in range(nce-1):
            obj.add(choice(totuple((bnds-obj)&mapply(neighbors, obj))))
        while shape(obj) != (oh, ow):
            obj.add(choice(totuple((bnds-obj)&mapply(neighbors, obj))))
        obj = {(choice(remc), ij) for ij in obj}
        obj = obj | shift(vmirror(obj), (0, width(obj) + choice((0, -1))))
        s1, s2 = sample((0, 1), 2)
        nextract = randint(s1, 5)
        ncolsw = randint(s2, min(5, len(obj)))
        objl = list(obj)
        obj = {(choice(remove(c, remc)), ij) for c, ij in objl[:ncolsw]} | set(objl[ncolsw:])
        for k in range(nextract):
            obj.add((choice(remc), choice(totuple(mapply(neighbors, toindices(obj)) - toindices(obj)))))
        obj = normalize(obj)
        oh, ow = shape(obj)
        loci = randint(0, h-oh)
        locj = randint(0, w-ow)
        loc = (loci, locj)
        objp = shift(obj, loc)
        objpi = toindices(objp)
        if objpi.issubset(inds) and objp != vmirror(objp):
            succ += 1
            inds = inds - (objpi | mapply(neighbors, objpi))
            gi = paint(gi, objp)
    return {'input': gi, 'output': go}


def generate_5ffb2104(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (5, 30))
    w = unifint(diff_lb, diff_ub, (5, 30))
    bgc = randint(0, 9)
    remc = remove(bgc, interval(0, 10, 1))
    nc = unifint(diff_lb, diff_ub, (1, len(remc)))
    remc = sample(remc, nc)
    nobjs = unifint(diff_lb, diff_ub, (1, (h*w)//20))
    gi = canvas(bgc, (h, w))
    inds = asindices(gi)
    tr = 0
    maxtr = 5 * nobjs
    succ = 0
    objs = []
    while tr < maxtr and succ < nobjs:
        tr += 1
        oh = randint(1, h//2)
        ow = randint(1, w//2)
        nc = randint(oh+ow-1, oh*ow)
        bnds = asindices(canvas(-1, (oh, ow)))
        obj = {(choice(totuple(bnds)))}
        for k in range(nc-1):
            obj.add(choice(totuple((bnds-obj)&mapply(dneighbors, obj))))
        obj = normalize(obj)
        oh, ow = shape(obj)
        loci = randint(0, h-oh)
        locj = randint(0, w-ow)
        loc = (loci, locj)
        obj = recolor(choice(remc), obj)
        objp = shift(obj, loc)
        objpi = toindices(objp)
        if objpi.issubset(inds):
            succ += 1
            inds = inds - (backdrop(outbox(objpi)) - corners(backdrop(outbox(objpi))))
            gi = paint(gi, objp)
            objs.append(frozenset(objp))
    go = canvas(bgc, (h, w))
    rr = recolor(-1, connect((0, w+1), (h-1, w+1)))
    objs = frozenset(objs)
    for k in range(len(objs)):
        rmo = argmax(objs, rightmost)
        rm = rmo
        while len(toindices(rm) & toindices(rr)) == 0:
            rm = shift(rm, RIGHT)
        rm = shift(rm, LEFT)
        rr = combine(rm, rr)
        objs = remove(rmo, objs)
    go = paint(go, shift(rr, LEFT))
    return {'input': gi, 'output': go}


def generate_d282b262(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (5, 30))
    w = unifint(diff_lb, diff_ub, (5, 30))
    bgc = randint(0, 9)
    remc = remove(bgc, interval(0, 10, 1))
    nc = unifint(diff_lb, diff_ub, (1, len(remc)))
    remc = sample(remc, nc)
    nobjs = unifint(diff_lb, diff_ub, (1, (h*w)//20))
    gi = canvas(bgc, (h, w))
    inds = asindices(gi)
    tr = 0
    maxtr = 5 * nobjs
    succ = 0
    objs = []
    while tr < maxtr and succ < nobjs:
        tr += 1
        oh = randint(1, h//2)
        ow = randint(1, w//2)
        nc = randint(oh+ow-1, oh*ow)
        bnds = asindices(canvas(-1, (oh, ow)))
        obj = {(choice(totuple(bnds)))}
        for k in range(nc-1):
            obj.add(choice(totuple((bnds-obj)&mapply(dneighbors, obj))))
        obj = normalize(obj)
        oh, ow = shape(obj)
        loci = randint(0, h-oh)
        locj = randint(0, w-ow)
        loc = (loci, locj)
        obj = {(choice(remc), ij) for ij in obj}
        objp = shift(obj, loc)
        objpi = toindices(objp)
        if objpi.issubset(inds):
            succ += 1
            inds = inds - backdrop(outbox(objpi))
            gi = paint(gi, objp)
            objs.append(frozenset(objp))
    go = canvas(bgc, (h, w))
    rr = recolor(-1, connect((0, w+1), (h-1, w+1)))
    objs = frozenset(objs)
    for k in range(len(objs)):
        rmo = argmax(objs, rightmost)
        rm = rmo
        while len(toindices(rm) & toindices(rr)) == 0:
            rm = shift(rm, RIGHT)
        rm = shift(rm, LEFT)
        rr = combine(rm, rr)
        objs = remove(rmo, objs)
    go = paint(go, shift(rr, LEFT))
    return {'input': gi, 'output': go}


def generate_e9bb6954(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (6, 30))
    w = unifint(diff_lb, diff_ub, (6, 30))
    bgc = randint(0, 9)
    remc = remove(bgc, interval(0, 10, 1))
    gi = canvas(bgc, (h, w))
    go = canvas(bgc, (h, w))
    nc = unifint(diff_lb, diff_ub, (1, len(remc)))
    remc = sample(remc, nc)
    namt = unifint(diff_lb, diff_ub, (1, (h*w)//4))
    inds = asindices(gi)
    noise = sample(totuple(inds), namt)
    noise = {(choice(remc), ij) for ij in noise}
    gi = paint(gi, noise)
    go = identity(gi)
    sqamt = unifint(diff_lb, diff_ub, (1, min(h, w)//3))
    inds = asindices(gi)
    icands = interval(1, h-1, 1)
    jcands = interval(1, w-1, 1)
    seen = dict()
    finds = asindices(gi)
    for k in range(sqamt):
        if len(icands) == 0:
            break
        if len(jcands) == 0:
            break
        i = choice(icands)
        j = choice(jcands)
        ij = (i, j)
        icands = difference(icands, (i-1, i, i+1))
        jcands = difference(jcands, (j-1, j, j+1))
        col = choice(remc)
        bx = insert(ij, neighbors(ij))
        gi = fill(gi, col, bx)
        crs = (hfrontier(ij) | vfrontier(ij)) & finds
        go = fill(go, col, bx | crs)
        for xy in crs:
            if xy in seen:
                seen[xy] += 1
            else:
                seen[xy] = 1
    tof = {k for k, v in seen.items() if v > 1}
    go = fill(go, bgc, tof)
    return {'input': gi, 'output': go}


def generate_da515329(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (5, 30))
    w = unifint(diff_lb, diff_ub, (5, 30))
    bgc = randint(0, 9)
    remc = remove(bgc, interval(0, 10, 1))
    cols = [choice(remc) for k in range(4)]
    gi = canvas(bgc, (h, w))
    go = canvas(bgc, (h, w))
    oh = unifint(diff_lb, diff_ub, (3, h-2)) // 2 * 2 + 1
    ow = unifint(diff_lb, diff_ub, (3, w-2)) // 2 * 2 + 1
    loci = randint(0, h-oh)
    locj = randint(0, w-ow)
    ln1 = connect((loci, locj+ow//2), (loci+oh-1, locj+ow//2))
    ln2 = connect((loci+oh//2, locj), (loci+oh//2, locj+ow-1))
    obj = (ln1 | ln2) - (ln1 & ln2)
    turnright = {
        (-1, 0): (0, 1),
        (0, 1): (1, 0),
        (1, 0): (0, -1),
        (0, -1): (-1, 0)
    }
    turnleft = {v: k for k, v in turnright.items()}
    def nextpix(loc, direc, obj):
        r = turnright[direc]
        s = direc
        l = turnleft[direc]
        rg = add(loc, r)
        sg = add(loc, s)
        lg = add(loc, l)
        if len(insert(rg, remove(loc, dneighbors(rg))) & obj) == 0 and add(rg, add(r, turnright[r])) not in obj:
            return (rg, r)
        if len(insert(sg, remove(loc, dneighbors(sg))) & obj) == 0:
            return (add(loc, direc), direc)
        else:
            return (lg, l)
    pixs = [
        ((loci, locj+ow//2), UP),
        ((loci+oh//2, locj), LEFT),
        ((loci+oh//2, locj+ow-1), RIGHT),
        ((loci+oh-1, locj+ow//2), DOWN),
    ]
    wg = fill(gi, -1, obj)
    objs = list(order(apply(toindices, objects(wg, T, F, T)), ulcorner))
    for c, o in zip(cols, objs):
        gi = fill(gi, c, o)
    for k in range(400):
        pixs2 = []
        for i, (p, d) in enumerate(pixs):
            p2, d2 = nextpix(p, d, obj)
            obj = insert(p2, obj)
            pixs2.append((p2, d2))
            objs[i] = insert(p2, objs[i])
        pixs = pixs2
    for c, o in zip(cols, objs):
        go = fill(go, c, o)
    return {'input': gi, 'output': go}


def generate_e1d2900e(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (8, 30))
    w = unifint(diff_lb, diff_ub, (8, 30))
    bgc = randint(0, 9)
    remc = remove(bgc, interval(0, 10, 1))
    nc = unifint(diff_lb, diff_ub, (1, len(remc)))
    remc = sample(remc, nc)
    nsq = unifint(diff_lb, diff_ub, (1, (h*w)//50))
    tr = 0
    maxtr = 5 * nsq
    succ = 0
    gi = canvas(bgc, (h, w))
    inds = asindices(gi)
    bigobjs = []
    while tr < maxtr and succ < nsq:
        tr += 1
        oh = randint(2, 4)
        ow = randint(2, 4)
        loci = randint(0, h-oh)
        locj = randint(0, w-ow)
        loc = (loci, locj)
        bd = backdrop({loc, add(loc, (oh-1, ow-1))})
        if bd.issubset(inds):
            succ += 1
            inds = inds - backdrop(outbox(bd))
            col = choice(remc)
            gi = fill(gi, col, bd)
            bigobjs.append(recolor(col, bd))
    namt = unifint(diff_lb, diff_ub, (1, max(1, len(inds)//10)))
    smobjs = []
    for k in range(namt):
        if len(inds) == 0:
            break
        loc = choice(totuple(inds))
        inds = inds - insert(loc, dneighbors(loc))
        col = choice(remc)
        gi = fill(gi, col, {loc})
        smobjs.append(recolor(col, {loc}))
    bigobjs = frozenset(bigobjs)
    smobjs = frozenset(smobjs)
    go = paint(canvas(bgc, (h, w)), merge(bigobjs))
    unmoved = sfilter(smobjs, lambda smo: size(sfilter(bigobjs, lambda bigo: (hmatching(smo, bigo) or vmatching(smo, bigo)))) == 0)
    go = paint(go, merge(unmoved))
    moved = difference(smobjs, unmoved)
    res = set()
    for smobj in moved:
        bigcands = sfilter(bigobjs, fork(either, lbind(hmatching, smobj), lbind(vmatching, smobj)))
        vm = valmin(bigcands, rbind(manhattan, smobj))
        bigcands2 = sfilter(bigcands, matcher(rbind(manhattan, smobj), vm))
        if len(bigcands2) > 1:
            gi = fill(gi, bgc, smobj)
            continue
        plcd = shift(smobj, gravitate(smobj, merge(bigcands2)))
        if toindices(plcd).issubset(toindices(res)):
            gi = fill(gi, bgc, smobj)
            continue
        res = combine(res, plcd)
    go = paint(go, res)
    return {'input': gi, 'output': go}


def generate_ca8f78db(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (6, 30))
    w = unifint(diff_lb, diff_ub, (6, 30))
    p = unifint(diff_lb, diff_ub, (1, h//3))
    bnds = asindices(canvas(-1, (p, w)))
    noisec = 0
    remc = remove(noisec, interval(0, 10, 1))
    nc = unifint(diff_lb, diff_ub, (2, len(remc)))
    remc = sample(remc, nc)
    obj = {(choice(remc), ij) for ij in bnds}
    gi = canvas(-1, (h, w))
    for i in range(0, h, p):
        gi = paint(gi, shift(obj, (i, 0)))
    go = identity(gi)
    blocks = randint(0, h-p)
    inds = sfilter(asindices(gi), lambda ij: ij[0] < blocks or ij[0] > blocks + p - 1)
    patchs = unifint(diff_lb, diff_ub, (1, (h*w)//20))
    tr = 0
    succ = 0
    maxtr = 5 * patchs
    while tr < maxtr and succ < patchs:
        tr += 1
        oh = randint(1, h//4)
        ow = randint(1, w//4)
        loci = randint(0, h-oh)
        locj = randint(0, w-ow)
        loc = (loci, locj)
        bd = backdrop({loc, add(loc, (oh-1, ow-1))})
        if bd.issubset(inds):
            succ += 1
            gi = fill(gi, 0, bd)
    return {'input': gi, 'output': go}
    

def generate_e95e3d8e(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (6, 30))
    w = unifint(diff_lb, diff_ub, (6, 30))
    hp = unifint(diff_lb, diff_ub, (2, h//3))
    wp = unifint(diff_lb, diff_ub, (2, w//3))
    bnds = asindices(canvas(-1, (hp, wp)))
    noisec = 0
    remc = remove(noisec, interval(0, 10, 1))
    nc = unifint(diff_lb, diff_ub, (2, len(remc)))
    remc = sample(remc, nc)
    obj = {(choice(remc), ij) for ij in bnds}
    gi = canvas(-1, (h, w))
    for i in range(0, h, hp):
        for j in range(0, w, wp):
            gi = paint(gi, shift(obj, (i, j)))
    go = identity(gi)
    blocksh = randint(0, h-hp-1)
    blocksw = randint(0, w-wp-1)
    inds = asindices(gi) - backdrop({(blocksh, blocksw), (blocksh+hp, blocksh+wp)})
    patchs = unifint(diff_lb, diff_ub, (1, (h*w)//20))
    tr = 0
    succ = 0
    maxtr = 5 * patchs
    while tr < maxtr and succ < patchs:
        tr += 1
        oh = randint(1, h//4)
        ow = randint(1, w//4)
        loci = randint(0, h-oh)
        locj = randint(0, w-ow)
        loc = (loci, locj)
        bd = backdrop({loc, add(loc, (oh-1, ow-1))})
        if bd.issubset(inds):
            succ += 1
            gi = fill(gi, 0, bd)
    return {'input': gi, 'output': go}
    

def generate_ea959feb(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (6, 30))
    w = unifint(diff_lb, diff_ub, (6, 30))
    hp = unifint(diff_lb, diff_ub, (2, h//3))
    wp = unifint(diff_lb, diff_ub, (2, w//3))
    bnds = asindices(canvas(-1, (hp, wp)))
    noisec = 1
    remc = interval(0, 10, 1)
    nc = unifint(diff_lb, diff_ub, (2, len(remc)))
    remc = sample(remc, nc) + [1]
    obj = {(choice(remc), ij) for ij in bnds}
    gi = canvas(-1, (h, w))
    for i in range(0, h, hp):
        for j in range(0, w, wp):
            gi = paint(gi, shift(obj, (i, j)))
    go = identity(gi)
    blocksh = randint(0, h-hp-1)
    blocksw = randint(0, w-wp-1)
    inds = asindices(gi) - backdrop({(blocksh, blocksw), (blocksh+hp, blocksh+wp)})
    patchs = unifint(diff_lb, diff_ub, (1, (h*w)//20))
    tr = 0
    succ = 0
    maxtr = 5 * patchs
    while tr < maxtr and succ < patchs:
        tr += 1
        oh = randint(2, h//3)
        ow = randint(2, w//3)
        loci = randint(0, h-oh)
        locj = randint(0, w-ow)
        loc = (loci, locj)
        bd = backdrop({loc, add(loc, (oh-1, ow-1))})
        if bd.issubset(inds):
            succ += 1
            gi = fill(gi, noisec, bd)
    return {'input': gi, 'output': go}


def generate_c663677b(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (6, 30))
    w = unifint(diff_lb, diff_ub, (6, 30))
    hp = unifint(diff_lb, diff_ub, (2, h//3))
    wp = unifint(diff_lb, diff_ub, (2, w//3))
    bnds = asindices(canvas(-1, (hp, wp)))
    noisec = 0
    remc = remove(noisec, interval(0, 10, 1))
    nc = unifint(diff_lb, diff_ub, (2, len(remc)))
    remc = sample(remc, nc)
    obj = {(choice(remc), ij) for ij in bnds}
    gi = canvas(-1, (h, w))
    for i in range(0, h, hp):
        for j in range(0, w, wp):
            gi = paint(gi, shift(obj, (i, j)))
    go = identity(gi)
    blocksh = randint(0, h-hp-1)
    blocksw = randint(0, w-wp-1)
    inds = asindices(gi) - backdrop({(blocksh, blocksw), (blocksh+hp, blocksh+wp)})
    patchs = unifint(diff_lb, diff_ub, (1, (h*w)//20))
    tr = 0
    succ = 0
    maxtr = 5 * patchs
    while tr < maxtr and succ < patchs:
        tr += 1
        oh = randint(1, h//4)
        ow = randint(1, w//4)
        loci = randint(0, h-oh)
        locj = randint(0, w-ow)
        loc = (loci, locj)
        bd = backdrop({loc, add(loc, (oh-1, ow-1))})
        if bd.issubset(inds):
            succ += 1
            gi = fill(gi, 0, bd)
    return {'input': gi, 'output': go}


def generate_903d1b4a(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (5, 15))
    w = h
    copts = remove(3, interval(0, 10, 1))
    nc = unifint(diff_lb, diff_ub, (1, len(copts)))
    remc = sample(copts, nc)
    wg = canvas(-1, (h, w))
    inds = asindices(wg)
    obj = {(choice(remc), ij) for ij in inds}
    obj = sfilter(obj, lambda cij: cij[1][0] >= cij[1][1])
    obj = obj | dmirror(obj)
    wg = paint(wg, obj)
    gi = hconcat(wg, vmirror(wg))
    gi = vconcat(gi, hmirror(gi))
    go = identity(gi)
    for k in range(unifint(diff_lb, diff_ub, (1, (h*w)//25))):
        oh = unifint(diff_lb, diff_ub, (1, h))
        ow = unifint(diff_lb, diff_ub, (1, w))
        loci = randint(0, h-oh)
        locj = randint(0, w-ow)
        if choice((True, False)):
            loc = (loci, randint(0, 2*w-ow))
        else:
            loc = (randint(0, 2*h-oh), locj)
        bd = backdrop({loc, add(loc, (oh-1, ow-1))})
        gi = fill(gi, 3, bd)
    mf = choice((identity, rot90, rot180, rot270, dmirror, cmirror, vmirror, hmirror))
    gi = mf(gi)
    go = mf(go)
    return {'input': gi, 'output': go}


def generate_929ab4e9(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (5, 15))
    w = h
    copts = remove(2, interval(0, 10, 1))
    nc = unifint(diff_lb, diff_ub, (1, len(copts)))
    remc = sample(copts, nc)
    wg = canvas(-1, (h, w))
    inds = asindices(wg)
    obj = {(choice(remc), ij) for ij in inds}
    obj = sfilter(obj, lambda cij: cij[1][0] >= cij[1][1])
    obj = obj | dmirror(obj)
    wg = paint(wg, obj)
    gi = hconcat(wg, vmirror(wg))
    gi = vconcat(gi, hmirror(gi))
    go = identity(gi)
    for k in range(unifint(diff_lb, diff_ub, (1, (h*w)//25))):
        oh = unifint(diff_lb, diff_ub, (1, h))
        ow = unifint(diff_lb, diff_ub, (1, w))
        loci = randint(0, h-oh)
        locj = randint(0, w-ow)
        if choice((True, False)):
            loc = (loci, randint(0, 2*w-ow))
        else:
            loc = (randint(0, 2*h-oh), locj)
        bd = backdrop({loc, add(loc, (oh-1, ow-1))})
        gi = fill(gi, 2, bd)
    mf = choice((identity, rot90, rot180, rot270, dmirror, cmirror, vmirror, hmirror))
    gi = mf(gi)
    go = mf(go)
    return {'input': gi, 'output': go}


def generate_6ad5bdfd(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (5, 30))
    w = unifint(diff_lb, diff_ub, (5, 29))
    bgc, barc = sample(interval(0, 10, 1), 2)
    remc = difference(interval(0, 10, 1), (bgc, barc))
    nc = unifint(diff_lb, diff_ub, (1, len(remc)))
    remc = sample(remc, nc)
    nobjs = unifint(diff_lb, diff_ub, (1, (h*w)//20))
    gi = canvas(bgc, (h, w))
    inds = asindices(gi)
    tr = 0
    maxtr = 5 * nobjs
    succ = 0
    objs = []
    while tr < maxtr and succ < nobjs:
        tr += 1
        oh = randint(1, h//2)
        ow = randint(1, w//2)
        nc = randint(oh+ow-1, oh*ow)
        bnds = asindices(canvas(-1, (oh, ow)))
        obj = {(choice(totuple(bnds)))}
        for k in range(nc-1):
            obj.add(choice(totuple((bnds-obj)&mapply(dneighbors, obj))))
        obj = normalize(obj)
        oh, ow = shape(obj)
        loci = randint(0, h-oh)
        locj = randint(0, w-ow)
        loc = (loci, locj)
        obj = recolor(choice(remc), obj)
        objp = shift(obj, loc)
        objpi = toindices(objp)
        if objpi.issubset(inds):
            succ += 1
            inds = inds - (backdrop(outbox(objpi)) - corners(backdrop(outbox(objpi))))
            gi = paint(gi, objp)
            objs.append(frozenset(objp))
    go = canvas(bgc, (h, w))
    rr = recolor(-1, connect((0, w+1), (h-1, w+1)))
    objs = frozenset(objs)
    for k in range(len(objs)):
        rmo = argmax(objs, rightmost)
        rm = rmo
        while len(toindices(rm) & toindices(rr)) == 0:
            rm = shift(rm, RIGHT)
        rm = shift(rm, LEFT)
        rr = combine(rm, rr)
        objs = remove(rmo, objs)
    go = paint(go, shift(rr, LEFT))
    ccc = canvas(barc, (h, w+1))
    gi = paint(ccc, asobject(gi))
    go = paint(ccc, asobject(go))
    rf = choice((identity, rot90, rot180, rot270))
    gi = rf(gi)
    go = rf(go)
    return {'input': gi, 'output': go}


def generate_b4a43f3b(diff_lb, diff_ub):
    oh = unifint(diff_lb, diff_ub, (2, 3))
    ow = unifint(diff_lb, diff_ub, (2, 3))
    bgc, linc, indic = sample(interval(0, 10, 1), 3)
    remc = difference(interval(0, 10, 1), (bgc, linc))
    nc = unifint(diff_lb, diff_ub, (3, len(remc)))
    remc = sample(remc, nc)
    h = oh * 2
    w = ow * 2
    lg = canvas(bgc, (h, w))
    br = canvas(linc, (1, w))
    ncells = randint(1, (h*w)//2-1)
    locs = sample(totuple(asindices(lg)), ncells)
    lg = fill(lg, indic, locs)
    ncells2 = randint(3, (oh*ow)-1)
    wgx = canvas(bgc, (oh, ow))
    obj2 = sample(totuple(asindices(wgx)), ncells2)
    obj2 = list(obj2)
    obj2 = {(remc[0], obj2[0]), (remc[1], obj2[1]), (remc[2], obj2[2])} | {(choice(remc), ij) for ij in obj2[3:]}
    tg = upscale(paint(wgx, obj2), 2)
    gi = vconcat(vconcat(tg, br), lg)
    go = canvas(bgc, (h*oh, w*ow))
    for ij in locs:
        pos = multiply(ij, (oh, ow))
        go = paint(go, shift(obj2, pos))
    mf = choice((identity, dmirror, cmirror, hmirror))
    gi = mf(gi)
    go = mf(go)
    return {'input': gi, 'output': go}


def generate_b20f7c8b(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (6, 30))
    w = unifint(diff_lb, diff_ub, (10, 30))
    w1 = randint(3, w//3)
    w2 = w - w1
    indic = 1
    sqc = 2
    bgc, barc = sample(difference(interval(0, 10, 1), (1, 2)), 2)
    remc = difference(interval(0, 10, 1), (bgc, sqc, indic, barc))
    nobjs = unifint(diff_lb, diff_ub, (1, len(remc)))
    remc = sample(remc, nobjs)
    succ = 0
    tr = 0
    maxtr = 5 * nobjs
    lh = canvas(barc, (h, w1))
    rhi = canvas(bgc, (h, w2))
    rho = canvas(bgc, (h, w2))
    linds = asindices(lh)
    rinds = asindices(rhi) - box(asindices(rhi))
    seenobjs = set()
    while tr < maxtr and succ < nobjs:
        tr += 1
        oh = randint(2, min(w1, h//3))
        ow = randint(2, min(w1, h//3))
        wgx = canvas(sqc, (oh+2, ow+2))
        bnds = asindices(canvas(-1, (oh, ow)))
        ncells = randint(oh+ow-1, oh*ow-1)
        obj = {(choice(totuple(bnds)))}
        for k in range(ncells-1):
            obj.add(choice(totuple((bnds-obj)&mapply(neighbors, obj))))
        while shape(obj) != (oh, ow):
            obj.add(choice(totuple((bnds-obj)&mapply(neighbors, obj))))
        flg = choice((True, False))
        mfs = (identity, dmirror, cmirror, hmirror, vmirror, rot90, rot180, rot270)
        if flg:
            omf = identity
        else:
            omf = choice(mfs)
        lloci = randint(0, h-oh)
        llocj = randint(0, w1-ow)
        lloc = (lloci, llocj)
        col = remc[succ]
        lobj = recolor(col, shift(obj, lloc))
        robjig = omf(fill(wgx, indic, shift(obj, (1, 1))))
        robji = asobject(robjig)
        oht, owt = shape(robji)
        rloci = randint(0, h-oht-2)
        rlocj = randint(0, w2-owt-2)
        rloc = (rloci, rlocj)
        robji = shift(robji, rloc)
        no = normalize(ofcolor(robji, indic))
        nos = {normalize(ofcolor(xxf(robjig), indic)) for xxf in mfs}
        robjo = recolor(col, robji)
        if flg:
            robji, robjo = robjo, robji
        lobjinds = toindices(lobj)
        robjinds = toindices(robji)
        if lobjinds.issubset(linds) and robjinds.issubset(rinds) and no not in seenobjs:
            succ += 1
            linds = linds - (lobjinds | mapply(neighbors, lobjinds))
            rinds = rinds - backdrop(outbox(robjinds))
            lh = paint(lh, lobj)
            rhi = paint(rhi, robji)
            rho = paint(rho, robjo)
            seenobjs = seenobjs | nos
    gi = hconcat(lh, rhi)
    go = hconcat(lh, rho)
    augf = choice((identity, dmirror, cmirror, hmirror, vmirror, rot90, rot180, rot270))
    gi = augf(gi)
    go = augf(go)
    return {'input': gi, 'output': go}


def generate_b0f4d537(diff_lb, diff_ub):
    hs = unifint(diff_lb, diff_ub, (3, 20))
    hb = unifint(diff_lb, diff_ub, (hs+1, 30))
    ws = unifint(diff_lb, diff_ub, (3, 10))
    wb = unifint(diff_lb, diff_ub, (ws+1, 30-ws-1))
    h = unifint(diff_lb, diff_ub, (hb, 30))
    w = unifint(diff_lb, diff_ub, (ws+wb+1, 30))
    bgc, sqc, indic = sample(interval(0, 10, 1), 3)
    remc = difference(interval(0, 10, 1), (bgc, sqc, indic))
    nc = unifint(diff_lb, diff_ub, (1, len(remc)))
    remc = sample(remc, nc)
    ls = canvas(bgc, (hs, ws))
    rs = canvas(bgc, (hb, wb))
    icandss = interval(1, hs-1, 1)
    icandsb = interval(1, hb-1, 1)
    jcandss = interval(1, ws-1, 1)
    jcandsb = interval(1, wb-1, 1)
    ni = unifint(diff_lb, diff_ub, (1, min(hs, hb)//2))
    nj = unifint(diff_lb, diff_ub, (1, min(ws, wb)//2))
    ilocss = []
    ilocsb = []
    for k in range(ni):
        if len(icandss) == 0 or len(icandsb) == 0:
            break
        i1 = choice(icandss)
        i2 = choice(icandsb)
        ilocss.append(i1)
        ilocsb.append(i2)
        icandss = difference(icandss, (i1-1, i1, i1+1))
        icandsb = difference(icandsb, (i2-1, i2, i2+1))
    jlocss = []
    jlocsb = []
    for k in range(nj):
        if len(jcandss) == 0 or len(jcandsb) == 0:
            break
        j1 = choice(jcandss)
        j2 = choice(jcandsb)
        jlocss.append(j1)
        jlocsb.append(j2)
        jcandss = difference(jcandss, (j1-1, j1, j1+1))
        jcandsb = difference(jcandsb, (j2-1, j2, j2+1))
    ilocss = sorted(ilocss)
    ilocsb = sorted(ilocsb)
    jlocss = sorted(jlocss)
    jlocsb = sorted(jlocsb)
    lsinds = asindices(ls)
    rsinds = asindices(rs)
    ilnss = [hfrontier((i, 0)) & lsinds for i in ilocss]
    ilnsb = [hfrontier((i, 0)) & rsinds for i in ilocsb]
    jlnss = [vfrontier((0, j)) & lsinds for j in jlocss]
    jlnsb = [vfrontier((0, j)) & rsinds for j in jlocsb]
    lnss = ilnss + jlnss
    lnsb = ilnsb + jlnsb
    n = len(lnss)
    rdr = sample(interval(0, n, 1), n)
    lnss = [lnss[idx] for idx in rdr]
    lnsb = [lnsb[idx] for idx in rdr]
    cols = [choice(remc) for k in range(n)]
    for c, ln1, ln2 in zip(cols, lnss, lnsb):
        ls = fill(ls, c, ln1)
        rs = fill(rs, c, ln2)
    gi = canvas(sqc, (h, w))
    locis = randint(0, h-hs)
    locjs = randint(0, w-wb-ws-1)
    locs = (locis, locjs)
    locib = randint(0, h-hb)
    locjb = randint(locjs+ws+1, w-wb)
    locb = (locib, locjb)
    lo = asobject(ls)
    ro = asobject(rs)
    gi = paint(gi, shift(lo, locs))
    gi = paint(gi, shift(ro, locb))
    ofc = ofcolor(rs, bgc)
    rinds = (mapply(dneighbors, ofc) - ofc) & asindices(rs)
    rinds1 = (asindices(rs) - rinds) - ofc
    rinds2 = rinds & box(asindices(rs))
    rinds = rinds1 | rinds2
    gi = fill(gi, bgc, shift(ro, locb))
    gi = fill(gi, indic, shift(rinds, locb))
    go = rs
    mf = choice((identity, rot90, rot180, rot270, dmirror, cmirror, vmirror, hmirror))
    gi = mf(gi)
    go = mf(go)
    return {'input': gi, 'output': go}


def generate_5833af48(diff_lb, diff_ub):
    oh = unifint(diff_lb, diff_ub, (2, 4))
    ow = unifint(diff_lb, diff_ub, (2, 4))
    nh = unifint(diff_lb, diff_ub, (2, 5))
    nw = unifint(diff_lb, diff_ub, (2, 5))
    goh = nh * oh
    gow = nw * ow
    bgc, sqc, objbgc = sample(interval(0, 10, 1), 3)
    remc = difference(interval(0, 10, 1), (bgc, sqc, objbgc))
    nc = unifint(diff_lb, diff_ub, (1, len(remc)))
    remc = sample(remc, nc)
    go = canvas(sqc, (goh, gow))
    objinds = asindices(canvas(-1, (oh, ow)))
    locinds = asindices(canvas(-1, (nh, nw)))
    objsize = randint(1, oh*ow-1)
    obj = sample(totuple(objinds), objsize)
    obj = {(choice(remc), ij) for ij in obj}
    locsize = randint(1, nh*nw-1)
    locs = sample(totuple(locinds), locsize)
    remcx = totuple(palette(obj))
    locs = {(choice(remcx), ij) for ij in locs}
    for loccol, ij in locs:
        go = paint(go, sfilter(shift(obj, multiply(ij, (oh, ow))), matcher(first, loccol)))
    h = unifint(diff_lb, diff_ub, (goh+max(oh, nh)+1, 30))
    w = unifint(diff_lb, diff_ub, (gow+1, 30))
    gi = canvas(bgc, (h, w))
    c1 = canvas(objbgc, (oh, ow))
    c1 = paint(c1, obj)
    c2 = canvas(sqc, (nh, nw))
    c2 = paint(c2, locs)
    maxscfach = (h-goh-1)//nh
    maxscfacw = (w-ow-1)//nw
    maxscfac = min(maxscfach, maxscfacw)
    scfac = unifint(diff_lb, diff_ub, (1, maxscfac))
    c2 = upscale(c2, scfac)
    c3 = canvas(sqc, (goh, gow))
    h1, w1 = shape(c1)
    h2, w2 = shape(c2)
    h3, w3 = shape(c3)
    l1i = randint(0, h-h3-h1-1)
    l1j = randint(0, w-w2-w1-1)
    l1 = (l1i, l1j)
    l2i = randint(0, h-h3-h2-1)
    l2j = randint(l1j+w1+1, w-w2)
    l3i = randint(max(l1i+h1, l2i+h2)+1, h-h3)
    l3j = randint(0, w-w3)
    l1 = (l1i, l1j)
    l2 = (l2i, l2j)
    l3 = (l3i, l3j)
    gi = paint(gi, shift(asobject(c1), l1))
    gi = paint(gi, shift(asobject(c2), l2))
    gi = paint(gi, shift(asobject(c3), l3))
    mf = choice((identity, rot90, rot180, rot270, dmirror, cmirror, hmirror, vmirror))
    gi = mf(gi)
    go = mf(go)
    return {'input': gi, 'output': go}


def generate_c6e1b8da(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (6, 30))
    w = unifint(diff_lb, diff_ub, (6, 30))
    bgc = randint(0, 9)
    nsqs = unifint(diff_lb, diff_ub, (2, 9))
    remc = remove(bgc, interval(0, 10, 1))
    cols = sample(remc, nsqs)
    tr = 0
    succ = 0
    maxtr = 5 * nsqs
    gi = canvas(bgc, (h, w))
    go = canvas(bgc, (h, w))
    finds = asindices(gi)
    inds = asindices(gi)
    while tr < maxtr and succ < nsqs:
        tr += 1
        oh = randint(3, h//2)
        ow = randint(3, w//2)
        loci = randint(1, h-oh-1)
        locj = randint(1, w-ow-1)
        loc = (loci, locj)
        o = backdrop({loc, add(loc, (oh-1, ow-1))})
        direc = choice(totuple(dneighbors((0, 0))))
        maxd = max([d for d in interval(0, max(h, w), 1) if shift(o, multiply(direc, d)).issubset(finds)])
        dist = unifint(diff_lb, diff_ub, (0, maxd))
        o2 = shift(o, multiply(dist, direc))
        if dist > 0:
            sp = choice(totuple(shift(o - corners(o), direc) - o))
            ep = add(sp, multiply(decrement(dist), direc))
            ln = connect(sp, ep)
        else:
            ln = None
            ep = None
        if o.issubset(inds):
            if ep is not None and ep not in inds:
                continue
            col = cols[succ]
            c3 = sample(totuple(corners(o)), 3)
            succ += 1
            inds = inds - (set(c3) | {ep})
            gi = fill(gi, col, o)
            if ln is not None:
                gi = fill(gi, col, ln)
            go = fill(go, col, o2)
    return {'input': gi, 'output': go}
        

def generate_ac2e8ecf(diff_lb, diff_ub):
    while True:
        h = unifint(diff_lb, diff_ub, (9, 30))
        w = unifint(diff_lb, diff_ub, (9, 30))
        def getcrs(oh, ow):
            bnds = asindices(canvas(-1, (oh, ow)))
            i = randint(1, oh-2)
            j = randint(1, ow-2)
            ij = i, j
            return (hfrontier(ij) | vfrontier(ij)) & bnds
        def getbx(oh, ow):
            return box({(0, 0), (oh-1, ow-1)})
        bgc = randint(0, 9)
        remc = remove(bgc, interval(0, 10, 1))
        nc = unifint(diff_lb, diff_ub, (1, len(remc)))
        remc = sample(remc, nc)
        nobjs = unifint(diff_lb, diff_ub, (1, (h*w)//20))
        tr = 0
        succ = 0
        maxtr = 5 * nobjs
        gi = canvas(bgc, (h, w))
        inds = asindices(gi)
        while tr < maxtr and succ < nobjs:
            tr += 1
            oh = randint(3, h//3)
            ow = randint(3, w//3)
            iscrs = choice((True, False))
            ofun = getcrs if iscrs else getbx
            o = ofun(oh, ow)
            loci = randint(0, h-oh)
            locj = randint(0, w-ow)
            loc = (loci, locj)
            o = shift(o, loc)
            if o.issubset(inds):
                succ += 1
                inds = inds - (o | mapply(dneighbors, o))
                col = choice(remc)
                gi = fill(gi, col, o)
        objsx = objects(gi, T, F, T)
        boxes = sfilter(objsx, fork(equality, toindices, box))
        crosses = difference(objsx, boxes)
        def moverf(I):
            objs = objects(I, T, F, T)
            go = cover(I, merge(objs))
            h = height(I)
            w = width(I)
            vv = tojvec(increment(w))
            rr = recolor(NEG_ONE, connect(vv, astuple(decrement(h), increment(w))))
            f1 = rbind(rbind(branch, RIGHT), ORIGIN)
            f2 = lbind(lbind(chain, positive), size)
            f3 = chain(f2, lbind(rbind, intersection), compose(toindices, last))
            f4 = rbind(lbind(chain, f1), toindices)
            f5 = chain(rbind(compose, rbind(shift, RIGHT)), f4, f3)
            f6 = lbind(lbind(fork, shift), identity)
            f7 = chain(rbind(power, multiply(THREE, TEN)), f6, f5)
            f8 = compose(first, fork(rapply, compose(initset, f7), compose(rbind(argmax, rightmost), first)))
            fun1 = fork(remove, compose(rbind(argmax, rightmost), first), first)
            fun2 = fork(combine, f8, last)
            fun = fork(astuple, fun1, fun2)
            f = power(fun, size(objs))
            res = last(f(astuple(objs, rr)))
            O = paint(go, shift(res, LEFT))
            return O
        wg1 = cover(gi, merge(crosses))
        wg2 = cover(gi, merge(boxes))
        r1 = rot270(moverf(rot90(wg1))) if len(boxes) > 0 else wg1
        r2 = rot90(moverf(rot270(wg2))) if len(crosses) > 0 else wg2
        fp1, fp2 = merge(fgpartition(r1)), merge(fgpartition(r2))
        if len(toindices(fp1) & toindices(fp2)) > 0:
            continue
        res = combine(merge(fgpartition(r1)), merge(fgpartition(r2)))
        go = paint(cover(gi, merge(objsx)), res)
        break
    return {'input': gi, 'output': go}


def generate_c658a4bd(diff_lb, diff_ub):
    while True:
        bgc = randint(0, 9)
        remc = remove(bgc, interval(0, 10, 1))
        nc = unifint(diff_lb, diff_ub, (1, 9))
        cols = sample(remc, nc)
        minh = nc*2-1
        minw = nc*2-1
        goh = unifint(diff_lb, diff_ub, (minh, 20))
        gow = unifint(diff_lb, diff_ub, (minw, 20))
        go = canvas(bgc, (goh, gow))
        bx = box(asindices(go))
        boxes = []
        while True:
            boxes.append(bx)
            if min(shape(bx)) < 3:
                break
            bx = inbox(bx)
        idxes = [0] + sample(interval(1, len(boxes), 1), nc-1)
        bxes = [bx for i, bx in enumerate(boxes) if i in idxes]
        objs = []
        for col, bx in zip(cols, bxes):
            go = fill(go, col, bx)
            objs.append(normalize(recolor(col, bx)))
        h = unifint(diff_lb, diff_ub, (goh+nc, 30))
        w = unifint(diff_lb, diff_ub, (gow+nc, 30))
        gi = canvas(bgc, (h, w))
        inds = asindices(gi)
        succ = 0
        for o in sample(objs, len(objs)):
            for k in range(10):
                loci = randint(0, h-height(o))
                locj = randint(0, w-width(o))
                loc = (loci, locj)
                op = shift(o, loc)
                if toindices(op).issubset(inds):
                    gi = paint(gi, op)
                    inds = inds - set(sample(totuple(corners(op)), min(3, len(corners(op)))))
                    succ += 1
                    break
        if succ == nc:
            break
    return {'input': gi, 'output': go}


def generate_c87289bb(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (5, 30))
    w = unifint(diff_lb, diff_ub, (5, 30))
    bgc, linc = sample(interval(0, 10, 1), 2)
    remc = difference(interval(0, 10, 1), (bgc, linc))
    nc = unifint(diff_lb, diff_ub, (1, len(remc)))
    remc = sample(remc, nc)
    gi = canvas(bgc, (h, w))
    ilopts = interval(2, h-1, 1)
    ilocs = []
    nilocs = unifint(diff_lb, diff_ub, (1, len(ilopts)))
    ilocs = []
    for k in range(nilocs):
        if len(ilopts) == 0:
            break
        i = choice(ilopts)
        ilocs.append(i)
        ilopts = difference(ilopts, (i-1, i, i+1))
    ilocs = sorted(ilocs)
    nj = unifint(diff_lb, diff_ub, (1, w//2))
    jlocs = []
    jopts = interval(0, w, 1)
    for k in range(nj):
        if len(jopts) == 0:
            break
        j = choice(jopts)
        jlocs.append(j)
        jopts = difference(jopts, (j-1, j, j+1))
    jlocs = sorted(jlocs)
    lnepis = [randint(1, ilocs[0]-1) for k in range(nj)]
    for j, epi in zip(jlocs, lnepis):
        gi = fill(gi, linc, connect((0, j), (epi, j)))
    for ii in ilocs:
        nj2 = unifint(diff_lb, diff_ub, (w//3, w//2))
        jlocs2 = sample(interval(1, w-2, 1), nj2)
        br = {(choice(remc), (ii, j)) for j in jlocs2}
        gi = paint(gi, br)
    objs = objects(hconcat(replace(gi, linc, bgc), canvas(bgc, shape(gi))), F, F, T)
    obstcs = apply(toindices, sfilter(objs, lambda o: linc not in palette(o)))
    alllns = set()
    finds = asindices(gi)
    freeinds = finds - merge(obstcs)
    for j in jlocs:
        pt = (0, j)
        while True:
            if pt not in finds or pt[0] == h-1:
                break
            if add(pt, DOWN) in freeinds:
                alllns.add(add(pt, DOWN))
                pt = add(pt, DOWN)
            else:
                obst = extract(obstcs, lambda ox: add(pt, DOWN) in ox)
                if pt[1] < center(obst)[1]:
                    direcx = LEFT
                else:
                    direcx = RIGHT
                alllns.add(add(pt, direcx))
                pt = add(pt, direcx)
    go = fill(gi, linc, alllns)
    mf = choice((identity, rot90, rot180, rot270))
    gi = mf(gi)
    go = mf(go)
    return {'input': gi, 'output': go}


def generate_5b692c0f(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (6, 30))
    w = unifint(diff_lb, diff_ub, (6, 30))
    bgc = randint(0, 9)
    remc = remove(bgc, interval(0, 10, 1))
    gi = canvas(bgc, (h, w))
    go = canvas(bgc, (h, w))
    nc = unifint(diff_lb, diff_ub, (2, len(remc)))
    remc = sample(remc, nc)
    nobjs = unifint(diff_lb, diff_ub, (1, (h*w)//30))
    tr = 0
    succ = 0
    maxtr = 5 * nobjs
    ininds = asindices(gi)
    outinds = asindices(go)
    while tr < maxtr and succ < nobjs:
        tr += 1
        oh = randint(2, h//3)
        ow = randint(2, w//3)
        bnds = asindices(canvas(-1, (oh, ow)))
        ist = randint(0, oh-2)
        ien = randint(ist+1, oh-1)
        br = connect((ist, ow), (ien, ow))
        jj = randint(ist, ien)
        o1 = {(jj, ow-1)}
        o2 = {(jj, 0)}
        nc1 = randint(3, oh*ow-1)
        nc2 = randint(3, oh*ow-1)
        for k in range(nc1-1):
            o1.add(choice(totuple((bnds-o1)&mapply(neighbors, o1))))
        while width(o1) < 2:
            o1.add(choice(totuple((bnds-o1)&mapply(neighbors, o1))))
        for k in range(nc2-1):
            o2.add(choice(totuple((bnds-o2)&mapply(neighbors, o2))))
        objc, linc = sample(remc, 2)
        locp = choice(totuple(sfilter(o1, lambda ij: ij[1] < ow-1)))
        o1 = recolor(objc, remove(locp, o1)) | frozenset({(linc, locp)})
        o2 = recolor(objc, o2)
        br = recolor(linc, br)
        inobj = o1 | br | shift(o2, (0, ow+1))
        outobj = o1 | br | shift(vmirror(o1), (0, width(o1)+1))
        mf = choice((identity, dmirror, cmirror, vmirror, hmirror))
        inobj = mf(inobj)
        outobj = mf(outobj)
        inobj = normalize(inobj)
        def getlnulc(oo):
            r1 = toindices(sfilter(oo, matcher(first, linc)))
            r2 = sfilter(r1, lambda ij: len(dneighbors(ij) & r1) > 0)
            return ulcorner(r2)
        outobj = shift(shift(outobj, invert(getlnulc(outobj))), getlnulc(inobj))
        foh, fow = shape(inobj)
        if h < foh or w < fow:
            continue
        loci = randint(0, h-foh)
        locj = randint(0, w-fow)
        loc = (loci, locj)
        inobj = shift(inobj, loc)
        outobj = shift(outobj, loc)
        inobji = toindices(inobj)
        outobji = toindices(outobj)
        if inobji.issubset(ininds) and outobji.issubset(outinds):
            succ += 1
            gi = paint(gi, inobj)
            go = paint(go, outobj)
            ininds = ininds - (inobji | mapply(neighbors, inobji))
            outinds = outinds - (outobji | mapply(neighbors, outobji))
    return {'input': gi, 'output': go}


def generate_93c31fbe(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (7, 30))
    w = unifint(diff_lb, diff_ub, (7, 30))
    bgc, indic = sample(interval(0, 10, 1), 2)
    remc = difference(interval(0, 10, 1), (bgc, indic))
    nc = unifint(diff_lb, diff_ub, (1, len(remc)))
    remc = sample(remc, nc)
    gi = canvas(bgc, (h, w))
    go = canvas(bgc, (h, w))
    inds = asindices(gi)
    nobjs = unifint(diff_lb, diff_ub, (1, (h*w)//30))
    tr = 0
    maxtr = 5 * nobjs
    succ = 0
    while tr < maxtr and succ < nobjs:
        tr += 1
        oh = randint(5, max(5, h//3*2))
        ow = randint(5, max(5, w//3*2))
        bnds = asindices(canvas(-1, (oh, ow)))
        crns = corners(bnds) | (mapply(dneighbors, corners(bnds)) & bnds)
        rem = backdrop(inbox(bnds))
        thlf = sfilter(rem, lambda ij: ij[0] < oh//2)
        lhlf = sfilter(rem, lambda ij: ij[1] < ow//2)
        flg = choice((True, False))
        if flg:
            hlf = thlf
            obj = {choice(totuple(lhlf & thlf)), choice(totuple(thlf - lhlf))}
        else:
            hlf = lhlf
            obj = {choice(totuple(thlf & lhlf)), choice(totuple(lhlf - thlf))}
        nce = randint(0, len(hlf)-1)
        obj = obj | set(sample(totuple(hlf), nce))
        objc = {(choice(remc), ij) for ij in obj}
        wg = canvas(bgc, (oh, ow))
        wg = fill(wg, indic, crns)
        wg = paint(wg, objc)
        mf = hmirror if flg else vmirror
        wgo = mf(paint(mf(wg), objc))
        if flg:
            mf2 = choice((identity, hmirror))
        else:
            mf2 = choice((identity, vmirror))
        wg = mf2(wg)
        wgo = mf2(wgo)
        loci = randint(0, h-oh)
        locj = randint(0, w-ow)
        loc = (loci, locj)
        io = shift(asobject(wg), loc)
        oo = shift(asobject(wgo), loc)
        fobj = toindices(io)
        if fobj.issubset(inds):
            succ += 1
            inds = inds - backdrop(outbox(fobj))
            gi = paint(gi, io)
            go = paint(go, oo)
    namt = unifint(diff_lb, diff_ub, (0, len(inds)//10))
    noise = sample(totuple(inds), namt)
    noise = {(choice(remc), ij) for ij in noise}
    gi = paint(gi, noise)
    return {'input': gi, 'output': go}


def generate_845d6e51(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (9, 30))
    w = unifint(diff_lb, diff_ub, (9, 30))
    oh = unifint(diff_lb, diff_ub, (3, h//4))
    ow = unifint(diff_lb, diff_ub, (w//2+2, w-2))
    bgc, linc = sample(interval(0, 10, 1), 2)
    remc = difference(interval(0, 10, 1), (bgc, linc))
    nc = unifint(diff_lb, diff_ub, (2, len(remc)))
    remc = sample(remc, nc)
    gi = canvas(bgc, (h, w))
    bnds = asindices(canvas(-1, (oh, ow)))
    ob = outbox(bnds)
    loci = randint(0, h-oh)
    locj = randint(0, w-ow)
    loc = (loci, locj)
    gi = fill(gi, linc, shift(ob, loc))
    go = identity(gi)
    sminds = shift(asindices(canvas(-1, (oh, ow))), loc)
    binds = asindices(gi) - (sminds | outbox(sminds))
    nobjs = unifint(diff_lb, diff_ub, (1, (oh*ow)//9))
    tr = 0
    succ = 0
    maxtr = 5 * nobjs
    forbwxes = set()
    mpr = []
    while tr < maxtr and succ < nobjs:
        tr += 1
        ohx = randint(2, oh)
        owx = randint(2, ow//3)
        nx = unifint(diff_lb, diff_ub, (1, ohx*owx))
        wgx = canvas(-1, (ohx, owx))
        bndsx = asindices(wgx)
        obj = {choice(totuple(bndsx))}
        for k in range(nx-1):
            obj.add(choice(totuple((bndsx-obj)&mapply(dneighbors, obj))))
        obj = normalize(obj)
        ohx, owx = shape(obj)
        wgx = canvas(-1, (ohx, owx))
        wgx = fill(wgx, 0, obj)
        if wgx not in forbwxes:
            loci = randint(0, oh-ohx)
            locj = randint(0, ow-owx)
            locx = add(loc, (loci, locj))
            col = choice(remc)
            obj = recolor(col, obj)
            plcd = shift(obj, locx)
            plcdi = toindices(plcd)
            if plcdi.issubset(sminds):
                for mf in (identity, rot90, rot180, rot270, dmirror, cmirror, hmirror, vmirror):
                    wgy = mf(wgx)
                    forbwxes.add(wgy)
                    mpr.append((col, ofcolor(wgy, 0)))
                succ += 1
                gi = paint(gi, plcd)
                go = paint(go, plcd)
                sminds = sminds - (plcdi | mapply(neighbors, plcdi))
    nplacements = unifint(diff_lb, diff_ub, (nobjs, 5*nobjs))
    tr = 0
    maxtr = 10 * nplacements
    succ = 0
    while tr < maxtr and succ < nobjs:
        tr += 1
        col, obj = choice(mpr)
        ohx, owx = shape(obj)
        cands = sfilter(binds, lambda ij: ij[0]<=h-ohx and ij[1]<=w-owx)
        if len(cands) == 0:
            continue
        loxy = choice(totuple(cands))
        col2 = choice(remove(col, remc))
        obj = shift(obj, loxy)
        if obj.issubset(binds):
            succ += 1
            binds = binds - (obj | mapply(neighbors, obj))
            gi = fill(gi, col2, obj)
            go = fill(go, col, obj)
    mf = choice((identity, rot90, rot180, rot270, dmirror, cmirror, hmirror, vmirror))
    gi = mf(gi)
    go = mf(go)
    return {'input': gi, 'output': go}

    
def generate_47996f11(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (7, 16))
    w = h
    copts = remove(6, interval(0, 10, 1))
    nc = unifint(diff_lb, diff_ub, (2, len(copts)))
    remc = sample(copts, nc)
    wg = canvas(-1, (h, w))
    inds = asindices(wg)
    obj = {(choice(remc), ij) for ij in inds}
    obj = sfilter(obj, lambda cij: cij[1][0] >= cij[1][1])
    obj = obj | dmirror(obj)
    wg = paint(wg, obj)
    gi = hconcat(wg, vmirror(wg))
    gi = vconcat(gi, hmirror(gi))
    go = identity(gi)
    for k in range(unifint(diff_lb, diff_ub, (1, (h*w)//25))):
        oh = unifint(diff_lb, diff_ub, (1, h))
        ow = unifint(diff_lb, diff_ub, (1, w))
        loci = randint(0, h-oh)
        locj = randint(0, w-ow)
        if choice((True, False)):
            loc = (loci, randint(0, 2*w-ow))
        else:
            loc = (randint(0, 2*h-oh), locj)
        bd = backdrop({loc, add(loc, (oh-1, ow-1))})
        gi = fill(gi, 6, bd)
    mf = choice((identity, rot90, rot180, rot270, dmirror, cmirror, vmirror, hmirror))
    gi = mf(gi)
    go = mf(go)
    gi = crop(gi, (2, 2), decrement(decrement(shape(gi))))
    go = crop(go, (2, 2), decrement(decrement(shape(go))))
    gi, go = rot180(gi), rot180(go)
    return {'input': gi, 'output': go}


def generate_981571dc(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (7, 16))
    w = h
    copts = remove(0, interval(0, 10, 1))
    nc = unifint(diff_lb, diff_ub, (2, len(copts)))
    remc = sample(copts, nc)
    wg = canvas(-1, (h, w))
    inds = asindices(wg)
    obj = {(choice(remc), ij) for ij in inds}
    obj = sfilter(obj, lambda cij: cij[1][0] >= cij[1][1])
    obj = obj | dmirror(obj)
    wg = paint(wg, obj)
    gi = hconcat(wg, vmirror(wg))
    gi = vconcat(gi, hmirror(gi))
    go = identity(gi)
    for k in range(unifint(diff_lb, diff_ub, (1, (h*w)//25))):
        oh = unifint(diff_lb, diff_ub, (1, h))
        ow = unifint(diff_lb, diff_ub, (1, w))
        loci = randint(0, h-oh)
        locj = randint(0, w-ow)
        if choice((True, False)):
            loc = (loci, randint(0, 2*w-ow))
        else:
            loc = (randint(0, 2*h-oh), locj)
        bd = backdrop({loc, add(loc, (oh-1, ow-1))})
        gi = fill(gi, 0, bd)
    mf = choice((identity, rot90, rot180, rot270, dmirror, cmirror, vmirror, hmirror))
    gi = mf(gi)
    go = mf(go)
    gi = crop(gi, (2, 2), decrement(decrement(shape(gi))))
    go = crop(go, (2, 2), decrement(decrement(shape(go))))
    gi, go = rot180(gi), rot180(go)
    return {'input': gi, 'output': go}


def generate_af22c60d(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (7, 16))
    w = h
    copts = remove(0, interval(0, 10, 1))
    nc = unifint(diff_lb, diff_ub, (2, len(copts)))
    remc = sample(copts, nc)
    wg = canvas(-1, (h, w))
    inds = asindices(wg)
    obj = {(choice(remc), ij) for ij in inds}
    obj = sfilter(obj, lambda cij: cij[1][0] >= cij[1][1])
    obj = obj | dmirror(obj)
    wg = paint(wg, obj)
    gi = hconcat(wg, vmirror(wg))
    gi = vconcat(gi, hmirror(gi))
    go = identity(gi)
    for k in range(unifint(diff_lb, diff_ub, (1, (h*w)//25))):
        oh = unifint(diff_lb, diff_ub, (1, h))
        ow = unifint(diff_lb, diff_ub, (1, w))
        loci = randint(0, h-oh)
        locj = randint(0, w-ow)
        if choice((True, False)):
            loc = (loci, randint(0, 2*w-ow))
        else:
            loc = (randint(0, 2*h-oh), locj)
        bd = backdrop({loc, add(loc, (oh-1, ow-1))})
        gi = fill(gi, 0, bd)
    mf = choice((identity, rot90, rot180, rot270, dmirror, cmirror, vmirror, hmirror))
    gi = mf(gi)
    go = mf(go)
    gi = crop(gi, (2, 2), decrement(decrement(shape(gi))))
    go = crop(go, (2, 2), decrement(decrement(shape(go))))
    gi, go = rot180(gi), rot180(go)
    return {'input': gi, 'output': go}


def generate_e78887d1(diff_lb, diff_ub):
    oh = unifint(diff_lb, diff_ub, (2, 5))
    ow = unifint(diff_lb, diff_ub, (2, 5))
    nh = unifint(diff_lb, diff_ub, (1, 30//(oh+1)))
    nw = unifint(diff_lb, diff_ub, (2, 30//(ow+1)))
    h = unifint(diff_lb, diff_ub, ((oh+1)*nh, 30))
    w = unifint(diff_lb, diff_ub, ((ow+1)*nw, 30))
    bgc = randint(0, 9)
    remc = remove(bgc, interval(0, 10, 1))
    nc = unifint(diff_lb, diff_ub, (2, len(remc)))
    remc = sample(remc, nc)
    gi = canvas(bgc, (h, w))
    ispacs = [1 for k in range(nh)] + [0]
    jspacs = [1 for k in range(nw)] + [0]
    while sum(ispacs) + oh * nh < h:
        idx = randint(0, nh)
        ispacs[idx] += 1
    while sum(jspacs) + ow * nw < w:
        idx = randint(0, nw)
        jspacs[idx] += 1
    bnds = asindices(canvas(-1, (oh, ow)))
    ilocs = [sum(ispacs[:i+1]) + i * oh for i in range(nh)]
    jlocs = [sum(jspacs[:j+1]) + j * ow for j in range(nw)]
    objsa = []
    cola = []
    for i in ilocs:
        for j in jlocs:
            obj = set(sample(totuple(bnds), randint(oh+ow-1, oh*ow-1)))
            while shape(obj) != (oh, ow):
                obj.add(choice(totuple((bnds-obj)&mapply(neighbors, obj))))
            col = choice(remc)
            gi = fill(gi, col, shift(obj, (i, j)))
            if i == ilocs[-1]:
                objsa.append(obj)
                cola.append(col)
    go = canvas(bgc, (oh, w))
    for col, obj, j in zip(cola, objsa[1:] + objsa[:1], jlocs):
        go = fill(go, col, shift(obj, (0, j)))
    return {'input': gi, 'output': go}


def generate_e760a62e(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (8, 30))
    w = unifint(diff_lb, diff_ub, (8, 30))
    copts = remove(6, interval(0, 10, 1))
    bgc, linc = sample(copts, 2)
    remc = difference(copts, (bgc, linc))
    nc = unifint(diff_lb, diff_ub, (2, len(remc)))
    remc = sample(remc, nc)
    nif = unifint(diff_lb, diff_ub, (2, h//3))
    njf = unifint(diff_lb, diff_ub, (2, w//3))
    icands = interval(0, h, 1)
    ilocs = []
    for k in range(nif):
        if len(icands) == 0:
            break
        i = choice(icands)
        icands = difference(icands, (i-2, i-1, i, i+1, i+2))
        ilocs.append(i)
    jcands = interval(0, w, 1)
    jlocs = []
    for k in range(njf):
        if len(jcands) == 0:
            break
        j = choice(jcands)
        jcands = difference(jcands, (j-2, j-1, j, j+1, i+2))
        jlocs.append(j)
    gi = canvas(bgc, (h, w))
    for i in ilocs:
        gi = fill(gi, linc, hfrontier((i, 0)))
    for j in jlocs:
        gi = fill(gi, linc, vfrontier((0, j)))
    go = identity(gi)
    wg = hconcat(gi, canvas(linc, (h, w)))
    objs = objects(wg, T, F, T)
    noccs = unifint(diff_lb, diff_ub, (1, (len(ilocs) * len(jlocs)) // 2))
    for k in range(noccs):
        if len(objs) == 0:
            break
        obj = choice(totuple(objs))
        remos = remove(obj, objs)
        cands = sfilter(remos, fork(either, rbind(hmatching, obj), rbind(vmatching, obj)))
        if len(cands) == 0:
            continue
        neps = randint(1, min(2, len(cands)))
        neps = 1
        eps = sample(totuple(cands), neps)
        col = choice(remc)
        for o in [obj] + list(eps):
            gi = fill(gi, col, {choice(totuple(o))})
        objs = difference(remove(obj, objs), eps)
    wg2 = hconcat(gi, canvas(linc, (h, w)))
    objs2 = objects(wg2, F, F, T)
    counter = dict()
    ofli = ofcolor(gi, linc)
    go = identity(gi)
    for col in remove(bgc, palette(merge(objs2))):
        ofc = sfilter(objs2, lambda o: col in palette(o))
        prd = product(ofc, ofc)
        ss = set()
        for a, b in prd:
            if hmatching(a, b) or vmatching(a, b):
                subs = backdrop(combine(a, b)) - ofli
                go = fill(go, col, subs)
                ss = combine(ss, subs)
        for ij in ss:
            if ij in counter:
                counter[ij] += 1
            else:
                counter[ij] = 1
    go = fill(go, 6, {k for k, v in counter.items() if v > 1})
    return {'input': gi, 'output': go}


def generate_bf89d739(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (5, 30))
    w = unifint(diff_lb, diff_ub, (5, 30))
    j = randint(2, w-3)
    oh = unifint(diff_lb, diff_ub, (3, h))
    i = randint(0, h-oh)
    i2 = i + oh - 1
    copts = remove(3, interval(0, 10, 1))
    bgc = choice(copts)
    remc = remove(bgc, copts)
    nc = unifint(diff_lb, diff_ub, (1, len(remc)))
    remc = sample(remc, nc)
    gi = canvas(bgc, (h, w))
    l1 = (i, j)
    l2 = (i2, j)
    gi = fill(gi, choice(remc), {l1})
    gi = fill(gi, choice(remc), {l2})
    icands = interval(i+1, i2, 1)
    jcands = interval(0, j-1, 1) + interval(j+2, w, 1)
    mx = min(len(icands), len(jcands))
    nlocs = unifint(diff_lb, diff_ub, (1, max(1, mx//3*2)))
    ilocs = sample(icands, nlocs)
    jlocs = sample(jcands, nlocs)
    for ii, jj in zip(ilocs, jlocs):
        col = choice(remc)
        gi = fill(gi, col, {(ii, jj)})
    go = fill(gi, 3, connect(l1, l2) - {l1, l2})
    for ii, jj in zip(ilocs, jlocs):
        go = fill(go, 3, connect((ii, jj), (ii, j)) - {(ii, jj), (ii, j)})
    mf = choice((identity, dmirror))
    gi = mf(gi)
    go = mf(go)
    return {'input': gi, 'output': go}


def generate_d4c90558(diff_lb, diff_ub):
    while True:
        h = unifint(diff_lb, diff_ub, (10, 30))
        w = unifint(diff_lb, diff_ub, (10, 30))
        bgc, indic = sample(interval(0, 10, 1), 2)
        remc = difference(interval(0, 10, 1), (bgc, indic))
        ncols = unifint(diff_lb, diff_ub, (2, len(remc)))
        cols = sample(remc, ncols)
        gi = canvas(bgc, (h, w))
        tr = 0
        maxtr = 5 * ncols
        succ = 0
        inds = asindices(gi)
        mpr = dict()
        while tr < maxtr and succ < ncols:
            tr += 1
            oh = randint(4, h//2)
            ow = randint(4, w//2)
            loci = randint(0, h-oh)
            locj = randint(0, w-ow)
            loc = (loci, locj)
            bd = backdrop({loc, add(loc, (oh-1, ow-1))})
            if bd.issubset(inds):
                succ += 1
                col = choice(cols)
                gi = fill(gi, col, bd)
                cols = remove(col, cols)
                inds = inds - backdrop(outbox(bd))
                oh2 = unifint(diff_lb, diff_ub, (2, oh-2))
                ow2 = unifint(diff_lb, diff_ub, (2, ow-2))
                loci2 = randint(loci+1, loci+oh-oh2-1)
                locj2 = randint(locj+1, locj+ow-ow2-1)
                loc2 = (loci2, locj2)
                bd2 = backdrop({loc2, add(loc2, (oh2-1, ow2-1))})
                gi = fill(gi, bgc, bd2)
                mpr[col] = bd2
        mpr2 = list(mpr.items())
        colo = apply(first, mpr2)
        sizes = apply(compose(len, last), mpr2)
        cnts = [randint(1, min(30, s-1)) for s in sizes]
        if len(set(cnts)) < len(cnts) or len(cnts) < 2:
            continue
        go = canvas(bgc, (len(mpr), max(cnts)))
        prd = sorted(list(zip(colo, cnts)), key=last)
        for i, (col, cnt) in enumerate(prd):
            st = mpr[col]
            subs = sample(totuple(st), cnt)
            gi = fill(gi, indic, subs)
            go = fill(go, col, connect((i, 0), (i, cnt-1)))
        break
    return {'input': gi, 'output': go}


def generate_bf699163(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (6, 30))
    w = unifint(diff_lb, diff_ub, (6, 30))
    copts = interval(0, 10, 1)
    bgc, objc, indic = sample(copts, 3)
    remc = difference(copts, (bgc, objc, indic))
    gi = canvas(bgc, (h, w))
    oh = randint(2, h//3)
    ow = randint(2, w//3)
    bnds = asindices(canvas(-1, (oh, ow)))
    obj = {(choice(totuple(bnds)))}
    nc = randint(oh+ow-1, oh*ow-1)
    for k in range(nc-1):
        obj.add(choice(totuple((bnds-obj)&mapply(neighbors, obj))))
    obj = normalize(obj)
    oh, ow = shape(obj)
    loci = randint(h//2, h-oh)
    locj = randint(w//2, w-ow)
    loc = (loci, locj)
    bxloci = randint(loci-3, loci-1)
    bxlocj = randint(locj-3, locj-1)
    bxloci2 = randint(loci+oh+1, h+1)
    bxlocj2 = randint(locj+ow+1, w+1)
    bx = box({(bxloci, bxlocj), (bxloci2, bxlocj2)})
    go = fill(canvas(bgc, shape(obj)), objc, obj)
    obj = shift(obj, loc)
    gi = fill(gi, objc, obj)
    gi = fill(gi, indic, bx)
    bxi = bx & asindices(gi)
    ntorem = randint(2, max(2, len(bxi)//4))
    holes = sample(totuple(bxi), ntorem)
    gi = fill(gi, bgc, holes)
    inds = asindices(gi) - backdrop(bx)
    nobjs = unifint(diff_lb, diff_ub, (0, len(remc)))
    remc = sample(remc, nobjs)
    tr = 0
    succ = 0
    maxtr = 5 * nobjs
    while tr < maxtr and succ < nobjs:
        tr += 1
        oh = randint(2, h//3)
        ow = randint(2, w//3)
        bnds = asindices(canvas(-1, (oh, ow)))
        obj = {(choice(totuple(bnds)))}
        nc = randint(oh+ow-1, oh*ow-1)
        for k in range(nc-1):
            obj.add(choice(totuple((bnds-obj)&mapply(neighbors, obj))))
        oh, ow = shape(obj)
        loci = randint(0, h-oh)
        locj = randint(0, w-ow)
        obj = shift(obj, (loci, locj))
        if obj.issubset(inds):
            col = remc[succ]
            succ += 1
            inds = inds - obj
            gi = fill(gi, col, obj)
    mf = choice((identity, rot90, rot180, rot270, dmirror, cmirror, vmirror, hmirror))
    gi = mf(gi)
    go = mf(go)
    return {'input': gi, 'output': go}


def generate_692cd3b6(diff_lb, diff_ub):
    h = unifint(diff_lb, diff_ub, (9, 30))
    w = unifint(diff_lb, diff_ub, (9, 30))
    loci1 = randint(2, h-7)
    locj1 = randint(2, w-7)
    loci2 = randint(loci1+4, h-3)
    locj2 = randint(locj1+4, w-3)
    loc1 = (loci1, locj1)
    loc2 = (loci2, locj2)
    copts = remove(4, interval(0, 10, 1))
    bgc, dc1, dc2, nc1, nc2 = sample(copts, 5)
    gi = canvas(bgc, (h, w))
    gi = fill(gi, dc1, {loc1})
    gi = fill(gi, dc2, {loc2})
    h1 = choice(totuple(dneighbors(loc1)))
    h2 = choice(totuple(dneighbors(loc2)))
    gi = fill(gi, nc1, remove(h1, neighbors(loc1)))
    gi = fill(gi, nc2, remove(h2, neighbors(loc2)))
    d1 = subtract(h1, loc1)
    d2 = subtract(h2, loc2)
    ofc = ofcolor(gi, bgc)
    sp1 = add(h1, d1)
    sp2 = add(h2, d2)
    bd = backdrop({sp1, sp2})
    go = fill(gi, 4, {h1, h2, sp1, sp2})
    toco1 = mapply(rbind(shoot, invert(d1)), insert(loc1, ineighbors(loc1)))
    toco2 = mapply(rbind(shoot, invert(d2)), insert(loc2, ineighbors(loc2)))
    toco = toco1 | toco2
    go = fill(go, 4, (bd & ofc) - toco)
    mf = choice((identity, rot90, rot180, rot270, dmirror, cmirror, vmirror, hmirror))
    gi = mf(gi)
    go = mf(go)
    return {'input': gi, 'output': go}







################################################
################################################

import traceback
import tqdm

def format_grid(grid):
    return tuple(tuple(row) for row in grid)


def get_data(path):
    data = {}
    file_names = os.listdir(path)
    num_files = len(file_names)
    for file_name in tqdm.tqdm(file_names, total=num_files):
        task_path = os.path.join(path, file_name)
        task_name = file_name.rstrip('.json')
        with open(task_path) as fp:
            task = json.load(fp)
        data[task_name] = task
    data_formatted = {'train': dict(), 'test': dict()}
    for task_name, task in data.items():
        for group in ['train', 'test']:
            task_formatted = []
            for example in task[group]:
                example_formatted = {
                    'input': format_grid(example['input']),
                    'output': format_grid(example['output'])
                }
                task_formatted.append(example_formatted)
            data_formatted[group][task_name] = task_formatted
    return data_formatted


def verify_formatting(grid):
    if not isinstance(grid, tuple):
        return False, 'not a grid'
    if not len(grid) > 0:
        return False, 'empty'
    if not isinstance(grid[0], tuple):
        return False, 'faulty rows'
    if not len(grid[0]) > 0:
        return False, 'empty rows'
    if not len(set([len(r) for r in grid])) == 1:
        return False, 'unequally sized rows'
    if not max(shape(grid)) <= 30:
        return False, 'too large'
    if not all([all([0 <= x <= 9 for x in r]) for r in grid]):
        return False, 'invalid symbols'
    return True, ''


def plot_task(task):
    """ plots a task """
    cmap = ListedColormap([
        '#000', '#0074D9', '#FF4136', '#2ECC40', '#FFDC00',
        '#AAAAAA', '#F012BE', '#FF851B', '#7FDBFF', '#870C25'
    ])
    norm = Normalize(vmin=0, vmax=9)
    args = {'cmap': cmap, 'norm': norm}
    height = 2
    width = len(task)
    figure_size = (width * 4, height * 4)
    figure, axes = plt.subplots(height, width, figsize=figure_size)
    if width == 1:
        axes[0].imshow(task[0]['input'], **args)
        axes[1].imshow(task[0]['output'], **args)
        axes[0].axis('off')
        axes[1].axis('off')
    else:
        for column, example in enumerate(task):
            axes[0, column].imshow(example['input'], **args)
            axes[1, column].imshow(example['output'], **args)
            axes[0, column].axis('off')
            axes[1, column].axis('off')
    figure.set_facecolor('#1E1E1E')
    plt.subplots_adjust(wspace=0.1, hspace=0.1)
    plt.show()


def stressgen(gen, n):
    a = [gen(0, 1) for k in range(n)]
    b = [gen(0, 0.1) for k in range(n)]
    c = [gen(0.9, 1) for k in range(n)]
    return a + b + c
    

def debugger(data, key, xx=5):
    print(key)
    try:
        generator = eval(f'generate_{key}')
    except:
        print('generator not defined yet!')
        generator = lambda diff_lb, diff_ub: {'input': ((0,),), 'output': ((0,),)}
    original = data['train'][key] + data['test'][key]
    generated = stressgen(generator, xx)
    try:
        verifier = getattr(verifiers_eval, f'verify_{key}')
    except:
        print('verifier not defined yet!')
        verifier = identity
    for groupname, group in {'original': original, 'generated': generated}.items():
        toplot_orig = []
        toplot_pred = []
        arr = []
        for ex in group:
            succ = True
            try:
                assert verify_formatting(ex['input'])[0]
                assert verify_formatting(ex['output'])[0]
                toplot_orig.append(ex)
            except:
                succ = False
                toplot_orig.append({'input': ((0,),), 'output': ((0,),)})
            try:
                pred = verifier(ex['input'])
                assert verify_formatting(pred)
            except:
                traceback.print_exc()
                succ = False
                pred = ((0,),)
            try:
                assert pred == ex['output']
            except:
                succ = False
            toplot_pred.append({'input': ex['input'], 'output': pred})
            arr.append(succ)
        if False not in arr:
            print(f'{groupname}: seems legit!')
        else:
            r = (len(arr)-sum(arr))/len(arr)
            print(f'{groupname}: failed on {len(arr)-sum(arr)}/{len(arr)} ({r*100:.0f}%)')
            print('expected:')
            plot_task(toplot_orig[:8])
            print('predicted:')
            print(' '.join(list(map(str, arr[:8]))))
            plot_task(toplot_pred[:8])
        print('\n\n')

