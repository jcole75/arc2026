# from arc_constants import *
from .dsl import *



def verify_00576224(I):
    r1 = hconcat(hconcat(I, I), I)
    vmi = vmirror(I)
    r2 = hconcat(hconcat(vmi, vmi), vmi)
    O = vconcat(vconcat(r1, r2), r1)
    return O


def verify_009d5c81(I):
    lc = leastcolor(I)
    ofcb = ofcolor(I, lc)
    ofc = toindices(normalize(ofcb))
    tbt = asindices(canvas(NEG_ONE, THREE_BY_THREE))
    a = difference(tbt, corners(tbt))
    b = difference(tbt, insert(astuple(ONE, TWO), insert(RIGHT, initset(DOWN))))
    c = difference(tbt, insert(UNITY, insert(TWO_BY_ZERO, initset(TWO_BY_TWO))))
    fns = insert(identity, insert(cmirror, insert(dmirror, insert(hmirror, initset(vmirror)))))
    resx = rapply(fns, ofc)
    ca = contained(a, resx)
    cb = contained(b, resx)
    cc = contained(c, resx)
    mc = mostcolor(I)
    col = add(add(multiply(ca, TWO), multiply(cb, THREE)), multiply(cc, SEVEN))
    wg = fill(I, col, difference(asindices(I), ofcolor(I, mc)))
    O = fill(wg, mc, ofcb)
    return O


def verify_00dbd492(I):
    mc = mostcolor(I)
    objs = objects(I, T, F, F)
    mcobjs = sfilter(colorfilter(objs, mc), fork(equality, toindices, fork(remove, center, backdrop)))
    r1 = mfilter(mcobjs, matcher(width, THREE))
    r2 = mfilter(mcobjs, matcher(width, FIVE))
    r3 = mfilter(mcobjs, matcher(width, SEVEN))
    wg1 = fill(I, EIGHT, r1)
    wg2 = fill(wg1, FOUR, r2)
    O = fill(wg2, THREE, r3)
    return O


def verify_03560426(I):
    go = canvas(mostcolor(tophalf(I)), shape(I))
    objs = objects(I, T, F, T)
    fila = compose(first, last)
    lala = compose(last, last)
    objf = compose(rbind(argmin, leftmost), first)
    f1 = fork(remove, objf, first)
    f2 = chain(decrement, shape, objf)
    f3 = fork(add, lala, f2)
    f4 = fork(shift, compose(normalize, objf), lala)
    f5 = fork(paint, fila, f4)
    f = fork(astuple, f1, fork(astuple, f5, f3))
    ff = power(f, size(objs))
    O = first(last(ff(astuple(objs, astuple(go, ORIGIN)))))
    return O


def verify_05a7bcf2(I):
    fnts = frontiers(I)
    ishori = greater(size(sfilter(fnts, hline)), size(sfilter(fnts, vline)))
    amf1 = branch(ishori, identity, dmirror)
    wgxx = amf1(I)
    hlins = sfilter(frontiers(wgxx), hline)
    mc = mostcolor(I)
    copts = remove(mc, palette(merge(hlins)))
    morec = argmax(copts, lbind(colorcount, I))
    lec = argmin(copts, lbind(colorcount, I))
    isflip = greater(uppermost(ofcolor(wgxx, lec)), uppermost(ofcolor(wgxx, morec)))
    amf2 = branch(isflip, hmirror, identity)
    wg = amf2(wgxx)
    objs = objects(wg, T, F, T)
    cols = remove(mc, palette(I))
    objc = argmin(cols, compose(uppermost, lbind(ofcolor, wg)))
    scatterc = argmax(cols, compose(lowermost, lbind(ofcolor, wg)))
    linc = other(remove(scatterc, cols), objc)
    dobjs = colorfilter(objs, objc)
    go = fill(wg, THREE, merge(dobjs))
    brr = ofcolor(wg, linc)
    x = uppermost(brr)
    h = height(go)
    objg = rbind(rbind(rbind(objects, F), F), T)
    fifi = compose(first, first)
    f1 = lbind(astuple, decrement(x))
    f2 = chain(initset, f1, rightmost)
    f3 = compose(backdrop, fork(insert, ulcorner, f2))
    f4 = fork(difference, compose(f3, fifi), compose(toindices, fifi))
    f5 = fork(paint, last, compose(lbind(recolor, NEG_ONE), f4))
    f6 = rbind(adjacent, brr)
    f7 = chain(rbind(colorfilter, NEG_ONE), objg, f5)
    mxof = compose(rbind(mfilter, f6), f7)
    f8 = fork(paint, last, compose(lbind(recolor, objc), mxof))
    f9 = fork(paint, f8, compose(lbind(recolor, THREE), fifi))
    innerf = fork(astuple, fork(remove, fifi, first), f9)
    ast = astuple(dobjs, go)
    ff = power(innerf, size(dobjs))
    go2 = dmirror(last(ff(ast)))
    sccc = compose(size, rbind(sfilter, matcher(identity, scatterc)))
    lincir = compose(lbind(rbind(interval, ONE), ZERO), size)
    linci = chain(first, rbind(extract, matcher(last, linc)), fork(pair, lincir, identity))
    upto1a = fork(pair, lincir, identity)
    upto1b = chain(rbind(compose, first), lbind(lbind, greater), linci)
    upto1 = fork(sfilter, upto1a, upto1b)
    upto = compose(lbind(apply, last), upto1)
    g1 = lbind(repeat, linc)
    g2 = lbind(subtract, h)
    g3 = fork(add, linci, sccc)
    g4 = chain(g1, g2, g3)
    g5 = compose(lbind(repeat, scatterc), sccc)
    abcf = fork(combine, fork(combine, upto, g4), g5)
    flf = lbind(contained, THREE)
    xxf = rbind(rbind(branch, identity), abcf)
    xxf2 = compose(xxf, flf)
    rowf = compose(first, fork(rapply, compose(initset, xxf2), identity))
    gox = apply(rowf, go2)
    O = amf1(amf2(dmirror(gox)))
    return O


def verify_0692e18c(I):
    shp = shape(I)
    locs = difference(asindices(I), ofcolor(I, ZERO))
    fgc = other(palette(I), ZERO)
    go = canvas(ZERO, multiply(shp, shp))
    dlt = difference(asindices(I), locs)
    ff = compose(lbind(shift, dlt), rbind(multiply, shp))
    O = fill(go, fgc, mapply(ff, locs))
    return O


def verify_070dd51e(I):
    objs = objects(I, T, F, T)
    cff = compose(lbind(colorfilter, objs), color)
    g1 = lbind(lbind, hmatching)
    g2 = lbind(lbind, vmatching)
    f4 = fork(lbind(fork, either), g1, g2)
    exf = fork(extract, cff, f4)
    f3 = compose(center, exf)
    f1 = fork(connect, center, f3)
    of = fork(recolor, color, f1)
    res = sfilter(apply(of, objs), compose(rbind(greater, TWO), size))
    aa = mfilter(res, hline)
    bb = mfilter(res, vline)
    wg = paint(I, aa)
    O = paint(wg, bb)
    return O


def verify_08573cc6(I):
    bgc = mostcolor(I)
    objs = objects(I, F, F, T)
    dot = argmin(objs, size)
    otho = argmax(objs, size)
    c1 = first(argmin(otho, compose(last, last)))
    c2 = first(argmax(otho, compose(last, last)))
    loc2 = center(dot)
    go = fill(I, bgc, otho)
    aa = combine(astuple(LEFT, DOWN), astuple(RIGHT, UP))
    bb = combine(astuple(DOWN, RIGHT), astuple(UP, LEFT))
    itv = interval(ZERO, FOUR, ONE)
    f1 = lbind(extract, pair(itv, aa))
    f2 = lbind(extract, pair(itv, bb))
    f3 = chain(first, f1, lbind(matcher, last))
    mpr = chain(last, f2, compose(lbind(matcher, first), f3))
    fila = compose(first, last)
    fifi = compose(first, first)
    lafi = compose(last, first)
    epf = fork(add, fifi, fork(multiply, lafi, fila))
    lnf = fork(connect, fifi, epf)
    colf1 = rbind(rbind(branch, c2), c1)
    colf2 = compose(colf1, fork(equality, fila, chain(double, halve, fila)))
    kk1 = fork(astuple, epf, compose(mpr, lafi))
    innerf = fork(paint, compose(last, last), fork(recolor, colf2, fork(remove, fifi, lnf)))
    kk2 = fork(astuple, compose(increment, fila), innerf)
    fun = fork(astuple, kk1, kk2)
    stapa = astuple(astuple(loc2, LEFT), astuple(TWO, go))
    fff = power(fun, max(shape(I)))
    gox = last(last(fff(stapa)))
    objs2 = objects(gox, F, F, T)
    toco = mfilter(objs2, chain(flip, lbind(contained, color(dot)), palette))
    O = fill(gox, bgc, toco)
    return O


def verify_0934a4d8(I):
    objs = objects(I, T, F, F)
    cols = apply(color, totuple(objs))
    ff2 = chain(size, lbind(sfilter, cols), lbind(matcher, identity))
    ff = matcher(ff2, ONE)
    lcc = argmin(sfilter(palette(I), ff), lbind(colorcount, I))
    x1 = matcher(first, lcc)
    x2 = compose(flip, x1)
    x3 = rbind(sfilter, x2)
    x4 = compose(x3, asobject)
    wg1 = paint(I, shift(x4(vmirror(I)), ZERO_BY_TWO))
    wg2 = paint(wg1, shift(x4(hmirror(I)), TWO_BY_ZERO))
    wg3 = paint(wg2, shift(x4(vmirror(hmirror(I))), TWO_BY_TWO))
    wg4 = paint(wg3, shift(x4(hmirror(vmirror(I))), TWO_BY_TWO))
    x13 = ofcolor(I, lcc)
    O = subgrid(x13, wg4)
    return O


def verify_09c534e7(I):
    objs = objects(I, F, F, T)
    k1 = rbind(lbind(chain, size), neighbors)
    k2 = lbind(rbind, difference)
    k3 = chain(k1, k2, toindices)
    k4 = fork(sfilter, toindices, compose(rbind(matcher, ZERO), k3))
    fun = fork(recolor, leastcolor, k4)
    res = mapply(fun, objs)
    O = paint(I, res)
    return O


def verify_0a1d4ef5(I):
    bobjs = objects(I, T, F, F)
    ofu = compose(flip, fork(equality, size, fork(multiply, height, width)))
    fibu = compose(rbind(sfilter, ofu), lbind(colorfilter, bobjs))
    fifu = chain(positive, size, fibu)
    nonsqc = sfilter(palette(I), fifu)
    wast = mapply(lbind(ofcolor, I), nonsqc)
    gob = fill(I, NEG_TWO, wast)
    go = fill(gob, NEG_ONE, merge(frontiers(gob)))
    objsxb = objects(go, T, F, F)
    objsx = difference(objsxb, colorfilter(objsxb, NEG_ONE))
    ff4 = compose(lbind(mfilter, objsx), lbind(lbind, adjacent))
    ff3 = fork(combine, identity, ff4)
    objsx2 = apply(ff3, objsx)
    ff2 = compose(rbind(argmin, matcher(identity, NEG_TWO)), palette)
    ff1 = fork(recolor, ff2, identity)
    resx = mapply(ff1, objsx2)
    got = paint(go, resx)
    ff = fork(recolor, color, compose(initset, ulcorner))
    resxx = mapply(ff, sfilter(objects(got, T, F, F), compose(flip, matcher(color, NEG_ONE))))
    O = compress(paint(canvas(NEG_TWO, shape(I)), resxx))
    return O


def verify_0a2355a6(I):
    x1 = objects(I, T, F, T)
    x2 = rbind(objects, T)
    x3 = rbind(x2, F)
    x4 = rbind(x3, T)
    x5 = rbind(subgrid, I)
    x6 = lbind(rbind, bordering)
    x7 = compose(x4, x5)
    x8 = compose(x6, x5)
    x9 = fork(sfilter, x7, x8)
    x10 = fork(difference, x7, x9)
    x11 = compose(size, x10)
    x12 = lbind(mfilter, x1)
    x13 = lbind(matcher, x11)
    x14 = compose(x12, x13)
    x15 = x14(ONE)
    x16 = x14(TWO)
    x17 = x14(THREE)
    x18 = x14(FOUR)
    x19 = fill(I, ONE, x15)
    x20 = fill(x19, THREE, x16)
    x21 = fill(x20, TWO, x17)
    O = fill(x21, FOUR, x18)
    return O


def verify_0b17323b(I):
    obj = toindices(merge(fgpartition(I)))
    cond = contained(ulcorner(obj), obj)
    mf = branch(cond, identity, hmirror)
    wg = mf(I)
    objx = toindices(merge(fgpartition(wg)))
    period = divide(decrement(height(objx)), decrement(size(objx)))
    ulc = ulcorner(objx)
    lrc = lrcorner(objx)
    tg = fork(astuple, identity, identity)
    f1 = lbind(subtract, ulc)
    f2 = lbind(add, lrc)
    f3 = chain(f1, lbind(multiply, period), tg)
    f4 = chain(f2, lbind(multiply, period), tg)
    itv = interval(ZERO, multiply(THREE, TEN), ONE)
    res = combine(apply(f3, itv), apply(f4, itv))
    O = mf(underfill(wg, TWO, res))
    return O


def verify_0bb8deee(I):
    f = merge(frontiers(I))
    fc = color(f)
    wg = canvas(fc, shape(I))
    g = hconcat(I, wg)
    objs = objects(g, F, T, T)
    fifu1 = chain(lbind(sfilter, objs), rbind(compose, palette), lbind(lbind, contained))
    fifu = compose(chain(positive, decrement, size), fifu1)
    lc = extract(palette(merge(objs)), fifu)
    f1 = chain(lbind(canvas, lc), double, shape)
    f2 = compose(asobject, rbind(subgrid, I))
    subf1 = chain(asobject, compress, fork(paint, f1, f2))
    subf = fork(shift, subf1, ulcorner)
    res = mapply(subf, objs)
    O = compress(paint(wg, res))
    return O


def verify_0becf7df(I):
    objs = objects(I, F, T, T)
    fifu = fork(both, matcher(size, FOUR), matcher(shape, TWO_BY_TWO))
    sobj = extract(objs, fifu)
    sobjg = subgrid(sobj, I)
    c1 = index(sobjg, ORIGIN)
    c2 = index(sobjg, RIGHT)
    c3 = index(sobjg, DOWN)
    c4 = index(sobjg, UNITY)
    ofc1 = ofcolor(I, c1)
    ofc2 = ofcolor(I, c2)
    ofc3 = ofcolor(I, c3)
    ofc4 = ofcolor(I, c4)
    wg1 = fill(I, c2, ofc1)
    wg2 = fill(wg1, c1, ofc2)
    wg3 = fill(wg2, c4, ofc3)
    wg4 = fill(wg3, c3, ofc4)
    O = paint(wg4, sobj)
    return O


def verify_0c786b71(I):
    go = hconcat(vmirror(I), I)
    O = vconcat(hmirror(go), go)
    return O


def verify_0c9aba6e(I):
    f = frontiers(I)
    c = positive(size(sfilter(f, hline)))
    mf = branch(c, identity, dmirror)
    wg = mf(I)
    a = tophalf(wg)
    b = bottomhalf(wg)
    col = first(intersection(palette(a), palette(b)))
    ofca = ofcolor(a, col)
    ofcb = ofcolor(b, col)
    wg2 = canvas(col, shape(a))
    locs = intersection(ofca, ofcb)
    O = mf(fill(wg2, EIGHT, locs))
    return O


def verify_0d87d2a6(I):
    objsb = objects(I, T, F, F)
    bx = box(asindices(I))
    mc = mostcolor(toobject(bx, I))
    objs = difference(objsb, colorfilter(objsb, mc))
    dotsb = sizefilter(objs, ONE)
    dots = merge(dotsb)
    dotsi = toindices(dots)
    c1 = fork(either, hline, vline)
    c2 = chain(positive, size, rbind(difference, bx))
    fronts = mfilter(prapply(connect, dotsi, dotsi), fork(both, c1, c2))
    sqs = difference(objs, dotsb)
    dotc = color(dots)
    go = fill(I, dotc, fronts)
    fifu1 = compose(rbind(intersection, fronts), outbox)
    fifu = chain(positive, size, fifu1)
    O = fill(go, dotc, mfilter(apply(toindices, sqs), fifu))
    return O


def verify_0e671a1a(I):
    yloc = ofcolor(I, FOUR)
    ylocc = center(yloc)
    r = ofcolor(I, TWO)
    g = ofcolor(I, THREE)
    ifun = rbind(insert, yloc)
    bgxf = fork(difference, compose(box, ifun), ifun)
    rf1 = compose(rbind(combine, vfrontier(ylocc)), hfrontier)
    rf = fork(intersection, rf1, bgxf)
    gf1 = compose(rbind(combine, hfrontier(ylocc)), vfrontier)
    gf = fork(intersection, gf1, bgxf)
    res = mapply(rf, r) | mapply(gf, g)
    O = fill(I, FIVE, res)
    return O


def verify_0f63c0b9(I):
    fgobj = merge(fgpartition(I))
    inds = asindices(I)
    f1 = chain(rbind(intersection, inds), hfrontier, last)
    f = fork(recolor, first, f1)
    objs = apply(f, fgobj)
    bgc = mostcolor(I)
    toass = intersection(ofcolor(I, bgc), box(asindices(I)))
    go = paint(I, merge(objs))
    k1 = compose(lbind(rbind, manhattan), initset)
    k2 = compose(lbind(sfilter, objs), fork(matcher, k1, compose(lbind(valmin, objs), k1)))
    fun1 = chain(color, rbind(argmin, lowermost), k2)
    fun = fork(astuple, fun1, identity)
    res = apply(fun, toass)
    O = paint(go, res)
    return O


def verify_103eff5b(I):
    objs = objects(I, F, T, T)
    so = argmax(objs, numcolors)
    do = argmin(objs, numcolors)
    wg = paint(canvas(NEG_ONE, shape(so)), normalize(so))
    fac = divide(minimum(shape(do)), minimum(shape(so)))
    wg2 = upscale(wg, fac)
    farr = combine(astuple(wg2, rot90(wg2)), astuple(rot180(wg2), rot270(wg2)))
    ofun = compose(rbind(sfilter, compose(flip, matcher(first, NEG_ONE))), asobject)
    cands = apply(ofun, farr)
    amfb = compose(toindices, rbind(shift, ulcorner(do)))
    amf = matcher(amfb, toindices(do))
    res = argmax(cands, amf)
    O = paint(I, shift(res, ulcorner(do)))
    return O


def verify_11e1fe23(I):
    objs = objects(I, T, F, T)
    cp = center(merge(objs))
    c = initset(cp)
    go = fill(I, FIVE, c)
    nb = ineighbors(cp)
    innerf = compose(rbind(compose, initset), lbind(rbind, manhattan))
    f1 = chain(initset, lbind(argmin, nb), innerf)
    f = fork(recolor, color, f1)
    res = mapply(f, objs)
    O = paint(go, res)
    return O


def verify_12422b43(I):
    mc = mostcolor(I)
    p = colorcount(I, FIVE)
    objf = chain(rbind(sfilter, compose(flip, matcher(first, FIVE))), merge, fgpartition)
    o1 = objf(I)
    c1 = contained(ZERO, ulcorner(o1))
    mf1 = branch(c1, identity, cmirror)
    wg1 = mf1(I)
    o2 = objf(wg1)
    c2 = equality(uppermost(o2), ZERO)
    mf2 = branch(c2, identity, dmirror)
    wg2 = mf2(wg1)
    o3 = objf(wg2)
    fifu = chain(lbind(greater, p), first, last)
    pobj = sfilter(o3, fifu)
    h = height(wg2)
    oh = increment(lowermost(o3))
    f = chain(lbind(shift, pobj), toivec, compose(lbind(add, oh), rbind(multiply, p)))
    res = mapply(f, interval(ZERO, add(TWO, divide(h, p)), ONE))
    O = mf2(mf1(paint(wg2, res)))
    return O


def verify_12997ef3(I):
    objs = objects(I, T, T, T)
    obj = argmax(objs, size)
    bgc = mostcolor(I)
    nobj = normalize(obj)
    cc = canvas(bgc, shape(obj))
    dots = sizefilter(objs, ONE)
    c = portrait(merge(dots))
    ofun = branch(c, uppermost, leftmost)
    af1 = branch(c, identity, rot270)
    af2 = branch(c, identity, rot90)
    fun = chain(af2, lbind(paint, cc), rbind(recolor, nobj))
    carr = apply(color, order(dots, ofun))
    O = af1(merge(apply(fun, carr)))
    return O


def verify_12eac192(I):
    objs = objects(I, T, F, F)
    robjs = difference(objs, colorfilter(objs, ZERO))
    res = mfilter(robjs, compose(lbind(greater, THREE), size))
    O = fill(I, THREE, res)
    return O


def verify_136b0064(I):
    a = lefthalf(I)
    b = righthalf(I)
    ab = astuple(a, b)
    bgc = mostcolor(I)
    sour = argmin(ab, rbind(colorcount, bgc))
    dst = argmax(ab, rbind(colorcount, bgc))
    sour2 = paint(canvas(bgc, increment(shape(sour))), asobject(sour))
    w = width(sour2)
    sour3 = merge(hsplit(sour2, divide(w, FOUR)))
    objs = order(objects(sour3, T, T, T), uppermost)
    lc = leastcolor(dst)
    sp = add(DOWN, center(ofcolor(dst, lc)))
    A = insert(ORIGIN, dneighbors(UNITY))
    B = remove(RIGHT, neighbors(UNITY))
    C = insert(astuple(TWO, ONE), remove(UP_RIGHT, dneighbors(RIGHT)))
    D = insert(UNITY, insert(RIGHT, ineighbors(UNITY)))
    Ap = connect(ORIGIN, ZERO_BY_TWO)
    Bp = connect(ORIGIN, LEFT)
    Cp = connect(ORIGIN, DOWN)
    Dp = connect(ORIGIN, tojvec(invert(THREE)))
    arr1 = combine(astuple(A, B), astuple(C, D))
    arr2 = combine(astuple(Ap, Bp), astuple(Cp, Dp))
    arr12 = pair(arr1, arr2)
    arr3 = combine(astuple(astuple(ONE, TWO), DOWN_LEFT), astuple(TWO_BY_ZERO, astuple(ONE, invert(THREE))))
    arr13 = pair(arr1, arr3)
    mpr = chain(last, lbind(extract, arr12), lbind(matcher, first))
    mpr2 = chain(last, lbind(extract, arr13), lbind(matcher, first))
    fifila = chain(first, first, last)
    f1 = chain(toindices, normalize, fifila)
    lala = compose(last, last)
    f2 = fork(shift, compose(mpr, f1), lala)
    f3 = fork(paint, first, fork(recolor, compose(color, fifila), f2))
    fb1a = fork(remove, fifila, compose(first, last))
    fb1b = fork(add, lala, compose(mpr2, f1))
    fb1 = fork(astuple, fb1a, fb1b)
    f = fork(astuple, f3, fb1)
    ofun = power(f, size(objs))
    O = first(ofun(astuple(dst, astuple(objs, sp))))
    return O


def verify_13713586(I):
    p = partition(I)
    p2 = sfilter(p, matcher(compose(minimum, shape), ONE))
    dst = argmax(p2, size)
    p3 = remove(dst, p2)
    h = height(I)
    w = width(I)
    c1 = equality(uppermost(dst), decrement(h))
    c2 = equality(lowermost(dst), ZERO)
    c3 = equality(leftmost(dst), decrement(w))
    c4 = equality(rightmost(dst), ZERO)
    direc = astuple(subtract(c1, c2), subtract(c3, c4))
    f1 = compose(lbind(mapply, rbind(shoot, direc)), toindices)
    f = fork(recolor, color, f1)
    go = identity(I)
    xf = rbind(manhattan, dst)
    ft1 = fork(paint, first, chain(f, rbind(argmax, xf), last))
    ft2 = fork(remove, compose(rbind(argmax, xf), last), last)
    ft = fork(astuple, ft1, ft2)
    ftx = power(ft, size(p3))
    gox = first(ftx(astuple(go, p3)))
    O = paint(gox, dst)
    return O


def verify_137f0df0(I):
    objs = objects(I, T, F, F)
    am = argmax(objs, fork(multiply, height, width))
    remo = remove(am, objs)
    inds = toindices(merge(remo))
    dlt = delta(inds)
    f = apply(toindices, frontiers(I))
    f1 = mfilter(f, vline)
    f2 = mfilter(f, hline)
    f3 = intersection(f1, f2)
    go = fill(I, ONE, mapply(fork(combine, hfrontier, vfrontier), intersection(f3, dlt)))
    O = fill(go, TWO, dlt)
    return O


def verify_140c817e(I):
    objc = leastcolor(I)
    locs = ofcolor(I, objc)
    ff = fork(combine, hfrontier, vfrontier)
    res = mapply(ff, locs)
    go = fill(I, objc, res)
    go2 = fill(go, TWO, locs)
    O = fill(go2, THREE, mapply(ineighbors, locs))
    return O


def verify_14754a24(I):
    I2 = paint(canvas(FIVE, add(TWO, shape(I))), shift(asobject(I), UNITY))
    lc = leastcolor(I2)
    wg = replace(I2, lc, FIVE)
    obj = insert(UNITY, dneighbors(UNITY))
    objc = recolor(FIVE, obj)
    occs = occurrences(wg, objc)
    res = apply(lbind(shift, obj), occs)
    oflc = ofcolor(I2, lc)
    res2 = sfilter(res, chain(positive, size, lbind(intersection, oflc)))
    f1 = lbind(lbind, intersection)
    f2 = lbind(sfilter, res2)
    f3 = lbind(lbind(chain, positive), size)
    f4 = chain(f2, f3, f1)
    f5 = compose(rbind(colorcount, lc), rbind(toobject, I2))
    g2 = compose(rbind(valmax, f5), f4)
    f = fork(equality, f5, g2)
    res3 = mfilter(res2, f)
    O = trim(fill(fill(I2, TWO, res3), lc, oflc))
    return O


def verify_15113be4(I):
    fc = color(merge(frontiers(I)))
    wg = hconcat(I, canvas(fc, shape(I)))
    objs = objects(wg, F, F, T)
    am = argmax(objs, size)
    remo = remove(am, objs)
    col = first(intersection(palette(am), palette(merge(remo))))
    sg = subgrid(am, wg)
    colff = compose(flip, matcher(first, col))
    objxb = sfilter(asobject(downscale(sg, TWO)), colff)
    objx = toindices(objxb)
    f = chain(size, lbind(difference, objx), chain(toindices, rbind(sfilter, colff), normalize))
    res1 = apply(ulcorner, sfilter(remo, matcher(f, ZERO)))
    res = mapply(lbind(shift, objxb), res1)
    O = paint(I, res)
    return O


def verify_15663ba9(I):
    bgc = mostcolor(I)
    objs = objects(I, T, F, F)
    bgo = colorfilter(objs, bgc)
    inobjsb = sfilter(bgo, compose(flip, rbind(bordering, I)))
    outobjs = merge(difference(bgo, inobjsb))
    inobjs = merge(inobjsb)
    remos = difference(objs, bgo)
    remoi = mapply(toindices, remos)
    A = difference(remoi, mapply(dneighbors, toindices(inobjs)))
    B = difference(remoi, mapply(dneighbors, combine(toindices(outobjs), outbox(asindices(I)))))
    go = fill(I, FOUR, A)
    O = fill(go, TWO, B)
    return O


def verify_15696249(I):
    locs = mapply(toindices, frontiers(I))
    shp = shape(I)
    go = canvas(ZERO, multiply(shp, shp))
    gio = asobject(I)
    f = compose(lbind(shift, gio), rbind(multiply, shp))
    res = mapply(f, locs)
    O = paint(go, res)
    return O


def verify_16b78196(I):
    bgc = mostcolor(I)
    objs = objects(I, T, F, T)
    am = argmax(objs, size)
    cond = portrait(am)
    mf = branch(cond, dmirror, identity)
    wgb = mf(I)
    isuppermost1 = fork(connect, ulcorner, urcorner)
    isuppermost2 = compose(size, fork(difference, isuppermost1, toindices))
    isuppermost = matcher(isuppermost2, ZERO)
    getLb = compose(rbind(sfilter, matcher(last, ZERO)), toindices)
    getLL = compose(rbind(argmax, first), getLb)
    getUL = compose(rbind(argmin, first), getLb)
    objf = rbind(rbind(rbind(objects, T), F), T)
    obj2 = rbind(rbind(rbind(objects, F), F), T)
    f1 = rbind(argmax, size)
    f2 = lbind(chain, rbind(add, DOWN))
    f3 = lbind(lbind(fork, shift), identity)
    f4 = lbind(lbind, subtract)
    f5 = chain(f4, getLL, first)
    f6 = chain(f3, rbind(f2, getUL), f5)
    f7 = lbind(chain, size)
    f8 = fork(f7, chain(lbind(rbind, intersection), toindices, first), compose(lbind(compose, toindices), f6))
    f9 = compose(rbind(matcher, ZERO), f8)
    f10 = chain(toindices, rbind(shift, DOWN), first)
    f11 = chain(lbind(rbind, combine), toindices, first)
    f12 = fork(compose, f11, compose(lbind(compose, toindices), f6))
    f13 = fork(lbind(chain, size), compose(lbind(lbind, difference), f10), f12)
    f14 = compose(rbind(matcher, ZERO), f13)
    f15 = chain(lbind(matcher, width), width, first)
    f16 = fork(sfilter, last, fork(lbind(fork, both), fork(lbind(fork, both), f14, f9), f15))
    f17 = fork(rbind(branch, identity), chain(positive, size, f16), compose(rbind(compose, merge), f6))
    if2 = compose(first, fork(rapply, compose(initset, f17), f16))
    if1 = fork(combine, first, if2)
    innerf = fork(astuple, if1, fork(difference, last, f16))
    auf = chain(first, rbind(rapply, wgb), initset)
    xx1 = fork(remove, chain(f1, objf, auf), compose(objf, auf))
    xx2 = compose(lbind(apply, normalize), xx1)
    xx3 = chain(lbind(power, innerf), size, xx2)
    xx4 = fork(paint, auf, chain(lbind(recolor, bgc), merge, xx1))
    xx5 = compose(rbind(sfilter, isuppermost), xx2)
    amc = color(am)
    xx6 = compose(rbind(ofcolor, amc), xx4)
    xx7 = chain(toindices, rbind(argmin, uppermost), chain(rbind(colorfilter, bgc), obj2, xx4))
    xx8 = fork(lbind(chain, first), xx3, chain(lbind(lbind(fork, astuple), identity), lbind(rbind, remove), xx2))
    xx9 = compose(lbind(lbind(chain, lbind(compose, toindices)), lbind(lbind, shift)), xx8)
    xx10 = rbind(matcher, ZERO)
    xx11 = lbind(chain, size)
    xx12 = lbind(rbind, difference)
    xx13 = lbind(mapply, dneighbors)
    xx14 = lbind(compose, size)
    xx15 = lbind(compose, xx13)
    xx16 = lbind(fork, difference)
    xx17 = lbind(rbind, intersection)
    xx18 = rbind(valmax, first)
    tt1 = fork(lbind(chain, xx10), chain(lbind(lbind, xx11), xx12, xx7), xx9)
    tt2 = fork(compose, compose(lbind(lbind, sfilter), xx7), tt1)
    tt3 = fork(lbind(fork, sfilter), tt2, compose(lbind(lbind(chain, lbind(matcher, first)), xx18), tt2))
    tt4 = chain(lbind(compose, first), lbind(lbind, rapply), initset)
    tt5 = chain(lbind(compose, xx15), tt4, xx9)
    tt6 = fork(lbind(fork, xx16), tt5, compose(tt4, xx9))
    tt7 = lbind(compose, xx14)
    tt8 = lbind(lbind, compose)
    tt9 = chain(tt8, xx17, xx6)
    tt10 = compose(tt7, fork(compose, tt9, tt6))
    tt11 = lbind(fork, shift)
    tt12 = lbind(fork, argmax)
    tt13 = fork(tt11, compose(tt4, xx8), fork(tt12, tt3, tt10))
    fullfun = fork(paint, xx4, fork(mapply, tt13, xx5))
    a = fullfun(identity)
    b = hmirror(fullfun(hmirror))
    O = mf(paint(a, merge(fgpartition(b))))
    return O


def verify_17b80ad2(I):
    ofc = ofcolor(I, FIVE)
    c2 = equality(leftmost(ofc), ZERO)
    c3 = equality(lowermost(ofc), decrement(height(I)))
    c4 = equality(rightmost(ofc), decrement(width(I)))
    mf = chain(branch(c2, dmirror, identity), branch(c3, hmirror, identity), branch(c4, cmirror, identity))
    wg = mf(I)
    bgc = mostcolor(I)
    fobj = sfilter(asobject(wg), compose(flip, matcher(first, bgc)))
    f1 = compose(lbind(sfilter, fobj), lbind(matcher, compose(last, last)))
    f2 = compose(rbind(argmin, compose(first, last)), last)
    f3 = chain(rbind(shoot, DOWN), last, f2)
    f4 = chain(first, last, f2)
    f5 = rbind(rbind(chain, last), first)
    f6 = fork(sfilter, first, chain(f5, lbind(lbind, greater), f4))
    f7 = fork(recolor, compose(first, f2), f3)
    f8 = fork(astuple, fork(combine, f6, f7), fork(remove, f2, last))
    f9 = chain(lbind(power, f8), size, f1)
    f10 = fork(astuple, chain(initset, lbind(astuple, ZERO), lbind(astuple, NEG_ONE)), f1)
    kk1 = compose(first, fork(rapply, compose(initset, f9), f10))
    jfun = compose(first, kk1)
    ofc2 = ofcolor(wg, FIVE)
    jlocs = apply(last, ofc2)
    res = mapply(jfun, jlocs)
    O = mf(paint(wg, res))
    return O


def verify_17cae0c1(I):
    A = neighbors(UNITY)
    B = initset(UNITY)
    C = connect(TWO_BY_ZERO, ZERO_BY_TWO)
    D = connect(TWO_BY_ZERO, TWO_BY_TWO)
    E = connect(ORIGIN, ZERO_BY_TWO)
    xx = combine(combine(astuple(A, B), astuple(C, D)), repeat(E, ONE))
    yy = combine(combine(astuple(THREE, FOUR), astuple(NINE, ONE)), repeat(SIX, ONE))
    xy = pair(xx, yy)
    mpr = chain(last, lbind(extract, xy), lbind(matcher, first))
    h = height(I)
    w = width(I)
    arr1 = vsplit(I, divide(h, THREE))
    ff = rbind(hsplit, divide(w, THREE))
    tg = apply(ff, arr1)
    inds = asindices(canvas(ZERO, THREE_BY_THREE))
    innerf = chain(mpr, lbind(difference, inds), rbind(ofcolor, ZERO))
    O = upscale(apply(lbind(apply, innerf), tg), THREE)
    return O


def verify_18419cfa(I):
    objs = objects(I, T, T, T)
    c1 = fork(both, fork(equality, identity, hmirror), fork(equality, identity, vmirror))
    ff1 = chain(rbind(matcher, ZERO), rbind(lbind(chain, size), toindices), compose(lbind(rbind, difference), backdrop))
    getcands = fork(sfilter, rbind(remove, objs), ff1)
    c2 = chain(positive, size, getcands)
    c = fork(both, c1, c2)
    boxes = sfilter(objs, c)
    bgc = mostcolor(I)
    f1 = chain(backdrop, inbox, inbox)
    f2 = compose(rbind(subgrid, I), f1)
    fuff = compose(size, fork(intersection, fork(connect, ulcorner, urcorner), toindices))
    f3 = fork(greater, compose(rbind(subtract, TWO), width), fuff)
    bf = rbind(rbind(branch, vmirror), hmirror)
    f4 = compose(bf, f3)
    xx = chain(asobject, first, fork(rapply, compose(initset, f4), f2))
    f5 = fork(shift, xx, compose(lbind(add, TWO), ulcorner))
    bxf = compose(rbind(sfilter, compose(flip, matcher(first, bgc))), f5)
    ress = mapply(bxf, boxes)
    O = paint(I, ress)
    return O


def verify_184a9768(I):
    mc = mostcolor(I)
    wg = replace(I, FIVE, mc)
    objs = objects(wg, T, F, T)
    robjs = sfilter(objs, compose(flip, matcher(first, mc)))
    srcs = sfilter(robjs, fork(equality, size, fork(multiply, height, width)))
    dsts = difference(robjs, srcs)
    wg2 = fill(wg, mc, merge(srcs))
    sc = lbind(multiply, multiply(TEN, TEN))
    lalaf = chain(outbox, last, first)
    x1 = compose(toindices, last)
    lossfn = fork(divide, chain(sc, size, fork(intersection, lalaf, x1)), compose(size, lalaf))
    x2 = fork(paint, compose(lbind(canvas, mc), shape), normalize)
    nti = compose(normalize, toindices)
    x6 = fork(difference, identity, identity)
    ff1 = chain(rbind(compose, x2), lbind(rbind, occurrences), compose(lbind(recolor, mc), normalize))
    ff2 = chain(lbind(compose, outbox), lbind(lbind, shift), normalize)
    ff3 = compose(rbind(rbind(chain, nti), lbind(rbind, intersection)), compose(lbind(rbind, lbind(chain, size)), ff2))
    ff4 = fork(lbind(fork, argmax), ff1, ff3)
    ff5 = compose(lbind(lbind(fork, add), ulcorner), ff4)
    ff6 = fork(compose, compose(lbind(lbind, shift), normalize), ff5)
    hef1 = rbind(lbind(fork, astuple), identity)
    ff7 = chain(lbind(compose, initset), hef1, fork(compose, lbind(lbind, astuple), ff6))
    ff8 = compose(lbind(rbind, rbind(branch, x6)), ff7)
    ff9 = compose(lbind(lbind(chain, positive), size), ff1)
    hef2 = fork(lbind(chain, initset), ff8, ff9)
    hef3 = compose(rbind(lbind(fork, rapply), identity), hef2)
    fifu1 = chain(rbind(rbind(chain, hef3), lbind(compose, first)), lbind(rbind, mapply), last)
    cxf = chain(positive, size, fork(mapply, fifu1, first))
    pamf = compose(rbind(argmax, lossfn), fork(mapply, fifu1, first))
    sf1 = fork(remove, chain(first, first, pamf), first)
    df1a = fork(combine, compose(last, pamf), chain(last, first, pamf))
    df1b = fork(remove, compose(last, pamf), last)
    df1 = fork(insert, df1a, df1b)
    ff1b = rbind(rbind(branch, first), sf1)
    ff2b = rbind(rbind(branch, last), df1)
    uf1 = compose(first, fork(rapply, chain(initset, ff1b, cxf), identity))
    uf2 = compose(first, fork(rapply, chain(initset, ff2b, cxf), identity))
    fun = fork(astuple, uf1, uf2)
    fulf = power(fun, size(srcs))
    res = merge(last(fulf(astuple(srcs, dsts))))
    O = paint(wg2, res)
    return O


def verify_195ba7dc(I):
    c = positive(size(sfilter(frontiers(I), vline)))
    f1 = branch(c, lefthalf, tophalf)
    f2 = branch(c, righthalf, bottomhalf)
    a = f1(I)
    b = f2(I)
    fgc = other(intersection(palette(a), palette(b)), ZERO)
    res = combine(ofcolor(a, fgc), ofcolor(b, fgc))
    O = fill(a, ONE, res)
    return O


def verify_1990f7a8(I):
    objs = objects(I, F, T, T)
    fz = compose(merge, initset)
    AB = fz(tophalf(order(objs, uppermost)))
    CD = fz(bottomhalf(order(objs, uppermost)))
    AC = fz(tophalf(order(objs, leftmost)))
    BD = fz(bottomhalf(order(objs, leftmost)))
    A = normalize(first(intersection(AB, AC)))
    B = normalize(first(intersection(AB, BD)))
    C = normalize(first(intersection(CD, AC)))
    D = normalize(first(intersection(CD, BD)))
    go1 = canvas(mostcolor(I), increment(double(shape(A))))
    go2 = paint(go1, A)
    go3 = paint(go2, shift(B, tojvec(increment(width(B)))))
    go4 = paint(go3, shift(C, toivec(increment(height(C)))))
    O = paint(go4, shift(D, increment(shape(D))))
    return O


def verify_19bb5feb(I):
    bgc = color(merge(frontiers(I)))
    wg = compress(I)
    mc = color(merge(frontiers(wg)))
    objs = objects(wg, T, F, F)
    bgobjs = colorfilter(objs, mc)
    remobjs = difference(objs, bgobjs)
    wg2 = canvas(mc, shape(wg))
    fun = fork(astuple, color, ulcorner)
    ot = compress(paint(wg2, apply(fun, remobjs)))
    O = replace(ot, mc, bgc)
    return O


def verify_1a2e2828(I):
    O = canvas(color(merge(frontiers(I))), UNITY)
    return O


def verify_1a6449f1(I):
    mc = mostcolor(I)
    amo = argmax(objects(I, T, F, T), size)
    wg = subgrid(amo, I)
    col = color(amo)
    O = trim(subgrid(merge(frontiers(wg)), wg))
    return O


def verify_1acc24af(I):
    objs = objects(I, T, F, T)
    ro = argmax(objs, fork(either, matcher(height, height(I)), matcher(width, width(I))))
    c1 = equality(height(ro), height(I))
    mf = branch(c1, dmirror, identity)
    wg = mf(I)
    objs2 = objects(wg, T, F, T)
    ro2 = argmax(objs2, fork(either, matcher(height, height(wg)), matcher(width, width(wg))))
    c2 = equality(ro2, argmax(objs2, uppermost))
    mf2 = branch(c2, hmirror, identity)
    wg2 = mf2(wg)
    objs3 = objects(wg2, T, F, T)
    reso = extract(objs3, matcher(width, width(wg2)))
    remo = remove(reso, objs3)
    linc = color(reso)
    wgx = fill(wg2, linc, extract(objects(wg2, T, F, F), compose(lbind(contained, ORIGIN), toindices)))
    wgx2 = fill(wgx, linc, hfrontier(toivec(increment(lowermost(reso)))))
    wgx3 = subgrid(ofcolor(wgx2, linc), wgx2)
    markers = apply(compose(toindices, normalize), objects(wgx3, T, F, T))
    Barr = astuple(identity, vmirror)
    Aarr = combine(astuple(identity, dmirror), astuple(cmirror, hmirror))
    farr = prapply(compose, Barr, Aarr)
    f1 = chain(positive, size, lbind(sfilter, farr))
    f2 = chain(lbind(lbind, greater), height, last)
    f3 = compose(rbind(compose, first), f2)
    f4 = chain(lbind(compose, normalize), rbind(lbind(chain, first), initset), compose(lbind(rbind, rapply), first))
    kk1 = fork(lbind(chain, normalize), compose(lbind(rbind, sfilter), f3), f4)
    fits = compose(f1, fork(matcher, kk1, last))
    aplf = compose(lbind(mfilter, apply(toindices, remo)), compose(lbind(compose, fits), lbind(rbind, astuple)))
    res = mapply(aplf, markers)
    O = mf(mf2(fill(wg2, TWO, res)))
    return O


def verify_1c02dbbe(I):
    cols = sfilter(palette(I), matcher(lbind(colorcount, I), THREE))
    remc = difference(palette(I), cols)
    arf = fork(multiply, height, width)
    sqc = argmin(remc, compose(arf, lbind(ofcolor, I)))
    bdx = backdrop(ofcolor(I, sqc))
    othc = other(remc, sqc)
    fun1 = chain(rbind(intersection, bdx), backdrop, lbind(ofcolor, I))
    fun = fork(recolor, identity, fun1)
    res = mapply(fun, cols)
    O = fill(paint(I, res), othc, outbox(bdx))
    return O


def verify_1c0d0a4b(I):
    h = divide(decrement(height(I)), FOUR)
    w = divide(decrement(width(I)), FOUR)
    bgc = mostcolor(toobject(box(asindices(I)), I))
    go = canvas(bgc, shape(I))
    inds = asindices(canvas(NEG_ONE, THREE_BY_THREE))
    ofbgc = ofcolor(I, bgc)
    prd = product(interval(ZERO, h, ONE), interval(ZERO, w, ONE))
    fun = chain(lbind(shift, inds), increment, rbind(multiply, FOUR))
    res = intersection(mapply(fun, prd), ofbgc)
    O = fill(go, TWO, res)
    return O


def verify_1c56ad9f(I):
    bgc = mostcolor(I)
    h = height(I)
    w = width(I)
    obj = merge(fgpartition(I))
    go = canvas(bgc, astuple(h, w))
    itv = interval(lowermost(obj), decrement(uppermost(obj)), NEG_ONE)
    rng = interval(ZERO, size(itv), ONE)
    it = pair(rng, itv)
    m4 = compose(rbind(multiply, FOUR), rbind(divide, FOUR))
    f2 = matcher(fork(subtract, identity, m4), ONE)
    f3 = matcher(fork(subtract, identity, m4), THREE)
    ofsg = fork(add, compose(rbind(multiply, NEG_ONE), f2), compose(rbind(multiply, ONE), f3))
    f4 = chain(lbind(sfilter, obj), lbind(matcher, compose(first, last)), last)
    innerf = fork(shift, f4, chain(tojvec, ofsg, first))
    res = mapply(innerf, it)
    O = paint(go, res)
    return O


def verify_1d0a4b61(I):
    fc = color(merge(frontiers(I)))
    wgx = hconcat(replace(I, ZERO, fc), canvas(fc, shape(I)))
    objs = objects(wgx, F, T, T)
    sz = valmax(objs, size)
    resobjs = sfilter(objs, matcher(size, sz))
    shp = shape(first(resobjs))
    reso = merge(resobjs)
    wg = canvas(fc, shape(I))
    xx = shift(asindices(canvas(NEG_ONE, double(shape(I)))), invert(shape(I)))
    ifun = compose(lbind(shift, reso), rbind(multiply, increment(shp)))
    resss = mapply(ifun, xx)
    O = paint(wg, resss)
    return O


def verify_1d398264(I):
    obj = merge(fgpartition(I))
    cc = center(obj)
    f1 = compose(lbind(index, I), rbind(add, cc))
    f2 = fork(shoot, rbind(add, cc), identity)
    fun = fork(recolor, f1, f2)
    res = mapply(fun, neighbors(ORIGIN))
    O = paint(I, res)
    return O


def verify_1da012fc(I):
    objs = objects(I, F, T, T)
    mxo = argmax(objs, numcolors)
    remo = remove(mxo, objs)
    wg = subgrid(mxo, I)
    maskobjs = objects(upscale(wg, TWO), T, F, T)
    mask = merge(maskobjs)
    offset = subtract(center(merge(remo)), center(mask))
    maskobjs2 = apply(rbind(shift, offset), maskobjs)
    fx = chain(rbind(lbind(chain, size), toindices), lbind(lbind, intersection), compose(toindices, backdrop))
    f1 = chain(color, lbind(argmax, maskobjs2), fx)
    fun = fork(recolor, f1, identity)
    fres = mapply(fun, remo)
    O = paint(I, fres)
    return O


def verify_1e81d6f9(I):
    objs = objects(I, T, F, F)
    f1 = fork(equality, size, compose(decrement, fork(multiply, height, width)))
    f2 = matcher(chain(numcolors, rbind(toobject, I), outbox), ONE)
    res = sfilter(objs, f1)
    res2 = sfilter(res, f2)
    res3 = sfilter(res2, rbind(bordering, I))
    mc = mostcolor(I)
    mo = toobject(backdrop(merge(res3)), I)
    cc = other(palette(mo), mc)
    O = paint(replace(I, cc, mc), mo)
    return O


def verify_1e97544e(I):
    w = width(I)
    g1 = compose(rbind(shoot, UP), fork(astuple, identity, identity))
    g2 = compose(rbind(shoot, DOWN), fork(astuple, identity, decrement))
    f1 = fork(combine, g1, g2)
    fun = compose(fork(recolor, compose(mostcolor, rbind(toobject, I)), identity), f1)
    res = mapply(fun, interval(ZERO, w, ONE))
    O = paint(I, res)
    return O


def verify_2037f2c7(I):
    objs = objects(I, F, F, T)
    mo = argmax(objs, size)
    remo = difference(merge(fgpartition(I)), mo)
    dlt = normalize(difference(toindices(normalize(mo)), toindices(normalize(remo))))
    mc = mostcolor(I)
    go = canvas(mc, shape(dlt))
    O = fill(go, EIGHT, dlt)
    return O


def verify_20818e16(I):
    fgp = fgpartition(I)
    shp = valmax(fgp, shape)
    go = canvas(NEG_ONE, shp)
    f1 = compose(first, last)
    f2 = compose(normalize, backdrop)
    f3 = fork(remove, f1, last)
    f4 = fork(recolor, compose(color, f1), compose(f2, f1))
    f = fork(astuple, fork(paint, first, f4), f3)
    F = power(f, size(fgp))
    dd = order(fgp, compose(invert, fork(multiply, height, width)))
    O = first(F(astuple(go, dd)))
    return O


def verify_20981f0e(I):
    f1 = fork(equality, identity, hmirror)
    f2 = fork(equality, identity, vmirror)
    cc = color(argmax(sfilter(fgpartition(I), fork(both, f1, f2)), fork(multiply, height, width)))
    ofc = ofcolor(I, cc)
    ni = size(apply(first, ofc))
    nj = size(apply(last, ofc))
    sisj = divide(decrement(shape(ofc)), decrement(astuple(ni, nj)))
    sisjd = decrement(sisj)
    bd = shift(asindices(canvas(NEG_ONE, sisjd)), UNITY)
    res = apply(lbind(shift, bd), ofc)
    f11 = compose(lbind(argmin, res), lbind(lbind, manhattan))
    f22 = fork(shift, normalize, compose(ulcorner, f11))
    f3 = chain(halve, lbind(subtract, sisjd), compose(shape, f22))
    fun = fork(shift, f22, f3)
    objs = objects(I, T, T, T)
    remo = sfilter(objs, compose(flip, matcher(color, cc)))
    wg = fill(I, mostcolor(I), merge(remo))
    O = paint(wg, mapply(fun, remo))
    return O


def verify_212895b5(I):
    sqc = color(extract(fgpartition(I), fork(both, matcher(size, NINE), matcher(shape, THREE_BY_THREE))))
    bgc = mostcolor(I)
    segm = combine(connect(ORIGIN, RIGHT), connect(RIGHT, astuple(TWO, ONE)))
    dd = maximum(shape(I))
    f1 = compose(lrcorner, rbind(ofcolor, sqc))
    iut = apply(fork(astuple, identity, identity), interval(ZERO, dd, TWO))
    xxy = mapply(lbind(shift, segm), iut)
    f2 = chain(rbind(shoot, UNITY), increment, f1)
    f3 = chain(lbind(shift, xxy), lbind(add, UP_RIGHT), f1)
    f4 = chain(merge, initset, f3)
    f5 = compose(lbind(recolor, TWO), fork(intersection, f2, rbind(ofcolor, bgc)))
    f6 = compose(lbind(recolor, FOUR), fork(intersection, f4, rbind(ofcolor, bgc)))
    ff = fork(combine, f5, f6)
    fun = fork(paint, identity, ff)
    gof = power(compose(fun, rot90), FOUR)
    go = gof(I)
    yobjs = colorfilter(objects(go, T, F, F), FOUR)
    robjs = colorfilter(objects(go, T, T, F), TWO)
    r1 = mfilter(yobjs, compose(flip, lbind(adjacent, ofcolor(go, sqc))))
    r2 = mfilter(robjs, compose(flip, lbind(adjacent, mapply(dneighbors, ofcolor(go, sqc)))))
    O = fill(go, bgc, combine(r1, r2))
    return O


def verify_21f83797(I):
    fgc = leastcolor(I)
    dots = ofcolor(I, fgc)
    ff = fork(combine, hfrontier, vfrontier)
    go = fill(I, fgc, mapply(ff, dots))
    O = fill(go, ONE, delta(box(dots)))
    return O


def verify_22a4bbc2(I):
    objs = objects(I, T, F, F)
    objsx = difference(objs, colorfilter(objs, ZERO))
    objso = order(objsx, uppermost)
    prd = pair(objso, interval(ZERO, size(objso), ONE))
    db3 = fork(equality, identity, compose(rbind(multiply, THREE), rbind(divide, THREE)))
    res = mapply(first, sfilter(prd, compose(db3, last)))
    O = fill(I, TWO, res)
    return O


def verify_25094a63(I):
    inds = asindices(I)
    objf = chain(rbind(toobject, I), backdrop, fork(insert, rbind(add, THREE_BY_THREE), initset))
    f1 = matcher(compose(numcolors, objf), ONE)
    f2 = matcher(compose(shape, objf), astuple(FOUR, FOUR))
    ff = fork(both, f1, f2)
    locs = sfilter(inds, ff)
    res = mapply(objf, locs)
    O = fill(I, FOUR, res)
    return O


def verify_2546ccf6(I):
    fgc = color(merge(frontiers(I)))
    bgc = argmax(remove(fgc, palette(I)), lbind(colorcount, I))
    wg = replace(I, fgc, bgc)
    objs = objects(wg, F, T, T)
    farr = combine(astuple(hmirror, vmirror), astuple(identity, compose(vmirror, hmirror)))
    f1 = compose(lbind(rapply, farr), normalize)
    f2 = lbind(mfilter, objs)
    f3 = chain(rbind(compose, f1), lbind(lbind, contained), normalize)
    gf = compose(f2, f3)
    groups = apply(gf, objs)
    ff = fork(combine, hmirror, vmirror)
    O = paint(I, mapply(ff, groups))
    return O


def verify_256b0a75(I):
    objs = objects(I, T, F, T)
    objs2 = sizefilter(objs, THREE)
    objs3 = sfilter(objs2, matcher(shape, TWO_BY_TWO))
    ffx1 = fork(lbind(fork, either), lbind(rbind, hmatching), lbind(rbind, vmatching))
    ffx = chain(size, lbind(sfilter, objs3), ffx1)
    ff = matcher(ffx, THREE)
    objs4 = sfilter(objs3, ff)
    objsm = merge(objs4)
    bgc = mostcolor(I)
    loci1 = uppermost(objsm)
    loci2 = lowermost(objsm)
    locj1 = leftmost(objsm)
    locj2 = rightmost(objsm)
    ofbgc = ofcolor(I, bgc)
    rng = box(objsm)
    ulc = ulcorner(objsm)
    noise = difference(merge(fgpartition(I)), objsm)
    lc = leastcolor(objsm)
    mc = mostcolor(objsm)
    lr = mapply(hfrontier, connect(ulc, astuple(loci2, locj1)))
    td = mapply(vfrontier, connect(ulc, astuple(loci1, locj2)))
    resx = combine(intersection(lr, ofbgc), intersection(td, ofbgc))
    go = fill(fill(I, lc, resx), mc, rng)
    f1 = compose(rbind(contained, lr), last)
    f2 = compose(rbind(contained, td), last)
    fa = chain(lbind(greater, locj1), last, last)
    fb = chain(rbind(greater, locj2), last, last)
    fc = chain(lbind(greater, loci1), first, last)
    fd = chain(rbind(greater, loci2), first, last)
    LL = sfilter(noise, fork(both, f1, fa))
    RR = sfilter(noise, fork(both, f1, fb))
    TT = sfilter(noise, fork(both, f2, fc))
    DD = sfilter(noise, fork(both, f2, fd))
    o1 = order(LL, chain(invert, last, last))
    o2 = order(RR, compose(last, last))
    o3 = order(TT, chain(invert, first, last))
    o4 = order(DD, compose(first, last))
    t1 = compose(first, lbind(astuple, identity))
    tx = chain(first, first, last)
    tx2 = chain(last, first, last)
    t2 = fork(recolor, tx, compose(rbind(shoot, LEFT), tx2))
    t3 = fork(recolor, tx, compose(rbind(shoot, RIGHT), tx2))
    t4 = fork(recolor, tx, compose(rbind(shoot, UP), tx2))
    t5 = fork(recolor, tx, compose(rbind(shoot, DOWN), tx2))
    hf1 = fork(remove, compose(first, last), last)
    fun1 = fork(astuple, fork(paint, first, t2), hf1)
    fun2 = fork(astuple, fork(paint, first, t3), hf1)
    fun3 = fork(astuple, fork(paint, first, t4), hf1)
    fun4 = fork(astuple, fork(paint, first, t5), hf1)
    kk1f = compose(branch(positive(size(o1)), lbind(power, fun1), t1), size)
    kk1 = kk1f(o1)
    go1 = first(kk1(astuple(go, o1)))
    kk2f = compose(branch(positive(size(o2)), lbind(power, fun2), t1), size)
    kk2 = kk2f(o2)
    go2 = first(kk2(astuple(go1, o2)))
    kk3f = compose(branch(positive(size(o3)), lbind(power, fun3), t1), size)
    kk3 = kk3f(o3)
    go3 = first(kk3(astuple(go2, o3)))
    kk4f = compose(branch(positive(size(o4)), lbind(power, fun4), t1), size)
    kk4 = kk4f(o4)
    O = first(kk4(astuple(go3, o4)))
    return O


def verify_2685904e(I):
    f = frontiers(I)
    ishori = positive(size(sfilter(f, hline)))
    mf1 = branch(ishori, identity, dmirror)
    wg1 = mf1(I)
    bgc = mostcolor(I)
    mf2 = branch(equality(uppermost(ofcolor(wg1, bgc)), ZERO), identity, hmirror)
    wg = mf2(wg1)
    fr = merge(frontiers(wg))
    linc = leastcolor(fr)
    lineloci = lowermost(sfilter(fr, matcher(first, linc)))
    cells = sfilter(merge(fgpartition(wg)), chain(rbind(greater, lineloci), first, last))
    uppart = sfilter(merge(fgpartition(wg)), chain(lbind(greater, lineloci), first, last) )
    n = size(uppart)
    go = identity(wg)
    f1 = chain(toindices, lbind(sfilter, cells), lbind(matcher, first))
    innerf1 = fork(connect, compose(lbind(astuple, decrement(lineloci)), last), compose(lbind(astuple, subtract(lineloci, n)), last))
    innerf = fork(recolor, lbind(index, go), innerf1)
    outerf = compose(lbind(mapply, innerf), f1)
    tmpf = matcher(compose(size, f1), n)
    res = mapply(outerf, sfilter(palette(cells), tmpf))
    O = mf1(mf2(paint(go, res)))
    return O


def verify_2697da3f(I):
    obj = normalize(merge(fgpartition(I)))
    bgc = mostcolor(I)
    oh, ow = shape(obj)
    oh = height(obj)
    ow = width(obj)
    xx = add(oh, double(ow))
    xy = astuple(xx, xx)
    gob = canvas(bgc, xy)
    go = paint(gob, shift(obj, toivec(ow)))
    r90 = chain(normalize, dmirror, vmirror)
    go1 = paint(go, shift(r90(r90(r90(obj))), tojvec(ow)))
    dd = add(oh, ow)
    go2 = paint(go1, shift(r90(obj), astuple(dd, ow)))
    O = paint(go2, shift(r90(r90(obj)), astuple(ow, dd)))
    return O


def verify_2753e76c(I):
    objs = objects(I, T, F, F)
    bgco = argmax(objs, fork(multiply, height, width))
    bgc = color(bgco)
    objs2 = difference(objs, colorfilter(objs, bgc))
    ngroups = decrement(numcolors(I))
    pal = remove(bgc, palette(I))
    sf = compose(size, lbind(colorfilter, objs2))
    outw = valmax(pal, sf)
    go = canvas(bgc, astuple(ngroups, outw))
    oo = order(pal, compose(invert, sf))
    itv = interval(ZERO, ngroups, ONE)
    pp = pair(itv, oo)
    fun1 = fork(connect, compose(toivec, first), fork(astuple, first, chain(decrement, sf, last)))
    fun = fork(recolor, last, fun1)
    res = mapply(fun, pp)
    O = vmirror(paint(go, res))
    return O


def verify_27a77e38(I):
    f = frontiers(I)
    ishori = positive(size(sfilter(f, hline)))
    mf1 = branch(ishori, identity, dmirror)
    wg1 = mf1(I)
    f2 = frontiers(wg1)
    isup = equality(valmin(f2, uppermost), ZERO)
    mf2 = branch(isup, hmirror, identity)
    wg2 = mf2(wg1)
    f3 = frontiers(wg2)
    idx = valmin(f3, uppermost)
    obj = toobject(sfilter(asindices(wg2), compose(lbind(greater, idx), first)), wg2)
    p = palette(obj)
    mc = argmax(p, lbind(colorcount, obj))
    dloc = astuple(decrement(height(wg2)), halve(width(wg2)))
    go = fill(wg2, mc, initset(dloc))
    O = mf1(mf2(go))
    return O


def verify_27f8ce4f(I):
    o = asobject(I)
    locs = ofcolor(I, mostcolor(I))
    hw = shape(I)
    hw2 = multiply(hw, hw)
    go = canvas(ZERO, hw2)
    res = mapply(lbind(shift, o), apply(lbind(multiply, hw), locs))
    O = paint(go, res)
    return O


def verify_281123b4(I):
    l = lefthalf(I)
    r = righthalf(I)
    g1 = lefthalf(l)
    g2 = righthalf(l)
    g3 = lefthalf(r)
    g4 = righthalf(r)
    bgc = first(intersection(palette(g1), palette(g2)))
    c1 = other(palette(g1), bgc)
    c3 = other(palette(g3), bgc)
    c4 = other(palette(g4), bgc)
    go1 = fill(g2, c1, ofcolor(g1, c1))
    go2 = fill(go1, c4, ofcolor(g4, c4))
    O = fill(go2, c3, ofcolor(g3, c3))
    return O


def verify_292dd178(I):
    objs = objects(I, T, F, T)
    dd = compose(decrement, double)
    f1 = compose(first, fork(difference, box, toindices))
    k1 = fork(vmatching, compose(initset, f1), inbox)
    k2 = fork(hmatching, compose(initset, f1), inbox)
    p1 = fork(greater, chain(uppermost, initset, f1), compose(lowermost, inbox))
    p2 = fork(greater, chain(leftmost, initset, f1), compose(rightmost, inbox))
    f2 = fork(multiply, k1, compose(dd, p1))
    f3 = fork(multiply, k2, compose(dd, p2))
    fun = fork(shoot, f1, fork(astuple, f2, f3))
    res = mapply(fun, objs)
    res2 = mapply(compose(backdrop, inbox), objs)
    resx = combine(res, res2)
    O = fill(I, TWO, resx)
    return O


def verify_29700607(I):
    fgp = fgpartition(I)
    bx = box(asindices(I))
    ib = backdrop(inbox(asindices(I)))
    ff = rbind(sfilter, compose(flip, rbind(contained, bx)))
    xf = compose(fork(combine, vfrontier, hfrontier), center)
    f2 = fork(shoot, center, fork(position, identity, compose(lbind(intersection, ib), xf)))
    u1 = compose(rbind(rbind(branch, f2), compose(ff, box)), matcher(size, TWO))
    fun = fork(recolor, color, compose(first, fork(rapply, compose(initset, u1), identity)))
    res = mapply(fun, fgp)
    O = paint(I, res)
    return O


def verify_2a5f8217(I):
    objs = objects(I, T, F, T)
    blues = colorfilter(objs, ONE)
    rems = difference(objs, blues)
    f = compose(toindices, normalize)
    fun = fork(recolor, color, chain(lbind(extract, blues), lbind(matcher, f), f))
    res = mapply(fun, rems)
    O = paint(I, res)
    return O


def verify_2b01abd0(I):
    f = merge(frontiers(I))
    fgp = merge(fgpartition(I))
    obj = difference(fgp, f)
    ln = intersection(fgp, f)
    mf1 = branch(hline(ln), identity, dmirror)
    wg = mf1(I)
    fgp2 = fgpartition(wg)
    c2x = equality(lowermost(ofcolor(wg, color(ln))), lowermost(merge(fgp2)))
    mf2 = branch(c2x, identity, hmirror)
    wg2 = mf2(wg)
    fx = merge(frontiers(wg2))
    fgpx = merge(fgpartition(wg2))
    objx = difference(fgpx, fx)
    lnx = intersection(fgpx, fx)
    ofs = increment(add(height(objx), double(decrement(subtract(uppermost(lnx), lowermost(objx))))))
    obj2 = shift(hmirror(objx), toivec(ofs))
    oc = palette(objx)
    c1 = first(oc)
    c2 = last(oc)
    objf1 = recolor(c1, sfilter(objx, matcher(first, c2)))
    objf2 = recolor(c2, sfilter(objx, matcher(first, c1)))
    objf = combine(objf1, objf2)
    O = mf1(mf2(paint(wg2, combine(obj2, objf))))
    return O


def verify_2c0b0aff(I):
    bgc = color(argmax(objects(I, T, F, F), fork(multiply, height, width)))
    wg = hconcat(I, canvas(bgc, shape(I)))
    crs = insert(UNITY, dneighbors(UNITY))
    objs = objects(wg, F, F, T)
    mf = matcher(compose(toindices, normalize), crs)
    ofu = compose(rbind(rbind(rbind(objects, T), F), T), rbind(subgrid, I))
    fifu = chain(size, rbind(sfilter, mf), ofu)
    r = argmax(objs, fifu)
    O = subgrid(r, I)
    return O


def verify_2c737e39(I):
    objs = objects(I, F, F, T)
    obj = argmax(objs, numcolors)
    indicc = color(merge(remove(obj, objs)))
    ofc = ofcolor(I, indicc)
    indicel = extract(obj, matcher(first, indicc))
    objn = shift(remove(indicel, obj), invert(last(indicel)))
    res = mapply(lbind(shift, objn), ofc)
    wg = replace(I, indicc, mostcolor(I))
    O = paint(paint(wg, res), obj)
    return O


def verify_2f0c5170(I):
    objs = objects(I, F, F, T)
    a = argmax(objs, numcolors)
    b = argmin(objs, numcolors)
    ga = subgrid(a, I)
    gb = subgrid(b, I)
    f1 = fork(multiply, height, width)
    bgc = argmax(palette(ga), compose(f1, lbind(ofcolor, ga)))
    obj = merge(fgpartition(hconcat(ga, canvas(bgc, shape(ga)))))
    indicc = leastcolor(gb)
    objn = shift(obj, invert(last(extract(obj, matcher(first, indicc)))))
    plcd = shift(objn, center(ofcolor(gb, indicc)))
    O = paint(gb, plcd)
    return O


def verify_310f3251(I):
    bgc = mostcolor(I)
    gox = hconcat(hconcat(I, I), I)
    go = vconcat(vconcat(gox, gox), gox)
    ofc = ofcolor(go, bgc)
    dlt = difference(asindices(go), ofc)
    O = fill(go, TWO, intersection(shift(dlt, NEG_UNITY), ofc))
    return O


def verify_3194b014(I):
    objs = objects(I, T, F, F)
    p = palette(I)
    f1 = compose(size, lbind(colorfilter, objs))
    p2 = sfilter(p, matcher(f1, ONE))
    f2 = compose(rbind(contained, p2), color)
    objs2 = sfilter(objs, f2)
    cc = color(argmax(objs2, size))
    O = canvas(cc, THREE_BY_THREE)
    return O


def verify_319f2597(I):
    blacks = ofcolor(I, ZERO)
    reds = ofcolor(I, TWO)
    f = fork(combine, hfrontier, vfrontier)
    res = mapply(f, blacks)
    O = fill(I, ZERO, difference(res, reds))
    return O


def verify_31adaf00(I):
    ii1 = asobject(canvas(ZERO, THREE_BY_THREE))
    ii2 = asobject(canvas(ZERO, TWO_BY_TWO))
    f1 = lbind(shift, ii1)
    f2 = lbind(shift, ii2)
    occs1 = occurrences(I, ii1)
    go = fill(I, ONE, mapply(f1, occs1))
    occs2 = occurrences(go, ii2)
    O = fill(go, ONE, mapply(f2, occs2))
    return O


def verify_31d5ba1a(I):
    th = tophalf(I)
    bh = bottomhalf(I)
    bgc = first(intersection(palette(th), palette(bh)))
    l1 = difference(asindices(th), ofcolor(th, bgc))
    l2 = difference(asindices(bh), ofcolor(bh, bgc))
    a = difference(l1, l2)
    b = difference(l2, l1)
    c = combine(a, b)
    O = fill(canvas(bgc, shape(th)), SIX, c)
    return O


def verify_32e9702f(I):
    o = merge(fgpartition(I))
    go = paint(cover(I, o), shift(o, LEFT))
    O = replace(go, mostcolor(go), FIVE)
    return O


def verify_332efdb3(I):
    itv1 = interval(ZERO, height(I), TWO)
    itv2 = interval(ZERO, width(I), TWO)
    r1 = mapply(compose(hfrontier, toivec), itv1)
    r2 = mapply(compose(vfrontier, tojvec), itv2)
    res = combine(r1, r2)
    O = fill(I, ONE, res)
    return O


def verify_3391f8c0(I):
    objs = totuple(apply(normalize, objects(I, T, T, T)))
    o1 = first(objs)
    o2 = last(objs)
    oc1 = occurrences(I, o1)
    oc2 = occurrences(I, o2)
    r1 = mapply(lbind(shift, o2), oc1)
    r2 = mapply(lbind(shift, o1), oc2)
    O = paint(canvas(mostcolor(I), shape(I)), combine(r1, r2))
    return O


def verify_33b52de3(I):
    objs = objects(I, F, T, T)
    lco = leastcommon(apply(normalize, totuple(objs)))
    unio = extract(objs, matcher(normalize, lco))
    remo = merge(remove(unio, objs))
    hfac = divide(increment(height(remo)), height(unio))
    wfac = divide(increment(width(remo)), width(unio))
    oo = asobject(vupscale(hupscale(subgrid(unio, I), wfac), hfac))
    oop = shift(oo, ulcorner(remo))
    remoi = toindices(remo)
    fifu = compose(rbind(contained, remoi), last)
    O = paint(I, sfilter(oop, fifu))
    return O


def verify_3490cc26(I):
    bgc = mostcolor(I)
    dotc = mostcolor(merge(fgpartition(I)))
    startc = leastcolor(I)
    wg = fill(fill(fill(I, ZERO, ofcolor(I, bgc)), EIGHT, ofcolor(I, dotc)), TWO, ofcolor(I, startc))
    x1 = rbind(colorfilter, EIGHT)
    x2 = rbind(objects, T)
    x3 = rbind(x2, F)
    x4 = rbind(x3, T)
    x5 = chain(x1, x4, first)
    x6 = lbind(apply, toindices)
    x7 = compose(uppermost, last)
    x8 = compose(leftmost, last)
    x9 = lbind(rbind, equality)
    x10 = rbind(compose, uppermost)
    x11 = rbind(compose, leftmost)
    x12 = chain(x10, x9, x7)
    x13 = chain(x11, x9, x8)
    x14 = lbind(fork, either)
    x15 = fork(x14, x12, x13)
    x16 = fork(sfilter, x5, x15)
    x17 = compose(x6, x16)
    x18 = chain(positive, size, x17)
    x19 = rbind(branch, last)
    x20 = rbind(x19, first)
    x21 = compose(x20, x18)
    x22 = lbind(lbind, manhattan)
    x23 = compose(x22, last)
    x24 = fork(argmin, x17, x23)
    x25 = fork(astuple, x24, last)
    x26 = rbind(compose, x25)
    x27 = compose(x26, x21)
    x28 = compose(initset, x27)
    x29 = fork(rapply, x28, identity)
    x30 = compose(first, x29)
    x31 = rbind(ofcolor, TWO)
    x32 = lbind(prapply, connect)
    x33 = compose(x31, first)
    x34 = fork(x32, x33, x30)
    x35 = repeat(ONE, ZERO)
    x36 = compose(merge, x34)
    x37 = rbind(branch, x35)
    x38 = lbind(fork, x37)
    x39 = rbind(x38, x36)
    x40 = rbind(ofcolor, SEVEN)
    x41 = compose(x40, first)
    x42 = fork(intersection, x36, x41)
    x43 = compose(size, x42)
    x44 = matcher(x43, ZERO)
    x45 = x39(x44)
    x46 = rbind(replace, ONE)
    x47 = rbind(x46, TWO)
    x48 = lbind(recolor, SEVEN)
    x49 = compose(x47, first)
    x50 = compose(x48, x45)
    x51 = fork(underpaint, x49, x50)
    x52 = lbind(recolor, TWO)
    x53 = compose(x52, x30)
    x54 = fork(paint, x51, x53)
    x55 = fork(astuple, x54, x30)
    x56 = ofcolor(wg, TWO)
    x57 = astuple(wg, x56)
    x58 = power(x55, TEN)
    x59 = x58(x57)
    x60 = first(x59)
    x61 = ofcolor(x60, TWO)
    x62 = ofcolor(x60, ONE)
    x63 = combine(x61, x62)
    x64 = fill(x60, EIGHT, x63)
    wgo = fill(x64, TWO, x56)
    O = fill(fill(fill(wgo, bgc, ofcolor(wgo, ZERO)), dotc, ofcolor(wgo, EIGHT)), startc, ofcolor(wgo, TWO))
    return O


def verify_34b99a2b(I):
    x1 = lefthalf(I)
    x2 = righthalf(I)
    bgc = first(intersection(palette(x1), palette(x2)))
    x3 = ofcolor(x1, bgc)
    x4 = ofcolor(x2, bgc)
    x5 = combine(x3, x4)
    x6 = intersection(x3, x4)
    x7 = difference(x5, x6)
    x8 = shape(x1)
    x9 = canvas(bgc, x8)
    O = fill(x9, TWO, x7)
    return O


def verify_351d6448(I):
    f = frontiers(I)
    hf = sfilter(f, hline)
    hfs = sfilter(hf, compose(flip, matcher(color, mostcolor(I))))
    n = size(hfs)
    c = color(merge(hfs))
    wg = paint(canvas(c, add(TWO, shape(I))), shift(asobject(I), UNITY))
    wg2 = compress(wg)
    arr = vsplit(wg2, increment(n))
    gg = last(arr)
    obj = merge(fgpartition(gg))
    O = paint(cover(gg, obj), shift(obj, RIGHT))
    return O


def verify_358ba94e(I):
    objs = objects(I, T, F, F)
    mc = mostcolor(I)
    cobjs = sfilter(colorfilter(objs, mc), compose(flip, rbind(bordering, I)))
    remo = objects(I, T, F, T)
    sgetter = chain(size, lbind(mfilter, cobjs), lbind(lbind, adjacent))
    ff = compose(lbind(matcher, sgetter), sgetter)
    innerf = chain(size, lbind(sfilter, objs), ff)
    amo = argmin(remo, innerf)
    O = subgrid(amo, I)
    return O


def verify_37d3e8b2(I):
    objs = objects(I, T, F, F)
    bgc = mostcolor(I)
    bgobjs = colorfilter(objs, bgc)
    remo = difference(objs, bgobjs)
    fifu = compose(flip, rbind(bordering, I))
    reso = sfilter(bgobjs, fifu)
    sizefu = chain(size, lbind(sfilter, reso), lbind(rbind, adjacent))
    ofs1 = mfilter(remo, matcher(sizefu, ONE))
    ofs2 = mfilter(remo, matcher(sizefu, TWO))
    ofs3 = mfilter(remo, matcher(sizefu, THREE))
    ofs4 = mfilter(remo, matcher(sizefu, FOUR))
    go1 = fill(I, ONE, ofs1)
    go2 = fill(go1, TWO, ofs2)
    go3 = fill(go2, THREE, ofs3)
    O = fill(go3, SEVEN, ofs4)
    return O


def verify_3979b1a8(I):
    objs = objects(I, T, F, F)
    cox = initset(center(asindices(I)))
    co = argmin(objs, rbind(manhattan, cox))
    no = mfilter(remove(co, objs), rbind(adjacent, co))
    c1 = color(co)
    c2 = color(no)
    c3 = other(remove(c1, palette(I)), c2)
    gob = canvas(NEG_ONE, add(FIVE, shape(I)))
    seen = toindices(co)
    go = fill(gob, c1, seen)
    md = add(FIVE, maximum(shape(I)))
    mod3 = fork(subtract, identity, compose(rbind(multiply, THREE), rbind(divide, THREE)))
    idxer1 = compose(rbind(multiply, c1), matcher(mod3, ZERO))
    idxer2 = compose(rbind(multiply, c2), matcher(mod3, ONE))
    idxer3 = compose(rbind(multiply, c3), matcher(mod3, TWO))
    idxer = fork(add, idxer1, fork(add, idxer2, idxer3))
    diffu = fork(difference, lbind(mapply, neighbors), identity)
    ff2 = fork(combine, identity, diffu)
    ff3 = fork(paint, first, fork(recolor, chain(idxer, first, last), chain(diffu, last, last)))
    fun = fork(astuple, ff3, fork(astuple, chain(increment, first, last), chain(ff2, last, last)))
    ff = power(fun, md)
    O = first(ff(astuple(go, astuple(ONE, seen))))
    return O


def verify_3a301edc(I):
    bgc = color(toobject(box(asindices(I)), I))
    gobj = ofcolor(I, bgc)
    cc = remove(bgc, palette(I))
    c2 = argmax(cc, compose(fork(multiply, height, width), lbind(ofcolor, I)))
    c1 = other(cc, c2)
    ofc1 = ofcolor(I, c1)
    ofc2 = ofcolor(I, c2)
    ulc = ulcorner(ofc2)
    lrc = lrcorner(ofc2)
    ulc2 = subtract(ulc, shape(ofc1))
    lrc2 = add(lrc, shape(ofc1))
    bd = backdrop(insert(ulc2, initset(lrc2)))
    O = fill(I, c1, intersection(bd, gobj))
    return O


def verify_3b4c2228(I):
    obj = asobject(canvas(THREE, TWO_BY_TWO))
    bgc = mostcolor(I)
    nocs = decrement(size(occurrences(I, obj)))
    go = canvas(bgc, THREE_BY_THREE)
    ln = connect(ORIGIN, astuple(nocs, nocs))
    O = fill(go, ONE, ln)
    return O


def verify_3d31c5b3(I):
    th = tophalf(I)
    bh = bottomhalf(I)
    g1 = tophalf(th)
    g2 = bottomhalf(th)
    g3 = tophalf(bh)
    g4 = bottomhalf(bh)
    bgc = first(intersection(palette(th), palette(bh)))
    fifu = compose(flip, matcher(first, bgc))
    go = canvas(bgc, shape(g1))
    o1 = sfilter(asobject(g1), fifu)
    o2 = sfilter(asobject(g2), fifu)
    o3 = sfilter(asobject(g3), fifu)
    o4 = sfilter(asobject(g4), fifu)
    go2 = paint(g3, o4)
    go3 = paint(go2, o2)
    O = paint(go3, o1)
    return O


def verify_3ee1011a(I):
    fgp = fgpartition(I)
    dd = valmax(fgp, size)
    gox = canvas(ZERO, astuple(dd, dd))
    f1 = compose(rbind(argmax, size), last)
    f2 = compose(normalize, fork(recolor, compose(color, f1), chain(backdrop, fork(combine, identity, dmirror), f1)))
    f3 = chain(halve, lbind(subtract, dd), compose(size, f1))
    f4 = compose(fork(astuple, identity, identity), f3)
    f5 = fork(shift, f2, f4)
    f = fork(astuple, fork(paint, first, f5), fork(remove, f1, last))
    ff = power(f, size(fgp))
    O = first(ff(astuple(gox, fgp)))
    return O


def verify_3f23242b(I):
    objs = objects(I, T, F, T)
    f1 = chain(outbox, outbox, initset)
    f2 = compose(hfrontier, rbind(add, TWO_BY_ZERO))
    f3 = fork(insert, rbind(add, UP), fork(connect, rbind(subtract, TWO_BY_TWO), rbind(add, astuple(NEG_TWO, TWO))))
    f4 = fork(connect, rbind(add, astuple(TWO, NEG_TWO)), rbind(add, TWO_BY_TWO))
    f5 = fork(combine, f1, f2)
    f6 = fork(difference, f5, fork(combine, f3, f4))
    k1 = chain(lbind(recolor, FIVE), f3, center)
    k2 = chain(lbind(recolor, EIGHT), f4, center)
    k3 = chain(lbind(recolor, TWO), f6, center)
    fun = fork(combine, k1, fork(combine, k2, k3))
    res = mapply(fun, objs)
    O = paint(I, res)
    return O


def verify_414297c0(I):
    objs = objects(I, F, T, T)
    objs2 = sfilter(objs, fork(equality, toindices, backdrop))
    mxo = argmax(objs2, size)
    go = subgrid(mxo, I)
    gop = palette(go)
    remo = sfilter(remove(mxo, objs), compose(rbind(contained, gop), leastcolor))
    f1 = compose(last, fork(extract, identity, compose(lbind(matcher, first), leastcolor)))
    f = fork(shift, fork(shift, identity, compose(invert, f1)), chain(center, lbind(ofcolor, go), leastcolor))
    res = mapply(f, remo)
    O = paint(go, res)
    return O


def verify_423a55dc(I):
    obj = merge(fgpartition(I))
    itv1 = interval(lowermost(obj), decrement(uppermost(obj)), NEG_ONE)
    itv2 = interval(ZERO, invert(height(obj)), NEG_ONE)
    pp = pair(itv1, itv2)
    f1 = chain(lbind(sfilter, obj), lbind(matcher, compose(first, last)), first)
    f2 = compose(tojvec, last)
    f = fork(shift, f1, f2)
    res = mapply(f, pp)
    O = paint(cover(I, obj), res)
    return O


def verify_42918530(I):
    f = frontiers(I)
    bgc = color(merge(f))
    wg = canvas(bgc, shape(I))
    dd = difference(asindices(I), mapply(toindices, f))
    wg2 = hconcat(fill(wg, NEG_ONE, dd), wg)
    objinds = apply(toindices, objects(wg2, T, F, T))
    objs = apply(compose(rbind(sfilter, compose(flip, matcher(first, bgc))), rbind(toobject, I)), objinds)
    p = palette(merge(objs))
    f1 = compose(chain(lbind(lbind, shift), normalize, rbind(argmax, size)), lbind(colorfilter, objs))
    fun = fork(mapply, f1, compose(lbind(apply, ulcorner), lbind(colorfilter, objs)))
    res = mapply(fun, p)
    O = paint(I, res)
    return O


def verify_42a15761(I):
    objs = objects(I, T, F, F)
    vm = valmin(objs, size)
    ofvm = sfilter(objs, matcher(size, vm))
    fc = mostcommon(apply(color, totuple(ofvm)))
    seps = sfilter(colorfilter(frontiers(I), fc), vline)
    wg = canvas(fc, shape(I))
    delt = difference(asindices(I), mapply(toindices, seps))
    wg2 = fill(wg, NEG_ONE, delt)
    wgx = hconcat(wg2, wg)
    objsx = objects(wgx, T, F, T)
    objsz = apply(rbind(toobject, I), objsx)
    ulcso = order(apply(ulcorner, objsx), last)
    objso = order(apply(normalize, objsz), rbind(colorcount, fc))
    go = identity(I)
    prd = pair(objso, ulcso)
    res = mapply(fork(shift, first, last), prd)
    O = paint(I, res)
    return O


def verify_4364c1c4(I):
    objs = objects(I, F, T, T)
    f1 = rbind(argmin, compose(first, last))
    f2 = rbind(argmax, compose(first, last))
    k1 = fork(sfilter, identity, chain(lbind(matcher, first), first, f1))
    k2 = fork(sfilter, identity, chain(lbind(matcher, first), first, f2))
    g1 = compose(rbind(shift, LEFT), k1)
    g2 = compose(rbind(shift, RIGHT), k2)
    fun = fork(combine, g1, g2)
    wg = cover(I, merge(objs))
    O = paint(wg, mapply(fun, objs))
    return O


def verify_456873bc(I):
    ff = mapply(toindices, frontiers(I))
    fifu = matcher(chain(size, rbind(difference, ff), lbind(ofcolor, I)), ZERO)
    frontc = extract(palette(I), fifu)
    bgc = other(palette(merge(frontiers(I))), frontc)
    ofc = ofcolor(I, frontc)
    mf = branch(portrait(ofc), dmirror, identity)
    wg = mf(I)
    ofc2 = ofcolor(wg, frontc)
    wg2 = replace(wg, frontc, bgc)
    oh = height(ofc2)
    w = width(wg2)
    ow1 = subtract(ONE, multiply(subtract(NEG_ONE, w), FOUR))
    itvf = rbind(lbind(interval, ONE), ONE)
    fff = fork(multiply, identity, identity)
    sqf = fork(extract, itvf, lbind(matcher, fff))
    ow = halve(add(NEG_ONE, sqf(ow1)))
    ohow = astuple(oh, ow)
    ohowi = increment(ohow)
    oo = asindices(canvas(NEG_ONE, ohow))
    iix = apply(rbind(multiply, ohowi), oo)
    locs = apply(lbind(shift, oo), iix)
    fu = compose(rbind(sfilter, compose(flip, matcher(first, bgc))), rbind(toobject, wg2))
    objsa = apply(fu, locs)
    obj = normalize(argmax(objsa, size))
    f1 = chain(lbind(shift, obj), rbind(multiply, ohowi), last)
    f2 = fork(add, last, compose(rbind(multiply, ohowi), last))
    wg3 = paint(wg2, mapply(f1, obj))
    wg4 = fill(wg3, EIGHT, apply(f2, obj))
    O = mf(wg4)
    return O


def verify_45737921(I):
    objs = objects(I, F, T, T)
    k1 = lbind(lbind(fork, recolor), identity)
    k2 = rbind(rbind(chain, lbind(matcher, first)), lbind(compose, flip))
    f1 = chain(k1, k2, lbind(lbind, sfilter))
    f = fork(mapply, f1, palette)
    res = mapply(f, objs)
    O = paint(I, res)
    return O


def verify_45bbe264(I):
    oo = merge(fgpartition(I))
    f = fork(combine, hfrontier, vfrontier)
    res = mapply(fork(recolor, first, compose(f, last)), oo)
    res2 = apply(compose(f, last), oo)
    f3 = lbind(lbind(chain, positive), size)
    f4 = lbind(lbind, sfilter)
    f5 = lbind(lbind, contained)
    f6 = rbind(compose, f5)
    f7 = rbind(remove, res2)
    f2 = chain(f6, f3, compose(f4, f7))
    f1 = fork(sfilter, identity, f2)
    res3 = mapply(f1, res2)
    O = fill(paint(I, res), TWO, res3)
    return O


def verify_48131b3c(I):
    p = totuple(palette(I))
    bgc = first(p)
    fgc = last(p)
    gox = switch(I, bgc, fgc)
    go = hconcat(gox, gox)
    O = vconcat(go, go)
    return O


def verify_4852f2fa(I):
    objs = objects(I, T, T, T)
    obj = argmax(objs, size)
    nn = decrement(size(objs))
    h = height(obj)
    w = width(obj)
    fullw = multiply(w, nn)
    on = normalize(obj)
    mc = mostcolor(I)
    wg = canvas(mc, astuple(h, fullw))
    itv = interval(ZERO, nn, ONE)
    res = mapply(chain(lbind(shift, on), tojvec, lbind(multiply, w)), itv)
    O = paint(wg, res)
    return O


def verify_48f8583b(I):
    o = asobject(I)
    cc = leastcolor(I)
    sp = shape(I)
    go = canvas(ZERO, multiply(sp, sp))
    f = compose(lbind(shift, o), rbind(multiply, sp))
    res = mapply(f, ofcolor(I, cc))
    O = paint(go, res)
    return O


def verify_4aab4007(I):
    f1 = fork(astuple, identity, identity)
    f2 = compose(fork(combine, rbind(shoot, RIGHT), rbind(shoot, DOWN)), f1)
    FFx = compose(rbind(toobject, I), f2)
    f3 = compose(rbind(greater, TWO), numcolors)
    f4 = matcher(size, ZERO)
    FF = compose(fork(either, f3, f4), FFx)
    idx = minimum(sfilter(interval(ZERO, minimum(shape(I)), ONE), FF))
    wgr = mapply(compose(fork(recolor, mostcolor, toindices), FFx), interval(ZERO, idx, ONE))
    go = paint(I, wgr)
    idxt = astuple(idx, idx)
    inds = asindices(canvas(NEG_ONE, subtract(shape(I), idxt)))
    remo = toobject(shift(inds, idxt), I)
    gg1 = compose(rbind(astuple, decrement(height(I))), first)
    gg2 = compose(lbind(astuple, idx), last)
    A = apply(gg1, toindices(remo))
    B2 = apply(gg2, toindices(remo))
    B = difference(B2, apply(lbind(astuple, idx), interval(idx, add(idx, THREE), ONE)))
    mx = intersection(remo, shift(remo, RIGHT))
    noisec = color(mx)
    kf = fork(combine, rbind(shoot, UP_RIGHT), rbind(shoot, DOWN_LEFT))
    ui1 = chain(lbind(intersection, remo), rbind(toobject, I), kf)
    cf = chain(rbind(argmin, matcher(identity, noisec)), palette, ui1)
    ff = fork(recolor, cf, ui1)
    resf = mapply(ff, combine(A, B))
    O = paint(go, resf)
    return O


def verify_4c177718(I):
    c = leastcolor(merge(frontiers(I)))
    wg = hconcat(I, canvas(c, shape(I)))
    objs = objects(wg, F, T, T)
    ing = subgrid(argmax(objs, numcolors), I)
    outg = subgrid(argmin(objs, numcolors), I)
    inobjs = apply(normalize, objects(ing, T, T, T))
    outobj = merge(objects(outg, T, T, T))
    remo = remove(normalize(outobj), inobjs)
    arrow = combine(connect(ORIGIN, ZERO_BY_TWO), connect(RIGHT, astuple(TWO, ONE)))
    arr = combine(astuple(identity, cmirror), astuple(dmirror, hmirror))
    fset = rapply(arr, arrow)
    ff = chain(rbind(contained, fset), normalize, toindices)
    arrowo = extract(remo, ff)
    otho = other(remo, arrowo)
    oh = height(otho)
    ow = width(otho)
    no = normalize(toindices(arrowo))
    c1 = equality(no, identity(arrow))
    c2 = equality(no, dmirror(arrow))
    c3 = equality(no, hmirror(arrow))
    c4 = equality(no, cmirror(arrow))
    o1 = toivec(oh)
    o2 = tojvec(ow)
    o3 = invert(toivec(oh))
    o4 = invert(tojvec(ow))
    ofs1 = multiply(c1, o1)
    ofs2 = multiply(c2, o2)
    ofs3 = multiply(c3, o3)
    ofs4 = multiply(c4, o4)
    ofs = add(add(ofs1, ofs2), add(ofs3, ofs4))
    ofsx = add(ulcorner(outobj), ofs)
    O = paint(outg, shift(otho, ofsx))
    return O


def verify_4cd1b7b2(I):
    cols = remove(ZERO, palette(I))
    f1 = compose(lbind(matcher, first), first)
    f2 = rbind(ofcolor, ZERO)
    f3 = fork(difference, asobject, compose(lbind(recolor, ZERO), f2))
    f4 = rbind(matcher, ONE)
    f5 = chain(rbind(lbind(chain, size), f1), lbind(lbind, sfilter), f2)
    f6 = fork(sfilter, f2, compose(f4, f5))
    f7 = lbind(matcher, compose(first, last))
    f8 = chain(rbind(rbind(chain, first), f7), lbind(lbind, sfilter), f3)
    f9 = lbind(lbind(chain, first), lbind(difference, cols))
    k1 = chain(f9, lbind(compose, palette), f8)
    k2 = compose(rbind(lbind(fork, astuple), identity), k1)
    F1 = fork(apply, k2, f6)
    F = compose(dmirror, fork(paint, identity, F1))
    ff = power(F, FOUR)
    O = ff(I)
    return O


def verify_4e45f183(I):
    fc = color(merge(frontiers(I)))
    wg = hconcat(I, canvas(fc, shape(I)))
    objs = objects(wg, F, T, T)
    ulcs = apply(ulcorner, objs)
    objsn = apply(normalize, objs)
    lc = leastcolor(I)
    vmc = valmin(objs, rbind(colorcount, lc))
    midpart = argmax(objsn, rbind(colorcount, lc))
    d = height(midpart)
    d2 = halve(d)
    f1 = chain(lbind(greater, d2), compose(maximum, lrcorner), rbind(sfilter, matcher(first, lc)))
    cc = extract(objsn, f1)
    f2 = compose(lowermost, rbind(sfilter, matcher(first, lc)))
    ss = argmin(sfilter(objsn, fork(equality, identity, vmirror)), f2)
    wgx = canvas(fc, shape(I))
    wgxx = paint(paint(paint(wgx, shift(cc, UNITY)), shift(ss, astuple(ONE, add(TWO, d)))), shift(midpart, add(TWO_BY_TWO, d)))
    oo = merge(objects(wgxx, F, T, T))
    Fun = compose(rot90, rbind(paint, oo))
    FF = power(Fun, FOUR)
    O = FF(wgxx)
    return O


def verify_4e469f39(I):
    objs = objects(I, T, F, T)
    f1 = compose(first, fork(difference, box, toindices))
    hf = chain(rbind(compose, initset), lbind(rbind, manhattan), compose(initset, f1))
    f2 = fork(argmin, corners, hf)
    f3 = fork(subtract, f1, f2)
    f4 = compose(first, fork(intersection, outbox, compose(dneighbors, f1)))
    f = fork(shoot, f4, f3)
    res = combine(mapply(f, objs), mapply(delta, objs))
    O = fill(I, TWO, res)
    return O


def verify_4f537728(I):
    fc = color(merge(frontiers(I)))
    wg1 = hconcat(I, canvas(fc, shape(I)))
    objsb = objects(wg1, F, T, T)
    mx = valmax(objsb, size)
    objs = sfilter(objsb, matcher(size, mx))
    objsn = apply(normalize, totuple(objs))
    lc = leastcommon(apply(palette, objsn))
    so = extract(objs, matcher(palette, lc))
    wg = identity(I)
    shp = shape(so)
    prd = product(interval(multiply(NEG_ONE, double(TEN)), double(TEN), ONE), dneighbors(ORIGIN))
    f1 = fork(multiply, first, last)
    f2 = lbind(shift, so)
    f3 = lbind(multiply, increment(shp))
    f = chain(f2, f3, f1)
    res = mapply(f, prd)
    O = paint(I, res)
    return O


def verify_505fff84(I):
    p = palette(I)
    vm = valmin(p, lbind(colorcount, I))
    ab = sfilter(p, matcher(lbind(colorcount, I), vm))
    fx = chain(lbind(intersection, ab), palette, rbind(repeat, ONE))
    wg = sfilter(I, chain(positive, size, fx))
    f1 = chain(delta, rbind(mapply, ab), lbind(lbind, ofcolor))
    f = compose(first, fork(subgrid, f1, identity))
    O = apply(f, vsplit(wg, height(wg)))
    return O


def verify_506d28a5(I):
    th = tophalf(I)
    bh = bottomhalf(I)
    bgc = first(intersection(palette(th), palette(bh)))
    wg = canvas(THREE, shape(th))
    O = fill(wg, bgc, intersection(ofcolor(th, bgc), ofcolor(bh, bgc)))
    return O


def verify_50a16a69(I):
    mc = mostcolor(toobject(box(asindices(I)), I))
    obj = sfilter(asobject(I), compose(flip, matcher(first, mc)))
    x5 = astuple(vperiod(obj), hperiod(obj))
    ff = power(lbind(mapply, neighbors), FIVE)
    ofs = ff(neighbors(ORIGIN))
    res = apply(lbind(multiply, x5), ofs)
    fres = mapply(lbind(shift, obj), res)
    O = paint(I, shift(fres, LEFT))
    return O


def verify_50aad11f(I):
    objs = objects(I, T, T, T)
    cols = sizefilter(objs, ONE)
    remo = difference(objs, cols)
    condf1 = chain(size, lbind(sfilter, remo), lbind(rbind, hmatching))
    condf = matcher(condf1, ONE)
    cond = equality(size(sfilter(cols, condf)), size(cols))
    mf = branch(cond, dmirror, identity)
    wg = mf(I)
    objsx = objects(wg, T, T, T)
    colsx = sizefilter(objsx, ONE)
    remox = difference(objsx, colsx)
    colo = order(colsx, leftmost)
    remoxo = order(remox, leftmost)
    ff = fork(recolor, first, last)
    arr = pair(apply(color, colo), apply(normalize, remoxo))
    res = apply(ff, arr)
    dobj = first(remoxo)
    ww = width(dobj)
    nn = size(remoxo)
    w = multiply(ww, nn)
    res2 = interval(ZERO, w, ww)
    ofs = apply(tojvec, res2)
    resxx = mapply(fork(shift, first, last), pair(res, ofs))
    go = canvas(mostcolor(I), astuple(height(dobj), w))
    O = mf(paint(go, normalize(resxx)))
    return O


def verify_50f325b5(I):
    objc = leastcolor(I)
    obj = normalize(ofcolor(I, objc))
    hvm = astuple(hmirror, vmirror)
    cdm = astuple(dmirror, cmirror)
    arr = combine(repeat(identity, ONE), combine(cdm, hvm))
    farr = prapply(compose, arr, arr)
    objs = apply(normalize, rapply(farr, obj))
    innerf = fork(mapply, lbind(lbind, shift), compose(lbind(occurrences, I), lbind(recolor, THREE)))
    res = mapply(innerf, objs)
    O = fill(I, objc, res)
    return O


def verify_516b51b7(I):
    objsb = objects(I, T, F, F)
    objs = sfilter(objsb, fork(equality, toindices, backdrop))
    ndb2 = compose(flip, fork(equality, compose(double, halve), identity))
    r1fb = chain(rbind(lbind(chain, ndb2), initset), lbind(rbind, manhattan), box)
    r1f = fork(sfilter, compose(delta, box), r1fb)
    ofun1 = compose(lbind(recolor, THREE), fork(difference, compose(delta, box), r1f))
    ofun2 = compose(lbind(recolor, TWO), r1f)
    ofun = fork(combine, ofun1, ofun2)
    fres = mapply(ofun, objs)
    O = paint(I, fres)
    return O


def verify_5207a7b5(I):
    o = merge(fgpartition(I))
    ff1 = branch(hline(o), astuple(rot90, rot270), astuple(identity, identity))
    mf1, mf1i = ff1
    wg1 = mf1(I)
    o2 = merge(fgpartition(wg1))
    mf2 = branch(equality(ZERO, uppermost(o2)), identity, rot180)
    wg2 = mf2(wg1)
    ln = mapply(toindices, fgpartition(wg2))
    loc = argmax(ln, first)
    jj = last(loc)
    itv = interval(ONE, double(EIGHT), ONE)
    f1 = lbind(add, loc)
    f2 = lbind(add, jj)
    fa1 = compose(f1, fork(astuple, compose(invert, double), identity))
    fa2 = compose(lbind(astuple, NEG_ONE), f2)
    fa = fork(connect, fa1, fa2)
    fb1 = compose(f1, fork(astuple, double, invert))
    fb2 = chain(tojvec, f2, invert)
    fb = fork(connect, fb1, fb2)
    kf = fork(combine, compose(lbind(recolor, SIX), fa), compose(lbind(recolor, EIGHT), fb))
    go = paint(wg2, mapply(kf, itv))
    O = mf1i(mf2(go))
    return O


def verify_5289ad53(I):
    objs = objects(I, T, T, T)
    rc = size(colorfilter(objs, TWO))
    gc = size(colorfilter(objs, THREE))
    a = repeat(THREE, gc)
    b = repeat(TWO, rc)
    c = repeat(ZERO, subtract(SIX, add(gc, rc)))
    go = repeat(combine(combine(a, b), c), ONE)
    th = lefthalf(go)
    bh = righthalf(go)
    O = vconcat(th, bh)
    return O


def verify_52fd389e(I):
    objs = objects(I, F, T, T)
    f1 = lbind(power, outbox)
    f2 = compose(f1, fork(colorcount, identity, leastcolor))
    xf = compose(first, fork(rapply, compose(initset, f2), identity))
    f3a = compose(backdrop, xf)
    f3 = fork(difference, f3a, backdrop)
    f = fork(recolor, leastcolor, f3)
    res = mapply(f, objs)
    O = paint(I, res)
    return O


def verify_54db823b(I):
    mc = color(argmax(objects(I, T, F, F), fork(multiply, height, width)))
    objs = objects(hconcat(I, canvas(mc, shape(I))), F, T, T)
    f = fork(colorcount, identity, leastcolor)
    res = argmin(objs, f)
    O = fill(I, mc, res)
    return O


def verify_55059096(I):
    objs = objects(I, T, F, T)
    bgc = mostcolor(I)
    ofc = ofcolor(I, bgc)
    cens = apply(center, objs)
    prd = sfilter(product(cens, cens), compose(flip, fork(equality, first, last)))
    prd2 = sfilter(prd, compose(flip, fork(equality, compose(last, first), compose(last, last))))
    f1 = fork(subtract, compose(first, first), compose(first, last))
    f2 = fork(subtract, compose(last, first), compose(last, last))
    ratf = fork(divide, f1, f2)
    kf = compose(fork(multiply, identity, identity), ratf)
    condf = matcher(kf, ONE)
    innerf = fork(difference, fork(connect, first, last), identity)
    lns = apply(innerf, sfilter(prd2, condf))
    O = fill(I, TWO, mfilter(lns, matcher(compose(size, rbind(difference, ofc)), ZERO)))
    return O


def verify_551d5bf1(I):
    objs = objects(I, T, F, T)
    objsi = sfilter(objs, compose(flip, fork(equality, toindices, box)))
    f1 = compose(first, fork(difference, box, toindices))
    af = fork(equality, compose(first, f1), lowermost)
    bf = fork(equality, compose(first, f1), uppermost)
    cf = fork(equality, compose(last, f1), rightmost)
    df = fork(equality, compose(last, f1), leftmost)
    g = fork(astuple, fork(subtract, af, bf), fork(subtract, cf, df))
    fun = fork(shoot, f1, g)
    res = mapply(fun, objsi)
    O = fill(I, EIGHT, combine(res, mapply(delta, objs)))
    return O


def verify_55783887(I):
    bgc = mostcolor(I)
    ofc = ofcolor(I, ONE)
    pi = ofcolor(I, SIX)
    fifu = fork(subtract, compose(last, first), compose(last, last))
    r1 = sfilter(product(ofc, ofc), compose(flip, matcher(fifu, ZERO)))
    fifu2a = fork(subtract, compose(first, first), compose(first, last))
    fifu2b = fork(subtract, compose(last, first), compose(last, last))
    fifu2 = fork(divide, fifu2a, fifu2b)
    r2 = sfilter(r1, matcher(compose(fork(multiply, identity, identity), fifu2), ONE))
    res = mapply(fork(connect, first, last), r2)
    go = fill(I, ONE, res)
    ofc2 = ofcolor(go, ONE)
    ofcx = ofcolor(go, bgc)
    p = sfilter(pi, rbind(contained, ofc2))
    mf = chain(size, rbind(difference, ofc2), fork(connect, decrement, increment))
    p1 = sfilter(p, matcher(mf, ZERO))
    p2 = difference(p, p1)
    plns1 = mapply(fork(combine, rbind(shoot, UNITY), rbind(shoot, NEG_UNITY)), p2)
    plns2 = mapply(fork(combine, rbind(shoot, DOWN_LEFT), rbind(shoot, UP_RIGHT)), p1)
    O = fill(go, SIX, combine(plns1, plns2))
    return O


def verify_575b1a71(I):
    locs = mapply(toindices, fgpartition(I))
    jlocs = order(apply(last, locs), identity)
    itv = interval(ONE, SIX, ONE)
    fun = fork(recolor, first, chain(lbind(sfilter, locs), lbind(matcher, last), last))
    res = mapply(fun, pair(itv, jlocs))
    O = paint(I, res)
    return O


def verify_5783df64(I):
    rows = vsplit(I, THREE)
    grid = apply(rbind(hsplit, THREE), rows)
    O = apply(lbind(apply, leastcolor), grid)
    return O


def verify_58743b76(I):
    bo = toobject(box(asindices(I)), I)
    bgc = mostcolor(bo)
    wg = hconcat(I, canvas(bgc, shape(I)))
    objs = objects(wg, F, F, T)
    g1 = subgrid(argmin(objs, size), I)
    g2o = argmax(objs, size)
    g2 = subgrid(g2o, I)
    hfac = divide(height(g2), height(g1))
    wfac = divide(width(g2), width(g1))
    g3 = hupscale(vupscale(g1, hfac), wfac)
    bgc2 = mostcolor(g2)
    locs = difference(asindices(g2), ofcolor(g2, bgc2))
    res = toobject(locs, g3)
    O = paint(I, shift(res, ulcorner(g2o)))
    return O


def verify_58e15b12(I):
    fgp = fgpartition(I)
    objs = objects(I, T, F, T)
    bgc = mostcolor(I)
    go = canvas(bgc, shape(I))
    itv = interval(ZERO, multiply(THREE, TEN), ONE)
    ff = fork(add, uppermost, leftmost)
    kf1 = fork(difference, fork(connect, ulcorner, llcorner), toindices)
    kf2 = matcher(compose(size, kf1), ZERO)
    kf3 = compose(rbind(order, ff), lbind(colorfilter, objs))
    kf4 = lbind(apply, fork(multiply, first, last))
    t1 = chain(shape, first, compose(kf3, color))
    ifu = fork(mapply, compose(lbind(lbind, shift), last), chain(kf4, rbind(product, itv), first))
    t2 = rbind(rbind(branch, NEG_ONE), ONE)
    t3 = compose(rbind(multiply, DOWN_LEFT), t1)
    t4 = fork(multiply, compose(t2, kf2), t3)
    t5 = fork(astuple, compose(invert, t1), t4)
    t6 = fork(astuple, t1, compose(rbind(multiply, NEG_ONE), t4))
    t7 = fork(pair, fork(astuple, t5, t6), chain(lbind(apply, toindices), kf3, color))
    fun = compose(lbind(mapply, ifu), t7)
    io1 = chain(fun, first, last)
    setf = chain(merge, initset, io1)
    io2 = fork(intersection, setf, compose(rbind(ofcolor, bgc), first))
    uza = fork(recolor, chain(color, first, last), io2)
    uzb = compose(lbind(recolor, SIX), fork(difference, io1, io2))
    fun211 = fork(combine, uza, uzb)
    fun21 = fork(paint, first, fun211)
    fun22 = fork(remove, compose(first, last), last)
    fun2 = fork(astuple, fun21, fun22)
    ip = astuple(go, totuple(fgp))
    fu = power(fun2, size(fgp))
    O = first(fu(ip))
    return O


def verify_59341089(I):
    go = hconcat(vmirror(I), I)
    O = hconcat(go, go)
    return O


def verify_5a5a2103(I):
    fc = color(merge(frontiers(I)))
    wgx = hconcat(I, canvas(fc, shape(I)))
    bobjs = objects(wgx, F, T, T)
    bgc = mostcolor(merge(bobjs))
    fif = compose(flip, matcher(palette, initset(bgc)))
    bobjs2 = sfilter(bobjs, fif)
    c = greater(size(apply(leftmost, bobjs2)), size(apply(uppermost, bobjs2)))
    mf = branch(c, dmirror, identity)
    wg = mf(I)
    objs = objects(hconcat(wg, canvas(fc, shape(wg))), F, T, T)
    crns = apply(ulcorner, objs)
    cobjs = sfilter(objs, fif)
    jj = leastcommon(apply(leftmost, totuple(cobjs)))
    indico = extract(cobjs, matcher(leftmost, jj))
    cobjs2 = remove(indico, cobjs)
    indicox = sfilter(normalize(indico), compose(flip, matcher(first, bgc)))
    go = fill(wg, bgc, merge(objs))
    f1 = chain(lbind(sfilter, crns), lbind(matcher, first), uppermost)
    kk1 = compose(rbind(other, bgc), palette)
    kk2 = compose(lbind(mapply, lbind(shift, indicox)), f1)
    fun = fork(recolor, kk1, kk2)
    fres = mapply(fun, cobjs2)
    O = mf(paint(go, fres))
    return O


def verify_5af49b42(I):
    objs = objects(I, F, T, T)
    dests = sizefilter(objs, ONE)
    srcs = difference(objs, dests)
    f1 = chain(lbind(extract, srcs), compose(rbind(compose, palette), lbind(lbind, contained)), color)
    f2 = fork(shift, f1, chain(invert, last, fork(extract, f1, compose(lbind(matcher, first), color))))
    f = fork(shift, f2, center)
    res = mapply(f, dests)
    O = paint(I, res)
    return O


def verify_5b526a93(I):
    objs = objects(I, T, T, T)
    crns = difference(product(apply(uppermost, objs), apply(leftmost, objs)), apply(ulcorner, objs))
    objx = normalize(first(objs))
    res = mapply(lbind(shift, objx), crns)
    O = fill(I, EIGHT, res)
    return O


def verify_5b6cbef5(I):
    hw = shape(I)
    obj = sfilter(asobject(I), compose(flip, matcher(first, ZERO)))
    go = canvas(ZERO, multiply(hw, hw))
    res = mapply(lbind(shift, obj), apply(lbind(multiply, hw), toindices(obj)))
    O = paint(go, res)
    return O


def verify_5d2a5c43(I):
    lh = lefthalf(I)
    rh = righthalf(I)
    l1 = ofcolor(lh, ZERO)
    l2 = ofcolor(rh, ZERO)
    O = fill(lh, EIGHT, difference(asindices(lh), intersection(l1, l2)))
    return O


def verify_604001fa(I):
    objs = objects(I, T, T, T)
    indicobjs = sizefilter(objs, THREE)
    resobjs = difference(objs, indicobjs)
    bo = backdrop(insert(UNITY, initset(ORIGIN)))
    o1 = remove(UNITY, bo)
    o2 = remove(RIGHT, bo)
    o3 = remove(ORIGIN, bo)
    o4 = remove(DOWN, bo)
    mpra = astuple(astuple(o1, SIX), astuple(o2, EIGHT))
    mprb = astuple(astuple(o3, THREE), astuple(o4, FOUR))
    mpr = combine(mpra, mprb)
    f1 = compose(lbind(argmin, resobjs), lbind(lbind, manhattan))
    f2 = chain(last, lbind(extract, mpr), chain(lbind(matcher, first), toindices, normalize))
    fun = fork(recolor, f2, f1)
    res = mapply(fun, indicobjs)
    wg = fill(I, mostcolor(I), merge(indicobjs))
    O = paint(wg, res)
    return O


def verify_60c09cac(I):
    O = upscale(I, TWO)
    return O


def verify_62ab2642(I):
    objs = objects(I, T, F, F)
    f1 = fork(multiply, height, width)
    amo = argmax(objs, f1)
    remo = sfilter(objs, compose(flip, matcher(color, color(amo))))
    mino = argmin(remo, size)
    maxo = argmax(remo, size)
    wg = fill(I, SEVEN, mino)
    O = fill(wg, EIGHT, maxo)
    return O


def verify_62b74c02(I):
    w = width(I)
    p = partition(I)
    rc = argmax(p, rightmost)
    obj = difference(merge(p), rc)
    ow = width(obj)
    gox = subgrid(obj, I)
    xx = dmirror(repeat(last(dmirror(gox)), subtract(w, double(ow))))
    O = hconcat(hconcat(gox, xx), gox)
    return O


def verify_639f5a19(I):
    objsb = objects(I, T, F, F)
    bgo = argmax(objsb, fork(multiply, height, width))
    objs = remove(bgo, objsb)
    ff1 = chain(rbind(compose, initset), lbind(rbind, manhattan), initset)
    faxb = chain(rbind(compose, ff1), lbind(lbind, argmin), corners)
    fax = fork(matcher, faxb, ulcorner)
    fbx = fork(matcher, faxb, llcorner)
    fcx = fork(matcher, faxb, urcorner)
    fdx = fork(matcher, faxb, lrcorner)
    fa = compose(lbind(recolor, SIX), fork(sfilter, identity, fax))
    fb = compose(lbind(recolor, TWO), fork(sfilter, identity, fbx))
    fc = compose(lbind(recolor, ONE), fork(sfilter, identity, fcx))
    fd = compose(lbind(recolor, THREE), fork(sfilter, identity, fdx))
    fun = fork(combine, fork(combine, fa, fb), fork(combine, fc, fd))
    res1 = mapply(fun, apply(box, objs))
    res2 = mapply(fun, apply(inbox, objs))
    res = combine(res1, res2)
    wg = fill(I, FOUR, merge(objs))
    O = paint(wg, res)
    return O


def verify_642248e4(I):
    c = equality(ONE, size(dedupe(first(I))))
    mf = branch(c, identity, dmirror)
    wg = mf(I)
    c1 = first(first(wg))
    c2 = first(last(wg))
    mc = mostcolor(I)
    oc = other(difference(palette(I), astuple(c1, c2)), mc)
    ofc = ofcolor(wg, oc)
    hh = halve(height(wg))
    ofc1 = sfilter(ofc, compose(lbind(greater, hh), first))
    ofc2 = difference(ofc, ofc1)
    go = fill(wg, c1, shift(ofc1, UP))
    go2 = fill(go, c2, shift(ofc2, DOWN))
    O = mf(go2)
    return O


def verify_64a7c07e(I):
    objs = objects(I, F, T, T)
    f = fork(shift, identity, compose(tojvec, width))
    wg = cover(I, merge(objs))
    O = paint(wg, mapply(f, objs))
    return O


def verify_66e6c45b(I):
    objs = objects(I, T, F, T)
    wg = cover(I, merge(objs))
    f1 = chain(lbind(argmin, corners(asindices(I))), rbind(compose, initset), lbind(lbind, manhattan))
    fun = fork(shift, identity, fork(position, identity, compose(initset, f1)))
    O = paint(wg, mapply(fun, objs))
    return O


def verify_66f2d22f(I):
    ll = lefthalf(I)
    rr = righthalf(I)
    bgc = first(intersection(palette(ll), palette(rr)))
    g = canvas(bgc, shape(ll))
    O = fill(g, FIVE, intersection(ofcolor(ll, bgc), ofcolor(rr, bgc)))
    return O


def verify_67636eac(I):
    objs = objects(I, T, T, T)
    rr = apply(chain(totuple, lbind(apply, first), toindices), totuple(objs))
    flg = equality(numcolors(rr), multiply(height(first(objs)), size(objs)))
    mf = branch(flg, dmirror, identity)
    wg = mf(I)
    objs2 = objects(wg, T, T, T)
    oh = height(first(objs2))
    ow = width(first(objs2))
    go = canvas(mostcolor(I), astuple(oh, size(objs2)*ow))
    oo = order(objs2, leftmost)
    itv = interval(ZERO, size(oo), ONE)
    f = fork(shift, compose(normalize, last), chain(tojvec, rbind(multiply, ow), first))
    gox = paint(go, mapply(f, pair(itv, oo)))
    O = mf(gox)
    return O


def verify_68b67ca3(I):
    O = compress(I)
    return O


def verify_69889d6e(I):
    go = identity(I)
    finds = asindices(I)
    bgc = mostcolor(I)
    c1 = leastcolor(toobject(box(asindices(I)), I))
    sp = center(ofcolor(I, c1))
    ll = compose(last, last)
    fl = compose(first, last)
    f1 = fork(add, fl, ll)
    f2 = rbind(rbind(branch, UP), RIGHT)
    f3 = chain(f2, rbind(equality, UP), ll)
    f4 = fork(add, fl, f3)
    f5 = chain(flip, rbind(contained, finds), f1)
    f6 = matcher(fork(index, first, f1), bgc)
    f7 = matcher(fork(index, first, f4), bgc)
    f8 = fork(multiply, f5, fl)
    f9 = fork(multiply, f7, f4)
    f10 = fork(multiply, compose(flip, f7), fl)
    f11 = fork(add, f9, f10)
    f12 = fork(multiply, compose(flip, f6), f11)
    f13 = fork(multiply, f6, f1)
    f14 = fork(add, f13, f12)
    f15 = fork(multiply, f6, f3)
    f16 = fork(multiply, compose(flip, f6), ll)
    f17 = fork(add, f15, f16)
    f18 = fork(multiply, f5, ll)
    f19 = fork(multiply, compose(flip, f5), f17)
    f20 = fork(add, f8, fork(multiply, compose(flip, f5), f14))
    f21 = fork(add, f18, f19)
    f22 = fork(paint, first, chain(lbind(recolor, c1), initset, f20))
    f = fork(astuple, f22, fork(astuple, f20, f21))
    ff = power(f, multiply(TEN, SIX))
    O = first(ff(astuple(go, astuple(sp, UP))))
    return O


def verify_6a11f6da(I):
    vs = vsplit(I, THREE)
    g1 = first(vs)
    g3 = last(vs)
    g2 = first(remove(g1, vs))
    bgc = first(intersection(palette(g1), palette(g2)))
    c1 = other(palette(g1), bgc)
    c3 = other(palette(g3), bgc)
    l1 = ofcolor(g1, c1)
    l3 = ofcolor(g3, c3)
    O = fill(fill(g2, c1, l1), c3, l3)
    return O


def verify_6df30ad6(I):
    objs = objects(I, T, F, T)
    amo = argmax(objs, size)
    remo = remove(amo, objs)
    cells = merge(remo)
    f1 = fork(add, first, last)
    f2 = fork(multiply, identity, identity)
    fifx = compose(lbind(lbind(chain, f1), f2), lbind(lbind, subtract))
    fifu = compose(lbind(valmin, toindices(amo)), fifx)
    ami = argmin(toindices(cells), fifu)
    col = index(I, ami)
    wg = cover(I, merge(objs))
    O = fill(wg, col, amo)
    return O


def verify_6ea4a07e(I):
    col = other(palette(I), ZERO)
    r1 = branch(equality(col, THREE), ONE, TWO)
    r2 = branch(equality(col, FIVE), FOUR, r1)
    O = replace(replace(I, ZERO, r2), col, ZERO)
    return O


def verify_6f473927(I):
    c = equality(dedupe(first(dmirror(I))), repeat(ZERO, ONE))
    mf = branch(c, identity, vmirror)
    col = other(palette(I), ZERO)
    ls = mf(I)
    rs = vmirror(replace(switch(ls, col, ZERO), col, EIGHT))
    O = mf(hconcat(ls, rs))
    return O


def verify_7039b2d7(I):
    mc = mostcolor(I)
    mcc = compose(size, rbind(sfilter, matcher(identity, mc)))
    a = valmax(dmirror(I), mcc)
    b = valmax(I, mcc)
    shp = increment(subtract(shape(I), astuple(a, b)))
    O = canvas(mc, shp)
    return O


def verify_705a3229(I):
    fgp = merge(fgpartition(I))
    hh = halve(height(I))
    ww = halve(width(I))
    f1 = compose(fork(astuple, compose(toivec, first), compose(tojvec, last)), increment)
    f2 = lbind(multiply, NEG_TWO)
    f3 = chain(f2, lbind(greater, hh), first)
    f4 = chain(f2, lbind(greater, ww), last)
    f5 = fork(astuple, f3, f4)
    fun1 = fork(mapply, compose(lbind(lbind, shoot), last), chain(f1, f5, last))
    fun = fork(recolor, first, fun1)
    res = mapply(fun, fgp)
    O = paint(I, res)
    return O


def verify_712bf12e(I):
    f1 = matcher(chain(size, rbind(difference, box(asindices(I))), lbind(ofcolor, I)), ZERO)
    col = extract(palette(I), f1)
    f2 = matcher(chain(uppermost, rbind(ofcolor, col), chain(first, rbind(rapply, I), compose(initset, first))), ZERO)
    p1 = astuple(identity, identity)
    p2 = astuple(rot90, rot270)
    p3 = astuple(rot270, rot90)
    p4 = astuple(rot180, rot180)
    ab = extract(combine(astuple(p1, p2), astuple(p3, p4)), f2)
    a = first(ab)
    b = last(ab)
    wg = rot180(a(I))
    locs = ofcolor(wg, col)
    plocs = ofcolor(wg, mostcolor(wg))
    g1 = rbind(contained, plocs)
    g2 = compose(rbind(add, UP), last)
    g3 = compose(rbind(add, RIGHT), last)
    g4 = chain(flip, matcher(first, ZERO), last)
    g5 = rbind(rbind(branch, last), g3)
    g6 = rbind(branch, g2)
    g7 = fork(both, g4, compose(g1, g2))
    g8 = fork(both, g4, compose(g1, g3))
    g9 = fork(g6, compose(flip, g7), compose(g5, g8))
    spxf = compose(first, fork(rapply, compose(initset, g9), identity))
    innerf = fork(astuple, fork(insert, spxf, first), spxf)
    pf = power(innerf, multiply(TEN, SIX))
    fullf = chain(first, pf, fork(astuple, initset, identity))
    res = mapply(fullf, locs)
    O = b(rot180(fill(wg, col, res)))
    return O


def verify_72207abc(I):
    f1 = chain(leftmost, merge, fgpartition)
    ffx = chain(f1, first, compose(rbind(rapply, I), initset))
    ff = matcher(ffx, ZERO)
    mf = extract(combine(astuple(identity, dmirror), astuple(cmirror, vmirror)), ff)
    wg = mf(I)
    fgp = merge(fgpartition(wg))
    ilocs = apply(first, toindices(fgp))
    jlocs = apply(compose(halve, fork(multiply, identity, increment)), interval(ZERO, width(wg), ONE))
    k1 = chain(lbind(apply, first), rbind(order, compose(last, last)), lbind(sfilter, fgp))
    k2 = compose(k1, lbind(matcher, compose(first, last)))
    mdf = fork(subtract, compose(first, first), fork(multiply, fork(divide, compose(first, first), compose(size, last)), compose(size, last)))
    getmod1 = fork(pair, chain(rbind(lbind(interval, ZERO), ONE), size, last), last)
    getmod2 = compose(lbind(matcher, first), mdf)
    getmod = compose(last, fork(extract, getmod1, getmod2))
    hf1 = chain(lbind(compose, getmod), lbind(rbind, astuple), k2)
    hfx = compose(rbind(compose, last), lbind(lbind, astuple))
    hf2 = fork(lbind(fork, astuple), hf1, hfx)
    itvx = pair(interval(ZERO, size(jlocs), ONE), jlocs)
    outerfun = compose(rbind(apply, itvx), hf2)
    res = mapply(outerfun, ilocs)
    O = mf(paint(wg, res))
    return O


def verify_72a961c9(I):
    objs = objects(I, F, T, T)
    rf = fork(connect, identity, rbind(subtract, toivec(THREE)))
    bf = fork(connect, identity, rbind(subtract, toivec(TWO)))
    rff = rbind(sfilter, matcher(first, TWO))
    bff = rbind(sfilter, matcher(first, EIGHT))
    f1 = chain(lbind(mapply, rf), toindices, rff)
    f2 = chain(lbind(mapply, bf), toindices, bff)
    cf = chain(rbind(other, EIGHT), lbind(remove, TWO), palette)
    fun1 = fork(recolor, cf, fork(difference, fork(combine, f1, f2), fork(combine, compose(toindices, rff), compose(toindices, bff))))
    fun2 = fork(combine, compose(rbind(shift, toivec(invert(FOUR))), rff), compose(rbind(shift, toivec(invert(THREE))), bff))
    fun = fork(combine, fun1, fun2)
    res1 = mapply(fun, objs)
    O = paint(I, res1)
    return O


def verify_73182012(I):
    obj = asobject(I)
    bgc = argmax(palette(I), compose(fork(multiply, height, width), lbind(ofcolor, I)))
    obj2 = sfilter(obj, compose(flip, matcher(first, bgc)))
    wg = subgrid(obj2, I)
    O = lefthalf(tophalf(wg))
    return O


def verify_73c3b0d8(I):
    mc = mostcolor(I)
    fc = other(palette(merge(frontiers(I))), mc)
    ofc = ofcolor(I, fc)
    dots = difference(merge(fgpartition(I)), recolor(fc, ofc))
    wg = cover(I, dots)
    wg2 = paint(wg, shift(dots, DOWN))
    iloc = uppermost(ofc)
    ff = chain(lbind(greater, iloc), first, last)
    res = argmax(sfilter(dots, ff), compose(first, last))
    col = first(res)
    cp = last(res)
    ln = combine(shoot(cp, UP_RIGHT), shoot(cp, NEG_UNITY))
    O = fill(wg2, col, shift(ln, DOWN))
    return O


def verify_73ccf9c2(I):
    objs = objects(I, F, T, T)
    obj = extract(objs, compose(flip, fork(equality, identity, vmirror)))
    wg = canvas(mostcolor(I), shape(obj))
    O = paint(wg, normalize(obj))
    return O


def verify_759f3fd3(I):
    f = totuple(frontiers(I))
    a = first(f)
    b = last(f)
    loc = center(intersection(a, b))
    bx = initset(loc)
    fx = fork(combine, identity, compose(outbox, outbox))
    resf = power(fx, maximum(shape(I)))
    res = resf(bx)
    O = fill(I, FOUR, intersection(res, ofcolor(I, mostcolor(I))))
    return O


def verify_762cd429(I):
    fxb = chain(leftmost, merge, fgpartition)
    fx = chain(first, rbind(rapply, I), compose(initset, lbind(compose, fxb)))
    ff = extract(combine(astuple(identity, dmirror), astuple(cmirror, vmirror)), matcher(fx, ZERO))
    wg = ff(I)
    obj = merge(fgpartition(wg))
    f1 = compose(fork(astuple, chain(invert, halve, height), width), last)
    f2 = fork(shift, compose(rbind(upscale, TWO), last), f1)
    fun = fork(astuple, fork(combine, f2, first), f2)
    fulf = power(fun, FIVE)
    O = ff(paint(wg, first(fulf(astuple(obj, obj)))))
    return O


def verify_770cc55f(I):
    f1 = frontiers(I)
    c1 = positive(size(sfilter(f1, hline)))
    mf1 = branch(c1, identity, dmirror)
    wg1 = mf1(I)
    f2 = merge(frontiers(wg1))
    fgp = merge(fgpartition(wg1))
    objs = objects(wg1, T, F, F)
    col = argmin(palette(wg1), compose(size, lbind(colorfilter, objs)))
    mp = sfilter(intersection(fgp, f2), matcher(first, col))
    loci = uppermost(mp)
    o2 = toindices(difference(fgp, mp))
    ss1 = size(sfilter(o2, compose(lbind(greater, loci), first)))
    ss2 = size(sfilter(o2, compose(rbind(greater, loci), first)))
    c2 = greater(ss1, ss2)
    mf2 = branch(c2, identity, hmirror)
    wg2 = mf2(wg1)
    objs2 = objects(wg2, T, F, T)
    objs3 = difference(objs2, colorfilter(objs2, col))
    uppero = argmin(objs3, uppermost)
    ulc = astuple(increment(lowermost(uppero)), valmax(objs3, leftmost))
    lrc = astuple(decrement(uppermost(ofcolor(wg2, col))), valmin(objs3, rightmost))
    bd = backdrop(insert(ulc, initset(lrc)))
    O = mf1(mf2(fill(wg2, FOUR, bd)))
    return O


def verify_782b5218(I):
    objs = objects(I, T, F, F)
    objs2 = difference(objs, colorfilter(objs, ZERO))
    linc = leastcommon(apply(color, totuple(objs2)))
    ofc = ofcolor(I, linc)
    otch = other(remove(ZERO, palette(I)), linc)
    rem = difference(asindices(I), ofc)
    w = width(I)
    h = height(I)
    wg = fill(I, ZERO, rem)
    objsx = colorfilter(objects(wg, T, F, F), ZERO)
    fefe1 = compose(rbind(manhattan, initset(tojvec(halve(w)))), initset)
    fefe2 = compose(rbind(manhattan, initset(astuple(decrement(h), halve(w)))), initset)
    fefe = fork(subtract, fefe1, fefe2)
    uppero = argmax(colorfilter(objsx, ZERO), compose(fefe, centerofmass))
    O = fill(wg, otch, uppero)
    return O


def verify_7953d61e(I):
    O = vconcat(hconcat(I, rot270(I)), hconcat(rot180(I), rot90(I)))
    return O


def verify_7bb29440(I):
    objs = objects(I, F, F, T)
    ff = fork(subtract, size, fork(colorcount, identity, mostcolor))
    ro = argmin(objs, ff)
    O = subgrid(ro, I)
    return O


def verify_7c8af763(I):
    bgc = mostcolor(I)
    tmpo = colorfilter(objects(I, T, F, F), bgc)
    remo = difference(asobject(I), merge(tmpo))
    fc = mostcolor(remo)
    f1 = rbind(sfilter, compose(flip, matcher(first, fc)))
    f2 = chain(f1, rbind(toobject, I), outbox)
    f3 = chain(lbind(apply, first), totuple, f2)
    f4 = chain(size, fork(sfilter, identity, compose(lbind(matcher, identity), mostcommon)), f3)
    f5 = fork(matcher, compose(lbind(lbind, colorcount), f2), f4)
    f6 = chain(positive, decrement, size)
    f7 = compose(f6, fork(sfilter, compose(palette, f2), f5))
    f8 = rbind(rbind(branch, compose(mostcolor, f2)), color)
    f9 = rbind(lbind(fork, recolor), identity)
    inerf = compose(first, fork(rapply, chain(initset, f8, f7), identity))
    ff = f9(inerf)
    res = mapply(ff, tmpo)
    O = paint(I, res)
    return O


def verify_7c9b52a0(I):
    objs = objects(I, F, F, T)
    mc = mostcolor(merge(objs))
    f = compose(rbind(sfilter, compose(flip, matcher(first, mc))), normalize)
    res = mapply(f, objs)
    wg = canvas(mc, shape(first(objs)))
    O = paint(wg, res)
    return O


def verify_7d1f7ee8(I):
    rings = objects(I, T, F, T)
    f1 = rbind(lbind(chain, size), backdrop)
    f2 = chain(f1, lbind(lbind, difference), toindices)
    f3 = chain(lbind(sfilter, rings), rbind(matcher, ZERO), f2)
    ff = fork(multiply, height, width)
    f = fork(recolor, chain(color, rbind(argmax, ff), f3), identity)
    O = paint(I, mapply(f, rings))
    return O


def verify_7e02026e(I):
    obj = insert(UNITY, dneighbors(UNITY))
    occs = occurrences(I, recolor(ZERO, obj))
    res = mapply(lbind(shift, obj), occs)
    O = fill(I, THREE, res)
    return O


def verify_7ee1c6ea(I):
    p = palette(I)
    ringc = extract(p, compose(fork(equality, box, identity), lbind(ofcolor, I)))
    ring = ofcolor(I, ringc)
    othercs = totuple(remove(ringc, remove(ZERO, p)))
    a = first(othercs)
    b = last(othercs)
    wg = subgrid(ring, I)
    wg2 = switch(wg, a, b)
    O = paint(I, shift(asobject(wg2), ulcorner(ring)))
    return O


def verify_817e6c09(I):
    objs = objects(I, T, F, T)
    objso = order(objs, compose(invert, rightmost))
    prd = pair(interval(ZERO, size(objso), ONE), objso)
    dbt = compose(fork(equality, identity, compose(double, halve)), first)
    robjs = mapply(last, sfilter(prd, dbt))
    O = fill(I, EIGHT, robjs)
    return O


def verify_81c0276b(I):
    fc = color(merge(frontiers(I)))
    bgc = color(merge(frontiers(compress(I))))
    wg = hconcat(I, canvas(fc, shape(I)))
    objs = objects(wg, F, T, T)
    cols = remove(fc, remove(bgc, palette(I)))
    bf = compose(rbind(compose, palette), lbind(lbind, contained))
    sizefun = chain(size, lbind(sfilter, objs), bf)
    n = size(cols)
    go = canvas(bgc, astuple(n, valmax(cols, sizefun)))
    cols2 = totuple(cols)
    szes = apply(sizefun, cols2)
    prd = pair(cols2, szes)
    itv = interval(ZERO, n, ONE)
    f2 = fork(astuple, first, chain(decrement, last, last))
    f3 = fork(connect, compose(toivec, first), f2)
    f = fork(recolor, compose(first, last), f3)
    res = mapply(f, pair(itv, order(prd, last)))
    O = paint(go, res)
    return O


def verify_833dafe3(I):
    go = hconcat(vmirror(I), I)
    O = vconcat(hmirror(go), go)
    return O


def verify_84db8fc4(I):
    bobjs = colorfilter(objects(I, T, F, F), ZERO)
    wg = replace(I, ZERO, FIVE)
    O = fill(wg, TWO, mfilter(bobjs, rbind(bordering, I)))
    return O


def verify_84f2aca1(I):
    objs = objects(I, T, F, T)
    greys = sizefilter(objs, EIGHT)
    ofg = mapply(delta, greys)
    ofo = mapply(delta, difference(objs, greys))
    wg = fill(I, FIVE, ofg)
    O = fill(wg, SEVEN, ofo)
    return O


def verify_8597cfd7(I):
    f = frontiers(I)
    p = palette(I)
    copts = intersection(p, apply(color, f))
    fc = argmin(copts, lbind(colorcount, I))
    iloc = uppermost(ofcolor(I, fc))
    reds = ofcolor(I, TWO)
    yells = ofcolor(I, FOUR)
    ff = compose(lbind(greater, iloc), first)
    rti = sfilter(reds, ff)
    rbi = difference(reds, rti)
    yti = sfilter(yells, ff)
    ybi = difference(yells, yti)
    numr = subtract(size(rbi), size(rti))
    numy = subtract(size(ybi), size(yti))
    c = greater(numr, numy)
    resc = branch(c, TWO, FOUR)
    O = canvas(resc, TWO_BY_TWO)
    return O


def verify_85b81ff1(I):
    objs = objects(I, T, T, F)
    shps = apply(shape, totuple(objs))
    fc = mostcolor(mfilter(objs, matcher(shape, leastcommon(shps))))
    wg = hconcat(I, canvas(fc, astuple(height(I), ONE)))
    vf = size(colorfilter(frontiers(wg), fc))
    arr = hsplit(wg, vf)
    oo = order(arr, compose(invert, rbind(colorcount, fc)))
    go = dmirror(mapply(dmirror, oo))
    O = crop(go, ORIGIN, shape(I))
    return O


def verify_85fa5666(I):
    robjs = colorfilter(objects(I, T, F, F), TWO)
    idxf = lbind(index, I)
    f1 = fork(recolor, compose(idxf, ulcorner), compose(rbind(shoot, UP_RIGHT), urcorner))
    f2 = fork(recolor, compose(idxf, urcorner), compose(rbind(shoot, UNITY), lrcorner))
    f3 = fork(recolor, compose(idxf, lrcorner), compose(rbind(shoot, DOWN_LEFT), llcorner))
    f4 = fork(recolor, compose(idxf, llcorner), compose(rbind(shoot, NEG_UNITY), ulcorner))
    f = fork(combine, fork(combine, f1, f2), fork(combine, f3, f4))
    res = mapply(compose(f, outbox), robjs)
    O = paint(I, res)
    return O


def verify_8719f442(I):
    h = height(I)
    w = width(I)
    hw = shape(I)
    obj = sfilter(asobject(I), compose(flip, matcher(first, ZERO)))
    go = canvas(ZERO, multiply(hw, add(TWO, hw)))
    gob = shift(asobject(vupscale(hupscale(I, w), h)), hw)
    gox = paint(go, gob)
    bx = box(asindices(I))
    pout = difference(outbox(bx), corners(outbox(bx)))
    flocs = shift(intersection(pout, mapply(dneighbors, toindices(obj))), UNITY)
    f = compose(lbind(shift, obj), rbind(multiply, hw))
    res = mapply(f, flocs)
    O = paint(gox, res)
    return O


def verify_88207623(I):
    objs = objects(I, F, T, T)
    cobjs = sizefilter(objs, ONE)
    srcos = difference(objs, cobjs)
    mff = rbind(rbind(branch, hmirror), vmirror)
    fiff = rbind(rbind(branch, lowermost), rightmost)
    dimff = rbind(rbind(branch, height), width)
    sgnf = rbind(rbind(branch, NEG_ONE), ONE)
    vff = rbind(rbind(branch, toivec), tojvec)
    f1 = fork(sfilter, identity, compose(lbind(matcher, first), leastcolor))
    colf = chain(color, lbind(argmax, cobjs), compose(rbind(compose, center), lbind(rbind, contained)))
    f2 = fork(difference, identity, f1)
    f3 = compose(vline, f1)
    hf1 = compose(first, fork(rapply, chain(initset, fiff, f3), f1))
    hf2 = compose(first, fork(rapply, chain(initset, fiff, f3), identity))
    g1 = fork(equality, hf1, hf2)
    hf4 = chain(increment, first, fork(rapply, chain(initset, dimff, f3), f2))
    hf3 = fork(multiply, compose(sgnf, g1), hf4)
    g2 = compose(first, fork(rapply, chain(initset, vff, f3), hf3))
    gk = compose(first, fork(rapply, chain(initset, mff, f3), f2))
    g3 = compose(toindices, fork(shift, gk, g2))
    f = compose(fork(recolor, colf, identity), g3)
    res = mapply(f, srcos)
    O = paint(I, res)
    return O


def verify_8a371977(I):
    fc = color(merge(frontiers(I)))
    inds = difference(asindices(I), ofcolor(I, fc))
    ob = outbox(inds)
    wg = hconcat(I, canvas(fc, shape(I)))
    objs = objects(wg, T, F, T)
    go = fill(I, THREE, merge(objs))
    O = fill(go, TWO, mfilter(objs, lbind(adjacent, ob)))
    return O


def verify_8b28cd80(I):
    mc = mostcolor(I)
    fgc = leastcolor(I)
    sh = shape(I)
    go = canvas(mc, multiply(sh, sh))
    loc = center(ofcolor(I, fgc))
    loc2 = add(loc, multiply(loc, sh))
    aa = combine(astuple(UP, RIGHT), astuple(DOWN, LEFT))
    bb = combine(astuple(RIGHT, DOWN), astuple(LEFT, UP))
    ab = pair(aa, bb)
    mpr = chain(last, lbind(extract, ab), lbind(matcher, first))
    ff = fork(add, identity, compose(flip, fork(equality, identity, compose(double, halve))))
    epf = fork(add, compose(last, first), fork(multiply, chain(ff, first, first), compose(first, last)))
    fun1 = fork(astuple, chain(increment, first, first), epf)
    fun2 = fork(astuple, chain(mpr, first, last), fork(combine, compose(last, last), fork(connect, compose(last, first), epf)))
    fun = fork(astuple, fun1, fun2)
    F = power(fun, multiply(TEN, SIX))
    res = F(astuple(astuple(ONE, loc2), astuple(UP, initset(loc2))))
    O = fill(go, fgc, last(last(res)))
    return O


def verify_8ba14f53(I):
    objs = objects(I, T, F, T)
    lobj = normalize(argmin(objs, leftmost))
    robj = normalize(argmax(objs, rightmost))
    bgc = mostcolor(I)
    go = canvas(bgc, THREE_BY_THREE)
    ls = paint(canvas(bgc, shape(lobj)), lobj)
    rs = paint(canvas(bgc, shape(robj)), robj)
    ff1 = compose(flip, rbind(bordering, ls))
    ff2 = compose(flip, rbind(bordering, rs))
    lc = size(merge(sfilter(colorfilter(objects(ls, T, F, F), bgc), ff1)))
    rc = size(merge(sfilter(colorfilter(objects(rs, T, F, F), bgc), ff2)))
    c1 = color(lobj)
    c2 = color(robj)
    sh = astuple(ONE, SIX)
    cc = canvas(bgc, sh)
    lgb = fill(cc, c1, connect(ORIGIN, tojvec(decrement(lc))))
    lg = merge(hsplit(lgb, TWO))
    rgb = fill(cc, c2, connect(ORIGIN, tojvec(decrement(rc))))
    rg = merge(hsplit(rgb, TWO))
    lobj2 = ofcolor(lg, c1)
    robj2 = shift(ofcolor(rg, c2), toivec(height(lobj2)))
    gox = fill(go, c1, lobj2)
    O = fill(gox, c2, robj2)
    return O


def verify_8cb8642d(I):
    mc = mostcolor(toobject(box(asindices(I)), I))
    wg = hconcat(I, canvas(mc, shape(I)))
    objs = objects(wg, F, T, T)
    f1 = compose(lbind(power, inbox), chain(halve, minimum, shape))
    bxf = compose(first, fork(rapply, compose(initset, f1), identity))
    ln1f = compose(rbind(shoot, UNITY), ulcorner)
    ln2f = compose(rbind(shoot, NEG_UNITY), lrcorner)
    ln3f = compose(rbind(shoot, DOWN_LEFT), urcorner)
    ln4f = compose(rbind(shoot, UP_RIGHT), llcorner)
    f2 = rbind(compose, first)
    f3 = rbind(compose, last)
    f4 = lbind(lbind, greater)
    f5 = lbind(rbind, greater)
    faf = compose(compose(f2, f4), chain(increment, first, center))
    fbf = compose(compose(f3, f4), chain(increment, last, center))
    fcf = compose(compose(f2, f5), chain(decrement, first, center))
    fdf = compose(compose(f3, f5), chain(decrement, last, center))
    ff1 = fork(sfilter, ln1f, fork(lbind(fork, both), faf, fbf))
    ff2 = fork(sfilter, ln2f, fork(lbind(fork, both), fcf, fdf))
    ff3 = fork(sfilter, ln3f, fork(lbind(fork, both), faf, fdf))
    ff4 = fork(sfilter, ln4f, fork(lbind(fork, both), fcf, fbf))
    fulf1 = fork(combine, ff1, ff2)
    fulf2 = fork(combine, ff3, ff4)
    fulf3 = fork(combine, fulf1, fulf2)
    f = fork(recolor, leastcolor, fork(combine, fulf3, compose(bxf, box)))
    go = fill(I, mc, merge(objs))
    fx = fork(recolor, mostcolor, box)
    O = paint(paint(go, mapply(f, objs)), mapply(fx, objs))
    return O


def verify_8dae5dfc(I):
    objs = objects(I, T, F, F)
    mc = color(argmax(objs, fork(multiply, height, width)))
    wg = hconcat(I, canvas(mc, shape(I)))
    objs2 = objects(wg, F, T, T)
    f1 = fork(paint, compose(lbind(canvas, NEG_ONE), shape), normalize)
    f2 = rbind(rbind(rbind(objects, F), F), T)
    f3 = rbind(order, compose(minimum, shape))
    f4 = rbind(order, chain(invert, minimum, shape))
    f5 = fork(pair, chain(lbind(apply, color), f3, compose(f2, f1)), chain(f4, f2, f1))
    fx = compose(lbind(mapply, fork(recolor, first, last)), f5)
    f = fork(shift, fx, ulcorner)
    res = mapply(f, objs2)
    O = paint(I, res)
    return O


def verify_8e2edd66(I):
    fgc = other(palette(I), ZERO)
    locsinv = ofcolor(I, ZERO)
    sh = shape(I)
    go = canvas(ZERO, multiply(sh, sh))
    f = compose(lbind(shift, locsinv), rbind(multiply, sh))
    res = mapply(f, locsinv)
    O = fill(go, fgc, res)
    return O


def verify_8ee62060(I):
    objs = objects(I, F, F, T)
    ofs = rbind(add, subtract(height(I), height(first(objs))))
    f1 = chain(toivec, ofs, chain(invert, double, uppermost))
    f = fork(shift, identity, f1)
    res = mapply(f, objs)
    wg = cover(I, merge(objs))
    O = paint(wg, res)
    return O


def verify_90347967(I):
    cp = center(ofcolor(I, FIVE))
    bgc = mostcolor(I)
    objx = sfilter(asobject(rot180(I)), compose(flip, matcher(first, bgc)))
    objx2 = shift(objx, invert(last(extract(objx, matcher(first, FIVE)))))
    objx3 = shift(objx2, cp)
    O = paint(canvas(bgc, shape(I)), objx3)
    return O


def verify_9110e3c5(I):
    p = remove(ZERO, palette(I))
    mc = argmax(p, lbind(colorcount, I))
    bo = initset(UNITY)
    t1 = astuple(TWO, ONE)
    t2 = astuple(ONE, TWO)
    o1 = insert(t1, insert(ZERO_BY_TWO, insert(DOWN, bo)))
    o2 = insert(DOWN, insert(t2, bo))
    o3 = insert(RIGHT, insert(ZERO_BY_TWO, insert(t1, bo)))
    o = branch(equality(mc, ONE), o1, branch(equality(mc, TWO), o2, o3))
    O = fill(canvas(ZERO, THREE_BY_THREE), EIGHT, o)
    return O


def verify_917bccba(I):
    bgc = mostcolor(I)
    p = palette(I)
    ff = compose(fork(equality, identity, box), lbind(ofcolor, I))
    ringc = extract(p, ff)
    ring = ofcolor(I, ringc)
    fc = other(remove(bgc, p), ringc)
    wg = replace(I, fc, bgc)
    urc = urcorner(ring)
    crs2 = combine(hfrontier(urc), vfrontier(urc))
    O = underfill(wg, fc, crs2)
    return O


def verify_92e50de0(I):
    fc = color(merge(frontiers(I)))
    wg = hconcat(I, canvas(fc, shape(I)))
    objs = objects(wg, F, T, T)
    obj = argmax(objs, numcolors)
    oh, ow = shape(obj)
    h = height(I)
    w = width(I)
    itv1 = interval(ZERO, h, double(increment(oh)))
    itv2 = interval(ZERO, w, double(increment(ow)))
    p1 = product(itv1, itv2)
    p2 = product(DOWN_LEFT, DOWN_LEFT)
    ff = compose(lbind(shift, obj), fork(multiply, first, last))
    res = mapply(ff, product(p1, p2))
    O = paint(I, res)
    return O


def verify_93b4f4b3(I):
    c1 = positive(size(sfilter(frontiers(I), hline)))
    mf1 = branch(c1, dmirror, identity)
    wg1 = mf1(I)
    h1 = lefthalf(wg1)
    h2 = righthalf(wg1)
    c2 = contained(mostcolor(h1), palette(h2))
    mf2 = branch(c2, vmirror, identity)
    wg2 = mf2(wg1)
    lh = lefthalf(wg2)
    rh = righthalf(wg2)
    lobjs = objects(lh, F, T, T)
    robjs = objects(rh, F, T, T)
    nti = compose(normalize, toindices)
    f = fork(shift, normalize, chain(ulcorner, lbind(extract, lobjs), compose(lbind(matcher, nti), nti)))
    res = mapply(f, robjs)
    O = mf1(mf2(paint(lh, res)))
    return O


def verify_94414823(I):
    objs = objects(I, F, T, T)
    bgc = mostcolor(I)
    f1 = fork(sfilter, identity, compose(lbind(matcher, first), mostcolor))
    hf = chain(rbind(other, bgc), palette, rbind(toobject, I))
    hf1 = compose(hf, fork(insert, ulcorner, compose(initset, lrcorner)))
    hf2 = compose(hf, fork(insert, urcorner, compose(initset, llcorner)))
    f2 = chain(first, center, f1)
    f3 = chain(last, center, f1)
    kk1 = chain(rbind(compose, first), lbind(lbind, greater), f2)
    kk2 = chain(rbind(compose, last), lbind(lbind, greater), f3)
    kk3 = chain(rbind(compose, first), lbind(rbind, greater), compose(decrement, f2))
    kk4 = chain(rbind(compose, last), lbind(rbind, greater), compose(decrement, f3))
    f4 = fork(lbind(fork, both), kk1, kk2)
    f5 = fork(lbind(fork, both), kk3, kk4)
    f6 = fork(lbind(fork, combine), compose(lbind(rbind, sfilter), f4), compose(lbind(rbind, sfilter), f5))
    f7 = rbind(rbind(chain, f1), delta)
    f8 = compose(first, fork(rapply, chain(initset, f7, f6), identity))
    f9 = fork(difference, compose(delta, f1), f8)
    f = fork(combine, fork(recolor, hf1, f8), fork(recolor, hf2, f9))
    res = mapply(f, objs)
    O = paint(I, res)
    return O


def verify_963f59bc(I):
    objs = fgpartition(I)
    srco = argmax(objs, size)
    remo = remove(srco, objs)
    vmo = sfilter(remo, lbind(vmatching, srco))
    hmo = sfilter(remo, lbind(hmatching, srco))
    ar1 = apply(last, toindices(srco))
    ar2 = apply(first, toindices(srco))
    t1 = chain(first, rbind(intersection, ar1), compose(lbind(apply, last), toindices))
    t2 = chain(first, rbind(intersection, ar2), compose(lbind(apply, first), toindices))
    t3 = compose(lbind(matcher, last), t1)
    t4 = compose(lbind(matcher, first), t2)
    t5 = fork(sfilter, toindices, t3)
    t6 = fork(sfilter, toindices, t4)
    o1 = toindices(hmirror(srco))
    o2 = toindices(vmirror(srco))
    p1 = compose(toivec, fork(subtract, compose(uppermost, t5), chain(uppermost, lbind(sfilter, o1), t3)))
    p2 = compose(tojvec, fork(subtract, compose(leftmost, t6), chain(leftmost, lbind(sfilter, o2), t4)))
    f1 = fork(recolor, color, compose(lbind(shift, hmirror(srco)), p1))
    f2 = fork(recolor, color, compose(lbind(shift, vmirror(srco)), p2))
    r1 = mapply(f1, vmo)
    r2 = mapply(f2, hmo)
    O = paint(I, combine(r1, r2))
    return O


def verify_96a8c0cd(I):
    linc = leastcolor(I)
    c1 = contained(ZERO, ulcorner(ofcolor(I, linc)))
    mf1 = branch(c1, identity, rot180)
    wg1 = mf1(I)
    c2 = equality(leftmost(ofcolor(wg1, linc)), ZERO)
    aa = astuple(rot90, rot270)
    bb = astuple(identity, identity)
    mf2amf2b = branch(c2, aa, bb)
    mf2a = first(mf2amf2b)
    mf2b = last(mf2amf2b)
    wg2 = mf2a(wg1)
    sp = center(ofcolor(wg2, linc))
    bgc = mostcolor(I)
    ln = initset(sp)
    f1 = chain(lbind(index, wg2), rbind(add, DOWN), first)
    f2 = compose(rbind(multiply, DOWN), matcher(f1, bgc))
    f3 = compose(rbind(multiply, RIGHT), matcher(f1, ONE))
    f4 = compose(rbind(multiply, LEFT), matcher(f1, THREE))
    f5 = fork(add, fork(add, f2, f3), f4)
    hf = fork(add, first, f5)
    f = fork(astuple, hf, fork(insert, hf, last))
    F = power(f, multiply(TEN, SIX))
    res = F(astuple(sp, ln))
    go = fill(wg2, linc, last(res))
    O = mf1(mf2b(go))
    return O


def verify_97239e3d(I):
    mc = mostcolor(toobject(box(asindices(I)), I))
    objc = argmax(remove(mc, palette(I)), lbind(colorcount, I))
    ofc = difference(asindices(I), ofcolor(I, objc))
    wg = fill(I, mc, ofc)
    wg2 = hconcat(wg, canvas(mc, shape(I)))
    objs = objects(wg2, T, F, T)
    remc = remove(mc, remove(objc, palette(I)))
    f1 = compose(backdrop, lbind(ofcolor, I))
    f2 = rbind(lbind(chain, compose(positive, size)), backdrop)
    f3 = chain(f2, lbind(rbind, intersection), f1)
    f4 = chain(outbox, lbind(mfilter, objs), f3)
    fx1 = chain(lbind(mapply, delta), lbind(sfilter, objs), f3)
    fx = fork(combine, f4, fx1)
    f = fork(recolor, identity, fx)
    res = mapply(f, remc)
    O = paint(I, res)
    return O


def verify_9772c176(I):
    fgp = merge(fgpartition(I))
    Ix = fill(canvas(mostcolor(I), add(TWO, shape(I))), EIGHT, shift(fgp, UNITY))
    x1 = astuple(THREE, ONE)
    x2 = astuple(EIGHT, UNITY)
    x3 = canvas(EIGHT, x1)
    x4 = canvas(mostcolor(I), x1)
    x5 = asobject(x3)
    x6 = asobject(x4)
    x7 = shift(x6, RIGHT)
    x8 = combine(x5, x7)
    x9 = initset(x2)
    x10 = lbind(shift, x9)
    x11 = rbind(occurrences, x8)
    x12 = lbind(mapply, x10)
    x13 = compose(x12, x11)
    x14 = fork(paint, identity, x13)
    x15 = compose(rot90, x14)
    x16 = double(EIGHT)
    x17 = power(x15, x16)
    x18 = x17(Ix)
    x19 = ofcolor(Ix, EIGHT)
    x20 = replace(x18, EIGHT, FOUR)
    Ox = fill(x20, EIGHT, x19)
    O = trim(paint(Ox, shift(fgp, UNITY)))
    return O


def verify_992798f6(I):
    x1 = ofcolor(I, ONE)
    x2 = ofcolor(I, TWO)
    x3 = center(x1)
    x10 = compose(lbind(contained, ZERO), lbind(subtract, ulcorner(x2)))
    x15 = invert(position(x1, x2))
    x16 = shift(argmin(apply(initset, sfilter(shoot(x3, position(x1, x2)), x10)), lbind(manhattan, x1)), x15)
    x21 = connect(center(x16), center(shift(x2, x15)))
    O = underfill(I, THREE, combine(connect(x3, center(x16)), x21))
    return O


def verify_99306f82(I):
    objs = objects(I, T, F, T)
    mxo = argmax(objs, size)
    remos = apply(initset, merge(remove(mxo, objs)))
    remoso = order(remos, compose(invert, lbind(manhattan, mxo)))
    cols = apply(color, remoso)
    bx = box(mxo)
    fff = compose(lbind(power, inbox), increment)
    ff = chain(first, rbind(rapply, bx), compose(initset, fff))
    bxes = apply(ff, interval(ZERO, size(cols), ONE))
    res = merge(papply(recolor, cols, bxes))
    go = paint(I, res)
    O = fill(go, last(cols), backdrop(last(bxes)))
    return O


def verify_9a4bb226(I):
    objs = objects(I, F, T, T)
    obj0 = argmax(objs, numcolors)
    go = canvas(mostcolor(I), shape(obj0))
    O = paint(go, normalize(obj0))
    return O


def verify_9b365c51(I):
    f = frontiers(I)
    c = positive(size(sfilter(f, vline)))
    mf = branch(c, identity, dmirror)
    wg = mf(I)
    mc = mostcolor(I)
    fifu = compose(flip, matcher(color, mc))
    remf = sfilter(frontiers(wg), fifu)
    c2 = equality(leftmost(merge(remf)), ONE)
    mf2 = branch(c2, identity, vmirror)
    go = mf2(wg)
    fx = frontiers(go)
    cols = apply(color, order(sfilter(fx, fifu), leftmost))
    oo = toindices(difference(merge(fgpartition(go)), merge(frontiers(go))))
    itv = interval(ZERO, multiply(THREE, TEN), ONE)
    f1 = fork(sfilter, identity, compose(lbind(matcher, last), leftmost))
    lmof = chain(f1, first, last)
    f2 = compose(minimum, lbind(sfilter, itv))
    hf1 = chain(leftmost, first, last)
    hf2 = compose(tojvec, invert)
    hf3 = chain(lbind(lbind, sfilter), first, last)
    hf4 = rbind(compose, lbind(matcher, last))
    hf5 = fork(compose, compose(hf4, hf3), compose(lbind(rbind, add), hf1))
    hf6 = rbind(lbind(fork, shift), hf2)
    hf7 = chain(lbind(compose, first), lbind(lbind, rapply), chain(initset, hf6, hf5))
    f3 = compose(lbind(compose, flip), fork(compose, compose(lbind(rbind, equality), lmof), hf7))
    f4 = fork(add, chain(leftmost, first, last), compose(f2, f3))
    f5 = chain(rbind(compose, last), lbind(lbind, greater), f4)
    f6 = fork(sfilter, compose(first, last), f5)
    f7 = fork(combine, first, fork(recolor, chain(first, last, last), f6))
    kk1 = fork(difference, compose(first, last), f6)
    itvf = rbind(lbind(interval, ZERO), ONE)
    kk21 = fork(pair, compose(last, last), compose(itvf, chain(size, last, last)))
    kk2 = chain(lbind(apply, first), rbind(sfilter, compose(flip, matcher(last, ZERO))), kk21)
    fun = fork(astuple, f7, fork(astuple, kk1, kk2))
    fullf = power(fun, size(cols))
    res = first(fullf(astuple(recolor(mc, merge(fx)), astuple(oo, cols))))
    O = mf(mf2(paint(go, res)))
    return O


def verify_9b4c17c4(I):
    o1 = ofcolor(I, ONE)
    g1 = subgrid(o1, I)
    o2 = ofcolor(I, EIGHT)
    g2 = vmirror(subgrid(o2, I))
    g1o = canvas(ONE, shape(g1))
    g2o = canvas(EIGHT, shape(g2))
    objs1b = objects(g1, T, F, F)
    objs1 = difference(objs1b, colorfilter(objs1b, ONE))
    objs2b = objects(g2, T, F, F)
    objs2 = difference(objs2b, colorfilter(objs2b, EIGHT))
    w1 = width(g1)
    w2 = width(g2)
    res1 = recolor(ONE, connect(tojvec(w1), add(shape(g1), UP)))
    res2 = recolor(EIGHT, connect(tojvec(w2), add(shape(g2), UP)))
    of = rbind(order, compose(invert, rightmost))
    tty = multiply(TEN, THREE)
    f1 = rbind(rbind(branch, RIGHT), ORIGIN)
    f2 = rbind(rbind(chain, rbind(shift, RIGHT)), toindices)
    f3 = lbind(lbind(chain, positive), size)
    f4 = chain(chain(f2, f3, lbind(rbind, intersection)), toindices, last)
    f5 = lbind(lbind(fork, shift), identity)
    f6 = chain(f5, lbind(compose, f1), f4)
    f7 = compose(rbind(power, tty), f6)
    f8 = compose(first, fork(rapply, compose(initset, f7), compose(first, first)))
    ff1 = fork(remove, compose(first, first), first)
    ff2 = fork(combine, last, f8)
    f = fork(astuple, ff1, ff2)
    res1f = power(f, size(objs1))
    res1x = last(res1f(astuple(of(objs1), res1)))
    res2f = power(f, size(objs2))
    res2x = last(res2f(astuple(of(objs2), res2)))
    g1o2 = paint(g1o, res1x)
    g2o2 = vmirror(paint(g2o, res2x))
    wg1 = paint(I, shift(asobject(g1o2), ulcorner(o1)))
    O = paint(wg1, shift(asobject(g2o2), ulcorner(o2)))
    return O


def verify_9bebae7a(I):
    objs = objects(I, F, T, T)
    obj = argmax(objs, size)
    remo = other(objs, obj)
    shp = normalize(toindices(remo))
    shp1 = combine(connect(DOWN, astuple(ONE, THREE)), connect(ZERO_BY_TWO, TWO_BY_TWO))
    shp2 = vmirror(shp1)
    shp3 = combine(connect(ORIGIN, ZERO_BY_TWO), connect(RIGHT, astuple(TWO, ONE)))
    wg = cover(I, remo)
    c = contained(shp, astuple(shp1, shp2))
    c2 = contained(shp, astuple(shp1, shp3))
    mf = branch(c, hmirror, vmirror)
    vf = branch(c, toivec, tojvec)
    df = branch(c, height, width)
    sf = branch(c2, identity, invert)
    O = paint(wg, shift(mf(obj), vf(sf(df(obj)))))
    return O


def verify_9c1e755f(I):
    objs = objects(I, F, T, T)
    bgc = mostcolor(I)
    farr = combine(astuple(identity, dmirror), astuple(vmirror, cmirror))
    f1 = chain(size, compose(dedupe, first), dmirror)
    f2 = compose(lbind(extract, farr), rbind(matcher, ONE))
    f3 = rbind(rbind(branch, identity), hmirror)
    f4 = lbind(contained, bgc)
    f5 = chain(mostcommon, first, dmirror)
    f6 = lbind(lbind(chain, f1), first)
    f7 = compose(rbind(compose, initset), lbind(rbind, rapply))
    f8 = rbind(subgrid, I)
    f9 = chain(f6, f7, f8)
    f10 = compose(f2, f9)
    f11 = rbind(lbind(chain, flip), first)
    f12 = compose(lbind(rbind, contained), rbind(astuple, bgc))
    fx = fork(rapply, compose(initset, f10), f8)
    f13 = chain(compose(f3, f4), compose(first, first), fx)
    f14 = compose(first, fork(rapply, compose(initset, f13), compose(first, fx)))
    f15 = fork(sfilter, compose(asobject, f14), chain(f11, f12, compose(f5, f14)))
    itvf = fork(lbind(interval, ZERO), chain(double, height, f14), compose(height, f15))
    resf = fork(mapply, compose(lbind(lbind, shift), f15), compose(lbind(apply, toivec), itvf))
    kkf2 = fork(paint, f14, resf)
    kkf = compose(first, fork(rapply, compose(initset, f13), kkf2))
    innerf = compose(first, fork(rapply, compose(initset, f10), kkf))
    f = fork(shift, compose(asobject, innerf), ulcorner)
    res = mapply(f, objs)
    O = paint(I, res)
    return O


def verify_9c56f360(I):
    a = insert(astuple(ZERO, ORIGIN), initset(astuple(THREE, RIGHT)))
    b = vmirror(a)
    f1 = compose(lbind(mapply, lbind(shift, b)), rbind(occurrences, a))
    f = fork(paint, identity, f1)
    fullf = power(f, multiply(TEN, THREE))
    O = fullf(I)
    return O


def verify_9ddd00f0(I):
    fc = color(merge(frontiers(I)))
    wgx = hconcat(I, canvas(fc, shape(I)))
    objs = objects(wgx, F, T, T)
    wg = compress(I)
    oh = valmax(objs, height)
    ow = valmax(objs, width)
    ohow = astuple(oh, ow)
    inds = asindices(canvas(NEG_ONE, ohow))
    prd = product(interval(ZERO, oh, ONE), interval(ZERO, ow, ONE))
    ofsf = rbind(multiply, increment(ohow))
    g1 = chain(rbind(toobject, I), lbind(shift, inds), ofsf)
    g2 = compose(rbind(sfilter, compose(flip, matcher(first, fc))), g1)
    f1 = fork(shift, g2, compose(invert, ofsf))
    reso = mapply(f1, prd)
    reso2 = mapply(compose(lbind(shift, reso), ofsf), prd)
    ff = fork(add, identity, rbind(multiply, increment(ohow)))
    reso3 = apply(ff, prd)
    O = fill(paint(I, reso2), fc, reso3)
    return O


def verify_9def23fe(I):
    objs = objects(I, T, F, T)
    bd = argmax(objs, size)
    noisei = toindices(merge(remove(bd, objs)))
    bdi = toindices(bd)
    ilocs = apply(first, bdi)
    jlocs = apply(last, bdi)
    lr = sfilter(noisei, compose(rbind(hmatching, bdi), initset))
    td = sfilter(noisei, compose(rbind(vmatching, bdi), initset))
    lm = leftmost(bdi)
    rm = rightmost(bdi)
    tm = uppermost(bdi)
    bm = lowermost(bdi)
    l = sfilter(lr, compose(lbind(greater, lm), last))
    r = sfilter(lr, compose(rbind(greater, rm), last))
    t = sfilter(td, compose(lbind(greater, tm), first))
    d = sfilter(td, compose(rbind(greater, bm), first))
    linc = color(bd)
    r1 = difference(ilocs, apply(first, l))
    r2 = difference(ilocs, apply(first, r))
    r3 = difference(jlocs, apply(last, t))
    r4 = difference(jlocs, apply(last, d))
    f1 = compose(rbind(shoot, LEFT), rbind(astuple, lm))
    f2 = compose(rbind(shoot, RIGHT), rbind(astuple, rm))
    f3 = compose(rbind(shoot, UP), lbind(astuple, tm))
    f4 = compose(rbind(shoot, DOWN), lbind(astuple, bm))
    res1 = mapply(f1, r1)
    res2 = mapply(f2, r2)
    res3 = mapply(f3, r3)
    res4 = mapply(f4, r4)
    O = fill(I, linc, combine(combine(res1, res2), combine(res3, res4)))
    return O


def verify_9f27f097(I):
    objs = objects(I, F, T, T)
    srco = argmax(objs, numcolors)
    remo = remove(srco, objs)
    f = lbind(shift, normalize(vmirror(srco)))
    res = mapply(f, apply(ulcorner, remo))
    O = paint(I, res)
    return O


def verify_a04b2602(I):
    bgc = color(argmax(objects(I, T, F, F), fork(multiply, height, width)))
    wg = hconcat(I, canvas(bgc, shape(I)))
    objs = objects(wg, T, F, T)
    sqo = sfilter(objs, chain(rbind(greater, TWO), minimum, shape))
    remo = difference(objs, sqo)
    noiseb = mapply(toindices, remo)
    xx = mapply(backdrop, sqo)
    noise = sfilter(noiseb, rbind(contained, xx))
    res = mapply(neighbors, noise)
    res2 = difference(res, noise)
    O = fill(I, ONE, res2)
    return O


def verify_a3f84088(I):
    bx = extract(partition(I), fork(equality, toindices, box))
    othc = color(bx)
    idxes = delta(bx)
    dbt = fork(equality, identity, compose(double, halve))
    m4e1b = fork(subtract, identity, compose(rbind(multiply, FOUR), rbind(divide, FOUR)))
    m4e1 = matcher(m4e1b, ONE)
    ffb = compose(rbind(manhattan, bx), initset)
    res1 = sfilter(idxes, compose(dbt, ffb))
    res2 = sfilter(idxes, compose(m4e1, ffb))
    go = fill(I, othc, res1)
    O = fill(go, TWO, res2)
    return O


def verify_a406ac07(I):
    bgc = mostcolor(trim(I))
    cols = remove(bgc, palette(I))
    farr = combine(astuple(identity, vmirror), astuple(hmirror, cmirror))
    exfb = compose(rbind(index, ORIGIN), rot180)
    exf = chain(compose(exfb, first), rbind(rapply, I), initset)
    amf = extract(farr, matcher(exf, bgc))
    wg = amf(I)
    objs = objects(wg, T, F, F)
    f1 = compose(rbind(argmin, leftmost), lbind(colorfilter, objs))
    f2 = compose(rbind(argmax, rightmost), lbind(colorfilter, objs))
    f3 = fork(astuple, compose(uppermost, f1), compose(leftmost, f2))
    f4 = fork(astuple, compose(lowermost, f1), compose(rightmost, f2))    
    fxx = compose(backdrop, fork(insert, f3, compose(initset, f4)))
    f = fork(recolor, identity, fxx)
    res = mapply(f, cols)
    O = amf(paint(wg, res))
    return O


def verify_a57f2f04(I):
    objs = objects(I, F, T, T)
    p1 = product(DOWN_LEFT, DOWN_LEFT)
    f1 = fork(multiply, first, last)
    f2 = lbind(interval, ZERO)
    f3 = chain(merge, fgpartition, rbind(subgrid, I))
    f4 = fork(shift, f3, ulcorner)
    f5 = fork(f2, height, compose(height, f4))
    f6 = fork(f2, width, compose(width, f4))
    f7 = compose(rbind(product, p1), fork(product, f5, f6))
    k1 = chain(rbind(compose, f1), lbind(lbind, shift), f4)
    f8 = fork(mapply, k1, f7)
    k2 = chain(rbind(compose, last), lbind(rbind, contained), backdrop)
    f = fork(sfilter, f8, k2)
    res = mapply(f, objs)
    O = paint(I, res)
    return O


def verify_a59b95c0(I):
    n = numcolors(I)
    hw = shape(I)
    go = canvas(NEG_ONE, multiply(hw, n))
    obj = asobject(I)
    itv = interval(ZERO, n, ONE)
    prd = product(itv, itv)
    f = compose(lbind(shift, obj), rbind(multiply, hw))
    res = mapply(f, prd)
    O = paint(go, res)
    return O


def verify_a8610ef7(I):
    inds = asindices(I)
    ls = difference(inds, ofcolor(I, ZERO))
    ls2 = difference(inds, ofcolor(hmirror(I), ZERO))
    wg = fill(I, FIVE, ls)
    O = fill(wg, TWO, intersection(ls, ls2))
    return O


def verify_a934301b(I):
    objs = objects(I, T, F, F)
    amo = argmax(objs, fork(multiply, height, width))
    bgc = color(amo)
    wg = hconcat(I, canvas(bgc, shape(I)))
    objs2 = objects(wg, F, F, T)
    ff1 = fork(colorcount, identity, mostcolor)
    ff = fork(greater, compose(decrement, size), ff1)
    res = mfilter(objs2, ff)
    O = fill(I, bgc, res)
    return O


def verify_aa300dc3(I):
    bgc = color(toobject(box(asindices(I)), I))
    obj = difference(asindices(I), ofcolor(I, bgc))
    md = maximum(shape(obj))
    darr = astuple(astuple(NEG_UNITY, UNITY), astuple(UP_RIGHT, DOWN_LEFT))
    wg = fill(I, NEG_ONE, obj)
    f1 = compose(lbind(connect, ORIGIN), rbind(multiply, UNITY))
    f2 = compose(lbind(occurrences, wg), lbind(recolor, NEG_ONE))
    f3 = fork(apply, compose(lbind(lbind, shift), f1), compose(f2, f1))
    f4 = fork(apply, chain(lbind(lbind, shift), vmirror, f1), chain(f2, vmirror, f1))
    f = fork(combine, f3, f4)
    itv = interval(ZERO, increment(md), ONE)
    ff = fork(multiply, identity, chain(positive, size, f))
    res = argmax(itv, ff)
    lines = f(res)
    vm = valmax(lines, size)
    res = mfilter(lines, matcher(size, vm))
    O = fill(I, EIGHT, res)
    return O


def verify_aa4ec2a5(I):
    objx = objects(I, T, F, F)
    bgc = mostcolor(I)
    pinks = sfilter(colorfilter(objx, bgc), compose(flip, rbind(bordering, I)))
    go = fill(I, SIX, merge(pinks))
    objs = objects(go, F, F, T)
    res = sfilter(objs, compose(lbind(contained, SIX), palette))
    res2 = sfilter(merge(res), compose(flip, matcher(first, SIX)))
    go = fill(go, EIGHT, res2)
    fx = compose(lbind(mapply, neighbors), toindices)
    res3 = mapply(fx, objs)
    res4 = intersection(res3, ofcolor(go, bgc))
    O = fill(go, TWO, res4)
    return O


def verify_aab50785(I):
    rws = sfilter(vsplit(I, height(I)), compose(lbind(contained, EIGHT), palette))
    f = compose(first, fork(subgrid, compose(delta, rbind(ofcolor, EIGHT)),identity))
    O = apply(f, rws)
    return O


def verify_ac0c5833(I):
    fgp = fgpartition(I)
    fc = color(argmax(fgp, fork(multiply, height, width)))
    bgc = mostcolor(I)
    objb = merge(remove(extract(fgp, matcher(color, fc)), fgp))
    rd = order(ofcolor(I, fc), compose(rbind(manhattan, objb), initset))
    rr = apply(last, sfilter(pair(interval(ZERO, size(rd), ONE), rd), compose(lbind(greater, THREE), first)))
    fobj = combine(recolor(fc, rr), objb)
    fobjn = normalize(fobj)
    a = sfilter(fobjn, matcher(first, fc))
    b = recolor(bgc, sfilter(fobjn, compose(flip, matcher(first, fc))))
    fobjncc = combine(a, b)
    f1 = compose(lbind(lbind, shift), chain(first, rbind(rapply, fobjn), initset))
    f2 = compose(lbind(occurrences, I), chain(first, rbind(rapply, fobjncc), initset))
    f = fork(mapply, f1, f2)
    farr = combine(repeat(identity, ONE), combine(astuple(dmirror, cmirror), astuple(hmirror, vmirror)))
    res = mapply(f, farr)
    O = paint(I, res)
    return O


def verify_ac3e2b04(I):
    c = positive(size(sfilter(frontiers(I), hline)))
    mf = branch(c, identity, dmirror)
    wg = mf(I)
    objs = objects(wg, T, F, T)
    rings = sfilter(objs, matcher(shape, THREE_BY_THREE))
    rem = mapply(toindices, difference(objs, rings))
    vf = mapply(vfrontier, apply(center, rings))
    bgc = mostcolor(I)
    wg2 = fill(wg, ONE, intersection(vf, ofcolor(wg, bgc)))
    wg3 = fill(wg2, ONE, difference(mapply(neighbors, intersection(vf, rem)), mapply(toindices, rings)))
    O = mf(wg3)
    return O


def verify_ac605cbb(I):
    blue = ofcolor(I, ONE)
    red = ofcolor(I, TWO)
    green = ofcolor(I, THREE)
    pink = ofcolor(I, SIX)
    blue1 = shift(blue, astuple(NEG_ONE, TWO))
    red1 = shift(red, tojvec(invert(FOUR)))
    green1 = shift(green, toivec(THREE))
    pink1 = shift(pink, toivec(invert(SIX)))
    res1 = combine(combine(recolor(ONE, blue1), recolor(TWO, red1)), combine(recolor(THREE, green1), recolor(SIX, pink1)))
    f1 = compose(delta, fork(insert, identity, compose(initset, rbind(add, tojvec(THREE)))))
    f2 = compose(delta, fork(insert, identity, compose(initset, rbind(add, tojvec(invert(FOUR))))))
    f3 = compose(delta, fork(insert, identity, compose(initset, rbind(add, toivec(THREE)))))
    f4 = compose(delta, fork(insert, identity, compose(initset, rbind(add, toivec(invert(SIX))))))
    greyblue = mapply(f1, blue)
    greyred = mapply(f2, red)
    greygreen = mapply(f3, green)
    greypink = mapply(f4, pink)
    frs = insert(greyblue, insert(greyred, insert(greygreen, initset(greypink))))
    grey = merge(frs)
    prd = sfilter(product(frs, frs), compose(flip, fork(equality, first, last)))
    yells = mapply(fork(intersection, first, last), prd)
    colss = combine(combine(blue, red), combine(green, pink))
    go = fill(I, FIVE, difference(grey, colss))
    ox = paint(go, res1)
    O = fill(ox, FOUR, mapply(rbind(shoot, DOWN_LEFT), yells))
    return O


def verify_ad7e01d0(I):
    shp = shape(I)
    h = height(I)
    w = width(I)
    go = canvas(ZERO, multiply(shp, shp))
    io = asobject(I)
    greys = ofcolor(I, FIVE)
    i1 = interval(ZERO, h, ONE)
    i2 = interval(ZERO, w, ONE)
    res = sfilter(product(i1, i2), rbind(contained, greys))
    f = compose(lbind(shift, io), rbind(multiply, shp))
    fres = mapply(f, res)
    O = paint(go, fres)
    return O


def verify_ae58858e(I):
    objs = objects(I, T, T, T)
    res = mfilter(objs, compose(rbind(greater, THREE), size))
    O = fill(I, SIX, res)
    return O


def verify_aee291af(I):
    mc = mostcolor(I)
    wgx = paint(canvas(mc, increment(increment(shape(I)))), shift(asobject(I), UNITY))
    objs = objects(wgx, F, F, T)
    res = mfilter(objs, compose(lbind(greater, multiply(FOUR, FOUR)), size))
    wg = fill(wgx, mc, res)
    wg2 = fill(wg, NEG_ONE, difference(asindices(wg), ofcolor(wg, mc)))
    itv = interval(TWO, FIVE, ONE)
    f1 = chain(lbind(insert, ORIGIN), initset, tojvec)
    f2 = compose(fork(combine, lbind(recolor, mc), compose(lbind(recolor, NEG_ONE), delta)), f1)
    f3 = compose(fork(mapply, compose(lbind(lbind, shift), toindices), lbind(occurrences, wg2)), f2)
    f4 = chain(fork(mapply, compose(lbind(lbind, shift), toindices), lbind(occurrences, wg2)), dmirror, f2) 
    f = fork(combine, f3, f4)
    rrf = mapply(f, itv)
    wg3 = fill(wg, mc, rrf)
    objsx = objects(wg3, F, F, T)
    p = palette(merge(objsx))
    insides = mapply(compose(backdrop, inbox), objsx)
    sf = chain(size, rbind(difference, insides), lbind(ofcolor, wgx))
    col = argmax(p, matcher(sf, ZERO))
    objs22 = colorfilter(objects(wgx, T, T, F), col)
    mercon = compose(lbind(greater, FOUR), fork(manhattan, first, last))
    fifu = chain(lbind(mfilter, objs22), lbind(compose, mercon), lbind(lbind, astuple))
    fobjs = apply(fifu, objs22)
    fifux = chain(size, lbind(sfilter, fobjs), compose(lbind(matcher, normalize), normalize))
    fifu2 = matcher(fifux, ONE)
    reso = extract(fobjs, fifu2)
    O = subgrid(outbox(reso), wgx)
    return O


def verify_af24b4cc(I):
    fc = color(merge(frontiers(I)))
    wgx = canvas(fc, shape(I))
    wg = hconcat(I, wgx)
    objs = objects(wg, F, F, T)
    res = mapply(fork(recolor, mostcolor, compose(initset, ulcorner)), objs)
    ot = asobject(compress(paint(wgx, res)))
    wgx2 = canvas(fc, increment(increment(shape(ot))))
    O = paint(wgx2, shift(ot, UNITY))
    return O


def verify_b0722778(I):
    fc = color(merge(frontiers(I)))
    wg = hconcat(I, canvas(fc, shape(I)))
    objs = objects(wg, F, F, T)
    ff = compose(lbind(sfilter, objs), lbind(rbind, hmatching))
    groups = apply(ff, objs)
    oh, ow = shape(first(objs))
    ohw = astuple(decrement(multiply(size(groups), increment(oh))), ow)
    go = canvas(fc, ohw)
    pfb = compose(partition, fork(paint, compose(lbind(canvas, NEG_ONE), shape), identity))
    pf = compose(lbind(apply, toindices), pfb)
    grof = compose(totuple, lbind(apply, normalize))
    f3 = chain(lbind(matcher, palette), leastcommon, lbind(apply, palette))
    f4 = chain(lbind(matcher, pf), leastcommon, lbind(apply, pf))
    f1 = fork(extract, identity, f3)
    f2 = fork(extract, identity, f4)
    mpf = compose(first, fork(difference, identity, fork(astuple, f1, f2)))
    g1 = chain(first, palette, f1)
    g2 = chain(last, palette, f1)
    g3 = compose(toindices, fork(sfilter, f1, compose(lbind(matcher, first), g1)))
    g4 = compose(toindices, fork(sfilter, f1, compose(lbind(matcher, first), g2)))
    g5 = compose(color, fork(sfilter, mpf, chain(rbind(compose, last), lbind(rbind, contained), g3)))
    g6 = compose(color, fork(sfilter, mpf, chain(rbind(compose, last), lbind(rbind, contained), g4)))
    g7 = compose(toindices, fork(sfilter, f2, compose(lbind(matcher, first), g5)))
    g8 = compose(toindices, fork(sfilter, f2, compose(lbind(matcher, first), g6)))
    ff1 = fork(recolor, g1, g7)
    ff2 = fork(recolor, g2, g8)
    f = fork(combine, ff1, ff2)
    itv = interval(ZERO, size(groups), ONE)
    ooo = pair(itv, order(groups, compose(uppermost, merge)))
    kk = fork(shift, chain(f, grof, last), chain(toivec, rbind(multiply, increment(oh)), first))
    res = mapply(kk, ooo)
    O = paint(go, res)
    return O


def verify_b7fb29bc(I):
    objs = partition(I)
    ff = fork(equality, compose(decrement, size), compose(size, box))
    res = sfilter(objs, ff)
    bxb = argmax(res, fork(multiply, height, width))
    bx = box(bxb)
    dlt = delta(bxb)
    bx2 = difference(toindices(bxb), bx)
    go = fill(I, FOUR, dlt)
    ffx = lbind(power, outbox)
    ff = chain(first, rbind(rapply, bx2), compose(initset, ffx))
    itv = interval(TWO, increment(maximum(shape(bx))), TWO)
    res = mapply(ff, itv)
    O = fill(go, TWO, difference(res, difference(asindices(I), dlt)))
    return O


def verify_ba9d41b8(I):
    objs = objects(I, T, F, T)
    modf = fork(equality, identity, compose(double, halve))
    f2 = chain(rbind(lbind(chain, modf), initset), lbind(lbind, manhattan), compose(initset, ulcorner))
    f1 = fork(sfilter, toindices, f2)
    f = fork(difference, f1, box)
    res = mapply(f, objs)
    O = cover(I, res)
    return O


def verify_bbb1b8b6(I):
    lh = lefthalf(I)
    rh = righthalf(I)
    lp = apply(toindices, partition(lh))
    rp = apply(toindices, partition(rh))
    bgc = first(intersection(palette(lh), palette(rh)))
    flg = equality(lp, rp)
    b = paint(lh, sfilter(asobject(rh), compose(flip, matcher(first, bgc))))
    O = branch(flg, b, lh)
    return O


def verify_bc4146bd(I):
    wg = hconcat(I, vmirror(I))
    wg2 = hconcat(wg, wg)
    O = hconcat(wg2, I)
    return O


def verify_bcb3040b(I):
    lc = leastcolor(I)
    ofc = ofcolor(I, lc)
    a = first(ofc)
    b = last(ofc)
    ln = difference(connect(a, b), ofc)
    ofbgc = ofcolor(I, ZERO)
    go = fill(I, THREE, ln)
    O = fill(go, lc, intersection(ln, ofbgc))
    return O


def verify_be03b35f(I):
    th = tophalf(I)
    bh = bottomhalf(I)
    a = lefthalf(th)
    b = righthalf(th)
    c = lefthalf(bh)
    d = righthalf(bh)
    abcd = combine(astuple(a, b), astuple(c, d))
    ijk = sfilter(abcd, chain(positive, decrement, numcolors))
    ii = first(ijk)
    ijk2 = combine(astuple((ii), rot90(ii)), astuple(rot180(ii), rot270(ii)))
    res = difference(ijk2, ijk)
    O = first(res)
    return O


def verify_bf32578f(I):
    fobjo = merge(fgpartition(I))
    fobj = toindices(fobjo)
    objc = color(fobjo)
    dlt = difference(merge(prapply(connect, fobj, fobj)), fobj)
    dlt2 = shift(vmirror(dlt), tojvec(width(dlt)))
    fdlt = combine(dlt, dlt2)
    O = fill(cover(I, fobjo), objc, fdlt)
    return O


def verify_c074846d(I):
    ofc = ofcolor(I, FIVE)
    sp = center(ofc)
    fp = merge(fgpartition(I))
    lni = toindices(fp)
    indicc = other(palette(fp), FIVE)
    lnox = merge(fgpartition(rot90(I)))
    lnoy = shift(lnox, invert(last(extract(lnox, matcher(first, FIVE)))))
    lno = shift(lnoy, sp)
    go = fill(I, THREE, lni)
    go2 = fill(go, indicc, lno)
    O = fill(go2, FIVE, ofc)
    return O


def verify_c1990cce(I):
    bgc = mostcolor(I)
    fgc = leastcolor(I)
    ofc = ofcolor(I, fgc)
    sp = center(ofc)
    w = width(I)
    gob = canvas(bgc, astuple(w, w))
    go = fill(gob, fgc, ofc)
    ln1 = shoot(sp, DOWN_LEFT)
    lns = combine(ln1, shoot(sp, UNITY))
    dbt = compose(fork(equality, identity, compose(double, halve)), compose(rbind(subtract, first(sp)), first))
    res = sfilter(ln1, dbt)
    res2 = mapply(rbind(shoot, UNITY), res)
    gox = fill(go, ONE, res2)
    O = fill(gox, fgc, lns)
    return O


def verify_c3202e5a(I):
    mf = merge(frontiers(I))
    wg = hconcat(I, canvas(NEG_ONE, shape(I)))
    wg2 = fill(wg, NEG_ONE, mf)
    objs = objects(wg2, F, F, T)
    o = argmin(objs, numcolors)
    O = subgrid(o, I)
    return O


def verify_c35c1b4c(I):
    fgc = mostcolor(I)
    O = fill(I, fgc, ofcolor(vmirror(I), fgc))
    return O


def verify_c48954c1(I):
    gi2 = hconcat(I, vmirror(I))
    gi3 = hconcat(gi2, I)
    gi4 = vconcat(gi3, hmirror(gi3))
    O = rot180(vconcat(gi4, gi3))
    return O


def verify_c7d4e6ad(I):
    objs = objects(I, F, T, T)
    srco = argmax(objs, numcolors)
    dsto = toindices(argmin(objs, numcolors))
    f1 = compose(lbind(sfilter, srco), lbind(matcher, first))
    f2 = lbind(fork, either)
    f3 = rbind(compose, initset)
    fif = chain(f3, fork(f2, lbind(rbind, hmatching), lbind(rbind, vmatching)), f1)
    f = fork(recolor, identity, compose(lbind(sfilter, dsto), fif))
    fres = mapply(f, palette(srco))
    O = paint(I, fres)
    return O


def verify_c8b7cc0f(I):
    p = partition(I)
    b = argmax(sfilter(p, fork(equality, toindices, box)), size)
    rem = remove(b, p)
    noisec = color(argmin(rem, size))
    bgc = color(argmax(rem, size))
    ncells = colorcount(toobject(delta(b), I), noisec)
    ls = canvas(noisec, astuple(ONE, ncells))
    rs = canvas(bgc, astuple(ONE, subtract(NINE, ncells)))
    go = hconcat(ls, rs)
    O = merge(hsplit(go, THREE))
    return O


def verify_c92b942c(I):
    go = hconcat(hconcat(I, I), I)
    goy = vconcat(vconcat(go, go), go)
    bgc = mostcolor(I)
    ofc = ofcolor(goy, bgc)
    res = difference(asindices(goy), ofc)
    r1 = shift(res, NEG_UNITY)
    r2 = shift(res, UNITY)
    gox = fill(goy, THREE, intersection(combine(r1, r2), ofc))
    O = fill(gox, ONE, intersection(mapply(hfrontier, res), ofc))
    return O


def verify_cb227835(I):
    c = portrait(merge(fgpartition(I)))
    mf = branch(c, identity, dmirror)
    wg = mf(I)
    fgp = merge(fgpartition(wg))
    c2 = ulcorner(fgp) in toindices(fgp)
    mf2 = branch(c2, identity, vmirror)
    wg2 = mf2(wg)
    fgp2 = merge(fgpartition(wg2))
    loc = ulcorner(fgp2)
    loc2 = lrcorner(fgp2)
    oh = height(fgp2)
    ow = width(fgp2)
    dd = subtract(oh, ow)
    ln1 = connect(loc, add(loc, toivec(dd)))
    ln2 = shoot(loc, UNITY)
    ln3 = connect(loc2, add(loc2, invert(toivec(dd))))
    ln4 = shoot(loc2, NEG_UNITY)
    lns = combine(combine(ln1, ln2), combine(ln3, ln4))
    bd = backdrop(fgp2)
    O = mf(mf2(underfill(wg2, THREE, intersection(lns, bd))))
    return O


def verify_ccd554ac(I):
    h = height(I)
    w = width(I)
    f1 = compose(merge, rbind(repeat, w))
    f2 = compose(merge, rbind(repeat, h))
    O = dmirror(apply(f2, dmirror(apply(f1, I))))
    return O


def verify_ce039d91(I):
    a = mapply(toindices, fgpartition(I))
    b = mapply(toindices, fgpartition(vmirror(I)))
    O = fill(I, ONE, intersection(a, b))
    return O


def verify_ce8d95cc(I):
    inds = asindices(I)
    ilocs = apply(first, inds)
    jlocs = apply(last, inds)
    robjsb = apply(compose(lbind(sfilter, inds), lbind(matcher, first)), ilocs)
    robjsb2 = apply(compose(lbind(sfilter, inds), lbind(matcher, last)), jlocs)
    robjs = apply(rbind(toobject, I), robjsb)
    robjs2 = apply(rbind(toobject, I), robjsb2)
    robjr = intersection(robjs, apply(rbind(shift, UP), robjs))
    robjr2 = intersection(robjs2, apply(rbind(shift, LEFT), robjs2))
    iforb = apply(lowermost, robjr)
    jforb = apply(rightmost, robjr2)
    f1 = chain(flip, rbind(contained, iforb), first)
    f2 = chain(flip, rbind(contained, jforb), first)
    go = apply(last, sfilter(pair(interval(ZERO, height(I), ONE), I), f1))
    O = dmirror(apply(last, sfilter(pair(interval(ZERO, width(I), ONE), dmirror(go)), f2)))
    return O


def verify_cfb2ce5a(I):
    bgc = mostcolor(toobject(box(asindices(I)), I))
    farr = combine(astuple(identity, vmirror), astuple(hmirror, cmirror))
    f2 = chain(rbind(colorcount, bgc), lefthalf, tophalf)
    f1 = chain(compose(f2, first), rbind(rapply, I), initset)
    mf = argmin(farr, f1)
    wg = mf(I)
    c1c2 = tophalf(wg)
    c3c4 = bottomhalf(wg)
    c1 = lefthalf(c1c2)
    c2 = righthalf(c1c2)
    c3 = lefthalf(c3c4)
    c4 = righthalf(c3c4)
    colf = fork(recolor, color, chain(lbind(ofcolor, c1), color, rbind(toobject, c1)))
    f3 = rbind(lbind(chain, colf), lbind(matcher, first))
    fun = fork(mapply, compose(f3, lbind(lbind, sfilter)), compose(lbind(remove, bgc), palette))
    res1 = fun(asobject(rot270(c2)))
    res2 = fun(asobject(rot180(c4)))
    res3 = fun(asobject(rot90(c3)))
    wg1 = rot90(paint(rot270(wg), res1))
    wg2 = rot180(paint(rot180(wg1), res2))
    wg3 = rot270(paint(rot90(wg2), res3))
    O = mf(wg3)
    return O


def verify_d19f7514(I):
    th = tophalf(I)
    bh = bottomhalf(I)
    bgc = first(intersection(palette(th), palette(bh)))
    c = canvas(FOUR, shape(th))
    l1 = ofcolor(th, bgc)
    l2 = ofcolor(bh, bgc)
    O = fill(c, bgc, intersection(l1, l2))
    return O


def verify_d304284e(I):
    obj = merge(fgpartition(I))
    w = width(I)
    ow = width(obj)
    h = height(I)
    oh = height(obj)
    res1 = mapply(lbind(shift, obj), apply(tojvec, interval(ZERO, w, increment(ow))))
    go = paint(I, res1)
    itv2 = interval(double(increment(ow)), w, multiply(THREE, increment(ow)))
    itv3 = interval(ZERO, h, increment(oh))
    f = chain(lbind(mapply, lbind(shift, obj)), rbind(apply, itv3), lbind(rbind, astuple))
    res2 = mapply(f, itv2)
    O = fill(go, SIX, res2)
    return O


def verify_d37a1ef5(I):
    bgc = mostcolor(toobject(box(asindices(I)), I))
    wg = hconcat(I, canvas(bgc, shape(I)))
    fgp = fgpartition(wg)
    fc = color(argmax(fgp, fork(multiply, height, width)))
    ins = sfilter(merge(fgp), compose(flip, matcher(first, fc)))
    dlt = backdrop(ins)
    tof = difference(backdrop(merge(fgp)), dlt)
    O = fill(I, fc, tof)
    return O


def verify_d47aa2ff(I):
    lh = lefthalf(I)
    rh = righthalf(I)
    mc = mostcolor(hconcat(lh, rh))
    l = sfilter(asobject(lh), compose(flip, matcher(first, mc)))
    r = sfilter(asobject(rh), compose(flip, matcher(first, mc)))
    go = paint(lh, r)
    go2 = fill(go, ONE, difference(r, l))
    O = fill(go2, TWO, difference(l, r))
    return O


def verify_d492a647(I):
    indic = leastcolor(I)
    sp = center(ofcolor(I, indic))
    loci = first(sp)
    locj = last(sp)
    bgc = color(toobject(neighbors(sp), I))
    ofc = ofcolor(I, bgc)
    m2 = fork(equality, identity, compose(double, halve))
    f1 = chain(m2, rbind(subtract, loci), first)
    f2 = chain(m2, rbind(subtract, locj), last)
    f = fork(both, f1, f2)
    res = sfilter(ofc, f)
    O = fill(I, indic, res)
    return O


def verify_d4b1c2b1(I):
    nc = numcolors(I)
    O = upscale(I, nc)
    return O


def verify_d5c634a2(I):
    objs = objects(I, T, F, T)
    blues = sfilter(objs, fork(contained, ulcorner, toindices))
    nbs = size(blues)
    ngs = subtract(size(objs), nbs)
    bgc = mostcolor(I)
    locs = combine(astuple(ORIGIN, TWO_BY_ZERO), astuple(ZERO_BY_TWO, TWO_BY_TWO))
    itv = interval(ZERO, FIVE, ONE)
    f1 = compose(lbind(apply, last), lbind(sfilter, pair(itv, locs)))
    getfg = chain(f1, rbind(compose, first), lbind(lbind, greater))
    blocs = getfg(nbs)
    glocs = getfg(ngs)
    wg = canvas(bgc, THREE_BY_THREE)
    ls = fill(wg, THREE, glocs)
    rs = fill(wg, ONE, blocs)
    O = hconcat(ls, rs)
    return O


def verify_d94c3b52(I):
    lc = leastcolor(I)
    obj = ofcolor(I, lc)
    bgc = color(merge(frontiers(I)))
    objs = sfilter(objects(I, T, T, F), compose(flip, matcher(color, bgc)))
    no = normalize(toindices(obj))
    objs2 = sfilter(objs, matcher(compose(normalize, toindices), no))
    res = sfilter(product(objs2, objs2), fork(either, fork(hmatching, first, last), fork(vmatching, first, last)))
    resx = mapply(compose(backdrop, merge), res)
    objs3 = sfilter(difference(objs, objs2), matcher(chain(size, rbind(difference, resx), toindices), ZERO))
    O = fill(fill(I, lc, merge(objs2)), SEVEN, merge(objs3))
    return O


def verify_da2b0fe3(I):
    bgc = mostcolor(toobject(box(asindices(I)), I))
    wg = hconcat(I, canvas(bgc, shape(I)))
    fgp = merge(fgpartition(I))
    wg = subgrid(fgp, I)
    r = merge(colorfilter(frontiers(wg), bgc))
    ln = shift(r, ulcorner(fgp))
    ff = branch(hline(ln), hfrontier, vfrontier)
    ln2 = ff(center(ln))
    O = fill(I, THREE, ln2)
    return O


def verify_dc2aa30b(I):
    fc = color(merge(frontiers(I)))
    wg = hconcat(vmirror(I), canvas(fc, shape(I)))
    objs = objects(wg, F, T, T)
    hh = multiply(TEN, TEN)
    scf = fork(add, compose(rbind(multiply, hh), first), last)
    ulcs = order(apply(ulcorner, objs), scf)
    objso = apply(normalize, order(objs, compose(invert, rbind(colorcount, ONE))))
    res = mapply(fork(shift, first, last), pair(objso, ulcs))
    O = vmirror(paint(I, res))
    return O


def verify_e0fb7511(I):
    res = mfilter(objects(I, F, F, T), chain(positive, decrement, size))
    O = fill(I, EIGHT, res)
    return O


def verify_e133d23d(I):
    lh = lefthalf(I)
    rh = righthalf(I)
    bgc = first(intersection(palette(lh), palette(rh)))
    wg = canvas(TWO, shape(lh))
    res = intersection(ofcolor(lh, bgc), ofcolor(rh, bgc))
    O = fill(wg, bgc, res)
    return O


def verify_e21a174a(I):
    objsb = objects(I, T, T, T)
    mo = merge(objsb)
    go = cover(I, mo)
    objsf = order(objsb, compose(invert, uppermost))
    jlocs = apply(leftmost, objsf)
    objsn = apply(normalize, objsf)
    itv = pair(objsn, jlocs)
    f4 = fork(astuple, compose(last, last), chain(last, first, compose(first, last)))
    f3 = fork(shift, chain(first, first, compose(first, last)), f4)
    f1 = fork(paint, first, f3)
    f5 = fork(remove, chain(first, first, last), compose(first, last))
    f6 = chain(height, first, chain(first, first, last))
    f2 = fork(astuple, f5, fork(add, compose(last, last), f6))
    f = fork(astuple, f1, f2)
    ff = power(f, size(objsb))
    O = first(ff(astuple(go, astuple(itv, uppermost(mo)))))
    return O


def verify_e345f17b(I):
    lh = lefthalf(I)
    rh = righthalf(I)
    bgc = first(intersection(palette(lh), palette(rh)))
    wg = canvas(bgc, shape(lh))
    O = fill(wg, FOUR, intersection(ofcolor(lh, bgc), ofcolor(rh, bgc)))
    return O


def verify_e4075551(I):
    objs = fgpartition(I)
    fgp = merge(objs)
    bx = box(fgp)
    cpo = difference(toindices(fgp), bx)
    cp = center(cpo)
    gresb = combine(hfrontier(cp), vfrontier(cp))
    gres = intersection(gresb, delta(bx))
    go = fill(I, FIVE, remove(cp, gres))
    topl = connect(ulcorner(bx), urcorner(bx))
    botl = connect(llcorner(bx), lrcorner(bx))
    lefl = connect(add(ulcorner(bx), DOWN), add(llcorner(bx), UP))
    rigl = connect(add(urcorner(bx), DOWN), add(lrcorner(bx), UP))
    tc = color(argmin(objs, uppermost))
    bc = color(argmax(objs, lowermost))
    lc = color(argmin(objs, leftmost))
    rc = color(argmax(objs, rightmost))
    go1 = fill(go, tc, topl)
    go2 = fill(go1, bc, botl)
    go3 = fill(go2, lc, lefl)
    O = fill(go3, rc, rigl)
    return O


def verify_e41c6fd3(I):
    objs = objects(I, T, T, T)
    iloc = uppermost(extract(objs, matcher(color, EIGHT)))
    f1 = chain(toivec, lbind(subtract, iloc), uppermost)
    f = fork(shift, identity, f1)
    wg = cover(I, merge(objs))
    O = paint(wg, mapply(f, objs))
    return O


def verify_e57337a4(I):
    hd = divide(height(I), FIVE)
    wd = divide(width(I), FIVE)
    gg = apply(rbind(hsplit, wd), vsplit(I, hd))
    O = apply(lbind(apply, leastcolor), gg)
    return O


def verify_e619ca6e(I):
    h = height(I)
    itvf = lbind(lbind(interval, ZERO), h)
    fufu = lbind(lbind(fork, astuple), last)
    k1 = lbind(lbind, shift)
    k2 = rbind(compose, first)
    k3 = rbind(rbind(chain, first), invert)
    f1f = fork(compose, k1, chain(fufu, k2, compose(lbind(rbind, multiply), width)))
    f2f = fork(compose, k1, chain(fufu, k3, compose(lbind(rbind, multiply), width)))
    hf = lbind(fork, combine)
    hf2 = fork(hf, f1f, f2f)
    hf3 = compose(itvf, height)
    hf4 = rbind(lbind(interval, ZERO), ONE)
    fb = fork(pair, chain(hf4, size, hf3), hf3)
    f = fork(mapply, hf2, fb)
    fres = mapply(f, objects(I, T, F, T))
    O = paint(I, fres)
    return O


def verify_e633a9e5(I):
    shp = add(shape(I), TWO)
    go = canvas(NEG_ONE, shp)
    obj = asobject(I)
    go1 = paint(go, mapply(lbind(shift, obj), ineighbors(UNITY)))
    go2 = paint(go1, mapply(lbind(shift, obj), dneighbors(UNITY)))
    O = paint(go2, shift(obj, UNITY))
    return O


def verify_e74e1818(I):
    objsb = objects(I, T, T, T)
    f = fork(mfilter, compose(lbind(colorfilter, objsb), color), lbind(rbind, hmatching))
    objs = apply(f, objsb)
    mo = merge(objsb)
    wg = cover(I, mo)
    res = mapply(hmirror, objs)
    O = paint(wg, res)
    return O


def verify_e7639916(I):
    fgp = fgpartition(I)
    f = fork(difference, box, toindices)
    res = mapply(f, fgp)
    O = fill(I, ONE, res)
    return O


def verify_e7a25a18(I):
    fgp = fgpartition(I)
    ring = argmax(sfilter(fgp, fork(equality, box, toindices)), size)
    rem = remove(ring, fgp)
    o1 = order(rem, leftmost)
    o2 = order(rem, uppermost)
    ll = insert(first(o1), initset(first(remove(first(o1), o1))))
    rr = insert(last(o1), initset(last(remove(last(o1), o1))))
    tt = insert(first(o2), initset(first(remove(first(o2), o2))))
    dd = insert(last(o2), initset(last(remove(last(o2), o2))))
    c1 = color(first(intersection(tt, ll)))
    c2 = color(first(intersection(tt, rr)))
    c3 = color(first(intersection(dd, ll)))
    c4 = color(first(intersection(dd, rr)))
    dim = halve(shape(ring))
    go1 = canvas(c1, dim)
    go2 = canvas(c2, dim)
    go3 = canvas(c3, dim)
    go4 = canvas(c4, dim)
    go = vconcat(hconcat(go1, go2), hconcat(go3, go4))
    O = paint(go, normalize(ring))
    return O


def verify_e7dd8335(I):
    objs = objects(I, F, T, T)
    f2 = chain(rbind(compose, first), lbind(lbind, greater), compose(first, center))
    f = fork(sfilter, toindices, f2)
    res = mapply(f, objs)
    wg = fill(I, TWO, merge(objs))
    O = fill(wg, ONE, res)
    return O


def verify_e99362f0(I):
    th = tophalf(I)
    bh = bottomhalf(I)
    g1 = lefthalf(th)
    g2 = righthalf(th)
    g3 = lefthalf(bh)
    g4 = righthalf(bh)
    bgc = first(intersection(palette(g1), palette(g2)))
    go = canvas(bgc, shape(g1))
    o1 = sfilter(asobject(g1), compose(flip, matcher(first, bgc)))
    o2 = sfilter(asobject(g2), compose(flip, matcher(first, bgc)))
    o3 = sfilter(asobject(g3), compose(flip, matcher(first, bgc)))
    o4 = sfilter(asobject(g4), compose(flip, matcher(first, bgc)))
    O = paint(paint(paint(paint(go, o3), o2), o1), o4)
    return O


def verify_e9ac8c9e(I):
    bgc = mostcolor(toobject(box(asindices(I)), I))
    wgx = hconcat(I, canvas(bgc, shape(I)))
    objs = objects(wgx, F, T, T)
    fx = lbind(matcher, last)
    c1f = compose(first, fork(extract, identity, compose(fx, ulcorner)))
    c2f = compose(first, fork(extract, identity, compose(fx, urcorner)))
    c3f = compose(first, fork(extract, identity, compose(fx, llcorner)))
    c4f = compose(first, fork(extract, identity, compose(fx, lrcorner)))
    f1 = compose(backdrop, inbox)
    f2 = lbind(lbind, greater)
    f3 = lbind(rbind, greater)
    k1 = fork(sfilter, f1, chain(rbind(compose, first), f2, compose(first, center)))
    k2 = fork(sfilter, f1, chain(rbind(compose, first), f3, chain(decrement, first, center)))
    k3 = fork(sfilter, f1, chain(rbind(compose, last), f2, compose(last, center)))
    k4 = fork(sfilter, f1, chain(rbind(compose, last), f3, chain(decrement, last, center)))
    hf1 = fork(intersection, k1, k3)
    hf2 = fork(intersection, k1, k4)
    hf3 = fork(intersection, k2, k3)
    hf4 = fork(intersection, k2, k4)
    ff1 = fork(recolor, c1f, hf1)
    ff2 = fork(recolor, c2f, hf2)
    ff3 = fork(recolor, c3f, hf3)
    ff4 = fork(recolor, c4f, hf4)
    f = fork(combine, fork(combine, ff1, ff2), fork(combine, ff3, ff4))
    wg = cover(I, merge(objs))
    res = mapply(f, objs)
    O = paint(wg, res)
    return O


def verify_e9c9d9a1(I):
    ii = asindices(I)
    bgc = color(toobject(corners(ii), I))
    objx = colorfilter(objects(I, T, F, F), bgc)
    ro = extract(objx, matcher(ulcorner, ulcorner(ii)))
    bo = extract(objx, matcher(llcorner, llcorner(ii)))
    yo = extract(objx, matcher(urcorner, urcorner(ii)))
    lbo = extract(objx, matcher(lrcorner, lrcorner(ii)))
    go = fill(I, TWO, ro)
    go2 = fill(go, ONE, bo)
    go3 = fill(go2, FOUR, yo)
    go4 = fill(go3, EIGHT, lbo)
    mobjs = mfilter(objx, compose(flip, rbind(bordering, I)))
    O = fill(go4, SEVEN, mobjs)
    return O


def verify_ea9794b1(I):
    th = tophalf(I)
    bh = bottomhalf(I)
    g1 = lefthalf(th)
    g2 = righthalf(th)
    g3 = lefthalf(bh)
    g4 = righthalf(bh)
    bgc = first(intersection(palette(g1), palette(g2)))
    go = canvas(bgc, shape(g1))
    o1 = sfilter(asobject(g1), compose(flip, matcher(first, bgc)))
    o2 = sfilter(asobject(g2), compose(flip, matcher(first, bgc)))
    o3 = sfilter(asobject(g3), compose(flip, matcher(first, bgc)))
    o4 = sfilter(asobject(g4), compose(flip, matcher(first, bgc)))
    O = paint(paint(paint(paint(go, o1), o4), o3), o2)
    return O


def verify_ed98d772(I):
    O = vconcat(hconcat(I, rot270(I)), hconcat(rot180(I), rot90(I)))
    return O


def verify_f0afb749(I):
    wg = upscale(I, TWO)
    objs = objects(wg, T, F, T)
    f1 = chain(rbind(shoot, UNITY), increment, lrcorner)
    f2 = chain(rbind(shoot, NEG_UNITY), decrement, ulcorner)
    f = fork(combine, f1, f2)
    res = mapply(f, objs)
    O = fill(wg, ONE, res)
    return O


def verify_f3cdc58f(I):
    wg = canvas(mostcolor(I), shape(I))
    fx2 = fork(astuple, compose(decrement, lbind(colorcount, I)), identity)
    fx = fork(connect, tojvec, fx2)
    f = fork(recolor, identity, fx)
    res = mapply(f, interval(ONE, FIVE, ONE))
    O = hmirror(paint(wg, shift(res, LEFT)))
    return O


def verify_f3e62deb(I):
    carr = combine(astuple(THREE, FOUR), astuple(SIX, EIGHT))
    indicc = extract(carr, rbind(contained, palette(I)))
    obj = merge(fgpartition(I))
    h = height(I)
    w = width(I)
    wg = cover(I, obj)
    ofs1 = toivec(invert(uppermost(obj)))
    ofs2 = tojvec(invert(leftmost(obj)))
    ofs3 = tojvec(subtract(decrement(w), rightmost(obj)))
    ofs4 = toivec(subtract(decrement(h), lowermost(obj)))
    f1 = multiply(equality(indicc, SIX), ofs1)
    f2 = multiply(equality(indicc, THREE), ofs2)
    f3 = multiply(equality(indicc, EIGHT), ofs3)
    f4 = multiply(equality(indicc, FOUR), ofs4)
    ofsa = add(f1, f2)
    ofsb = add(f3, f4)
    ofs = add(ofsa, ofsb)
    O = paint(wg, shift(obj, ofs))
    return O


def verify_f45f5ca7(I):
    wg = cover(I, merge(fgpartition(I)))
    wg1 = fill(wg, EIGHT, shift(ofcolor(I, EIGHT), RIGHT))
    wg2 = fill(wg1, TWO, shift(ofcolor(I, TWO), ZERO_BY_TWO))
    wg3 = fill(wg2, FOUR, shift(ofcolor(I, FOUR), tojvec(THREE)))
    O = fill(wg3, THREE, shift(ofcolor(I, THREE), tojvec(FOUR)))
    return O


def verify_f5c89df1(I):
    fgp = merge(fgpartition(I))
    fif = compose(rbind(contained, astuple(TWO, THREE)), first)
    obj = sfilter(fgp, compose(flip, fif))
    wg = cover(I, fgp)
    objn = shift(obj, invert(center(ofcolor(I, THREE))))
    res = mapply(lbind(shift, objn), ofcolor(I, TWO))
    O = paint(wg, res)
    return O


def verify_fc754716(I):
    wg = canvas(mostcolor(I), shape(I))
    O = fill(wg, leastcolor(I), box(asindices(I)))
    return O


def verify_fe9372f3(I):
    crs = merge(fgpartition(I))
    loc = center(crs)
    lblns = hfrontier(loc) | vfrontier(loc)
    dblns = mapply(lbind(shoot, loc), ineighbors(ORIGIN))
    go = fill(I, ONE, dblns)
    go2 = fill(go, EIGHT, lblns)
    ffb = compose(rbind(manhattan, crs), initset)
    ffx = fork(equality, identity, compose(rbind(multiply, THREE), rbind(divide, THREE)))
    ff = compose(ffx, ffb)
    res = sfilter(lblns, ff)
    O = paint(fill(go2, FOUR, res), crs)
    return O


def verify_d2acf2cb(I):
    bx = box(asindices(I))
    fif = matcher(chain(size, rbind(difference, bx), lbind(ofcolor, I)), ZERO)
    oc = extract(palette(I), fif)
    ofc = ofcolor(I, oc)
    cs = combine(astuple(oc, ZERO), astuple(SEVEN, EIGHT))
    otherc = first(difference(palette(I), cs))
    ofbgc = ofcolor(I, ZERO)
    offgc = ofcolor(I, otherc)
    h = decrement(height(I))
    w = decrement(width(I))
    ofc1 = sfilter(ofc, compose(fork(both, positive, lbind(greater, h)), first))
    ofc2 = sfilter(ofc, compose(fork(both, positive, lbind(greater, w)), last))
    hlns = mapply(hfrontier, apply(compose(toivec, first), ofc1))
    vlns = mapply(vfrontier, apply(compose(tojvec, last), ofc2))
    lns = combine(hlns, vlns)
    wg1 = fill(I, ZERO, ofcolor(I, EIGHT))
    wg2 = fill(wg1, otherc, ofcolor(I, SEVEN))
    wg3 = fill(wg2, EIGHT, intersection(lns, ofbgc))
    O = fill(wg3, SEVEN, intersection(lns, offgc))
    return O


def verify_60a26a3e(I):
    objs = objects(I, T, T, T)
    pts = apply(center, objs)
    res = prapply(connect, pts, pts)
    res = mfilter(res, fork(either, hline, vline))
    bgc = mostcolor(I)
    res = intersection(difference(res, pts), ofcolor(I, bgc))
    O = fill(I, ONE, res)
    return O


def verify_2072aba6(I):
    go = upscale(I, TWO)
    locs = ofcolor(I, FIVE)
    locs2 = apply(double, locs)
    blues = combine(locs2, shift(locs2, UNITY))
    reds = combine(shift(locs2, DOWN), shift(locs2, RIGHT))
    gox = fill(go, ONE, blues)
    O = fill(gox, TWO, reds)
    return O


def verify_ed74f2f2(I):
    objs = objects(I, F, T, T)
    o1 = combine(connect(ORIGIN, ZERO_BY_TWO), connect(RIGHT, astuple(TWO, ONE)))
    o2 = combine(connect(ORIGIN, TWO_BY_TWO), connect(RIGHT, astuple(TWO, ONE)))
    o3 = vmirror(o2)
    mpr = combine(repeat(astuple(THREE, o3), ONE), astuple(astuple(ONE, o1), astuple(TWO, o2)))
    rr = rbind(contained, apply(last, mpr))
    o = extract(objs, chain(rr, toindices, normalize))
    col = first(extract(mpr, matcher(last, toindices(normalize(o)))))
    othero = merge(remove(o, objs))
    bgc = mostcolor(I)
    go = canvas(bgc, shape(othero))
    O = fill(go, col, normalize(othero))
    return O


def verify_e69241bd(I):
    onecp = sfilter(palette(I), matcher(lbind(colorcount, I), ONE))
    objs = colorfilter(objects(I, T, F, F), ZERO)
    f = chain(lbind(mfilter, objs), lbind(lbind, adjacent), lbind(ofcolor, I))
    f2 = fork(recolor, identity, f)
    res = mapply(f2, onecp)
    O = paint(I, res)
    return O


def verify_e5c44e8f(I):
    loc = center(ofcolor(I, THREE))
    ofcx = difference(remove(loc, asindices(I)), ofcolor(I, mostcolor(I)))
    mpr1 = combine(astuple(UP, RIGHT), astuple(DOWN, LEFT))
    mpr2 = combine(astuple(RIGHT, DOWN), astuple(LEFT, UP))
    mpr = chain(last, lbind(extract, pair(mpr1, mpr2)), lbind(matcher, first))
    f1 = lbind(intersection, ofcx)
    f2 = chain(rbind(compose, initset), lbind(rbind, manhattan), initset)
    f3 = fork(connect, first, fork(argmin, compose(f1, last), compose(f2, first)))
    f4 = rbind(contained, astuple(UP, DOWN))
    f5 = rbind(rbind(branch, last), first)
    f6 = rbind(rbind(branch, rbind(add, TWO)), identity)
    flgf = compose(f4, chain(first, first, first))
    llf = compose(first, fork(rapply, chain(initset, f5, flgf), compose(last, first)))
    epfb = fork(multiply, llf, chain(first, first, first))
    hfx = chain(last, first, first)
    epf = fork(add, hfx, epfb)
    lnf = fork(connect, hfx, epf)
    flg2f = compose(chain(positive, size, rbind(intersection, ofcx)), lnf)
    hfxx = rbind(rbind(branch, epf), hfx)
    ptf = compose(first, fork(rapply, chain(initset, hfxx, flg2f), identity))
    drcf = rbind(rbind(branch, mpr), identity)
    drcfx = compose(first, fork(rapply, chain(initset, drcf, flg2f), chain(first, first, first)))
    hf1 = fork(both, flgf, compose(flip, flg2f))
    l1f = compose(first, fork(rapply, chain(initset, f6, hf1), chain(first, last, first)))
    l2f = compose(first, fork(rapply, chain(initset, f6, hf1), chain(last, last, first)))
    innerf = fork(astuple, chain(last, first, first), lnf)
    lnxbf = rbind(rbind(branch, last), f3)
    lnxf = compose(first, fork(rapply, chain(initset, lnxbf, flg2f), innerf))
    fulf1 = fork(astuple, fork(astuple, drcfx, ptf), fork(astuple, l1f, l2f))
    fulf2 = fork(combine, last, lnxf)
    f = fork(astuple, fulf1, fulf2)
    ff = power(f, multiply(SIX, TEN))
    res = last(ff(astuple(astuple(astuple(UP, loc), TWO_BY_TWO), initset(loc))))
    O = underfill(I, THREE, res)
    return O


def verify_ef26cbf6(I):
    ff = frontiers(I)
    fc = color(merge(ff))
    c = greater(size(sfilter(ff, hline)), size(sfilter(ff, vline)))
    mf = branch(c, identity, dmirror)
    wg = mf(I)
    wg2 = hconcat(wg, canvas(fc, shape(wg)))
    objs = objects(wg2, F, F, T)
    fif = fork(equality, compose(decrement, size), fork(colorcount, identity, mostcolor))
    lobjs = sfilter(objs, fif)
    robjs = difference(objs, lobjs)
    bgc = mostcolor(merge(lobjs))
    lobjf = compose(lbind(extract, robjs), lbind(lbind, hmatching))
    cf = compose(flip, matcher(first, bgc))
    f2 = compose(rbind(sfilter, cf), lobjf)
    f = fork(recolor, leastcolor, f2)
    res = mapply(f, lobjs)
    O = mf(paint(wg, res))
    return O


def verify_fd096ab6(I):
    objs = objects(I, T, T, T)
    obj = argmax(objs, size)
    bgc = mostcolor(I)
    wg = paint(canvas(bgc, shape(obj)), normalize(obj))
    oth = remove(obj, objs)
    fx = compose(lbind(compose, lbind(greater, FOUR)), lbind(lbind, manhattan))
    f = fork(mfilter, compose(lbind(colorfilter, oth), color), fx)
    grps = apply(f, oth)
    cc = color(obj)
    lf1 = chain(chain(invert, first, lbind(occurrences, wg)), lbind(recolor, cc), normalize)
    locfinder = fork(add, lf1, ulcorner)
    fulf = fork(recolor, color, compose(lbind(shift, normalize(obj)), locfinder))
    res = mapply(fulf, grps)
    O = paint(I, res)
    return O


def verify_fea12743(I):
    mf = merge(frontiers(I))
    fc = color(mf)
    wg = hconcat(fill(I, NEG_ONE, mf), canvas(NEG_ONE, shape(I)))
    objs = objects(wg, F, F, T)
    mo = argmin(objs, rbind(colorcount, fc))
    fif = rbind(sfilter, compose(flip, matcher(first, fc)))
    fifmo = toindices(fif(normalize(mo)))
    cfb = chain(size, rbind(difference, fifmo), chain(toindices, fif, normalize))
    condf = matcher(cfb, ZERO)
    res = fif(mfilter(remove(mo, objs), condf))
    O = fill(fill(I, THREE, fif(mo)), EIGHT, res)
    return O


def verify_f0df5ff0(I):
    bl = ofcolor(I, ONE)
    bgc = mostcolor(I)
    ofc = ofcolor(I, bgc)
    res = intersection(mapply(neighbors, bl), ofc)
    O = fill(I, ONE, res)
    return O


def verify_ff72ca3e(I):
    remcs = remove(mostcolor(I), remove(FOUR, palette(I)))
    y = ofcolor(I, FOUR)
    finds = asindices(I)
    go = identity(I)
    f1 = chain(positive, size, rbind(intersection, remcs))
    f2 = matcher(compose(size, rbind(intersection, finds)), ZERO)
    f3 = chain(f1, palette, rbind(toobject, I))
    f4 = fork(either, f3, f2)
    resxf = rbind(rbind(branch, identity), inbox)
    bxf = rbind(rbind(branch, outbox), identity)
    hf = compose(fork(astuple, identity, identity), neighbors)
    g1 = compose(first, fork(rapply, compose(initset, chain(bxf, f4, first)), first))
    g2h = compose(first, fork(rapply, compose(initset, chain(resxf, f4, first)), first))
    g2 = fork(combine, last, g2h)
    innerf = fork(astuple, g1, g2)
    tty = multiply(THREE, TEN)
    pf = power(innerf, tty)
    fulf = chain(last, pf, hf)
    res = mapply(fulf, y)
    op = fill(go, TWO, res)
    O = fill(op, FOUR, y)
    return O


def verify_cd3c21df(I):
    objs = objects(I, F, T, T)
    objsn = apply(normalize, totuple(objs))
    lco = leastcommon(objsn)
    go = canvas(mostcolor(I), shape(lco))
    O = paint(go, normalize(lco))
    return O


def verify_ca8de6ea(I):
    go = canvas(NEG_ONE, THREE_BY_THREE)
    go1 = fill(go, index(I, ORIGIN), initset(ORIGIN))
    go2 = fill(go1, index(I, tojvec(FOUR)), initset(ZERO_BY_TWO))
    go3 = fill(go2, index(I, astuple(FOUR, FOUR)), initset(TWO_BY_TWO))
    go4 = fill(go3, index(I, toivec(FOUR)), initset(TWO_BY_ZERO))
    go5 = fill(go4, index(I, TWO_BY_TWO), initset(UNITY))
    go6 = fill(go5, index(I, UNITY), initset(RIGHT))
    go7 = fill(go6, index(I, astuple(THREE, ONE)), initset(DOWN))
    go8 = fill(go7, index(I, THREE_BY_THREE), initset(astuple(TWO, ONE)))
    O = fill(go8, index(I, astuple(ONE, THREE)), initset(astuple(ONE, TWO)))
    return O


def verify_f21745ec(I):
    objs = objects(I, T, T, T)
    obj = extract(objs, compose(flip, fork(equality, box, toindices)))
    dstos = sfilter(objs, matcher(shape, shape(obj)))
    rmos = merge(difference(objs, dstos))
    wg = cover(I, rmos)
    plf = compose(lbind(shift, normalize(toindices(obj))), ulcorner)
    f = fork(recolor, color, plf)
    res = mapply(f, dstos)
    O = paint(wg, res)
    return O


def verify_f5aa3634(I):
    objs = objects(I, F, T, T)
    objsn = apply(normalize, totuple(objs))
    lco = mostcommon(objsn)
    go = canvas(mostcolor(I), shape(lco))
    O = paint(go, normalize(lco))
    return O


def verify_fd4b2b02(I):
    bd = combine(ofcolor(I, THREE), ofcolor(I, SIX))
    oh, ow = shape(bd)
    go = identity(I)
    flg = contained(THREE, palette(I))
    oc = branch(flg, THREE, SIX)
    occ = other(astuple(THREE, SIX), oc)
    tty = multiply(THREE, TEN)
    ohow = add(oh, ow)
    f1 = lbind(shift, bd)
    f2 = lbind(shift, shift(dmirror(bd), astuple(oh, ow)))
    f3 = lbind(shift, shift(dmirror(bd), astuple(oh, invert(oh))))
    prd = product(interval(ZERO, tty, ohow), ineighbors(ORIGIN))
    res = mapply(compose(f1, fork(multiply, first, last)), prd)
    gos = fill(go, oc, res)
    h1 = fork(combine, compose(f2, lbind(multiply, UNITY)), compose(f2, lbind(multiply, NEG_UNITY)))
    h2 = fork(combine, compose(f3, lbind(multiply, DOWN_LEFT)), compose(f3, lbind(multiply, UP_RIGHT)))
    res2 = mapply(fork(combine, h1, h2), interval(ZERO, tty, ohow))
    O = fill(gos, occ, res2)
    return O


def verify_e88171ec(I):
    i1 = interval(THREE, increment(halve(height(I))), ONE)
    i2 = interval(THREE, increment(halve(width(I))), ONE)
    f1 = fork(apply, lbind(lbind, shift), lbind(occurrences, I))
    f = compose(f1, compose(asobject, lbind(canvas, ZERO)))
    focsc = mapply(f, product(i1, i2))
    vm = valmax(focsc, size)
    res = mapply(compose(backdrop, inbox), sfilter(focsc, matcher(size, vm)))
    O = fill(I, EIGHT, res)
    return O


def verify_9b2a60aa(I):
    objs = objects(I, T, T, T)
    o = argmax(objs, size)
    remo = remove(o, objs)
    mo = extract(remo, matcher(color, color(o)))
    f1 = chain(rbind(toobject, I), backdrop, rbind(combine, mo))
    f2 = compose(size, rbind(sfilter, compose(flip, matcher(first, mostcolor(I)))))
    f3 = fork(subtract, compose(size, f1), compose(f2, f1))
    f5 = chain(decrement, f2, f1)
    f6 = fork(add, f3, compose(lbind(multiply, shape(o)), f5))
    f4 = compose(lbind(shift, o), fork(multiply, lbind(position, mo), f6))
    f = fork(recolor, color, f4)
    res = mapply(f, remove(mo, remo))
    O = paint(I, res)
    return O


def verify_f83cb3f6(I):
    bgc = mostcolor(I)
    cntf = compose(size, rbind(sfilter, matcher(identity, bgc)))
    vm1 = valmin(I, cntf)
    c = greater(increment(halve(width(I))), vm1)
    mf = branch(c, identity, dmirror)
    wg = mf(I)
    i = first(extract(pair(interval(ZERO, height(wg), ONE), wg), matcher(last, argmin(wg, cntf))))
    fgp = merge(fgpartition(wg))
    jocs = apply(last, sfilter(toindices(fgp), matcher(first, i)))
    u = sfilter(fgp, chain(lbind(greater, i), first, last))
    l = sfilter(fgp, chain(rbind(greater, i), first, last))
    u2 = sfilter(u, chain(rbind(contained, jocs), last, last))
    l2 = sfilter(l, chain(rbind(contained, jocs), last, last))
    wg2 = cover(wg, combine(u, l))
    f1 = fork(astuple, first, chain(lbind(astuple, decrement(i)), last, last))
    res1 = apply(f1, u2)
    res2 = shift(apply(f1, l2), TWO_BY_ZERO)
    res = combine(res1, res2)
    O = mf(paint(wg2, res))
    return O


def verify_df8cc377(I):
    p = fgpartition(I)
    f1 = fork(equality, toindices, box)
    f2 = compose(rbind(greater, SEVEN), size)
    sqs = sfilter(p, fork(both, f1, f2))
    oths = difference(p, sqs)
    wg = cover(I, merge(oths))
    dbt = fork(equality, identity, compose(double, halve))
    k1 = rbind(lbind(chain, dbt), initset)
    k2 = lbind(rbind, manhattan)
    innf = chain(compose(k1, k2), initset, ulcorner)
    hf1 = fork(sfilter, delta, innf)
    hf2 = chain(color, lbind(argmax, oths), compose(lbind(matcher, size), size))
    f = compose(fork(recolor, hf2, identity), hf1)
    res = mapply(f, sqs)
    O = paint(wg, res)
    return O
    

def verify_e7b06bea(I):
    lc = leastcolor(I)
    c1 = equality(leftmost(ofcolor(I, lc)), ZERO)
    mf1 = branch(c1, identity, vmirror)
    wg = mf1(I)
    c2 = equality(uppermost(ofcolor(wg, lc)), ZERO)
    mf2 = branch(c2, identity, hmirror)
    wg2 = mf2(wg)
    c3 = positive(size(sfilter(frontiers(wg2), vline)))
    mf3 = branch(c3, identity, dmirror)
    wg3 = mf3(wg2)
    mc = mostcolor(I)
    f = frontiers(wg3)
    vlns = sfilter(f, compose(flip, matcher(color, mc)))
    lm = merge(vlns)
    wg4 = fill(wg3, mc, lm)
    colo = apply(color, order(vlns, leftmost))
    sp = add(ulcorner(lm), LEFT)
    bobj = normalize(ofcolor(wg3, lc))
    p = size(bobj)
    pr = pair(interval(ZERO, size(colo), ONE), colo)
    icf = fork(shift, compose(rbind(recolor, bobj), last), chain(toivec, lbind(multiply, p), first))
    obj = mapply(icf, pr)
    objx = mapply(compose(lbind(shift, obj), toivec), interval(ZERO, height(wg3), height(obj)))
    go = paint(wg4, shift(objx, sp))
    O = mf1(mf2(mf3(go)))
    return O


def verify_9356391f(I):
    fc = leastcolor(merge(frontiers(I)))
    wg = hconcat(I, canvas(fc, shape(I)))
    objs = objects(wg, F, F, T)
    dsto = argmin(objs, numcolors)
    srco = argmax(objs, numcolors)
    lc = leastcolor(dsto)
    sp = last(extract(dsto, matcher(first, lc)))
    dp = last(extract(srco, matcher(first, lc)))
    mc = mostcolor(dsto)
    srco2 = sfilter(srco, compose(flip, matcher(first, mc)))
    srco3 = toobject(backdrop(srco2), I)
    fif = compose(rbind(manhattan, initset(dp)), initset)
    go = identity(I)
    rsx = sfilter(srco3, compose(flip, matcher(first, lc)))
    ffxb = compose(lbind(power, outbox), fif)
    ffx = chain(first, rbind(rapply, initset(sp)), compose(initset, ffxb))
    ff = fork(recolor, first, ffx)
    res = mapply(ff, rsx)
    O = paint(go, res)
    return O


def verify_fb791726(I):
    bgc = mostcolor(I)
    shp = shape(I)
    go = canvas(bgc, double(shp))
    go = paint(go, combine(asobject(I), shift(asobject(I), shp)))
    candsb = asindices(go)
    cands = intersection(shift(candsb, DOWN), shift(candsb, UP))
    candsx = ofcolor(go, bgc)
    candsy = intersection(candsx, cands)
    f1 = compose(flip, rbind(contained, candsx))
    fif = fork(both, compose(f1, rbind(add, UP)), compose(f1, rbind(add, DOWN)))
    ilocs = sfilter(candsy, fif)
    res = mapply(hfrontier, ilocs)
    O = fill(go, THREE, res)
    return O


def verify_e9b4f6fc(I):
    objs = objects(I, F, F, T)
    wgo = argmax(objs, size)
    remo = remove(wgo, objs)
    sg = subgrid(wgo, I)
    f1 = compose(rbind(argmin, lbind(colorcount, sg)), palette)
    f2 = compose(lbind(mapply, lbind(ofcolor, sg)), palette)
    f = fork(recolor, f1, f2)
    res = mapply(f, remo)
    O = paint(sg, res)
    return O


def verify_fafd9572(I):
    objs = objects(I, F, T, T)
    mxo = argmax(objs, numcolors)
    remo = remove(mxo, objs)
    remom = merge(remo)
    objcb = normalize(mxo)
    objc = shift(objcb, ulcorner(remom))
    f1 = chain(lbind(shift, objc), rbind(multiply, increment(shape(mxo))), last)
    f = fork(recolor, first, f1)
    res = mapply(f, objcb)
    O = paint(I, res)
    return O


def verify_67b4a34d(I):
    ofc = ofcolor(I, THREE)
    o = sfilter(asobject(I), compose(flip, matcher(first, THREE)))
    wg = paint(I, combine(vmirror(o), hmirror(o)))
    wg2 = paint(wg, combine(cmirror(o), dmirror(o)))
    O = subgrid(ofc, wg2)
    return O


def verify_e66aafb8(I):
    ofc = ofcolor(I, ZERO)
    o = sfilter(asobject(I), compose(flip, matcher(first, ZERO)))
    wg = paint(I, combine(vmirror(o), hmirror(o)))
    wg2 = paint(wg, combine(cmirror(o), dmirror(o)))
    O = subgrid(ofc, wg2)
    return O


def verify_f4081712(I):
    ofc = ofcolor(I, THREE)
    o = sfilter(asobject(I), compose(flip, matcher(first, THREE)))
    wg = paint(I, combine(vmirror(o), hmirror(o)))
    wg2 = paint(wg, combine(cmirror(o), dmirror(o)))
    O = subgrid(ofc, wg2)
    return O


def verify_95a58926(I):
    mc = mostcolor(I)
    inds = asindices(I)
    o = asobject(I)
    k1 = lbind(sfilter, o)
    fifi = compose(k1, lbind(matcher, compose(first, last)))
    fifj = compose(k1, lbind(matcher, compose(last, last)))
    ilocsb = apply(first, inds)
    jlocsb = apply(last, inds)
    k2 = chain(compose(flip, lbind(contained, mc)), palette, fifi)
    k3 = chain(compose(flip, lbind(contained, mc)), palette, fifj)
    ilocs = sfilter(ilocsb, k2)
    jlocs = sfilter(jlocsb, k3)
    ifun = fork(recolor, compose(mostcolor, fifi), compose(hfrontier, toivec))
    jfun = fork(recolor, compose(mostcolor, fifj), compose(vfrontier, tojvec))
    f1 = mapply(ifun, ilocs)
    f2 = mapply(jfun, jlocs)
    res = combine(f1, f2)
    objs = objects(I, T, F, F)
    noisec = mostcommon(apply(color, totuple(sizefilter(objs, ONE))))
    wg = paint(replace(I, noisec, mostcolor(I)), res)
    O = fill(wg, noisec, product(ilocs, jlocs))
    return O


def verify_e2092e0c(I):
    objs = objects(I, T, F, T)
    amo = argmax(objs, size)
    dlt = normalize(toobject(delta(amo), I))
    occs = occurrences(I, dlt)
    f = lbind(shift, outbox(dlt))
    res = mapply(f, occs)
    O = fill(I, color(amo), res)
    return O


def verify_e872b94a(I):
    objs = objects(I, T, F, F)
    objst = totuple(objs)
    mcc = mostcommon(apply(color, objst))
    O = canvas(mcc, astuple(size(colorfilter(objs, mcc)), ONE))
    return O


def verify_c97c0139(I):
    objs = objects(I, T, F, T)
    ff = fork(difference, identity, corners)
    ff2 = rbind(rbind(branch, toivec), tojvec)
    ff3 = matcher(width, ONE)
    ff4 = rbind(mapply, interval(ONE, multiply(THREE, TEN), ONE))
    ff5 = lbind(power, ff)
    ff6 = rbind(lbind(chain, first), identity)
    ff7 = rbind(lbind(chain, first), invert)
    ff8 = lbind(lbind, rapply)
    hf1 = chain(ff6, ff8, chain(initset, ff2, ff3))
    hf2 = chain(ff7, ff8, chain(initset, ff2, ff3))
    hf3 = compose(rbind(lbind(chain, first), compose(initset, ff5)), lbind(rbind, rapply))
    hf4 = lbind(fork, shift)
    fif1 = fork(hf4, hf3, hf1)
    fif2 = fork(hf4, hf3, hf2)
    f = fork(lbind(fork, combine), fif1, fif2)
    res = mapply(chain(ff4, f, toindices), objs)
    O = underfill(I, EIGHT, res)
    return O


def verify_b7999b51(I):
    bgc = mostcolor(I)
    f = fork(astuple, height, color)
    fgp = fgpartition(I)
    res = apply(f, fgp)
    shp = astuple(valmax(fgp, height), size(fgp))
    go = canvas(bgc, shp)
    itv = interval(ZERO, size(fgp), ONE)
    toit = pair(itv, order(res, compose(invert, first)))
    f2 = fork(connect, compose(tojvec, first), fork(astuple, chain(decrement, first, last), first))
    f = fork(recolor, compose(last, last), f2)
    res = mapply(f, toit)
    O = paint(go, res)
    return O


def verify_e872b94a(I):
    blobjs = colorfilter(objects(I, T, F, F), ZERO)
    nn = size(blobjs)
    O = canvas(ZERO, astuple(nn, ONE))
    return O


def verify_f9a67cb5(I):
    bgc = mostcolor(I)
    watc = leastcolor(I)
    noisec = other(remove(bgc, palette(I)), watc)
    xf = chain(first, rbind(rapply, I), initset)
    bgf = chain(uppermost, rbind(ofcolor, watc), xf)
    fif = matcher(bgf, ZERO)
    mf = extract(combine(astuple(identity, dmirror), astuple(cmirror, hmirror)), fif)
    wg = mf(I)
    o1 = combine(recolor(watc, initset(ORIGIN)), recolor(bgc, initset(DOWN)))
    o2 = combine(combine(recolor(watc, initset(ORIGIN)), recolor(noisec, initset(DOWN))), recolor(bgc, initset(RIGHT)))
    o3 = combine(combine(recolor(watc, initset(RIGHT)), recolor(noisec, initset(UNITY))), recolor(bgc, initset(ORIGIN)))
    f1 = compose(rbind(shift, DOWN), rbind(occurrences, o1))
    f2 = compose(rbind(shift, RIGHT), rbind(occurrences, o2))
    f3 = rbind(occurrences, o3)
    f = fork(paint, identity, compose(lbind(recolor, watc), fork(combine, f1, fork(combine, f2, f3))))
    fulf = power(f, multiply(SIX, TEN))
    O = mf(fulf(wg))
    return O


def verify_e1baa8a4(I):
    O = dmirror(dedupe(dmirror(dedupe(I))))
    return O


def verify_f823c43c(I):
    p = palette(I)
    f1 = chain(size, lbind(apply, first), lbind(ofcolor, I))
    f2 = chain(size, lbind(apply, last), lbind(ofcolor, I))
    ff = fork(add, f1, f2)
    bgc = mostcolor(toobject(box(asindices(I)), I))
    remc = remove(bgc, p)
    sqc = argmin(remc, ff)
    noisec = argmin(remove(sqc, p), lbind(colorcount, I))
    wg = replace(I, noisec, bgc)
    objs = colorfilter(objects(wg, T, F, F), sqc)
    bobjs = sizefilter(objs, valmax(objs, size))
    smobjs = difference(objs, bobjs)
    wg2 = fill(wg, bgc, merge(smobjs))
    prd = sfilter(product(bobjs, bobjs), compose(flip, fork(equality, first, last)))
    vm = sfilter(prd, fork(vmatching, first, last))
    hm = sfilter(prd, fork(hmatching, first, last))
    df = fork(manhattan, first, last)
    vp = valmin(vm, df)
    hp = valmin(hm, df)
    rr = toindices(normalize(first(bobjs)))
    itv1 = interval(ONE, height(I), decrement(add(vp, height(rr))))
    itv2 = interval(ONE, width(I), decrement(add(hp, width(rr))))
    res = mapply(lbind(shift, rr), product(itv1, itv2))
    O = fill(wg2, sqc, res)
    return O


def verify_c64f1187(I):
    bgc = mostcolor(I)
    sqc = argmax(remove(bgc, palette(I)), lbind(colorcount, I))
    ofc = ofcolor(I, sqc)
    wg = subgrid(ofc, I)
    fxg = fill(I, bgc, backdrop(ofc))
    objs = objects(fxg, T, T, T)
    cols = sizefilter(objs, ONE)
    indics = difference(objs, cols)
    f = compose(lbind(argmin, indics), lbind(rbind, manhattan))
    fx = fork(recolor, color, f)
    objx = apply(compose(normalize, fx), cols)
    kk = canvas(bgc, shape(wg))
    wgx = hconcat(wg, kk)
    objy = objects(wgx, F, F, T)
    objz = sfilter(objy, chain(positive, decrement, numcolors))
    ff1 = chain(lbind(extract, objx), lbind(matcher, color), leastcolor)
    ff = fork(shift, ff1, ulcorner)
    ress = mapply(ff, objz)
    O = paint(kk, ress)
    return O


def verify_dc2e9a9d(I):
    objs = objects(I, T, F, T)
    f1 = fork(intersection, compose(backdrop, inbox), delta)
    f2 = fork(difference, delta, f1)
    cf = compose(portrait, f2)
    f3 = fork(equality, compose(ulcorner, f2), ulcorner)
    bf1 = rbind(rbind(branch, hmirror), vmirror)
    bf2 = rbind(rbind(branch, height), width)
    bf3 = rbind(rbind(branch, toivec), tojvec)
    bf4 = rbind(rbind(branch, NEG_ONE), ONE)
    bf5 = rbind(rbind(branch, EIGHT), ONE)
    hf1 = compose(first, fork(rapply, chain(initset, bf1, cf), identity))
    hfx = chain(increment, first, fork(rapply, chain(initset, bf2, cf), identity))
    p1 = fork(multiply, compose(bf4, f3), hfx)
    hf2 = compose(first, fork(rapply, chain(initset, bf3, cf), p1))
    g1 = fork(shift, hf1, hf2)
    f = fork(recolor, compose(bf5, cf), g1)
    res = mapply(f, objs)
    O = paint(I, res)
    return O


def verify_94be5b80(I):
    objs = objects(I, F, T, T)
    srco = argmax(objs, numcolors)
    colo = apply(first, dmirror(subgrid(srco, I)))
    objs2 = objects(I, T, T, T)
    ro = argmax(objs2, size)
    ron = normalize(ro)
    c = color(ro)
    hh = height(ro)
    itv = interval(ZERO, size(colo), ONE)
    hf = compose(chain(lbind(shift, ron), toivec, rbind(multiply, hh)), first)
    f = fork(recolor, last, hf)
    res = mapply(f, pair(itv, colo))
    wg2 = cover(I, srco)
    ulc = ulcorner(sfilter(res, matcher(first, c)))
    O = paint(wg2, shift(res, subtract(ulcorner(ro), ulc)))
    return O


def verify_7d18a6fb(I):
    objs = objects(I, T, T, T)
    wgo = argmax(objs, size)
    wg = cover(I, backdrop(wgo))
    objs2 = objects(wg, T, T, T)
    gog = subgrid(wgo, I)
    ohow = shape(first(objs2))
    oh = first(ohow)
    ow = last(ohow)
    sub = asindices(canvas(NEG_ONE, ohow))
    it1 = interval(ZERO, divide(height(gog), oh), ONE)
    it2 = interval(ZERO, divide(width(gog), ow), ONE)
    f1 = compose(lbind(shift, sub), lbind(multiply, increment(ohow)))
    f2 = compose(rbind(toobject, gog), f1)
    fif = compose(chain(positive, decrement, numcolors), f2)
    f3 = chain(lbind(extract, objs2), lbind(matcher, color), compose(leastcolor, f2))
    f4 = fork(shift, compose(normalize, f3), lbind(multiply, increment(ohow)))
    rex = sfilter(product(it1, it2), fif)
    res = mapply(f4, rex)
    go = canvas(mostcolor(I), shape(gog))
    O = paint(go, res)
    return O


def verify_94133066(I):
    objs = objects(I, F, F, T)
    o = argmax(objs, size)
    go = subgrid(o, I)
    rem = normalize(merge(remove(o, objs)))
    fs1 = combine(astuple(dmirror, cmirror), astuple(vmirror, hmirror))
    fs2 = combine(astuple(identity, rot90), astuple(rot180, rot270))
    fs = combine(fs1, fs2)
    fifb = chain(positive, size, rbind(occurrences, rem))
    fif = compose(fifb, chain(first, rbind(rapply, go), initset))
    f = extract(fs, fif)
    O = f(go)
    return O


def verify_d56f2372(I):
    objs = objects(I, F, T, T)
    o = argmax(objs, fork(equality, identity, vmirror))
    wg = canvas(mostcolor(I), shape(o))
    O = paint(wg, normalize(o))
    return O


def verify_5ffb2104(I):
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


def verify_d282b262(I):
    objs = objects(I, F, F, T)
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


def verify_e9bb6954(I):
    bgc = mostcolor(I)
    fgp = merge(fgpartition(I))
    wg = fill(I, NEG_ONE, fgp)
    occsb = occurrences(wg, asobject(canvas(NEG_ONE, THREE_BY_THREE)))
    fifb = chain(numcolors, rbind(toobject, I), compose(backdrop, neighbors))
    fif = matcher(fifb, ONE)
    occs = sfilter(shift(occsb, UNITY), fif)
    f = fork(recolor, lbind(index, I), fork(combine, hfrontier, vfrontier))
    res = apply(f, occs)
    intrs = product(res, res)
    inters2 = sfilter(intrs, compose(flip, fork(equality, first, last)))
    res2 = mapply(fork(intersection, compose(toindices, first), compose(toindices, last)), inters2)
    go = paint(I, merge(res))
    O = fill(go, bgc, res2)
    return O


def verify_da515329(I):
    objs = objects(I, T, F, T)
    mpr1 = combine(astuple(astuple(LEFT, UP), astuple(UP, RIGHT)), astuple(astuple(RIGHT, DOWN), astuple(DOWN, LEFT)))
    mpr2 = apply(fork(astuple, last, first), mpr1)
    turnright = chain(last, lbind(extract, mpr1), lbind(matcher, first))
    turnleft = chain(last, lbind(extract, mpr2), lbind(matcher, first))
    obj = mapply(toindices, objs)
    loci = uppermost(obj)
    locj = leftmost(obj)
    oh = height(obj)
    ow = width(obj)
    oh2 = halve(oh)
    ow2 = halve(ow)
    pix1 = astuple(astuple(loci, add(locj, ow2)), UP)
    pix2 = astuple(astuple(add(loci, oh2), locj), LEFT)
    pix3 = astuple(astuple(add(loci, oh2), decrement(add(locj, ow))), RIGHT)
    pix4 = astuple(astuple(decrement(add(loci, oh)), add(locj, ow2)), DOWN)
    pixs = combine(astuple(pix1, pix2), astuple(pix3, pix4))
    objsc = order(objs, ulcorner)
    objs = apply(toindices, objsc)
    cols = apply(color, objsc)
    rgf = fork(add, compose(first, first), chain(turnright, last, first))
    lgf = fork(add, compose(first, first), chain(turnleft, last, first))
    sgf = fork(add, compose(first, first), compose(last, first))
    f1 = fork(remove, compose(first, first), compose(dneighbors, rgf))
    f2 = fork(insert, rgf, f1)
    itsf = fork(sfilter, first, compose(lbind(rbind, contained), last))
    f3 = matcher(compose(size, compose(itsf, fork(astuple, f2, last))), ZERO)
    f4 = chain(turnright, turnright, compose(last, first))
    f5 = fork(add, chain(turnright, last, first), f4)
    f6 = compose(flip, fork(contained, fork(add, rgf, f5), last))
    f7 = compose(flip, fork(both, f3, f6))
    f8 = fork(remove, compose(first, first), compose(dneighbors, sgf))
    f9 = compose(itsf, fork(astuple, fork(insert, sgf, f8), last))
    f10 = matcher(compose(size, f9), ZERO)
    f11 = compose(rbind(rbind(branch, lgf), sgf), f10)
    f12 = compose(rbind(rbind(branch, turnleft), identity), f10)
    afun = fork(rbind(branch, rgf), f7, f11)
    bfun = fork(rbind(branch, turnright), f7, f12)
    funa = compose(first, fork(rapply, compose(initset, afun), identity))
    funb = compose(first, fork(rapply, compose(initset, bfun), compose(last, first)))
    nextpix = fork(astuple, funa, funb)
    prf = fork(pair, first, last)
    l1 = rbind(lbind(chain, nextpix), first)
    l2 = rbind(lbind(fork, insert), last)
    l3 = chain(l1, lbind(rbind, astuple), compose(merge, last))
    l4 = chain(l2, lbind(compose, first), l3)
    pixs2f = fork(apply, l3, prf)
    objs2f = fork(apply, l4, prf)
    f = fork(astuple, pixs2f, objs2f)
    fh = multiply(FOUR, multiply(TEN, TEN))
    fulf = power(f, fh)
    objsf = last(fulf(astuple(pixs, objs)))
    go = identity(I)
    O = paint(go, mpapply(recolor, cols, objsf))
    return O


def verify_e1d2900e(I):
    objs = objects(I, T, F, T)
    smobjs = sizefilter(objs, ONE)
    bigobjs = difference(objs, smobjs)
    go = cover(I, merge(smobjs))
    fifb2 = fork(lbind(fork, either), lbind(rbind, hmatching), lbind(rbind, vmatching))
    fifb = chain(size, lbind(sfilter, bigobjs), fifb2)
    fif = matcher(fifb, ZERO)
    unmoved = sfilter(smobjs, fif)
    go2 = paint(go, merge(unmoved))
    moved = difference(smobjs, unmoved)
    f1 = compose(lbind(sfilter, bigobjs), fifb2)
    f2 = fork(argmin, f1, lbind(rbind, manhattan))
    f = fork(shift, identity, fork(gravitate, identity, f2))
    res = mapply(f, moved)
    O = paint(go2, res)
    return O


def verify_ca8f78db(I):
    fs = mapply(compose(hfrontier, toivec), apply(first, ofcolor(I, ZERO)))
    wg = fill(I, ZERO, fs)
    wg2 = hconcat(wg, canvas(ZERO, shape(I)))
    objs = objects(wg2, F, F, T)
    o = argmax(objs, size)
    vp = vperiod(o)
    itv = interval(ZERO, height(I), vp)
    f = fork(combine, compose(lbind(shift, o), toivec), chain(lbind(shift, o), toivec, invert))
    res = mapply(f, itv)
    O = paint(I, res)
    return O


def verify_e95e3d8e(I):
    ofcf = ofcolor(I, ZERO)
    dtf = compose(rbind(manhattan, ofcf), initset)
    dt = argmax(asindices(I), dtf)
    hf1 = rbind(rbind(branch, outbox), identity)
    flgf = chain(positive, size, compose(rbind(intersection, ofcf), outbox))
    f = compose(first, fork(rapply, chain(initset, hf1, flgf), identity))
    fx = power(f, multiply(THREE, TEN))
    bx = fx(initset(dt))
    o = toobject(delta(bx), I)
    vp = vperiod(o)
    hp = hperiod(o)
    itv1 = interval(ZERO, height(I), vp)
    itv2 = interval(ZERO, width(I), hp)
    itv = product(itv1, itv2)
    ff = fork(multiply, first, last)
    res = mapply(compose(lbind(shift, o), ff), product(itv, neighbors(ORIGIN)))
    O = paint(I, res)
    return O


def verify_ea959feb(I):
    ox = asobject(canvas(ONE, TWO_BY_TWO))
    occs = occurrences(I, ox)
    toco = mapply(lbind(shift, ox), occs)
    wg = fill(I, NEG_ONE, toco)
    ofcf = ofcolor(wg, NEG_ONE)
    dtf = compose(rbind(manhattan, ofcf), initset)
    dt = argmax(asindices(I), dtf)
    hf1 = rbind(rbind(branch, outbox), identity)
    flgf = chain(positive, size, compose(rbind(intersection, ofcf), outbox))
    f = compose(first, fork(rapply, chain(initset, hf1, flgf), identity))
    fx = power(f, multiply(THREE, TEN))
    bx = fx(initset(dt))
    o = toobject(delta(bx), I)
    vp = vperiod(o)
    hp = hperiod(o)
    itv1 = interval(ZERO, height(I), vp)
    itv2 = interval(ZERO, width(I), hp)
    itv = product(itv1, itv2)
    ff = fork(multiply, first, last)
    res = mapply(compose(lbind(shift, o), ff), product(itv, neighbors(ORIGIN)))
    O = paint(I, res)
    return O


def verify_c663677b(I):
    ofcf = ofcolor(I, ZERO)
    dtf = compose(rbind(manhattan, ofcf), initset)
    dt = argmax(asindices(I), dtf)
    hf1 = rbind(rbind(branch, outbox), identity)
    flgf = chain(positive, size, compose(rbind(intersection, ofcf), outbox))
    f = compose(first, fork(rapply, chain(initset, hf1, flgf), identity))
    fx = power(f, multiply(THREE, TEN))
    bx = fx(initset(dt))
    o = toobject(delta(bx), I)
    vp = vperiod(o)
    hp = hperiod(o)
    itv1 = interval(ZERO, height(I), vp)
    itv2 = interval(ZERO, width(I), hp)
    itv = product(itv1, itv2)
    ff = fork(multiply, first, last)
    res = mapply(compose(lbind(shift, o), ff), product(itv, neighbors(ORIGIN)))
    O = paint(I, res)
    return O


def verify_903d1b4a(I):
    o = sfilter(asobject(I), compose(flip, matcher(first, THREE)))
    wg = paint(I, combine(vmirror(o), hmirror(o)))
    O = paint(wg, combine(cmirror(o), dmirror(o)))
    return O


def verify_929ab4e9(I):
    o = sfilter(asobject(I), compose(flip, matcher(first, TWO)))
    wg = paint(I, combine(vmirror(o), hmirror(o)))
    O = paint(wg, combine(cmirror(o), dmirror(o)))
    return O


def verify_6ad5bdfd(I):
    raf = chain(first, rbind(rapply, I), initset)
    bgc = mostcolor(I)
    fxx = fork(both, matcher(compose(chain(size, dedupe, first), raf), ONE), chain(flip, lbind(contained, bgc), compose(first, raf)))
    mf = extract((identity, dmirror, cmirror, hmirror), fxx)
    wg = rot90(mf(I))
    objs = objects(wg, T, F, T)
    go = cover(wg, merge(objs))
    h = height(wg)
    w = width(wg)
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
    O = mf(rot270(paint(go, shift(res, LEFT))))
    return O


def verify_b4a43f3b(I):
    f = frontiers(I)
    c = positive(size(sfilter(f, hline)))
    mf1 = branch(c, identity, dmirror)
    wg = mf1(I)
    thx = tophalf(wg)
    bhx = bottomhalf(wg)
    c2 = greater(numcolors(thx), numcolors(bhx))
    mf2 = branch(c2, identity, hmirror)
    wg2 = mf2(wg)
    th = tophalf(wg2)
    bh = bottomhalf(wg2)
    bgc = mostcolor(bh)
    locs = difference(asindices(bh), ofcolor(bh, bgc))
    shp = shape(th)
    ohow = halve(shp)
    obj2 = asobject(downscale(th, TWO))
    go = canvas(bgc, multiply(shp, ohow))
    res = mapply(compose(lbind(shift, obj2), rbind(multiply, ohow)), locs)
    O = mf1(mf2(paint(go, res)))
    return O


def verify_b20f7c8b(I):
    fc = palette(merge(frontiers(I)))
    c = argmax(fc, compose(fork(multiply, height, width), lbind(ofcolor, I)))
    ofc = ofcolor(I, c)
    wg = subgrid(ofc, I)
    otherg = subgrid(difference(asindices(I), backdrop(ofc)), I)
    robjs = objects(wg, F, F, T)
    lobjs = objects(otherg, T, T, T)
    gf1 = combine(astuple(identity, rot90), astuple(rot180, rot270))
    gf2 = combine(astuple(dmirror, cmirror), astuple(hmirror, vmirror))
    augfs = combine(gf1, gf2)
    cf = matcher(numcolors, ONE)
    f1x1 = chain(normalize, lbind(extract, lobjs), compose(lbind(matcher, color), color))
    f1x = fork(shift, f1x1, compose(increment, ulcorner))
    hf1 = compose(lbind(recolor, ONE), f1x)
    f1 = fork(combine, hf1, compose(lbind(recolor, TWO), fork(difference, toindices, compose(toindices, hf1))))
    f21 = chain(compose(normalize, toindices), merge, fgpartition)
    f22 = chain(lbind(apply, f21), lbind(rapply, augfs), rbind(subgrid, wg))
    f2xyb = rbind(rbind(chain, toindices), normalize)
    f2xy = chain(f2xyb, lbind(rbind, contained), f22)
    f2x = chain(color, lbind(extract, lobjs), f2xy)
    f2 = fork(recolor, f2x, identity)
    fb = rbind(rbind(branch, f2), f1)
    f = compose(first, fork(rapply, chain(initset, fb, cf), identity))
    res = mapply(f, robjs)
    O = paint(I, shift(res, ulcorner(ofc)))
    return O


def verify_b0f4d537(I):
    p = palette(I)
    objs = objects(I, T, F, F)
    fif = matcher(compose(size, lbind(colorfilter, objs)), ONE)
    copts = sfilter(p, fif)
    sqc = argmax(copts, lbind(colorcount, I))
    wg = hconcat(I, canvas(sqc, shape(I)))
    objs = objects(wg, F, F, T)
    lo = subgrid(argmin(objs, size), I)
    robj = argmax(objs, size)
    bgc = color(toobject(corners(robj), I))
    ro = subgrid(robj, I)
    itv3 = interval(ZERO, height(ro), ONE)
    itv4 = interval(ZERO, width(ro), ONE)
    icols = apply(first, sfilter(lo, compose(flip, matcher(first, bgc))))
    jcols = apply(first, sfilter(dmirror(lo), compose(flip, matcher(first, bgc))))
    ilocs = apply(first, sfilter(pair(itv3, ro), compose(flip, matcher(compose(first, last), bgc))))
    jlocs = apply(first, sfilter(pair(itv4, dmirror(ro)), compose(flip, matcher(compose(first, last), bgc))))
    rores1 = mapply(fork(recolor, last, chain(hfrontier, toivec, first)), pair(ilocs, icols))
    rores2 = mapply(fork(recolor, last, chain(vfrontier, tojvec, first)), pair(jlocs, jcols))
    ro2 = paint(ro, rores1)
    ro3 = paint(ro2, rores2)
    fif1b = chain(palette, rbind(toobject, ro3), dneighbors)
    fif1 = chain(flip, lbind(contained, bgc), fif1b)
    fif2b = chain(palette, rbind(toobject, lo), dneighbors)
    fif2 = chain(flip, lbind(contained, bgc), fif2b)
    rr = toobject(sfilter(difference(asindices(ro3), ofcolor(ro3, bgc)), fif1), ro3)
    ll = toobject(sfilter(difference(asindices(lo), ofcolor(lo, bgc)), fif2), lo)
    o1 = order(rr, compose(fork(add, compose(lbind(multiply, multiply(TEN, THREE)), first), last), last))
    o2 = order(ll, compose(fork(add, compose(lbind(multiply, multiply(TEN, THREE)), first), last), last))
    fulres = mapply(fork(recolor, compose(first, first), chain(initset, last, last)), pair(o2, o1))
    O = paint(ro3, fulres)
    return O


def verify_5833af48(I):
    bgc = color(argmax(partition(I), fork(multiply, height, width)))
    wg = hconcat(I, canvas(bgc, shape(I)))
    objs = objects(wg, F, F, T)
    gobj = argmin(objs, numcolors)
    c3 = subgrid(gobj, I)
    remobjs = remove(gobj, objs)
    c2o = extract(remobjs, compose(lbind(contained, color(gobj)), palette))
    c1o = other(remobjs, c2o)
    c2 = subgrid(c2o, I)
    scf1 = divide(height(c3), height(c1o))
    scf = divide(height(c2), scf1)
    c2 = downscale(c2, scf)
    c1 = normalize(c1o)
    locs = sfilter(asobject(c2), compose(flip, matcher(first, bgc)))
    ohow = shape(c1)
    k1 = fork(sfilter, chain(lbind(shift, c1), rbind(multiply, ohow), last), compose(lbind(matcher, first), first))
    res = mapply(k1, locs)
    O = paint(c3, res)
    return O


def verify_ac2e8ecf(I):
    objsx = objects(I, T, F, T)
    boxes = sfilter(objsx, fork(equality, toindices, box))
    crosses = difference(objsx, boxes)
    f1 = rbind(rbind(branch, RIGHT), ORIGIN)
    f2 = lbind(lbind(chain, positive), size)
    f6 = lbind(lbind(fork, shift), identity)
    fun1 = fork(remove, compose(rbind(argmax, rightmost), first), first)
    ofun = rbind(rbind(rbind(objects, T), F), T)
    pp1 = fork(cover, identity, compose(merge, ofun))
    pp2 = chain(tojvec, increment, width)
    pp3 = fork(astuple, compose(decrement, height), compose(increment, width))
    pp4 = compose(lbind(recolor, NEG_ONE), fork(connect, pp2, pp3))
    f3 = chain(f2, lbind(rbind, intersection), compose(toindices, last))
    f4 = rbind(lbind(chain, f1), toindices)
    f5 = chain(rbind(compose, rbind(shift, RIGHT)), f4, f3)
    f7 = chain(rbind(power, multiply(THREE, TEN)), f6, f5)
    f8 = compose(first, fork(rapply, compose(initset, f7), compose(rbind(argmax, rightmost), first)))
    fun2 = fork(combine, f8, last)
    fun = fork(astuple, fun1, fun2)
    ffun = chain(lbind(power, fun), size, ofun)
    moverf2 = compose(first, fork(rapply, compose(initset, ffun), fork(astuple, ofun, pp4)))
    moverf1 = chain(rbind(shift, LEFT), last, moverf2)
    moverf = fork(paint, pp1, moverf1)
    wg1 = cover(I, merge(crosses))
    wg2 = cover(I, merge(boxes))
    c1 = positive(size(boxes))
    c2 = positive(size(crosses))
    r1f = branch(c1, chain(rot270, moverf, rot90), identity)
    r2f = branch(c2, chain(rot90, moverf, rot270), identity)
    r1 = r1f(wg1)
    r2 = r2f(wg2)
    res = combine(merge(fgpartition(r1)), merge(fgpartition(r2)))
    O = paint(cover(I, merge(objsx)), res)
    return O


def verify_c658a4bd(I):
    fgp = fgpartition(I)
    objs = apply(compose(normalize, fork(recolor, color, box)), fgp)
    sf = fork(multiply, height, width)
    shp = shape(argmax(objs, sf))
    bgc = mostcolor(I)
    go = canvas(bgc, shp)
    ofsf = compose(chain(lbind(multiply, UNITY), halve, lbind(subtract, height(go))), height)
    res = mapply(fork(shift, identity, ofsf), objs)
    O = paint(go, res)
    return O


def verify_c87289bb(I):
    bgc = mostcolor(I)
    linc = other(palette(toobject(box(asindices(I)), I)), bgc)
    objfx = compose(rbind(colorfilter, linc), rbind(rbind(rbind(objects, T), F), T))
    objf = chain(objfx, first, compose(rbind(rapply, I), initset))
    arr = combine(astuple(identity, rot90), astuple(rot180, rot270))
    fif1 = matcher(chain(uppermost, merge, objf), ZERO)
    fif2 = chain(positive, size, compose(rbind(sfilter, vline), objf))
    fif = fork(both, fif1, fif2)
    mf = extract(arr, fif)
    wg = mf(I)
    jlocs = apply(last, ofcolor(wg, linc))
    objs = objects(hconcat(replace(wg, linc, bgc), canvas(bgc, shape(wg))), F, F, T)
    obstcs = apply(toindices, sfilter(objs, chain(flip, lbind(contained, linc), palette)))
    finds = asindices(wg)
    h = height(wg)
    freeinds = difference(finds, merge(obstcs))
    f1 = chain(lbind(extract, obstcs), lbind(lbind, contained), rbind(add, DOWN))
    f2 = fork(greater, chain(last, center, f1), last)
    f3 = compose(rbind(rbind(branch, RIGHT), LEFT), f2)
    helpf = fork(add, identity, f3)
    bf = fork(either, compose(flip, rbind(contained, finds)), matcher(first, decrement(h)))
    bf2 = chain(rbind(contained, freeinds), rbind(add, DOWN), first)
    k1 = rbind(branch, identity)
    k2 = rbind(branch, helpf)
    pt2ff = fork(k1, chain(flip, bf, first), lambda X: k2(bf2(X), rbind(add, DOWN)))
    xf = compose(first, fork(rapply, compose(initset, pt2ff), first))
    innerf = fork(astuple, xf, fork(insert, xf, last))
    hh = multiply(TEN, TEN)
    lnf = power(innerf, hh)
    fulf = chain(last, lnf, fork(astuple, tojvec, compose(initset, tojvec)))
    alllns = mapply(fulf, jlocs)
    mf2 = branch(equality(mf, rot90), rot270, branch(equality(mf, rot270), rot90, mf))
    go = mf2(fill(wg, linc, alllns))
    return go


def verify_5b692c0f(I):
    objs = objects(I, F, T, T)
    g1 = rbind(rbind(branch, hmirror), vmirror)
    g2 = rbind(rbind(branch, uppermost), leftmost)
    g3 = rbind(rbind(branch, lowermost), rightmost)
    g4 = rbind(rbind(branch, first), last)
    g5 = rbind(rbind(branch, height), width)
    g6 = rbind(rbind(branch, UP), LEFT)
    g7 = rbind(rbind(branch, DOWN), RIGHT)
    g8 = rbind(rbind(branch, lbind), rbind)
    p1 = fork(paint, compose(lbind(canvas, NEG_ONE), shape), normalize)
    p2 = rbind(rbind(rbind(objects, F), F), T)
    p3 = fork(colorfilter, compose(p2, p1), leastcolor)
    p4 = compose(rbind(argmax, size), p3)
    cf1 = compose(portrait, p4)
    g9 = rbind(rbind(branch, g3), g2)
    c2f1 = compose(first, fork(rapply, chain(initset, g2, cf1), fork(ofcolor, p1, leastcolor)))
    c2f2 = compose(first, fork(rapply, chain(initset, g2, cf1), p4))
    c2f = fork(equality, c2f1, c2f2)
    opfif = fork(sfilter, identity, compose(lbind(matcher, first), leastcolor))
    direcf = fork(add, fork(multiply, c2f, compose(g6, cf1)), fork(multiply, compose(flip, c2f), compose(g7, cf1)))
    fxf = compose(first, fork(rapply, chain(initset, g9, c2f), cf1))
    tp1 = rbind(chain, last)
    tp2 = compose(g8, c2f)
    tp3 = compose(g4, cf1)
    tp4 = compose(first, fork(rapply, compose(initset, fxf), opfif))
    xxf = rbind(lbind, greater)
    tp5 = compose(first, fork(rapply, chain(initset, xxf, tp2), tp4))
    o1fx = fork(tp1, tp5, tp3)
    o1f = fork(sfilter, identity, o1fx)
    innerf = compose(first, fork(rapply, chain(initset, g5, cf1), o1f))
    fppx = fork(multiply, compose(increment, innerf), direcf)
    fpp = fork(shift, compose(first, fork(rapply, chain(initset, g1, cf1), o1f)), fppx)
    f = fork(combine, fpp, fork(combine, o1f, opfif))
    wg = cover(I, merge(objs))
    O = paint(wg, mapply(f, objs))
    return O


def verify_93c31fbe(I):
    objs = objects(I, T, F, T)
    p = palette(I)
    ff1b = compose(rbind(sizefilter, THREE), lbind(colorfilter, objs))
    ff1 = fork(equality, ff1b, lbind(colorfilter, objs))
    indic = argmax(sfilter(p, ff1), compose(size, ff1b))
    objsx = apply(toindices, colorfilter(objs, indic))
    bgc = mostcolor(I)
    pal = insert(bgc, initset(indic))
    f1 = rbind(remove, objsx)
    f2 = rbind(argmin, fork(multiply, height, width))
    f3 = lbind(apply, fork(combine, first, last))
    r1f = fork(sfilter, f1, compose(lbind(matcher, lbind(apply, first)), lbind(apply, first)))
    r2f = fork(sfilter, f1, compose(lbind(matcher, lbind(apply, last)), lbind(apply, last)))
    prdxf = fork(product, r1f, r2f)
    cmpfb1 = fork(combine, first, last)
    cmpfb2 = compose(box, cmpfb1)
    cmpfb = compose(size, fork(difference, cmpfb1, cmpfb2))
    cmpf = matcher(cmpfb, ZERO)
    grouper = chain(chain(box, f2, f3), rbind(sfilter, cmpf), prdxf)
    groups = apply(grouper, objsx)
    flgf = fork(either, matcher(compose(palette, tophalf), pal), matcher(compose(palette, bottomhalf), pal))
    sgf = rbind(subgrid, I)
    bfx = rbind(rbind(branch, vmirror), hmirror)
    mff = chain(bfx, flgf, sgf)
    hf1 = rbind(sfilter, compose(flip, matcher(first, bgc)))
    hf2 = compose(first, fork(rapply, compose(initset, mff), sgf))
    specfb = fork(paint, hf2, chain(hf1, asobject, sgf))
    specf = compose(first, fork(rapply, compose(initset, mff), specfb))
    mirrorer = fork(shift, compose(asobject, specf), ulcorner)
    res = mapply(mirrorer, groups)
    dlt = difference(asindices(I), mapply(backdrop, groups))
    O = paint(fill(I, bgc, dlt), res)
    return O


def verify_845d6e51(I):
    objs = objects(I, T, F, T)
    linc = color(argmax(objs, fork(multiply, height, width)))
    ofc = ofcolor(I, linc)
    dlt = delta(ofc)
    outinds = difference(asindices(I), backdrop(ofc))
    fxf = chain(size, rbind(difference, dlt), toindices)
    fxf2 = chain(size, rbind(difference, outinds), toindices)
    inobjs = sfilter(objs, matcher(fxf, ZERO))
    outobjs = sfilter(objs, matcher(fxf2, ZERO))
    fs1 = combine(astuple(dmirror, cmirror), astuple(vmirror, hmirror))
    fs2 = combine(astuple(identity, rot90), astuple(rot180, rot270))
    arr = combine(fs1, fs2)
    f1 = fork(paint, compose(lbind(canvas, NEG_ONE), shape), compose(lbind(recolor, ZERO), normalize))
    f2 = chain(lbind(apply, rbind(ofcolor, ZERO)), lbind(rapply, arr), f1)
    f3 = rbind(rbind(chain, normalize), toindices)
    f4 = chain(lbind(mfilter, outobjs), f3, compose(lbind(rbind, contained), f2))
    fun = fork(recolor, color, f4)
    fres = mapply(fun, inobjs)
    O = paint(I, fres)
    return O


def verify_47996f11(I):
    ix = crop(I, TWO_BY_TWO, decrement(decrement(shape(I))))
    o = sfilter(asobject(ix), compose(flip, matcher(first, SIX)))
    fx = fork(combine, fork(combine, dmirror, cmirror), fork(combine, vmirror, hmirror))
    wg = paint(ix, fx(fx(o)))
    ox = paint(I, shift(asobject(wg), TWO_BY_TWO))
    o2 = sfilter(asobject(ox), compose(flip, matcher(first, SIX)))
    O = dmirror(paint(dmirror(ox), o2))
    return O


def verify_af22c60d(I):
    ix = crop(I, TWO_BY_TWO, decrement(decrement(shape(I))))
    o = sfilter(asobject(ix), compose(flip, matcher(first, ZERO)))
    fx = fork(combine, fork(combine, dmirror, cmirror), fork(combine, vmirror, hmirror))
    wg = paint(ix, fx(fx(o)))
    ox = paint(I, shift(asobject(wg), TWO_BY_TWO))
    o2 = sfilter(asobject(ox), compose(flip, matcher(first, ZERO)))
    O = dmirror(paint(dmirror(ox), o2))
    return O


def verify_e760a62e(I):
    linc = color(merge(frontiers(I)))
    wg = hconcat(I, canvas(linc, shape(I)))
    objs2 = objects(wg, F, F, T)
    bgc = argmax(remove(linc, palette(I)), lbind(colorcount, I))
    ofli = ofcolor(I, linc)
    go = identity(I)
    f1 = rbind(difference, ofli)
    f2 = chain(f1, backdrop, fork(combine, first, last))
    fif = fork(either, fork(hmatching, first, last), fork(vmatching, first, last))
    f3 = chain(lbind(sfilter, objs2), rbind(compose, palette), lbind(lbind, contained))
    f4 = compose(fork(product, identity, identity), f3)
    f5 = chain(lbind(mapply, f2), rbind(sfilter, fif), f4)
    ar = remove(bgc, palette(merge(objs2)))
    resobj = apply(fork(recolor, identity, f5), ar)
    ssets = apply(toindices, resobj)
    pinkc = sfilter(product(ssets, ssets), compose(flip, fork(equality, first, last)))
    pink = mapply(fork(intersection, first, last), pinkc)
    go2 = paint(go, merge(resobj))
    O = fill(go2, SIX, pink)
    return O


def verify_bf89d739(I):
    locs = mapply(toindices, fgpartition(I))
    prs = sfilter(product(locs, locs), compose(flip, fork(equality, first, last)))
    ism = fork(either, fork(equality, compose(first, first), compose(first, last)), fork(equality, compose(last, first), compose(last, last)))
    ab = extract(prs, ism)
    a = first(ab)
    b = last(ab)
    ln1 = connect(a, b)
    rems = remove(a, remove(b, locs))
    fun1 = chain(lbind(extract, ln1), lbind(compose, ism), lbind(rbind, astuple))
    fun = fork(connect, fun1, identity)
    fulll = mapply(fun, rems)
    O = underfill(I, THREE, combine(ln1, fulll))
    return O


def verify_d4c90558(I):
    bgc = mostcolor(I)
    fgp = fgpartition(I)
    objs = sfilter(fgp, fork(equality, delta, compose(backdrop, delta)))
    lc = first(difference(remove(bgc, palette(I)), palette(merge(objs))))
    ff = chain(rbind(colorcount, lc), rbind(toobject, I), delta)
    prdx = order(objs, ff)
    go = canvas(bgc, astuple(size(objs), valmax(objs, ff)))
    itv = interval(ZERO, size(objs), ONE)
    funx = fork(connect, compose(toivec, first), fork(astuple, first, chain(decrement, ff, last)))
    fun = fork(recolor, compose(color, last), funx)
    res = mapply(fun, pair(itv, prdx))
    O = paint(go, res)
    return O


def verify_bf699163(I):
    p = remove(mostcolor(I), palette(I))
    objs = objects(I, T, T, T)
    indic = argmax(p, compose(size, lbind(colorfilter, objs)))
    dlt = delta(ofcolor(I, indic))
    ff = matcher(compose(size, rbind(difference, dlt)), ZERO)
    o = argmax(apply(toindices, objs), ff)
    O = subgrid(o, I)
    return O


def verify_692cd3b6(I):
    objs = totuple(objects(I, F, F, T))
    o1 = first(objs)
    o2 = last(objs)
    h1 = center(delta(o1))
    h2 = center(delta(o2))
    loc1 = center(o1)
    loc2 = center(o2)
    d1 = subtract(h1, loc1)
    d2 = subtract(h2, loc2)
    bgc = mostcolor(I)
    ofc = ofcolor(I, bgc)
    sp1 = add(h1, d1)
    sp2 = add(h2, d2)
    bd = backdrop(insert(sp2, initset(sp1)))
    r1 = insert(h2, initset(h1))
    toco1 = mapply(rbind(shoot, invert(d1)), insert(loc1, ineighbors(loc1)))
    toco2 = mapply(rbind(shoot, invert(d2)), insert(loc2, ineighbors(loc2)))
    toco = combine(toco1, toco2)
    r2 = difference(intersection(bd, ofc), toco)
    go = fill(I, FOUR, combine(r1, r2))
    return go


