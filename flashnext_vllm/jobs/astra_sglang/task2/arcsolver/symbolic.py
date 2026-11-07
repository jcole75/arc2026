"""Small generic CPU search for cheap exact rules; never uses task identifiers.

Each spatial/object operator may be composed with a color map learned jointly
from ALL demonstrations. A candidate is retained only on exact training fit.
"""
from __future__ import annotations

from collections import Counter
import itertools
import json
import time

import numpy as np
from scipy import ndimage

from .grids import valid_grid


def orient(a,k):
    return np.rot90(a,k%4) if k<4 else np.rot90(a.T,k%4)


def crop(a,bg):
    y,x=np.where(a!=bg)
    return a[min(y):max(y)+1,min(x):max(x)+1] if len(y) else a


def objects(a,bg,diagonal,same):
    structure=np.ones((3,3),int) if diagonal else ndimage.generate_binary_structure(2,1)
    answer=[]
    masks=[a==c for c in np.unique(a) if c!=bg] if same else [a!=bg]
    for mask in masks:
        labels,n=ndimage.label(mask,structure)
        for k in range(1,n+1):
            yy,xx=np.where(labels==k)
            r0,c0,r1,c1=int(min(yy)),int(min(xx)),int(max(yy))+1,int(max(xx))+1
            g=np.full((r1-r0,c1-c0),bg,dtype=int);g[yy-r0,xx-c0]=a[yy,xx]
            answer.append((len(yy),r0,c0,r1,c1,g,yy,xx))
    return answer


def apply(a,recipe):
    op,p=recipe
    bg=int(Counter(a.flat).most_common(1)[0][0]) if p.get('bg')=='mode' else p.get('bg',0)
    if op=='orient':return orient(a,p['k'])
    if op=='crop':return orient(crop(a,bg),p['k'])
    if op=='scale':return np.repeat(np.repeat(orient(a,p['k']),p['y'],0),p['x'],1)
    if op=='tile':return np.tile(orient(a,p['k']),(p['y'],p['x']))
    if op=='downsample':return orient(a,p['k'])[p['oy']::p['y'],p['ox']::p['x']]
    if op=='compress':
        out=a[np.r_[True,np.any(a[1:]!=a[:-1],axis=1)]]
        return out[:,np.r_[True,np.any(out[:,1:]!=out[:,:-1],axis=0)]]
    if op=='remove_lines':
        rows=~np.all(a==p['c'],axis=1);cols=~np.all(a==p['c'],axis=0)
        return a[rows][:,cols]
    if op=='object':
        obs=objects(a,bg,p['diag'],p['same'])
        if not obs:return a
        key={'size':lambda o:o[0], 'area':lambda o:(o[3]-o[1])*(o[4]-o[2]),
             'color':lambda o:int(np.max(o[5])), 'top':lambda o:o[1], 'left':lambda o:o[2]}[p['key']]
        chosen=sorted(obs,key=key,reverse=p['reverse'])[0]
        if p['mask']:
            out=np.full_like(a,bg);out[chosen[6],chosen[7]]=a[chosen[6],chosen[7]]
        else:out=chosen[5]
        return orient(out,p.get('k',0))
    if op=='holes':
        out=a.copy()
        for c in np.unique(a):
            if c==bg:continue
            mask=ndimage.binary_fill_holes(a==c)&(a==bg)
            out[mask]=c if p['fill']=='same' else p['fill']
        return out
    if op=='boxes':
        out=a.copy()
        for c in np.unique(a):
            if c==bg:continue
            yy,xx=np.where(a==c)
            area=out[min(yy):max(yy)+1,min(xx):max(xx)+1]
            area[area==bg]=c
        return out
    if op=='gravity':
        a=orient(a,p['k']);out=np.full_like(a,bg)
        for j in range(a.shape[1]):
            vals=a[:,j][a[:,j]!=bg]
            if len(vals):out[-len(vals):,j]=vals
        # Orientations are only rotations in this family.
        return np.rot90(out,(-p['k'])%4)
    if op=='connect':
        out=a.copy()
        for c in np.unique(a):
            if c==bg:continue
            for r in range(a.shape[0]):
                xx=np.where(a[r]==c)[0]
                if len(xx)>1 and p['axis'] in ('row','both'):out[r,min(xx):max(xx)+1]=c
            for j in range(a.shape[1]):
                yy=np.where(a[:,j]==c)[0]
                if len(yy)>1 and p['axis'] in ('col','both'):out[min(yy):max(yy)+1,j]=c
        if p.get('only_bg'):out[a!=bg]=a[a!=bg]
        return out
    if op=='symmetry':
        other=orient(a,p['k'])
        if other.shape!=a.shape:return a
        out=a.copy();mask=out==bg;out[mask]=other[mask];return out
    if op=='kron':
        mask=a!=bg if p['c']=='foreground' else a==p['c']
        out=np.full((a.shape[0]**2,a.shape[1]**2),bg,dtype=int)
        for r,c in zip(*np.where(mask)):out[r*a.shape[0]:(r+1)*a.shape[0],c*a.shape[1]:(c+1)*a.shape[1]]=a
        return out
    raise ValueError(op)


def recipes(task):
    xs=[np.array(p['input']) for p in task['train']]
    ys=[np.array(p['output']) for p in task['train']]
    for k in range(8):yield 'orient',{'k':k}
    yield 'compress',{}
    for c in range(10):yield 'remove_lines',{'c':c}
    for bg in [0,'mode',*range(1,10)]:
        for k in range(8):yield 'crop',{'bg':bg,'k':k}
    for k in range(8):
        a=orient(xs[0],k);b=ys[0]
        if b.shape[0]%a.shape[0]==0 and b.shape[1]%a.shape[1]==0:
            sy,sx=b.shape[0]//a.shape[0],b.shape[1]//a.shape[1]
            if 1<=sy<=10 and 1<=sx<=10:
                yield 'scale',{'k':k,'y':sy,'x':sx}
                yield 'tile',{'k':k,'y':sy,'x':sx}
        if a.shape[0]%b.shape[0]==0 and a.shape[1]%b.shape[1]==0:
            sy,sx=a.shape[0]//b.shape[0],a.shape[1]//b.shape[1]
            if 1<=sy<=8 and 1<=sx<=8:
                for oy,ox in itertools.product(range(sy),range(sx)):
                    yield 'downsample',{'k':k,'y':sy,'x':sx,'oy':oy,'ox':ox}
    for bg in (0,'mode'):
        for diag,same,key,reverse,mask in itertools.product((False,True),(False,True),('size','area','color','top','left'),(False,True),(False,True)):
            yield 'object',{'bg':bg,'diag':diag,'same':same,'key':key,'reverse':reverse,'mask':mask}
        for fill in ['same',*range(10)]:yield 'holes',{'bg':bg,'fill':fill}
        yield 'boxes',{'bg':bg}
        for k in range(4):yield 'gravity',{'bg':bg,'k':k}
        for axis,only_bg in itertools.product(('row','col','both'),(False,True)):
            yield 'connect',{'bg':bg,'axis':axis,'only_bg':only_bg}
        for k in range(1,8):yield 'symmetry',{'bg':bg,'k':k}
        if all(a.shape[0]**2==b.shape[0] and a.shape[1]**2==b.shape[1] for a,b in zip(xs,ys)):
            for c in ['foreground',*range(10)]:yield 'kron',{'bg':bg,'c':c}


def solve(task,seconds=3.0):
    start=time.monotonic();deadline=start+seconds
    xs=[np.array(p['input']) for p in task['train']]
    ys=[np.array(p['output']) for p in task['train']]
    tx=[np.array(p['input']) for p in task['test']]
    candidates=[];seen=set();tested=0
    for recipe in recipes(task):
        if time.monotonic()>deadline:break
        tested+=1
        try:
            mapping={};valid=True
            for a,b in zip(xs,ys):
                out=apply(a,recipe)
                if out.shape!=b.shape:valid=False;break
                for c in np.unique(out):
                    vals=np.unique(b[out==c])
                    if len(vals)!=1 or (int(c) in mapping and mapping[int(c)]!=int(vals[0])):
                        valid=False;break
                    mapping[int(c)]=int(vals[0])
                if not valid:break
            if not valid:continue
            outputs=[]
            for a in tx:
                out=apply(a,recipe)
                g=np.array([[mapping.get(int(v),int(v)) for v in row] for row in out]).tolist()
                if not valid_grid(g):valid=False;break
                outputs.append(g)
            if not valid:continue
            key=json.dumps(outputs)
            if key in seen:continue
            seen.add(key)
            candidates.append(dict(code=json.dumps({'operator':recipe,'color_map':mapping},sort_keys=True),
                                   n_ok=len(xs),cell_score=1.0,test=outputs,symbolic=True))
        except (ValueError,IndexError,TypeError,OverflowError):
            continue
    return dict(seed=-1,status='symbolic',candidates=candidates,tokens=0,seconds=time.monotonic()-start,operators_tested=tested)
