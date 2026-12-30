"""Author masks on the FINAL crop. Numbers in vector shapes use the half-size inspection view."""
from pathlib import Path
import cv2
import numpy as np
from effects import W,H
from edgefinish import inside_aa,finish

def image(path,flags=cv2.IMREAD_COLOR):
    path=Path(path)
    a=cv2.imdecode(np.fromfile(path,dtype=np.uint8),flags)
    if a is None or a.dtype!=np.uint8:
        raise ValueError(f'需要可解码的 8 位图片 {path}')
    return a

def plate(path,center=(.5,.5)):
    """Legacy landscape project helper. New projects use framing.shot_frame."""
    from framing import frame,photo
    return frame(photo(path),(W,H),{'center':center},strict=False)[0]

def ramp(x,lo,hi):
    t=np.clip((x-lo)/(hi-lo),0,1)
    return t*t*(3-2*t)

def group(img,spec,root,raw=False):
    H,W=img.shape[:2]
    if isinstance(spec,list):
        if not spec: raise ValueError('空蒙版组合')
        result=group(img,spec[0],root,raw)
        for part in spec[1:]:
            result=np.maximum(result,group(img,part,root,raw))
        return result
    if isinstance(spec,str): spec={'file':spec}
    if not isinstance(spec,dict):
        raise ValueError('蒙版必须为本地文件、对象或列表')
    forms=set(spec)&{'polygon','line','ellipse','file'}
    if len(forms)!=1: raise ValueError('每个蒙版需要一个沿实物绘制的轮廓或灰度文件')
    unknown=set(spec)-forms-{'stroke','intersect','samples','subtract','key','soft','range'}
    if unknown: raise ValueError(f'不支持的蒙版字段 {unknown}')
    a=np.zeros((H,W),np.uint8)
    if 'file' in spec:
        a=image(root/spec['file'],cv2.IMREAD_UNCHANGED)
        if a.shape[:2]!=(H,W):
            raise ValueError(f'蒙版必须与最终 {W}×{H} 画布对齐')
        if a.ndim==3:
            a=a[:,:,3] if a.shape[2]==4 and a[:,:,3].min()<255 else cv2.cvtColor(a,cv2.COLOR_BGR2GRAY)
    elif 'ellipse' in spec:
        x,y,w,h=[round(2*t) for t in spec['ellipse']]
        cv2.ellipse(a,(x,y),(w,h),0,0,360,255,-1,cv2.LINE_AA)
    else:
        pts=np.rint(2*np.array(spec.get('polygon',spec.get('line')),dtype='f')).astype('int32')
        if pts.ndim!=2 or pts.shape[1]!=2 or len(pts)<(3 if 'polygon' in spec else 2):
            raise ValueError('轮廓需要一串 [x,y] 坐标')
        if 'polygon' in spec:
            cv2.fillPoly(a,[pts],255,cv2.LINE_AA)
        else:
            cv2.polylines(a,[pts],False,255,max(1,round(2*spec['stroke'])),cv2.LINE_AA)
    sigma=float(spec.get('soft',0))
    if sigma<0: raise ValueError('羽化半径不能为负')
    k=spec.get('key','shape' if 'file' in spec else 'lamp')
    if k!='shape' or 'range' in spec:
        b,g,r=cv2.split(img.astype('f'))
        top=np.maximum(np.maximum(b,g),r)
        key=np.ones_like(top)
        if k=='lamp':
            local=top-cv2.GaussianBlur(top,(0,0),6)
            key=np.maximum(ramp(top,151,216),ramp(local,7,33)*ramp(top,74,144))
        elif k=='red': key=ramp(r-np.maximum(b,g),20,90)*ramp(r,76,157)
        elif k=='gold': key=ramp(r-b,18,68)*ramp(r,60,148)
        elif k=='blue': key=ramp(b-r,22,65)*ramp(b,72,138)
        elif k=='green': key=ramp(g-r,10,47)*ramp(g-b,9,46)*ramp(g,34,116)
        elif k!='shape': raise ValueError('未知 key '+str(k))
        if 'range' in spec:
            lo,hi=spec['range']
            if hi<=lo: raise ValueError('range 上限需高于下限')
            key*=ramp(top,lo,hi)
        a=np.rint(key*a).astype('uint8')
    if 'intersect' in spec:
        a=cv2.multiply(a,group(img,spec['intersect'],root,True),scale=1/255)
    if 'subtract' in spec:
        a=cv2.multiply(a,255-group(img,spec['subtract'],root,True),scale=1/255)
    if sigma and not raw:a=inside_aa(a,sigma)
    if 'samples' in spec:
        from segment import verify_samples
        q=spec['samples']
        if not isinstance(q,dict) or set(q)-{'inside','outside'} or not (q.get('inside') or q.get('outside')):
            raise ValueError('samples 需要 inside 或 outside 采样点')
        verify_samples(a,q.get('inside',[]),q.get('outside',[]))
    return a

def events(s,img,root):
    H,W=img.shape[:2]
    cache={}
    for t,u,tag,parts in s['events']:
        if parts=='dark': yield t,u,tag,False
        elif parts=='full': yield t,u,tag,None
        else:
            if not isinstance(parts,list) or not parts: raise ValueError('亮区列表为空')
            result=np.zeros((H,W),np.uint8)
            for token in parts:
                if token not in cache:
                    cache[token]=group(img,s['masks'][token],root,raw=True)
                    if np.count_nonzero(cache[token]>32)<10:
                        raise ValueError(f'第 {t} 帧的 {token} 无有效像素，检查坐标、阈值、Alpha 通道')
                result=np.maximum(result,cache[token])
            yield t,u,tag,finish(s,parts,result)
