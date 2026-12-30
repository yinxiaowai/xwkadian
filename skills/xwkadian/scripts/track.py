"""Bidirectional mask propagation between manually verified visible keyframes. Offline CPU, 30 fps."""
import argparse,csv,json
from pathlib import Path
import cv2 as cv
import numpy as np
from segment import refine,verify_samples
from masks import image

def load_anchor(entry,root,shape):
    matte=image(root/entry['file'],cv.IMREAD_GRAYSCALE)
    if matte.shape!=shape:raise ValueError('关键帧需要和片段等大的灰度蒙版')
    if not entry.get('inside') or not entry.get('outside'):raise ValueError('关键帧缺少独立前景或背景验收点')
    verify_samples(matte,entry['inside'],entry['outside'])
    return matte

def warp(previous,current,alpha,band):
    """Backwards sampling on the current grid avoids forward splat holes."""
    h,w=alpha.shape
    x,y,r,b=cv.boundingRect((alpha>40).astype('uint8'))
    if not r:raise ValueError('目标已丢失')
    margin=max(64,int(.25*max(r,b)))
    roi=np.s_[max(0,y-margin):min(y+b+margin,h),max(0,x-margin):min(x+r+margin,w)]
    one=cv.cvtColor(previous[roi],cv.COLOR_BGR2GRAY)
    two=cv.cvtColor(current[roi],cv.COLOR_BGR2GRAY)
    flow=cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)
    motion=flow.calc(two,one,None)
    yy,xx=np.indices(one.shape,dtype='f')
    a=cv.remap(alpha[roi],xx+motion[:,:,0],yy+motion[:,:,1],cv.INTER_LINEAR,borderMode=cv.BORDER_CONSTANT)
    out=np.zeros_like(alpha)
    out[roi]=refine(current[roi],a,band)
    return out

def span(frames,left,right,band=3,limit=.78):
    if len(frames)<2:raise ValueError('需要一对关键帧')
    if not 0<limit<=1:raise ValueError('错误的重合率')
    last=len(frames)-1
    forward=[left]
    for i in range(1,last):forward.append(warp(frames[i-1],frames[i],forward[-1],band))
    back=right
    result=[]
    for i in range(last-1,0,-1):
        back=warp(frames[i+1],frames[i],back,band)
        a,b=forward[i],back
        x,y=a>100,b>100
        iou=np.count_nonzero(x&y)/max(1,np.count_nonzero(x|y))
        if iou<limit:raise ValueError(f'区间第 +{i} 帧双向重合率 {iou:.3f}，须补关键帧或重新分割')
        # Use a single coherent prediction. Do not crossfade two displaced silhouettes.
        chosen=a if i*2<=last else b
        result.append((i,chosen,iou))
    return result[::-1]

def run(clip,config,out):
    spec=json.loads(config.read_text('utf-8-sig'))
    keys={int(k):v for k,v in spec['anchors'].items()}
    marks=sorted(keys)
    if len(marks)<2 or marks[0]<0:raise ValueError('每段至少给出起点与终点两个可见关键帧')
    interval=int(spec.get('max_gap',6))
    if not 1<=interval<=12:raise ValueError('可用间隔为 1～12 帧，长段拆成多个区间')
    if any(q-p>interval for p,q in zip(marks,marks[1:])):raise ValueError('关键帧间隔过长，需加密或逐帧提取')
    if out.exists() and any(out.iterdir()):raise ValueError('使用空的输出目录')
    out.mkdir(exist_ok=True,parents=True)
    cap=cv.VideoCapture(str(clip))
    rows=[]
    def write(i,alpha,score):
        s=spec.get('samples_by_frame',{}).get(str(i),{})
        verify_samples(alpha,s.get('inside',[]),s.get('outside',[]))
        cv.imencode('.png',alpha)[1].tofile(out/f'{i:04d}.png')
        rows.append([i,score,int(np.count_nonzero(alpha>100))])
    try:
        if not cap.isOpened() or abs(cap.get(cv.CAP_PROP_FPS)-30)>.001:raise ValueError('仅输入已经裁好并截取的 30 fps 片段')
        block=[]
        first=None
        for idx in range(marks[-1]+1):
            ok,im=cap.read()
            if not ok:raise ValueError(f'镜内第 {idx} 帧不存在')
            if idx<marks[0]:continue
            block.append(im)
            if idx not in keys:continue
            last=load_anchor(keys[idx],config.parent,im.shape[:2])
            if first is not None:
                try:results=span(block,first,last,spec.get('band',3),spec.get('min_iou',.78))
                except ValueError as e:raise ValueError(f'关键帧 {start}～{idx}，{e}') from e
                for j,a,c in results:write(start+j,a,round(float(c),4))
            write(idx,last,'关键帧')
            first,start,block=last,idx,[im]
    finally:cap.release()
    with (out/'track.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.writer(f)
        w.writerow(['镜内帧','双向重合率','目标面积'])
        w.writerows(rows)
    print('已输出',len(rows),'张逐帧蒙版。复查局部漂移与遮挡，确认后接入 sequence。')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('clip','config','output'):p.add_argument(name,type=Path)
    opt=p.parse_args()
    run(opt.clip,opt.config,opt.output)
