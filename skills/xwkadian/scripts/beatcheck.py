"""Measure only the revealed subject before text, then recheck the decoded movie."""
import csv, subprocess as sp
import numpy as np
import cv2 as cv
from timing import ONSETS, ACCENTS, BURSTS, issues

def attacks(path,strict=False):
    # Positive spectral change on the actual supplied recording. Independent of video frames.
    y=np.frombuffer(sp.check_output(['ffmpeg','-v','error','-i',str(path),'-vn','-ac','1','-ar','44100','-f','f32le','-']),np.float32)
    if len(y)<425*1470:raise ValueError('原音频有效长度不足')
    blocks=np.lib.stride_tricks.sliding_window_view(np.pad(y,(512,512)),1024)[::88]
    spec=np.log1p(np.abs(np.fft.rfft(blocks*np.hanning(1024),axis=1))[:,5:279]*.78)
    flux=np.maximum(0,np.diff(spec,axis=0)).mean(axis=1)
    peaks=np.flatnonzero((flux[1:-1]>flux[:-2])&(flux[1:-1]>=flux[2:]))+1
    pos=(peaks+.5)*88/1470
    found={}
    strength=[]
    ref=np.percentile(flux,99.5)
    for f in ONSETS:
        k=np.flatnonzero(np.abs(pos-f)<=1)
        if k.size:
            j=k[np.argmax(flux[peaks[k]])]
            if ref>1e-6 and flux[peaks[j]]>=.14*ref:
                found[f]=round(float(pos[j]),3)
                strength.append(flux[peaks[j]]/ref)
    missing=sorted(set(ONSETS)-found.keys())
    if missing:raise ValueError(f'从音轨未检出对应敲击 {missing}，先核对音轨、起点和时间轴')
    if strict and (np.median(strength)<.46 or np.mean([abs(f-t) for f,t in found.items()])>.43):
        raise ValueError("起音分布与预置拍表差异过大")
    print(f'从音轨复测 {len(found)} 处敲击，最大位置差 {max(abs(f-x) for f,x in found.items()):.2f} 帧')
    return found

def mini(a):
    h,w=a.shape[:2]
    factor=360/max(w,h)
    return cv.resize(a,(round(w*factor),round(h*factor)),interpolation=cv.INTER_AREA)

def short(s):
    ev=s['events']
    return sum(isinstance(p,list) for t,u,x,p in ev)<=3 or ev[-1][1]-ev[1][0]<=35

def visible(base,dark,matte):
    delta=cv.absdiff(mini(base),mini(dark)).max(2)
    support=mini(matte)>=100
    ok=support & (delta>=25)
    return ok,delta

def metrics(ok,delta,compact,prev=None):
    # Aggregate all parts that light TOGETHER. No decision based on a bounding box.
    area=100*ok.mean()
    _,_,cc,_=cv.connectedComponentsWithStats(cv.dilate(ok.astype('uint8'),np.ones((3,3),np.uint8)))
    core=100*max(cc[1:,4],default=0)/ok.size
    strength=float(np.where(ok,delta,0).mean())
    risk=[]
    distinct=core>=1.3 and strength>=1.6
    floor=(1.35 if distinct else 2.0) if compact else .70
    if area < floor:risk.append('可见面积太小，合并到大主体')
    if strength < (1.15 if compact else .48):risk.append('局部对比过弱')
    if core < (.60 if compact else .20) and area<5:risk.append('细碎孤点，改选完整结构')
    if prev is not None:
        both=100*np.mean(prev^ok)
        if both<(.95 if compact else .45):risk.append('换区几乎不可见')
    return area,core,strength,risk

class Monitor:
    def __init__(self,folder):
        self.folder=folder
        self.rows=[]
        self.errors=[]

    def sample(self,j,s,f,tag,matte,base,dark):
        if self.j!=j:
            self.j=j
            self.last=None
        if not isinstance(matte,np.ndarray):
            self.last=None
            return
        ok,delta=visible(base,dark,matte)
        compact=short(s)
        a,c,strength,risk=metrics(ok,delta,compact,self.last)
        self.last=ok
        self.rows.append([j,f,tag,'整组优先' if compact else '常规',round(a,3),round(c,3),round(strength,3),'、'.join(risk) or '待目检'])
        if risk:self.errors.append(f'镜{j} 帧{f} {tag} '+'、'.join(risk))
    j=None
    def finish(self):
        with (self.folder/'visibility.csv').open('w',encoding='utf8',newline='') as stream:
            w=csv.writer(stream)
            w.writerow(['镜','帧','动作','分组','有效面积%','邻接后最大块%','对比贡献','检查'])
            w.writerows(self.rows)
        if self.errors:raise ValueError('亮区复查未通过，查看 visibility.csv。'+'。'.join(self.errors[:8]))

def decoded(doc,path,report,visual_only=False):
    from render import verify_original,streams
    from framing import canvas,DEFAULT
    if doc.get('soundtrack')=='custom':raise ValueError('默认拍表审计不适用于其他配乐')
    if not visual_only:verify_original(path)
    video=next(s for s in streams(path) if s['codec_type']=='video')
    if video.get('avg_frame_rate')!='30/1' or abs(float(video.get('start_time',0)))>.001:
        raise ValueError('画面必须是起点为零的 30 fps 时间轴')
    actual={k:k for k in ONSETS} if visual_only else attacks(path)
    w,h=canvas(doc.get('aspect',DEFAULT))
    ratio=360/max(w,h)
    a,b=round(w*ratio),round(h*ratio)
    raw=sp.check_output(['ffmpeg','-v','error','-i',str(path),'-vf',f'scale={a}:{b}:flags=area','-frames:v','426','-pix_fmt','bgr24','-an','-f','rawvideo','-'])
    z=np.frombuffer(raw,np.uint8).reshape(426,b,a,3)
    changes={}
    for f in range(1,len(z)):
        delta=cv.absdiff(z[f-1],z[f]).max(2)
        changes[f]=100*float((delta>=24).mean()),float(np.where(delta>=24,delta,0).mean())
    ev={e[0]:(j,s,e) for j,s in enumerate(doc['scenes'],1) for e in s['events']}
    errors=issues(doc)
    report.parent.mkdir(parents=True,exist_ok=True)
    if report.exists():raise ValueError('请另选尚不存在的审计表路径')
    with report.open('x',encoding='utf8',newline='') as stream:
        out=csv.writer(stream)
        out.writerow(['敲击帧','拍表目标帧' if visual_only else '音轨实测帧','类型','镜号','画面帧','画面减拍表帧' if visual_only else '画面减音轨帧','动作','可见变化%','对比贡献','检查'])
        for f in ONSETS:
            k=min(ev,key=lambda i:abs(i-f))
            j,s,e=ev[k]
            run=any(f in r for r in BURSTS)
            tag='连击' if run else '重音' if f in ACCENTS else '一般'
            if abs(k-f)>1:
                out.writerow([f,actual[f],tag,'','','','','','','漏拍'])
                continue
            area,power=changes[k]
            gap=round(k-actual[f],3)
            need=1.15 if short(s) else .52
            why='变化太弱' if area<need or power<.42 else '偏拍' if abs(gap)>1.1 else ''
            if why:errors.append(f'镜 {j} 第 {k} 帧{why}')
            out.writerow([f,actual[f],tag,j,k,gap,e[2],round(area,3),round(power,3),why or '通过'])
    if errors:raise ValueError('音画核对未过，查看逐拍表。'+'。'.join(errors[:12]))
    print('画面与拍表核对通过，未核验声音。' if visual_only else '通过音画核对。请继续带声查看各段和成片最后一次全亮。')
