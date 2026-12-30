"""Preflight mask quality on native pixels. Warnings target review, not proof of object identity."""
import csv
import cv2 as cv
import numpy as np

def stair_candidates(alpha):
    """Find sudden 3-12 px jumps within otherwise shallow exterior runs. Review, never auto-round."""
    hits=[]
    for along,img in enumerate((alpha,alpha.T)):
        h,w=img.shape
        if h<12 or w<24:continue
        filled=img>=128
        for flip in (0,1):
            a=filled[::-1] if flip else filled
            y=a.argmax(0)
            delta=np.abs(np.diff(y))
            ids=np.flatnonzero((delta>=3)&(delta<=12))
            ids=ids[(ids>=6)&(ids<w-7)]
            if not ids.size:continue
            left=y[ids[:,None]+np.arange(-6,1)]
            right=y[ids[:,None]+np.arange(1,8)]
            solid=(left.min(1)>0)&(right.min(1)>0)
            ok=solid&(np.ptp(left,axis=1)<=4)&(np.ptp(right,axis=1)<=4)
            # Require two solid shelves. Holes, speckles and fading mist are not plateaus.
            b=img[::-1] if flip else img
            ids=ids[ok]
            side=ids[:,None]+np.arange(-3,5)
            row=y[side]
            valid=(row.min(1)>3)&(row.max(1)<h-6)
            side,row=side[valid],row[valid]
            blocks=(b[row+4,side].min(1)>190)&(b[row-3,side].max(1)<56)
            for x in ids[valid][blocks]:
                v=(y[x]+y[x+1])//2
                if flip:v=h-1-v
                point=(int(v),int(x)) if along else (int(x),int(v))
                hits.append((int(delta[x]),*point))
    return sorted(hits,reverse=True)

def inspect_edges(img,alpha):
    H,W=alpha.shape
    shape=(alpha>=100).astype('uint8')
    if not shape.any():
        shape=(alpha>30).astype('uint8')
    if not shape.any():raise ValueError('没有有效亮区')
    # Sample only visible boundaries, ignoring the outside of the canvas.
    rim=(shape-cv.erode(shape,np.ones((3,3),np.uint8))).astype(bool)
    rim[:2]=rim[-2:]=False
    rim[:,:2]=rim[:,-2:]=False
    # A true colour boundary may be weak in luminance. Check all three channels.
    src=cv.GaussianBlur(img,(5,5),.96)
    evidence=cv.Canny(src,24,52,L2gradient=True)
    near=cv.dilate(evidence,cv.getStructuringElement(cv.MORPH_ELLIPSE,(7,7)))
    loose=rim & (near==0)
    count,_,stats,_=cv.connectedComponentsWithStats(shape,8)
    area=max(1,np.count_nonzero(shape))
    tiny=int(stats[1:,4][stats[1:,4]<=20].sum())
    nb,labels,blocks,_=cv.connectedComponentsWithStats(cv.dilate(loose.astype('uint8'),np.ones((3,3),np.uint8)),8)
    longest=0
    if nb>1:
        k=1+np.argmax(blocks[1:,2:4].max(axis=1))
        longest=int(max(blocks[k,2:4]))
        if longest>=18:
            indices=np.argwhere((labels==k)&loose)
            y,x=indices[len(indices)//2]
    if longest<18:
        indices=np.argwhere(rim)
        if not len(indices):raise ValueError('局部蒙版铺满整幅，无法辨认有效轮廓')
        y,x=indices[len(indices)//2]
    risk=[]
    if longest>=max(26,.032*min(H,W)):risk.append('存在缺乏原图边缘支持的长轮廓')
    if area>W*H*.78:risk.append('局部接近全亮')
    if tiny/area>.035:risk.append('零碎亮点多')
    if area<.0009*H*W:risk.append('检查小屏可读性')
    return (int(x),int(y),longest,count-1,round(100*tiny/area,3),round(100*loose.sum()/max(1,rim.sum()),2),'、'.join(risk) or '仍需目检'),rim,loose

def review(out,j,frame,img,alpha,lit,tag):
    info,rim,loose=inspect_edges(img,alpha)
    x,y=info[:2]
    folder=out/'edges'
    folder.mkdir(exist_ok=True)
    stem=f'{j:02}-{frame:04}'
    overlay=img.copy()
    overlay[rim]=(90,255,70)
    overlay[loose]=(30,55,255)
    H,W=alpha.shape
    x=max(0,min(W-256,x-128))
    y=max(0,min(H-256,y-128))
    pieces=[]
    for a in (img,overlay,cv.cvtColor(alpha,cv.COLOR_GRAY2BGR),lit):
        pieces.append(cv.resize(a[y:y+256,x:x+256],(512,512),interpolation=cv.INTER_NEAREST))
    cv.imencode('.png',np.hstack(pieces),[cv.IMWRITE_PNG_COMPRESSION,2])[1].tofile(folder/(stem+'-detail.png'))
    # Original pixel resolution, for looking beyond the automated focus point.
    cv.imencode('.jpg',np.hstack((overlay,lit)),[cv.IMWRITE_JPEG_QUALITY,96])[1].tofile(folder/(stem+'-full.jpg'))
    steps=stair_candidates(alpha)
    jump,sx,sy=steps[0] if steps else (0,'','')
    if jump:
        x0=max(0,min(W-256,sx-128))
        y0=max(0,min(H-128,sy-64))
        parts=[a[y0:y0+128,x0:x0+256] for a in (img,cv.cvtColor(alpha,cv.COLOR_GRAY2BGR),lit)]
        cv.imencode('.png',np.vstack(parts),[cv.IMWRITE_PNG_COMPRESSION,3])[1].tofile(folder/(stem+'-step.png'))
    if jump>=5 or len(steps)>=6:print('复看连续轮廓',stem,'疑似台阶',len(steps),'处，最大',jump,'px',flush=True)
    report=out/'edges.csv'
    first=not report.exists()
    with report.open('a',newline='',encoding='utf8') as stream:
        wr=csv.writer(stream)
        if first:wr.writerow(['镜头','帧','状态','检查点x','检查点y','离边跨度px','连通块','微小块占比%','轮廓待核%','复查事项','疑似台阶数','最大跳变px','跳变x','跳变y','预览编号'])
        wr.writerow([j,frame,tag,*info,len(steps),jump,sx,sy,stem])
    if info[-1]!='仍需目检':print('复看',stem,info[-1],flush=True)
