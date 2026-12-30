"""Time-coded video scouting, beat-locked trimming and frame-specific mask geometry."""
from pathlib import Path
import json,math,subprocess as sp
from contextlib import closing
import cv2
import numpy as np
from framing import thumbnail,check_bounds

FORMATS={'.mp4','.mov','.mkv','.m4v','.avi','.webm','.mts','.m2ts','.mpg','.mpeg','.ts','.3gp'}
def is_movie(path):return Path(path).suffix.lower() in FORMATS

def info(path):
    j=json.loads(sp.check_output(['ffprobe','-v','error','-show_streams','-show_format','-of','json',str(path)]))
    stream=next((s for s in j['streams'] if s['codec_type']=='video' and not s.get('disposition',{}).get('attached_pic')),None)
    if not stream:raise ValueError('无可用视频轨')
    length=float(stream.get('duration') or j.get('format',{}).get('duration',0))
    if not math.isfinite(length) or length<=0:raise ValueError('视频时长未知，先规范封装再选段')
    if stream.get('sample_aspect_ratio','1:1') not in ('1:1','N/A','0:1'):
        raise ValueError('请先转为显示比例正确的方形像素视频')
    return length,stream

def args(path,at):
    return ['ffmpeg','-nostdin','-v','error','-ss',f'{at:.9f}','-i',str(path),'-map','0:V:0','-an','-sn','-dn']

def still(path,at):
    data=sp.check_output([*args(path,at),'-frames:v','1','-c:v','png','-f','image2pipe','-'])
    if not data:raise ValueError(f'{path} 在 {at:.3f} 秒没有可解码画面')
    return cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)

def clock(seconds):
    ms=round(seconds*1000)
    return f'{ms//60000:02}:{ms//1000%60:02}.{ms%1000:03}'

def overview(path,out,prefix,start=0,stop=None,rate=None):
    duration,stream=info(path)
    if stop is None:stop=duration
    if not 0<=start<stop<=duration+.0001:raise ValueError('视频观察区间越界')
    span=stop-start
    if rate is None:rate=min(3,max(.2,48/span))
    if not 0<rate<=60:raise ValueError('观察帧率需在 0 到 60 之间')
    if rate*span>12000:raise ValueError('文件较长，请分时间段用 watch 查看')
    out.mkdir(exist_ok=True,parents=True)
    batch=[]
    def save(page):
        while len(batch)%4:batch.append(np.zeros_like(batch[0]))
        sheet=np.vstack([np.hstack(batch[j:j+4]) for j in range(0,len(batch),4)])
        cv2.imencode('.jpg',sheet,[1,93])[1].tofile(out/f'{prefix}-{page:03}.jpg')
        batch.clear()
    # Use timestamps, not frame-number arithmetic on a potentially variable-rate phone video.
    count=max(1,math.ceil(span*rate-1e-6))
    filters=f'fps={rate:.9f}:round=near,scale=320:202:force_original_aspect_ratio=decrease,pad=320:202:(ow-iw)/2:(oh-ih)/2,setsar=1'
    cmd=[*args(path,start),'-vf',filters,'-frames:v',str(count),'-pix_fmt','bgr24','-f','rawvideo','-']
    i=0
    with sp.Popen(cmd,stdout=sp.PIPE) as proc:
        while True:
            buf=proc.stdout.read(320*202*3)
            if not buf:break
            tile=np.frombuffer(buf,np.uint8).reshape(202,320,3)
            tile=cv2.copyMakeBorder(tile,0,23,0,0,cv2.BORDER_CONSTANT,value=(24,20,18))
            cv2.putText(tile,clock(start+i/rate),(10,219),0,.52,(196,218,245),1,cv2.LINE_AA)
            batch.append(tile)
            i+=1
            if len(batch)==16:save(i//16)
        if proc.wait():raise ValueError(f'时间联系表解码失败 {path}')
    if i==0:
        tile=thumbnail(still(path,start),(320,202))
        batch.append(cv2.copyMakeBorder(tile,0,23,0,0,cv2.BORDER_CONSTANT))
        i=1
    if batch:save((i+15)//16)
    return duration,stream.get('avg_frame_rate','?'),i

def window(row,s,duration):
    ev=s['events']
    start,end=ev[0][0],ev[-1][1]
    n=end-start
    peak=row.get('peak_sec')
    at=row.get('in_sec')
    if (at is None)==(peak is None):
        raise ValueError('视频必须择一提供 in_sec 或 peak_sec，不能默认从原片开头播放')
    if peak is not None:
        hit=row.get('hit_frame')
        if hit is None:hit=ev[-1][0]-start
        if type(hit)!=int or hit not in [e[0]-start for e in ev if e[3]!='dark']:
            raise ValueError('hit_frame 需为镜内非暗场的动作起始帧')
        at=float(peak)-hit/30
    else:
        hit=None
        at=float(at)
    stop=at+n/30
    if not math.isfinite(at) or at< -1e-7 or stop>duration+.001:
        raise ValueError(f'选段 {at:.3f}–{stop:.3f}s 超过原片 {duration:.3f}s，换入点或改分镜，不补帧')
    at=max(0,at)
    if row.get('motion') not in ('locked','tracked'):
        raise ValueError('视频需注明 locked 固定轮廓或 tracked 跟踪轮廓')
    if not row.get('action','').strip() or not row.get('protect'):
        raise ValueError('视频需说明动作及选段理由，protect 须覆盖整段运动与所有亮区')
    return dict(in_sec=at,out_sec=stop,frames=n,peak_sec=peak,hit_frame=hit,motion=row['motion'],action=row['action'])

def trim(path,target,meta,bounds,size):
    x,y,w,h=bounds
    W,H=size
    filters=f'fps=30,format=yuv444p,crop={w}:{h}:{x}:{y}:exact=1,scale={W}:{H}:flags=lanczos,setsar=1,format=yuv420p'
    sp.run([*args(path,meta['in_sec']),'-frames:v',str(meta['frames']),'-vf',filters,
            '-c:v','libx264','-preset','veryfast','-crf','12','-map_metadata','-1','-n',str(target)],check=True)
    length,stream=info(target)
    if ((stream['width'],stream['height'])!=size or int(stream.get('nb_frames',0))!=meta['frames']
        or abs(length-meta['frames']/30)>.002 or stream.get('avg_frame_rate')!='30/1'):
        raise ValueError('截取后帧数或画幅不符，检查源片末尾、旋转信息和时间戳')
    n=meta['frames']
    samples=[]
    positions=sorted({0,n//2,n-1,meta.get('hit_frame') or 0})
    with closing(decode(target,size,n)) as frames:
        for i,a in enumerate(frames):
            if i in positions:samples.append((i,a))
    return samples

def decode(path,size,n):
    cap=cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened() or abs(cap.get(cv2.CAP_PROP_FPS)-30)>.001:
            raise ValueError(f'视频需使用已按拍截好的 30 fps 片段 {path}')
        for i in range(n):
            ok,a=cap.read()
            if not ok or (a.shape[1],a.shape[0])!=size:raise ValueError(f'片段第 {i} 帧缺失或尺寸不一致')
            yield a
        if cap.read()[0]:raise ValueError('片段长于镜头时槽，请重新截取')
    finally:cap.release()

def tracked(spec):
    if isinstance(spec,list):return any(tracked(x) for x in spec)
    return isinstance(spec,dict) and ('track' in spec or 'sequence' in spec or any(tracked(spec.get(k)) for k in ('intersect','subtract')))

def at_frame(spec,i):
    if isinstance(spec,list):return [at_frame(x,i) for x in spec]
    if not isinstance(spec,dict):return spec
    item=spec.copy()
    for key in ('subtract','intersect'):
        if key in item:item[key]=at_frame(item[key],i)
    if 'samples_by_frame' in item:
        probes=item.pop('samples_by_frame')
        if str(i) in probes:item['samples']=probes[str(i)]
    if 'sequence' in item:
        name=item.pop('sequence')
        if '{i' not in name:raise ValueError('逐帧蒙版路径须包含镜内帧号 {i:04d}')
        item['file']=name.format(i=i)
    if 'track' not in item:return item
    mode=item.pop('track')
    keys=item.pop('frames')
    ids=[k for k,_ in keys]
    if (mode not in ('ellipse','line','polygon') or len(keys)<2 or
        any(type(k)!=int or k<0 for k in ids) or ids!=sorted(set(ids)) or i<ids[0] or i>ids[-1]):
        raise ValueError(f'第 {i} 帧超出有效跟踪区间，或关键帧未按镜内帧号递增')
    for (p,left),(q,right) in zip(keys,keys[1:]):
        if p<=i<=q:
            a,b=np.asarray(left,float),np.asarray(right,float)
            if a.shape!=b.shape or not np.isfinite([a,b]).all():raise ValueError('跟踪轮廓点数、顺序和坐标需对应')
            item[mode]=(a+(b-a)*((i-p)/(q-p))).tolist()
            break
    return item

def video_matte(s,img,root,i,parts):
    from masks import group,finish
    if parts=='dark':return False
    if parts=='full':return None
    result=np.zeros(img.shape[:2],np.uint8)
    for token in parts:
        area=group(img,at_frame(s['masks'][token],i),root,raw=True)
        if np.count_nonzero(area>32)<10:raise ValueError(f'镜内 {i} 帧亮区 {token} 丢失，请修正跟踪或遮挡')
        result=np.maximum(area,result)
    return finish(s,parts,result)

def assert_clip(s,n):
    m=s['clip']
    if (m['frames']!=n or abs(m['out_sec']-m['in_sec']-n/30)>.0001 or m['in_sec']<0):
        raise ValueError('视频与音乐时槽已改变，须重新截取')
    start=s['events'][0][0]
    if m.get('hit_frame') is not None and m['hit_frame'] not in [t-start for t,u,tag,v in s['events'] if v!='dark']:
        raise ValueError('动作锚点已不在亮起拍，请重新对齐')
    moving=m['motion']=='tracked'
    used={k for _,_,_,v in s['events'] if isinstance(v,list) for k in v}
    if moving and not any(tracked(s['masks'][k]) for k in used):
        raise ValueError('移动主体需要跟踪关键帧或逐帧蒙版')
    check_bounds(s.get('protect'),s['camera'])
