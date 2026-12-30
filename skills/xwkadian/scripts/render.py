"""Render a shot score to a fully verified 30 fps edit. All files referenced by the score are local."""
import csv,json,tempfile,subprocess as sp
from pathlib import Path
import cv2
import numpy as np
from effects import lowlight,zoom,composite
from framing import shot_frame,canvas,DEFAULT
from masks import events
import clips
from contextlib import closing
from layout import label,place
from offline import endcard
from plan import validate,capacity

from audio_source import (streams,
                          packet_signature, verify_original)
ORIGINAL_FRAMES=426

cv2.setNumThreads(5)
ENC=['-c:v','libx264','-crf','14','-preset','fast','-g','30','-color_range','tv','-colorspace','bt709','-color_trc','bt709','-color_primaries','bt709','-video_track_timescale','15360']
SCALE='scale=in_range=full:out_range=limited:out_color_matrix=bt709,format=yuv420p'
def ff(*args):
    return sp.run(['ffmpeg','-nostdin','-v','error','-y',*args],check=True)
def streams(p):
    return json.loads(sp.check_output(['ffprobe','-v','error','-show_streams','-of','json',str(p)]))['streams']

def frames(doc,root,save,inspect):
    aspect=doc.get('aspect',DEFAULT)
    W,H=canvas(aspect)
    scale=384/max(W,H)
    from beatcheck import Monitor
    monitor=Monitor(save)
    rows=[]
    for j,s in enumerate(doc['scenes'],1):
        start,end=s['events'][0][0],s['events'][-1][1]
        reveal=s['events'][-1][0]
        movie='video' in s
        if movie:
            if 'image' in s or 'clip' not in s:raise ValueError('每镜只能指定一张图或一个已取段的视频')
            clips.assert_clip(s,end-start)
            source=clips.decode(root/s['video'],(W,H),end-start)
        else:
            img=shot_frame(root,s,aspect,strict='aspect' in doc)
            dark=lowlight(img)
            source=events(s,img,root)
        previews=[]
        prev=None
        switched=False
        mark=None
        with closing(source):
            for t,u,tag,parts in s['events']:
                mid=(t+u-1)//2
                inspect_at={t,mid,u-1} if movie else {mid}
                if not movie:
                    _,_,_,matte=next(source)
                    base,hit=(dark,dark) if matte is False else composite(img,dark,matte)
                    if matte is not None and matte is not False:
                        if prev is not None:
                            off=np.count_nonzero(cv2.subtract(prev,matte)>45)
                            on=np.count_nonzero(cv2.subtract(matte,prev)>45)
                            if min(on,off)>=10:switched=True
                            if max(on,off)<10:print(f'检查重复亮区，镜头 {j} 第 {t} 帧')
                        prev=matte
                    if t==start:mark=label(s,root,img,doc['style'])
                counts=[]
                for f in (range(t,u) if movie or not inspect else [mid]):
                    if movie:
                        img=next(source)
                        if f==start:mark=label(s,root,img,doc['style'])
                        matte=clips.video_matte(s,img,root,f-start,parts)
                        if inspect and f not in inspect_at:continue
                        dark=lowlight(img)
                        base,hit=(dark,dark) if matte is False else composite(img,dark,matte)
                    if (movie and (f==t or f==mid or f==u-1)) or (not movie and (inspect or f==t)):
                        # Measure the composited subject without captions or the one-frame flash.
                        if not movie or f==t:monitor.sample(j,s,f if movie else t,tag,matte,base,dark)
                        elif isinstance(matte,np.ndarray):
                            state=monitor.last
                            monitor.last=None
                            monitor.sample(j,s,f,tag,matte,base,dark)
                            monitor.last=state
                    if inspect and isinstance(matte,np.ndarray):
                        from edgecheck import review
                        review(save,j,f,img,matte,hit,tag)
                    count=0 if matte is False else W*H if matte is None else np.count_nonzero(matte>40)
                    counts.append(count)
                    buf=hit if f==t else base
                    z=zoom(buf,s['camera'],f,start,end)
                    a=place(z.copy() if z is buf and mark else z,mark,s.get('label_at',t),reveal,f)
                    if f in inspect_at:
                        mini=cv2.resize(a,(round(W*scale),round(H*scale)),interpolation=cv2.INTER_AREA)
                        mini=cv2.copyMakeBorder(mini,0,22,0,0,cv2.BORDER_CONSTANT,value=(20,20,20))
                        title=f'{f:04}   +{f-start:03}' if movie else f'{t:04}-{u-1:04}'
                        cv2.putText(mini,title,(9,mini.shape[0]-6),cv2.FONT_HERSHEY_SIMPLEX,.44,(220,213,185),1,cv2.LINE_AA)
                        previews.append(mini)
                    if not inspect:yield a
                rows.append((j,t,u,round(t/30,4),round(u/30,4),tag,round(100*sum(counts)/len(counts)/W/H,4)))
            if movie and next(source,None) is not None:raise ValueError('片段帧数超出音乐时槽')
        if not movie and not switched:raise ValueError(f'镜头 {j} 的实际像素没有发生可见亮灭交接，核对蒙版内容或改排拍子')
        cols=min(4,len(previews))
        previews.extend([np.zeros_like(previews[0])]*(-len(previews)%cols))
        board=np.vstack([np.hstack(previews[i:i+cols]) for i in range(0,len(previews),cols)])
        cv2.imencode('.jpg',board,[1,94])[1].tofile(save/f'shot-{j:02}.jpg')
        print(f'{j:02}   {start:04}..{end-1:04}   {len(s["events"])} 段',flush=True)
    if doc.get('ending'):
        rows.append(('片尾',end,end+30,round(end/30,4),round(end/30+1,4),doc['ending']['title'],0))
    with (save/'cues.csv').open('w',encoding='utf8',newline='') as file:
        w=csv.writer(file)
        w.writerow(['镜头','首帧','结束帧（不含）','开始秒','结束秒（不含）','本拍内容','亮区覆盖百分比'])
        w.writerows(rows)
    monitor.finish()

def verify(path,count,ending,audio,size=(1920,1080)):
    ss=streams(path)
    video=next(t for t in ss if t['codec_type']=='video')
    if (int(video['nb_frames']),video['width'],video['height'],video['avg_frame_rate'])!=(count,*size,'30/1'):
        raise ValueError('成片帧数、尺寸或帧率错误')
    sound=next((t for t in ss if t['codec_type']=='audio'),None)
    if bool(sound)!=bool(audio):raise ValueError('核对成片音轨')
    if sound and abs(float(sound['duration'])-(count-(30 if ending else 0))/30)>.10:
        raise ValueError('音轨长度与正片不一致')
    ff('-xerror','-i',str(path),'-f','null','-')
    if ending:
        lines=sp.check_output(['ffmpeg','-v','error','-i',str(path),'-vf',f"select='gte(n,{count-30})',setpts=PTS-STARTPTS",'-an','-f','framemd5','-']).decode().splitlines()
        hashes=[x.split(',')[-1].strip() for x in lines if not x.startswith('#')]
        if len(hashes)!=30 or len(set(hashes))!=1:raise ValueError('片尾需 30 帧静止')
        v=cv2.VideoCapture(str(path));v.set(1,count-1);ok,im=v.read();v.release()
        if not ok or im.max()<110:raise ValueError('片尾无字')
    print(f'验证通过 {count} 帧，{count/30:.3f} 秒，'+('有音轨' if sound else '静音'))

def render(file,save,audio=None,inspect=False,silent=False,platform=False):
    root=file.resolve().parent
    doc=json.loads(file.read_text('utf-8-sig'))
    n=validate(doc)
    W,H=canvas(doc.get('aspect',DEFAULT))
    ending=doc.get('ending')
    if platform:
        if doc.get("soundtrack")=="custom" or n!=ORIGINAL_FRAMES or audio is not None:
            raise ValueError("平台配乐版只使用默认拍表")
        capacity(len(doc["scenes"]))
        silent=True
    if silent and audio is not None:raise ValueError('静音与指定配乐互斥')
    if audio is not None:audio=Path(audio)
    if not inspect and not silent and (audio is None or not audio.is_file()):
        raise ValueError('带声成片需要提供本次分析的音乐目录 --music，请先分析用户音频。')
    default_track=not inspect and not silent and doc.get('soundtrack')!='custom'
    if default_track:
        capacity(len(doc['scenes']))
        verify_original(audio)
        from beatcheck import attacks
        attacks(audio)
        if n!=ORIGINAL_FRAMES:
            raise ValueError('原版 Cedar Shed 要求 426 帧正片，片尾另算。按内置拍表重排镜头，不得删改音乐。')
        print('使用本机校验的 Cedar Shed 音轨，按原始时间轴直接封装。')
    save=save.resolve()
    if save.exists() and any(save.iterdir()):raise ValueError('输出目录须为空，避免覆盖素材')
    save.mkdir(parents=True,exist_ok=True)
    card=save/'ending.png'
    if ending:
        endcard(ending['title'],ending.get('credit',''),card,(W,H))
    if inspect:
        list(frames(doc,root,save,True))
        return
    if not silent:
        if not audio.is_file():raise ValueError('用户指定的替换音频无法读取，请核对该文件')
        sound=next((s for s in streams(audio) if s['codec_type']=='audio'),None)
        if not sound:raise ValueError('指定的音视频没有音轨')
        dur=float(sound.get('duration',0))
        if dur and dur<n/30-.065:raise ValueError('音频短于时间表。按音轨重排节拍，不自动循环或拼接。')
    with tempfile.TemporaryDirectory(prefix='cedar-',dir=save) as dirname:
        temp=Path(dirname)
        vid=temp/'body.mp4'
        cmd=['ffmpeg','-v','error','-nostdin','-y','-f','rawvideo','-pix_fmt','bgr24','-s',f'{W}x{H}','-r','30','-i','-','-vf',SCALE,*ENC,vid]
        proc=sp.Popen(cmd,stdin=sp.PIPE)
        try:
            for f in frames(doc,root,save,False):proc.stdin.write(memoryview(f))
        finally:
            proc.stdin.close()
            status=proc.wait()
        if status:raise RuntimeError('正片编码失败')
        first=['-i',vid]
        if ending:
            ff('-loop','1','-framerate','30','-i',card,'-frames:v','30','-vf','format=gbrp,'+SCALE+',setsar=0',*ENC,'-qmin','13','-qmax','13','-force_key_frames','expr:gte(n,0)',temp/'end.mp4')
            (temp/'sequence.ffconcat').write_text(f"ffconcat version 1.0\nfile 'body.mp4'\nduration {n/30:.9f}\nfile 'end.mp4'\n",encoding='ascii')
            first=['-f','concat','-safe','1','-i',temp/'sequence.ffconcat']
        mix=['-map','0:v:0','-c:v','copy']
        if not silent:
            if default_track or (sound['codec_name']=='aac' and abs(dur-n/30)<=.025):
                opts=['-c:a','copy']
            else:
                opts=['-af',f'atrim=duration={n/30:.8f},asetpts=PTS-STARTPTS','-c:a','aac','-b:a','192k']
            mix=['-i',audio,*mix,'-map','1:a:0',*opts]
        target=temp/'film.mp4'
        ff(*first,*mix,'-map_metadata','-1','-movflags','+faststart',target)
        verify(target,n+(30 if ending else 0),ending,not silent,(W,H))
        if default_track:
            from beatcheck import decoded
            if packet_signature(target)!=packet_signature(audio):
                raise ValueError('导出音轨与用户选段不一致')
            decoded(doc,target,save/'sync.csv')
        elif not silent:
            from music import audit
            audit(doc,target,save/'sync.csv')
        if platform:
            from beatcheck import decoded
            decoded(doc,target,save/'visual-cues.csv',visual_only=True)
            (save/'平台配乐说明.txt').write_text(
                '本片无音轨。请在有对应授权的发布平台内选择 Koloto 的 Cedar Shed 同款片段。不要自动重排画面。\n'
                '首轮连击的第一声对准画面第一次点亮（0.600 秒），后两轮从 7.467 秒、9.167 秒开始。\n'
                '末击对准 13.467 秒全亮，14.200 秒音乐收住。不同版本或平台可能没有匹配片段。\n'
                '仅核对了画面变化与拍表，添加音乐后请带声复看。',encoding='utf-8')
        target.replace(save/'film.mp4')
    page=(Path(__file__).resolve().parents[1]/'assets/review.html').read_text('utf8')
    summary=[e[:3] for s in doc['scenes'] for e in s['events']]
    if ending:summary.append([n,n+30,ending['title']])
    content=json.dumps(summary,ensure_ascii=False).replace('<',r'\u003c')
    (save/'review.html').write_text(page.replace('@@CUES@@',content).replace('@@RATIO@@',f'{W}/{H}'),encoding='utf8')
