"""Local, path-safe front end. Run python -B cedar.py --help."""
from pathlib import Path
import argparse,csv,json,subprocess as sp,sys
sys.dont_write_bytecode=True
import numpy as np
import cv2
from framing import canvas,DEFAULT,SIZES,compare,photo,keep as retain
from plan import plan,validate
from sequence import draft,arrange,select,inventory_stats
from offline import endcard
import clips
from render import render
FORMATS={'.jpg','.jpeg','.png','.bmp','.webp','.tiff','.tif'} | clips.FORMATS

def scan(folder,out):
    directory=folder.resolve()
    if not directory.is_dir():raise ValueError('需要相册文件夹')
    if out.exists() and any(out.iterdir()):raise ValueError('请用空目录保存筛图结果')
    files=sorted(f for f in directory.rglob('*') if f.suffix.lower() in FORMATS and out.resolve() not in f.resolve().parents)
    if not files:raise ValueError('未找到支持的照片或视频，先把 HEIC 等转为正向 PNG/JPG')
    out.mkdir(parents=True,exist_ok=True)
    samples=[]
    pairs=[]
    fingerprints=[]
    def save(idx):
        while len(samples)%4:samples.append(np.zeros_like(samples[0]))
        sheet=np.vstack([np.hstack(samples[i:i+4]) for i in range(0,len(samples),4)])
        cv2.imencode('.jpg',sheet,[1,94])[1].tofile(out/f'contact-{idx:03}.jpg')
        samples.clear()
        for start in range(0,len(pairs),8):
            batch=pairs[start:start+8]
            if len(batch)%2:batch.append(np.zeros_like(batch[0]))
            page=np.vstack([np.hstack(batch[k:k+2]) for k in range(0,len(batch),2)])
            cv2.imencode('.jpg',page,[1,94])[1].tofile(out/f'compare-{idx:03}-{1+start//8}.jpg')
        pairs.clear()
    with (out/'inventory.csv').open('w',encoding='utf8',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['编号','文件','宽','高','16:9保留比例','16:9裁后宽度','相对清晰度','疑似近似图编号','提示','9:16保留比例','3:4保留比例'])
        for i,path in enumerate(files,1):
            movie=clips.is_movie(path)
            summary=''
            try:
                if movie:
                    duration,fps,total=clips.overview(path,out,f'video-{i:03}')
                    a=clips.still(path,max(0,duration*.5-.05))
                    summary=f'视频 {duration:.3f}s {fps}fps 预览{total}帧'
                else:a=photo(path)
            except (cv2.error,ValueError,OSError,SyntaxError,sp.CalledProcessError) as error:
                print('无法读取',path,error)
                writer.writerow([i,str(path),'','','','','','','解码失败','',''])
                continue
            h,w=a.shape[:2]
            pairs.append(compare(a,i))
            z=min(380/w,214/h)
            small=cv2.resize(a,(max(1,round(w*z)),max(1,round(h*z))),interpolation=cv2.INTER_AREA)
            gray=cv2.cvtColor(small,cv2.COLOR_BGR2GRAY)
            v=cv2.resize(gray,(9,8),interpolation=cv2.INTER_AREA).astype('i2')
            fingerprint=v[:,1:]>v[:,:-1]
            matches=[k for k,b in fingerprints if np.count_nonzero(b!=fingerprint)<=4]
            fingerprints.append((i,fingerprint))
            keep=retain(w,h,canvas())
            q=round(cv2.Laplacian(gray,cv2.CV_32F).var(),1)
            cw=round(min(w,h*16/9))
            flags=[summary] if movie else []
            if cw<1920:flags.append('横版核查分辨率')
            if keep<.72:flags.append('横版检查主体裁切')
            if matches:flags.append('核对重复')
            writer.writerow([i,str(path),w,h,round(keep,3),cw,q,','.join(map(str,matches[:5])),' '.join(flags),*[round(retain(w,h,canvas(r)),3) for r in ('9:16','3:4')]])
            row=np.full((247,384,3),(24,20,18),np.uint8)
            y=(214-small.shape[0])//2;x=(384-small.shape[1])//2
            row[y:y+small.shape[0],x:x+small.shape[1]]=small
            cv2.putText(row,f'#{i:03}  {w} x {h}   '+(f'VIDEO {duration:.1f}s' if movie else f'crop {keep:.0%}'),(10,236),0,.54,(183,215,241),1,cv2.LINE_AA)
            samples.append(row)
            if len(samples)==16:save(i)
    if samples:save(len(files))
    draft(out)
    print(inventory_stats(out)[1])
    print('仅完成盘点。请逐份审片并填入取舍理由，再运行 select 输出选片单。')

def main():
    parser=argparse.ArgumentParser(description='Cedar Shed 创意卡点视频')
    cmds=parser.add_subparsers(dest='cmd',required=True)
    p=cmds.add_parser('scan',help='编号联系表与选片辅助数据')
    p.add_argument('folder',type=Path);p.add_argument('output',type=Path)
    p=cmds.add_parser('watch',help='按时间范围细看视频并输出带时间的联系表')
    p.add_argument('media',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--start',type=float,default=0);p.add_argument('--stop',type=float)
    p.add_argument('--rate',type=float,default=8)
    p=cmds.add_parser('select',help='排拍之前核对全批取舍、尺寸和入选数，生成选片单')
    p.add_argument('folder',type=Path)
    p=cmds.add_parser('arrange',help='按逐图审核决定输出分镜顺序和草案')
    p.add_argument('folder',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--hero',default='')
    p=cmds.add_parser('audit',help='对照工程与带声 MP4，输出逐拍核对表')
    for key in ('project','video','csv'):p.add_argument(key,type=Path)
    p=cmds.add_parser('analyze',help='按指定本地音频或视频的实际节奏生成选段、候选拍表与瞬态表')
    p.add_argument('media',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--start',type=float,default=0)
    p.add_argument('--duration',type=float)
    p.add_argument('--custom',action='store_true',help='经听辨不符合预置节奏时强制独立分析')
    p=cmds.add_parser('preview',help='仅用于明确要求的无声同款预演')
    p.add_argument('output',type=Path)
    p=cmds.add_parser('capacity',help='按复听后的拍表重算可用镜头上限')
    p.add_argument('music',type=Path)
    p=cmds.add_parser('plan',help='按选片数量生成可编辑时间表')
    p.add_argument('count',type=int);p.add_argument('json',type=Path)
    p.add_argument('--hero',default='',help='主图序号，例 1,4,8,12')
    for name in ['select','plan','arrange']:
        cmds.choices[name].add_argument('--music',type=Path,required=True,help='analyze 生成的本次分析目录')
    p=cmds.add_parser('end',help='生成 1080p 片尾定格')
    p.add_argument('title');p.add_argument('png',type=Path);p.add_argument('--credit',default='')
    for name in ['select','arrange','plan','end']:
        cmds.choices[name].add_argument('--aspect',choices=SIZES,default=DEFAULT,help='整片统一画幅，默认 16:9')
    for name in ['check','render']:
        p=cmds.add_parser(name,help='查看逐拍联系表' if name=='check' else '按用户的音轨生成并核验成片')
        p.add_argument('project',type=Path);p.add_argument('output',type=Path)
        if name=='render':
            g=p.add_mutually_exclusive_group()
            g.add_argument('--music',type=Path,help='本次分析目录，须与选片、编排一致')
            g.add_argument('--platform',action='store_true',help='导出供发布平台配乐的无声画面、逐拍核验和对齐提示')
            g.add_argument('--silent',action='store_true',help='只用于明确要求的静音或内部画面测试')
    args=parser.parse_args()
    if getattr(args,'music',None) is not None:
        from music import load_score
        marks,limit=load_score(args.music)
    if args.cmd=='preview':
        args.output.mkdir(parents=True,exist_ok=False)
        (args.output/'analysis.json').write_text(json.dumps({'mode':'silent-preview','max_shots':12,'body_frames':426}),encoding='utf8')
    elif args.cmd=='capacity':
        print('预置拍表' if marks is None else '自选配乐',f'最多 {limit} 镜')
    elif args.cmd=='scan':scan(args.folder,args.output)
    elif args.cmd=='watch':
        if args.output.exists() and any(args.output.iterdir()):raise ValueError('请用空的观察目录')
        print('原片秒数、帧率、观察图数',clips.overview(args.media,args.output,'watch',args.start,args.stop,args.rate))
    elif args.cmd=='select':
        select(args.folder,args.aspect,custom=marks is not None,limit=limit)
    elif args.cmd=='arrange':arrange(args.folder,args.output,args.hero,marks,args.aspect)
    elif args.cmd=='audit':
        from beatcheck import decoded
        doc=json.loads(args.project.read_text('utf-8-sig'))
        if doc.get('soundtrack')=='custom':
            from music import audit
            audit(doc,args.video,args.csv)
        else:decoded(doc,args.video,args.csv)
    elif args.cmd=='analyze':
        from music import analyze
        analyze(args.media,args.output,args.start,args.duration,args.custom)
    elif args.cmd=='end':
        if args.png.exists():raise ValueError('输出已存在')
        args.png.parent.mkdir(parents=True,exist_ok=True)
        endcard(args.title,args.credit,args.png,canvas(args.aspect))
    elif args.cmd=='plan':
        project=plan(args.count,args.hero,marks,args.aspect)
        n=validate(project)
        args.json.parent.mkdir(exist_ok=True,parents=True)
        with args.json.open('x',encoding='utf8') as f:json.dump(project,f,ensure_ascii=False,indent=2)
        print('正片',n,'帧，分镜时长（帧）',[s['events'][-1][1]-s['events'][0][0] for s in project['scenes']])
        print('请根据实际照片替换图像路径、镜头锚点和分区，设置题字及片尾。')
    elif args.cmd=='check':render(args.project,args.output,inspect=True)
    else:
        audio=None
        if args.music:
            audio=args.music/'music.m4a'
            doc=json.loads(args.project.read_text('utf-8-sig'))
            if (marks is not None)!=(doc.get('soundtrack')=='custom'):
                raise ValueError('当前配乐与工程模式不符，需要重排')
            if marks is not None:
                actual=[e[0] for s in doc['scenes'] for e in s['events']]+[doc['scenes'][-1]['events'][-1][1]]
                if actual!=marks:raise ValueError('工程动作帧与确认的拍表不一致，请核对并重排')
        render(args.project,args.output,audio,silent=args.silent,platform=args.platform)
if __name__=='__main__':main()
