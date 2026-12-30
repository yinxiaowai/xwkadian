"""Preserve the link from the reviewed contact sheet to the ordered, cropped storyboard."""
import csv,json,os,hashlib
from pathlib import Path
import cv2
import numpy as np
from framing import photo,canvas,DEFAULT,frame,keep,thumbnail,protected_crop
from effects import zoom
import clips
from plan import plan,validate,capacity

FOCUS={'people':'人物','scene':'环境','detail':'物件或细节'}

def focus_review(used):
    """Review the agent's visual classifications in playback order. Never override a story cut."""
    roles=[r.get('focus','') for r in used]
    missing=[str(i) for i,role in enumerate(roles,1) if role not in FOCUS]
    if missing:
        return ['第 '+'、'.join(missing)+' 镜缺少有效 focus，逐镜看裁后画面再判断人物分布。']
    notes=[' → '.join(FOCUS[v] for v in roles)]
    people=roles.count('people')
    if not people:return notes
    if people==len(used):
        return notes+['全人物组。按互动、动作、情绪、景别和背景组织，保留连贯片段。']
    dominant=people>len(used)-people
    if dominant:notes.append('人物为主。按故事安排已有的环境或细节镜头，不强制隔开。')
    for i in range(1,len(used)):
        if roles[i-1:i+1]!=['people','people']:continue
        reason=(used[i].get('continuity') or '').strip()
        pair=f'第 {i}、{i+1} 镜'
        if reason:notes.append(f'{pair}保留连播。{reason}')
        elif not dominant:
            notes.append(f'{pair}人物相邻。优先穿插有关联的环境或细节，保留连播时在后一镜写明原因。')
    return notes

def motif_review(used):
    """Use the editor's description of the dominant subject, even across nonadjacent cuts."""
    groups={}
    for n,row in enumerate(used,1):
        key=''.join(str(row.get('motif') or '').casefold().split())
        if key:groups.setdefault(key,[]).append((n,row))
    if not groups:return []
    notes=[]
    for key,items in groups.items():
        if len(items)<2:continue
        ids='、'.join(str(n) for n,_ in items)
        reasons=list(dict.fromkeys(str(r.get('repeat_reason') or '').strip() for _,r in items if str(r.get('repeat_reason') or '').strip()))
        status='。'.join(reasons) if reasons else '待复核。比较异类候补，保留时说明新的动作、叙事或形态'
        notes.append(f'第 {ids} 镜同为「{key}」。{status}')
    missing=sum(not str(r.get('motif') or '').strip() for r in used)
    if missing:notes.append(f'还有 {missing} 镜缺少主视觉类型，需人工复核')
    return notes or [f'按已填写的主视觉类型共 {len(groups)} 类。仍需对照全亮和局部轮廓检查近似画面']

def draft(folder):
    with (folder/'inventory.csv').open(encoding='utf8',newline='') as f:
        items=[{'id':int(row[0]),'file':row[1],'seen':'','zones':[],'choice':'','why':'','order':None,'link':'','focus':'','continuity':'','motif':'','repeat_reason':'','name':'','center':[.5,.5],'crop_zoom':1,'protect':None,'fit':'crop','framing':'','prepared':'','camera':None}
               for row in list(csv.reader(f))[1:] if row[2]]
    for item in items:
        if clips.is_movie(item['file']):
            duration,stream=clips.info(item['file'])
            item.update(kind='video',duration=duration,in_sec=None,peak_sec=None,hit_frame=None,
                        motion='',action='',more_clips=[])
        else:item.update(kind='photo')
    (folder/'selection.json').write_text(json.dumps(items,ensure_ascii=False,indent=2),encoding='utf8')

def inventory_stats(folder):
    with (folder/'inventory.csv').open(encoding='utf-8-sig',newline='') as f:
        data=list(csv.reader(f))[1:]
    readable=[r for r in data if r[2]]
    photos=sum(not clips.is_movie(r[1]) for r in readable)
    pairs=[(int(r[2]),int(r[3])) for r in readable]
    summary=(f'共 {len(data)} 份素材，可读照片 {photos} 张、视频 {len(readable)-photos} 条，'
             f'横向 {sum(w>h for w,h in pairs)}、竖向 {sum(w<h for w,h in pairs)}、方形 {sum(w==h for w,h in pairs)}，'
             f'{len(set(pairs))} 种尺寸，未能读取 {len(data)-len(readable)} 份。')
    return data,summary


def compare_choices(folder,used,aspect):
    """Use the selected crop and subject-aware alternatives on the SAME inputs, before timing."""
    from framing import SIZES,crop_rect
    cards=[]
    report=['','## 实际取景对照','',
            '先看同一张的主体与环境，再为每个方向独立选片。保留面积只提示风险。星号表示原保护范围被截断。视频只展示一个候选帧，还须检查全过程。','',
            '| 原片 | 16∶9 | 9∶16 | 3∶4 |','|---|---|---|---|']
    for j,r in enumerate(used,1):
        path=Path(r['file'])
        if r.get('fit')=='prepared':
            path=folder/r['prepared']
        a=clips.still(path,float(r.get('peak_sec') or r.get('in_sec') or 0)) if clips.is_movie(path) else photo(path)
        h,w=a.shape[:2]
        box=r.get('protect')
        focus=[(box[0]+box[2])/2,(box[1]+box[3])/2] if box else r.get('center',[.5,.5])
        tile=np.full((288,1010,3),(23,20,18),np.uint8)
        tile[4:244,4:251]=thumbnail(a,(247,240))
        cv2.putText(tile,f"#{r['id']:03}  {w}x{h}",(8,267),0,.54,(230,228,222),1,cv2.LINE_AA)
        detail=[]
        for ratio,at,sz in [('16:9',262,(336,189)),('9:16',621,(135,240)),('3:4',791,(180,240))]:
            active=ratio==aspect
            center=r.get('center',[.5,.5]) if active else r.get('trial_centers',{}).get(ratio,focus)
            x,y,cw,ch=crop_rect(w,h,SIZES[ratio],center,r.get('crop_zoom',1) if active else 1)
            pct=cw*ch/(w*h)
            clipped=box and (box[0]*w<x-.01 or box[1]*h<y-.01 or box[2]*w>x+cw+.01 or box[3]*h>y+ch+.01)
            note='*' if clipped else ''
            if active and clipped:raise ValueError(f"素材 {r['id']} 所选画幅截断 protect，请偏移、重选或换图")
            color=(93,121,250) if clipped else (138,221,159) if active else (220,219,213)
            t=4+(240-sz[1])//2
            tile[t:t+sz[1],at:at+sz[0]]=cv2.resize(a[y:y+ch,x:x+cw],sz,interpolation=cv2.INTER_AREA)
            cv2.putText(tile,f'{ratio}  {pct:.0%}{note}',(at,267),0,.49,color,1,cv2.LINE_AA)
            detail.append(f'{cw}×{ch} · {pct:.1%}{note}')
        cards.append(tile)
        report.append(f"| #{r['id']:03} | "+' | '.join(detail)+' |')
    for i in range(0,len(cards),5):
        cv2.imencode('.jpg',np.vstack(cards[i:i+5]),[1,95])[1].tofile(folder/f'choices-{i//5+1:02}.jpg')
    return report

def select(folder,aspect=DEFAULT,custom=False,limit=None):
    size=canvas(aspect)
    inventory,summary=inventory_stats(folder)
    rows=json.loads((folder/'selection.json').read_text('utf-8-sig'))
    catalog={int(r[0]):r[1] for r in inventory if r[2]}
    if len(rows)!=len(catalog) or {r['id']:r['file'] for r in rows}!=catalog:
        raise ValueError('选片表缺图或文件编号已改变，请逐一核对原始清单')
    if not rows: raise ValueError('没有可解码的照片或视频')
    used=[]
    expanded=[]
    for r in rows:
        expanded.append(r)
        for child in r.get('more_clips',[]):
            if not clips.is_movie(r['file']) or not isinstance(child,dict):
                raise ValueError('只有视频可追加不重叠的动作段')
            expanded.append({**r,'in_sec':None,'peak_sec':None,'hit_frame':None,'order':None,
                             'action':'','link':'','focus':'','continuity':'','why':'','protect':None,'zones':[], 'name':'',
                             **child,'file':r['file'],'id':r['id'],'choice':'use'})
    for r in expanded:
        idx=r['id']
        if not r['seen'].strip() or not r['why'].strip() or r['choice'] not in ('use','reserve','skip'):
            raise ValueError(f'素材 {idx} 仍缺画面描述、取舍或理由')
        if r['choice']=='use':
            if not r['link'].strip() or type(r['order'])!=int or len({z.strip() for z in r['zones'] if z.strip()})<2:
                raise ValueError(f'素材 {idx} 缺少顺序、衔接理由或可交替的两个真实亮区')
            used.append(r)
        elif r['order'] is not None:raise ValueError(f'未选入的素材 {idx} 不得占据播放顺序')
    used.sort(key=lambda r:r['order'])
    if not used or [r['order'] for r in used]!=list(range(1,len(used)+1)):
        raise ValueError('选入的镜头必须从 1 起连续排序，不重不漏')
    capacity(len(used),custom)
    if limit is not None and len(used)>limit:
        raise ValueError(f"入选 {len(used)} 镜超过当前音乐上限 {limit} 镜，请精选或分集")
    dims={int(r[0]):(int(r[2]),int(r[3])) for r in inventory if r[2]}
    hashes={}
    photos=0
    for r in used:
        idx=r['id']
        path=Path(r['file'])
        w,h=dims[idx]
        changed=w*size[1]!=h*size[0] or r.get('crop_zoom',1)!=1 or r.get('fit')=='prepared'
        if changed and not r.get('framing','').strip():
            raise ValueError(f'素材 {idx} 缺少裁剪依据 framing，请逐一判断保留的主体和亮区')
        if (changed or clips.is_movie(path)) and not r.get('protect'):
            raise ValueError(f'素材 {idx} 缺少保护范围 protect')
        if clips.is_movie(path):continue
        photos+=1
        signature=hashlib.sha256(path.read_bytes()).digest()
        if signature in hashes:raise ValueError(f'照片 {idx} 与 {hashes[signature]} 完全相同，请去重再排镜')
        hashes[signature]=idx
    decisions={'use':'入选','reserve':'候补','skip':'舍弃'}
    excluded=[r for r in rows if r['choice']!='use']
    reserves=sum(r['choice']=='reserve' for r in excluded)
    overview=(f'选入 {len(used)} 镜（{photos} 张照片、{len(used)-photos} 段视频），'
              f'候补 {reserves} 份，舍弃 {len(excluded)-reserves} 份。成片 {aspect}，{size[0]}×{size[1]}。')
    notes=focus_review(used)
    lines=['# 选片单','',summary,overview,'','## 人物与环境的顺序','',*['- '+msg for msg in notes],'','## 按播放顺序入选','']
    same=motif_review(used)
    if same:
        lines[-2:-2]=['## 主视觉类型复核','',*['- '+v for v in same],'']
        for msg in same:print(msg)
    for k,r in enumerate(used,1):
        idx=r['id']
        w,h=dims[idx]
        role='开场兼收尾' if len(used)==1 else '开场' if k==1 else '收尾' if k==len(used) else '中段'
        lines.extend([f"### {k:02} · {role} · 原片 #{idx:03} · {w}×{h}",
                      f"- {r['seen']}。{r['why']}",f"- {r['link']}",
                      f"- 亮区：{'、'.join(r['zones'])}",f"- 构图：{r.get('framing') or '等比保留'}",''])
    lines+=compare_choices(folder,used,aspect)+['']
    lines+=['## 候补与舍弃','']
    for r in excluded:
        lines.append(f"- #{r['id']:03} {decisions[r['choice']]} · {r['seen']} · {r['why']}")
    for r in inventory:
        if not r[2]:lines.append(f"- #{int(r[0]):03} 无法解码，未纳入审片")
    if len(used)<7 and not custom:
        lines+=['','合适镜头偏少。说明缺口并建议补充具体内容，用户要求用现有素材时可直接重排。']
    (folder/'selection-report.md').write_text(chr(10).join(lines)+chr(10),encoding='utf8')
    print(summary,overview)
    for msg in notes:print(msg)
    return rows,used

def arrange(folder,destination,hero='',marks=None,aspect=DEFAULT):
    size=canvas(aspect)
    rows,used=select(folder,aspect,custom=marks is not None)
    windows={}
    doc=plan(len(used),hero,marks,aspect)
    validate(doc)
    destination=destination.resolve()
    if destination.exists() and any(destination.iterdir()):raise ValueError('请为本次选片使用空目录')
    destination.mkdir(exist_ok=True,parents=True)
    (destination/'plates').mkdir()
    (destination/'selection-report.md').write_bytes((folder/'selection-report.md').read_bytes())
    board=[]
    proofs=[]
    tw,th=[round(x*432/max(size)) for x in size]
    used_paths=set()
    with (destination/'sequence.csv').open('w',encoding='utf8',newline='') as f:
        out=csv.writer(f)
        out.writerow(['播放顺序','原编号','功能','首帧','末帧含','画面','分区','取舍','衔接理由','建议文案（未上屏）','成片画幅','原图尺寸','原图最大直裁保留面积','构图方式','保护范围','处理依据','取景源 x y 宽 高','最终宽高','实际保留取景源面积','类型','原片入点秒','原片出点秒不含','镜内动作锚点帧','动作及选段理由','跟踪方式','画面重心','人物连播依据'])
        for k,(r,shot) in enumerate(zip(used,doc['scenes']),1):
            path=Path(r['file']).resolve()
            def relative(p):
                try:return os.path.relpath(p,destination).replace(os.sep,'/')
                except ValueError:return str(p)
            a,b=shot['events'][0][0],shot['events'][-1][1]
            movie=clips.is_movie(path)
            meta={}
            if movie:
                if r.get('fit','crop')!='crop' or r.get('prepared'):
                    raise ValueError('视频保留连续运动，禁止用静帧扩景稿替代')
                meta=clips.window(r,shot,clips.info(path)[0])
                lo,hi=meta['in_sec'],meta['out_sec']
                if any(lo<y-1e-6 and hi>x+1e-6 for x,y in windows.get(path,[])):
                    raise ValueError('相同视频的两个入选片段有重叠')
                windows.setdefault(path,[]).append((lo,hi))
                original=clips.still(path,lo)
                shot['camera']=[1,1,.5,.5]
            else:original=photo(path)
            h,w=original.shape[:2]
            fraction=keep(w,h,size)
            changed=w*size[1]!=h*size[0] or r.get('crop_zoom',1)!=1 or r.get('fit')=='prepared'
            if changed and not r.get('framing','').strip():
                raise ValueError(f"素材 {r['id']} 请写明 framing，说明保留什么、裁去什么")
            method=r.get('fit') or 'crop'
            source=path
            if method=='prepared':
                if not r.get('prepared'):raise ValueError('需明确提供核对过的已处理稿文件')
                source=(folder/r['prepared']).resolve()
                if source==path or not source.is_file():raise ValueError('需使用独立的已处理稿，保留原片')
            elif r.get('prepared'):raise ValueError('使用处理稿请明确指定 fit 为 prepared')
            if not movie and source in used_paths:raise ValueError('不能重复使用相同处理稿')
            used_paths.add(source)
            if r.get('camera') is not None:shot['camera']=r['camera']
            src=original if path==source else photo(source)
            ih,iw=src.shape[:2]
            try:
                img,bounds=frame(src,size,{**r,'camera':shot['camera']})
            except ValueError as err:raise ValueError(f"素材 {r['id']} · {err}") from err
            if movie:
                plate=f'plates/{k:02}.mp4'
                samples=clips.trim(path,destination/plate,meta,bounds,size)
                shot.pop('image',None)
                shot.update(video=plate,clip=meta)
                img=samples[0][1]
                tiles=[]
                for pos,pic in samples:
                    tile=thumbnail(pic,(380,285))
                    tile=cv2.copyMakeBorder(tile,0,25,0,0,cv2.BORDER_CONSTANT,value=(23,20,18))
                    cv2.putText(tile,f'{pos:04}  {clips.clock(lo+pos/30)}',(8,303),0,.52,(183,215,241),1,cv2.LINE_AA)
                    tiles.append(tile)
                cv2.imencode('.jpg',np.hstack(tiles),[1,95])[1].tofile(destination/f'motion-{k:02}.jpg')
            else:
                plate=f'plates/{k:02}.png'
                if (img.shape[1],img.shape[0])!=size:raise ValueError('输出照片宽高错误')
                cv2.imencode('.png',img,[cv2.IMWRITE_PNG_COMPRESSION,2])[1].tofile(destination/plate)
                shot['image']=plate
            shot.update(original=relative(path),framing=r.get('framing',''),
                        protect=protected_crop(r.get('protect'),(iw,ih),bounds),
                        source_crop=dict(source=relative(source),size=[iw,ih],box=list(bounds),
                                         fit=method,protect=r.get('protect'),center=r['center'],
                                         crop_zoom=r.get('crop_zoom',1)))
            shot['source_id']=r['id']
            shot['zones']=r['zones']
            shot['suggestion']=r['name']
            role='开场' if k==1 else '收尾' if k==len(used) else '主图' if b-a>=32 else '过渡'
            out.writerow([k,r['id'],role,a,b-1,r['seen'],' / '.join(r['zones']),r['why'],r['link'],r['name'],aspect,f'{w}x{h}',f'{fraction:.1%}',method,r.get('protect'),r.get('framing',''),list(bounds),f'{size[0]}x{size[1]}',f'{bounds[2]*bounds[3]/(iw*ih):.1%}','视频' if movie else '照片',*[meta.get(key,'') for key in ('in_sec','out_sec','hit_frame','action','motion')],FOCUS.get(r.get('focus'),''),r.get('continuity','')])
            max_zoom=zoom(img,shot['camera'],int(shot['camera'][1]>shot['camera'][0]),0,2)
            check=np.hstack([thumbnail(im,(384,276)) for im in (original,img,max_zoom)])
            check=cv2.copyMakeBorder(check,28,0,0,0,cv2.BORDER_CONSTANT,value=(23,20,18))
            for j,title in enumerate((f"#{r['id']:03}  ORIGINAL",f"{aspect}   {method}",'MAX ZOOM')):
                cv2.putText(check,title,(j*384+10,20),0,.52,(183,215,241),1,cv2.LINE_AA)
            proofs.append(check)
            tile=cv2.resize(img,(tw,th),interpolation=cv2.INTER_AREA)
            tile=cv2.copyMakeBorder(tile,0,26,0,0,cv2.BORDER_CONSTANT,value=(23,20,18))
            cv2.putText(tile,f"{k:02}   /   #{r['id']:03}     {a/30:.2f} - {b/30:.2f}s",(7,th+19),0,min(.52,tw/535),(186,214,233),1,cv2.LINE_AA)
            board.append(tile)
    validate(doc)
    for page in range(0,len(proofs),5):
        cv2.imencode('.jpg',np.vstack(proofs[page:page+5]),[1,95])[1].tofile(destination/f'framing-{1+page//5:02}.jpg')
    while len(board)%3:board.append(np.zeros_like(board[0]))
    sheet=np.vstack([np.hstack(board[k:k+3]) for k in range(0,len(board),3)])
    cv2.imencode('.jpg',sheet,[1,95])[1].tofile(destination/'order.jpg')
    (destination/'project.json').write_text(json.dumps(doc,ensure_ascii=False,indent=2),encoding='utf8')
    print(f'共审阅 {len(rows)} 份素材，按指定顺序编排 {len(used)} 镜。所有定稿已满幅裁至 {size[0]}×{size[1]}，检查 plates、framing 和 order 后按定稿填写 project.json。')
