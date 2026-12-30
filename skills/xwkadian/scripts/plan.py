"""Build editable 30 fps cue sheets. Never infer a final segmentation from a picture count."""
import numpy as np
from framing import canvas,DEFAULT
from timing import score,require

ORIGINAL_LIMIT=12
def capacity(count,custom=False):
    if not custom and count>ORIGINAL_LIMIT:
        raise ValueError(f'已选 {count} 镜，Cedar Shed 默认拍表单条最多 {ORIGINAL_LIMIT} 镜（照片和视频片段合计）。请先精选或分集，不能加快或拉长音乐。')

def grid(count,main,marks=None):
    # Choose boundaries on actual attack positions. Minimise pacing error subject to
    # minimum exposure in each shot and leave space for a complete final reveal.
    if marks is None:
        capacity(count)
        return score(count,main)
    if len(marks)<5 or marks[0]!=0 or any(type(x)!=int for x in marks) or any(b<=a for a,b in zip(marks,marks[1:])):
        raise ValueError('节拍帧序列必须从 0 开始，严格递增，末项为视频总帧数')
    first=marks[1]
    if not main and count>=9:
        main={0,count-1,*range(3,count-2,4)}
    weights=np.array([1.7 if i in main else 1 for i in range(count)])
    targets=(marks[-1]-first)*weights/weights.sum()
    targets[0]+=first
    dense=len(marks)-1<=4.5*count
    paths={0:(0,[])}
    for i,target in enumerate(targets):
        best={}
        for left,(prior,chain) in paths.items():
            need=4
            for right in ([len(marks)-1] if i+1==count else range(left+need,len(marks)-4*(count-i-1))):
                if right < left+need or marks[right]-marks[right-1]<6:continue
                length=marks[right]-marks[left]
                if length < 27 or (left==0 and length-first<12):continue
                if i+1==count and right!=len(marks)-1:continue
                if right+4*(count-i-1)>=len(marks):break
                cost=prior+((length-target)/target)**2
                if right not in best or cost<best[right][0]:
                    best[right]=(cost,chain+[(left,right)])
        paths=best
    if len(marks)-1 not in paths:
        raise ValueError('这段音乐无法给每张图留出暗场、两次换区和全亮。请分段、减少张数或改用获准的更长音源和节拍表。')
    result=[]
    for i,(l,r) in enumerate(paths[len(marks)-1][1]):
        # User-supplied marks are an edited performance map, not an arbitrary pool to subsample.
        indices=list(range(l,r+1))
        motif=('A B C AB C A BC B' if i%2==0 else 'A B A C AB C B AC').split()
        stop=r-l-2
        actions=['dark']+[motif[j%len(motif)] for j in range(stop)]+['full']
        ev=[(marks[a],marks[b],v) for a,b,v in zip(indices,indices[1:],actions)]
        cam=[1.025,1,.5,.5] if i%2==0 else [1,1.025,.5,.5]
        result.append((ev,ev[2 if stop>=4 else 1][0],cam))
    return result

def plan(count,hero='',marks=None,aspect=DEFAULT):
    canvas(aspect)
    capacity(count,marks is not None)
    if count<1: raise ValueError('至少需要一个入选镜头')
    main={int(n)-1 for n in hero.split(',') if n}
    if any(n<0 or n>=count for n in main):raise ValueError('主图序号从 1 开始，不能超过总张数')
    if marks is not None:
        from music import shot_limit
        limit=shot_limit(marks)
        if count>limit:raise ValueError(f'按当前选段和已审拍点，最多 {limit} 镜。请精选或改选段。')
    data=grid(count,main,marks)
    scenes=[]
    for j,(states,label_at,camera) in enumerate(data,1):
        tokens=sorted(set(''.join(v for a,b,v in states if v not in ('dark','full'))))
        ev=[]
        for a,b,action in states:
            ev.append([a,b,{'dark':'暗场','full':'全景亮起'}.get(action,action),
                       action if action in ('dark','full') else list(action)])
        scenes.append({'image':f'photos/{j:02}.jpg','camera':camera,'label_at':label_at,
                       'masks':{v:f'masks/{j:02}_{v}.png' for v in tokens},'events':ev})
    return {'soundtrack':'custom' if marks is not None else 'cedar-shed','aspect':aspect,'fps':30,'style':'none','ending':None,'scenes':scenes}

def validate(doc):
    canvas(doc.get('aspect',DEFAULT))
    if doc['fps']!=30 or not doc['scenes']:raise ValueError('需要 30 fps 和至少一镜')
    if doc.get('soundtrack') not in (None,'cedar-shed','custom'):raise ValueError('未知配乐来源')
    capacity(len(doc['scenes']),doc.get('soundtrack')=='custom')
    pos=0
    if doc['style'] not in ('none','font','ink','ready'):raise ValueError('题字需整片统一')
    for s in doc['scenes']:
        if ('image' in s)==('video' in s) or ('video' in s)!=('clip' in s):
            raise ValueError('每一镜要么是照片，要么是带选段记录的动态视频')
        ev=s['events']
        if len(ev)<4 or ev[0][3]!='dark' or ev[-1][3]!='full':raise ValueError('每镜至少暗→A→B→全亮')
        if doc['style']=='none' and 'label' in s:raise ValueError('无字版请移除 label')
        if doc['style']!='none' and not s.get('omit_label',False):
            if not s.get('label') or not (ev[1][0]<=s['label_at']<ev[-1][0]):raise ValueError('题字需在局部亮起后、全景亮起前出现')
        if s.get('omit_label') and 'label' in s:raise ValueError('该镜头已指定无字，须移除 label')
        a,b,x,y=s['camera']
        if min(a,b)<1 or not (0<=x<=1 and 0<=y<=1):raise ValueError('检查缩放倍率和锚点')
        last=set()
        changed=False
        for t,u,tag,p in ev:
            if t!=pos or type(t)!=int or type(u)!=int or u<=t: raise ValueError(f'{pos} 帧之后存在断档、空段或重叠')
            pos=u
            if doc.get("soundtrack")=="custom" and u-t < (6 if p=="full" else 2):
                raise ValueError(f'第 {t} 帧的动作留时太短，重新核对可读性')
            if p=='full' and pos!=ev[-1][1]:raise ValueError('全亮只在每镜最后')
            if p not in ('dark','full'):
                if not isinstance(p,list) or not p or set(p)-s['masks'].keys():raise ValueError(f'{t} 帧亮区未定义')
                if last-set(p) and set(p)-last:changed=True
                last=set(p)
        if not changed:raise ValueError('缺少亮区交替，检查是否一直在叠加')
    if doc.get("soundtrack")=="custom":
        for scene in doc['scenes']:
            if scene['events'][-1][1]-scene['events'][0][0]<27:raise ValueError("本镜过短，减少镜数")
    require(doc)
    return pos
