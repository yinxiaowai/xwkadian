"""Musical attacks and editorial dark lead-ins have separate roles."""
import json
from pathlib import Path

BASE=json.loads((Path(__file__).resolve().parents[1]/'assets/beats.json').read_text(encoding='utf8'))
ONSETS=[v for s in BASE for v in s['attacks']]
BURSTS=[s['run'] for s in BASE if 'run' in s]
END=BASE[-1]['at'][-1]
ACCENTS={18,44,57,70,82,89,108,121,134,140,147,160,172,179,185,192,198,211,224,250,262,275,301,314,326,339,346,352,365,378,391,397,404}
PICKUPS=[64,115,166,333,372]
def split(n,hero):
    if n==12:
        # At capacity, an off-beat pickup may introduce a group, never the reveal.
        return [0,51,76,102,127,166,192,220,271,310,346,384]
    if n in (7,8) and not hero:
        return sorted([s['at'][0] for s in BASE]+([51] if n==8 else []))
    t=ONSETS
    starts={s['attacks'][0]:s['at'][0] for s in BASE}
    starts[57]=51
    starts.update({v:v-(4 if v-prev>=10 else 0) for prev,v in zip(t,t[1:])
                   if v not in starts and v-prev>=6 and v<391 and not any(v in g[1:] for g in BURSTS)})
    anchors=sorted(starts.values())+[END]
    weights=[1.35 if i in hero else 1 for i in range(n)]
    paths={0:(0,[])}
    for weight in weights:
        upd={}
        target=(END-t[0])*weight/sum(weights)
        for left,(cost,path) in paths.items():
            for right in anchors:
                if right-left<24:continue
                beats=[f for f in t if left<f<right]
                if len(beats)<3 or right-beats[-1]<6 or beats[-1] not in ACCENTS|{76,96,205}:continue
                duration=right-left-(18 if left==0 else 0)
                score=cost+((duration-target)/target)**2+(.10 if left in t else 0)
                if right not in upd or score<upd[right][0]:upd[right]=score,path+[left]
        paths=upd
    if END not in paths:raise ValueError('此组合无法保留拍组，请减少镜头或换主镜')
    return paths[END][1]

def score(count,main):
    starts=split(count,main)
    extra=[64,115] if count==12 else []
    result=[]
    for i,(left,right) in enumerate(zip(starts,starts[1:]+[END])):
        ticks=sorted(f for f in ONSETS+extra if left<f<right)
        k=len(ticks)-1
        # Reuse a few legible shapes, varying direction and combinations by phrase.
        paths=['A B C AB C A BC A B AC B C','A B A C AB C B AC B A BC A',
               'A B C A BC A B AC B C AB C']
        motif=(paths[i%len(paths)] if k>=4 else ('A B AB' if i%2 else 'A B C')).split()
        states=[motif[j%len(motif)] for j in range(k)]
        if k==3:states=['A','B','AB' if i%2 else 'C']
        actions=['dark']+states+['full']
        bounds=[left]+ticks+[right]
        ev=list(zip(bounds,bounds[1:],actions))
        cam=[1.025,1,.5,.5] if i%2==0 else [1,1.025,.5,.5]
        if count in (7,8) and not main:cam=BASE[max(0,i-int(count==8))]['camera']
        result.append((ev,ticks[1 if k>=4 else 0],cam))
    return result

def issues(doc):
    if doc.get('soundtrack')=='custom':return []
    ss=doc['scenes']
    ev=[e for s in ss for e in s['events']]
    starts={a for a,b,_,p in ev if a}
    errors=[]
    if ev[-1][1]!=END or ev[1][0]!=ONSETS[0]:errors.append('保留首个亮点 18 和正片终点 426')
    if not 403<=ss[-1]['events'][-1][0]<=405:errors.append('最后一记全亮应接第 404 帧，随后保持至片尾')
    missing=[f for f in ONSETS if not any(abs(f-t)<=1 for t in starts)]
    for run in BURSTS:
        lost=sorted(set(missing)&set(run))
        if lost:errors.append(f'连击 {run[0]}–{run[-1]} 漏拍 {lost}，用完整分组轮换补回')
    lost=sorted(set(missing)&ACCENTS)
    if lost:errors.append(f'缺重音 {lost}')
    if len(missing)>len(ONSETS)*.07:errors.append(f'缺少 {len(missing)}/{len(ONSETS)} 个动作，检查后半程和普通拍')
    for i,s in enumerate(ss,1):
        ev=s['events']
        if ev[-1][1]-ev[-1][0]<6:errors.append(f'镜 {i} 全亮不足 6 帧')
        for a,b,_,p in ev:
            if p=='dark':continue
            candidates=ONSETS if p=='full' else ONSETS+PICKUPS
            if min(abs(a-t) for t in candidates)>1:errors.append(f'镜 {i} 第 {a} 帧偏离敲击，复查亮起或全亮时刻')
            if b-a<2:errors.append(f'镜 {i} 第 {a} 帧亮区过短')
    return errors

def require(doc):
    errors=issues(doc)
    if errors:raise ValueError('卡点复查未过，重新排拍。'+'。'.join(errors))
