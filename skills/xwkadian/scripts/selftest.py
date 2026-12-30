"""Offline regression tests with generated numerical fixtures; no album, model or audio required."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import cv2 as cv
import numpy as np
import clips,effects,masks,track,edgecheck
from framing import SIZES,crop_rect
from segment import appearance,merge_detail,seeded,verify_samples
from plan import plan,validate

def reject(fun,*args):
    try:fun(*args)
    except ValueError:return
    raise AssertionError('expected a validation error')

def png(path,a):
    cv.imencode('.png',a)[1].tofile(path)

def fixtures():
    base=np.zeros((240,320),np.uint8)
    cv.circle(base,(135,115),64,255,-1)
    cv.circle(base,(135,115),27,0,-1)
    cv.rectangle(base,(180,105),(239,122),255,-1)
    return base

def check_story_order():
    from sequence import focus_review
    def review(names,reason=''):
        rows=[{'focus':{'P':'people','S':'scene','D':'detail'}[kind]} for kind in names]
        if reason:rows[-1]['continuity']=reason
        return ' '.join(focus_review(rows))
    assert '第 4、5 镜人物相邻' in review('SSSPP')
    assert '人物相邻' not in review('SPSSP')
    assert '人物相邻' not in review('SPDP')
    assert '人物相邻' not in review('SSSSS')
    assert '全人物组' in review('PPPP')
    assert '人物为主' in review('PPSPP')
    assert '人物相邻' not in review('PPSPP')
    assert '保留连播。连续动作' in review('SSSPP','连续动作')
    assert '人物相邻' not in review('SSSPP','用户指定顺序')
    assert 'focus' in focus_review([{}])[0]
    print('OK  mixed, scenic, people-led, continuous and user-ordered sequences')

def check_beat_logic():
    import copy
    from timing import ONSETS,BURSTS
    from beatcheck import metrics
    for n in range(1,13):
        for hero in ('','1',str(n)):
            plan0=plan(n,hero)
            assert validate(plan0)==426
            turns={a for s in plan0['scenes'] for a,b,_,p in s['events']}
            assert set(ONSETS)<=turns and plan0['scenes'][-1]['events'][-1][0]==404
            for run in BURSTS:
                assert any(set(run)<={e[0] for e in s['events']} for s in plan0['scenes'])
    for hit in [21,82,230,275,285,378,404]:
        edit=copy.deepcopy(plan(12))
        for s in edit['scenes']:
            ev=s['events']
            for i,(a,b,_,p) in enumerate(ev):
                if a==hit:
                    ev[i-1][1]=ev[i][0]=a+2
        reject(validate,edit)
    # Intentional alternative music keeps all selected ticks.
    custom=plan(2,marks=list(range(0,101,10)))
    assert validate(custom)==100
    assert {e[0] for s in custom['scenes'] for e in s['events']}==set(range(0,100,10))
    ok=np.zeros((202,360),bool)
    ok[20:135:5,30:270:10]=1
    assert metrics(ok,ok*185,True)[-1]
    ok[:]=False
    ok[40:128,40:198]=True
    assert not metrics(ok,ok*95,True)[-1]
    assert metrics(ok,ok*1,True)[-1]
    assert metrics(ok,ok*95,False,ok.copy())[-1]
    print('OK  original runs, late cues, offset edits, custom marks, fragments, contrast, repeated states')

def tests(root):
    from music import shot_limit
    assert shot_limit([0,5,12,21,30])==1
    assert shot_limit(list(range(0,521,10)))==13
    assert validate(plan(13,marks=list(range(0,521,10))))==520
    reject(plan,14,"",list(range(0,521,10)))
    reject(shot_limit,[0,2,4,28,30])
    check_beat_logic()
    check_story_order()
    shape=fixtures()
    inside=[[94,118],[230,116]]
    outside=[[132,115],[235,128],[274,60]]
    for fg,bg in [((184,37,110),(35,169,206)),((220,220,220),(20,20,20)),((37,37,37),(206,206,206))]:
        im=np.full((*shape.shape,3),bg,np.uint8)
        im[shape>0]=fg
        im[50:81,271:291]=fg
        detected=appearance(im,inside,outside[:2])
        reject(verify_samples,detected,inside,outside)
        clean=seeded(detected,inside)
        verify_samples(clean,inside,outside)
        assert np.array_equal(shape,clean)
        reject(appearance,im,inside,[[275,62]])
        dark=effects.lowlight(im)
        assert all(np.array_equal(a[clean==0],dark[clean==0]) for a in effects.composite(im,dark,clean))
    print('OK  adaptive colour and brightness, disconnected lookalike, interior hole, spill')
    faulty=shape.copy()
    faulty[92:130,216:250]=255
    region=np.zeros_like(shape)
    region[72:150,200:266]=255
    assert np.array_equal(merge_detail(faulty,shape,region),shape)
    region[:,222:]=0
    reject(merge_detail,faulty,shape,region)
    reject(verify_samples,shape,[[135,115]],outside)
    assert edgecheck.inspect_edges(np.zeros((240,320,3),np.uint8),shape)[0][2]>80
    print('OK  local repair, bad seam, missing positive and unsupported contours')
    moving=[]
    clip=root/'motion.avi'
    writer=cv.VideoWriter(str(clip),cv.VideoWriter_fourcc(*'MJPG'),30,(320,240))
    if not writer.isOpened():raise RuntimeError('本机缺少 OpenCV MJPG 编码器')
    texture=np.random.default_rng(17).integers(96,238,(240,320,3),np.uint8)
    for i in range(7):
        mask=np.roll(shape,i*4,axis=1)
        moving.append(mask)
        img=np.full((240,320,3),19,np.uint8)
        img[mask>0]=np.roll(texture,i*4,axis=1)[mask>0]
        writer.write(img)
    writer.release()
    config=root/'keys.json'
    keys={}
    for i in (0,6):
        png(root/f'k{i}.png',moving[i])
        keys[str(i)]={'file':f'k{i}.png','inside':[[94+4*i,118]],'outside':[[135+4*i,115]]}
    config.write_text(json.dumps({'anchors':keys,'samples_by_frame':{'3':{'inside':[[106,118]],'outside':[[147,115]]}}}),encoding='utf8')
    track.run(clip,config,root/'motion')
    ratios=[]
    for i,gt in enumerate(moving):
        a=masks.image(root/'motion'/f'{i:04}.png',0)
        ratios.append(np.sum((a>=128)&(gt>0))/np.sum((a>=128)|(gt>0)))
    assert min(ratios)>.90,ratios
    print('OK  motion including thin structure and opening, worst known-mask IoU',round(min(ratios),4))
    static=[np.full((240,320,3),32,np.uint8)]*3
    reject(track.span,static,shape,np.roll(shape,105,axis=1))
    for i in (1,2):
        cover=np.zeros_like(shape)
        cover[:,115+30*i:125+30*i]=255
        png(root/f'o{i:04}.png',cover)
    png(root/'field.png',np.full_like(shape,255))
    spec={'file':'field.png','soft':0,'intersect':{'sequence':'motion/{i:04d}.png','soft':0},
          'subtract':{'sequence':'o{i:04d}.png','soft':0},
          'samples_by_frame':{'1':{'outside':[[149,74]]},'2':{'outside':[[179,74]]}}}
    for i in (1,2):
        a=masks.group(im,clips.at_frame(spec,i),root)
        assert a[74,119+30*i]==0 and a[115,90]>160
    print('OK  rejected inconsistent tracks and checked per-frame occluders')
    for name,size in SIZES.items():
        for w,h in ((700,1300),(1550,900),(999,999)):
            x,y,cw,ch=crop_rect(w,h,size,(.1,.9))
            assert cw*size[1]==ch*size[0] and x+cw<=w and y+ch<=h
        for n in range(7,13):assert validate(plan(n,aspect=name))==426
    reject(plan,13)
    from edgefinish import inside_aa,trace_coverage
    from sequence import motif_review
    assert '1、3' in motif_review([{'motif':'A'},{'motif':'B'},{'motif':'a'}])[0]
    assert '动作' in motif_review([{'motif':'A'},{'motif':'a','repeat_reason':'动作'}])[0]
    assert not motif_review([{}])
    jump=np.repeat([36.,43.,37.],48)
    raw=(255*trace_coverage(jump,96)).astype('u1')
    assert edgecheck.stair_candidates(raw)
    curve=37.5+6.5*np.sin(np.arange(144)/23)
    roundedge=trace_coverage(curve,96,smooth_px=2)
    assert not edgecheck.stair_candidates(np.rint(255*roundedge).astype('u1'))
    assert np.allclose(roundedge.T,trace_coverage(curve,96,2,across=True))
    assert ((roundedge>0)&(roundedge<1)).any()
    reject(trace_coverage,[1,float('nan')],10)
    a=np.zeros((80,140),np.uint8)
    a[15:60,10:62]=255
    a[21:42,20:41]=0
    a[68,8:95]=255
    b=np.zeros_like(a)
    b[15:60,62:109]=255
    c=np.maximum(a,b)
    q=inside_aa(c)
    assert np.all(q<=c) and np.any(q<c) and np.array_equal(q[68],a[68])
    assert np.all(q[21:42,20:41]==0) and q[33,61]==255
    assert np.array_equal(c,inside_aa(c,0))
    assert np.array_equal(inside_aa(c,8),inside_aa(c,1.2))
    png(root/'left.png',a)
    png(root/'right.png',b)
    s={'masks':{'a':{'file':'left.png'},'b':{'file':'right.png'}},'events':[[0,1,'mix',['a','b']]]}
    bg=np.zeros((*a.shape,3),np.uint8)
    assert np.array_equal(q,next(masks.events(s,bg,root))[3])
    assert np.array_equal(q,clips.video_matte(s,bg,root,0,['a','b']))
    s['edge_aa']=0
    assert np.array_equal(c,clips.video_matte(s,bg,root,0,['a','b']))
    print('OK  whole-sequence repetition, staircase review, subpixel coverage, inward edge AA and video parity')
    print('OK  orientation changes, all three delivery ratios, original cue capacity')

if __name__=='__main__':
    cv.setNumThreads(3)
    with TemporaryDirectory() as tmp:tests(Path(tmp))
