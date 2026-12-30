"""Local prompt masks for final video plates. x,y in full resolution pixels (even inside a crop)."""
import argparse, json, hashlib
from pathlib import Path
import cv2 as cv
import numpy as np
from masks import image

CACHE=Path.home()/'.cache'/'cedar-shed'/'sam2-small'
REPO='https://huggingface.co/vietanhdev/segment-anything-2-onnx-models/resolve/071f58077599431edd0e5d2ac52ecca4c78f1cab/'
FILES={'encoder':'f6a7c74dee5b2e71cce3f0475b778f0f28fa3e6c3646c79027302123d2197f40',
       'decoder':'e07f799d2afe8640ef21f47096ad154d9289bb53041191499ebbea8933ef047b'}

def checked(src,sha):
    if not src.is_file():return False
    digest=hashlib.sha256()
    with src.open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):digest.update(block)
    return digest.hexdigest()==sha

def weights(directory=CACHE,install=False):
    result=[]
    for part,sha in FILES.items():
        path=Path(directory)/('sam2_hiera_small.'+part+'.onnx')
        if not checked(path,sha):
            if not install:raise FileNotFoundError(f'{path} 不存在或摘要不符。运行 segment.py --install 或提供已验证的离线缓存。')
            from urllib.request import urlopen,Request
            path.parent.mkdir(parents=True,exist_ok=True)
            tmp=path.with_suffix('.part')
            for attempt in range(3):
                size=tmp.stat().st_size if tmp.is_file() else 0
                try:
                    with urlopen(Request(REPO+path.name,headers={'Range':f'bytes={size}-'} if size else {}),timeout=90) as src:
                        if src.status==206 and not src.headers.get('Content-Range','').startswith(f'bytes {size}-'):
                            raise ValueError('模型分段偏移不符')
                        with tmp.open('ab' if src.status==206 else 'wb') as f:
                            for block in iter(lambda:src.read(262144),b''):f.write(block)
                    if checked(tmp,sha):
                        tmp.replace(path)
                        break
                    tmp.unlink()
                except OSError as err:
                    if getattr(err,'code',None)==416:tmp.unlink(missing_ok=True)
                    if attempt==2:raise
            else:raise ValueError('模型摘要不符，未安装')
        result.append(str(path))
    return result

def refine(bgr,alpha,band=4):
    """Estimate local foreground/background colours only near the transition. Retain unknown fine strands."""
    if not 0<=band<=48:raise ValueError('band 取 0～48 像素')
    m=alpha.astype('f')/255.
    if not band:return alpha.copy()
    rad=int(band)
    k=cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*rad+1,)*2)
    fg=(cv.erode((m>.78).astype('uint8'),k)).astype('f')
    bg=(cv.erode((m<.22).astype('uint8'),k)).astype('f')
    idx=np.where((fg+bg)==0)
    if not len(idx[0]):return alpha.copy()
    def avg(x):return cv.boxFilter(x,-1,(6*rad+1,)*2)[idx]
    rgb=bgr.astype('f')
    def sample(w):
        s=avg(w)
        return avg(rgb*w[:,:,None])/np.maximum(.00001,s[:,None]),s
    a,sa=sample(fg)
    b,sb=sample(bg)
    d=a-b
    contrast=(d*d).sum(axis=1)
    matte=np.clip(((rgb[idx]-b)*d).sum(axis=1)/(contrast+1),0,1)
    confidence=np.clip((contrast-180)/1000,0,1)*np.clip(np.minimum(sa,sb)*24,0,1)
    prior=cv.GaussianBlur(m,(0,0),max(.55,band*.23))[idx]
    # A weak match should preserve the inferred contour instead of picking up background texture.
    residual=((rgb[idx]-b-matte[:,None]*d)**2).sum(axis=1)
    conf=.96*confidence/(1+residual/(contrast*.4+600))
    m[idx]=prior+(matte-prior)*conf
    return np.rint(255*m).astype('uint8')


def components(alpha,min_area=12,seed=122,low=25):
    """Hysteresis on real image support. Preserve holes and disconnected components."""
    if not 0<low<=seed<=255:raise ValueError('需要 0 < low <= seed <= 255')
    count,labels,stats,_=cv.connectedComponentsWithStats((alpha>=low).astype('uint8'),8)
    selected=np.zeros(count,bool)
    selected[labels[alpha>=seed]]=True
    selected &= stats[:,cv.CC_STAT_AREA]>=min_area
    selected[0]=False
    return np.where(selected[labels],alpha,0).astype('uint8')

def support(alpha,key,band=10,sigma=1.5):
    """Protect a trusted core, require image-derived support near defocused boundaries."""
    if band<1 or sigma<0:raise ValueError('检查窄带宽度和降噪半径')
    core=cv.erode(alpha,cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*band+1,)*2))
    matte=np.maximum(core,cv.min(alpha,key))
    if sigma:matte=cv.min(alpha,cv.GaussianBlur(matte,(0,0),sigma))
    return matte

def appearance(bgr,positive,negative,radius=1,min_area=1):
    """Learn local colour/lightness from the current plate; abstain on ambiguous colours."""
    if not len(positive) or not len(negative):raise ValueError('像素分区需要当前画面的前景和背景样本')
    if radius<0 or radius>12 or min_area<1:raise ValueError('检查取样半径和最小面积')
    h,w=bgr.shape[:2]
    lab=cv.cvtColor(bgr.astype('f')/255,cv.COLOR_BGR2LAB)
    def samples(pts):
        values=[]
        for x,y in pts:
            if not (0<=x<w and 0<=y<h):raise ValueError('样本超出画面')
            x,y=int(x),int(y)
            patch=lab[max(0,y-radius):y+radius+1,max(0,x-radius):x+radius+1]
            values.append(np.median(patch.reshape(-1,3),axis=0))
        return np.stack(values)
    fg,bg=samples(positive),samples(negative)
    separation=np.linalg.norm(fg[:,None]-bg[None,:],axis=-1).min()
    if separation<4:raise ValueError('前后景样本过于相似。更换代表点，或改用轮廓分割并检查遮挡关系。')
    def dist(colors):
        best=np.full((h,w),np.inf,np.float32)
        for c in colors:
            d=cv.absdiff(lab,tuple(float(k) for k in c))
            np.minimum(best,np.einsum('ijk,ijk->ij',d,d),out=best)
        return np.sqrt(best)
    near=dist(fg)
    far=dist(bg)
    # Relative separation gives a smooth transition; reject unrelated colours far from both classes.
    conf=np.clip(.5+1.6*(far-near)/(far+near+1e-6),0,1)
    limit=np.clip(separation*.85,10,44)
    trust=np.clip(2-near/limit,0,1)
    raw=np.uint8(np.rint(255*conf*trust))
    return components(raw,min_area,130,12)

class Segmenter:
    def __init__(self,directory=CACHE):
        import onnxruntime as ort
        opt=ort.SessionOptions()
        opt.log_severity_level=3
        opt.intra_op_num_threads=4
        opt.inter_op_num_threads=1
        self.enc,self.dec=[ort.InferenceSession(p,opt,providers=['CPUExecutionProvider']) for p in weights(directory)]
    def encode(self,bgr,crop=None):
        H,W=bgr.shape[:2]
        x,y,r,b=crop or (0,0,W,H)
        if not (0<=x<r<=W and 0<=y<b<=H):raise ValueError('crop 超出画面')
        self.roi=(x,y,r,b)
        self.shape=(H,W)
        self.tile=bgr[y:b,x:r]
        a=cv.resize(self.tile[:,:,::-1],(1024,1024)).astype('f')/255
        z=(a-np.array([.485,.456,.406],'f'))/np.array([.229,.224,.225],'f')
        values=self.enc.run(None,{self.enc.get_inputs()[0].name:z.transpose(2,0,1)[None]})
        self.f={p.name:v for p,v in zip(self.enc.get_outputs(),values)}
        return self
    def mask(self,positive,negative=(),box=None,band=4,index=None):
        x,y,r,b=self.roi
        w,h=r-x,b-y
        if len(positive)==0:raise ValueError('请给出至少一个主体内部正点')
        if index is not None and index not in (0,1,2):raise ValueError('index 选 0、1、2')
        pts=np.array(list(positive)+list(negative),dtype='f')-[x,y]
        if np.any(pts<0) or np.any(pts>=[w,h]):raise ValueError('提示点在取景外')
        labels=[1]*len(positive)+[0]*len(negative)
        if box is not None:
            corners=np.asarray(box).reshape(2,2)-[x,y]
            if np.any(corners[0]>=corners[1]) or np.any(corners<0) or np.any(corners>[w,h]):raise ValueError('box 必须在 crop 内')
            pts=np.vstack([corners,pts])
            labels=[2,3]+labels
        args=dict(self.f,point_coords=(pts[None]*[1024/w,1024/h]).astype('f'),point_labels=np.array([labels],'f'),
                  mask_input=np.zeros((1,1,256,256),'f'),has_mask_input=np.zeros(1,'f'))
        masks,scores=self.dec.run(None,args)[:2]
        def resize(a):return cv.resize(a.astype('f'),(w,h),interpolation=cv.INTER_LINEAR)
        def score(i):
            a=resize(masks[0,i])
            matches=[(a[int(j),int(k)]>0)==bool(v) for (k,j),v in zip(pts,labels) if v<2]
            return scores[0,i]-sum(not hit for hit in matches)
        if index is None:index=max(range(len(scores[0])),key=score)
        z=resize(masks[0,index])
        alpha=np.uint8(np.rint(255*np.clip(.5+z*1.45,0,1)))
        a=refine(self.tile,alpha,band)
        if band>6:a=cv.GaussianBlur(a,(0,0),band*.15)
        if not np.any(a>127):raise ValueError('未找到主体，请调整正负点或更换分区')
        out=np.zeros(self.shape,'uint8')
        out[y:b,x:r]=a
        return out


def verify_samples(alpha,positive,negative,minimum=160,maximum=50):
    """Probe unambiguous interiors in native image pixels. Values in the transition belong to neither list."""
    for points,inside in ((positive,True),(negative,False)):
        for x,y in points:
            if not (0<=x<alpha.shape[1] and 0<=y<alpha.shape[0]):raise ValueError('验收点超出成品图')
            value=int(alpha[int(y),int(x)])
            if inside and value<minimum:raise ValueError(f'主体正点 ({x},{y}) 亮度不足，alpha={value}，请修正提示点或重选分区')
            if not inside and value>maximum:raise ValueError(f'背景负点 ({x},{y}) 被误亮，alpha={value}，请排除邻物或换分区')

def seeded(alpha,points):
    """Keep positive-point components without bridging real gaps or filling interior holes."""
    count,labels=cv.connectedComponents((alpha>18).astype('uint8'),8)
    selected=np.zeros(count,bool)
    for x,y in points:
        if not (0<=x<alpha.shape[1] and 0<=y<alpha.shape[0]):raise ValueError('正点超出画布')
        selected[labels[int(y),int(x)]]=True
    selected[0]=False
    return np.where(selected[labels],alpha,0).astype('uint8')


def merge_detail(base,detail,region,feather=5):
    """Replace a local matte in final plate coordinates only where the two agree along the join."""
    if base.ndim!=2 or any(m.shape!=base.shape or m.dtype!=np.uint8 for m in (base,detail,region)):
        raise ValueError('整体、细部与替换范围必须是同尺寸 8 位灰度图')
    if feather<1:raise ValueError('需要在可信区域内过渡')
    inside=(region>=128).astype('uint8')
    if not inside.any() or inside.all():raise ValueError('请标注局部待修区域')
    weight=np.clip((cv.distanceTransform(inside,cv.DIST_L2,5)-.5)/feather,0,1)
    transition=(weight>0)&(weight<1)
    if not (weight>=1).any() or not transition.any():raise ValueError('待修区域太小，请扩大上下文')
    if np.any(cv.absdiff(base,detail)[transition]>75):
        raise ValueError('交界仍有明显差异，扩大上下文或对齐局部轮廓后重试')
    return np.uint8(np.rint(base*(1-weight)+detail*weight))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--install',action='store_true',help='仅下载并校验模型，无上传')
    p.add_argument('--cache',type=Path,default=CACHE)
    p.add_argument('plate',nargs='?')
    p.add_argument('prompts',type=Path,nargs='?')
    p.add_argument('output',type=Path,nargs='?')
    a=p.parse_args()
    if a.install:
        print(weights(a.cache,True))
        if not a.plate:return
    if not all((a.plate,a.prompts,a.output)):p.error('需要 plate prompts.json output')
    im=image(a.plate)
    model=None
    last=None
    a.output.mkdir(parents=True,exist_ok=True)
    for name,job in json.loads(a.prompts.read_text('utf-8-sig')).items():
        if not name or Path(name).name!=name or '/' in name or '\\' in name:raise ValueError('非法蒙版名')
        crop=job.pop('crop',None) or [0,0,im.shape[1],im.shape[0]]
        method=job.pop('mode','object')
        if method not in ('object','appearance','hybrid'):raise ValueError('mode 需为 object、appearance 或 hybrid')
        if method!='appearance':
            if model is None:model=Segmenter(a.cache)
            if crop!=last:model.encode(im,crop)
            last=crop
        elif crop!=[0,0,im.shape[1],im.shape[0]] or set(job)&{'box','index','band'}:
            raise ValueError('appearance 对全图取样，不能用 crop 或 box 硬截，限制范围请提供真实轮廓交集')
        out=a.output/(name+'.png')
        if out.exists():raise FileExistsError(out)
        single=job.pop('seeded',False)
        guide=job.pop('guide',None)
        band=job.pop('guide_band',12)
        sigma=job.pop('guide_sigma',1.5)
        if not len(job.get('positive',())) or not len(job.get('negative',())):
            raise ValueError('请在当前画面中同时提供主体正点和背景负点')
        if method!='object':
            optical=appearance(im,job['positive'],job['negative'],job.pop('radius',1),job.pop('min_area',1))
        if method=='appearance':
            if set(job)-{'positive','negative'}:raise ValueError('未知的像素分区参数')
            alpha=optical
        else:
            alpha=model.mask(**job)
            if method=='hybrid':alpha=support(alpha,optical,band,sigma)
            x,y,r,b=crop
            if ((x>0 and alpha[y:b,x].max()>60) or (r<im.shape[1] and alpha[y:b,r-1].max()>60)
                or (y>0 and alpha[y,x:r].max()>60) or (b<im.shape[0] and alpha[b-1,x:r].max()>60)):
                raise ValueError('蒙版碰到内部取景边缘，扩大 crop 并重算')
        if guide:
            mask=image(a.prompts.parent/guide,cv.IMREAD_GRAYSCALE)
            if mask.shape!=alpha.shape:raise ValueError('guide 须与成品图等大')
            alpha=support(alpha,mask,band,sigma)
        if single:alpha=seeded(alpha,job['positive'])
        verify_samples(alpha,job['positive'],job.get('negative',[]))
        if not np.any(alpha>100):raise ValueError('未获得可读亮区，检查提示点、遮挡和引导图')
        cv.imencode('.png',alpha)[1].tofile(out)
        print(out)
if __name__=='__main__':main()
