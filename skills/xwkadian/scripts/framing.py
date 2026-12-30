"""One canvas per film. Author masks only after the exact framing is approved."""
from pathlib import Path
from math import gcd,isfinite
import cv2
import numpy as np
from PIL import Image, ImageOps

SIZES={'16:9':(1920,1080),'9:16':(1080,1920),'3:4':(1080,1440)}
DEFAULT='16:9'
def canvas(aspect=DEFAULT):
    if aspect not in SIZES:raise ValueError('画幅需为 '+', '.join(SIZES))
    return SIZES[aspect]

def photo(path):
    # Same upright pixels in scan, arrange, check and render. Masks retain their own raw alpha.
    with Image.open(path) as src:
        if src.format=='JPEG' and src.getexif().get(274,1)==1:
            # Same legacy JPEG decoder when there is no EXIF transform.
            decoded=cv2.imdecode(np.fromfile(path,dtype=np.uint8),cv2.IMREAD_COLOR)
            if decoded is not None:return decoded
        upright=ImageOps.exif_transpose(src)
        a=np.asarray(upright.convert('RGB'))
    return cv2.cvtColor(a,cv2.COLOR_RGB2BGR)

def keep(w,h,size):
    ratio=(w*size[1])/(h*size[0])
    return min(ratio,1/ratio)

def crop_rect(w,h,size,center=(.5,.5),crop_zoom=1):
    x,y=center
    if not(0<=x<=1 and 0<=y<=1):raise ValueError('center 必须是 0 到 1 的相对坐标')
    W,H=size
    if not isfinite(crop_zoom) or crop_zoom<1:raise ValueError('crop_zoom 应为不小于 1 的有限数')
    g=gcd(W,H)
    rw,rh=W//g,H//g
    factor=int(min(w/rw,h/rh)/crop_zoom)
    if factor<1:raise ValueError('图片太小，不能按目标比例截取清晰画面')
    cw,ch=rw*factor,rh*factor
    return max(0,min(w-cw,round(x*w-cw/2))),max(0,min(h-ch,round(y*h-ch/2))),cw,ch

def thumbnail(a,size):
    w,h=size
    z=min(w/a.shape[1],h/a.shape[0])
    tile=np.full((h,w,3),(24,20,18),np.uint8)
    small=cv2.resize(a,(max(1,round(a.shape[1]*z)),max(1,round(a.shape[0]*z))),interpolation=cv2.INTER_AREA)
    hh,ww=small.shape[:2]
    x,y=(w-ww)//2,(h-hh)//2
    tile[y:y+hh,x:x+ww]=small
    return tile

def compare(a,i):
    """Before any selection: show real central crops side by side, not scores."""
    h,w=a.shape[:2]
    row=np.full((290,906,3),(24,20,18),np.uint8)
    row[8:248,8:248]=thumbnail(a,(240,240))
    cv2.putText(row,f'#{i:03}   {w} x {h}',(10,272),0,.54,(217,217,217),1,cv2.LINE_AA)
    for aspect,at,box in [('16:9',258,(304,171)),('9:16',572,(135,240)),('3:4',717,(180,240))]:
        size=canvas(aspect)
        try:x,y,cw,ch=crop_rect(w,h,size)
        except ValueError:continue
        top=8+(240-box[1])//2
        row[top:top+box[1],at:at+box[0]]=cv2.resize(a[y:y+ch,x:x+cw],box,interpolation=cv2.INTER_AREA)
        cv2.putText(row,f'{aspect}  {keep(w,h,size):.0%}',(at,272),0,.52,(183,215,241),1,cv2.LINE_AA)
    return row

def scaled(a,size):
    if (a.shape[1],a.shape[0])==size:return a
    return cv2.resize(a,size,interpolation=cv2.INTER_AREA if size[0]<a.shape[1] else cv2.INTER_LANCZOS4)

def check_bounds(box,camera):
    if box is None:return
    p,q,r,s=box
    if not (0<=p<r<=1 and 0<=q<s<=1):raise ValueError('保护范围必须在原图内，依次为左、上、右、下')
    a,b,x,y=camera
    for z in (a,b):
        if min(x+(p-x)*z,y+(q-y)*z)<-1e-6 or max(x+(r-x)*z,y+(s-y)*z)>1.000001:
            raise ValueError('微缩放会裁掉保护区。移动锚点、调小倍率或固定镜头。')

def protected_crop(box,wh,bounds):
    if box is None:return None
    check_bounds(box,[1,1,.5,.5])
    w,h=wh
    x,y,cw,ch=bounds
    left,top,right,bottom=box
    rect=((left*w-x)/cw,(top*h-y)/ch,(right*w-x)/cw,(bottom*h-y)/ch)
    if min(rect[:2])< -1e-6 or max(rect[2:])>1.000001:
        raise ValueError('当前裁剪会截断保护区。移动裁框、减少取景放大或换同场照片。')
    return [max(0,min(1,n)) for n in rect]

def frame(a,size,s,strict=True):
    W,H=size
    h,w=a.shape[:2]
    method=s.get('fit') or 'crop'
    box=s.get('protect')
    cam=s.get('camera') or [1,1,.5,.5]
    if method not in ('crop','prepared'):
        raise ValueError('必须统一满幅裁剪。fit 只支持 crop 或经核实的 prepared 扩景稿')
    bounds=crop_rect(w,h,size,s.get('center',(.5,.5)),s.get('crop_zoom',1))
    x,y,cw,ch=bounds
    if strict and (cw!=w or ch!=h or method=='prepared') and box is None:
        raise ValueError('请用 protect 标明必须保留的主体和关键亮区，再按内容满幅裁剪')
    check_bounds(protected_crop(box,(w,h),bounds),cam)
    if cw<W or ch<H:print(f'检查放大清晰度：取景 {cw}×{ch} → {W}×{H}')
    return scaled(a[y:y+ch,x:x+cw],size),bounds

def shot_frame(root,s,aspect=DEFAULT,strict=True):
    path=Path(root)/s['image']
    size=canvas(aspect)
    try:
        a=photo(path)
        if 'source_crop' in s:
            if (a.shape[1],a.shape[0])!=size:
                raise ValueError('定稿尺寸与全片不一致，需重新 arrange，禁止二次裁切')
            check_bounds(s.get('protect'),s['camera'])
            return a
        return frame(a,size,s,strict)[0]
    except ValueError as err:raise ValueError(f'{path.name} · {err}') from err
