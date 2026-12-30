"""Screen-space captions. Handwritten main and seal use real transparent lettering."""
import base64
from pathlib import Path
import cv2
import numpy as np
from masks import image
ASSETS=Path(__file__).resolve().parents[1]/'assets'

def browser(pw):
    from playwright.sync_api import Error
    try: return pw.chromium.launch(channel='chrome',headless=True)
    except Error: return pw.chromium.launch(headless=True)

def transparent(file):
    a=image(file,cv2.IMREAD_UNCHANGED)
    if a.ndim!=3 or a.shape[2]!=4 or a[:,:,3].min()>5 or a[:,:,3].max()<160:
        raise ValueError(f'需要真实透明底的字稿 {file}')
    return a

def custom_label(spec,root,photo,style):
    from playwright.sync_api import sync_playwright
    if style=='ink':
        raw=root/spec['ink']
        mark=root/spec['seal']
        img=transparent(raw)
        transparent(mark)
        h,w=img.shape[:2]
        height=min(110,535*h/w)
        width=w*height/h
        m=71+width
        text=base64.b64encode(raw.read_bytes()).decode()
        small=base64.b64encode(mark.read_bytes()).decode()
        if raw.suffix.lower()!='.png' or mark.suffix.lower()!='.png':
            raise ValueError('行楷主字和竖排印文均需 PNG')
        body='<g id="seal"><path fill="#ba3824" d="M5 29 Q29 28 52 29 Q56 29 56 33 L55 89 L56 127 Q55 131 52 131 L5 131 Q1 131 1 127 L2 80 L1 33 Q1 29 5 29Z"/>'
        body+=f'<image filter="url(#stamptype)" x="5" y="34" width="47" height="92" preserveAspectRatio="none" xlink:href="data:image/png;base64,{small}"/></g>'
        body+=f'<image filter="url(#paper)" x="71" y="{80-height/2}" height="{height}" width="{width}" xlink:href="data:image/png;base64,{text}"/>'
    else: raise ValueError('未知题字风格')
    x,y=spec.get('xy',[78,45])
    sc=spec.get('scale',1)
    gray=cv2.cvtColor(photo[y+round(21*sc):y+round(94*sc),x+round(16*sc):x+round((16+.60*m)*sc)],cv2.COLOR_BGR2GRAY)
    low,mid,hi=np.percentile(gray,[5,50,95])
    tone=spec.get('tone','auto')
    if tone=='auto':
        tone='busy' if (hi-low>102 or low<86 and hi>155) else 'light' if mid>=131 else 'dark'
    if tone not in ('dark','busy','light'):raise ValueError(tone)
    dark=tone!='light'
    paper='#fff1d6' if dark else '#122030'
    glow='#060a13' if dark else '#fffaee'
    key='#060d19' if dark else '#fffbed'
    pad=f'<rect x="3" y="17" width="{m+48}" height="156" rx="14" fill="#081424" fill-opacity=".74" stroke="#ffe6bd" stroke-width="1.4" stroke-opacity=".74"/>' if tone=='busy' else ''
    template=(ASSETS/'label.svg').read_text(encoding='utf8')
    for k,v in dict(paper=paper,glow=glow,key=key,pad=pad,body=body).items():
        template=template.replace('{'+k+'}',v)
    with sync_playwright() as pw:
        b=browser(pw)
        page=b.new_page(viewport={'width':718,'height':190},device_scale_factor=2)
        page.set_content('<style>body{background:none;margin:0}svg{display:block;width:718px;height:190px}</style>'+template)
        page.evaluate('document.fonts.ready')
        data=page.screenshot(omit_background=True)
        b.close()
    return cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_UNCHANGED)

def label(s,root,photo,style):
    H,W=photo.shape[:2]
    if 'label' not in s:return None
    spec=s['label']
    x,y=spec.get('xy',[78,45])
    scale=spec.get('scale',1)
    w,h=round(431*scale),round(114*scale)
    if min(x,y)<0 or min(w,h)<1 or x+w>W or y+h>H:raise ValueError('题字越界')
    if style=='font':
        from offline import caption
        a=caption(spec,photo)
    elif style=='ready':
        a=transparent(root/spec['png'])
        if abs(a.shape[1]/a.shape[0]-718/190)>.05:
            raise ValueError('整张题字层须为 718:190 比例，留透明边')
    else:
        a=custom_label(spec,root,photo,style)
    opacity=a[:,:,3].astype('f')/255
    rgb=cv2.resize(a[:,:,:3]*opacity[:,:,None],(w,h),interpolation=cv2.INTER_AREA)
    opacity=cv2.resize(opacity,(w,h),interpolation=cv2.INTER_AREA)[:,:,None]
    return x,y,rgb,opacity

def place(img,mark,onset,reveal,f):
    if mark is None or f<onset:return img
    x,y,rgb,a=mark
    t=min(1,(f-onset+1)/6)
    gain=t*t*(3-2*t)*(.81+.19*min(1,max(0,(f-reveal+2)/3)))
    p=img[y:y+rgb.shape[0],x:x+rgb.shape[1]]
    p[:]=np.clip(np.rint(p*(1-a*gain)+rgb*gain),0,255).astype('u1')
    return img
