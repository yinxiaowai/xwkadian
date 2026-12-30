"""Local text plates for video. Requires only Pillow and the supplied OFL typeface."""
from pathlib import Path
from functools import lru_cache
from PIL import Image, ImageDraw, ImageFont, ImageFilter
import numpy as np
import cv2
FONT=Path(__file__).resolve().parents[1]/'assets/SourceHanSerifCN-SemiBold.otf'
R=2
@lru_cache(maxsize=48)
def face(size):
    return ImageFont.truetype(str(FONT),max(1,round(size*R)))

def lettering(text,em,tracking,tint,limit,small=False,outline=0,edge='#07101b'):
    text=text.strip()
    if not text or '\n' in text:raise ValueError('需要非空的单行文字')
    w=0
    chars=[]
    for i,ch in enumerate(text):
        if ch.isspace():
            w+=em*(.9 if ch=='　' else .32)*R
            continue
        latin=ch.isascii() and ch.isalnum()
        f=face(em*((1.04 if small else 1.15) if latin else 1.0))
        if bytes(f.getmask(ch))==bytes(f.getmask(chr(0x10ffff))):
            raise ValueError('内置字体缺字，请换用含该字符的获授权字库 '+ch)
        if i and not text[i-1].isspace():
            w+=R*(em*.044 if latin and text[i-1].isascii() else tracking)
        chars.append((f,w,ch))
        w+=f.getlength(ch)
    im=Image.new('RGBA',(round(w+em*R*2),round(em*R*2)))
    d=ImageDraw.Draw(im)
    for f,x,ch in chars:
        d.text((round(em*R+x),round(1.35*em*R)),ch,anchor='ls',font=f,fill=tint,stroke_width=round(outline*R),stroke_fill=edge)
    box=im.getbbox()
    if not box:raise ValueError('未能排出文字')
    im=im.crop(box)
    if im.width>limit*R:im=im.resize((round(limit*R),round(limit*R*im.height/im.width)),Image.Resampling.LANCZOS)
    return im

def endcard(title,credit,path,size=(1920,1080)):
    W,H=size
    title=title.strip()
    credit=credit.strip()
    if not title:raise ValueError('需要主题')
    im=Image.new('RGBA',(W*R,H*R),'black')
    n=len(title)
    rows=[(lettering(title,44 if n>8 else 49 if n>5 else 54,6 if n>8 else 14 if n>5 else 21,'#f4f0e6',min(960,round(W*.75))),H/2-29 if credit else H/2)]
    if credit:rows.append((lettering(credit,30,5,'#d4ccc0',650,True),H/2+38))
    for row,y in rows:
        im.alpha_composite(row,((im.width-row.width)//2,round(y*R-row.height/2)))
    im.convert('RGB').resize((W,H),Image.Resampling.LANCZOS).save(path)

def caption(spec,photo):
    x,y=spec.get('xy',[78,45])
    sc=spec.get('scale',1)
    s=spec['text'].strip()
    w=min(364,round(len(s)*46))
    lum=cv2.cvtColor(photo[y+round(21*sc):y+round(96*sc),x+round(16*sc):x+round((w+16)*sc)],cv2.COLOR_BGR2GRAY)
    lo,mid,hi=np.percentile(lum,[5,50,95])
    tone=spec.get('tone','auto')
    if tone=='auto':tone='busy' if hi-lo>102 or (lo<86 and hi>155) else 'light' if mid>=131 else 'dark'
    if tone not in ('dark','light','busy'):raise ValueError('tone 需为 dark/light/busy/auto')
    light=tone=='light'
    row=lettering(s,44,5,'#122030' if light else '#fff1d6',380,True,1.15,'#fffbed' if light else '#07101b')
    panel=Image.new('RGBA',(431*R,114*R))
    if tone=='busy':
        ImageDraw.Draw(panel).rounded_rectangle((3*R,19*R,row.width+30*R,95*R),radius=7*R,fill=(8,18,33,192))
    at=(16*R,round(57*R-row.height/2))
    shadow=Image.new('RGBA',panel.size)
    shadow.paste((255,252,238,140) if light else (0,0,0,200),(at[0],at[1]+2*R,at[0]+row.width,at[1]+2*R+row.height),row.getchannel('A'))
    panel.alpha_composite(shadow.filter(ImageFilter.GaussianBlur(2.2*R)))
    panel.alpha_composite(row,at)
    return cv2.cvtColor(np.asarray(panel),cv2.COLOR_RGBA2BGRA)
