import cv2,numpy as np
from math import pi,sin
W,H=1920,1080
def lowlight(img):
 # fixed dark plate; hue leans towards deep midnight blue.
 L=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
 z=np.arange(256,dtype='f')/255
 levels=(z**.85)*64
 return cv2.merge([cv2.LUT(L,np.uint8(np.clip(8+1.12*levels,0,255))),cv2.LUT(L,np.uint8(4+.94*levels)),cv2.LUT(L,np.uint8(3+.83*levels))])
def glow(img,amt):
 h,w=img.shape[:2]
 a=cv2.resize(img,(w//4,h//4),interpolation=cv2.INTER_AREA)
 a=cv2.subtract(a,(50,50,50,0))
 a=cv2.addWeighted(cv2.GaussianBlur(a,(0,0),2),amt,cv2.GaussianBlur(a,(0,0),7),amt*.83,0)
 return cv2.resize(a,(w,h))
def composite(rgb,dim,m):
 if m is None:return rgb,cv2.add(rgb,glow(rgb,.071))
 mask=cv2.merge([m,m,m])
 local=cv2.multiply(rgb,mask,scale=1/255)
 orig=cv2.add(cv2.subtract(dim,cv2.multiply(dim,mask,scale=1/255)),local)
 glow1=cv2.multiply(glow(local,.20),mask,scale=1/255)
 return cv2.addWeighted(orig,1.,glow1,.45,0),cv2.addWeighted(cv2.addWeighted(orig,1.,local,.08,0),1.,glow1,1,0)
def params(camera,f,l,r,size=(W,H)):
 W,H=size
 t=(f-l)/max(1,r-l-1)
 a,b,cx,cy=camera
 k=t-.23*sin(2*pi*t)/(2*pi)
 return a+(b-a)*k, (W-1)*cx,(H-1)*cy
def zoom(img,camera,f,l,r):
 H,W=img.shape[:2]
 z,cx,cy=params(camera,f,l,r,(W,H))
 if abs(z-1)<1e-8:return img
 matrix=np.array([[1/z,0,cx*(1-1/z)],[0,1/z,cy*(1-1/z)]],dtype='float64')
 return cv2.warpAffine(img,matrix,(W,H),flags=cv2.INTER_LANCZOS4|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REFLECT_101)
