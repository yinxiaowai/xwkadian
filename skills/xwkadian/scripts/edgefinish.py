"""Subpixel contour sampling and a single, inward-only matte finish."""
import cv2 as cv
import numpy as np

def trace_coverage(line, height, smooth_px=0., half_width=1., across=False):
    """Alpha below dense y(x), or to the right of x(y). Coordinates in delivery pixels.
    Only smooth a verified continuous curve. Split at genuine steps, holes and corners first.
    """
    line=np.asarray(line,dtype=np.float32)
    if (line.ndim!=1 or line.size<2 or not np.isfinite(line).all()
            or not np.isfinite([smooth_px,half_width]).all() or smooth_px<0 or half_width<=0):
        raise ValueError('检查亚像素轮廓坐标、平滑半径和过渡宽度')
    if smooth_px:
        line=cv.GaussianBlur(line[None,:],(0,1),smooth_px,borderType=cv.BORDER_REPLICATE)[0]
    # Keep the transition about equally wide on slopes and near-horizontal sections.
    normal=np.sqrt(1+np.minimum(np.abs(np.gradient(line)),3.)**2)
    d=np.arange(height,dtype=np.float32)[:,None]-line[None,:]
    t=np.clip(.5+d/(2*half_width*normal),0.,1.)
    a=t*t*(3-2*t)
    return a.T if across else a

def inside_aa(alpha,sigma=.88):
    """Reduce stair steps near sharp boundaries only. Alpha cannot increase anywhere."""
    if alpha.ndim!=2 or alpha.dtype!=np.uint8:raise ValueError('需要单通道 8 位蒙版')
    sigma=float(sigma)
    if not np.isfinite(sigma) or sigma<0:raise ValueError('内侧柔边参数必须是非负有限数')
    if not sigma:return alpha
    sigma=min(sigma,1.2)
    # A thin strand has no nearby opaque 3x3 core. Keep it, even beside a hole.
    core=cv.erode(alpha,np.ones((3,3),np.uint8))
    near=cv.dilate(core,np.ones((5,5),np.uint8))
    edge=cv.morphologyEx(alpha,cv.MORPH_GRADIENT,np.ones((3,3),np.uint8))
    use=(near>150)&(edge>68)&(alpha>0)
    if not use.any():return alpha
    blurred=cv.GaussianBlur(alpha,(7,7),sigma,borderType=cv.BORDER_REPLICATE)
    # Bound the inward loss. Neither the background nor any cut-out receives new light.
    return np.where(use,cv.min(alpha,cv.max(blurred,cv.subtract(alpha,105))),alpha).astype(np.uint8)

def positive_soft(spec):
    if isinstance(spec,list):return max((positive_soft(q) for q in spec),default=0.)
    return float(spec.get('soft',0)) if isinstance(spec,dict) else 0.

def finish(s,parts,raw):
    # Pre-existing positive soft settings select the single pass. Do not repeat it.
    legacy=max((positive_soft(s['masks'][k]) for k in parts),default=0.)
    return inside_aa(raw,s.get('edge_aa',legacy or .88))
