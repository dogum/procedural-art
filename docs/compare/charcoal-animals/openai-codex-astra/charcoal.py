"""A dry drawing medium. Coordinates are in half-size sheet units; density is 0..1."""
import math
import random

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter, map_coordinates

S = 2
W, H = 600, 800
Y, X = np.mgrid[:H*S, :W*S].astype(np.float32) / S


def points(p):
    if isinstance(p, str):
        return [tuple(map(float, xy.split(','))) for xy in p.split()]
    return list(p)


def curve(p, closed=False, step=3.2):
    """Chord-length Hermite interpolation, with the tangent killed at acute cusps."""
    p = np.asarray(points(p), dtype=float)
    if len(p) < 2:
        return p
    prev = np.roll(p, 1, axis=0)
    nxt = np.roll(p, -1, axis=0)
    if not closed:
        prev[0], nxt[-1] = p[0], p[-1]
    d0 = np.maximum(1e-6, np.linalg.norm(p - prev, axis=1))[:, None]
    d1 = np.maximum(1e-6, np.linalg.norm(nxt - p, axis=1))[:, None]
    tangent = 0.47 * ((p - prev) / d0 + (nxt - p) / d1)
    if not closed:
        tangent[0] *= 1.7
        tangent[-1] *= 1.7
    out = []
    for i in range(len(p) if closed else len(p)-1):
        j = (i+1) % len(p)
        n = max(2, math.ceil(d1[i,0] / step))
        t = np.arange(n)[:,None] / n
        h = t*t*(3-2*t)
        out.append((1-h)*p[i] + h*p[j] + d1[i]*(t*(1-t)**2*tangent[i] + (t-1)*t*t*tangent[j]))
    return np.vstack(out + [p[:1] if closed else p[-1:]])


def oval(x, y, rx, ry, tilt=0):
    t = np.arange(32)*math.tau/32
    a = math.radians(tilt)
    u, v = rx*np.cos(t), ry*np.sin(t)
    return list(zip(x+u*np.cos(a)-v*np.sin(a), y+u*np.sin(a)+v*np.cos(a)))


def cloud(rng, size, amplitude=1):
    n, m = max(3, H*S//size+1), max(3, W*S//size+1)
    tile = rng.normal(0, 1, (n, m)).astype('float32')
    return np.asarray(Image.fromarray(tile).resize((W*S,H*S), Image.Resampling.BICUBIC)) * amplitude


def ribbon(draw, path, width, value, phase=0.):
    p = np.asarray(path, dtype=float)
    if len(p) < 2:
        return
    t = np.linspace(0,1,len(p))
    d = np.gradient(p, axis=0)
    v = np.hypot(d[:,0],d[:,1]) + 1e-8
    normal = np.stack((-d[:,1]/v,d[:,0]/v),axis=1)
    pressure = (0.08 + .92*np.sin(math.pi*t)**.55) * (1+.12*np.sin(7*t+phase))
    offset = normal*(width*.5*pressure[:,None])
    hull = np.concatenate((p+offset, (p-offset)[::-1])) * S
    draw.polygon(list(map(tuple,hull)), fill=int(value))


class Sheet:
    def __init__(self, seed):
        self.r = random.Random(seed)
        self.n = np.random.default_rng(seed)
        self.ink = Image.new('L',(W*S,H*S))
        self.pen = ImageDraw.Draw(self.ink)
        self.mottle = cloud(self.n, 57) + cloud(self.n, 17,.55)
        self.fine = cloud(self.n, 5,.55)
        self.dx = cloud(self.n, 30,1.05) + cloud(self.n, 7,.57)
        self.dy = cloud(self.n, 29,1.05) + cloud(self.n, 6,.57)

    def line(self, p, w, val, echo=0):
        """One pressure stroke, optionally a searching second stroke alongside it."""
        p = curve(p)
        if echo:
            q = p + self.n.normal(0,.55,(len(p),2)) + (self.r.uniform(-echo,echo),self.r.uniform(-echo,echo))
            ribbon(self.pen,q,w*.56,255*val*.66)
        ribbon(self.pen,p,w,255*val,self.r.random()*6)

    def lines(self, paths, w, val, echo=0):
        for p in paths:
            self.line(p,w,val,echo)

    def drag(self, p, width, pressure):
        """Deposit (positive) or lift (negative) a fraction of the local charcoal."""
        p = np.asarray(p)
        lo = np.maximum(0,np.floor((p.min(axis=0)-width)*S-2).astype(int))
        hi = np.minimum((W*S,H*S),np.ceil((p.max(axis=0)+width)*S+3).astype(int))
        if np.any(hi <= lo):
            return
        mask = Image.new("L",tuple(hi-lo))
        ribbon(ImageDraw.Draw(mask),p-lo/S,width,abs(pressure)*255)
        self.ink.paste(254 if pressure>0 else 0,(*lo,*hi),mask)

    def hatch(self, left, right, n, width, pressure, span=(.24,.95)):
        """Pull strokes between two gesture guides. Each begins and lifts separately."""
        def guide(raw):
            p = curve(raw,step=1.4)
            d = np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
            t = np.linspace(0,d[-1],56)
            return np.column_stack([np.interp(t,d,p[:,j]) for j in range(2)])
        a, b = guide(left), guide(right)
        for i in range(n):
            u = (i+self.r.random())/n
            p = a*(1-u)+b*u
            length = self.r.uniform(*span)
            k = int(self.r.uniform(0,1-length)*len(p))
            p = p[k:k+max(3,int(length*len(p)))].copy()
            drift = self.r.uniform(-1.6,1.6)
            p[:,0] += drift*np.sin(np.linspace(0,math.pi,len(p)))
            self.drag(p,width*self.r.uniform(.52,1.45),pressure*self.r.uniform(.44,1.))

    def dab(self, x, y, rx, ry, val, tilt=0):
        p = np.asarray(oval(x,y,rx,ry,tilt))*S
        self.pen.polygon(list(map(tuple,p)),fill=int(255*val))

    def mass(self, p, base, *, model=.20, pools=(), softness=.9, broken=.045, opacity=1.0):
        """Rubbed-in silhouette. Side lighting derives from two displaced soft masks.
        Pools are (x,y,x spread,y spread,density change[, angle in degrees]).
        """
        p = curve(p, closed=True)
        lo = np.maximum(0,np.floor(p.min(axis=0)*S-32).astype(int))
        hi = np.minimum((W*S,H*S),np.ceil(p.max(axis=0)*S+32).astype(int)+1)
        box = (*lo,*hi)
        mask = Image.new('L',tuple(hi-lo))
        ImageDraw.Draw(mask).polygon(list(map(tuple,p*S-lo)),fill=255)
        mask = np.asarray(mask,dtype='float32')/255
        sl = np.s_[lo[1]:hi[1],lo[0]:hi[0]]
        x, y = X[sl], Y[sl]
        if softness:
            mask = gaussian_filter(mask,softness*S)
        size = min(max(min(hi-lo)*.08,3),29)
        bulk = gaussian_filter(mask,size)
        # Exposure at the top/left rim and compressed charcoal at the lower rim.
        v, u = np.gradient(bulk)
        tone = base-model*size*(2.45*v+1.75*u)
        for cx,cy,rx,ry,add,*angle in pools:
            a = math.radians(angle[0] if angle else 0)
            xx, yy = x-cx, y-cy
            tone += add*np.exp(-.5*(((xx*np.cos(a)+yy*np.sin(a))/rx)**2+
                                      ((yy*np.cos(a)-xx*np.sin(a))/ry)**2))
        tone += broken*(self.mottle[sl]+self.fine[sl])
        under = np.asarray(self.ink.crop(box),dtype='float32')/255
        alpha = mask*opacity
        layer = under*(1-alpha)+np.clip(tone,0,.99)*alpha
        self.ink.paste(Image.fromarray(np.uint8(layer*255)),tuple(lo))
        return Patch(self,p,lo,hi,mask,np.clip(tone,0,.99))

    def haze(self,x,y,rx,ry,val,angle=0):
        """Dust on the bare sheet, laid on with a thumb."""
        a = math.radians(angle)
        xx, yy = X-x, Y-y
        d = ((xx*np.cos(a)+yy*np.sin(a))/rx)**2 + ((yy*np.cos(a)-xx*np.sin(a))/ry)**2
        ink = np.asarray(self.ink,dtype='float32')/255
        ink += (1-ink)*np.exp(-.5*d)*val*np.clip(.94+.12*self.mottle,0,1.4)
        self.ink.paste(Image.fromarray(np.uint8(255*np.clip(ink,0,1))))

    def wipe(self,x,y,rx,ry,amount,angle=0):
        """Pick charcoal back up with a kneaded eraser, feathering its edges."""
        a = math.radians(angle)
        xx, yy = X-x,Y-y
        d = ((xx*np.cos(a)+yy*np.sin(a))/rx)**2 + ((yy*np.cos(a)-xx*np.sin(a))/ry)**2
        ink = np.asarray(self.ink,dtype="float32")
        ink *= 1-np.clip(amount*np.exp(-.5*d)*(1+.055*self.mottle),0,1)
        self.ink.paste(Image.fromarray(np.uint8(ink)))

    def ground(self, cx, cy, width, depth, strength=.38):
        self.haze(cx,cy,width,depth,strength)
        for _ in range(130):
            x, y = self.r.gauss(cx,width*.7), self.r.gauss(cy,depth*.56)
            z = math.exp(-.5*(((x-cx)/width)**2+((y-cy)/depth)**2))
            d = self.r.uniform(4,34)
            self.line([(x-d,y+1),(x,y),(x+d*.6,y+self.r.uniform(-1.4,.6))],
                      self.r.uniform(.2,1.65),z*self.r.uniform(.10,.32))

    def save(self,path):
        # A small lateral drift breaks mechanically smooth outlines. Paper tooth
        # punches through even the dark side, in proportion to charcoal load.
        k = np.asarray(self.ink,dtype='float32')/255
        k = map_coordinates(k,[Y*S+self.dy,X*S+self.dx],order=1,mode='nearest')
        dust = self.n.normal(0,1,k.shape).astype('float32')
        tooth = .57*dust + .36*cloud(self.n,3) + .10*cloud(self.n,7)
        k += (.018*np.sin(np.pi*k)+.013*k)*self.mottle
        k -= np.sqrt(np.clip(k,0,1))*(
            .082*tooth + .16*np.maximum(0,tooth-.62) + .012)
        k = np.clip(k,0,1)
        sheet = 1.8*cloud(self.n,100)+1.0*cloud(self.n,18)+1.0*cloud(self.n,3)+2.8*dust
        rgb = np.stack([v+sheet-(v-b)*k for v,b in zip((222,215,202),(26,25,24))],axis=2)
        Image.fromarray(np.uint8(np.clip(rgb,0,255))).save(path)


class Patch:
    def __init__(self, sheet, p, lo, hi, mask, tone):
        self.s, self.p, self.lo, self.hi = sheet,p,lo,hi
        self.mask, self.tone = mask,tone

    def grain(self, count, flow, length=10, width=1, scatter=12, curl=.10,
              contrast=.18, light=.25, fringe=0, bunch=1):
        """Flow-guided bundles. Angle anchors give the direction at landmarks.
        Brush tips may run past the silhouette when fringe is nonzero.
        """
        s, r = self.s, self.s.r
        anchors = np.asarray(flow if not isinstance(flow,(int,float)) else [(0,0,flow)])
        theta = np.deg2rad(anchors[:,2])
        ay, ax = np.nonzero(self.mask[::2,::2]>.46)
        if not len(ax):
            return
        inds = s.n.integers(0,len(ax),max(1,count//bunch))
        for i in inds:
            ix, iy = ax[i]*2,ay[i]*2
            x, y = (ix+self.lo[0])/S,(iy+self.lo[1])/S
            weight = 1/(95+((anchors[:,0]-x)**2+(anchors[:,1]-y)**2))**1.55
            ang = math.atan2(weight@np.sin(theta),weight@np.cos(theta))
            ang += math.radians(r.gauss(0,scatter))
            l = length*r.uniform(.44,1.63)
            bend = l*curl*r.uniform(-.6,1.3)
            c, sn = math.cos(ang),math.sin(ang)
            target = self.tone[iy,ix]
            lift = -1 if r.random()<light else 1
            value = np.clip(target+lift*r.uniform(.13,1.45)*contrast,0,.99)*255
            for b in range(bunch):
                nudge = (b-(bunch-1)*.5)*r.uniform(.85,1.55)
                x0 = x-sn*nudge+c*r.uniform(-1,1)*b
                y0 = y+c*nudge+sn*r.uniform(-1,1)*b
                ll = l*r.uniform(.78,1.17)
                t = np.linspace(-.35,.65,7)
                wave = (t+.35)**2*bend
                p = np.column_stack((x0+c*t*ll-sn*wave,y0+sn*t*ll+c*wave))
                if not fringe or r.random()>fringe:
                    mx = np.clip((p[:,0]*S-self.lo[0]).astype(int),0,self.mask.shape[1]-1)
                    my = np.clip((p[:,1]*S-self.lo[1]).astype(int),0,self.mask.shape[0]-1)
                    p = p[self.mask[my,mx]>.45]
                ribbon(s.pen,p,width*r.uniform(.42,1.72),value,r.random()*6)
