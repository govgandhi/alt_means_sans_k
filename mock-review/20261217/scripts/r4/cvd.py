"""Simulate deuteranopia/protanopia (Machado 2009, severity 1) and grayscale for figure PNGs; report pairwise dE of palette colours."""
import sys, numpy as np
from PIL import Image
M = {"deutan": np.array([[0.367322,0.860646,-0.227968],[0.280085,0.672501,0.047413],[-0.011820,0.042940,1.032940]]),
     "protan": np.array([[0.152286,1.052583,-0.204868],[0.114503,0.786281,0.099216],[-0.003882,-0.048116,1.051998]]),
     "tritan": np.array([[1.255528,-0.076749,-0.178779],[-0.078411,0.930809,0.147602],[0.004733,0.691367,0.303900]])}
def lin(c): c=c/255.0; return np.where(c<=0.04045,c/12.92,((c+0.055)/1.055)**2.4)
def delin(c): c=np.clip(c,0,1); return 255*np.where(c<=0.0031308,12.92*c,1.055*c**(1/2.4)-0.055)
def sim(rgb,kind): return delin(lin(rgb)@M[kind].T)
def lab(rgb):
    c=lin(np.asarray(rgb,float)); X=c@np.array([[0.4124,0.3576,0.1805],[0.2126,0.7152,0.0722],[0.0193,0.1192,0.9505]]).T
    X=X/np.array([0.95047,1,1.08883]); f=np.where(X>0.008856,np.cbrt(X),7.787*X+16/116)
    return np.array([116*f[...,1]-16,500*(f[...,0]-f[...,1]),200*(f[...,1]-f[...,2])])
def hexrgb(h): return np.array([int(h[i:i+2],16) for i in (1,3,5)],float)
if sys.argv[1]=="img":
    for p in sys.argv[2:]:
        im=np.asarray(Image.open(p).convert("RGB"),float)
        for k in ("deutan","protan"):
            Image.fromarray(sim(im,k).astype(np.uint8)).save(p.replace(".png",f"_{k}.png"))
        g=(0.299*im[...,0]+0.587*im[...,1]+0.114*im[...,2]).astype(np.uint8)
        Image.fromarray(g).save(p.replace(".png","_gray.png"))
else:
    pal={"Blue(A/BlogCat)":"#0072B2","Verm(B/orgs/AS)":"#D55E00","Green(SW/hep/Bitcoin)":"#009E73","Orange(wiki)":"#E69F00","Pink(AstroPh)":"#CC79A7","Sky(Cora)":"#56B4E9","CN gray":"#8c8c8c","black":"#0b0b0b"}
    import itertools
    rows=[]
    for (a,ha),(b,hb) in itertools.combinations(pal.items(),2):
        out=[]
        for k in (None,"deutan","protan","tritan"):
            ca,cb=hexrgb(ha),hexrgb(hb)
            if k: ca,cb=sim(ca,k),sim(cb,k)
            out.append(np.linalg.norm(lab(ca)-lab(cb)))
        ga=0.299*hexrgb(ha)[0]+0.587*hexrgb(ha)[1]+0.114*hexrgb(ha)[2]; gb=0.299*hexrgb(hb)[0]+0.587*hexrgb(hb)[1]+0.114*hexrgb(hb)[2]
        rows.append((min(out[1:]),a,b,out,abs(ga-gb)))
    rows.sort()
    print("pair | dE normal deutan protan tritan | |gray diff| (0-255)")
    for m,a,b,o,g in rows[:14]: print(f"{a:22s} {b:22s} " + " ".join(f"{x:5.1f}" for x in o) + f"  gray {g:5.1f}")
