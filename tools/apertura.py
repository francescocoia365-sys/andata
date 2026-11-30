import numpy as np, subprocess
from scipy.signal import fftconvolve, butter, sosfilt, sosfiltfilt
SR=44100; rng=np.random.default_rng(31)
E2=82.41; A=np.array([82.41,110.0,164.81,220.0,277.18,329.63,440.0,554.37,659.26,880.0,1108.73,1318.5])     # la maggiore col mi al basso
EM=np.array([82.41,123.47,164.81,207.65,246.94,329.63,415.3,493.88,659.26,830.6,987.77,1318.5])            # mi maggiore
GONG=np.array([1,1.47,2.09,2.56,2.92,3.48,4.03,4.57,5.31,6.02,6.89,7.74,8.9,10.2])
D=15.0; t=np.arange(int(SR*D))/SR
def ss(a,b,x): x=np.clip((x-a)/(b-a),0,1); return x*x*(3-2*x)
def lp(x,f,order=2): return sosfilt(butter(order,f/(SR/2),output='sos'),x,axis=0)
def reverb(st,sec=6.5,wet=0.55,dark=3800):
    n=int(SR*sec); tt=np.arange(n)/SR; ir=np.stack([rng.standard_normal(n),rng.standard_normal(n)],1)*np.exp(-tt/(sec/5.5))[:,None]*np.minimum(1,tt/0.03)[:,None]
    ir=lp(ir,dark); out=np.stack([fftconvolve(st[:,0],ir[:,0]),fftconvolve(st[:,1],ir[:,1])],1); out/=np.max(np.abs(out))+1e-9
    dry=np.vstack([st,np.zeros((n-1,2))]); dry/=np.max(np.abs(dry))+1e-9; return (1-wet)*dry+wet*out
def near(f,chord): return chord[np.argmin(np.abs(np.log(chord/f)))]
def voice(f0,f1,g,amp,env,pan,beat=0.35,harm=0.0):
    """una voce che scivola da f0 a f1 seguendo g(t) (0..1); doppia, appena scordata, per il battimento"""
    out=np.zeros((len(t),2))
    for d in (0,rng.uniform(-beat,beat)):
        f=np.exp(np.log(f0)+(np.log(f1)-np.log(f0))*g)+d; ph=2*np.pi*np.cumsum(f)/SR+rng.uniform(0,6.28)
        s=np.sin(ph)+harm*np.sin(2*ph)/2+harm*np.sin(3*ph)/4; out[:,0]+=amp*env*s*(1-pan)/2; out[:,1]+=amp*env*s*(1+pan)/2
    return out
def env(at,hold,rel): 
    e=np.where(t<at,0.5-0.5*np.cos(np.pi*t/at),np.where(t<hold,1.0,np.exp(-(t-hold)/rel))); return e
def finish(st,name,total=19.0):
    st=st[:int(SR*total)]; on=int(SR*3.5); st[:on]*=((0.5-0.5*np.cos(np.linspace(0,np.pi,on)))**1.6)[:,None]; fade=int(SR*3.5); st[-fade:]*=(0.5+0.5*np.cos(np.linspace(0,np.pi,fade)))[:,None]
    st=sosfiltfilt(butter(2,28/(SR/2),btype='high',output='sos'),st,axis=0); st/=np.max(np.abs(st)); st*=0.7
    pcm=(st*32767).astype('<i2'); subprocess.run(['ffmpeg','-v','error','-y','-f','s16le','-ar',str(SR),'-ac','2','-i','-','-c:a','aac','-b:a','192k',name+'.m4a'],input=pcm.tobytes(),check=True)
    e=np.sqrt(np.convolve((st**2).mean(1),np.ones(SR//5)/(SR//5),'same')); pk=e.max()
    # quanto è "accordo" alla fine: energia sulle note di la maggiore (o mi maggiore) fra 14 e 17 s
    seg=st[int(SR*8):int(SR*11)].mean(1); X=np.abs(np.fft.rfft(seg*np.hanning(len(seg))))**2; fr=np.fft.rfftfreq(len(seg),1/SR); m=(fr>70)&(fr<2500); pc=np.round(12*np.log2(fr[m]/440)+9).astype(int)%12; ch=np.bincount(pc,weights=X[m],minlength=12); ch/=ch.sum()
    nm=['do','do#','re','re#','mi','fa','fa#','sol','sol#','la','la#','si']; top=' '.join('%s %d%%'%(nm[i],round(100*ch[i])) for i in np.argsort(-ch)[:4])
    print('%-26s 10%% a %3.1fs | picco a %4.1fs | note fra 8 e 11 s: %s'%(name,np.argmax(e>0.1*pk)/SR,np.argmax(e)/SR,top))
D2=73.42
TD=[73.42,110,146.83,185.0,220,293.66,293.66,369.99,440,440,587.33,739.99,739.99,880]      # re maggiore: re fa# la
TA=[82.41,110,164.81,220,277.18,277.18,329.63,329.63,440,554.37,554.37,659.26,659.26,880]  # la maggiore col mi al basso
def is3(f,third): x=np.log2(f/third); return abs(x-round(x))<0.02
def gong(base,targets,third,pull,g,sustain=True,rolloff=1.0,tune_from_top=False,start=0.0,skip=0,beat=0.25,hold=9.5):
    st=np.zeros((len(t),2))
    for i,r in enumerate(GONG):
        if i<skip: continue
        f0=base*r; tgt=targets[i]; f1=np.exp(np.log(f0)+pull*(np.log(tgt)-np.log(f0))); f0=np.exp(np.log(f0)+start*(np.log(tgt)-np.log(f0)))
        gi=g if not tune_from_top else ss(3.0+(len(GONG)-1-i)*0.6, 7.0+(len(GONG)-1-i)*0.6, t)
        e=env(1.8+0.2*i**0.6, hold if sustain else 4.5+0.6*i**0.5, (5.5 if sustain else 7.5)/r**0.45+1.2)
        amp=(1/r**rolloff)*(1+(1.3*np.mean(gi)*pull if is3(tgt,third) else 0))
        st+=voice(f0,f1,gi,amp,e,rng.uniform(-0.6,0.6),beat=beat)
    return st
G=ss(1.8,5.0,t); ZERO=np.zeros_like(t)
def pink(n):
    w=rng.standard_normal(n); X=np.fft.rfft(w); f=np.arange(len(X)); f[0]=1; return np.fft.irfft(X/np.sqrt(f),n)
def bp(x,f,q): w=f/(SR/2); bw=w/q; return sosfilt(butter(2,[max(1e-4,w-bw/2),min(0.99,w+bw/2)],btype='band',output='sos'),x,axis=0)
CH=[146.83,220,293.66,369.99,440,587.33,739.99,880,1174.66]          # re maggiore, aperto, dal re3 in su
def bass(at=3.5): return voice(73.42,73.42,ZERO,0.55,ss(at,at+3.5,t)*np.exp(-np.maximum(0,t-10)/4),0,beat=0.12)+voice(146.83,146.83,ZERO,0.3,ss(at,at+3,t)*np.exp(-np.maximum(0,t-10)/4),0,beat=0.15)
def air(): n=len(t); nz=np.stack([pink(n),pink(n)],1); return sosfilt(butter(2,[2500/(SR/2),9000/(SR/2)],btype='band',output='sos'),nz,axis=0)*(ss(0.5,3.0,t)*np.exp(-np.maximum(0,t-4)/3))[:,None]
# 1 gong chiaro: il gong parte già mezzo accordato e senza le parziali più basse; in tre secondi è re maggiore, e solo allora entra il basso
st=gong(146.83,[146.83,220,293.66,369.99,440,587.33,587.33,739.99,880,880,1174.66,1479.98,1479.98,1760],369.99,1.0,G,start=0.45,rolloff=0.9)
finish(reverb(lp(st,6000)+0.9*bass()*np.max(np.abs(st)),sec=5,wet=0.42,dark=5500),'1-gong-chiaro')
# 2 alba: niente di stonato. Un grappolo morbido di note della scala, vicine, che in tre secondi si allarga nella triade
st=np.zeros((len(t),2)); scale=[220,246.94,277.18,293.66,329.63,369.99,415.3,440,493.88]
for k,f1 in enumerate(CH+[293.66,440,739.99]):
    f0=scale[k%len(scale)]; st+=voice(f0,f1,ss(1.6+0.15*(k%4),4.6+0.15*(k%4),t),(1.3 if is3(f1,185.0) else 1)/(f1/146.83)**0.7,env(2.4,9.5,4.2),np.sin(k*1.7)*0.7,beat=0.2,harm=0.2)
finish(reverb(lp(st,4500)+0.8*bass()*np.max(np.abs(st)),sec=5,wet=0.45,dark=5500),'2-alba')
# 3 soffio che diventa accordo: un respiro d'aria che ha già dentro le note giuste; il rumore si ritira e resta la triade
n=len(t); nz=np.stack([pink(n),pink(n)],1); st=np.zeros((n,2)); tone=np.zeros((n,2))
for k,f in enumerate(CH):
    w=(1.3 if is3(f,185.0) else 1)/(f/146.83)**0.6; st+=bp(nz,f,30)*(ss(0.3,2.5,t)*(1-ss(2.5,6.0,t)))[:,None]*w*22; tone+=voice(f,f,ZERO,w,ss(1.8,5.0,t)*np.exp(-np.maximum(0,t-9.5)/4.2),np.sin(k*2.1)*0.6,beat=0.2)
mix=st/np.max(np.abs(st))*0.8+tone/np.max(np.abs(tone))
finish(reverb(lp(mix,5000)+0.8*bass(3.0),sec=5,wet=0.42,dark=6000),'3-soffio-che-diventa-accordo')
# 4 sciame veloce: come il THX ma breve, tutte le voci salgono, partono da note della scala e non a caso
st=np.zeros((len(t),2))
for k,f1 in enumerate(CH+CH[2:7]):
    f0=scale[(k*2)%len(scale)]*0.5*(1 if k%3 else 2); f0=min(f0,f1*0.98); st+=voice(f0,f1,ss(1.2+0.1*(k%5),4.2+0.1*(k%5),t),(1.3 if is3(f1,185.0) else 1)/(f1/146.83)**0.7,env(2.0,9.5,4.2),np.sin(k*1.3)*0.8,beat=0.3,harm=0.3)
finish(reverb(lp(st,4200)+0.9*bass(3.0)*np.max(np.abs(st)),sec=5,wet=0.42,dark=5500),'4-sciame-veloce-che-sale')
# 5 gong e luce: un solo colpo di gong morbido e basso, breve, e sopra si accende subito la triade chiara con un filo d'aria
g0=gong(73.42,TD,185.0,0.7,np.ones_like(t),sustain=False,rolloff=1.3,start=0.7); pad=np.zeros((len(t),2))
for k,f in enumerate(CH): pad+=voice(f,f,ZERO,(1.3 if is3(f,185.0) else 1)/(f/146.83)**0.65,ss(1.5,5.0,t)*np.exp(-np.maximum(0,t-9.5)/4.2),np.sin(k*2.3)*0.6,beat=0.2)
mix=lp(g0,2500)/np.max(np.abs(g0))*0.7+lp(pad,5000)/np.max(np.abs(pad))+air()/np.max(np.abs(air()))*0.05
finish(reverb(mix,sec=5,wet=0.42,dark=6000),'5-gong-e-luce')
