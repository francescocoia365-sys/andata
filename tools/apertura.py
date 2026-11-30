import numpy as np, subprocess
from scipy.signal import fftconvolve, butter, sosfilt, sosfiltfilt
SR=44100; rng=np.random.default_rng(31)
E2=82.41; A=np.array([82.41,110.0,164.81,220.0,277.18,329.63,440.0,554.37,659.26,880.0,1108.73,1318.5])     # la maggiore col mi al basso
EM=np.array([82.41,123.47,164.81,207.65,246.94,329.63,415.3,493.88,659.26,830.6,987.77,1318.5])            # mi maggiore
GONG=np.array([1,1.47,2.09,2.56,2.92,3.48,4.03,4.57,5.31,6.02,6.89,7.74,8.9,10.2])
D=11.6; t=np.arange(int(SR*D))/SR
def ss(a,b,x): x=np.clip((x-a)/(b-a),0,1); return x*x*(3-2*x)
def lp(x,f,order=2): return sosfilt(butter(order,f/(SR/2),output='sos'),x,axis=0)
def reverb(st,sec=6.5,wet=0.55,dark=3800):
    n=int(SR*sec); tt=np.arange(n)/SR; ir=np.stack([rng.standard_normal(n),rng.standard_normal(n)],1)*np.exp(-tt/(sec/5.5))[:,None]*np.minimum(1,tt/0.03)[:,None]
    ir=lp(ir,dark); out=np.stack([fftconvolve(st[:,0],ir[:,0]),fftconvolve(st[:,1],ir[:,1])],1); out/=np.max(np.abs(out))+1e-9
    dry=np.vstack([st,np.zeros((n-1,2))]); dry/=np.max(np.abs(dry))+1e-9; return (1-wet)*dry+wet*out
def near(f,chord): return chord[np.argmin(np.abs(np.log(chord/f)))]
def voice(f0,f1,g,amp,env,pan,beat=0.35,harm=0.0,beat0=0.0,bg=None,spread=False):
    """una voce che scivola da f0 a f1 seguendo g(t) (0..1); doppia, appena scordata, per il battimento"""
    out=np.zeros((len(t),2))
    for j,d in enumerate((0,rng.uniform(-beat,beat))):
        f=np.exp(np.log(f0)+(np.log(f1)-np.log(f0))*g)+d+(beat0*(1-bg) if (j and beat0) else 0); ph=2*np.pi*np.cumsum(f)/SR+rng.uniform(0,6.28)
        s=np.sin(ph)+harm*np.sin(2*ph)/2+harm*np.sin(3*ph)/4; pj=-pan if (j and spread) else pan   # spread: la gemella va all'altro orecchio, il battimento sta fra le due orecchie
        out[:,0]+=amp*env*s*(1-pj)/2; out[:,1]+=amp*env*s*(1+pj)/2
    return out
def env(at,hold,rel): 
    e=np.where(t<at,0.5-0.5*np.cos(np.pi*t/at),np.where(t<hold,1.0,np.exp(-(t-hold)/rel))); return e
def finish(st,name,total=11.6):
    st=st[:int(SR*total)]; on=int(SR*5.2); st[:on]*=((0.5-0.5*np.cos(np.linspace(0,np.pi,on)))**1.6)[:,None]; fade=int(SR*3.6); st[-fade:]*=(0.5+0.5*np.cos(np.linspace(0,np.pi,fade)))[:,None]
    st=sosfiltfilt(butter(2,28/(SR/2),btype='high',output='sos'),st,axis=0); st/=np.max(np.abs(st)); st*=0.7
    pcm=(st*32767).astype('<i2'); subprocess.run(['ffmpeg','-v','error','-y','-f','s16le','-ar',str(SR),'-ac','2','-i','-','-c:a','aac','-b:a','192k',name+'.m4a'],input=pcm.tobytes(),check=True)
    e=np.sqrt(np.convolve((st**2).mean(1),np.ones(SR//5)/(SR//5),'same')); pk=e.max()
    # quanto è "accordo" alla fine: energia sulle note di la maggiore (o mi maggiore) fra 14 e 17 s
    seg=st[int(SR*4):int(SR*6.5)].mean(1); X=np.abs(np.fft.rfft(seg*np.hanning(len(seg))))**2; fr=np.fft.rfftfreq(len(seg),1/SR); m=(fr>70)&(fr<2500); pc=np.round(12*np.log2(fr[m]/440)+9).astype(int)%12; ch=np.bincount(pc,weights=X[m],minlength=12); ch/=ch.sum()
    nm=['do','do#','re','re#','mi','fa','fa#','sol','sol#','la','la#','si']; top=' '.join('%s %d%%'%(nm[i],round(100*ch[i])) for i in np.argsort(-ch)[:4])
    print('%-26s 10%% a %3.1fs | picco a %4.1fs | note fra 4 e 6,5 s: %s'%(name,np.argmax(e>0.1*pk)/SR,np.argmax(e)/SR,top))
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
ZERO=np.zeros_like(t)
def pink(n):
    w=rng.standard_normal(n); X=np.fft.rfft(w); f=np.arange(len(X)); f[0]=1; return np.fft.irfft(X/np.sqrt(f),n)
def bp(x,f,q): w=f/(SR/2); bw=w/q; return sosfilt(butter(2,[max(1e-4,w-bw/2),min(0.99,w+bw/2)],btype='band',output='sos'),x,axis=0)
CH=[146.83,220,293.66,369.99,440,587.33,739.99,880,1174.66]          # re maggiore, aperto
HOLD=6.3; REL=1.3                                                    # l'accordo resta fino a 15 s, poi una coda lunga
n=len(t); n0=int(SR*10.6); nz=np.vstack([np.stack([pink(n0),pink(n0)],1),np.zeros((n-n0,2))]);   # il soffio è finito a 7,5 s: stessa semina di prima, così il suono resta quello
st=np.zeros((n,2)); tone=np.zeros((n,2)); settle=ss(1.2,4.2,t); straight=ss(0.8,3.8,t)
for k,f in enumerate(CH):
    w=(2.1 if is3(f,185.0) else 1)/(f/146.83)**0.85                                        # più scuro: gli acuti pesano meno; la terza un po' di più
    st+=bp(nz,f,30)*(ss(0.5,3.6,t)*(1-ss(3.6,7.5,t)))[:,None]*w*22
    cents=(1 if k%2 else -1)*(14+5*(k%3)); f0=f*2**(cents/1200)                            # leggerissima scordatura all'inizio, che si assesta
    tone+=voice(f0,f,settle,w,ss(2.0,5.6,t)*np.exp(-np.maximum(0,t-HOLD)/(REL*(293.66/f)**0.3)),np.sin(k*2.1)*0.85,beat=0.12,beat0=(2.2+0.5*(k%3))*(1 if k%2 else -1),bg=straight,spread=True)   # risonanza: le note gravi restano un poco più a lungo
# il fondo: re grave e, sotto, un re ancora più profondo che entra piano
sub=voice(73.42*2**(-18/1200),73.42,settle,0.9,ss(2.2,6.0,t)*np.exp(-np.maximum(0,t-HOLD)/REL),0,beat=0.1)+voice(36.71,36.71,ZERO,0.75,ss(2.5,5.5,t)*np.exp(-np.maximum(0,t-HOLD)/(REL*0.8)),0,beat=0.06)+voice(110,110,ZERO,0.3,ss(2.5,6.0,t)*np.exp(-np.maximum(0,t-HOLD)/REL),0,beat=0.12)
# una vena di gong: le sue parziali, senza il colpo, partono a metà strada fra il gong e l'accordo e ci si posano; poi decadono da sole
gg=gong(73.42,TD,185.0,1.0,settle,sustain=False,rolloff=1.15,start=0.55,beat=0.4)
mix=st/np.max(np.abs(st))*0.75+tone/np.max(np.abs(tone))+0.5*gg/np.max(np.abs(gg)); mix*=np.exp(-np.maximum(0,t-HOLD)/1.45)[:,None]
out=reverb(lp(mix,2750),sec=4.2,wet=0.45,dark=3150)
# si apre nello stereo: stretto all'inizio, largo quando l'accordo è arrivato (il fondo resta al centro)
tt=np.arange(len(out))/SR; M=(out[:,0]+out[:,1])/2; S=(out[:,0]-out[:,1])/2*(0.3+1.4*ss(1.0,5.8,tt)); out=np.stack([M+S,M-S],1)
sb=np.vstack([sub,np.zeros((len(out)-len(sub),2))]); out=out/np.max(np.abs(out))+0.42*sb/np.max(np.abs(sb))
finish(out,'apertura-the-big-song')
