import numpy as np, subprocess
from scipy.signal import fftconvolve, butter, sosfilt, sosfiltfilt
SR=44100; rng=np.random.default_rng(31)
E2=82.41; A=np.array([82.41,110.0,164.81,220.0,277.18,329.63,440.0,554.37,659.26,880.0,1108.73,1318.5])     # la maggiore col mi al basso
EM=np.array([82.41,123.47,164.81,207.65,246.94,329.63,415.3,493.88,659.26,830.6,987.77,1318.5])            # mi maggiore
GONG=np.array([1,1.47,2.09,2.56,2.92,3.48,4.03,4.57,5.31,6.02,6.89,7.74,8.9,10.2])
D=19.0; t=np.arange(int(SR*D))/SR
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
def finish(st,name,total=23.0):
    st=st[:int(SR*total)]; on=int(SR*3.5); st[:on]*=((0.5-0.5*np.cos(np.linspace(0,np.pi,on)))**1.6)[:,None]; fade=int(SR*3.5); st[-fade:]*=(0.5+0.5*np.cos(np.linspace(0,np.pi,fade)))[:,None]
    st=sosfiltfilt(butter(2,28/(SR/2),btype='high',output='sos'),st,axis=0); st/=np.max(np.abs(st)); st*=0.7
    pcm=(st*32767).astype('<i2'); subprocess.run(['ffmpeg','-v','error','-y','-f','s16le','-ar',str(SR),'-ac','2','-i','-','-c:a','aac','-b:a','192k',name+'.m4a'],input=pcm.tobytes(),check=True)
    e=np.sqrt(np.convolve((st**2).mean(1),np.ones(SR//5)/(SR//5),'same')); pk=e.max()
    # quanto è "accordo" alla fine: energia sulle note di la maggiore (o mi maggiore) fra 14 e 17 s
    seg=st[int(SR*14):int(SR*17)].mean(1); X=np.abs(np.fft.rfft(seg*np.hanning(len(seg))))**2; fr=np.fft.rfftfreq(len(seg),1/SR); m=(fr>70)&(fr<2500); pc=np.round(12*np.log2(fr[m]/440)+9).astype(int)%12; ch=np.bincount(pc,weights=X[m],minlength=12); ch/=ch.sum()
    nm=['do','do#','re','re#','mi','fa','fa#','sol','sol#','la','la#','si']; top=' '.join('%s %d%%'%(nm[i],round(100*ch[i])) for i in np.argsort(-ch)[:4])
    print('%-26s 10%% a %3.1fs | picco a %4.1fs | note fra 14 e 17 s: %s'%(name,np.argmax(e>0.1*pk)/SR,np.argmax(e)/SR,top))
D2=73.42
TD=[73.42,110,146.83,185.0,220,293.66,293.66,369.99,440,440,587.33,739.99,739.99,880]      # re maggiore: re fa# la
TA=[82.41,110,164.81,220,277.18,277.18,329.63,329.63,440,554.37,554.37,659.26,659.26,880]  # la maggiore col mi al basso
def is3(f,third): x=np.log2(f/third); return abs(x-round(x))<0.02
def gong(base,targets,third,pull,g,sustain=True,rolloff=1.0,tune_from_top=False):
    st=np.zeros((len(t),2))
    for i,r in enumerate(GONG):
        f0=base*r; tgt=targets[i]; f1=np.exp(np.log(f0)+pull*(np.log(tgt)-np.log(f0)))
        gi=g if not tune_from_top else ss(3.0+(len(GONG)-1-i)*0.6, 7.0+(len(GONG)-1-i)*0.6, t)
        e=env(2.2+0.25*i**0.6, 12.5 if sustain else 4.5+0.6*i**0.5, (5.5 if sustain else 7.5)/r**0.45+1.2)
        amp=(1/r**rolloff)*(1+(1.3*np.mean(gi)*pull if is3(tgt,third) else 0))
        st+=voice(f0,f1,gi,amp,e,rng.uniform(-0.6,0.6),beat=0.5)
    return st
G=ss(4.0,11.0,t); ONE=np.ones_like(t); ZERO=np.zeros_like(t)
def swarm(tg,third):
    st=np.zeros((len(t),2))
    for f1 in tg:
        f0=rng.uniform(170,400); wob=1+0.012*np.sin(2*np.pi*rng.uniform(0.05,0.18)*t+rng.uniform(0,6.28))*(1-G)
        gk=ss(4.0+rng.uniform(-0.8,0.8),11.0+rng.uniform(-1,1),t); o=voice(f0,f1,gk,(1.35 if is3(f1,third) else 1)/(f1/tg[0])**0.75,env(3.0+rng.uniform(0,1.5),13.0,4.5),rng.uniform(-0.8,0.8),beat=0.6,harm=0.25); st+=o*np.stack([wob,wob],1)
    return st
# 1 gong più tonale: il gong di prima, ma ogni parziale è tirata a metà strada verso la nota più vicina di re maggiore, da subito
finish(reverb(lp(gong(D2,TD,185.0,0.6,ONE,sustain=False,rolloff=1.15),5200)),'1-gong-piu-tonale')
# 2 si organizza: parte gong, poi fra 4 e 11 secondi le parziali scivolano sulle note di re maggiore
finish(reverb(lp(gong(D2,TD,185.0,1.0,G),5200)),'2-gong-che-si-organizza-in-re')
# 3 sciame: tante voci vicine e scordate che si aprono in una triade larga di re maggiore
finish(reverb(lp(swarm([73.42,110,146.83,146.83,185,220,220,293.66,293.66,369.99,369.99,440,440,587.33,587.33,739.99,739.99,880,1174.66,1479.98],185.0),3800),wet=0.5),'3-sciame-che-si-apre-in-re')
# 4 dall'alto: le parziali acute si accordano per prime, il basso arriva per ultimo sul re
finish(reverb(lp(gong(D2,TD,185.0,1.0,G,tune_from_top=True),5200)),'4-si-accorda-dall-alto-in-re')
# 5 gong e triade: il gong com'era, e sulla coda affiora sotto una triade pura di re maggiore, pianissimo
st=gong(D2,TD,185.0,0.0,ZERO,sustain=False,rolloff=1.15); pad=np.zeros((len(t),2))
for f in [73.42,146.83,220,293.66,369.99,440,587.33,739.99]: pad+=voice(f,f,ZERO,(2.4 if is3(f,185.0) else 1)*0.5/(f/73.42)**0.7,ss(5.0,11.0,t)*np.exp(-np.maximum(0,t-14)/4),rng.uniform(-0.5,0.5),beat=0.3)
finish(reverb(lp(st,5200)+1.1*lp(pad,2600)*np.max(np.abs(st))/np.max(np.abs(pad))),'5-gong-con-triade-di-re-sotto')
# 6 come la 2, ma arriva su la maggiore (la tonalità del brano) col mi al basso
finish(reverb(lp(gong(E2,TA,277.18,1.0,G),5200)),'6-si-organizza-in-la')
