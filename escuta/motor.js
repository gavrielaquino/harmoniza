/* Harmoniza AI: motor de escuta.
   Transforma áudio em notas, andamento, tom e cifra. Sem dependências e sem DOM: roda no worker e no Node (testes).
   Caminho: áudio -> altura quadro a quadro (YIN + Viterbi) -> notas (Viterbi por semitom) -> batidas -> tom, cifra e compasso. */
(function(root){
'use strict';
const SR=22050, HOP=220, FPS=SR/HOP;

/* ---------- FFT ---------- */
const plans={};
function plan(n){
  if(plans[n])return plans[n];
  const rev=new Uint32Array(n), cos=new Float64Array(n/2), sin=new Float64Array(n/2), bits=Math.log2(n);
  for(let i=0;i<n;i++){let r=0; for(let b=0;b<bits;b++)if(i>>b&1)r|=1<<(bits-1-b); rev[i]=r;}
  for(let i=0;i<n/2;i++){cos[i]=Math.cos(2*Math.PI*i/n); sin[i]=Math.sin(2*Math.PI*i/n);}
  return plans[n]={rev,cos,sin};
}
function fft(re,im){
  const n=re.length,{rev,cos,sin}=plan(n);
  for(let i=0;i<n;i++){const j=rev[i]; if(j>i){let t=re[i];re[i]=re[j];re[j]=t; t=im[i];im[i]=im[j];im[j]=t;}}
  for(let size=2;size<=n;size*=2){
    const h=size/2, st=n/size;
    for(let i=0;i<n;i+=size)for(let k=0,t=0;k<h;k++,t+=st){
      const a=i+k,b=a+h, wr=cos[t],wi=-sin[t], xr=re[b]*wr-im[b]*wi, xi=re[b]*wi+im[b]*wr;
      re[b]=re[a]-xr; im[b]=im[a]-xi; re[a]+=xr; im[a]+=xi;
    }
  }
}
function ifft(re,im){ fft(im,re); const n=re.length; for(let i=0;i<n;i++){re[i]/=n; im[i]/=n;} }
function hann(n){const w=new Float32Array(n); for(let i=0;i<n;i++)w[i]=.5-.5*Math.cos(2*Math.PI*i/n); return w;}
const median=a=>{if(!a.length)return 0; const s=Array.from(a).sort((x,y)=>x-y); return s[s.length>>1];};
const pct=(a,q)=>{const s=Float32Array.from(a).sort(); return s.length?s[Math.min(s.length-1,Math.floor(q*s.length))]:0;};

/* 44100 -> 22050 com filtro passa-baixa simples */
function half(x){
  const k=[], N=15; let s=0; for(let i=-N;i<=N;i++){const c=i===0?.46:Math.sin(Math.PI*.46*i)/(Math.PI*i), v=c*(.54+.46*Math.cos(Math.PI*i/N)); k.push(v); s+=v;}
  const out=new Float32Array(x.length>>1);
  for(let i=0;i<out.length;i++){let v=0; const c=2*i; for(let j=-N;j<=N;j++){const q=c+j; if(q>=0&&q<x.length)v+=x[q]*k[j+N];} out[i]=v/s;}
  return out;
}

/* ---------- separação da voz (modelo Spleeter, Deezer, MIT) ---------- */
async function separate(L,R,infer,onProgress){
  const N=4096,H=1024,F=1024,T=512, w=hann(N), n=L.length;
  const pad=N-H, frames=Math.ceil((n+pad)/H), out=new Float32Array(n), norm=new Float32Array(n);
  const segs=Math.ceil(frames/T);
  for(let s=0;s<segs;s++){
    const X=new Float32Array(2*T*F), specs=new Array(T);
    for(let t=0;t<T;t++){
      const at=(s*T+t)*H-pad, re=new Float64Array(N), im=new Float64Array(N);
      if(at<n)for(let i=0;i<N;i++){const q=at+i; if(q>=0&&q<n){re[i]=L[q]*w[i]; im[i]=R[q]*w[i];}}
      fft(re,im); specs[t]=[re,im];
      for(let k=0;k<F;k++){
        const m=(N-k)%N, lr=(re[k]+re[m])/2, li=(im[k]-im[m])/2, rr=(im[k]+im[m])/2, ri=(re[m]-re[k])/2;
        X[t*F+k]=Math.hypot(lr,li); X[T*F+t*F+k]=Math.hypot(rr,ri);
      }
    }
    const V=await infer(X,[2,1,T,F]);
    for(let t=0;t<T;t++){
      const [re,im]=specs[t], a=new Float64Array(N), b=new Float64Array(N), at=(s*T+t)*H-pad; if(at>=n)continue;
      for(let k=1;k<F;k++){
        const g=Math.min(1,(V[t*F+k]+V[T*F+t*F+k])/(X[t*F+k]+X[T*F+t*F+k]+1e-9)), m=N-k;
        a[k]=re[k]*g; b[k]=im[k]*g; a[m]=re[m]*g; b[m]=im[m]*g;
      }
      ifft(a,b);
      for(let i=0;i<N;i++){const q=at+i; if(q>=0&&q<n){out[q]+=(a[i]+b[i])/2*w[i]; norm[q]+=w[i]*w[i];}}
    }
    if(onProgress)onProgress((s+1)/segs);
  }
  for(let i=0;i<n;i++)if(norm[i]>1e-6)out[i]/=norm[i];
  return out;
}

/* ---------- altura ---------- */
function pitchTrack(x,opt){
  const W=1024, N=2048, minLag=Math.floor(SR/1100), maxLag=Math.ceil(SR/70), nF=Math.max(1,Math.floor((x.length-W)/HOP));
  const rms=new Float32Array(nF), cands=new Array(nF), re=new Float64Array(N), im=new Float64Array(N), d=new Float64Array(maxLag+2);
  for(let f=0;f<nF;f++){let e=0; const c=f*HOP+W/2; for(let i=-256;i<256;i++){const v=x[c+i]||0; e+=v*v;} rms[f]=Math.sqrt(e/512);}
  const loud=pct(rms,.95), gate=Math.max(loud*(opt&&opt.gate||.05),.0006);
  for(let f=0;f<nF;f++){
    const at=f*HOP; cands[f]=[];
    if(rms[f]<gate)continue;
    re.fill(0); im.fill(0);
    const M=W+maxLag; for(let i=0;i<M;i++)re[i]=x[at+i]||0;          // sinal
    for(let i=0;i<W;i++)im[i]=x[at+i]||0;                               // janela
    fft(re,im);
    const pr=new Float64Array(N), pi=new Float64Array(N);
    for(let k=0;k<N;k++){const m=(N-k)%N, ar=(re[k]+re[m])/2, ai=(im[k]-im[m])/2, br=(im[k]+im[m])/2, bi=(re[m]-re[k])/2; pr[k]=ar*br+ai*bi; pi[k]=ai*br-ar*bi;}
    ifft(pr,pi);
    let e0=0; for(let i=0;i<W;i++){const v=x[at+i]||0; e0+=v*v;}
    let e=e0, run=0; d[0]=1;
    for(let l=1;l<=maxLag+1;l++){
      const a=x[at+l-1]||0, b=x[at+l+W-1]||0; e+=b*b-a*a;
      const df=Math.max(0,e0+e-2*pr[l]); run+=df; d[l]=run>0?df*l/run:1;
    }
    for(let l=minLag;l<=maxLag;l++)if(d[l]<.55&&d[l]<=d[l-1]&&d[l]<d[l+1]){
      const den=d[l-1]-2*d[l]+d[l+1], off=den>0?(d[l-1]-d[l+1])/(2*den):0;
      cands[f].push({m:69+12*Math.log2(SR/(l+off)/440),c:d[l]+.0004*l});
    }
    cands[f].sort((a,b)=>a.c-b.c); cands[f].length=Math.min(6,cands[f].length);
  }
  // Viterbi: caminho mais contínuo, com estado "sem voz"
  const UV=.34, back=new Array(nF); let prev=[0], pm=[null];
  for(let f=0;f<nF;f++){
    const cs=cands[f], cost=[], bk=[], ms=[];
    for(let j=0;j<=cs.length;j++){
      const m=j?cs[j-1].m:null; let best=1e18,bi=0;
      for(let i=0;i<prev.length;i++){
        const a=pm[i]; let t=prev[i];
        if(m===null||a===null)t+=(m===null)===(a===null)?0:.18; else {const D=Math.abs(m-a); t+=D<.8?D*.03:.12+Math.min(D,14)*.05;}
        if(t<best){best=t;bi=i;}
      }
      cost.push(best+(j?cs[j-1].c:UV)); bk.push(bi); ms.push(m);
    }
    back[f]={bk,ms}; prev=cost; pm=ms;
  }
  const f0=new Float32Array(nF).fill(NaN); let j=prev.indexOf(Math.min(...prev));
  for(let f=nF-1;f>=0;f--){const m=back[f].ms[j]; if(m!==null)f0[f]=m; j=back[f].bk[j];}
  return {f0,rms,gate,loud};
}

/* ---------- notas ---------- */
const PMIN=36,PMAX=88,NP=PMAX-PMIN+1;
function tuning(f0){
  let s=0,c=0; for(const m of f0)if(!isNaN(m)){const a=2*Math.PI*(m-Math.round(m)); s+=Math.sin(a); c+=Math.cos(a);}
  return Math.atan2(s,c)/(2*Math.PI);
}
function segment(tr,tune,scaleSet){
  const {f0,rms}=tr, n=f0.length, S=NP+1, SW=5.5, back=new Uint8Array(n*S);
  let prev=new Float64Array(S).fill(1e9), cur=new Float64Array(S); prev[NP]=0;
  for(let f=0;f<n;f++){
    let bi=0; for(let s=1;s<S;s++)if(prev[s]<prev[bi])bi=s;
    const m=f0[f]-tune, uv=isNaN(m);
    for(let s=0;s<S;s++){
      let t=prev[s], b=s; const sw=prev[bi]+(s===NP||bi===NP?SW*.45:SW); if(sw<t){t=sw;b=bi;}
      let e; if(s===NP)e=uv?0:.75; else if(uv)e=.5; else {const D=Math.abs(m-PMIN-s); e=Math.min(D*D*.9,1.6)+(scaleSet&&!scaleSet.has((s+PMIN)%12)?.13:0);}
      cur[s]=t+e; back[f*S+s]=b;
    }
    [prev,cur]=[cur,prev];
  }
  const path=new Uint8Array(n); let s=0; for(let k=1;k<S;k++)if(prev[k]<prev[s])s=k;
  for(let f=n-1;f>=0;f--){path[f]=s; s=back[f*S+s];}
  // energia suavizada em dB, para achar sílabas repetidas na mesma nota
  const db=new Float32Array(n); for(let f=0;f<n;f++){let e=0,c=0; for(let k=-1;k<=1;k++)if(rms[f+k]!==undefined){e+=rms[f+k];c++;} db[f]=20*Math.log10(e/c+1e-6);}
  const notes=[];
  const add=(a,b,p)=>{ while(a<b&&isNaN(f0[a]))a++; while(b>a&&isNaN(f0[b-1]))b--; if(b-a<7)return;
    notes.push({t:a/FPS,e:b/FPS,p,a,b}); };
  for(let a=0;a<n;){
    let b=a; while(b<n&&path[b]===path[a])b++;
    if(path[a]!==NP){
      const p=path[a]+PMIN, cuts=[];
      for(let f=a+8;f<b-8;f++){
        if(isNaN(f0[f])){let g=f; while(g<b&&isNaN(f0[g]))g++; if(g-f>=4){cuts.push([f,g]);} f=g; continue;}
        let mn=true; for(let k=-4;k<=4;k++)if(db[f+k]<db[f]){mn=false;break;}
        if(!mn)continue;
        let l=-99,r=-99; for(let k=1;k<=14;k++){if(f-k>=a)l=Math.max(l,db[f-k]); if(f+k<b)r=Math.max(r,db[f+k]);}
        if(Math.min(l-db[f]*1,r-db[f]*1)>4.5&&r-db[f]>5.5){cuts.push([f,f]); f+=8;}
      }
      let q=a; cuts.forEach(([u,v])=>{if(u-q>=7&&b-v>=7){add(q,u,p); q=v;}}); add(q,b,p);
    }
    a=b;
  }
  return notes;
}
/* notas isoladas uma oitava fora costumam ser erro de detecção */
function fixOctaves(ns){
  for(let i=0;i<ns.length;i++){
    const near=ns.slice(Math.max(0,i-4),i+5).filter(x=>x!==ns[i]).map(x=>x.p); if(near.length<3)continue;
    const m=median(near), d=ns[i].p-m; if(Math.abs(d)>=11&&ns[i].e-ns[i].t<.35){const q=ns[i].p-12*Math.sign(d); if(Math.abs(q-m)<=6)ns[i].p=q;}
  }
  return ns;
}

/* ---------- tom ---------- */
const KS={maior:[6.35,2.23,3.48,2.33,4.38,4.09,2.52,5.19,2.39,3.66,2.29,2.88],menor:[6.33,2.68,3.52,5.38,2.6,3.53,2.54,4.75,3.98,2.69,3.34,3.17]};
const SC={maior:[0,2,4,5,7,9,11],menor:[0,2,3,5,7,8,10]};
function corr(a,b){const n=a.length, ma=a.reduce((x,y)=>x+y,0)/n, mb=b.reduce((x,y)=>x+y,0)/n; let s=0,u=0,v=0; for(let i=0;i<n;i++){const x=a[i]-ma,y=b[i]-mb; s+=x*y;u+=x*x;v+=y*y;} return s/Math.sqrt(u*v+1e-12);}
function detectKey(h,extra){
  let best={v:-9};
  for(const mode of ['maior','menor'])for(let t=0;t<12;t++){
    let v=corr(h,KS[mode].map((_,i)=>KS[mode][((i-t)%12+12)%12])); if(extra)v+=extra(t,mode);
    if(v>best.v)best={v,tonic:t,mode};
  }
  return best;
}
function noteHist(ns){const h=new Array(12).fill(0); ns.forEach(n=>h[n.p%12]+=Math.min(n.e-n.t,1.2)); return h;}

/* ---------- andamento e batidas ---------- */
function novelty(x){ // fluxo espectral da música completa
  const N=1024, w=hann(N), n=Math.floor((x.length-N)/HOP), o=new Float32Array(Math.max(1,n)); let prev=null;
  for(let f=0;f<n;f++){
    const re=new Float64Array(N), im=new Float64Array(N); for(let i=0;i<N;i++)re[i]=x[f*HOP+i]*w[i]; fft(re,im);
    const m=new Float32Array(120); for(let k=1;k<N/2;k++){const b=Math.min(119,Math.floor(20*Math.log2(1+k/6))); m[b]+=Math.hypot(re[k],im[k]);}
    for(let b=0;b<120;b++)m[b]=Math.log1p(8*m[b]);
    if(prev){let s=0; for(let b=0;b<120;b++)s+=Math.max(0,m[b]-prev[b]); o[Math.min(n-1,f+2)]=s;} prev=m;
  }
  const out=new Float32Array(o.length), R=40;
  for(let i=0;i<o.length;i++){let s=0,c=0; for(let k=-R;k<=R;k+=4)if(o[i+k]!==undefined){s+=o[i+k];c++;} out[i]=Math.max(0,o[i]-s/c);}
  const m=pct(out,.98)||1; for(let i=0;i<out.length;i++)out[i]=Math.min(1.5,out[i]/m); return out;
}
function onsetTrain(ns,len){
  const o=new Float32Array(len);
  ns.forEach((n,i)=>{const w=.5+Math.min(.9,n.e-n.t), c=n.t*FPS; for(let k=-9;k<=9;k++){const q=Math.round(c)+k; if(q>=0&&q<len)o[q]=Math.max(o[q],w*Math.exp(-((q-c)**2)/18));}});
  return o;
}
function tempo(nov,center){
  const n=nov.length; let best={v:-1e9,bpm:96};
  let e=0; for(const v of nov)e+=v*v;
  const ac=l=>{const i=Math.floor(l),fr=l-i; let s=0; for(let k=0;k+i+1<n;k++)s+=nov[k]*(nov[k+i]*(1-fr)+nov[k+i+1]*fr); return s/(e||1)*n/Math.max(n*.3,n-l);};
  const cache={}; const A=l=>{const k=Math.round(l*4); return cache[k]!==undefined?cache[k]:(cache[k]=ac(k/4));};
  for(let bpm=56;bpm<=176;bpm+=.5){
    const L=FPS*60/bpm; if(L*2>n*.8)continue;
    const v=(A(L)+.6*A(2*L)+.6*A(L/2)*.7+(4*L<n*.7?.5*A(4*L):0))*Math.exp(-.5*(Math.log2(bpm/center)/.75)**2);
    if(v>best.v)best={v,bpm};
  }
  return best.bpm;
}
/* programação dinâmica (Ellis): acompanha pequenas variações do andamento */
function beats(nov,bpm){
  const n=nov.length, P=FPS*60/bpm, sc=new Float64Array(n), bk=new Int32Array(n).fill(-1), sm=new Float32Array(n);
  for(let i=0;i<n;i++){let s=0; for(let k=-4;k<=4;k++)s+=(nov[i+k]||0)*Math.exp(-k*k/6); sm[i]=s;}
  const sd=Math.sqrt(sm.reduce((a,b)=>a+b*b,0)/n)||1, tight=160;
  for(let i=0;i<n;i++){
    let b=0,bi=-1; for(let j=Math.max(0,Math.round(i-1.5*P));j<=i-.6*P;j++){const v=sc[j]-tight*Math.log((i-j)/P)**2; if(bi<0?v>-1e9&&(b=v,bi=j,true):v>b){b=v;bi=j;}}
    sc[i]=sm[i]/sd+(bi>=0&&b>0?b:0); bk[i]=b>0?bi:-1;
  }
  let e=n-1; for(let i=Math.max(0,Math.floor(n-P));i<n;i++)if(sc[i]>sc[e])e=i;
  const bs=[]; for(let i=e;i>=0;i=bk[i]){bs.push(i/FPS); if(bk[i]<0)break;} bs.reverse();
  const T=60/bpm; while(bs[0]>T*.6)bs.unshift(bs[0]-T); 
  while(bs[bs.length-1]<n/FPS+T)bs.push(bs[bs.length-1]+T);
  return bs;
}
function toBeat(bs,t){ // segundos -> posição em batidas
  let i=0,j=bs.length-1; if(t<=bs[0])return (t-bs[0])/(bs[1]-bs[0]); if(t>=bs[j])return j+(t-bs[j])/(bs[j]-bs[j-1]);
  while(j-i>1){const m=(i+j)>>1; if(bs[m]<=t)i=m; else j=m;} return i+(t-bs[i])/(bs[i+1]-bs[i]);
}
function fromBeat(bs,b){const i=Math.max(0,Math.min(bs.length-2,Math.floor(b))); return bs[i]+(b-i)*(bs[i+1]-bs[i]);}

/* ---------- acordes da música original ---------- */
function chromaBeats(x,bs){
  const N=8192,w=hann(N),out=[];
  for(let i=0;i+1<bs.length;i++){
    const c=new Float64Array(12), bass=new Float64Array(12), L=bs[i+1]-bs[i];
    for(const q of [.3,.7]){
      const at=Math.round((bs[i]+q*L)*SR)-N/2, re=new Float64Array(N), im=new Float64Array(N); for(let k=0;k<N;k++)re[k]=(x[at+k]||0)*w[k]; fft(re,im);
      const mg=new Float64Array(860); for(let k=14;k<860;k++)mg[k]=Math.hypot(re[k],im[k]);
      // só os picos do espectro, com a frequência refinada por interpolação
      for(let k=16;k<800;k++)if(mg[k]>mg[k-1]&&mg[k]>=mg[k+1]){
        const l=Math.log(mg[k-1]+1e-9),o=Math.log(mg[k]+1e-9),r0=Math.log(mg[k+1]+1e-9), f=(k+.5*(l-r0)/(l-2*o+r0||1))*SR/N;
        const m=69+12*Math.log2(f/440), r=Math.round(m), g=Math.max(0,1-1.6*Math.abs(m-r)), a=Math.sqrt(mg[k])*mg[k]**.25*g;
        if(f<200)bass[r%12]+=a; if(f>110)c[r%12]+=a*(f>1000?.4:1);
      }
    }
    const n1=Math.max(...c)||1,n2=Math.max(...bass)||1; out.push({c:Array.from(c,v=>v/n1),b:Array.from(bass,v=>v/n2),e:n1});
  }
  return out;
}
function chordPath(ch,key){
  const st=[]; for(let r=0;r<12;r++)for(const q of ['','m'])st.push({r,q,t:[r,(r+(q?3:4))%12,(r+7)%12]});
  const inK=s=>key&&s.t.every(p=>SC[key.mode].includes(((p-key.tonic)%12+12)%12)), dom=s=>key&&key.mode==='menor'&&s.q===''&&s.r===(key.tonic+7)%12;
  const em=(o,s)=>{const m=o.c.reduce((a,b)=>a+b,0)/12; return s.t.reduce((a,p)=>a+o.c[p]-m,0)+.55*o.b[s.r]+.15*o.b[s.t[2]]+(inK(s)?.35:dom(s)?.2:0);};
  let T=[st.map(s=>({v:ch.length?em(ch[0],s):0,b:-1}))];
  for(let i=1;i<ch.length;i++){const p=T[i-1]; let bi=0; p.forEach((x,k)=>{if(x.v>p[bi].v)bi=k;}); T.push(st.map((s,k)=>{const sw=p[bi].v-1.1; return p[k].v>=sw?{v:p[k].v+em(ch[i],s),b:k}:{v:sw+em(ch[i],s),b:bi};}));}
  const out=[]; if(!ch.length)return out; let k=0; T[T.length-1].forEach((x,i,a)=>{if(x.v>a[k].v)k=i;}); for(let i=T.length-1;i>=0;i--){out[i]=st[k]; k=T[i][k].b;} return out;
}

/* ---------- análise completa ----------
   voice: voz a 22050 Hz; mix: música completa (ou null); opt.bpm e opt.t0: metrônomo usado na gravação */
function analyze(voice,mix,opt){
  opt=opt||{};
  const tr=pitchTrack(voice,{gate:mix?.09:.045}), tune=tuning(tr.f0);
  let raw=segment(tr,tune,null); const len=tr.f0.length;
  if(!raw.length)return {raw:[],beats:[],bpm:opt.bpm||96,down:0,tonic:0,mode:'maior',chords:null};
  const lastP=raw[raw.length-1].p%12, firstP=raw[0].p%12;
  const nov=mix?novelty(mix):onsetTrain(raw,len);
  let bpm,bs;
  if(opt.bpm){bpm=opt.bpm; bs=[]; for(let t=opt.t0||0;t<len/FPS+2*60/bpm;t+=60/bpm)bs.push(t);}
  else {bpm=tempo(nov,mix?105:92); bs=beats(nov,bpm); const d=[]; for(let i=1;i<bs.length;i++)d.push(bs[i]-bs[i-1]); bpm=60/(d.reduce((a,b)=>a+b,0)/d.length);}
  let ch=null,key;
  const melK=(t,m)=>(lastP===t?.09:0)+(firstP===t?.03:0);
  if(mix){ ch=chromaBeats(mix,bs); const g=new Array(12).fill(0); ch.forEach(o=>o.c.forEach((v,i)=>g[i]+=v+.4*o.b[i])); const mh=noteHist(raw), mx=Math.max(...mh), gx=Math.max(...g); 
    // os acordes desempatam: quantos cabem no tom, e em qual deles a música começa e termina
    const cp=chordPath(ch,null), nC=cp.length||1, isT=(c,t,m)=>c&&c.r===t&&(c.q==='m')===(m==='menor');
    key=detectKey(g.map((v,i)=>v/gx+.6*mh[i]/mx),(t,m)=>{ const inn=cp.filter(c=>c.t.every(p=>SC[m].includes(((p-t)%12+12)%12))||(m==='menor'&&c.q===''&&c.r===(t+7)%12)).length/nC;
      return melK(t,m)*.6+.9*inn+.5*cp.filter(c=>isT(c,t,m)).length/nC+(isT(cp[0],t,m)?.08:0)+(isT(cp[cp.length-1],t,m)?.1:0); }); }
  else { // só a voz: além do perfil, conta quanto da melodia fica fora da escala (na menor, a sensível é aceita)
    const h=noteHist(raw), H=h.reduce((x,y)=>x+y,0)||1;
    key=detectKey(h,(t,m)=>{let o=0; h.forEach((v,i)=>{const d=((i-t)%12+12)%12; if(!SC[m].includes(d))o+=v*(m==='menor'&&d===11?.4:1);}); return melK(t,m)+(m==='maior'?.12:0)-2.2*o/H;}); }
  const set=new Set(SC[key.mode].map(i=>(i+key.tonic)%12));
  raw=fixOctaves(segment(tr,tune,set));
  let chords=ch?chordPath(ch,key).map(s=>({r:s.r,q:s.q})):null;
  // primeiro tempo do compasso
  const sc=[0,0,0,0];
  if(chords)for(let i=1;i<chords.length;i++)if(chords[i].r!==chords[i-1].r||chords[i].q!==chords[i-1].q)sc[i%4]+=1;
  raw.forEach((n,i)=>{const b=toBeat(bs,n.t), r=Math.round(b); if(Math.abs(b-r)<.2)sc[((r%4)+4)%4]+=Math.min(1.5,(n.e-n.t)/(60/bpm))*(chords?.15:.5)*(i===raw.length-1?2:1);});
  if(!chords)sc[((Math.round(toBeat(bs,raw[0].t))%4)+4)%4]+=1.2;   // sem banda, supõe que a frase começa no tempo 1
  let down=opt.bpm&&opt.t0!==undefined?0:sc.indexOf(Math.max(...sc));
  return {raw:raw.map(n=>({t:n.t,e:n.e,p:n.p})),beats:bs,bpm,down,tonic:key.tonic,mode:key.mode,chords,tune,metro:!!opt.bpm,dur:len/FPS};
}

/* ---------- grade: cada passo é uma colcheia ----------
   o.mult: 1, 2 ou .5 (andamento percebido); o.down: tempo 1; devolve notas em passos e acordes por compasso */
function toGrid(an,o){
  const mult=o.mult||1, SPB=8, bpm=an.bpm*mult;
  const pos=t=>toBeat(an.beats,t)*mult*2;
  let ns=an.raw.map(n=>({a:pos(n.t),b:pos(n.e),p:n.p}));
  if(!ns.length)return {notes:[],bars:1,bpm,chords:[],origin:0};
  // deslocamento médio em relação à grade (quem canta costuma entrar um pouco atrasado)
  let s=0,c=0; ns.forEach(n=>{const w=Math.min(2,n.b-n.a); s+=w*Math.sin(2*Math.PI*n.a); c+=w*Math.cos(2*Math.PI*n.a);});
  let sh=Math.atan2(s,c)/(2*Math.PI); if(an.metro){if(sh<-.2)sh+=1;} else if(Math.abs(sh)>.3)sh=0;
  const down=((o.down%4)+4)%4*(mult===.5?1:2)*(mult===2?2:1), first=Math.round(ns[0].a-sh);
  const origin=Math.floor((first-down)/SPB)*SPB+down;
  const out=[];
  ns.forEach(n=>{
    let st=Math.round(n.a-sh)-origin, en=Math.max(st+1,Math.round(n.b-sh)-origin); const L=out[out.length-1];
    if(L&&st<=L.s){ // duas notas na mesma casa: fica a mais longa, ou empurra a segunda
      if(n.b-n.a<.6&&L.w>=n.b-n.a)return;
      if(L.w<.6){L.p=n.p; L.e=Math.max(en,L.s+1); L.w=n.b-n.a; return;}
      st=L.s+1; en=Math.max(en,st+1);
    }
    if(L&&L.e>st)L.e=st;
    out.push({s:st,e:en,p:n.p,w:n.b-n.a});
  });
  // junta respiros de até uma colcheia, como um músico escreveria
  for(let i=0;i+1<out.length;i++)if(out[i+1].s-out[i].e===1&&out[i].w>.7)out[i].e=out[i+1].s;
  const last=out[out.length-1], bars=Math.max(1,Math.ceil(last.e/SPB)), chords=[];
  if(an.chords)for(let b=0;b<bars;b++){
    const at=h=>{const v={}; for(let k=0;k<4;k++){const x=an.chords[Math.floor((origin+b*SPB+h*4+k+.5)/(2*mult))]; if(x){const key=x.r+'|'+x.q; v[key]=(v[key]||0)+1;}} const e=Object.entries(v).sort((x,y)=>y[1]-x[1])[0]; if(!e)return null; const [r,q]=e[0].split('|'); return {r:Number(r),q};};
    const x=at(0),y=at(1); chords.push(!x&&!y?[]:!y||x&&x.r===y.r&&x.q===y.q?[x]:!x?[y]:[x,y]);
  }
  return {notes:out.map(n=>({s:n.s,d:n.e-n.s,p:n.p})),bars,bpm,chords,origin,time:st=>fromBeat(an.beats,(st+origin+sh)/(2*mult))};
}
/* leitura do andamento em que as notas cabem melhor em colcheias */
function autoMult(an){
  if(!an.raw.length)return 1;
  const ds=[]; for(let i=1;i<an.raw.length;i++)ds.push((toBeat(an.beats,an.raw[i].t)-toBeat(an.beats,an.raw[i-1].t))*2);
  const curt=ds.filter(d=>d<.72).length/(ds.length||1);
  if((curt>.09||(median(ds)<1.2&&an.bpm<85))&&an.bpm*2<=200)return 2;
  if(median(ds)>=3.4&&an.bpm/2>=50)return .5;
  return 1;
}
const api={autoMult,SR,FPS,half,separate,pitchTrack,segment,analyze,toGrid,tempo,novelty,detectKey};
if(typeof module!=='undefined'&&module.exports)module.exports=api; else root.Escuta=api;
})(typeof self!=='undefined'?self:this);
