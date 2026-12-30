/* Análise fora da tela principal. O áudio não sai do aparelho: só o modelo é baixado (uma vez, fica em cache). */
importScripts('motor.js','../vendor/ort/ort.wasm.min.js');
const CACHE='harmoniza-escuta-1', WASM='../vendor/ort/ort-wasm-simd-threaded.wasm', MODEL='separa-voz.onnx';
const BYTES={[WASM]:14848852,[MODEL]:19681017}, TOTAL=BYTES[WASM]+BYTES[MODEL];
let session=null;
const say=(phase,p)=>postMessage({type:'progress',phase,p});
async function get(url,done){
  let c=null; try{c=await caches.open(CACHE); const hit=await c.match(url); if(hit)return await hit.arrayBuffer();}catch(e){}
  const r=await fetch(url); if(!r.ok||!r.body)throw new Error('download');
  const rd=r.body.getReader(), parts=[]; let n=0;
  for(;;){const {done:end,value}=await rd.read(); if(end)break; parts.push(value); n+=value.length; say('baixar',Math.min(1,(done+n)/TOTAL));}
  if(n!==BYTES[url])throw new Error('download');
  const blob=new Blob(parts); try{if(c)await c.put(url,new Response(blob));}catch(e){}
  return blob.arrayBuffer();
}
async function model(){
  if(session)return session;
  const wasm=await get(WASM,0), net=await get(MODEL,BYTES[WASM]);
  say('preparar',0);
  ort.env.wasm.numThreads=1; ort.env.logLevel='error'; ort.env.wasm.wasmBinary=wasm; ort.env.wasm.wasmPaths=new URL('../vendor/ort/',self.location.href).href;
  session=await ort.InferenceSession.create(new Uint8Array(net),{executionProviders:['wasm']});
  return session;
}
onmessage=async e=>{
  const {L,R,music,opt}=e.data;
  try{
    let voice=L, mix=null;
    if(music){
      const s=await model(); say('separar',0);
      const infer=async(x,d)=>(await s.run({[s.inputNames[0]]:new ort.Tensor('float32',x,d)}))[s.outputNames[0]].data;
      voice=await Escuta.separate(L,R,infer,p=>say('separar',p));
      mix=L.map((v,i)=>(v+R[i])/2);
    }
    say('notas',0);
    const an=Escuta.analyze(Escuta.half(voice),mix?Escuta.half(mix):null,opt||{});
    postMessage({type:'done',an});
  }catch(err){ postMessage({type:'error',code:String(err&&err.message)==='download'?'download':'falha',detail:String(err&&err.message||err)}); }
};
