/* the big song: funziona anche senza rete.
   Alla prima apertura si salva tutto (pagina, three.js, carattere, i quattordici suoni). Poi la pagina si chiede sempre
   alla rete, così gli aggiornamenti arrivano, e si usa la copia salvata solo se la rete non c'è; il resto si prende dalla copia. */
var V='bigsong-21', PRE='bigsong-';
var FILES=['./','vendor/three.module.min.js','fonts/unbounded.woff2','manifest.webmanifest','icon.png','icon-512.png']
  .concat(['apertura','la','b4','b6','b5','b3','b2','archi','bass','vno','ww','coro','s14','s13'].map(function(f){ return 'stems/'+f+'.mp4'; }));
function keep(c,f,n){ return fetch(f,{cache:'reload'}).then(function(r){ if(!r.ok) throw 0; return c.put(f,r); }).catch(function(){ if(n<2) return new Promise(function(ok){ setTimeout(ok,800); }).then(function(){ return keep(c,f,n+1); }); }); }
self.addEventListener('install',function(e){ self.skipWaiting(); e.waitUntil(caches.open(V).then(function(c){ return Promise.all(FILES.map(function(f){ return keep(c,f,0); })); })); });
self.addEventListener('activate',function(e){ e.waitUntil(caches.keys().then(function(ks){ return Promise.all(ks.filter(function(k){ return k.indexOf(PRE)===0&&k!==V; }).map(function(k){ return caches.delete(k); })); }).then(function(){ return self.clients.claim(); })); });
self.addEventListener('fetch',function(e){
  var u=new URL(e.request.url); if(e.request.method!=='GET'||u.origin!==location.origin||e.request.headers.get('range')) return;
  var page=e.request.mode==='navigate'||/\/(index\.html)?$/.test(u.pathname);
  if(page){ e.respondWith(fetch(e.request).then(function(r){ if(r.ok){ var cp=r.clone(); caches.open(V).then(function(c){ c.put('./',cp); }); } return r; }).catch(function(){ return caches.open(V).then(function(c){ return c.match('./'); }).then(function(hit){ return hit||Response.error(); }); })); return; }
  e.respondWith(caches.open(V).then(function(c){ return c.match(e.request,{ignoreSearch:true}).then(function(hit){ return hit||fetch(e.request).then(function(r){ if(r.ok&&!u.search.match(/[?&]r=/)) c.put(u.pathname,r.clone()); return r; }); }); }));
});
/* la pagina chiede: è tutto salvato? */
self.addEventListener('message',function(e){ if(e.data!=='pronta?') return; caches.open(V).then(function(c){ return Promise.all(FILES.map(function(f){ return c.match(f,{ignoreSearch:true}); })); }).then(function(rs){ var n=rs.filter(Boolean).length; e.source&&e.source.postMessage({salvati:n,tutti:FILES.length}); }); });
