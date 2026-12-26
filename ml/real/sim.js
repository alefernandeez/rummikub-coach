const fs=require('fs');
const L=require('/home/claude/rummikub-coach/live.js');
const ctx={ort:{},document:{},performance:{now:()=>0}};
new Function('root',fs.readFileSync('/home/claude/rummikub-coach/vision.js','utf8').replace('(function (root) {','(function (root0) { const root=root0;').replace(/\}\)\(this\);\s*$/,'})(root);'))(ctx);
const V=ctx.Vision; const N=['ne','ro','az','na','am','ve'];
const NE=0,RO=1,AZ=2,NA=3,AM=4,VE=5;
const run=(c,a,b)=>{const o=[];for(let n=a;n<=b;n++)o.push(n+N[c]);return o}, grp=(n,cs)=>cs.map(c=>n+N[c]);
const GT=[['J',...grp(5,[AM,VE,NA])],run(NA,6,8),grp(1,[RO,NA,NE,AM]),grp(1,[NE,RO,VE,AZ]),grp(13,[NA,AZ,NE,VE,AM]),grp(8,[NA,NE,RO]),grp(7,[VE,NA,AZ]),
 grp(2,[NA,AM,RO,NE]),run(RO,9,13),grp(10,[NE,NA,VE]),grp(2,[NE,NA,AZ]),grp(3,[AZ,AM,RO]),grp(12,[AM,NE,RO]),run(NE,3,8),grp(9,[NA,NE,AM,AZ,VE]),run(RO,3,6),run(AZ,7,9),run(VE,11,13)];
const total=GT.reduce((a,s)=>a+s.length,0);
function evaluate(file, opts={}){
  const F=JSON.parse(fs.readFileSync(file)); const W=new L.World('table');
  if(opts.minw!==undefined) L.setMinW && L.setMinW(opts.minw);
  for(const d of F) W.addFrame(d);
  let tiles=W.result(); if(opts.onlyFixed) tiles=tiles.filter(t=>!t.unsure);
  const sets=V.groupSets(tiles).filter(g=>!(g.length===1&&g[0].unsure)); V.applyCorrections(sets,6,4);
  const lab=t=>t.num===0?'J':t.num+N[t.color];
  const sig=sets.map(g=>g.map(lab));
  let ok=0, exact=0;
  for(const s of GT){ let best=0; for(const q of sig){ const a=q.slice(); let m=0; for(const x of s){const i=a.indexOf(x); if(i>=0){a.splice(i,1);m++;}} best=Math.max(best,m);} ok+=best; if(best===s.length) exact++; }
  const valid=sets.filter(g=>g.length>=3&&V.correctSet(g,6,4,1e9)!==null);
  const c=W.counts();
  return `fichas bien ${ok}/${total} | sets exactos ${exact}/18 | sets leídos ${sets.length} (válidos ${valid.length}) | fichas en mapa ${tiles.length} | fijas ${c.fixed} pendientes ${c.pending}`;
}
module.exports={evaluate};
if(require.main===module) for(const f of process.argv.slice(2)) console.log(f.padEnd(12), evaluate(f));
