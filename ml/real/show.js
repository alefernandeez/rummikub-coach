const fs=require('fs'); const L=require('/home/claude/rummikub-coach/live.js');
const ctx={ort:{},document:{},performance:{now:()=>0}};
new Function('root',fs.readFileSync('/home/claude/rummikub-coach/vision.js','utf8').replace('(function (root) {','(function (root0) { const root=root0;').replace(/\}\)\(this\);\s*$/,'})(root);'))(ctx);
const V=ctx.Vision, N=['ne','ro','az','na','am','ve'];
const F=JSON.parse(fs.readFileSync(process.argv[2])); const W=new L.World('t'); for(const d of F) W.addFrame(d);
const tiles=W.result(); const sets=V.groupSets(tiles).filter(g=>!(g.length===1&&g[0].unsure)); V.applyCorrections(sets,6,4);
for(const g of sets.sort((a,b)=>a[0].cy-b[0].cy)) console.log(String(Math.round(g[0].cx)).padStart(5),String(Math.round(g[0].cy)).padStart(5), g.map(t=>(t.num===0?'J':t.num+N[t.color])+(t.unsure?'?':'')+(t.corrected?'*':'')).join(' '));
