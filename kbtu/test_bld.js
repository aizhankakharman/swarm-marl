const K=require('./kbtu_core.js'), SIM=require('/home/claude/web/sim.js'), fs=require('fs');
const data=JSON.parse(fs.readFileSync('floors2.json')); const actor=SIM.makeActor(fs.readFileSync('/tmp/weights_b64.txt','utf8').trim());
const Ms={}; for(const f in data.floors) Ms[f]=K.buildMap(data.floors[f]);
const nStud=+process.argv[2]||0, E=+process.argv[3]||10; let ok=0,tot=0,steps=[],t0=Date.now(),coll=0,fails=[];
for(let e=0;e<E;e++){
  const rng=SIM.mulberry32(200+e), b=new K.Building(Ms,data,rng); b.setStudents(nStud);
  const all=Object.keys(b.roomFloor).filter(n=>/^\d+$/.test(n));
  const pick=[]; while(pick.length<4){const r=all[Math.floor(rng()*all.length)]; if(!pick.includes(r)) pick.push(r);}
  pick.forEach((r,i)=>{ if(!b.send(i,r)) console.log('cannot send',r); });
  const pol=o=>SIM.sample(actor(o),rng); let t=0;
  while(t<4000 && b.robots.some(r=>!r.done)){ b.step(pol); t++; }
  const d=b.robots.filter(r=>r.done).length; ok+=d; tot+=4; if(d===4) steps.push(t); coll+=b.coll.robot+b.coll.student;
  b.robots.forEach((r,i)=>{ if(!r.done) fails.push(pick[i]+' (floor '+r.floor+' at '+(r.x/Ms[r.floor].PX).toFixed(0)+','+(r.y/Ms[r.floor].PX).toFixed(0)+' leg '+(r.goalName||'lift')+')'); });
}
console.log(`students/floor ${nStud}: arrived ${ok}/${tot}, mean steps ${(steps.reduce((a,b)=>a+b,0)/Math.max(1,steps.length)).toFixed(0)}, bumps/ep ${(coll/E).toFixed(2)}, ${((Date.now()-t0)/1000).toFixed(0)}s`);
if(fails.length) console.log('fails:', fails.join('; '));
