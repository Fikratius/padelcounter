'use strict';
// Pixel continuity is evidence, not proof of active-ball identity.
function auditIdentity(selections,frames,video){
 const counts={links:0,gaps:0,noSharedCamera:0,pixelDiscontinuity:0,invalid:0};let prev=null;
 function observations(s){const m=new Map();for(const id of s.observationIds){const [i,c,k='0']=id.split('/');const j=Number(c.slice(1))-1;const p=frames[Number(i)]?.[j]?.[Number(k)];if(!p||p.length!==3||!p.every(Number.isFinite)||m.has(j))return null;m.set(j,p);}return m;}
 for(const s of selections){if(!s.observed)continue;const cur=observations(s);if(!cur||!cur.size){counts.invalid++;prev=null;continue;}if(prev){const dt=s.t-prev.t;if(!(dt>0&&dt<=.10+1e-9))counts.gaps++;else{const shared=[...cur.keys()].filter(j=>prev.cur.has(j));if(!shared.length)counts.noSharedCamera++;else if(shared.some(j=>Math.hypot((cur.get(j)[0]-prev.cur.get(j)[0])*video.width,(cur.get(j)[1]-prev.cur.get(j)[1])*video.height)>Math.hypot(video.width,video.height)*dt*3+.01))counts.pixelDiscontinuity++;else counts.links++;}}prev={t:s.t,cur};}
 return {counts,identityCertified:false,scoreEligible:false,threshold:'heuristic image displacement only'};
}
module.exports={auditIdentity};
