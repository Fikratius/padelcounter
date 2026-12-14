'use strict';
// Rule-level geometry helpers; they cannot supply sensor certificates.
// Bounds must describe the actual floor contact, not the ball's airborne
// center or an assumed 3.25cm footprint. Survey the outer painted edges.
const finite=Number.isFinite;
const interval=x=>Array.isArray(x)&&x.length===2&&x.every(finite)&&x[0]<=x[1];
function serviceBounce({contactX,contactY,box}={}){
 const review=reason=>({status:'review',firstBounce:null,reason,confirmed:false,scoreEligible:false});
 if(!interval(contactX)||!interval(contactY)||!box||!interval(box.x)||!interval(box.y))return review('missing_surveyed_contact_bounds');
 const axes=[[contactX,box.x],[contactY,box.y]];
 if(axes.some(([a,b])=>a[1]<b[0]||a[0]>b[1]))return {status:'geometry_out',firstBounce:'wrong_box',confirmed:false,scoreEligible:false};
 if(axes.every(([a,b])=>a[0]>=b[0]&&a[1]<=b[1]))return {status:'geometry_in',firstBounce:'correct_box',confirmed:false,scoreEligible:false};
 return review('contact_uncertainty_straddles_line');
}
function surfaceOrder({floorInterval,wallInterval,cornerWitness=false}={}){
 const out=(status,orders)=>({status,orders,confirmed:false,scoreEligible:false});
 if(!interval(floorInterval)||!interval(wallInterval))return out('insufficient_bounds',[]);
 if(floorInterval[1]<wallInterval[0])return out('separated',['floor_first']);
 if(wallInterval[1]<floorInterval[0])return out('separated',['wall_first']);
 // Overlapping timing uncertainty does not establish a simultaneous impact.
 if(cornerWitness===true)return out('corner_hypothesis',['corner','floor_first','wall_first']);
 return out('unresolved_order',['floor_first','wall_first','corner']);
}
module.exports={serviceBounce,surfaceOrder};
