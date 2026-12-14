'use strict';
// Interval geometry of the actual server, not a fixed 1.35m height.
// Positive continuous predicates require an independent coverage
// witness; discrete samples alone do not establish non-crossing.
const iv=x=>Array.isArray(x)&&x.length===2&&x.every(Number.isFinite)&&x[0]<=x[1];
function inBox(x,y,box){
 if(!iv(x)||!iv(y)||!iv(box?.x)||!iv(box?.y))return null;
 if(x[1]<box.x[0]||x[0]>box.x[1]||y[1]<box.y[0]||y[0]>box.y[1])return false;
 // Boundary crossing and touching are deliberately not conflated.
 if(x[0]>=box.x[0]&&x[1]<=box.x[1]&&y[0]>=box.y[0]&&y[1]<=box.y[1])return true;
 return null;
}
function evaluate({ballHeight,waistHeight,bounce,preHit=[],servingBox,preHitCoverageComplete=false,feet=null}={}){
 const facts={heightLegal:null,preHitBounceLegal:null,preHitBallInBox:null,feetLegal:null,footGrounded:null};
 if(iv(ballHeight)&&iv(waistHeight))facts.heightLegal=ballHeight[1]<=waistHeight[0]?true:ballHeight[0]>waistHeight[1]?false:null;
 if(bounce?.observed===true)facts.preHitBounceLegal=inBox(bounce.x,bounce.y,servingBox);
 const positions=preHit.filter(p=>p.observed===true).map(p=>inBox(p.x,p.y,servingBox));
 if(positions.includes(false))facts.preHitBallInBox=false;
 else if(preHitCoverageComplete&&positions.length===preHit.length&&positions.length&&positions.every(x=>x===true))facts.preHitBallInBox=true;
 // Ground contact and sole/line clearance must come from observations;
 // a hip/ankle keypoint alone cannot establish either predicate.
 if(feet?.observed===true){
  if(feet.leftGrounded===true||feet.rightGrounded===true)facts.footGrounded=true;
  else if(feet.leftGrounded===false&&feet.rightGrounded===false)facts.footGrounded=false;
  if(feet.touchesServiceLine===true||feet.touchesCentralLine===true||feet.footBehindThroughout===false)facts.feetLegal=false;
  else if(feet.touchesServiceLine===false&&feet.touchesCentralLine===false&&feet.footBehindThroughout===true)facts.feetLegal=true;
 }
 return {facts,missing:Object.keys(facts).filter(k=>facts[k]===null),confirmed:false,scoreEligible:false};
}
module.exports={evaluate,inBox};
