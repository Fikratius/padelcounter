/* Four unchanged B0224 views, centred and below tape. Optimise yaw, not outcomes. */
function makeSwoosh14(baseline=.12,yaw=25){
 const a=yaw*RAD;
 return makeSwoosh11(baseline).map(c=>{
  const y=Math.sign(c.position.y),forward=V(c.s*Math.cos(a),y*Math.sin(a),0);
  return {...c,forward,right:V(-forward.y,forward.x,0)};
 });
}
