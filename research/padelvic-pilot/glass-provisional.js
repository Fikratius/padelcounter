function opponentGlassSide9(r,e,j,gapLimit){
 const first=r[j], into=r[j-1]; if(!into||first.t-into.t>Math.max(.25,gapLimit)||into.p.x*e.side>=-.18)return null;
 const hop=first.t-into.t, speed=e.side*(first.p.x-into.p.x)/hop;
 if(speed<2||speed>42||into.p.z<.80||first.p.z<.78)return null;
 return -e.side;
}
