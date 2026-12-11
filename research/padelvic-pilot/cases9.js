/* Coach-labelled synthetic fixtures. Only time-tagged optical samples enter the referee. */
function v9Fixtures() {
  const way=(pts)=>({p:pts.map(r=>P(...r)),duration:pts.at(-1)[0]});
  const oldServe=(y,z)=>way([[0,-7.8,1.4,.78],[.37,-2.8,1.4+(y-1.4)*.3,1.20],[.60,0,1.4+(y-1.4)*.54,z],[.90,4.2,y,R],[1.14,5.5,y*.95,.31],[1.41,6.5,y*.90,R],[1.60,7.3,y*.85,.23]]);
  const service=(k)=>{
    const y0=1.6, opts={fault:{y:1.75,z:1.16},valid:{y:-1.6,z:1.36},let:{y:-1.50,z:.89}};
    const tries=k.split(','), p=[],hidden=[];
    for(let i=0;i<tries.length;i++){
      const t=i*2.9,{y,z}=opts[tries[i]],slow=tries[i]==='let';
      const seq=[[0,-7.8,y0,.92],[.32,-7.8,y0,R],[.55,-7.8,y0,.61],[.76,-3.9,lerp(y0,y,.27),1.08],[.94,0,lerp(y0,y,.56),z],
        [slow?1.34:1.21,4.2,y,R],[slow?1.56:1.45,5.25,y*.99,.32],[slow?1.80:1.68,6.35,y*.96,R],[slow?2.02:1.90,7.15,y*.96,.24]];
      p.push(...seq.map(q=>P(t+q[0],...q.slice(1))));
      if(i<tries.length-1)hidden.push([t+seq.at(-1)[0]+.001,t+2.9-.001]);
    }
    return {duration:p.at(-1).t,p,hidden};
  };
  return [
    {id:'own',name:'Своё стекло → мяч в поле соперника',expected:'Игра продолжается. Очка нет.',scene:way([[0,-2,-1,.95],[.42,-8.4,-.44,1.1],[.51,-10+R,-.34,1.17],[.68,-7.2,-.20,1.26],[1.08,-1.2,.23,1.19],[1.42,3.8,.42,.71],[1.70,7.5,.51,R],[1.85,9,.54,.24]]),rally:true},
    {id:'oldfault',name:'Первая ошибка без видимого начала (из аудита)',expected:'Не начислять очко.',scene:oldServe(1.60,1.10)},
    {id:'oldlet',name:'Let без видимого начала (из аудита)',expected:'Не начислять очко.',scene:oldServe(-1.60,.89)},
    {id:'fault',name:'Первая подача мимо квадрата',expected:'Вторая подача, счёт не меняется.',scene:service('fault')},
    {id:'let',name:'Подача задела сетку и попала в квадрат',expected:'Повтор первой подачи, счёт не меняется.',scene:service('let')},
    {id:'double',name:'Две подряд ошибки подачи',expected:'Одно очко принимающей стороне (+X).',scene:service('fault,fault')},
    {id:'secondLet',name:'Ошибка → let → ошибка',expected:'Let не расходует вторую попытку. Одно очко принимающим (+X).',scene:service('fault,let,fault')},
    {id:'serveWin',name:'Правильная подача и два отскока без приёма',expected:'Одно очко подающей стороне (−X).',scene:service('valid')},
    {id:'directGlass',name:'Перелёт с видимой передачей мяча → стекло соперника',expected:'Одно очко соперникам ударившего (+X).',scene:scenarios.glass,rally:true},
    {id:'floor',name:'Два отскока в открытом розыгрыше',expected:'Одно очко другой стороне (−X).',scene:scenarios.clear,rally:true}
  ];
}
