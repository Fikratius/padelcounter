const fs=require('fs'),vm=require('vm');
const p=process.argv[2]||require('node:path').resolve(__dirname,'../dist/SWOOSH-failed-return.html');
const scripts = [...fs.readFileSync(p,'utf8').matchAll(/<script([^>]*)>([\s\S]*?)<\/script>/g)];
const nodes = new Map(), noop=()=>{};
const leaf = (name)=>({events:{},children:[],width:320,height:200,replaceChildren(){this.children=[]},appendChild(v){this.children.push(v)},id:name,value:'',checked:false,style:{},dataset:{},pause:noop,load:noop,addEventListener(k,v){this.events[k]=v},getContext:()=>new Proxy({}, {get:()=>noop}),querySelectorAll:()=>[],classList:{add:noop,remove:noop,toggle:noop},getBoundingClientRect:()=>({width:800,height:480})});
const doc={createElement:leaf,getElementById(name){if(!nodes.has(name)){const x=leaf(name);x.textContent=scripts.find(a=>a[1].includes('id="'+name+'"'))?.[2]||'';nodes.set(name,x);}return nodes.get(name)},querySelectorAll:()=>[],addEventListener:noop};
const ctx=vm.createContext({document:doc,window:{},console,Math,performance,atob,Uint8Array,TextDecoder,requestAnimationFrame:()=>1,cancelAnimationFrame:noop,Intl,structuredClone,setTimeout,clearTimeout,setInterval,clearInterval,DataView});
for(const s of scripts)if(!s[1].includes('id='))vm.runInContext(s[2].replace(/setup\(true\);const tests=selfTests\(\);el\("tests"\)\.textContent=.*?;\nwindow.SWOOSH=/s,'window.SWOOSH='),ctx);


function uiChecks(n,assert){
 assert(n("v2Clip").children.length===59,"real list");
 assert(n("v2Score").textContent.includes("не установлен"),"no invented score");
 assert(n("v2Optical").textContent.includes("пока нет"),"no future decision");
 n("v2Time").value=String(n("v2Time").max);n("v2Time").events.input();
 assert(n("v2Optical").textContent.includes("0:37.00"),"known real award");
 assert(n("v2Score").textContent.includes("не установлен"),"local award not match score");
 n("v2Clip").value="12";n("v2Clip").events.change();n("v2Time").value=String(n("v2Time").max);n("v2Time").events.input();
 assert(n("v2Optical").textContent.includes("пока нет"),"03:16 unresolved");
 n("v2Mode").value="lab";n("v2Mode").events.change();n("v2Time").value=String(n("v2Time").max);n("v2Time").events.input();
 assert(n("v2Score").textContent.includes("заморожен"),"uncertain optical serve freezes");
 n("v2Mode").value="control";n("v2Mode").events.change();
 assert(n("v2Score").textContent.startsWith("0 : 0"),"control initial");
 n("v2Time").value="20";n("v2Time").events.input();
 assert(n("v2Server").textContent.includes("2-я попытка"),"first fault");
 n("v2Time").value="50";n("v2Time").events.input();
 assert(n("v2Server").textContent.includes("2-я попытка"),"let repeats attempt");
 n("v2Time").value="110";n("v2Time").events.input();
 assert(n("v2Score").textContent.startsWith("15 : 0"),"first point");
 n("v2Time").value="200";n("v2Time").events.input();
 assert(n("v2Score").textContent.startsWith("15 : 15"),"second point");
 assert(n("v2Tempo").textContent.includes("5.00 с"),"between point pause");
 assert(n("v2Caution").textContent.includes("искусственно"),"control source marked");
 n("v2Mode").value="real";n("v2Mode").events.change();
 assert(n("v2Mht").textContent.includes("MHT v2"),"unified tracker displayed");
 assert(n("v2Fip").textContent.includes("недостаточно"),"FIP abstains without witnesses");
 n("v2MhtMode").value="adaptive";n("v2MhtMode").events.change();
 assert(n("v2Mht").textContent.includes("adaptive"),"experimental mode switch");
 assert(n("v2Score").textContent.includes("не установлен"),"adaptive does not award");
 n("v2MhtMode").value="rate-aware";n("v2MhtMode").events.change();
 assert(n("v2Mht").textContent.includes("rate-aware"),"rate-aware mode switch");
 assert(n("v2Score").textContent.includes("не установлен"),"rate-aware does not award");
 return 19;
}
const assert=(x,msg)=>{if(!x)throw Error(msg)};console.log('V2 UI: '+uiChecks(id=>doc.getElementById(id),assert)+' checks passed');

// Run the same short demo through the assembled offline page.
async function checkOpticalPanel(){
 const n=id=>doc.getElementById('st'+id);
 n('Stop').disabled=true;
 await n('Short').events.click();
 assert(n('Game0').textContent==1&&n('Game1').textContent==0,'stream game');
 assert(n('Point0').textContent==='15'&&n('Point1').textContent==='15','stream points');
 assert(n('Count').textContent==6&&n('Ends').textContent==1,'stream change of sides');
 assert(!n('Export').disabled&&n('Stop').disabled,'stream buttons');
 assert(n('History').children.length===6,'stream history');
 console.log('Stream UI: 5 demo checks passed');
}
checkOpticalPanel().catch(e=>{console.error(e);process.exitCode=1;});
