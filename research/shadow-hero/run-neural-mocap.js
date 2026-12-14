/* Reproduce from locally downloaded original BVH files; do not redistribute source data. */
const fs=require("node:fs"),path=require("node:path"),N=require("./neural-mocap.js"),F=require("./neural-optics.js");
const root=process.argv[2];if(!root)throw Error("Usage: node run-neural-mocap.js /path/to/cmu-mocap [output-dir]");
const out=process.argv[3]||".",items=[["002/02_05","train"],["005/05_03","train"],["006/06_02","train"],["144/144_15","test"],["143/143_40","test"]];
const clips=items.map(([id,split])=>({id,split,...N.parse(fs.readFileSync(path.join(root,"data",id+".bvh"),"utf8"))}));
const data=clips.filter(c=>c.split==="train").flatMap((c,i)=>N.examples(c,[0,45,90,135,180,225,270,315],100+i)),model=N.train(data,18);
const tests=clips.filter(c=>c.split==="test");
fs.mkdirSync(out,{recursive:true});
for(const [file,value] of [["neural-mocap-weights.json",model],["neural-mocap-reproduced.json",{trainingExamples:data.length,test:tests.map((c,i)=>({id:c.id,...N.evaluate(model,N.examples(c,[22.5,67.5,112.5,157.5,202.5,247.5,292.5,337.5],900+i))}))}],["neural-optics-report.json",F.run(tests,model)]])fs.writeFileSync(path.join(out,file),JSON.stringify(value,null,2)+"\n");
