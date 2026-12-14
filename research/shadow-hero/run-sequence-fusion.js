/* Reproduce the development and fresh-ID ablation benchmarks from local CMU BVH files. */
const fs=require("node:fs"),path=require("node:path"),N=require("./neural-mocap.js"),F=require("./sequence-fusion.js"),A=require("./fusion-ablation.js"),model=require("./neural-mocap-weights.json");
const base=process.argv[2];if(!base)throw Error("Usage: node run-sequence-fusion.js /path/to/cmu-mocap [output-dir]");
const out=process.argv[3]||".",read=id=>({id,...N.parse(fs.readFileSync(path.join(base,"data",id+".bvh"),"utf8"))});
fs.mkdirSync(out,{recursive:true});
for(const [file,report] of [["sequence-fusion-report.json",F.run(["144/144_15","143/143_40"].map(read),model)],["fusion-ablation-report.json",A.run(["013/13_10","016/16_41"].map(read),model)]])fs.writeFileSync(path.join(out,file),JSON.stringify(report,null,2)+"\n");
