'use strict';
const {cameraAdapter}=require('./camera_adapter');
const baseline=require('./rig_pari_calibration.json');
const fs=require('node:fs');
const override=process.env.SWOOSH_EXPERIMENTAL_CAMERA;
const camera=override?cameraAdapter(JSON.parse(fs.readFileSync(override,'utf8')),{pixelScale:.5,reverseCourt:true}):cameraAdapter(baseline);
module.exports=camera;
