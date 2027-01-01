import test from 'node:test'
import assert from 'node:assert/strict'
import {ballPull,ballWeight,edgePulls,pullColor} from '../web/tension.js'

const L=[[0,0,0],...Array.from({length:20},()=>[0,0,0])]
const support=point=>({joint:'L7',along:0,side:'auto',layer:0,point})
const frame={L,R:L,balls:[[1,-1,0]],weight:[0,0,0],
  strings:[['CW',[.3,0,0],support([1,0,0]),'Y0',support([1.01,0,0]),'Y0']],
  tension:[[.1,.5,null,.7]]}

test('every drawn edge takes the pull of its strand, in material order',()=>{
  const path=[[0,0,0],[.5,0,0],[1,0,0],[1,-.5,0],[1,-1,0],[1.005,-.5,0],[1.01,0,0],[1.01,-.5,0],[1,-1,0]]
  assert.deepEqual(edgePulls(frame,0,path),[.1,.1,.5,.5,null,null,.7,.7])
})

test('the readout takes the strongest strand at the yo-yo',()=>{
  assert.equal(ballPull(frame,0),.7)
  assert.equal(ballPull({...frame,tension:[[.9,null,null,null]]},0),null)
  assert.ok(Math.abs(ballWeight('5A')-.6426)<.001)
})

test('the colour scale is continuous and saturates',()=>{
  for(const [a,b] of [[99,6],[1.999,2],[2.001,2],[0,.001]]){
    const at=pullColor(b)
    pullColor(a).forEach((v,i)=>assert.ok(Math.abs(v-at[i])<.01))
  }
})
