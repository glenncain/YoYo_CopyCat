import test from 'node:test'
import assert from 'node:assert/strict'
import {handles,measure,pick,project} from '../web/correct.js'

const frame={balls:[[0,-1,0]],weight:[1,0,0],strings:[['CW',[0,0,0],'Y0']]}
const clip={frames:[frame]}
const view={width:640,height:640,origin:[[320,320]],scale:[100]}

test('string points are measured along the cord and drawn where the video shows them',()=>{
  const {fractions}=measure(frame,0)
  assert.deepEqual(fractions,[0,.5,1])
  assert.deepEqual(project(view,0,[1,1,5]),[420,220])
})

test('objects win over the string that ends on them',()=>{
  const shown=handles(clip,view,0,[])
  assert.equal(pick(shown,[418,322],16).target,'CW')
  const hit=pick(shown,[371,325],16)
  assert.equal(hit.target,'cord0')
  assert.ok(Math.abs(hit.at-.245)<1e-6)
  assert.deepEqual(hit.point,[371,320])
  assert.equal(pick(shown,[500,500],16),undefined)
})

test('a moved object carries its string end and stays where it was dropped',()=>{
  const shown=handles(clip,view,0,[{frame:0,target:'Y0',x:300,y:400},{frame:1,target:'CW',x:0,y:0}])
  assert.deepEqual(shown.objects.map(o=>[o.target,o.point,o.moved]),[['Y0',[300,400],true],['CW',[420,320],false]])
  assert.deepEqual(shown.cords[0].line.at(-1),[300,400])
})

test('a replay that is tracked again offers no string to drag',()=>{
  assert.equal(pick(handles(clip,view,0,[],false),[371,325],16),undefined)
})
