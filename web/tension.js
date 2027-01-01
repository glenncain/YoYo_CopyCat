import manifest from '../models/manifest.json' with {type:'json'}
import {position} from './cord.js'

const GRAVITY=9.81
// Relative to the weight of the yo-yo. Orange and teal stay free for strands
// whose pull cannot be read, so the scale runs from blue to magenta.
const scale=[[0,[.13,.56,1]],[.5,[.42,.24,.95]],[2,[.85,.1,.75]],[6,[.86,0,.22]]]

export function ballWeight(division){
  return manifest.profiles[manifest.divisions[division].profile].massGrams/1000*GRAVITY
}

export function pullColor(ratio){
  const k=scale.findIndex(([at])=>at>=ratio)
  if(k<0)return scale.at(-1)[1]
  if(k===0)return scale[0][1]
  const [a,from]=scale[k-1],[b,to]=scale[k]
  return from.map((v,i)=>v+(to[i]-v)*(ratio-a)/(b-a))
}

// Newtons on each edge of a drawn path. Its supports are the nearest drawn
// points in material order.
export function edgePulls(frame,index,path){
  const route=frame.strings[index],pulls=frame.tension[index]
  const pins=route.flatMap((node,i)=>Array.isArray(node)&&i<route.length-1?[]:[node])
  const out=[]
  let at=0
  for(let k=1;k<pins.length;k++){
    let end=path.length-1
    if(k<pins.length-1){
      const goal=position(frame,pins[k])
      const squared=path.map(p=>p.reduce((sum,v,i)=>sum+(v-goal[i])**2,0))
      // Later visits to the same support lie beyond the next one. Take the
      // first approach that is nearly as close as any other.
      const best=Math.min(...squared.slice(at))
      end=at
      while(squared[end]>(Math.sqrt(best)+.004)**2)end++
      while(end+1<path.length&&squared[end+1]<squared[end])end++
    }
    for(let i=at;i<end;i++)out.push(pulls[k-1])
    at=end
  }
  return out
}

// The strongest strand at the yo-yo of this cord, where it can be read.
export function ballPull(frame,index){
  const names=frame.strings[index].filter(node=>!Array.isArray(node))
  const pulls=frame.tension[index].filter((pull,k)=>pull!=null&&
    [names[k],names[k+1]].includes('Y'+index))
  return pulls.length ? Math.max(...pulls) : null
}
