import {position} from './cord.js'

const GRAB=16
const LABELS={Y0:'#2f6bff',Y1:'#9a4dff',CW:'#ffc62e'}

/** Fractions of 3D length along a cord, the measure the solver uses for a dragged point. */
export function measure(frame,index){
  const points=frame.strings[index].map(key=>position(frame,key))
  const s=[0]
  for(let i=1;i<points.length;i++)s.push(s[i-1]+Math.hypot(...points[i].map((v,k)=>v-points[i-1][k])))
  return {points,fractions:s.map(v=>v/(s.at(-1)||1))}
}

export const project=(view,i,[x,y])=>[view.origin[i][0]+x*view.scale[i],view.origin[i][1]-y*view.scale[i]]

/** Everything that can be dragged in a frame, in video pixels, with earlier corrections applied. */
export function handles(clip,view,i,marks,strings=true){
  const frame=clip.frames[i],placed=new Map(marks.filter(m=>m.frame===i&&m.at==null).map(m=>[m.target,m]))
  const at=(target,p)=>placed.has(target)?[placed.get(target).x,placed.get(target).y]:project(view,i,p)
  const objects=frame.balls.map((p,k)=>({target:'Y'+k,point:at('Y'+k,p),moved:placed.has('Y'+k)}))
  if(frame.weight)objects.push({target:'CW',point:at('CW',frame.weight),moved:placed.has('CW')})
  const cords=!strings?[]:frame.strings.map((_,k)=>{
    const {points,fractions}=measure(frame,k)
    return {target:'cord'+k,line:points.map((p,j)=>at(frame.strings[k][j],p)),fractions}
  })
  const bends=marks.filter(m=>m.frame===i&&m.at!=null).map(m=>({target:m.target,at:m.at,point:[m.x,m.y],moved:true}))
  return {objects,cords,bends}
}

/** The nearest object, then an existing string point, then any place on a string. */
export function pick({objects,cords,bends},[x,y],reach){
  let best
  const near=(item,limit)=>{
    const d=Math.hypot(item.point[0]-x,item.point[1]-y)
    if(d<=limit&&(!best||d<best.distance))best={...item,distance:d}
  }
  objects.forEach(o=>near(o,reach*1.4))
  if(!best)bends.forEach(b=>near(b,reach))
  if(best)return best
  for(const {target,line,fractions:at} of cords)for(let i=1;i<line.length;i++){
    const [a,b]=[line[i-1],line[i]],dx=b[0]-a[0],dy=b[1]-a[1]
    const u=Math.min(1,Math.max(0,((x-a[0])*dx+(y-a[1])*dy)/(dx*dx+dy*dy||1)))
    const fraction=at[i-1]+u*(at[i]-at[i-1])
    // The ends belong to the objects or hands that hold the string.
    if(fraction>.02&&fraction<.98)near({target,at:fraction,point:[a[0]+u*dx,a[1]+u*dy]},reach)
  }
  return best
}

export function corrector({root,canvas,video,onChange}){
  const ctx=canvas.getContext('2d')
  let clip,view,strings,marks=[],history=[],index=0,drag
  const layout=()=>{
    const ratio=devicePixelRatio||1,w=canvas.clientWidth,h=canvas.clientHeight
    if(canvas.width!==Math.round(w*ratio)||canvas.height!==Math.round(h*ratio)){
      canvas.width=Math.round(w*ratio);canvas.height=Math.round(h*ratio)
    }
    const s=Math.min(w/view.width,h/view.height)
    return {ratio,s,x:(w-view.width*s)/2,y:(h-view.height*s)/2}
  }
  const local=event=>{
    const box=canvas.getBoundingClientRect(),{s,x,y}=layout()
    return [(event.clientX-box.left-x)/s,(event.clientY-box.top-y)/s]
  }
  function draw(){
    if(!clip)return
    const {ratio,s,x,y}=layout()
    ctx.setTransform(1,0,0,1,0,0)
    ctx.clearRect(0,0,canvas.width,canvas.height)
    ctx.setTransform(ratio*s,0,0,ratio*s,ratio*x,ratio*y)
    if(video.readyState>1)ctx.drawImage(video,0,0,view.width,view.height)
    const {objects,cords,bends}=handles(clip,view,index,marks,strings)
    ctx.lineWidth=2/s
    ctx.strokeStyle='#ff8a2bcc'
    for(const {line} of cords){
      ctx.beginPath()
      line.forEach((p,i)=>i?ctx.lineTo(...p):ctx.moveTo(...p))
      ctx.stroke()
    }
    for(const {target,point,moved} of [...bends,...objects]){
      ctx.beginPath()
      ctx.arc(...point,(target.startsWith('cord')?6:11)/s,0,Math.PI*2)
      ctx.strokeStyle='#fff';ctx.lineWidth=5/s;ctx.stroke()
      ctx.strokeStyle=LABELS[target]??'#ff8a2b';ctx.lineWidth=3/s;ctx.stroke()
      if(moved){ctx.fillStyle=ctx.strokeStyle+'66';ctx.fill()}
    }
  }
  function commit(next){
    marks=next
    draw();onChange(marks)
  }
  canvas.addEventListener('pointerdown',event=>{
    if(!clip)return
    const p=local(event),hit=pick(handles(clip,view,index,marks,strings),p,GRAB/layout().s)
    if(!hit)return
    canvas.setPointerCapture(event.pointerId)
    drag={target:hit.target,at:hit.at,offset:[hit.point[0]-p[0],hit.point[1]-p[1]],before:marks}
  })
  canvas.addEventListener('pointermove',event=>{
    if(!drag)return
    const p=local(event),same=m=>m.frame===index&&m.target===drag.target&&m.at===drag.at
    const inside=(v,size)=>Math.min(size,Math.max(0,v))
    const mark={frame:index,target:drag.target,
      x:inside(p[0]+drag.offset[0],view.width),y:inside(p[1]+drag.offset[1],view.height)}
    if(drag.at!=null)mark.at=drag.at
    commit([...drag.before.filter(m=>!same(m)),mark])
  })
  const release=()=>{
    if(drag&&drag.before!==marks)history.push(drag.before)
    drag=undefined
  }
  canvas.addEventListener('pointerup',release)
  canvas.addEventListener('pointercancel',release)
  video.addEventListener('seeked',draw)
  video.addEventListener('loadeddata',draw)
  new ResizeObserver(draw).observe(canvas)
  return {
    open(motion,matched,frame,withStrings){
      clip=motion;view=matched;index=frame;strings=withStrings;history=[]
      root.hidden=false
      commit([])
    },
    show(frame){index=frame;drag=undefined;draw()},
    undo(){if(history.length)commit(history.pop())},
    close(){clip=undefined;root.hidden=true},
    get marks(){return marks},
    get active(){return !!clip}
  }
}
