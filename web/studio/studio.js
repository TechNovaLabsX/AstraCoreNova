'use strict';
const by=id=>document.getElementById(id);
const form=by('diagram-form'),canvas=by('diagram'),ctx=canvas.getContext('2d');
const feedback=by('feedback'),image=by('png'),clip=by('video');
const colors={blue:['#245c92','#deeffe','#154775'],green:['#246c55','#dff4eb','#145b44'],violet:['#694ba7','#eee5fc','#4f338e']};
let current=null,recording=false;
const segmenter=typeof Intl.Segmenter==='function'?new Intl.Segmenter(undefined,{granularity:'grapheme'}):null;
const length=s=>segmenter?[...segmenter.segment(s)].length:[...s].length;
function rectangle(x,y,w,h,r,fill){
  ctx.beginPath();ctx.roundRect(x,y,w,h,r);ctx.fillStyle=fill;ctx.fill();
}
function paint(data,active=-1){
  const {title,steps,tone}=data,[accent,light,dark]=colors[tone];
  ctx.fillStyle='#fff';ctx.fillRect(0,0,800,900);
  ctx.fillStyle='#eff7fd';ctx.fillRect(0,0,800,145);
  ctx.textAlign='center';ctx.textBaseline='middle';
  ctx.fillStyle=dark;ctx.font='600 20px system-ui, sans-serif';
  ctx.fillText('ASTRACORENOVA  •  FLOWCHART STUDIO',400,48,710);
  ctx.fillStyle='#102543';ctx.font='750 40px system-ui, sans-serif';ctx.fillText(title,400,101,700);
  const interval=Math.min(138,675/steps.length);
  const start=176+(675-steps.length*interval)/2;
  const height=Math.min(73,interval-20);
  steps.forEach((step,i)=>{
    const top=start+i*interval, emphasized=i===active;
    if(i>0){
      const bottom=top-7;ctx.strokeStyle=accent;ctx.lineWidth=3;
      ctx.beginPath();ctx.moveTo(400,top-interval+height+2);ctx.lineTo(400,bottom);
      ctx.moveTo(394,bottom-6);ctx.lineTo(400,bottom);ctx.lineTo(406,bottom-6);ctx.stroke();
    }
    rectangle(90,top,620,height,15,emphasized?accent:light);
    rectangle(109,top+(height-32)/2,32,32,8,emphasized?'#fff':accent);
    ctx.fillStyle=emphasized?dark:'#fff';ctx.font='700 16px system-ui, sans-serif';
    ctx.fillText(String(i+1),125,top+height/2);
    ctx.fillStyle=emphasized?'#fff':dark;ctx.font='650 28px system-ui, sans-serif';
    ctx.fillText(step,423,top+height/2,525);
  });
}
function update(){
  const title=by('diagram-title').value.trim();
  const steps=by('diagram-steps').value.split(/\r?\n/).map(s=>s.trim()).filter(Boolean);
  const tone=by('di-color').value;
  if(!title||length(title)>60||steps.length<2||steps.length>8||steps.some(s=>length(s)>60)||!Object.hasOwn(colors,tone)){
    feedback.textContent='Enter a title and 2–8 steps. Use no more than 60 characters per line.';return;
  }
  current={title,steps,tone};
  const list=by('text-steps');
  list.replaceChildren(...steps.map(s=>{const li=document.createElement('li');li.textContent=s;return li;}));
  canvas.setAttribute('aria-label',title+' flowchart with '+steps.length+' steps');
  paint(current);feedback.textContent='Diagram updated.';
}
function save(blob,name){
  const source=URL.createObjectURL(blob);
  const a=document.createElement('a');a.href=source;a.download=name;document.body.append(a);a.click();a.remove();
  setTimeout(()=>URL.revokeObjectURL(source),3000);
}
image.onclick=()=>{
 if(!current||recording)return;
 canvas.toBlob(blob=>{
   if(!blob){feedback.textContent='The PNG could not be created.';return;}
   save(blob,'astracorenova-flowchart.png');feedback.textContent='PNG downloaded.';
 },'image/png');
};
const candidates=['video/webm;codecs=vp8','video/webm','video/mp4'];
const mime=typeof MediaRecorder==='function'&&typeof canvas.captureStream==='function'?candidates.find(x=>MediaRecorder.isTypeSupported(x)):null;
clip.disabled=!mime;
if(!mime)clip.title='This browser can export PNG but does not support recording the canvas.';
clip.onclick=()=>{
  if(!current||!mime||recording)return;
  const work=current;
  const stream=canvas.captureStream(24);
  let recorder;
  try {recorder=new MediaRecorder(stream,{mimeType:mime});}
  catch {stream.getTracks().forEach(t=>t.stop());feedback.textContent='This browser could not start recording. PNG is still available.';return;}
  recording=true;clip.disabled=true;image.disabled=true;form.querySelector('button').disabled=true;
  feedback.textContent='Rendering the animation…';
  const parts=[];
  let active=true,frame=0,timer=0;
  const finish=()=>{
    active=false;cancelAnimationFrame(frame);clearTimeout(timer);
    stream.getTracks().forEach(t=>t.stop());
    paint(current);recording=false;clip.disabled=false;image.disabled=false;form.querySelector('button').disabled=false;
  };
  recorder.ondataavailable=e=>{if(e.data?.size)parts.push(e.data);};
  recorder.onerror=()=>{finish();feedback.textContent='Could not record this video. Try downloading the PNG.';};
  recorder.onstop=()=>{
    if(!active)return;
    const type=recorder.mimeType||mime;
    finish();
    if(!parts.length){feedback.textContent='No video was recorded. PNG is still available.';return;}
    save(new Blob(parts,{type}),'astracorenova-flowchart.'+(type.includes('mp4')?'mp4':'webm'));
    feedback.textContent='Animated video downloaded.';
  };
  const delay=520,start=performance.now();
  function tick(now){
    if(!active)return;
    paint(work,Math.min(work.steps.length-1,Math.floor((now-start)/delay)));
    frame=requestAnimationFrame(tick);
  }
  try{
    paint(work,0);recorder.start(200);
    frame=requestAnimationFrame(tick);
    timer=setTimeout(()=>{if(recorder.state==='recording')recorder.stop();},delay*work.steps.length+280);
  }catch{finish();feedback.textContent='The browser could not record the animation.';}
};
form.onsubmit=e=>{e.preventDefault();if(!recording)update();};
update();
