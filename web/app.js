'use strict';
const $=id=>document.getElementById(id), START='\u0002', STOP='\u0003', UNKNOWN='\u0004';
let model=null;
const validMatrix=(a,n,width)=>Array.isArray(a)&&a.length===n&&a.every(row=>Array.isArray(row)&&row.length===width&&row.every(Number.isFinite));
function modelFrom(data){
 const {alphabet:a,context:k,dim:d,embeddings:e,weights:w,bias:b}=data??{};
 if(data?.format!=='astracore-nova-char-v1'||!Array.isArray(a)||a.length<3||a.length>512||!a.every(c=>typeof c==='string'&&[...c].length===1)||new Set(a).size!==a.length||![START,STOP,UNKNOWN].every(c=>a.includes(c))||!Number.isInteger(k)||k<1||k>128||!Number.isInteger(d)||d<1||d>128||!validMatrix(e,a.length,d)||!validMatrix(w,a.length,d)||!Array.isArray(b)||b.length!==a.length||!b.every(Number.isFinite))throw Error('Invalid checkpoint');
 return {a,k,d,e,w,b,ids:new Map(a.map((c,i)=>[c,i]))};
}
function fromSeed(seed){let s=seed>>>0;return ()=>{s=(Math.imul(1664525,s)+1013904223)>>>0;return s/4294967296;};}
function generate(m,prompt,count,seed){
 const random=fromSeed(seed),ids=[...('User: '+prompt+'\nNova: ')].map(c=>m.ids.get(c)??m.ids.get(UNKNOWN));let out='';
 for(let step=0;step<count;step++){
  const v=Array(m.d).fill(0),pad=Math.max(0,m.k-ids.length),tail=ids.slice(-m.k),den=m.k*(m.k+1)/2;
  for(let q=0;q<m.k;q++){const key=q<pad?m.ids.get(START):tail[q-pad],a=(q+1)/den;for(let j=0;j<m.d;j++)v[j]+=a*m.e[key][j];}
  const h=v.map(x=>Math.tanh(3*x));const ranked=m.a.map((c,i)=>({c,i,score:m.b[i]+m.w[i].reduce((s,w,j)=>s+w*h[j],0)})).filter(x=>x.c!==START&&x.c!==UNKNOWN).sort((a,b)=>b.score-a.score).slice(0,8);
  const weights=ranked.map(x=>Math.exp((x.score-ranked[0].score)/.7));let x=random()*weights.reduce((a,b)=>a+b,0),i=0;
  while(i<weights.length-1&&x>=weights[i])x-=weights[i++];
  const next=ranked[i];if(next.c===STOP)break;
  out+=next.c;ids.push(next.i);
 }return out;
}
function node(tag,txt){const x=document.createElement(tag);x.textContent=txt;return x;}
$('demo').onclick=()=>{$('prompt').value='What is a test?';$('prompt').focus();};
$('clear').onclick=()=>{$('messages').replaceChildren();$('prompt').value='';$('status').textContent=model?'Local checkpoint ready.':'The local checkpoint is not ready.';};
$('length').oninput=()=>{$('length-val').value=$('length').value;};
$('run').onsubmit=e=>{e.preventDefault();if(!model)return;const prompt=$('prompt').value.trim(),seed=$('seed').valueAsNumber,n=$('length').valueAsNumber;
 if(!prompt||prompt.length>240||!Number.isInteger(seed)||seed<0||seed>2147483647||!Number.isInteger(n)||n<10||n>180){$('status').textContent='Check prompt, seed and length.';return;}
 const output=generate(model,prompt,n,seed),card=node('article','');
 card.append(node('h3','Prompt'),node('p',prompt),node('h3','Model continuation'),node('pre',output||'(Model generated a stop character.)'));
 $('messages').prepend(card);while($('messages').children.length>4)$('messages').lastElementChild.remove();
 $('status').textContent='Finished locally. Seed '+seed+'; '+[...output].length+' characters.';
};
const get=async path=>{const r=await fetch(path);if(!r.ok)throw Error();return r.json();};
Promise.all([get('../models/astracore-nova-char.json'),get('../models/metrics.json')]).then(([x,m])=>{
 model=modelFrom(x);$('generate').disabled=false;$('status').textContent='Local checkpoint ready.';
 $('metrics').textContent=m.parameters+' parameters · '+m.training_records+' training examples · held-out perplexity '+m.holdout_untrained.perplexity+' before training, '+m.holdout_trained.perplexity+' after training.';
}).catch(()=>{$('status').textContent='Could not load the local checkpoint. Start the static server from the repository root.';$('metrics').textContent='Measurements unavailable.';});
