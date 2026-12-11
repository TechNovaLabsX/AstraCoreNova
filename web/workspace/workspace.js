'use strict';
const $=id=>document.getElementById(id), START='\u0002', STOP='\u0003', UNKNOWN='\u0004';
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

const STORE="astra-workspace-v1";
const MODELS={int8:"../../models/astracore-nova-char-int8.json",float:"../../models/astracore-nova-char.json"};
const names={int8:"Astra Mini · INT8",float:"Astra Mini · Original"};
const make=(tag,value)=>{const n=document.createElement(tag);if(value!==undefined)n.textContent=String(value);return n;};
const txt=(x,n)=>typeof x==="string"?x.slice(0,n):"";
const local=()=>{try{return JSON.parse(localStorage.getItem(STORE)||"{}")||{};}catch{return {};}};
let state=local(), selected=state.selected, current=null, picks=[], token=0;
let prefs={size:state.prefs?.size==="large"?"large":"normal",
           length:[60,110,160].includes(state.prefs?.length)?state.prefs.length:110,
           mode:"guided"};
state={folders:Array.isArray(state.folders)?[...new Set(state.folders.map(x=>txt(x,32)).filter(Boolean))].slice(0,12):[],
       chats:Array.isArray(state.chats)?state.chats.filter(x=>x&&typeof x.id==="string").slice(0,24).map(x=>({
         id:txt(x.id,60),title:txt(x.title,50)||"New chat",folder:txt(x.folder,32),pinned:x.pinned===true,
         rows:Array.isArray(x.rows)?x.rows.filter(y=>y&&["user","assistant"].includes(y.role)).slice(-32).map(y=>({
           role:y.role,text:txt(y.text,240),...(y.role==="assistant"&&y.mode==="experimental"?{mode:"experimental"}:{}),files:Array.isArray(y.files)?y.files.slice(0,3).map(n=>txt(n,120)):[]})):[]
       })):[]};
const save=()=>{try{localStorage.setItem(STORE,JSON.stringify({...state,selected,prefs:{size:prefs.size,length:prefs.length}}));}catch{/* The session remains available in this tab. */}};
const active=()=>state.chats.find(x=>x.id===selected);
function newChat(){
 if(state.chats.length>=24){$("status").dataset.alert="true";$("status").textContent="24 chats are saved. Delete one before starting another.";return;}
 const id=globalThis.crypto?.randomUUID?.()??String(Date.now())+Math.random();
 state.chats.unshift({id,title:"New chat",folder:"",rows:[]});select(id);
}
function select(id){
 selected=id;picks=[];$("prompt").value="";draw();save();
 drawer(false);
}
function option(label,value){const o=make("option",label);o.value=value;return o;}
function draw(){
 const chat=active(), filter=$("filter").options.length?$("filter").value:"*";
 $("filter").replaceChildren(option("All folders","*"),option("Unfiled",""), ...state.folders.map(n=>option(n,n)));
 if([...$("filter").options].some(x=>x.value===filter)) $("filter").value=filter;
 $("move").replaceChildren(option("Unfiled",""),...state.folders.map(n=>option(n,n)));
 $("move").disabled=!chat;$("delete-chat").disabled=!chat;$("pin-chat").disabled=!chat;
 $("pin-chat").textContent=chat?.pinned?"Unpin chat":"Pin chat";
 if(chat)$("move").value=chat.folder;
 $("chat-title").textContent=chat?.title??"New chat";
 const query=$("search").value.trim().toLocaleLowerCase();
 const list=$("history"), pinned=$("pinned");list.replaceChildren();pinned.replaceChildren();
 for(const c of state.chats){
  if($("filter").value!=="*"&&c.folder!==$("filter").value)continue;
  if(query&&![c.title,...c.rows.map(m=>m.text)].some(s=>s.toLocaleLowerCase().includes(query)))continue;
  const b=make("button",c.title);b.type="button";b.setAttribute("aria-current",String(c.id===selected));b.onclick=()=>select(c.id);
  (c.pinned?pinned:list).append(b);
 }
 $("pinned-group").hidden=!pinned.children.length;
 if(!list.children.length)list.append(make("p",query?"No chats match.":"No recent chats."));
 $("messages").replaceChildren();
 $("welcome").hidden=!!chat?.rows.length;
 for(const m of chat?.rows??[]){
  const card=make("article");card.className=m.role;
  card.append(make("strong",m.role==="user"?"You":m.mode==="experimental"?"AstraCoreNova · Experimental sample (not an answer)":"AstraCoreNova"),make("span",m.text));
  if(m.files?.length)card.append(make("p","Local attachment names: "+m.files.join(", ")));
  $("messages").append(card);
 }
 drawPicks();
}
function drawPicks(){
 $("attachments").replaceChildren();
 picks.forEach((file,idx)=>{
   const row=make("li"), remove=make("button",file.name+" ×");remove.type="button";
   remove.setAttribute("aria-label","Remove "+file.name);
   remove.onclick=()=>{picks.splice(idx,1);drawPicks();};
   row.append(remove);$("attachments").append(row);
 });
}
function restorePacked(d){
 if(d?.format!=="astracore-nova-char-int8-v1"||!Array.isArray(d.alphabet)||d.alphabet.length>512||
    !Number.isInteger(d.dim)||d.dim<1||d.dim>128||
    !Array.isArray(d.embeddings)||!Array.isArray(d.weights)||
    d.embeddings.length!==d.alphabet.length||d.weights.length!==d.alphabet.length)throw Error("Invalid INT8");
 function unpack(row,n){
  if(!row||!Number.isFinite(row.scale)||row.scale<=0||row.scale>1e6||typeof row.int8!=="string"||
  row.int8.length!==4*Math.ceil(n/3))throw Error("Invalid INT8 row");
  const bytes=atob(row.int8);
  if(bytes.length!==n)throw Error("Invalid INT8 length");
  return [...bytes].map(c=>{const x=c.charCodeAt(0);if(x===128)throw Error("Invalid INT8 byte");return (x<128?x:x-256)*row.scale;});
 }
 return modelFrom({...d,format:"astracore-nova-char-v1",embeddings:d.embeddings.map(r=>unpack(r,d.dim)),
  weights:d.weights.map(r=>unpack(r,d.dim)),bias:unpack(d.bias,d.alphabet.length)});
}
async function loadModel(){
 const mode=$("model").value, request=++token;current=null;syncSend();
 $("status").dataset.alert="false";$("status").textContent="Loading "+names[mode]+"…";
 try{
  const response=await fetch(MODELS[mode]);
  if(!response.ok)throw Error("Unavailable");
  const parsed=await response.json(), m=mode==="int8"?restorePacked(parsed):modelFrom(parsed);
  if(request!==token)return;
  current=m;syncSend();$("status").textContent=names[mode]+" ready · local text generation.";
 }catch{if(request===token){$("status").dataset.alert="true";$("status").textContent="Checkpoint unavailable. Guided answers still work. Switch to Guided or try the other model.";}}
}
for(const button of document.querySelectorAll("[data-picker]")){
 button.onclick=()=>{const input=$(button.dataset.picker);input.value="";input.click();$("attach").open=false;};
}
for(const id of ["camera","photos","files"]){
 $(id).onchange=()=>{
  for(const file of $(id).files){
   if(picks.length>=3)break;
   picks.push({name:txt(file.name,120)||"Unnamed attachment"});
  }
  $(id).value="";drawPicks();
  if(picks.length)$("status").textContent="Attachment names added locally. The model does not read their contents.";
 };
}
$("new-chat").onclick=newChat;
$("drawer-home").onclick=()=>drawer(false);
$("pin-chat").onclick=()=>{const c=active();if(c){c.pinned=!c.pinned;draw();save();}};
function panel(name){
 const ids={search:"search-box",settings:"settings-panel"};
 const target=$(ids[name]);
 const show=target.hidden;
 for(const [key,id] of Object.entries(ids)){
   const open=show&&key===name;$(id).hidden=!open;
   $(key+"-toggle").setAttribute("aria-expanded",String(open));
 }
 if(name==="search"&&show)$("search").focus();
 if($("search-box").hidden&&$("search").value){$("search").value="";draw();}
}
function closePanels(){
 for(const [key,id] of [["search","search-box"],["settings","settings-panel"]]){
   $(id).hidden=true;$(key+"-toggle").setAttribute("aria-expanded","false");
 }
 if($("search").value){$("search").value="";draw();}
}
$("search-toggle").onclick=()=>panel("search");


let settingDetail=null;
function showSettingsDetail(key){
 settingDetail=key;
 const selected=key===null?null:document.querySelector('[data-setting-row="'+key+'"]');
 $("settings-heading").textContent=selected?selected.querySelector("span").textContent:"Settings";
 $("settings-overview").hidden=!!key;
 $("settings-search-footer").hidden=!!key;
 $("settings-details").hidden=!key;
 for(const detail of document.querySelectorAll("[data-setting-detail]"))detail.hidden=detail.dataset.settingDetail!==key;
 $("settings-card").scrollTop=0;
}
function filterSettings(){
 const q=$("settings-search").value.trim().toLocaleLowerCase();let shown=0;
 for(const row of document.querySelectorAll("[data-setting-row]")){
  row.hidden=!!q&&!row.dataset.keywords.includes(q)&&!row.textContent.toLocaleLowerCase().includes(q);
  if(!row.hidden)shown++;
 }
 for(const group of document.querySelectorAll(".settings-category"))group.hidden=!group.querySelector("button:not([hidden])");
 $("settings-empty").hidden=shown>0;
}
$("settings-toggle").onclick=()=>{
 panel("settings");
 if(!$("settings-panel").hidden){
  $("settings-search").value="";filterSettings();showSettingsDetail(null);$("settings-back").focus();
 }
};
$("settings-back").onclick=()=>{
 if(settingDetail){const key=settingDetail;showSettingsDetail(null);document.querySelector('[data-setting-row="'+key+'"]')?.focus();}
 else{closePanels();$("settings-toggle").focus();}
};
$("settings-search").oninput=filterSettings;
for(const row of document.querySelectorAll("[data-setting-row]"))row.onclick=()=>{showSettingsDetail(row.dataset.settingRow);$("settings-back").focus();};
document.addEventListener("click",e=>{
 const el=e.target;
 if(!el.closest)return;
 if($("attach").open&&!el.closest("#attach"))$("attach").open=false;
 if(!el.closest("#search-box,#settings-card,#search-toggle,#settings-toggle"))closePanels();
 if($("sidebar").classList.contains("open")&&!el.closest("#sidebar,#nav,#settings-panel"))drawer(false);
});
function syncSend(){
 const exp=prefs.mode==="experimental";
 $("generate").disabled=exp&&!current;
 $("compose-mode").hidden=!exp;
}
function applyPrefs(){
 syncSend();
 document.documentElement.dataset.chatText=prefs.size;
 $("text-size").value=prefs.size;$("reply-length").value=String(prefs.length);$("answer-mode").value=prefs.mode;
}
$("text-size").onchange=()=>{prefs.size=$("text-size").value==="large"?"large":"normal";applyPrefs();save();};
$("answer-mode").onchange=()=>{prefs.mode=$("answer-mode").value==="experimental"?"experimental":"guided";applyPrefs();save();};
$("reply-length").onchange=()=>{const size=Number($("reply-length").value);if([60,110,160].includes(size)){prefs.length=size;save();}};
$("export-chat").onclick=()=>{
 const c=active();if(!c||!c.rows.length){$("status").dataset.alert="true";$("status").textContent="Open a chat with messages to export.";return;}
 const archive={format:"astra-chat-v1",title:c.title,messages:c.rows};
 const href=URL.createObjectURL(new Blob([JSON.stringify(archive,null,2)],{type:"application/json"}));
 const a=make("a");a.href=href;a.download="astracore-chat.json";a.click();setTimeout(()=>URL.revokeObjectURL(href),2000);
};
applyPrefs();
$("search").oninput=draw;$("filter").onchange=draw;
$("move").onchange=()=>{const c=active();if(c){c.folder=$("move").value;draw();save();}};
$("folder-form").onsubmit=e=>{
 e.preventDefault();const name=$("folder-name").value.trim();
 if(!name||name==="*"||state.folders.includes(name)||state.folders.length>=12)return;
 state.folders.push(name);$("folder-name").value="";draw();save();
};
$("delete-chat").onclick=()=>{
 if(!active()||!window.confirm("Delete this chat from this browser?"))return;
 state.chats=state.chats.filter(x=>x.id!==selected);select(state.chats[0]?.id);
};
function drawer(open){
 $("sidebar").classList.toggle("open",open);
 $("nav").setAttribute("aria-expanded",String(open));
 $("drawer-close").hidden=!open;
}
$("nav").onclick=()=>drawer(!$("sidebar").classList.contains("open"));
$("drawer-close").onclick=()=>drawer(false);
let touch=null;
document.addEventListener("touchstart",e=>{
 touch=null;
 if(window.innerWidth>720||e.touches.length!==1)return;
 const t=e.touches[0], open=$("sidebar").classList.contains("open");
 if(open||t.clientX<=24)touch={x:t.clientX,y:t.clientY,open};
},{passive:true});
document.addEventListener("touchend",e=>{
 if(!touch||!e.changedTouches.length)return;
 const t=e.changedTouches[0], dx=t.clientX-touch.x, dy=t.clientY-touch.y;
 if(Math.abs(dy)<45&&((!touch.open&&dx>72)||(touch.open&&dx< -72)))drawer(!touch.open);
 touch=null;
},{passive:true});
document.addEventListener("touchcancel",()=>{touch=null;},{passive:true});
document.addEventListener("keydown",e=>{if(e.key==="Escape"){$("attach").open=false;closePanels();drawer(false);}});
$("demo").onclick=()=>{closePanels();drawer(false);$("prompt").value="What is a test?";$("prompt").focus();};
$("model").onchange=loadModel;
function guidedAnswer(prompt,hasAttachments){
 const q=prompt.toLocaleLowerCase().trim().replace(/[!?.,]+$/u,"");
 const tamil=/[\u0B80-\u0BFF]/u.test(q);
 if(tamil){
  if(/(?:பின்|பின்செய்)[\s-]*(?:செய்|பண்ண|வைக்க)|(?:chat|சாட்|உரையாடல்).*\bpin\b|(?:\bpin\b).*(?:எப்படி|எங்க)/iu.test(q))
   return "Chats-ல் உரையாடலைத் திறங்க. அடுத்து Settings → Chats and folders → Chat settings → Pin chat என்பதைத் தேர்வு செய்யுங்க.";
  if(/ஏற்றுமதி|எக்ஸ்போர்ட்|பதிவிறக்க|(?:\bexport\b).*(?:எப்படி|எங்க)/iu.test(q))
   return "உரையாடலைத் திறந்து Settings → History and data → Export current chat அழுத்துங்க. அந்த chat JSON file-ஆ பதிவிறங்கும்.";
  if(/(?:chat|சாட்|உரையாடல்|வரலாறு|history).*(?:சேமி|சேமிப்|save)|(?:சேமி|save).*(?:எப்படி|chat|சாட்|உரையாடல்)/iu.test(q))
   return "உங்க chat இந்த browser-லேயே சேமிக்கப்படும். Chats பட்டியலில் அதை மீண்டும் திறக்கலாம். வேறொரு phone-க்கு தானாக வராது; தேவைப்பட்டா Export current chat பயன்படுத்துங்க.";
  if(/(?:chat|சாட்|உரையாடல்).*(?:தேடு|தேடுவது|தேடுவ|search)|(?:வரலாறு|history).*(?:எங்க|எங்கே|கிடைக்)/iu.test(q))
   return "Chats பட்டியலைத் திறந்து Search-ஐ அழுத்துங்க. Chat பெயரையோ அதில் வந்த வார்த்தையையோ type பண்ணி தேடலாம்.";
  if(/உதவி|என்ன செய்ய முடியும்|எப்படி பயன்படுத்துவது/u.test(q))
   return "இந்த app-ல் chat-ஐ சேமிக்க, தேட, pin செய்ய, JSON file-ஆ export செய்ய உதவுவேன். உதாரணம்: ‘என் chat-ஐ எப்படி சேமிப்பது?’";
 }

 if(/^(hi|hello|hey|good morning|good evening|வணக்கம்|ஹாய்|ஹலோ)$/iu.test(q))
   return tamil?"வணக்கம்! நான் AstraCoreNova. இந்த app-ஐப் பயன்படுத்த உதவலாம்.":("Hi! I’m AstraCoreNova. I can help you use the workspace."+ (hasAttachments?" I can see the attachment name, but I cannot read its contents.":""));
 if(/^(what can you do|help|how do i save a chat|how do i pin a chat|how do i export a chat)$/iu.test(q)){
   if(q.includes("pin"))return "Open Chats, choose a conversation, then open Settings → Chats and folders → Chat settings → Pin chat.";
   if(q.includes("export"))return "Open the conversation, then choose Settings → History and data → Export current chat.";
   if(q.includes("save"))return "This version keeps chat history in this browser. Open Chats to find it again; use Export current chat before switching devices.";
   return "I can help with chat history, pins and exports. Try: ‘How do I pin a chat?’ Experimental model text is available separately in Settings.";
 }
 return tamil?"இந்தக் கேள்விக்கு உறுதியான பதில் என்கிட்ட இல்லை. Chat save, pin, export பற்றி கேட்கலாம்.":"I don’t have a reliable answer to that yet. I can help with this workspace’s history, pins and exports.";
}
$("run").onsubmit=e=>{
 e.preventDefault();const prompt=$("prompt").value.trim();if(!prompt||prompt.length>240)return;
 const experimental=prefs.mode==="experimental";
 if(experimental&&!current)return;
 const output=experimental?(generate(current,prompt,prefs.length,42)||"(Model emitted a stop character.)"):guidedAnswer(prompt,picks.length>0);
 const attached=picks.map(f=>f.name);
 if(!active())newChat();
 const c=active();if(!c)return;if(!c.rows.length)c.title=prompt.slice(0,50);
 c.rows.push({role:"user",text:prompt,files:attached},{role:"assistant",text:output,files:[],...(experimental?{mode:"experimental"}:{})});c.rows=c.rows.slice(-32);
 picks=[];$("prompt").value="";$("status").dataset.alert="false";$("status").textContent=experimental?"Experimental sample generated. Next send uses Guided answers.":"Guided answer. Attachments were not read.";
 if(experimental){prefs.mode="guided";applyPrefs();}
 draw();save();
};
if(!active())selected=state.chats[0]?.id;draw();loadModel();
