// This script is included only by the loopback viewer.
const header=document.querySelector('header');
$('runName').textContent=meta.run;
const badge=node(header,'span','','');badge.id='liveState';
const follow=node(header,'button','Follow live');follow.id='goLive';
const box=node(document.querySelector('section'),'div');box.id='chatBox';box.hidden=!meta.chat;
const chatTitle=node(box,'button','Chat with agent');chatTitle.id='chatTitle';
const messages=node(box,'div');messages.id='messages';messages.hidden=true;
const composer=node(box,'div',null,'row'),input=node(composer,'textarea');
input.rows=1;input.placeholder='Steer the agent or ask about this step…';input.maxLength=2000;
input.setAttribute('aria-label','Message the agent');
const send=node(composer,'button','Send ↗');send.id='send';
const info=node(box,'small','Messages go to T3. A busy agent reads them next turn. Use the handset for emergencies.');
info.id='chatInfo';
const current=()=>{t=D;draw();list.scrollTop=list.scrollHeight};
follow.onclick=()=>{pause();following=true;current();state(meta)};
function state(m){
 badge.className=m.live&&!m.paused&&!m.view?'live':'';
 badge.textContent=!m.live?'● Replay':m.paused?'● Stopped':m.view?'● Check feed':'● Live';
 follow.hidden=!m.live||following;
 $('end').textContent=m.live?m.active.length+' active · '+m.queued.length+' queued':'Recorded through '+end;
 $('foot').textContent=[m.reason||m.view,!m.live?'No live telemetry. Showing a recording.':following?'Following latest measurements.':'Reviewing history. Playback controls affect only the viewer.',gaps.length+' gaps · '+invalid+' invalid samples · '+missing+' missing images'].filter(Boolean).join(' · ');
}
let stepKey='';
function updateSteps(){
 for(const s of L)if(s.pending)s.liveState=meta.active.includes(s.reply.goal_id)?'Executing':meta.queued.includes(s.reply.goal_id)?'Queued':null;
 const key=JSON.stringify(L.map(s=>[s.code,s.action,s.liveState,s.goalFailed,s.reply?.state]));
 if(key!==stepKey){stepKey=key;rebuild();if(following)list.scrollTop=list.scrollHeight}
}
following=meta.live&&!initialStep;
updateSteps();state(meta);
if(following){pause();history.replaceState(null,'',location.pathname);current()}else draw();
async function poll(){
 try{
  const res=await fetch('/feed?'+new URLSearchParams({run:meta.run,rev:meta.rev,rows:R.length}),{signal:AbortSignal.timeout(4000)});
  if(!res.ok)throw Error();
  const {data,reset,...m}=await res.json();
  if(reset){if(!input.value&&!send.disabled)location.replace('/');else badge.textContent='New run · refresh';return}
  if(!meta.live&&m.live){pause();following=true}
  Object.assign(meta,m);
  if(data){
   const {rows,...rest}=data;
   for(const row of rows)R.push(row);
   bounds(rows);D=R.at(-1)[0];$('seek').max=D;$('duration').textContent='/ '+fmt(D,2);
   ({log:L,events,frames:F,actions:A,gaps,invalid,missing,end}=rest);
   $('jump').disabled=!A.length;$('empty').hidden=!!L.length;
   if(F[fi]?.[1]!==$("photo").getAttribute("src"))fi=-2;
  }
  updateSteps();state(meta);
  if(following)t=D;
  if(data){filter();draw()}
 }catch{badge.className='';badge.textContent='● Disconnected';$('foot').textContent='Viewer disconnected. Last image frozen.'}
 finally{setTimeout(poll,meta.live?500:1400)}
}
poll();
let busy=false,old='';
async function historyFeed(){
 if(busy||messages.hidden)return;
 busy=true;
 try{
  const res=await fetch('/chat');if(!res.ok)throw Error();
  const d=await res.json(),key=JSON.stringify(d);
  if(key===old)return;
  old=key;messages.replaceChildren();
  chatTitle.textContent='Chat · '+d.status+'  ▾';
  for(const m of d.messages){node(messages,'strong',m.role==='user'?'YOU':'AGENT');node(messages,'p',m.text)}
  messages.scrollTop=messages.scrollHeight;
 }catch{chatTitle.textContent='Chat unavailable · retrying'}finally{busy=false}
}
chatTitle.onclick=()=>{messages.hidden=!messages.hidden;if(messages.hidden)chatTitle.textContent='Chat with agent ▸';else{old='';historyFeed()}};
if(meta.chat)setInterval(historyFeed,3000);
send.onclick=async()=>{
 if(!input.value.trim()||send.disabled)return;
 send.disabled=true;input.readOnly=true;info.textContent='Sending to T3…';
 try{
  const res=await fetch('/chat',{method:'POST',headers:{'Content-Type':'application/json','X-G1':'steer'},
   body:JSON.stringify({text:input.value,run:meta.run,time:t,following})});
  if(!res.ok)throw Error();
  input.value='';info.textContent='Sent to T3 · Busy agents read messages next turn. Chat is not an emergency stop.';
  messages.hidden=false;old='';historyFeed();
 }catch{info.textContent='Delivery unconfirmed. Check T3 before retrying.'}
 finally{send.disabled=false;input.readOnly=false}
};
input.onkeydown=e=>{if(e.key==='Enter'&&!e.shiftKey&&!e.isComposing){e.preventDefault();send.click()}};
