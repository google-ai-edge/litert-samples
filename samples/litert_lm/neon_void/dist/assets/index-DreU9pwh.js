var e=Object.create,t=Object.defineProperty,n=Object.getOwnPropertyDescriptor,r=Object.getOwnPropertyNames,i=Object.getPrototypeOf,a=Object.prototype.hasOwnProperty,o=(e,t)=>()=>(t||(e((t={exports:{}}).exports,t,t.exports),e=null),t.exports),s=(e,i,o,s)=>{if(i&&typeof i==`object`||typeof i==`function`)for(let c of r(i))!a.call(e,c)&&c!==o&&(s=n(i,c),t(e,c,{get:s&&s.get&&!s.configurable?s.get:()=>i[c],enumerable:!s||s.enumerable}));return e},c=(n,r,o)=>(o=n==null?{}:e(i(n)),s(r||!n||!n.__esModule||!a.call(n,`default`)?t(o,`default`,{value:n,enumerable:!0}):o,n));(function(){let e=document.createElement(`link`).relList;if(e&&e.supports&&e.supports(`modulepreload`))return;for(let e of document.querySelectorAll(`link[rel="modulepreload"]`))n(e);new MutationObserver(e=>{for(let t of e)if(t.type===`childList`)for(let e of t.addedNodes)e.tagName===`LINK`&&e.rel===`modulepreload`&&n(e)}).observe(document,{childList:!0,subtree:!0});function t(e){let t={};return e.integrity&&(t.integrity=e.integrity),e.referrerPolicy&&(t.referrerPolicy=e.referrerPolicy),t.credentials=e.crossOrigin===`use-credentials`?`include`:e.crossOrigin===`anonymous`?`omit`:`same-origin`,t}function n(e){if(e.ep)return;e.ep=!0;let n=t(e);fetch(e.href,n)}})();var l=0;try{l=Number(localStorage.getItem(`neonvoid_high`))||0}catch{l=0}function u(e,t){return{x:e/2,y:t/2,vx:0,vy:0,r:12,angle:0,hp:3,maxHp:3,invuln:2,fireCd:0,triple:0,rapid:0,shield:!1,shieldTimer:0,missiles:0,missileCd:0,missileRegenT:0,alive:!0,thrusting:!1}}var d={state:`menu`,W:0,H:0,time:0,score:0,high:l,newBest:!1,gameOverAt:0,wave:0,spawnQueue:[],spawnTimer:0,wavePhase:`break`,breakTimer:1,shake:0,redFlash:0,reticleKick:0,combo:0,comboTimer:0,multiplier:1,enemies:[],bullets:[],eBullets:[],particles:[],powerups:[],floaters:[],missiles:[],waveBanner:null,owned:{},upgradeIdx:0,choices:[],cardRects:[],upgradeSel:-1,turretAngle:0,turretFire:[],turretAim:[],orbAngle:0,turretBullets:[],novas:[],lightningFx:[],chainCd:0,novaTimer:0,pdTimer:0,regenTimer:0,overdrive:0,dashCd:0,secondWindUsed:!1,laserActive:!1,laserTick:0,bestiaryIndex:0,modelChosen:!1,modelSel:-1,modelRects:[],debugReturn:`playing`,pendingUnlocks:0,stats:{waveDamage:0,waveKills:0,waveStart:0,lastRoundDps:0,lastRoundKills:0},llmPhase:`idle`,llmLoaded:0,llmTotal:0,llmMessage:``,keys:{},mouse:{x:window.innerWidth/2,y:window.innerHeight/2,down:!1},player:u(window.innerWidth,window.innerHeight)},f=e=>d.owned[e]||0,p=Math.PI*2,m=(e,t)=>e+Math.random()*(t-e),h=(e,t)=>Math.floor(m(e,t+1)),g=(e,t,n)=>e<t?t:e>n?n:e,_=(e,t,n,r)=>{let i=e-n,a=t-r;return i*i+a*a};function v(e,t){let n=parseInt(e.slice(1),16);return`rgba(${n>>16&255},${n>>8&255},${n&255},${t})`}function y(e,t,n,r,i,a){let o=n-e,s=r-t,c=o*o+s*s;if(c===0)return Math.hypot(i-e,a-t);let l=((i-e)*o+(a-t)*s)/c;return l=g(l,0,1),Math.hypot(i-(e+l*o),a-(t+l*s))}var b=document.getElementById(`game`),x=b.getContext(`2d`),S=[],C=null;function ee(){S=[];let e=Math.floor(d.W*d.H/9e3);for(let t=0;t<e;t++){let e=h(0,2);S.push({x:m(0,d.W),y:m(0,d.H),r:([.8,1.3,2][e]??1)*m(.7,1.3),speed:[6,14,26][e]??14,a:([.35,.55,.8][e]??.5)*m(.6,1.2),tw:m(0,p),tws:m(1,3)})}}function w(e){for(let t of S)t.x-=t.speed*e,t.y+=t.speed*.35*e,t.x<-3&&(t.x=d.W+3),t.y>d.H+3&&(t.y=-3)}function te(){x.fillStyle=`#cfe8ff`;for(let e of S)x.globalAlpha=e.a*(.7+.3*Math.sin(d.time*e.tws+e.tw)),x.fillRect(e.x,e.y,e.r,e.r);x.globalAlpha=1}function T(){C=document.createElement(`canvas`),C.width=d.W,C.height=d.H;let e=C.getContext(`2d`);e.fillStyle=`#04060f`,e.fillRect(0,0,d.W,d.H),e.strokeStyle=`rgba(90,140,255,0.055)`,e.lineWidth=1,e.beginPath();for(let t=d.W%56/2;t<d.W;t+=56)e.moveTo(t,0),e.lineTo(t,d.H);for(let t=d.H%56/2;t<d.H;t+=56)e.moveTo(0,t),e.lineTo(d.W,t);e.stroke();let t=e.createRadialGradient(d.W/2,d.H/2,Math.min(d.W,d.H)*.35,d.W/2,d.H/2,Math.max(d.W,d.H)*.72);t.addColorStop(0,`rgba(0,0,0,0)`),t.addColorStop(1,`rgba(0,0,0,0.55)`),e.fillStyle=t,e.fillRect(0,0,d.W,d.H)}function ne(){let e=document.getElementById(`llm-panel`)?.classList.contains(`open`)??!1;d.W=b.width=window.innerWidth-(e?360:0),d.H=b.height=window.innerHeight,ee(),T()}function E(){C&&x.drawImage(C,0,0),te()}window.addEventListener(`resize`,ne),ne();function D(e,t,n,r,i,a,o,s=4){for(let c=0;c<r;c++){let r=m(0,p),c=m(i*.2,i),l=m(o*.4,o);d.particles.push({x:e,y:t,vx:Math.cos(r)*c,vy:Math.sin(r)*c,life:l,maxLife:l,color:n,s:Math.max(.6,m(a*.4,a)),drag:s})}d.particles.length>700&&d.particles.splice(0,d.particles.length-700)}function O(e,t,n){d.particles.push({x:e,y:t,vx:0,vy:0,life:.12,maxLife:.12,color:`#ffffff`,s:n,drag:0})}function k(e,t,n,r,i=16,a=.9){d.floaters.push({x:e,y:t,txt:n,color:r,size:i,life:a,maxLife:a})}var A=null,j=null,M=null;function N(){if(A)A.state===`suspended`&&A.resume();else try{let e=window.AudioContext||window.webkitAudioContext;if(!e)return;A=new e,j=A.createGain(),j.gain.value=.22,j.connect(A.destination)}catch{A=null}}function P(e,t,n,r,i,a=0){if(!A||!j)return;let o=A.currentTime+a,s=A.createOscillator(),c=A.createGain();s.type=e,s.frequency.setValueAtTime(Math.max(1,t),o),s.frequency.exponentialRampToValueAtTime(Math.max(1,n),o+r),c.gain.setValueAtTime(i,o),c.gain.exponentialRampToValueAtTime(1e-4,o+r),s.connect(c),c.connect(j),s.start(o),s.stop(o+r+.05)}function re(e,t,n,r){if(!A||!j)return;if(!M){M=A.createBuffer(1,A.sampleRate*.6|0,A.sampleRate);let e=M.getChannelData(0);for(let t=0;t<e.length;t++)e[t]=Math.random()*2-1}let i=A.currentTime,a=A.createBufferSource();a.buffer=M;let o=A.createBiquadFilter();o.type=`lowpass`,o.frequency.setValueAtTime(t,i),o.frequency.exponentialRampToValueAtTime(Math.max(40,n),i+e);let s=A.createGain();s.gain.setValueAtTime(r,i),s.gain.exponentialRampToValueAtTime(1e-4,i+e),a.connect(o),o.connect(s),s.connect(j),a.start(i),a.stop(i+e+.05)}var F={shoot(){P(`square`,640,160,.09,.16)},enemyShoot(){P(`sawtooth`,260,110,.14,.1)},boom(e){re(e?.5:.3,e?1200:900,80,e?.55:.4),P(`sine`,e?110:150,40,e?.4:.25,.35)},missileLaunch(){re(.35,2e3,250,.22),P(`sawtooth`,500,120,.3,.12)},missileBoom(){re(.55,1500,60,.6),P(`sine`,130,35,.5,.4)},turret(){P(`square`,300,180,.09,.1)},pdef(){P(`sawtooth`,1400,500,.06,.08)},nova(){P(`sine`,190,40,.45,.4),re(.4,700,100,.3)},dash(){re(.28,3200,400,.35),P(`triangle`,950,220,.2,.18),P(`sine`,180,60,.25,.22)},chain(){P(`sawtooth`,1100,200,.1,.1)},upgradeOpen(){P(`sine`,520,520,.1,.2),P(`sine`,660,660,.1,.2,.1),P(`sine`,880,880,.16,.2,.2)},upgradePick(){P(`sine`,660,660,.09,.25),P(`sine`,990,990,.14,.25,.08),re(.25,4e3,900,.12)},hurt(){re(.25,2e3,200,.5),P(`sawtooth`,180,50,.3,.4)},shieldBreak(){P(`triangle`,700,120,.3,.35),re(.2,3e3,400,.25)},power(){P(`sine`,520,520,.09,.25),P(`sine`,780,780,.12,.25,.09)},wave(){P(`square`,440,440,.08,.15),P(`square`,660,660,.08,.15,.09),P(`square`,880,880,.14,.15,.18)},over(){P(`sawtooth`,320,45,.9,.4),re(.7,800,60,.5)}},I=.2,ie=.5,ae=.4,oe=.14,se={a:0,b:1,x:2,y:3,lb:4,rb:5,lt:6,rt:7,back:8,start:9,up:12,down:13,left:14,right:15},ce=Object.keys(se),le={up:[1,-1],down:[1,1],left:[0,-1],right:[0,1]};function L(e){let t={};for(let n of ce)t[n]=e;return t}var ue=!1,de=L(!1),fe=L(!1),pe=L(0),me={x:0,y:0},he={x:0,y:0,active:!1},ge=!1;function _e(){if(typeof navigator.getGamepads!=`function`)return null;for(let e of navigator.getGamepads())if(e&&e.connected)return e;return null}function ve(e,t,n){let r=e.axes[t]??0,i=e.axes[n]??0,a=Math.hypot(r,i);if(a<I)return{x:0,y:0,mag:0};let o=Math.min(1,(a-I)/.8);return{x:r/a,y:i/a,mag:o}}function ye(e){let t=_e();if(ue=t!==null,!t){for(let e of ce)de[e]=!1,fe[e]=!1,pe[e]=0;me.x=0,me.y=0,he.active=!1,ge=!1;return}let n=ve(t,0,1);me.x=n.x*n.mag,me.y=n.y*n.mag;let r=ve(t,2,3);r.mag>0?(he.x=r.x,he.y=r.y,he.active=!0,ge=!0):he.active=!1;for(let n of ce){let r=t.buttons[se[n]]?.pressed??!1,i=le[n];i&&(r||=(t.axes[i[0]]??0)*i[1]>ie),r&&!de[n]?(fe[n]=!0,pe[n]=0):r?(fe[n]=!1,pe[n]+=e,i&&pe[n]>=ae&&(fe[n]=!0,pe[n]-=oe)):(fe[n]=!1,pe[n]=0),de[n]=r}}function be(){return ue}function xe(){return me}function Se(){return he}function Ce(){return ge}function we(){ge=!1}function R(e){return fe[e]}function Te(e){return de[e]}function Ee(){return d.mouse.down||d.keys.Space===!0||he.active}var De={fire:{name:`OVERCLOCK`,glyph:`⚡`,max:3,color:`#ff6b6b`,desc:e=>`All weapons cycle 20% faster per rank (rank ${e}).`},spread:{name:`SPLITTER ARRAY`,glyph:`≡`,max:3,color:`#ffd24d`,desc:e=>`Streams 1 -> 3 -> 4 -> 6: a three-way split, a second center stream, then the half-angles between. Rank ${e}: ${[1,3,4,6][e]??1} streams.`},missiles:{name:`SWARM POD`,glyph:`🚀`,max:3,color:`#ff9d2d`,desc:()=>`Homing missiles with self-reloading racks. +ammo & faster reload per rank.`,apply:()=>{d.player.missiles=Math.max(d.player.missiles,Me())}},laser:{name:`LASER LANCE`,glyph:`▬`,max:3,color:`#ff3b3b`,desc:e=>e===1?`Sustained red cutting beam, 6 ship lengths long. Melts everything in line.`:e===2?`Purple beam: 8 ship lengths, wider, +50% burn ticks.`:`Pink beam: 10 ship lengths, wider still, burns twice as fast.`},pdefense:{name:`POINT DEFENSE`,glyph:`⊙`,max:2,color:`#8ef7ff`,desc:e=>e===1?`Auto-zaps incoming enemy fire near your hull.`:`Intercepts 2 shots at once, longer reach.`},sentry:{name:`SENTRY DRONE`,glyph:`⬡`,max:3,color:`#ffc94d`,desc:e=>`Autonomous drone orbits you and fires heavy amber bolts. Rank ${e}: ${e} drone${e>1?`s`:``}.`},orbs:{name:`PLASMA ORBS`,glyph:`◍`,max:4,color:`#4dffdb`,desc:e=>`Plasma orbs orbit your ship; each charges up, then hunts down a foe for a 3-damage strike. Rank ${e}: ${e} orb${e>1?`s`:``}.`},chain:{name:`TESLA ROUNDS`,glyph:`↯`,max:2,color:`#aaddff`,desc:e=>e===1?`Your hits arc lightning to the nearest foe.`:`Every hit arcs to 2 nearby foes.`},shrapnel:{name:`SHRAPNEL CORE`,glyph:`✳`,max:2,color:`#dbe6f5`,desc:e=>`Slain foes burst into ${e>=2?8:5} ricocheting fragments.`},nova:{name:`NOVA PULSE`,glyph:`◎`,max:2,color:`#9ff7ff`,desc:e=>`Shockwave every ${e>=2?4.5:6}s — damages, knocks back and erases bullets.`},hull:{name:`HULL PLATING`,glyph:`✚`,max:3,color:`#5cff8f`,desc:()=>`+1 max hull, patched immediately.`,apply:()=>{d.player.maxHp=Math.min(6,d.player.maxHp+1),d.player.hp=Math.min(d.player.maxHp,d.player.hp+1)}},regen:{name:`NANOREPAIR`,glyph:`♻`,max:2,color:`#5cff8f`,desc:e=>`Nanobots patch 1 hull every ${e>=2?11:18}s.`},aegis:{name:`AEGIS FIELD`,glyph:`◈`,max:2,color:`#4dc4ff`,desc:e=>`Energy shield reforms ${e>=2?5:8}s after breaking.`,apply:()=>{d.player.shieldTimer=Ne()*.4}},magnet:{name:`TRACTOR BEAM`,glyph:`⊛`,max:2,color:`#ffd24d`,desc:e=>`Pickups fly to you from ${e>=2?`very`:`much`} further away.`},dash:{name:`PHASE DASH`,glyph:`»`,max:2,color:`#19e6ff`,desc:e=>e===1?`Press SHIFT to phase-dash with brief invulnerability.`:`Your dash leaves a scorching wake: everything along its path takes damage.`},secondwind:{name:`PHOENIX CORE`,glyph:`✵`,max:1,color:`#ff9d2d`,desc:()=>`Cheat death once per run — revive in a firestorm.`},overdrive:{name:`KILL DRIVE`,glyph:`▲`,max:1,color:`#ff2d6f`,desc:()=>`At combo x3+, weapons enter a frantic overdrive surge.`}};function Oe(e){return Math.round(1e3*(e+1)*(e+4)/2*1.1**e)}function ke(){return Oe(d.upgradeIdx)}function Ae(){return d.upgradeIdx>0?Oe(d.upgradeIdx-1):0}function je(){return Object.keys(De).reduce((e,t)=>e+Math.max(0,De[t].max-f(t)),0)}function Me(){return 5+5*f(`missiles`)}function Ne(){return f(`aegis`)>=2?5:8}var Pe=`#ff3b3b`,Fe=`#a64dff`,Ie=`#ff5cc8`;function Le(){return([0,6,8,10][f(`laser`)]??6)*30}function Re(){let e=f(`laser`);return e>=3?Ie:e>=2?Fe:Pe}function ze(){let e=Object.keys(De).filter(e=>f(e)<De[e].max);if(!e.length)d.score+=1e3,k(d.W/2,d.H*.4,`FULLY UPGRADED  +1000`,`#ffd24d`,22,1.8);else{for(let t=e.length-1;t>0;t--){let n=h(0,t);[e[t],e[n]]=[e[n],e[t]]}d.choices=e.slice(0,3),d.upgradeSel=be()?0:-1,d.state=`upgrade`,F.upgradeOpen()}}function Be(e){let t=d.choices[e];if(!t)return;let n=(d.owned[t]||0)+1;d.owned[t]=n;let r=De[t];r.apply&&r.apply(n),F.upgradePick(),k(d.player.x,d.player.y-46,r.name+`!`,r.color,18,1.5),D(d.player.x,d.player.y,r.color,24,300,3.5,.6),d.choices=[],d.cardRects=[],d.upgradeSel=-1,d.state=`playing`,d.player.invuln=Math.max(d.player.invuln,1.2),d.pendingUnlocks>0&&je()>0&&(d.pendingUnlocks--,ze())}var Ve={TRIPLE:{c:`#ffd24d`,label:`T`,name:`TRIPLE SHOT`},RAPID:{c:`#ff6b6b`,label:`R`,name:`RAPID FIRE`},SHIELD:{c:`#4dc4ff`,label:`S`,name:`SHIELD`},MISSILE:{c:`#ff9d2d`,label:`M`,name:`MISSILE AMMO`},HEALTH:{c:`#5cff8f`,label:`H`,name:`+1 HULL`}};function He(e,t){if(Math.random()>.13)return;let n=Math.random(),r=n<.24?`TRIPLE`:n<.48?`RAPID`:n<.66?`SHIELD`:n<.88?`MISSILE`:`HEALTH`;r===`HEALTH`&&d.player.hp>=d.player.maxHp&&(r=`MISSILE`),d.powerups.push({x:e,y:t,type:r,life:11,phase:m(0,p),dead:!1})}function Ue(e){let t=d.player;e===`TRIPLE`?t.triple=10:e===`RAPID`?t.rapid=10:e===`SHIELD`?(t.shield=!0,t.shieldTimer=0):e===`MISSILE`?t.missiles=Math.min(Me(),t.missiles+5):e===`HEALTH`&&(t.hp=Math.min(t.maxHp,t.hp+1))}var We=new Map;function Ge(e){return Math.max(0,Math.floor((e-1)/10))}function Ke(e){return{from:e*10+1,to:(e+1)*10}}function qe(e){let t=Ge(e),n=t+1;return e>=Ke(n).from-3?n:t}function Je(e){return We.get(e)??null}function Ye(e){We.set(e.set,e)}function Xe(e){let t=Ge(e)+1;return e<Ke(t).from-3||We.has(t)?null:t}function Ze(){return[...We.values()].sort((e,t)=>e.set-t.set)}function Qe(e){let t=We.get(e);if(!t)return``;let n=Ke(e);return[`THEME for waves ${n.from}-${n.to}: ${t.title}. ${t.description}`,`Look: ${t.look}. Play: ${t.play}.`,`Every design in this set must fit the theme in name, description, silhouette and behavior.`].join(`
`)}function z(e,t,n,r,i,a=`left`,o=0){x.font=`bold `+r+`px Consolas, "Courier New", monospace`,x.textAlign=a,x.textBaseline=`alphabetic`,o&&(x.shadowColor=i,x.shadowBlur=o),x.fillStyle=i,x.fillText(e,t,n),x.shadowBlur=0}function $e(e,t){let n=e.split(` `),r=[],i=``;for(let e of n){let n=i?i+` `+e:e;x.measureText(n).width>t&&i?(r.push(i),i=e):i=n}return i&&r.push(i),r}function et(){let e=Object.keys(De).filter(e=>d.owned[e]);if(!e.length)return;let t=20,n=d.H-58;z(`ARSENAL`,t,n-6,10,`rgba(160,200,255,0.55)`);for(let r of e){let e=De[r],i=d.owned[r]??0;x.font=`bold 14px Consolas, "Courier New", monospace`,x.textAlign=`left`,x.textBaseline=`alphabetic`,x.shadowColor=e.color,x.shadowBlur=6,x.fillStyle=e.color,x.fillText(e.glyph,t,n+8),x.shadowBlur=0;let a=x.measureText(e.glyph).width;if(i>1&&(x.fillStyle=`rgba(234,246,255,0.75)`,x.font=`bold 9px Consolas, "Courier New", monospace`,x.fillText(`x`+i,t+a+1,n+8),a+=x.measureText(`x`+i).width),t+=a+12,t>d.W-120)break}}function tt(){z(`SCORE`,20,32,14,`rgba(160,200,255,0.75)`),z(d.score.toLocaleString(),20,62,28,`#eaf6ff`,`left`,8),z(`BEST `+d.high.toLocaleString(),20,84,13,`rgba(160,200,255,0.55)`),z(`WAVE `+Math.max(1,d.wave),d.W/2,34,18,`rgba(234,246,255,0.9)`,`center`,8);let e=Je(Ge(Math.max(1,d.wave)));if(e&&z(e.title.toUpperCase(),d.W/2,52,11,`rgba(160,200,255,0.7)`,`center`),je()>0){let e=Ae(),t=ke(),n=g((d.score-e)/(t-e),0,1),r=d.W/2-100;x.fillStyle=`rgba(140,240,255,0.15)`,x.fillRect(r,42,200,4);let i=n>.8;x.fillStyle=i?Math.sin(d.time*10)>0?`#ffd24d`:`#19e6ff`:`rgba(140,240,255,0.8)`,x.fillRect(r,42,200*n,4),i?z(`UPGRADE IMMINENT`,d.W/2,60,10,`#ffd24d`,`center`,6):z(`NEXT UPGRADE `+Math.floor(n*100)+`%`,d.W/2,60,10,`rgba(160,200,255,0.6)`,`center`),d.pendingUnlocks>0&&z(`UNLOCKS QUEUED: `+d.pendingUnlocks+` — CHOOSE AT NEXT WAVE`,d.W/2,74,10,`#ffd24d`,`center`,6)}else z(`ALL UPGRADES MAXED`,d.W/2,60,10,`rgba(160,200,255,0.45)`,`center`);if(d.multiplier>1){z(`x`+d.multiplier,d.W-20,44,30,`#ffd24d`,`right`,12);let e=g(d.comboTimer/2.5,0,1);x.fillStyle=`rgba(255,210,77,0.25)`,x.fillRect(d.W-20-90,52,90,4),x.fillStyle=`#ffd24d`,x.fillRect(d.W-20-90*e,52,90*e,4)}let t=d.H-26;z(`HULL`,20,t-16,12,`rgba(160,200,255,0.7)`);for(let e=0;e<d.player.maxHp;e++){let n=20+e*32;e<d.player.hp?(x.fillStyle=`#19e6ff`,x.shadowColor=`#19e6ff`,x.shadowBlur=8,x.fillRect(n,t-8,26,10),x.shadowBlur=0):(x.strokeStyle=`rgba(25,230,255,0.35)`,x.lineWidth=1.5,x.strokeRect(n,t-8,26,10))}let n=[];d.player.triple>0&&n.push([`T`,d.player.triple.toFixed(1)+`s`,Ve.TRIPLE.c]),d.player.rapid>0&&n.push([`R`,d.player.rapid.toFixed(1)+`s`,Ve.RAPID.c]),d.player.shield&&n.push([`S`,`ON`,Ve.SHIELD.c]),d.player.missiles>0&&n.push([`M`,`x`+d.player.missiles,Ve.MISSILE.c]),f(`dash`)&&n.push([`»`,d.dashCd<=0?`RDY`:d.dashCd.toFixed(1),`#19e6ff`]),n.forEach((e,n)=>{z(e[0]+`  `+e[1],d.W-20,t-16-n*22,16,e[2],`right`,8)}),et()}function nt(){let e=d.waveBanner;e&&(x.globalAlpha=g(Math.min((e.maxLife-e.life)*4,e.life*2),0,1),z(e.text,d.W/2,d.H*.32,46,`#eaf6ff`,`center`,22),x.globalAlpha=1)}function rt(){let e=Ce();if(document.body.classList.contains(`pad-aim`)!==e&&document.body.classList.toggle(`pad-aim`,e),!e)return;x.save(),x.strokeStyle=`rgba(140,240,255,0.9)`,x.shadowColor=`#8ef7ff`,x.shadowBlur=8,x.lineWidth=1.5;let t=9+d.reticleKick;x.beginPath(),x.arc(d.mouse.x,d.mouse.y,t,0,p),x.stroke(),x.beginPath();for(let e of[[1,0],[-1,0],[0,1],[0,-1]])x.moveTo(d.mouse.x+e[0]*(t+2),d.mouse.y+e[1]*(t+2)),x.lineTo(d.mouse.x+e[0]*(t+7),d.mouse.y+e[1]*(t+7));x.stroke(),x.restore()}var it=0,at=0,ot=0,st=0,ct=[],lt=[],ut=60,dt=12;function B(e,t,n=!1){ct.push({t:d.time,ok:e,msg:t}),ct.length>ut&&ct.shift(),ot=0;for(let r of pt)r({ok:e,msg:t,quiet:n})}function ft(e,t,n,r,i){lt.push({t:d.time,name:e,description:t,code:n,outcome:r,ok:i}),lt.length>dt&&lt.shift(),st=0;for(let n of ht)n({name:e,description:t})}var pt=new Set;function mt(e){return pt.add(e),()=>void pt.delete(e)}var ht=new Set;function gt(e){return ht.add(e),()=>void ht.delete(e)}var _t=new Set;function vt(e){return _t.add(e),()=>void _t.delete(e)}function yt(e,t,n=0){for(let r of _t)r(e,t,n)}var bt=new Set;function xt(e){return bt.add(e),()=>void bt.delete(e)}function St(e){for(let t of bt)t(e)}function Ct(){d.state===`debug`?d.state=d.debugReturn:(d.state===`playing`||d.state===`paused`)&&(d.debugReturn=d.state,d.state=`debug`)}function wt(){d.state===`debug`&&(d.state=d.debugReturn)}var Tt=0;function Et(){return Object.keys(De).map(e=>({id:e,def:De[e]}))}function Dt(e){let t=Et()[at];if(!t)return;let n=f(t.id);if(e>0&&n<t.def.max){let e=n+1;d.owned[t.id]=e,t.def.apply?.(e),t.id===`secondwind`&&(d.secondWindUsed=!1)}else e<0&&n>0&&(d.owned[t.id]=n-1,t.id===`hull`?(d.player.maxHp=Math.max(1,d.player.maxHp-1),d.player.hp=Math.min(d.player.hp,d.player.maxHp)):t.id===`missiles`&&(d.player.missiles=Math.min(d.player.missiles,Me())))}function Ot(){return Math.max(1,Math.floor((d.H-130)/30))}var kt=`bold 12px Consolas, "Courier New", monospace`;function At(e,t){return x.font=kt,$e(e,t)}function jt(e,t){if(x.font=kt,x.measureText(e).width<=t)return e;let n=e;for(;n.length>1&&x.measureText(n+`…`).width>t;)n=n.slice(0,-1);return n+`…`}var Mt=`rgba(210,230,255,0.85)`;function Nt(){let e=[];ct.length||e.push({txt:`(no llm events yet — press G during a run)`,color:`rgba(160,200,255,0.5)`});for(let t=ct.length-1;t>=0;t--){let n=ct[t],r=n.ok===null?`·`:n.ok?`OK `:`ERR`,i=n.ok===null?Mt:n.ok?`#5cff8f`:`#ff5cf4`;for(let t of At(`[${n.t.toFixed(0).padStart(4,` `)}s] ${r}  ${n.msg}`,d.W-60))e.push({txt:t,color:i})}return e}function Pt(){let e=[];lt.length||e.push({txt:`(nothing written yet — press G during a run)`,color:`rgba(160,200,255,0.5)`});for(let t=lt.length-1;t>=0;t--){let n=lt[t];e.push({txt:`── ${n.name} · ${n.ok?`accepted`:`REJECTED`} · ${n.outcome} · t=${n.t.toFixed(0)}s`,color:n.ok?`#19e6ff`:`#ff5cf4`}),n.description&&e.push({txt:jt(`   "`+n.description+`"`,d.W-60),color:`rgba(255,210,77,0.85)`});for(let t of n.code.split(`
`))e.push({txt:jt(`   `+t,d.W-60),color:Mt});e.push({txt:``,color:Mt})}return e}function Ft(){return it===1?Nt():Pt()}function It(e){let t=Math.max(0,Ft().length-Lt());it===1?ot=g(ot+e,0,t):st=g(st+e,0,t)}function Lt(){return Math.max(1,Math.floor((d.H-130)/16))}function Rt(e){let t=e.code;if(t===`Backquote`||t===`Escape`){wt();return}if(t===`Digit1`){it=0;return}if(t===`Digit2`){it=1;return}if(t===`Digit3`){it=2;return}if(t===`Tab`){it=(it+1)%3;return}let n=t===`ArrowUp`||t===`KeyW`,r=t===`ArrowDown`||t===`KeyS`;if(it===0){let e=Et().length;n?at=g(at-1,0,e-1):r?at=g(at+1,0,e-1):t===`ArrowLeft`||t===`Minus`?Dt(-1):(t===`ArrowRight`||t===`Equal`)&&Dt(1)}else n?It(-1):r?It(1):t===`PageUp`?It(-Lt()):t===`PageDown`&&It(Lt())}function zt(e){let t=e>0?2:-2;if(it===0){let e=Math.max(0,Et().length-Ot());Tt=g(Tt+t,0,e)}else It(t)}function Bt(){x.fillStyle=`rgba(2,4,12,0.82)`,x.fillRect(0,0,d.W,d.H),z(`DEBUG`,20,36,22,`#eaf6ff`,`left`,10);let e=[[`1 UNLOCKS`,it===0],[`2 EVENTS (${ct.length})`,it===1],[`3 LLM CODE (${lt.length})`,it===2]],t=130;for(let[n,r]of e)z(n,t,33,14,r?`#19e6ff`:`rgba(160,200,255,0.45)`,`left`,r?8:0),t+=170;let n=Lt();if(it===0){let e=Et(),t=Ot();Tt=g(Tt,0,Math.max(0,e.length-t)),at<Tt&&(Tt=at),at>=Tt+t&&(Tt=at-t+1);for(let n=Tt;n<e.length&&n<Tt+t;n++){let t=e[n],r=98+(n-Tt)*30,i=f(t.id),a=n===at,o=i>=t.def.max;a&&(x.fillStyle=`rgba(25,230,255,0.08)`,x.fillRect(20,r-20,d.W-40,30)),z(t.def.glyph,40,r,14,t.def.color,`left`,a?6:0),z(t.def.name,76,r,14,a?`#eaf6ff`:t.def.color,`left`),z(o?i+` / `+t.def.max+`  MAXED`:i+` / `+t.def.max,390,r,14,o?`rgba(160,200,255,0.45)`:`#eaf6ff`,`left`),a&&z(`< >`,560,r,14,`rgba(160,200,255,0.7)`,`left`)}}else{let e=Ft(),t=Math.max(0,e.length-n),r=g(it===1?ot:st,0,t);it===1?ot=r:st=r;for(let t=0;t<n&&r+t<e.length;t++){let n=e[r+t];z(n.txt,24,90+t*16,12,n.color)}r>0&&z(`▲ more`,d.W-90,78,10,`rgba(160,200,255,0.6)`),r<t&&z(`▼ more`,d.W-90,d.H-50,10,`rgba(160,200,255,0.6)`)}z(it===0?`↑/↓ SELECT · ←/→ RANK · 1/2/3 OR TAB SECTION · ~ CLOSE`:`↑/↓ SCROLL · PGUP/PGDN JUMP · 1/2/3 OR TAB SECTION · ~ CLOSE`,d.W/2,d.H-22,11,`rgba(160,200,255,0.6)`,`center`)}var Vt=.7,Ht=12,Ut=[];try{localStorage.removeItem(`neonvoid_llm_enemies_v2`)}catch{}function V(){return Ut}function Wt(e){let t=e.def.enemyClass;return t===`boss`?1:t===`large`?2:3}function Gt(e){return e.samples>=Wt(e)}function Kt(e,t){let n=Ut.find(t=>t.def.name===e);n&&(n.fingerprint=t)}function qt(e){let t=Ut.findIndex(t=>t.def.name===e.name);if(t>=0){let e=Ut[t];e.spawnCount+=1,e.lastSpawnAt=d.time,e.success=!0}else Ut.push({def:e,success:!0,ageSeconds:0,reason:``,fireTimeTotal:0,spawnCount:1,lastSpawnAt:d.time,createdAt:d.time,fingerprint:null,aliveTotal:0,evasiveTotal:0,samples:0,benched:!1})}function Jt(e,t){let n=Ut.findIndex(t=>t.def.name===e);if(n<0)return;let r=Ut[n];r.success=t.success,r.ageSeconds=t.ageSeconds,r.reason=t.reason,r.fireTimeTotal+=t.fireTime,r.aliveTotal+=t.ageSeconds,r.evasiveTotal+=t.evasiveTime,r.samples+=1,!r.benched&&r.aliveTotal>=Ht&&r.evasiveTotal/r.aliveTotal>=Vt&&(r.benched=!0,B(!1,`${r.def.name}: benched — ${Math.round(100*r.evasiveTotal/r.aliveTotal)}% of its time was spent on the walls or fleeing; it will not spawn on its own again (still a valid part)`,!0))}var Yt=`
'use strict';
let updateFn = null;
// Brain code runs in this same global, so it could call postMessage and
// hand the page a forged sim result. The real replies go through this
// reference captured before any brain loads, and carry a nonce the page
// sent before any brain loaded and keeps checking.
const post = self.postMessage.bind(self);
let nonce = null;

// The api object handed to update(): every verb records a command; the
// main thread applies them (with cooldowns and budgets) after the tick.
function makeApi(cmds, state) {
  // angle from this body (or a point) to the player; lead > 0 aims ahead
  // using the player's velocity and a bullet speed of lead px/s
  function aimAtPlayer(lead, fromX, fromY) {
    const fx = Number.isFinite(fromX) ? +fromX : state.x;
    const fy = Number.isFinite(fromY) ? +fromY : state.y;
    let tx = state.player.x, ty = state.player.y;
    if (Number.isFinite(lead) && lead > 0) {
      for (let i = 0; i < 2; i++) {
        const t = Math.hypot(tx - fx, ty - fy) / Math.max(60, +lead);
        tx = state.player.x + state.player.vx * t;
        ty = state.player.y + state.player.vy * t;
      }
    }
    return Math.atan2(ty - fy, tx - fx);
  }
  return {
    aimAtPlayer: aimAtPlayer,
    shootAtPlayer: function (offset, speed) {
      cmds.push({ c: 'shoot', angle: aimAtPlayer(0) + (Number.isFinite(offset) ? +offset : 0), speed: speed == null ? undefined : +speed });
    },
    acc: function (ax, ay) {
      if (Number.isFinite(ax) && Number.isFinite(ay)) cmds.push({ c: 'acc', ax: +ax, ay: +ay });
    },
    vel: function (vx, vy) {
      if (Number.isFinite(vx) && Number.isFinite(vy)) cmds.push({ c: 'vel', vx: +vx, vy: +vy });
    },
    shoot: function (angle, speed) {
      if (Number.isFinite(angle)) cmds.push({ c: 'shoot', angle: +angle, speed: speed == null ? undefined : +speed });
    },
    shootFrom: function (idx, angle, speed) {
      if (Number.isFinite(idx) && Number.isFinite(angle)) cmds.push({ c: 'shootFrom', idx: +idx, angle: +angle, speed: speed == null ? undefined : +speed });
    },
    dash: function (angle, power) {
      if (Number.isFinite(angle)) cmds.push({ c: 'dash', angle: +angle, power: Number.isFinite(power) ? +power : 1 });
    },
    blink: function (x, y) {
      if (Number.isFinite(x) && Number.isFinite(y)) cmds.push({ c: 'blink', x: +x, y: +y });
    },
    shield: function (seconds) {
      cmds.push({ c: 'shield', seconds: Number.isFinite(seconds) ? +seconds : 1 });
    },
    spawn: function (name) {
      cmds.push({ c: 'spawn', name: typeof name === 'string' ? name : '' });
    },
    shootHeavy: function (angle, speed) {
      if (Number.isFinite(angle)) cmds.push({ c: 'shootHeavy', angle: +angle, speed: speed == null ? undefined : +speed });
    },
    burst: function (angle, count, speed) {
      if (Number.isFinite(angle)) cmds.push({ c: 'burst', angle: +angle, count: Number.isFinite(count) ? +count : 4, speed: speed == null ? undefined : +speed });
    },
    charge: function (seconds) {
      cmds.push({ c: 'charge', seconds: Number.isFinite(seconds) ? +seconds : 1 });
    },
    setFireRate: function (seconds) {
      if (Number.isFinite(seconds)) cmds.push({ c: 'fireRate', seconds: +seconds });
    }
  };
}

let fstRunner = null;

function loadFst(fstUrl, spec) {
  if (!fstRunner) {
    self.__enemyBrain = undefined;
    importScripts(fstUrl);
    const b = self.__enemyBrain;
    if (!b || typeof b.runFst !== 'function') throw new Error('fst runtime did not export runFst');
    fstRunner = b.runFst;
  }
  return fstRunner(spec);
}

function loadBundled(url) {
  // bundled roster brains arrive as a build-time IIFE blob that assigns
  // __enemyBrain on the worker global (esbuild globalName); cleared first
  // so a bundle that fails to assign cannot inherit the previous sim's brain
  self.__enemyBrain = undefined;
  importScripts(url);
  const b = self.__enemyBrain;
  const fn = b && typeof b.update === 'function' ? b.update : null;
  if (!fn) throw new Error('bundled brain did not export an update function');
  return fn;
}

self.onmessage = function (e) {
  const msg = e.data;
  try {
    if (msg.type === 'nonce') {
      if (nonce === null) nonce = msg.nonce;
      return;
    }
    if (msg.type === 'init-fst') {
      updateFn = loadFst(msg.fstUrl, msg.spec);
      self.postMessage({ type: 'ready' });
      return;
    }
    if (msg.type === 'init-bundled') {
      updateFn = loadBundled(msg.url);
      self.postMessage({ type: 'ready' });
      return;
    }
    if (msg.type === 'tick') {
      if (!updateFn) return;
      const cmds = [];
      updateFn(msg.state, makeApi(cmds, msg.state));
      self.postMessage({ type: 'ok', cmds: cmds });
      return;
    }
    if (msg.type === 'sim-fst' || msg.type === 'sim-bundled') {
      const fn = msg.type === 'sim-fst' ? loadFst(msg.fstUrl, msg.spec) : loadBundled(msg.url);
      const res = runSimulation(fn, msg.speed || 120, msg.steps || 30, msg.parts || []);
      res.type = 'simResult';
      res.nonce = nonce;
      post(res);
      return;
    }
  } catch (err) {
    post({ type: 'fatal', nonce: nonce, error: String((err && err.stack) || err) });
  }
};

// Dry run: the brain chases a scripted target for ~6 s in a synthetic arena
// with bullets flying past and two allies nearby, so dodge/escort logic is
// exercised too. Returns a movement fingerprint (see fingerprint fields).
function runSimulation(simFn, speed, steps, parts) {
  const arena = { w: 1280, h: 800 };
  // the body starts near the left edge, like a real spawn: a design that
  // heads for the middle first (center, lurk) must actually travel
  let sx = arena.w * 0.08, sy = arena.h * 0.55;
  let svx = 0, svy = 0, dvx = 0, dvy = 0;
  const startX = sx, startY = sy;
  let pathLen = 0, shots = 0, t = 0;
  const abilities = { dash: 0, blink: 0, shield: 0, spawn: 0 };
  const dt = 1 / 15;
  let distSum = 0, turnSum = 0, lastHeading = null, spread = 0, aimSum = 0, aimN = 0;
  const used = { shoot: false, shootFrom: {}, dash: false, blink: false, shield: false, spawn: false };
  let canDash = true, canBlink = true, canShield = true, canSpawn = true;
  // api.charge in the dry run: progress runs to 1, and any fire or ability spends it
  let chargeStart = -1, chargeSecs = 1, charged = false;
  function chargeNow() {
    if (chargeStart < 0) return 0;
    if (charged) return 1;
    return Math.min(1, (t - chargeStart) / chargeSecs);
  }
  function spendCharge() { chargeStart = -1; charged = false; }
  for (let i = 0; i < steps; i++) {
    t += dt;
    // the target wanders at ~80 px/s — slower than any enemy, so range-
    // holding, orbiting and strafing styles actually show up in the path
    let tx = arena.w * 0.5 + Math.cos(t * 0.35) * 220;
    let ty = arena.h * 0.5 + Math.sin(t * 0.6) * 150;
    const pvx = -Math.sin(t * 0.35) * 77, pvy = Math.cos(t * 0.6) * 90;
    // in the middle third the target swings out to the body's spawn point,
    // so an ambusher that waits for dist<N gets its moment
    if (i >= steps / 3 && i < (2 * steps) / 3) {
      const k = Math.sin(((i - steps / 3) / (steps / 3)) * Math.PI);
      tx += (startX + 140 - tx) * k;
      ty += (startY - ty) * k;
    }
    // three bullets streaming from the target toward the brain
    const threats = [];
    for (let k = 0; k < 3; k++) {
      const f = ((t * 2 + k / 3) % 1);
      threats.push({
        x: tx + (sx - tx) * f, y: ty + (sy - ty) * f,
        vx: (sx - tx) * 2, vy: (sy - ty) * 2
      });
    }
    const allies = [
      { x: sx + 60, y: sy - 40, vx: svx, vy: svy, name: 'CHASER', r: 13 },
      { x: sx - 70, y: sy + 30, vx: svx, vy: svy, name: 'SHOOTER', r: 15 }
    ];
    const state = {
      x: sx, y: sy, vx: svx, vy: svy, hp: 3, maxHp: 3,
      age: t, time: t, wave: 5, canShoot: i % 2 === 0,
      player: { x: tx, y: ty, vx: pvx, vy: pvy, hp: 4, maxHp: 5, alive: true },
      // the player's facing runs through three phases so watch-dependent
      // brains (freeze when watched, attack from behind) get both cases:
      // first third looking straight at the brain, second third looking
      // away from it, last third along its own heading
      playerAngle: i < steps / 3
        ? Math.atan2(sy - ty, sx - tx)
        : i < (2 * steps) / 3
          ? Math.atan2(ty - sy, tx - sx)
          : Math.atan2(pvy, pvx),
      arena: arena,
      threats: threats,
      name: 'SELF',
      allies: allies,
      nearby: allies.length,
      kin: 0,
      // a synthetic hit now and then (from tick 20 on, every ~25 ticks) so
      // hit-driven logic runs — never on the first tick
      hitsTaken: i >= 20 && (i - 20) % 25 === 0 ? 1 : 0,
      canDash: canDash, canBlink: canBlink, canShield: canShield, canSpawn: canSpawn,
      charge: chargeNow(),
      parts: parts,
      stats: { dps: 6, kills: 10 }, avgSpawnHp: 2, upgradeCount: 3
    };
    const cmds = [];
    const api = makeApi(cmds, state);
    simFn(state, api);
    for (let c = 0; c < cmds.length; c++) {
      const cmd = cmds[c];
      if (cmd.c === 'acc') {
        svx += Math.max(-1, Math.min(1, cmd.ax)) * 900 * dt;
        svy += Math.max(-1, Math.min(1, cmd.ay)) * 900 * dt;
      } else if (cmd.c === 'vel') {
        const m = Math.min(1, speed / (Math.hypot(cmd.vx, cmd.vy) || 1));
        svx = cmd.vx * m;
        svy = cmd.vy * m;
      } else if (cmd.c === 'shoot' || cmd.c === 'shootFrom' || cmd.c === 'shootHeavy' || cmd.c === 'burst') {
        if (cmd.c === 'shootFrom') {
          const pv = parts[cmd.idx];
          used.shootFrom[pv ? pv.ref : ''] = true;
        } else used.shoot = true;
        if (state.canShoot) {
          shots += cmd.c === 'burst' ? Math.max(1, Math.min(8, Math.round(cmd.count))) : 1;
          // how well the shot points at the target (1 = dead on, -1 = away)
          aimSum += Math.cos(cmd.angle - Math.atan2(ty - sy, tx - sx));
          aimN++;
          spendCharge();
        }
      } else if (cmd.c === 'charge') {
        if (chargeStart < 0) { chargeStart = t; chargeSecs = Math.max(0.4, Math.min(3, cmd.seconds)); }
      } else if (cmd.c === 'dash') {
        used.dash = true;
        if (canDash) {
          spendCharge();
          canDash = false;
          abilities.dash++;
          const pw = Math.max(0.2, Math.min(1, cmd.power));
          dvx += Math.cos(cmd.angle) * 520 * pw;
          dvy += Math.sin(cmd.angle) * 520 * pw;
        }
      } else if (cmd.c === 'blink') {
        used.blink = true;
        if (canBlink) {
          spendCharge();
          canBlink = false;
          abilities.blink++;
          const bx = Math.max(16, Math.min(arena.w - 16, cmd.x));
          const by = Math.max(16, Math.min(arena.h - 16, cmd.y));
          pathLen += Math.hypot(bx - sx, by - sy);
          sx = bx; sy = by;
        }
      } else if (cmd.c === 'shield') {
        used.shield = true;
        if (canShield) { canShield = false; abilities.shield++; spendCharge(); }
      } else if (cmd.c === 'spawn') {
        used.spawn = true;
        if (canSpawn) { canSpawn = false; abilities.spawn++; spendCharge(); }
      }
    }
    if (chargeStart >= 0 && !charged && t - chargeStart >= chargeSecs) charged = true;
    // cooldowns come back once so a design can show it uses them twice
    if (i === 20) { canDash = true; canBlink = true; canShield = true; canSpawn = true; }
    const damp = Math.exp(-0.6 * dt);
    svx *= damp; svy *= damp;
    const sp = Math.hypot(svx, svy);
    if (sp > speed) { svx *= speed / sp; svy *= speed / sp; }
    const dd = Math.exp(-3.5 * dt);
    dvx *= dd; dvy *= dd;
    const ox = sx, oy = sy;
    sx += (svx + dvx) * dt; sy += (svy + dvy) * dt;
    if ((sx < 16 && svx < 0) || (sx > arena.w - 16 && svx > 0)) svx *= -0.6;
    if ((sy < 16 && svy < 0) || (sy > arena.h - 16 && svy > 0)) svy *= -0.6;
    sx = Math.max(16, Math.min(arena.w - 16, sx));
    sy = Math.max(16, Math.min(arena.h - 16, sy));
    const step = Math.hypot(sx - ox, sy - oy);
    pathLen += step;
    spread = Math.max(spread, Math.hypot(sx - startX, sy - startY));
    distSum += Math.hypot(tx - sx, ty - sy);
    if (step > 0.5) {
      const heading = Math.atan2(sy - oy, sx - ox);
      if (lastHeading !== null) {
        const dh = Math.abs(heading - lastHeading) % (Math.PI * 2);
        turnSum += dh > Math.PI ? Math.PI * 2 - dh : dh;
      }
      lastHeading = heading;
    }
  }
  return {
    type: 'simResult',
    moved: Math.hypot(sx - startX, sy - startY),
    pathLen: pathLen,
    spread: spread,
    shots: shots,
    aimAlign: aimN ? aimSum / aimN : 0,
    // program brains expose which states they sat in (see /lib/fst.js)
    stateTrace: simFn.trace ? { time: simFn.trace.time, path: simFn.trace.path, moves: simFn.moves || {} } : null,
    used: { shoot: used.shoot, shootFrom: Object.keys(used.shootFrom), dash: used.dash, blink: used.blink, shield: used.shield, spawn: used.spawn },
    abilities: abilities,
    // fingerprint: how the design moves, independent of where it started
    fingerprint: {
      straightness: pathLen > 0 ? Math.hypot(sx - startX, sy - startY) / pathLen : 0,
      meanDist: distSum / steps,
      turning: turnSum / steps,
      shots: shots,
      abilities: abilities.dash + abilities.blink + abilities.shield + abilities.spawn
    }
  };
}
`,Xt=`"use strict";
var __enemyBrain = (() => {
  var __defProp = Object.defineProperty;
  var __getOwnPropDesc = Object.getOwnPropertyDescriptor;
  var __getOwnPropNames = Object.getOwnPropertyNames;
  var __hasOwnProp = Object.prototype.hasOwnProperty;
  var __export = (target, all) => {
    for (var name in all)
      __defProp(target, name, { get: all[name], enumerable: true });
  };
  var __copyProps = (to, from, except, desc) => {
    if (from && typeof from === "object" || typeof from === "function") {
      for (let key of __getOwnPropNames(from))
        if (!__hasOwnProp.call(to, key) && key !== except)
          __defProp(to, key, { get: () => from[key], enumerable: !(desc = __getOwnPropDesc(from, key)) || desc.enumerable });
    }
    return to;
  };
  var __toCommonJS = (mod) => __copyProps(__defProp({}, "__esModule", { value: true }), mod);

  // src/ai/lib/fst.js
  var fst_exports = {};
  __export(fst_exports, {
    FST_ACTIONS: () => FST_ACTIONS,
    FST_FIRES: () => FST_FIRES,
    FST_MOVES: () => FST_MOVES,
    FST_WHEN: () => FST_WHEN,
    runFst: () => runFst
  });

  // src/ai/lib/steer.js
  function dist(s) {
    return Math.hypot(s.player.x - s.x, s.player.y - s.y);
  }
  function seek(s, tx, ty) {
    const dx = tx - s.x, dy = ty - s.y;
    const d = Math.hypot(dx, dy) || 1;
    return { x: dx / d, y: dy / d };
  }
  function flee(s, tx, ty) {
    const v = seek(s, tx, ty);
    return { x: -v.x, y: -v.y };
  }
  function toPlayer(s) {
    return seek(s, s.player.x, s.player.y);
  }
  function orbit(s, radius, dir = 1, gain = 1.5) {
    const v = toPlayer(s);
    const d = dist(s);
    const radial = (d - radius) / Math.max(40, radius) * gain;
    return { x: v.x * radial - v.y * dir, y: v.y * radial + v.x * dir };
  }
  function holdBand(s, min, max) {
    const d = dist(s);
    const v = toPlayer(s);
    const k = d > max ? 1 : d < min ? -1 : 0;
    return { x: v.x * k, y: v.y * k };
  }
  function strafe(s, dir = 1) {
    const v = toPlayer(s);
    return { x: -v.y * dir, y: v.x * dir };
  }
  function dodge(s, radius = 90, weight = 1.5) {
    let x = 0, y = 0;
    for (let i = 0; i < s.threats.length; i++) {
      const t = s.threats[i];
      const ox = s.x - t.x, oy = s.y - t.y;
      const d = Math.hypot(ox, oy) || 1;
      if (d < radius) {
        const w = (1 - d / radius) * weight;
        x += ox / d * w;
        y += oy / d * w;
      }
    }
    return { x, y };
  }
  function wander(s, seed = 0, rate = 0.7) {
    const a = seed + Math.sin(s.time * rate + seed) * 2.5 + s.time * 0.3;
    return { x: Math.cos(a), y: Math.sin(a) };
  }
  function stayInArena(s, margin = 60) {
    let x = 0, y = 0;
    if (s.x < margin) x += 1 - s.x / margin;
    if (s.x > s.arena.w - margin) x -= 1 - (s.arena.w - s.x) / margin;
    if (s.y < margin) y += 1 - s.y / margin;
    if (s.y > s.arena.h - margin) y -= 1 - (s.arena.h - s.y) / margin;
    return { x, y };
  }
  function toCenter(s) {
    return seek(s, s.arena.w / 2, s.arena.h / 2);
  }
  function nearCenter(s) {
    return Math.hypot(s.x - s.arena.w / 2, s.y - s.arena.h / 2) < 0.28 * Math.min(s.arena.w, s.arena.h);
  }
  function intercept(s, speed) {
    const d = dist(s);
    const t = Math.min(1.5, d / Math.max(40, speed));
    return seek(s, s.player.x + s.player.vx * t, s.player.y + s.player.vy * t);
  }
  function flock(s, spacing = 48, allies = s.allies) {
    let sx = 0, sy = 0, ax = 0, ay = 0, cx = 0, cy = 0, n = 0;
    for (let i = 0; i < allies.length; i++) {
      const a = allies[i];
      const ox = s.x - a.x, oy = s.y - a.y;
      const d = Math.hypot(ox, oy) || 1;
      n++;
      if (d < spacing) {
        const w = 1 - d / spacing;
        sx += ox / d * w;
        sy += oy / d * w;
      }
      const sp = Math.hypot(a.vx, a.vy);
      if (sp > 1) {
        ax += a.vx / sp;
        ay += a.vy / sp;
      }
      cx += a.x;
      cy += a.y;
    }
    if (!n) return { x: 0, y: 0 };
    const wall = stayInArena(s, 90);
    const x = sx * 1.6 + ax / n * 1 + seek(s, cx / n, cy / n).x * 0.8 + wall.x * 1.5;
    const y = sy * 1.6 + ay / n * 1 + seek(s, cx / n, cy / n).y * 0.8 + wall.y * 1.5;
    const m = Math.hypot(x, y);
    return m > 1 ? { x: x / m, y: y / m } : { x, y };
  }
  function kin(s) {
    return s.allies.filter((a) => a.name === s.name);
  }
  function escort(s, side = 1, gap = 46) {
    const a = s.allies[0];
    if (!a) return { x: 0, y: 0 };
    const sp = Math.hypot(a.vx, a.vy);
    const hx = sp > 1 ? a.vx / sp : 1, hy = sp > 1 ? a.vy / sp : 0;
    return seek(s, a.x - hy * gap * side, a.y + hx * gap * side);
  }
  function blend(...pairs) {
    let x = 0, y = 0;
    for (let i = 0; i < pairs.length; i++) {
      const p = pairs[i];
      if (!p) continue;
      const v = Array.isArray(p) ? p[0] : p;
      const w = Array.isArray(p) && p[1] !== void 0 ? p[1] : 1;
      if (!v || typeof v.x !== "number" || typeof v.y !== "number") continue;
      x += v.x * w;
      y += v.y * w;
    }
    const m = Math.hypot(x, y);
    return m > 1e-6 ? { x: x / m, y: y / m } : { x: 0, y: 0 };
  }
  function drive(api, v, power = 1) {
    api.acc(v.x * power, v.y * power);
  }

  // src/ai/lib/patterns.js
  var TAU = Math.PI * 2;
  function cone(base, count, spread = 0.7) {
    const out = [];
    for (let i = 0; i < count; i++) {
      const t = count === 1 ? 0 : i / (count - 1) - 0.5;
      out.push(base + t * spread);
    }
    return out;
  }
  function ring(count, base = 0) {
    const out = [];
    for (let i = 0; i < count; i++) out.push(base + i * TAU / count);
    return out;
  }

  // src/ai/lib/aim.js
  function spiral(s, rate = 4, offset = 0) {
    return s.time * rate + offset;
  }
  function fireFrom(api, i, angles, speed) {
    for (let k = 0; k < angles.length; k++) api.shootFrom(i, angles[k], speed);
  }
  function turrets(s) {
    const out = [];
    for (let i = 0; i < s.parts.length; i++) {
      const p = s.parts[i];
      if (p.sides === 4 && p.fires !== false) out.push(p.i);
    }
    return out;
  }

  // src/ai/lib/fst.js
  var TAU2 = Math.PI * 2;
  function parseWhen(when) {
    const w = String(when).trim();
    let m;
    if (w.includes("||") || w.includes("&&")) {
      const any = w.includes("||");
      const tests = w.split(any ? /\\s*\\|\\|\\s*/ : /\\s*&&\\s*/).map((p) => parseWhen(p));
      if (tests.some((t) => !t)) return null;
      return any ? (s, ctx) => tests.some((t) => t(s, ctx)) : (s, ctx) => tests.every((t) => t(s, ctx));
    }
    if (m = /^(?:!|not\\s+)\\s*(.+)$/i.exec(w)) {
      const inner = parseWhen(m[1].trim());
      return inner ? (s, ctx) => !inner(s, ctx) : null;
    }
    if (m = /^(dist|hp|playerHp|allies|kin|wave)\\s*(<=|>=|<|>|==|=)\\s*(\\d+(?:\\.\\d+)?)$/i.exec(w)) {
      const key = m[1].toLowerCase();
      const op = m[2];
      const n = +m[3];
      const read = SENSES[key];
      const cmp = op === "<" ? (v) => v < n : op === ">" ? (v) => v > n : op === "<=" ? (v) => v <= n : op === ">=" ? (v) => v >= n : (v) => v === n;
      return (s) => cmp(read(s, n));
    }
    if (m = /^after\\s*:\\s*(\\d+(?:\\.\\d+)?)$/.exec(w)) {
      const t = +m[1];
      return (s, ctx) => s.time - ctx.enteredAt >= t;
    }
    if (m = /^chance\\s*:\\s*(\\d+(?:\\.\\d+)?)$/.exec(w)) {
      const p = +m[1];
      return () => Math.random() < p;
    }
    switch (w) {
      case "watched":
        return (s) => watched(s);
      case "unwatched":
        return (s) => !watched(s);
      case "hit":
        return (s) => s.hitsTaken > 0;
      case "threatened":
        return (s) => threatened(s);
      case "charged":
        return (s) => s.charge >= 1;
      case "nearCenter":
        return (s) => nearCenter(s);
      case "farFromCenter":
        return (s) => !nearCenter(s);
      case "canDash":
        return (s) => s.canDash;
      case "canBlink":
        return (s) => s.canBlink;
      case "canShield":
        return (s) => s.canShield;
      case "canSpawn":
        return (s) => s.canSpawn;
      case "always":
        return () => true;
      default:
        return null;
    }
  }
  function nearby(s) {
    return typeof s.nearby === "number" ? s.nearby : s.allies.length;
  }
  var SENSES = {
    dist: (s) => dist(s),
    hp: (s, n) => n > 1 ? s.hp : s.hp / s.maxHp,
    playerhp: (s, n) => n > 1 ? s.player.hp : s.player.hp / s.player.maxHp,
    allies: (s) => nearby(s),
    kin: (s) => s.kin || 0,
    wave: (s) => s.wave
  };
  function threatened(s) {
    for (let i = 0; i < s.threats.length; i++) {
      const t = s.threats[i];
      if (Math.hypot(t.x - s.x, t.y - s.y) < 120) return true;
    }
    return false;
  }
  function watched(s) {
    const toMe = Math.atan2(s.y - s.player.y, s.x - s.player.x);
    let d = (s.playerAngle - toMe) % TAU2;
    if (d > Math.PI) d -= TAU2;
    if (d < -Math.PI) d += TAU2;
    return Math.abs(d) < 0.6;
  }
  function moveVector(s, mv, ctx) {
    const dir = mv.dir === -1 ? -1 : 1;
    let v;
    switch (mv.kind) {
      case "seek":
        v = toPlayer(s);
        break;
      case "flee":
        v = flee(s, s.player.x, s.player.y);
        break;
      case "intercept":
        v = intercept(s, mv.speed || 150);
        break;
      case "orbit":
        v = orbit(s, mv.radius || 220, dir);
        break;
      case "band":
        v = blend([holdBand(s, mv.min || 240, mv.max || 320), 1], [strafe(s, dir), 0.8]);
        break;
      case "strafe":
        v = strafe(s, dir);
        break;
      case "wander":
        v = wander(s, ctx.seed);
        break;
      case "center":
        v = nearCenter(s) ? { x: 0, y: 0 } : toCenter(s);
        break;
      case "escort":
        v = s.allies.length ? escort(s, dir) : toPlayer(s);
        break;
      case "boids": {
        const f = flock(s, mv.spacing || 48, mv.kin ? kin(s) : s.allies);
        v = f.x || f.y ? f : wander(s, ctx.seed);
        break;
      }
      case "bounce": {
        if (s.x < 30 && Math.cos(ctx.heading) < 0) ctx.heading = Math.PI - ctx.heading;
        if (s.x > s.arena.w - 30 && Math.cos(ctx.heading) > 0) ctx.heading = Math.PI - ctx.heading;
        if (s.y < 30 && Math.sin(ctx.heading) < 0) ctx.heading = -ctx.heading;
        if (s.y > s.arena.h - 30 && Math.sin(ctx.heading) > 0) ctx.heading = -ctx.heading;
        v = { x: Math.cos(ctx.heading), y: Math.sin(ctx.heading) };
        break;
      }
      case "hold":
      default:
        v = { x: 0, y: 0 };
    }
    if (mv.weave) {
      const w = Math.sin(s.time * 3 + ctx.seed) * Math.min(1, mv.weave);
      v = { x: v.x - v.y * w, y: v.y + v.x * w };
    }
    if (mv.dodge) v = blend([v, 1], [dodge(s, 90, 1.5), 1.2]);
    return v;
  }
  function fireVolley(s, api, fr) {
    if (!fr || fr.kind === "none" || !s.canShoot || !s.player.alive) return;
    if (fr.range && dist(s) > fr.range) return;
    const at = api.aimAtPlayer(fr.kind === "lead" ? fr.lead || 300 : 0);
    switch (fr.kind) {
      case "aimed":
      case "lead":
        api.shoot(at);
        break;
      case "ring":
        for (const a of ring(fr.count || 6)) api.shoot(a);
        break;
      case "fan":
        for (const a of cone(at, fr.count || 3, fr.spread || 0.5)) api.shoot(a);
        break;
      case "spiral":
        api.shoot(spiral(s, fr.rate || 4));
        break;
      case "backshot":
        api.shoot(at + Math.PI);
        break;
      case "burst":
        api.burst(at, fr.count || 4);
        break;
      case "heavy":
        api.shootHeavy(at);
        break;
      case "turrets": {
        const guns = turrets(s).filter((i) => i !== 0);
        for (const i of guns) {
          const p = s.parts[i];
          fireFrom(api, i, [api.aimAtPlayer(0, s.x + p.dx, s.y + p.dy)]);
        }
        break;
      }
      default:
        break;
    }
  }
  function runEnter(s, api, actions) {
    for (const a of actions || []) {
      switch (a.action) {
        case "dash": {
          const at = api.aimAtPlayer();
          const angle = a.toward === "away" ? at + Math.PI : a.toward === "center" ? Math.atan2(s.arena.h / 2 - s.y, s.arena.w / 2 - s.x) : at;
          api.dash(angle, a.power || 1);
          break;
        }
        case "blink": {
          let x, y;
          if (a.to === "center") {
            x = s.arena.w / 2;
            y = s.arena.h / 2;
          } else if (a.to === "away") {
            const at = api.aimAtPlayer() + Math.PI;
            x = s.x + Math.cos(at) * 320;
            y = s.y + Math.sin(at) * 320;
          } else {
            const ang = Math.random() * TAU2;
            x = s.player.x + Math.cos(ang) * (a.distance || 160);
            y = s.player.y + Math.sin(ang) * (a.distance || 160);
          }
          api.blink(x, y);
          break;
        }
        case "shield":
          api.shield(a.seconds || 1);
          break;
        case "charge":
          api.charge(a.seconds || 1);
          break;
        case "spawn":
          api.spawn(a.name || "");
          break;
        case "fireRate":
          api.setFireRate(a.seconds || 1);
          break;
        default:
          break;
      }
    }
  }
  function runFst(spec) {
    const states = /* @__PURE__ */ new Map();
    for (const st of spec.states || []) states.set(st.name, st);
    const compiled = /* @__PURE__ */ new Map();
    for (const st of states.values()) {
      compiled.set(st.name, (st.next || []).map((t) => ({ test: parseWhen(t.when) || (() => false), goto: t.goto, when: String(t.when).trim() })));
    }
    const ctx = { current: spec.start, enteredAt: null, seed: Math.random() * TAU2, heading: Math.random() * TAU2, fresh: true };
    const trace = { time: {}, path: [], last: null };
    const update = function update2(s, api) {
      let st = states.get(ctx.current) || states.values().next().value;
      if (!st) return;
      if (trace.last !== null) trace.time[ctx.current] = (trace.time[ctx.current] || 0) + (s.time - trace.last);
      trace.last = s.time;
      if (!trace.path.length || trace.path[trace.path.length - 1] !== ctx.current) trace.path.push(ctx.current);
      if (ctx.fresh) {
        ctx.fresh = false;
        ctx.enteredAt = s.time;
        if (st.fire && st.fire.every) api.setFireRate(st.fire.every);
        runEnter(s, api, st.enter);
      }
      const locked = s.charge > 0 && charges(st);
      for (const t of compiled.get(st.name) || []) {
        if (locked && t.when !== "charged") continue;
        if (t.test(s, ctx) && states.has(t.goto)) {
          ctx.current = t.goto;
          ctx.enteredAt = s.time;
          st = states.get(t.goto);
          if (st.fire && st.fire.every) api.setFireRate(st.fire.every);
          runEnter(s, api, st.enter);
          break;
        }
      }
      const mvs = movesOf(st);
      let v;
      let power = 0;
      if (mvs.length === 1) {
        v = moveVector(s, mvs[0], ctx);
        power = mvs[0].power || 1;
      } else {
        v = blend(...mvs.map((m) => [moveVector(s, m, ctx), 1]));
        for (const m of mvs) power += (m.power || 1) / mvs.length;
      }
      drive(api, v, power);
      fireVolley(s, api, st.fire);
    };
    update.trace = trace;
    update.moves = Object.fromEntries([...states.values()].map((st) => [st.name, movesOf(st).map((m) => m.kind).join("+")]));
    return update;
  }
  function charges(st) {
    return (st.enter || []).some((a) => a.action === "charge");
  }
  function movesOf(st) {
    if (Array.isArray(st.moves) && st.moves.length) return st.moves;
    return [st.move || { kind: "hold" }];
  }
  var FST_MOVES = ["seek", "flee", "intercept", "orbit", "band", "strafe", "wander", "center", "hold", "bounce", "escort", "boids"];
  var FST_FIRES = ["none", "aimed", "lead", "ring", "fan", "spiral", "backshot", "turrets", "burst", "heavy"];
  var FST_ACTIONS = ["dash", "blink", "shield", "spawn", "fireRate", "charge"];
  var FST_WHEN = ["dist<N", "dist>N", "hp<F", "hp>F", "playerHp<F", "playerHp>F", "allies<N", "allies>N", "kin<N", "kin>N", "wave<N", "wave>N", "after:S", "chance:P", "watched", "unwatched", "hit", "threatened", "charged", "nearCenter", "farFromCenter", "canDash", "canBlink", "canShield", "canSpawn", "always"];
  return __toCommonJS(fst_exports);
})();
`;function Zt(e){d.stats.waveDamage+=e}function Qt(){d.stats.waveKills+=1}function $t(){let e=Math.max(1,d.time-d.stats.waveStart);return d.stats.waveDamage/e}function en(){d.stats.waveDamage=0,d.stats.waveKills=0,d.stats.waveStart=d.time}function tn(){d.stats.lastRoundDps=$t(),d.stats.lastRoundKills=d.stats.waveKills}function nn(){d.stats.waveDamage=0,d.stats.waveKills=0,d.stats.waveStart=d.time,d.stats.lastRoundDps=0,d.stats.lastRoundKills=0}var rn=200,an=[];function on(e){an.push(e),an.length>rn&&an.shift()}function sn(){return an.length?an.reduce((e,t)=>e+t,0)/an.length:0}var cn=50,ln=[];function un(e){ln.push(e),ln.length>cn&&ln.shift()}function dn(){return ln.length?ln.reduce((e,t)=>e+t,0)/ln.length:0}var fn=[{name:`CHASER`,builtinType:`chaser`,enemyClass:`small`,description:`Relentless hunter. Wobbles as it closes in and detonates on contact.`,sides:3,color:`#e8e8ee`,radius:13,maxHp:1,speed:120,points:100,attackCooldown:0,bulletSpeed:200,irregularity:0,aspect:1.6,aspectSymmetry:1,facing:`heading`,brief:{movement:`chase`,attack:`none`,gimmick:`none`},code:`// Copyright 2026 The Google AI Edge Authors. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// ==============================================================================

// CHASER — Relentless hunter. Wobbles as it closes in and detonates on contact.
// hp 1, sides 3, radius 13, speed 120, pts 100
// TECHNIQUE: the raw api. Per-instance randomness lives in module-level
// state (each spawned copy gets its own phase), and the wobble is a
// perpendicular sine added to the pursuit vector. Its silhouette is a
// one-armed teardrop (aspect 1.6, aspectSymmetry 1) flown nose-first
// (facing "heading"), so the dart points where it is going.
const phase = Math.random() * 6.28;
export function update(s, api) {
  const dx = s.player.x - s.x, dy = s.player.y - s.y;
  const d = Math.hypot(dx, dy) || 1;
  const nx = dx / d, ny = dy / d;
  const wob = Math.sin(s.time * 3 + phase) * 0.5;
  api.acc(nx - ny * wob, ny + nx * wob);
}
`,bundle:`"use strict";
var __enemyBrain = (() => {
  var __defProp = Object.defineProperty;
  var __getOwnPropDesc = Object.getOwnPropertyDescriptor;
  var __getOwnPropNames = Object.getOwnPropertyNames;
  var __hasOwnProp = Object.prototype.hasOwnProperty;
  var __export = (target, all) => {
    for (var name in all)
      __defProp(target, name, { get: all[name], enumerable: true });
  };
  var __copyProps = (to, from, except, desc) => {
    if (from && typeof from === "object" || typeof from === "function") {
      for (let key of __getOwnPropNames(from))
        if (!__hasOwnProp.call(to, key) && key !== except)
          __defProp(to, key, { get: () => from[key], enumerable: !(desc = __getOwnPropDesc(from, key)) || desc.enumerable });
    }
    return to;
  };
  var __toCommonJS = (mod) => __copyProps(__defProp({}, "__esModule", { value: true }), mod);

  // src/ai/enemies/chaser.js
  var chaser_exports = {};
  __export(chaser_exports, {
    update: () => update
  });
  var phase = Math.random() * 6.28;
  function update(s, api) {
    const dx = s.player.x - s.x, dy = s.player.y - s.y;
    const d = Math.hypot(dx, dy) || 1;
    const nx = dx / d, ny = dy / d;
    const wob = Math.sin(s.time * 3 + phase) * 0.5;
    api.acc(nx - ny * wob, ny + nx * wob);
  }
  return __toCommonJS(chaser_exports);
})();
`},{name:`SPLITTER`,builtinType:`splitter`,enemyClass:`medium`,description:`Slow pentagon tank carrying a MINI on every edge. Shatters into all five.`,sides:5,color:`#6f6f7c`,radius:16,maxHp:3,speed:75,points:250,attackCooldown:0,bulletSpeed:200,irregularity:0,parts:[{ref:`MINI`,mount:`all`}],brief:{movement:`chase`,attack:`none`,gimmick:`enrage`},code:`// Copyright 2026 The Google AI Edge Authors. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// ==============================================================================

// SPLITTER — Slow pentagon tank carrying a MINI on every edge. Shatters into all five.
// hp 3, sides 5, radius 16, speed 75, pts 250
// TECHNIQUE: hp-threshold behavior change + a composite body as the split.
// Above half health it drifts in with a lazy sway; once hurt it drops the
// sway and beelines. Its five shards are real parts (parts: [{ref: "MINI",
// mount: "all"}]) — they are drawn on its edges and break off alive when
// it dies. Nothing to code: a body that should split carries its pieces.
import { toPlayer, intercept, blend, drive } from '/lib/steer.js';
const phase = Math.random() * 6.28;
export function update(s, api) {
  const hurt = s.hp <= s.maxHp * 0.5;
  if (hurt) {
    drive(api, intercept(s, 75));
    return;
  }
  const v = toPlayer(s);
  const wob = Math.sin(s.time * 2 + phase) * 0.3;
  drive(api, blend([{ x: v.x - v.y * wob, y: v.y + v.x * wob }, 1]));
}
`,bundle:`"use strict";
var __enemyBrain = (() => {
  var __defProp = Object.defineProperty;
  var __getOwnPropDesc = Object.getOwnPropertyDescriptor;
  var __getOwnPropNames = Object.getOwnPropertyNames;
  var __hasOwnProp = Object.prototype.hasOwnProperty;
  var __export = (target, all) => {
    for (var name in all)
      __defProp(target, name, { get: all[name], enumerable: true });
  };
  var __copyProps = (to, from, except, desc) => {
    if (from && typeof from === "object" || typeof from === "function") {
      for (let key of __getOwnPropNames(from))
        if (!__hasOwnProp.call(to, key) && key !== except)
          __defProp(to, key, { get: () => from[key], enumerable: !(desc = __getOwnPropDesc(from, key)) || desc.enumerable });
    }
    return to;
  };
  var __toCommonJS = (mod) => __copyProps(__defProp({}, "__esModule", { value: true }), mod);

  // src/ai/enemies/splitter.js
  var splitter_exports = {};
  __export(splitter_exports, {
    update: () => update
  });

  // src/ai/lib/steer.js
  function dist(s) {
    return Math.hypot(s.player.x - s.x, s.player.y - s.y);
  }
  function seek(s, tx, ty) {
    const dx = tx - s.x, dy = ty - s.y;
    const d = Math.hypot(dx, dy) || 1;
    return { x: dx / d, y: dy / d };
  }
  function toPlayer(s) {
    return seek(s, s.player.x, s.player.y);
  }
  function intercept(s, speed) {
    const d = dist(s);
    const t = Math.min(1.5, d / Math.max(40, speed));
    return seek(s, s.player.x + s.player.vx * t, s.player.y + s.player.vy * t);
  }
  function blend(...pairs) {
    let x = 0, y = 0;
    for (let i = 0; i < pairs.length; i++) {
      const p = pairs[i];
      if (!p) continue;
      const v = Array.isArray(p) ? p[0] : p;
      const w = Array.isArray(p) && p[1] !== void 0 ? p[1] : 1;
      if (!v || typeof v.x !== "number" || typeof v.y !== "number") continue;
      x += v.x * w;
      y += v.y * w;
    }
    const m = Math.hypot(x, y);
    return m > 1e-6 ? { x: x / m, y: y / m } : { x: 0, y: 0 };
  }
  function drive(api, v, power = 1) {
    api.acc(v.x * power, v.y * power);
  }

  // src/ai/enemies/splitter.js
  var phase = Math.random() * 6.28;
  function update(s, api) {
    const hurt = s.hp <= s.maxHp * 0.5;
    if (hurt) {
      drive(api, intercept(s, 75));
      return;
    }
    const v = toPlayer(s);
    const wob = Math.sin(s.time * 2 + phase) * 0.3;
    drive(api, blend([{ x: v.x - v.y * wob, y: v.y + v.x * wob }, 1]));
  }
  return __toCommonJS(splitter_exports);
})();
`},{name:`MINI`,builtinType:`mini`,enemyClass:`tiny`,description:`A fast, fragile shard — the piece a SPLITTER is built from.`,sides:3,color:`#c7c7d1`,radius:8,maxHp:1,speed:175,points:50,attackCooldown:0,bulletSpeed:200,irregularity:0,brief:{movement:`swarm`,attack:`none`,gimmick:`none`},code:`// Copyright 2026 The Google AI Edge Authors. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// ==============================================================================

// MINI — A fast, fragile shard — the piece a SPLITTER is built from.
// hp 1, sides 3, radius 8, speed 175, pts 50
// TECHNIQUE: flocking with the steering library. Pursuit is blended with
// separation from allies (s.allies) so a burst of minis fans out into a
// swarm instead of stacking into one dot.
import { toPlayer, separate, blend, drive } from '/lib/steer.js';
const phase = Math.random() * 6.28;
export function update(s, api) {
  const chase = toPlayer(s);
  const wob = Math.sin(s.time * 5 + phase) * 0.35;
  const weave = { x: chase.x - chase.y * wob, y: chase.y + chase.x * wob };
  drive(api, blend([weave, 1], [separate(s, 36), 1.4]));
}
`,bundle:`"use strict";
var __enemyBrain = (() => {
  var __defProp = Object.defineProperty;
  var __getOwnPropDesc = Object.getOwnPropertyDescriptor;
  var __getOwnPropNames = Object.getOwnPropertyNames;
  var __hasOwnProp = Object.prototype.hasOwnProperty;
  var __export = (target, all) => {
    for (var name in all)
      __defProp(target, name, { get: all[name], enumerable: true });
  };
  var __copyProps = (to, from, except, desc) => {
    if (from && typeof from === "object" || typeof from === "function") {
      for (let key of __getOwnPropNames(from))
        if (!__hasOwnProp.call(to, key) && key !== except)
          __defProp(to, key, { get: () => from[key], enumerable: !(desc = __getOwnPropDesc(from, key)) || desc.enumerable });
    }
    return to;
  };
  var __toCommonJS = (mod) => __copyProps(__defProp({}, "__esModule", { value: true }), mod);

  // src/ai/enemies/mini.js
  var mini_exports = {};
  __export(mini_exports, {
    update: () => update
  });

  // src/ai/lib/steer.js
  function seek(s, tx, ty) {
    const dx = tx - s.x, dy = ty - s.y;
    const d = Math.hypot(dx, dy) || 1;
    return { x: dx / d, y: dy / d };
  }
  function toPlayer(s) {
    return seek(s, s.player.x, s.player.y);
  }
  function separate(s, spacing = 40) {
    let x = 0, y = 0;
    for (let i = 0; i < s.allies.length; i++) {
      const a = s.allies[i];
      const ox = s.x - a.x, oy = s.y - a.y;
      const d = Math.hypot(ox, oy) || 1;
      if (d < spacing) {
        x += ox / d * (1 - d / spacing);
        y += oy / d * (1 - d / spacing);
      }
    }
    return { x, y };
  }
  function blend(...pairs) {
    let x = 0, y = 0;
    for (let i = 0; i < pairs.length; i++) {
      const p = pairs[i];
      if (!p) continue;
      const v = Array.isArray(p) ? p[0] : p;
      const w = Array.isArray(p) && p[1] !== void 0 ? p[1] : 1;
      if (!v || typeof v.x !== "number" || typeof v.y !== "number") continue;
      x += v.x * w;
      y += v.y * w;
    }
    const m = Math.hypot(x, y);
    return m > 1e-6 ? { x: x / m, y: y / m } : { x: 0, y: 0 };
  }
  function drive(api, v, power = 1) {
    api.acc(v.x * power, v.y * power);
  }

  // src/ai/enemies/mini.js
  var phase = Math.random() * 6.28;
  function update(s, api) {
    const chase = toPlayer(s);
    const wob = Math.sin(s.time * 5 + phase) * 0.35;
    const weave = { x: chase.x - chase.y * wob, y: chase.y + chase.x * wob };
    drive(api, blend([weave, 1], [separate(s, 36), 1.4]));
  }
  return __toCommonJS(mini_exports);
})();
`},{name:`SWARM`,builtinType:`swarm`,enemyClass:`tiny`,description:`A shard that gathers with its own kind in the middle, then the whole pack attacks as one wave.`,sides:3,color:`#d6d6de`,radius:7,maxHp:1,speed:160,points:40,attackCooldown:0,bulletSpeed:200,irregularity:0,aspect:1.5,aspectSymmetry:1,facing:`heading`,brief:{movement:`swarm`,attack:`none`,gimmick:`none`},code:`// Copyright 2026 The Google AI Edge Authors. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// ==============================================================================

// SWARM — A shard that gathers with its own kind, then attacks as one wave.
// hp 1, sides 3, radius 7, speed 160, pts 40
// TECHNIQUE: boids with kin. flock(s, spacing, kin(s)) keeps the pack
// spaced, aligned and together; s.kin (how many of its own design are
// within 400 px) decides the mode. Alone or in a small group it drifts to
// the middle to find the others; once the pack is big enough every member
// sees the same count and they all turn on the player together. A pack
// that never fills out attacks anyway after 5 s, so a few leftovers cannot
// idle in the middle and stall the wave.
import { flock, kin, toCenter, toPlayer, wander, blend, drive } from '/lib/steer.js';
const seed = Math.random() * 6.28;
let attacking = false;
export function update(s, api) {
  if (!attacking && (s.kin > 4 || s.age > 5)) attacking = true;
  const pack = kin(s);
  const together = flock(s, 40, pack);
  const goal = attacking ? toPlayer(s) : pack.length ? toCenter(s) : wander(s, seed);
  drive(api, blend([together, 1], [goal, attacking ? 1 : 0.5]), attacking ? 1 : 0.6);
}
`,bundle:`"use strict";
var __enemyBrain = (() => {
  var __defProp = Object.defineProperty;
  var __getOwnPropDesc = Object.getOwnPropertyDescriptor;
  var __getOwnPropNames = Object.getOwnPropertyNames;
  var __hasOwnProp = Object.prototype.hasOwnProperty;
  var __export = (target, all) => {
    for (var name in all)
      __defProp(target, name, { get: all[name], enumerable: true });
  };
  var __copyProps = (to, from, except, desc) => {
    if (from && typeof from === "object" || typeof from === "function") {
      for (let key of __getOwnPropNames(from))
        if (!__hasOwnProp.call(to, key) && key !== except)
          __defProp(to, key, { get: () => from[key], enumerable: !(desc = __getOwnPropDesc(from, key)) || desc.enumerable });
    }
    return to;
  };
  var __toCommonJS = (mod) => __copyProps(__defProp({}, "__esModule", { value: true }), mod);

  // src/ai/enemies/swarm.js
  var swarm_exports = {};
  __export(swarm_exports, {
    update: () => update
  });

  // src/ai/lib/steer.js
  function seek(s, tx, ty) {
    const dx = tx - s.x, dy = ty - s.y;
    const d = Math.hypot(dx, dy) || 1;
    return { x: dx / d, y: dy / d };
  }
  function toPlayer(s) {
    return seek(s, s.player.x, s.player.y);
  }
  function wander(s, seed2 = 0, rate = 0.7) {
    const a = seed2 + Math.sin(s.time * rate + seed2) * 2.5 + s.time * 0.3;
    return { x: Math.cos(a), y: Math.sin(a) };
  }
  function stayInArena(s, margin = 60) {
    let x = 0, y = 0;
    if (s.x < margin) x += 1 - s.x / margin;
    if (s.x > s.arena.w - margin) x -= 1 - (s.arena.w - s.x) / margin;
    if (s.y < margin) y += 1 - s.y / margin;
    if (s.y > s.arena.h - margin) y -= 1 - (s.arena.h - s.y) / margin;
    return { x, y };
  }
  function toCenter(s) {
    return seek(s, s.arena.w / 2, s.arena.h / 2);
  }
  function flock(s, spacing = 48, allies = s.allies) {
    let sx = 0, sy = 0, ax = 0, ay = 0, cx = 0, cy = 0, n = 0;
    for (let i = 0; i < allies.length; i++) {
      const a = allies[i];
      const ox = s.x - a.x, oy = s.y - a.y;
      const d = Math.hypot(ox, oy) || 1;
      n++;
      if (d < spacing) {
        const w = 1 - d / spacing;
        sx += ox / d * w;
        sy += oy / d * w;
      }
      const sp = Math.hypot(a.vx, a.vy);
      if (sp > 1) {
        ax += a.vx / sp;
        ay += a.vy / sp;
      }
      cx += a.x;
      cy += a.y;
    }
    if (!n) return { x: 0, y: 0 };
    const wall = stayInArena(s, 90);
    const x = sx * 1.6 + ax / n * 1 + seek(s, cx / n, cy / n).x * 0.8 + wall.x * 1.5;
    const y = sy * 1.6 + ay / n * 1 + seek(s, cx / n, cy / n).y * 0.8 + wall.y * 1.5;
    const m = Math.hypot(x, y);
    return m > 1 ? { x: x / m, y: y / m } : { x, y };
  }
  function kin(s) {
    return s.allies.filter((a) => a.name === s.name);
  }
  function blend(...pairs) {
    let x = 0, y = 0;
    for (let i = 0; i < pairs.length; i++) {
      const p = pairs[i];
      if (!p) continue;
      const v = Array.isArray(p) ? p[0] : p;
      const w = Array.isArray(p) && p[1] !== void 0 ? p[1] : 1;
      if (!v || typeof v.x !== "number" || typeof v.y !== "number") continue;
      x += v.x * w;
      y += v.y * w;
    }
    const m = Math.hypot(x, y);
    return m > 1e-6 ? { x: x / m, y: y / m } : { x: 0, y: 0 };
  }
  function drive(api, v, power = 1) {
    api.acc(v.x * power, v.y * power);
  }

  // src/ai/enemies/swarm.js
  var seed = Math.random() * 6.28;
  var attacking = false;
  function update(s, api) {
    if (!attacking && (s.kin > 4 || s.age > 5)) attacking = true;
    const pack = kin(s);
    const together = flock(s, 40, pack);
    const goal = attacking ? toPlayer(s) : pack.length ? toCenter(s) : wander(s, seed);
    drive(api, blend([together, 1], [goal, attacking ? 1 : 0.5]), attacking ? 1 : 0.6);
  }
  return __toCommonJS(swarm_exports);
})();
`},{name:`SHOOTER`,builtinType:`shooter`,enemyClass:`medium`,features:[`fire`],description:`Keeps its distance and snipes magenta bolts.`,sides:4,color:`#a3a3b0`,radius:15,maxHp:2,speed:105,points:200,attackCooldown:1.8,bulletSpeed:300,irregularity:0,aspect:1.5,aspectSymmetry:2,facing:`player`,brief:{movement:`strafe-band`,attack:`aimed`,gimmick:`none`},code:`// Copyright 2026 The Google AI Edge Authors. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// ==============================================================================

// SHOOTER — Keeps its distance and snipes magenta bolts.
// hp 2, sides 4, radius 15, speed 105, pts 200
// TECHNIQUE: band-holding + engine-side aim. holdBand keeps it 250-340px
// out, strafe slides it along the band (flipping direction now and then),
// and api.aimAtPlayer() returns the angle to the player — no atan2 to get
// backwards. It aims at where the player IS, not where they will be: an
// early enemy the player can dodge by moving. (Pass your bulletSpeed as
// the lead argument for predictive aim on a later, meaner design.) It
// faces the player (facing "player") and is drawn as a stubby barrel
// (aspect 1.5, two arms), nose toward the target.
import { holdBand, strafe, blend, drive, dist } from '/lib/steer.js';
let dir = Math.random() < 0.5 ? 1 : -1;
let lastFlip = 0;
export function update(s, api) {
  if (s.time - lastFlip > 2 && Math.random() < 0.02) {
    dir *= -1;
    lastFlip = s.time;
  }
  drive(api, blend([holdBand(s, 250, 340), 1], [strafe(s, dir), 0.8]));
  if (s.canShoot && s.player.alive && dist(s) < 560) {
    const bs = Math.min(430, 290 + s.wave * 8);
    api.shoot(api.aimAtPlayer(), bs);
  }
}
`,bundle:`"use strict";
var __enemyBrain = (() => {
  var __defProp = Object.defineProperty;
  var __getOwnPropDesc = Object.getOwnPropertyDescriptor;
  var __getOwnPropNames = Object.getOwnPropertyNames;
  var __hasOwnProp = Object.prototype.hasOwnProperty;
  var __export = (target, all) => {
    for (var name in all)
      __defProp(target, name, { get: all[name], enumerable: true });
  };
  var __copyProps = (to, from, except, desc) => {
    if (from && typeof from === "object" || typeof from === "function") {
      for (let key of __getOwnPropNames(from))
        if (!__hasOwnProp.call(to, key) && key !== except)
          __defProp(to, key, { get: () => from[key], enumerable: !(desc = __getOwnPropDesc(from, key)) || desc.enumerable });
    }
    return to;
  };
  var __toCommonJS = (mod) => __copyProps(__defProp({}, "__esModule", { value: true }), mod);

  // src/ai/enemies/shooter.js
  var shooter_exports = {};
  __export(shooter_exports, {
    update: () => update
  });

  // src/ai/lib/steer.js
  function dist(s) {
    return Math.hypot(s.player.x - s.x, s.player.y - s.y);
  }
  function seek(s, tx, ty) {
    const dx = tx - s.x, dy = ty - s.y;
    const d = Math.hypot(dx, dy) || 1;
    return { x: dx / d, y: dy / d };
  }
  function toPlayer(s) {
    return seek(s, s.player.x, s.player.y);
  }
  function holdBand(s, min, max) {
    const d = dist(s);
    const v = toPlayer(s);
    const k = d > max ? 1 : d < min ? -1 : 0;
    return { x: v.x * k, y: v.y * k };
  }
  function strafe(s, dir2 = 1) {
    const v = toPlayer(s);
    return { x: -v.y * dir2, y: v.x * dir2 };
  }
  function blend(...pairs) {
    let x = 0, y = 0;
    for (let i = 0; i < pairs.length; i++) {
      const p = pairs[i];
      if (!p) continue;
      const v = Array.isArray(p) ? p[0] : p;
      const w = Array.isArray(p) && p[1] !== void 0 ? p[1] : 1;
      if (!v || typeof v.x !== "number" || typeof v.y !== "number") continue;
      x += v.x * w;
      y += v.y * w;
    }
    const m = Math.hypot(x, y);
    return m > 1e-6 ? { x: x / m, y: y / m } : { x: 0, y: 0 };
  }
  function drive(api, v, power = 1) {
    api.acc(v.x * power, v.y * power);
  }

  // src/ai/enemies/shooter.js
  var dir = Math.random() < 0.5 ? 1 : -1;
  var lastFlip = 0;
  function update(s, api) {
    if (s.time - lastFlip > 2 && Math.random() < 0.02) {
      dir *= -1;
      lastFlip = s.time;
    }
    drive(api, blend([holdBand(s, 250, 340), 1], [strafe(s, dir), 0.8]));
    if (s.canShoot && s.player.alive && dist(s) < 560) {
      const bs = Math.min(430, 290 + s.wave * 8);
      api.shoot(api.aimAtPlayer(), bs);
    }
  }
  return __toCommonJS(shooter_exports);
})();
`},{name:`WEAVER`,builtinType:`weaver`,enemyClass:`medium`,features:[`fire`],description:`A regular diamond flown point-first; weaves toward you while sidestepping fire.`,sides:4,color:`#8b8b98`,radius:13,maxHp:3,speed:170,points:250,attackCooldown:1.5,bulletSpeed:280,irregularity:0,brief:{movement:`chase`,attack:`aimed`,gimmick:`dodge`},facing:`heading`,code:`// Copyright 2026 The Google AI Edge Authors. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// ==============================================================================

// WEAVER — A regular diamond flown point-first; weaves toward you while sidestepping fire.
// hp 3, sides 4, radius 13, speed 170, pts 250
// TECHNIQUE: threat dodging. dodge() reads s.threats (nearest player
// bullets) and pushes away from each; blended over a sine weave it makes
// a target that slips between shots instead of eating them.
import { toPlayer, dodge, blend, drive, dist } from '/lib/steer.js';
import { atPlayer } from '/lib/aim.js';
export function update(s, api) {
  const v = toPlayer(s);
  const sway = Math.sin(s.time * 4) * 0.8;
  const weave = { x: v.x - v.y * sway, y: v.y + v.x * sway };
  drive(api, blend([weave, 1], [dodge(s, 90, 1.5), 1]));
  if (s.canShoot && dist(s) < 380) api.shoot(atPlayer(s));
}
`,bundle:`"use strict";
var __enemyBrain = (() => {
  var __defProp = Object.defineProperty;
  var __getOwnPropDesc = Object.getOwnPropertyDescriptor;
  var __getOwnPropNames = Object.getOwnPropertyNames;
  var __hasOwnProp = Object.prototype.hasOwnProperty;
  var __export = (target, all) => {
    for (var name in all)
      __defProp(target, name, { get: all[name], enumerable: true });
  };
  var __copyProps = (to, from, except, desc) => {
    if (from && typeof from === "object" || typeof from === "function") {
      for (let key of __getOwnPropNames(from))
        if (!__hasOwnProp.call(to, key) && key !== except)
          __defProp(to, key, { get: () => from[key], enumerable: !(desc = __getOwnPropDesc(from, key)) || desc.enumerable });
    }
    return to;
  };
  var __toCommonJS = (mod) => __copyProps(__defProp({}, "__esModule", { value: true }), mod);

  // src/ai/enemies/weaver.js
  var weaver_exports = {};
  __export(weaver_exports, {
    update: () => update
  });

  // src/ai/lib/steer.js
  function dist(s) {
    return Math.hypot(s.player.x - s.x, s.player.y - s.y);
  }
  function seek(s, tx, ty) {
    const dx = tx - s.x, dy = ty - s.y;
    const d = Math.hypot(dx, dy) || 1;
    return { x: dx / d, y: dy / d };
  }
  function toPlayer(s) {
    return seek(s, s.player.x, s.player.y);
  }
  function dodge(s, radius = 90, weight = 1.5) {
    let x = 0, y = 0;
    for (let i = 0; i < s.threats.length; i++) {
      const t = s.threats[i];
      const ox = s.x - t.x, oy = s.y - t.y;
      const d = Math.hypot(ox, oy) || 1;
      if (d < radius) {
        const w = (1 - d / radius) * weight;
        x += ox / d * w;
        y += oy / d * w;
      }
    }
    return { x, y };
  }
  function blend(...pairs) {
    let x = 0, y = 0;
    for (let i = 0; i < pairs.length; i++) {
      const p = pairs[i];
      if (!p) continue;
      const v = Array.isArray(p) ? p[0] : p;
      const w = Array.isArray(p) && p[1] !== void 0 ? p[1] : 1;
      if (!v || typeof v.x !== "number" || typeof v.y !== "number") continue;
      x += v.x * w;
      y += v.y * w;
    }
    const m = Math.hypot(x, y);
    return m > 1e-6 ? { x: x / m, y: y / m } : { x: 0, y: 0 };
  }
  function drive(api, v, power = 1) {
    api.acc(v.x * power, v.y * power);
  }

  // src/ai/lib/aim.js
  function atPlayer(s, fromX = s.x, fromY = s.y) {
    return Math.atan2(s.player.y - fromY, s.player.x - fromX);
  }

  // src/ai/enemies/weaver.js
  function update(s, api) {
    const v = toPlayer(s);
    const sway = Math.sin(s.time * 4) * 0.8;
    const weave = { x: v.x - v.y * sway, y: v.y + v.x * sway };
    drive(api, blend([weave, 1], [dodge(s, 90, 1.5), 1]));
    if (s.canShoot && dist(s) < 380) api.shoot(atPlayer(s));
  }
  return __toCommonJS(weaver_exports);
})();
`},{name:`PHASER`,enemyClass:`medium`,features:[`fire`,`blink`],description:`A restless diamond that blinks to your flank and fires a tight burst.`,sides:4,color:`#b5b5c2`,radius:12,maxHp:2,speed:130,points:220,attackCooldown:1.4,bulletSpeed:300,irregularity:0,aspect:1.4,aspectSymmetry:2,facing:`player`,brief:{movement:`blink`,attack:`burst`,gimmick:`none`},code:`// Copyright 2026 The Google AI Edge Authors. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// ==============================================================================

// PHASER — A restless diamond that blinks to your flank and fires a tight burst.
// hp 2, sides 4, radius 12, speed 130, pts 220
// TECHNIQUE: blink + burst + fire-rate control, as a sequence. It hangs
// back for a moment, api.blink()s to a point beside the player (the engine
// plays the wind-up and the jump), fires three quick volleys at a fast
// fire rate, then slows its fire rate back down and drifts away. Facing
// "player" keeps its nose on the target between jumps.
import { run, loop, doFor, blinkBesidePlayer, burst, wait, once } from '/lib/behave.js';
import { holdBand, strafe, flee, blend, drive } from '/lib/steer.js';
const brain = run(
  loop(
    doFor(1.6, (s, api) => drive(api, blend([holdBand(s, 300, 380), 1], [strafe(s, 1), 0.5]))),
    blinkBesidePlayer(150),
    once((s, api) => api.setFireRate(0.25)),
    burst(3, 0.35, 3),
    once((s, api) => api.setFireRate(1.4)),
    doFor(1.0, (s, api) => drive(api, flee(s, s.player.x, s.player.y), 0.8)),
    wait(0.4),
  ),
);
export function update(s, api) {
  brain.update(s, api);
}
`,bundle:`"use strict";
var __enemyBrain = (() => {
  var __defProp = Object.defineProperty;
  var __getOwnPropDesc = Object.getOwnPropertyDescriptor;
  var __getOwnPropNames = Object.getOwnPropertyNames;
  var __hasOwnProp = Object.prototype.hasOwnProperty;
  var __export = (target, all) => {
    for (var name in all)
      __defProp(target, name, { get: all[name], enumerable: true });
  };
  var __copyProps = (to, from, except, desc) => {
    if (from && typeof from === "object" || typeof from === "function") {
      for (let key of __getOwnPropNames(from))
        if (!__hasOwnProp.call(to, key) && key !== except)
          __defProp(to, key, { get: () => from[key], enumerable: !(desc = __getOwnPropDesc(from, key)) || desc.enumerable });
    }
    return to;
  };
  var __toCommonJS = (mod) => __copyProps(__defProp({}, "__esModule", { value: true }), mod);

  // src/ai/enemies/phaser.js
  var phaser_exports = {};
  __export(phaser_exports, {
    update: () => update
  });

  // src/ai/lib/behave.js
  function run(step) {
    let started = false;
    return {
      update(s, api) {
        const ctx = { time: s.time };
        if (!started) {
          started = true;
          if (step.start) step.start(s, api, ctx);
        }
        if (step.update(s, api, ctx)) {
          started = false;
        }
      }
    };
  }
  function sequence(...steps) {
    let i = 0;
    let entered = false;
    return {
      start() {
        i = 0;
        entered = false;
      },
      update(s, api, ctx) {
        while (i < steps.length) {
          const step = steps[i];
          if (!entered) {
            entered = true;
            if (step.start) step.start(s, api, ctx);
          }
          if (!step.update(s, api, ctx)) return false;
          entered = false;
          i++;
        }
        i = 0;
        return true;
      }
    };
  }
  function loop(...steps) {
    const seq = sequence(...steps);
    return {
      start(s, api, ctx) {
        seq.start(s, api, ctx);
      },
      update(s, api, ctx) {
        if (seq.update(s, api, ctx)) seq.start(s, api, ctx);
        return false;
      }
    };
  }
  function wait(seconds) {
    let endAt = null;
    return {
      start(s) {
        endAt = s.time + seconds;
      },
      update(s) {
        if (endAt === null) endAt = s.time + seconds;
        return s.time >= endAt;
      }
    };
  }
  function doFor(seconds, fn) {
    const w = wait(seconds);
    return {
      start(s) {
        w.start(s);
      },
      update(s, api, ctx) {
        fn(s, api, ctx);
        return w.update(s);
      }
    };
  }
  function once(fn) {
    return {
      update(s, api, ctx) {
        fn(s, api, ctx);
        return true;
      }
    };
  }
  function burst(count, spread = 0, shotsPerVolley = 1) {
    let fired = 0;
    return {
      start() {
        fired = 0;
      },
      update(s, api) {
        if (!s.canShoot) return false;
        const base = api.aimAtPlayer();
        for (let k = 0; k < shotsPerVolley; k++) {
          const t = shotsPerVolley === 1 ? 0 : k / (shotsPerVolley - 1) - 0.5;
          api.shoot(base + t * spread);
        }
        fired++;
        return fired >= count;
      }
    };
  }
  function blinkBesidePlayer(distance = 160) {
    return {
      update(s, api) {
        if (!s.canBlink) return false;
        const a = Math.random() * Math.PI * 2;
        api.blink(s.player.x + Math.cos(a) * distance, s.player.y + Math.sin(a) * distance);
        return true;
      }
    };
  }

  // src/ai/lib/steer.js
  function dist(s) {
    return Math.hypot(s.player.x - s.x, s.player.y - s.y);
  }
  function seek(s, tx, ty) {
    const dx = tx - s.x, dy = ty - s.y;
    const d = Math.hypot(dx, dy) || 1;
    return { x: dx / d, y: dy / d };
  }
  function flee(s, tx, ty) {
    const v = seek(s, tx, ty);
    return { x: -v.x, y: -v.y };
  }
  function toPlayer(s) {
    return seek(s, s.player.x, s.player.y);
  }
  function holdBand(s, min, max) {
    const d = dist(s);
    const v = toPlayer(s);
    const k = d > max ? 1 : d < min ? -1 : 0;
    return { x: v.x * k, y: v.y * k };
  }
  function strafe(s, dir = 1) {
    const v = toPlayer(s);
    return { x: -v.y * dir, y: v.x * dir };
  }
  function blend(...pairs) {
    let x = 0, y = 0;
    for (let i = 0; i < pairs.length; i++) {
      const p = pairs[i];
      if (!p) continue;
      const v = Array.isArray(p) ? p[0] : p;
      const w = Array.isArray(p) && p[1] !== void 0 ? p[1] : 1;
      if (!v || typeof v.x !== "number" || typeof v.y !== "number") continue;
      x += v.x * w;
      y += v.y * w;
    }
    const m = Math.hypot(x, y);
    return m > 1e-6 ? { x: x / m, y: y / m } : { x: 0, y: 0 };
  }
  function drive(api, v, power = 1) {
    api.acc(v.x * power, v.y * power);
  }

  // src/ai/enemies/phaser.js
  var brain = run(
    loop(
      doFor(1.6, (s, api) => drive(api, blend([holdBand(s, 300, 380), 1], [strafe(s, 1), 0.5]))),
      blinkBesidePlayer(150),
      once((s, api) => api.setFireRate(0.25)),
      burst(3, 0.35, 3),
      once((s, api) => api.setFireRate(1.4)),
      doFor(1, (s, api) => drive(api, flee(s, s.player.x, s.player.y), 0.8)),
      wait(0.4)
    )
  );
  function update(s, api) {
    brain.update(s, api);
  }
  return __toCommonJS(phaser_exports);
})();
`},{name:`WYRM`,enemyClass:`large`,description:`A serpent: a wedge head towing a chain of MINIs and CHASERs in sweeping curves. Cut a segment and the tail scatters alive.`,sides:3,color:`#9a9aa6`,radius:18,maxHp:8,speed:130,points:400,attackCooldown:0,bulletSpeed:200,irregularity:0,aspect:1.6,aspectSymmetry:1,facing:`heading`,snake:{pattern:[`MINI`,`MINI`,`CHASER`],length:18},brief:{movement:`spiral`,attack:`none`,gimmick:`none`},code:`// Copyright 2026 The Google AI Edge Authors. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// ==============================================================================

// WYRM — The head of a snake: sweeps toward the player in wide S-curves so the
// body it tows (snake: MINI, MINI, CHASER x 18) whips across the arena.
// hp 8, sides 3, radius 18, speed 130, pts 400
// TECHNIQUE: a snake head never stops or reverses sharply — the segments
// follow the path it draws, so a smooth sway makes the whole body a
// moving wall. Wall avoidance keeps the curve from pinning the tail.
import { toPlayer, stayInArena, blend, drive } from '/lib/steer.js';
const seed = Math.random() * 6.28;
export function update(s, api) {
  const v = toPlayer(s);
  const w = Math.sin(s.time * 1.6 + seed) * 0.9;
  const sway = { x: v.x - v.y * w, y: v.y + v.x * w };
  drive(api, blend([sway, 1], [stayInArena(s, 90), 1.5]), 0.8);
}
`,bundle:`"use strict";
var __enemyBrain = (() => {
  var __defProp = Object.defineProperty;
  var __getOwnPropDesc = Object.getOwnPropertyDescriptor;
  var __getOwnPropNames = Object.getOwnPropertyNames;
  var __hasOwnProp = Object.prototype.hasOwnProperty;
  var __export = (target, all) => {
    for (var name in all)
      __defProp(target, name, { get: all[name], enumerable: true });
  };
  var __copyProps = (to, from, except, desc) => {
    if (from && typeof from === "object" || typeof from === "function") {
      for (let key of __getOwnPropNames(from))
        if (!__hasOwnProp.call(to, key) && key !== except)
          __defProp(to, key, { get: () => from[key], enumerable: !(desc = __getOwnPropDesc(from, key)) || desc.enumerable });
    }
    return to;
  };
  var __toCommonJS = (mod) => __copyProps(__defProp({}, "__esModule", { value: true }), mod);

  // src/ai/enemies/wyrm.js
  var wyrm_exports = {};
  __export(wyrm_exports, {
    update: () => update
  });

  // src/ai/lib/steer.js
  function seek(s, tx, ty) {
    const dx = tx - s.x, dy = ty - s.y;
    const d = Math.hypot(dx, dy) || 1;
    return { x: dx / d, y: dy / d };
  }
  function toPlayer(s) {
    return seek(s, s.player.x, s.player.y);
  }
  function stayInArena(s, margin = 60) {
    let x = 0, y = 0;
    if (s.x < margin) x += 1 - s.x / margin;
    if (s.x > s.arena.w - margin) x -= 1 - (s.arena.w - s.x) / margin;
    if (s.y < margin) y += 1 - s.y / margin;
    if (s.y > s.arena.h - margin) y -= 1 - (s.arena.h - s.y) / margin;
    return { x, y };
  }
  function blend(...pairs) {
    let x = 0, y = 0;
    for (let i = 0; i < pairs.length; i++) {
      const p = pairs[i];
      if (!p) continue;
      const v = Array.isArray(p) ? p[0] : p;
      const w = Array.isArray(p) && p[1] !== void 0 ? p[1] : 1;
      if (!v || typeof v.x !== "number" || typeof v.y !== "number") continue;
      x += v.x * w;
      y += v.y * w;
    }
    const m = Math.hypot(x, y);
    return m > 1e-6 ? { x: x / m, y: y / m } : { x: 0, y: 0 };
  }
  function drive(api, v, power = 1) {
    api.acc(v.x * power, v.y * power);
  }

  // src/ai/enemies/wyrm.js
  var seed = Math.random() * 6.28;
  function update(s, api) {
    const v = toPlayer(s);
    const w = Math.sin(s.time * 1.6 + seed) * 0.9;
    const sway = { x: v.x - v.y * w, y: v.y + v.x * w };
    drive(api, blend([sway, 1], [stayInArena(s, 90), 1.5]), 0.8);
  }
  return __toCommonJS(wyrm_exports);
})();
`}],pn=fn.find(e=>e.name===`WYRM`);function mn(e){let t=fn.find(t=>t.builtinType===e);if(!t)throw Error(`no builtin brain for type ${e}`);return t}var hn=`// Copyright 2026 The Google AI Edge Authors. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// ==============================================================================

// BASTION — A composite fortress: elongated pentagon hull with a SHARD turret on each arm tip.
// hp 10, sides 5, radius 18, speed 55, pts 500
// TECHNIQUE: composite bodies + enrage. The hull has two arms (aspect 1.7,
// aspectSymmetry 2) and its SHARD parts are mounted on the arm tips
// ("tip0", "tip1"). s.parts lists every mounted section; turrets() finds
// the squares and fireFrom fires from each, so the brain works for any
// layout the engine builds. api.setFireRate shortens the volley gap as
// hp drops — an enraging fortress. It faces the player ("player").
import { toPlayer, blend, drive, dist } from '/lib/steer.js';
import { fireFrom, turrets } from '/lib/aim.js';
export function update(s, api) {
  const v = toPlayer(s);
  const sway = Math.sin(s.time * 1.2) * 0.35;
  drive(api, blend([{ x: v.x - v.y * sway, y: v.y + v.x * sway }, 1]), 0.5);
  api.setFireRate(0.5 + 1.1 * (s.hp / s.maxHp));
  if (s.canShoot && s.player.alive && dist(s) < 520) {
    const guns = turrets(s);
    for (let k = 0; k < guns.length; k++) {
      const p = s.parts[guns[k]];
      fireFrom(api, guns[k], [api.aimAtPlayer(0, s.x + p.dx, s.y + p.dy) + (k % 2 ? -0.05 : 0.05)]);
    }
  }
}
`,gn=`// Copyright 2026 The Google AI Edge Authors. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// ==============================================================================

// SHARD — A live square turret torn free of a composite body.
// hp 1, sides 4, radius 9, speed 150, pts 80
// TECHNIQUE: a behavior sequence from /lib/behave.js. It circles the
// player while firing for three seconds, lunges with a dash, and rests —
// forever. Each step finishes on its own clock; the brain is one line.
import { run, loop, doFor, dashAtPlayer, wait } from '/lib/behave.js';
import { orbit, drive, dist } from '/lib/steer.js';
const band = 200 + Math.random() * 60;
const dir = Math.random() < 0.5 ? 1 : -1;
const brain = run(
  loop(
    doFor(3, (s, api) => {
      drive(api, orbit(s, band, dir));
      if (s.canShoot && s.player.alive && dist(s) < 460) api.shootAtPlayer();
    }),
    dashAtPlayer(1),
    wait(0.8),
  ),
);
export function update(s, api) {
  brain.update(s, api);
}
`,_n=`// Copyright 2026 The Google AI Edge Authors. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// ==============================================================================

// OVERSEER — Colossal war-platform. Twin BASTION flanks detach when the hull fails.
// hp 60, sides 6, radius 30, speed 45, pts 1500
// TECHNIQUE: boss phases from hp, reactive shielding, and a retreat blink.
// Above half hp it holds 300px and every turret snipes with a predictive
// angle. Below half it closes in, turrets sweep spirals, it raises
// api.shield whenever it has just been hit (s.hitsTaken), and when the
// player gets too close it blinks away to open the range again.
import { holdBand, toPlayer, strafe, blend, drive, dist } from '/lib/steer.js';
import { spiral, fireFrom, turrets } from '/lib/aim.js';
import { every } from '/lib/timers.js';
const volley = every(0.9);
export function update(s, api) {
  const enraged = s.hp < s.maxHp * 0.5;
  const sway = Math.sin(s.time * 0.7);
  if (enraged) {
    drive(api, blend([toPlayer(s), 0.7], [strafe(s, sway > 0 ? 1 : -1), 0.6]));
    if (s.hitsTaken > 0 && s.canShield) api.shield(1.2);
    if (dist(s) < 120 && s.canBlink) {
      const away = api.aimAtPlayer() + Math.PI;
      api.blink(s.x + Math.cos(away) * 320, s.y + Math.sin(away) * 320);
    }
  } else {
    drive(api, blend([holdBand(s, 280, 340), 1], [strafe(s, 1), 0.6 * sway]));
  }
  if (s.canShoot && s.player.alive && volley(s)) {
    const guns = turrets(s);
    for (let k = 0; k < guns.length; k++) {
      const p = s.parts[guns[k]];
      const a = enraged
        ? spiral(s, 3, (k * Math.PI * 2) / Math.max(1, guns.length))
        : api.aimAtPlayer(300, s.x + p.dx, s.y + p.dy);
      fireFrom(api, guns[k], [a]);
    }
  }
}
`,vn=`"use strict";
var __enemyBrain = (() => {
  var __defProp = Object.defineProperty;
  var __getOwnPropDesc = Object.getOwnPropertyDescriptor;
  var __getOwnPropNames = Object.getOwnPropertyNames;
  var __hasOwnProp = Object.prototype.hasOwnProperty;
  var __export = (target, all) => {
    for (var name in all)
      __defProp(target, name, { get: all[name], enumerable: true });
  };
  var __copyProps = (to, from, except, desc) => {
    if (from && typeof from === "object" || typeof from === "function") {
      for (let key of __getOwnPropNames(from))
        if (!__hasOwnProp.call(to, key) && key !== except)
          __defProp(to, key, { get: () => from[key], enumerable: !(desc = __getOwnPropDesc(from, key)) || desc.enumerable });
    }
    return to;
  };
  var __toCommonJS = (mod) => __copyProps(__defProp({}, "__esModule", { value: true }), mod);

  // src/ai/enemies/bastion.js
  var bastion_exports = {};
  __export(bastion_exports, {
    update: () => update
  });

  // src/ai/lib/steer.js
  function dist(s) {
    return Math.hypot(s.player.x - s.x, s.player.y - s.y);
  }
  function seek(s, tx, ty) {
    const dx = tx - s.x, dy = ty - s.y;
    const d = Math.hypot(dx, dy) || 1;
    return { x: dx / d, y: dy / d };
  }
  function toPlayer(s) {
    return seek(s, s.player.x, s.player.y);
  }
  function blend(...pairs) {
    let x = 0, y = 0;
    for (let i = 0; i < pairs.length; i++) {
      const p = pairs[i];
      if (!p) continue;
      const v = Array.isArray(p) ? p[0] : p;
      const w = Array.isArray(p) && p[1] !== void 0 ? p[1] : 1;
      if (!v || typeof v.x !== "number" || typeof v.y !== "number") continue;
      x += v.x * w;
      y += v.y * w;
    }
    const m = Math.hypot(x, y);
    return m > 1e-6 ? { x: x / m, y: y / m } : { x: 0, y: 0 };
  }
  function drive(api, v, power = 1) {
    api.acc(v.x * power, v.y * power);
  }

  // src/ai/lib/aim.js
  function fireFrom(api, i, angles, speed) {
    for (let k = 0; k < angles.length; k++) api.shootFrom(i, angles[k], speed);
  }
  function turrets(s) {
    const out = [];
    for (let i = 0; i < s.parts.length; i++) {
      const p = s.parts[i];
      if (p.sides === 4 && p.fires !== false) out.push(p.i);
    }
    return out;
  }

  // src/ai/enemies/bastion.js
  function update(s, api) {
    const v = toPlayer(s);
    const sway = Math.sin(s.time * 1.2) * 0.35;
    drive(api, blend([{ x: v.x - v.y * sway, y: v.y + v.x * sway }, 1]), 0.5);
    api.setFireRate(0.5 + 1.1 * (s.hp / s.maxHp));
    if (s.canShoot && s.player.alive && dist(s) < 520) {
      const guns = turrets(s);
      for (let k = 0; k < guns.length; k++) {
        const p = s.parts[guns[k]];
        fireFrom(api, guns[k], [api.aimAtPlayer(0, s.x + p.dx, s.y + p.dy) + (k % 2 ? -0.05 : 0.05)]);
      }
    }
  }
  return __toCommonJS(bastion_exports);
})();
`,yn=`"use strict";
var __enemyBrain = (() => {
  var __defProp = Object.defineProperty;
  var __getOwnPropDesc = Object.getOwnPropertyDescriptor;
  var __getOwnPropNames = Object.getOwnPropertyNames;
  var __hasOwnProp = Object.prototype.hasOwnProperty;
  var __export = (target, all) => {
    for (var name in all)
      __defProp(target, name, { get: all[name], enumerable: true });
  };
  var __copyProps = (to, from, except, desc) => {
    if (from && typeof from === "object" || typeof from === "function") {
      for (let key of __getOwnPropNames(from))
        if (!__hasOwnProp.call(to, key) && key !== except)
          __defProp(to, key, { get: () => from[key], enumerable: !(desc = __getOwnPropDesc(from, key)) || desc.enumerable });
    }
    return to;
  };
  var __toCommonJS = (mod) => __copyProps(__defProp({}, "__esModule", { value: true }), mod);

  // src/ai/enemies/shard.js
  var shard_exports = {};
  __export(shard_exports, {
    update: () => update
  });

  // src/ai/lib/behave.js
  function run(step) {
    let started = false;
    return {
      update(s, api) {
        const ctx = { time: s.time };
        if (!started) {
          started = true;
          if (step.start) step.start(s, api, ctx);
        }
        if (step.update(s, api, ctx)) {
          started = false;
        }
      }
    };
  }
  function sequence(...steps) {
    let i = 0;
    let entered = false;
    return {
      start() {
        i = 0;
        entered = false;
      },
      update(s, api, ctx) {
        while (i < steps.length) {
          const step = steps[i];
          if (!entered) {
            entered = true;
            if (step.start) step.start(s, api, ctx);
          }
          if (!step.update(s, api, ctx)) return false;
          entered = false;
          i++;
        }
        i = 0;
        return true;
      }
    };
  }
  function loop(...steps) {
    const seq = sequence(...steps);
    return {
      start(s, api, ctx) {
        seq.start(s, api, ctx);
      },
      update(s, api, ctx) {
        if (seq.update(s, api, ctx)) seq.start(s, api, ctx);
        return false;
      }
    };
  }
  function wait(seconds) {
    let endAt = null;
    return {
      start(s) {
        endAt = s.time + seconds;
      },
      update(s) {
        if (endAt === null) endAt = s.time + seconds;
        return s.time >= endAt;
      }
    };
  }
  function doFor(seconds, fn) {
    const w = wait(seconds);
    return {
      start(s) {
        w.start(s);
      },
      update(s, api, ctx) {
        fn(s, api, ctx);
        return w.update(s);
      }
    };
  }
  function dashAtPlayer(power = 1) {
    return {
      update(s, api) {
        if (!s.canDash) return false;
        api.dash(api.aimAtPlayer(), power);
        return true;
      }
    };
  }

  // src/ai/lib/steer.js
  function dist(s) {
    return Math.hypot(s.player.x - s.x, s.player.y - s.y);
  }
  function seek(s, tx, ty) {
    const dx = tx - s.x, dy = ty - s.y;
    const d = Math.hypot(dx, dy) || 1;
    return { x: dx / d, y: dy / d };
  }
  function toPlayer(s) {
    return seek(s, s.player.x, s.player.y);
  }
  function orbit(s, radius, dir2 = 1, gain = 1.5) {
    const v = toPlayer(s);
    const d = dist(s);
    const radial = (d - radius) / Math.max(40, radius) * gain;
    return { x: v.x * radial - v.y * dir2, y: v.y * radial + v.x * dir2 };
  }
  function drive(api, v, power = 1) {
    api.acc(v.x * power, v.y * power);
  }

  // src/ai/enemies/shard.js
  var band = 200 + Math.random() * 60;
  var dir = Math.random() < 0.5 ? 1 : -1;
  var brain = run(
    loop(
      doFor(3, (s, api) => {
        drive(api, orbit(s, band, dir));
        if (s.canShoot && s.player.alive && dist(s) < 460) api.shootAtPlayer();
      }),
      dashAtPlayer(1),
      wait(0.8)
    )
  );
  function update(s, api) {
    brain.update(s, api);
  }
  return __toCommonJS(shard_exports);
})();
`,bn=`"use strict";
var __enemyBrain = (() => {
  var __defProp = Object.defineProperty;
  var __getOwnPropDesc = Object.getOwnPropertyDescriptor;
  var __getOwnPropNames = Object.getOwnPropertyNames;
  var __hasOwnProp = Object.prototype.hasOwnProperty;
  var __export = (target, all) => {
    for (var name in all)
      __defProp(target, name, { get: all[name], enumerable: true });
  };
  var __copyProps = (to, from, except, desc) => {
    if (from && typeof from === "object" || typeof from === "function") {
      for (let key of __getOwnPropNames(from))
        if (!__hasOwnProp.call(to, key) && key !== except)
          __defProp(to, key, { get: () => from[key], enumerable: !(desc = __getOwnPropDesc(from, key)) || desc.enumerable });
    }
    return to;
  };
  var __toCommonJS = (mod) => __copyProps(__defProp({}, "__esModule", { value: true }), mod);

  // src/ai/enemies/overseer.js
  var overseer_exports = {};
  __export(overseer_exports, {
    update: () => update
  });

  // src/ai/lib/steer.js
  function dist(s) {
    return Math.hypot(s.player.x - s.x, s.player.y - s.y);
  }
  function seek(s, tx, ty) {
    const dx = tx - s.x, dy = ty - s.y;
    const d = Math.hypot(dx, dy) || 1;
    return { x: dx / d, y: dy / d };
  }
  function toPlayer(s) {
    return seek(s, s.player.x, s.player.y);
  }
  function holdBand(s, min, max) {
    const d = dist(s);
    const v = toPlayer(s);
    const k = d > max ? 1 : d < min ? -1 : 0;
    return { x: v.x * k, y: v.y * k };
  }
  function strafe(s, dir = 1) {
    const v = toPlayer(s);
    return { x: -v.y * dir, y: v.x * dir };
  }
  function blend(...pairs) {
    let x = 0, y = 0;
    for (let i = 0; i < pairs.length; i++) {
      const p = pairs[i];
      if (!p) continue;
      const v = Array.isArray(p) ? p[0] : p;
      const w = Array.isArray(p) && p[1] !== void 0 ? p[1] : 1;
      if (!v || typeof v.x !== "number" || typeof v.y !== "number") continue;
      x += v.x * w;
      y += v.y * w;
    }
    const m = Math.hypot(x, y);
    return m > 1e-6 ? { x: x / m, y: y / m } : { x: 0, y: 0 };
  }
  function drive(api, v, power = 1) {
    api.acc(v.x * power, v.y * power);
  }

  // src/ai/lib/aim.js
  function spiral(s, rate = 4, offset = 0) {
    return s.time * rate + offset;
  }
  function fireFrom(api, i, angles, speed) {
    for (let k = 0; k < angles.length; k++) api.shootFrom(i, angles[k], speed);
  }
  function turrets(s) {
    const out = [];
    for (let i = 0; i < s.parts.length; i++) {
      const p = s.parts[i];
      if (p.sides === 4 && p.fires !== false) out.push(p.i);
    }
    return out;
  }

  // src/ai/lib/timers.js
  function every(seconds, offset = 0) {
    let next = null;
    return (s) => {
      if (next === null) next = s.time + offset;
      if (s.time >= next) {
        next += seconds;
        if (next < s.time) next = s.time + seconds;
        return true;
      }
      return false;
    };
  }

  // src/ai/enemies/overseer.js
  var volley = every(0.9);
  function update(s, api) {
    const enraged = s.hp < s.maxHp * 0.5;
    const sway = Math.sin(s.time * 0.7);
    if (enraged) {
      drive(api, blend([toPlayer(s), 0.7], [strafe(s, sway > 0 ? 1 : -1), 0.6]));
      if (s.hitsTaken > 0 && s.canShield) api.shield(1.2);
      if (dist(s) < 120 && s.canBlink) {
        const away = api.aimAtPlayer() + Math.PI;
        api.blink(s.x + Math.cos(away) * 320, s.y + Math.sin(away) * 320);
      }
    } else {
      drive(api, blend([holdBand(s, 280, 340), 1], [strafe(s, 1), 0.6 * sway]));
    }
    if (s.canShoot && s.player.alive && volley(s)) {
      const guns = turrets(s);
      for (let k = 0; k < guns.length; k++) {
        const p = s.parts[guns[k]];
        const a = enraged ? spiral(s, 3, k * Math.PI * 2 / Math.max(1, guns.length)) : api.aimAtPlayer(300, s.x + p.dx, s.y + p.dy);
        fireFrom(api, guns[k], [a]);
      }
    }
  }
  return __toCommonJS(overseer_exports);
})();
`,xn={name:`BASTION`,enemyClass:`large`,description:`A composite fortress: elongated pentagon hull with a SHARD turret on each arm tip.`,sides:5,color:`#9a9aa6`,radius:18,maxHp:10,speed:55,points:500,attackCooldown:1.6,bulletSpeed:240,irregularity:0,aspect:1.7,aspectSymmetry:2,facing:`player`,parts:[{ref:`SHARD`,mount:`tip0`},{ref:`SHARD`,mount:`tip1`}],brief:{movement:`chase`,attack:`aimed`,gimmick:`enrage`},code:hn,bundle:vn},Sn={name:`SHARD`,enemyClass:`medium`,features:[`fire`,`dash`],description:`A live square turret torn free of a composite body.`,sides:4,color:`#bdbdc8`,radius:9,maxHp:1,speed:150,points:80,attackCooldown:1.2,bulletSpeed:260,irregularity:0,brief:{movement:`orbit`,attack:`aimed`,gimmick:`lurk-dash`},code:gn,bundle:yn},Cn={name:`OVERSEER`,enemyClass:`boss`,features:[`shield`,`blink`],description:`Colossal war-platform. Twin BASTION flanks detach when the hull fails.`,sides:6,color:`#d0d0da`,radius:30,maxHp:60,speed:45,points:1500,attackCooldown:.9,bulletSpeed:300,irregularity:0,partScale:1.15,parts:[{ref:`BASTION`,mount:0},{ref:`BASTION`,mount:3},{ref:`SHARD`,mount:1},{ref:`SHARD`,mount:4}],facing:`player`,brief:{movement:`strafe-band`,attack:`lead`,gimmick:`phase`},code:_n,bundle:bn};function wn(){return[...fn,Sn,xn,Cn]}function Tn(e){return V().some(t=>t.def.name===e.name)}function En(e){let t=e.trim().toUpperCase().replace(/_/g,` `);if(!t)return null;let n=V();for(let e=n.length-1;e>=0;e--)if(n[e].def.name===t)return n[e].def;return wn().find(e=>e.name===t)??null}function Dn(e){let t=e.length;if(!t)return null;let n=[],r=0;for(let e=2;e<t;e++)r+=.6**(e-2);for(let e=0;e<t;e++)n.push(e===0?.4:e===1?.2:.4*.6**(e-2)/r);let i=Math.random()*n.reduce((e,t)=>e+t,0);for(let r=0;r<t;r++)if(i-=n[r],i<=0)return e[r];return e[0]}function On(e){if(!e.length)return null;let t=Ge(d.wave),n=e.filter(e=>(e.themeSet??0)===t),r=e.filter(e=>(e.themeSet??0)===t-1);return n.length&&(!r.length||Math.random()<.9)?Dn(n):r.length?Dn(r):Dn(e)}function kn(e){return V().filter(t=>t.success&&!t.benched&&t.def.enemyClass===e).sort((e,t)=>t.createdAt-e.createdAt).map(e=>e.def)}function An(){return On(kn(`tiny`))??On(kn(`small`).filter(e=>e.maxHp<=3&&!e.parts))??fn.find(e=>e.name===`MINI`)}function jn(){return On(kn(`large`))??(Math.random()<.35?pn:xn)}function Mn(){return kn(`boss`)[0]??Cn}function Nn(){let e=new Set,t=[],n=n=>{n.enemyClass===`boss`||n.snake||e.has(n.name)||(e.add(n.name),t.push(n))};for(let e of V())e.success&&n(e.def);for(let e of wn())n(e);return t}var Pn=.2,Fn=.85,In=120,Ln=class{xs=[];ys=[];ds=[];seed(e,t,n,r){this.xs=[],this.ys=[],this.ds=[];let i=Math.max(2,Math.ceil(r/8));for(let a=0;a<=i;a++){let o=1-a/i;this.push(e-Math.cos(n)*r*o,t-Math.sin(n)*r*o)}}push(e,t){let n=this.xs.length;if(n){let r=Math.hypot(e-this.xs[n-1],t-this.ys[n-1]);if(r<.5)return;this.ds.push(this.ds[n-1]+r)}else this.ds.push(0);this.xs.push(e),this.ys.push(t)}sample(e){let t=this.xs.length;if(t===0)return{x:0,y:0,angle:0};if(t===1)return{x:this.xs[0],y:this.ys[0],angle:0};let n=this.ds[t-1]-e,r=t-1;for(;r>0&&this.ds[r]>n;)r--;let i=Math.min(t-1,r+1),a=this.xs[r],o=this.ys[r],s=this.xs[i],c=this.ys[i],l=this.ds[i]-this.ds[r]||1,u=Math.max(-e/l,Math.min(1,(n-this.ds[r])/l));return{x:a+(s-a)*u,y:o+(c-o)*u,angle:Math.atan2(c-o,s-a)}}translate(e,t){for(let n=0;n<this.xs.length;n++)this.xs[n]+=e,this.ys[n]+=t}trim(e){let t=this.xs.length;if(t<2)return;let n=this.ds[t-1]-e,r=0;for(;r<t-2&&this.ds[r+1]<n;)r++;r>0&&(this.xs.splice(0,r),this.ys.splice(0,r),this.ds.splice(0,r))}get length(){return this.xs.length?this.ds[this.xs.length-1]-this.ds[0]:0}};function Rn(e){return(e.snake?.pattern??[]).map(e=>En(e)).filter(t=>!!t&&t.name!==e.name&&!t.snake&&t.enemyClass!==`boss`)}function zn(e){let t=e.llm,n=t?.def.snake;if(!t||!n)return;let r=Rn(t.def);if(!r.length)return;let i=t.def.custom?2:12,a=t.def.custom?120:40,o=Math.max(i,Math.min(a,Math.round(n.length||30))),s=Math.atan2(e.y-d.H/2,e.x-d.W/2)+m(-.4,.4)+Math.PI,c=[],l=e.r,u=0;for(let e=0;e<o;e++){let t=r[e%r.length];u+=(l+t.radius)*Fn,c.push(u),l=t.radius}let f=new Ln;f.seed(e.x,e.y,s,u+40);let p=[];for(let t=0;t<o;t++){let n=r[t%r.length],i=f.sample(c[t]),a=ha(n,{x:i.x,y:i.y});ga(a),a.rot=i.angle,a.llm&&(a.llm.link={head:e,index:t},a.llm.recorded=!0),p.push(a)}t.chain={segments:p,back:c,trail:f},e.rot=s}function Bn(e,t){let n=e.llm?.chain;if(n){for(let e=t;e<n.segments.length;e++){let t=n.segments[e];if(!t.llm?.link)continue;t.llm.link=void 0,t.llm.bornAt=d.time;let r=t.rot;t.vx=Math.cos(r)*In,t.vy=Math.sin(r)*In}n.segments.length=Math.max(0,t),n.back.length=n.segments.length}}function Vn(e,t,n){let r=e.llm?.chain;if(r){r.trail.translate(t,n);for(let e of r.segments)e.x+=t,e.y+=n}}function Hn(e){Bn(e,0)}function Un(e,t){let n=e.llm?.chain;if(!n)return;let r=n.segments.findIndex(e=>e.dead||!e.llm?.link);if(r>=0){Bn(e,r+1),n.segments.splice(r,1),n.back.splice(r,1);let t=r>0?n.segments[r-1].r:e.r,i=r>0?n.back[r-1]:0;for(let e=r;e<n.segments.length;e++)i+=(t+n.segments[e].r)*Fn,n.back[e]=i,t=n.segments[e].r}n.trail.push(e.x,e.y);for(let e=0;e<n.segments.length;e++){let r=n.segments[e],i=n.trail.sample(n.back[e]);r.vx=t>0?(i.x-r.x)/t:0,r.vy=t>0?(i.y-r.y)/t:0,r.x=i.x,r.y=i.y,r.rot=i.angle}let i=n.back[n.back.length-1]??0;n.trail.trim(i+60)}function Wn(e){let t=e.llm?.chain;if(t)return t.segments;let n=e.llm?.link;if(!n)return[];let r=n.head.llm?.chain?.segments;if(!r)return[];let i=r.indexOf(e);return i<0?[]:r.slice(i+1)}function Gn(e){let t=e.llm?.link;if(!t)return null;let n=t.head.llm?.chain;if(!n)return null;let r=n.segments.indexOf(e);return r>0?n.segments[r-1]:t.head}var Kn=[`fire`,`dash`,`blink`,`shield`,`summon`],H={fire:2,summon:2,dash:1,blink:1,shield:1,parts:2,death:1},qn={tiny:0,small:1,medium:3,large:5,boss:7},Jn={tiny:0,small:1,medium:2,large:4,boss:8},Yn=[`large`,`boss`],Xn={tiny:0,small:1,medium:2,large:3,boss:4};function U(e){return e.enemyClass??`medium`}function Zn(e){let t=[];e.snake?t.push({item:e.parts?.length?`snake body + head parts`:`snake body`,cost:H.parts}):e.parts?.length&&t.push({item:`carry parts`,cost:H.parts});for(let n of e.features??[])t.push({item:n,cost:H[n]});return e.deathEffect&&e.deathEffect!==`none`&&t.push({item:`deathEffect ${e.deathEffect}`,cost:H.death}),t}function Qn(){return[`FEATURE BUDGET: every design declares features — the api verbs its`,`brain will call: "fire" (api.shoot / shootAtPlayer / shootFrom on the`,`core or on a part that does not itself shoot), "summon" (api.spawn),`,`"dash", "blink", "shield". Costs: fire 2, summon 2, dash 1, blink 1,`,`shield 1; carrying parts costs 2; a deathEffect costs 1. Budgets:`,`TINY ${qn.tiny} (pure movement — fodder), SMALL ${qn.small}, MEDIUM ${qn.medium}, LARGE ${qn.large} (must carry parts), BOSS ${qn.boss} (must carry parts).`,`FIRE RATE CAPS (bullets/s per body, turrets and bursts included): MEDIUM ${Jn.medium}, LARGE ${Jn.large}, BOSS ${Jn.boss}.`,`The cap is a refilling budget holding one second of shots: a 3-shot`,`fan every 1.5 s fits a MEDIUM; a 6-shot ring does not (3 are dropped).`,`Charging (api.charge / enter charge) banks one second of the cap per`,`second charged (up to 3 s), so a MEDIUM that charges 2 s can release a`,`6-shot burst; a heavy shot costs 3 of the cap.`,`Parts that shoot fire for FREE through api.shootFrom(i): a hull with`,`SHOOTER turrets needs no "fire". api.setFireRate is free. Verbs you do`,`not declare are ignored at runtime, and the dry run rejects a brain`,`that calls one. Carrying: a body carries only LOWER classes (medium`,`carries tiny/small; large carries up to medium; boss up to large),`,`and a node’s hub must be at least medium. api.spawn likewise summons`,`only lower classes, though a BOSS may summon a LARGE snake.`].join(`
`)}function $n(e,t){let n=qn[t],r=Zn(e),i=r.reduce((e,t)=>e+t.cost,0);if(Yn.includes(t)&&!e.parts?.length&&!e.snake)return`${t.toUpperCase()} designs must carry parts (cost 2 of their ${n}) or be a snake (snake: PATTERN x LENGTH); pass parts or snake in the spawn call`;if(i>n){let e=r.map(e=>`${e.item} ${e.cost}`).join(`, `),a=i-n,o=r.filter(e=>e.item!==`carry parts`&&!e.item.startsWith(`snake body`)||!Yn.includes(t)).sort((e,t)=>e.cost-t.cost),s=[],c=0;for(let e of o){if(c>=a)break;s.push(e.item),c+=e.cost}return`feature budget exceeded: ${e} = ${i}, but a ${t.toUpperCase()} has ${n} — over by ${a}. Drop at least ${a} point${a>1?`s`:``}: for example ${s.join(` and `)} (or swap fire for turrets: parts that shoot fire for free via api.shootFrom).`}return null}function er(e,t,n){for(let r of e??[]){let e=En(r.ref);if(!e)continue;let i=U(e);if(Xn[i]>=Xn[t]){let r=Nn().filter(e=>Xn[U(e)]<Xn[t]).map(e=>`${e.name} (${U(e)})`).slice(-14);return`${n} (${t.toUpperCase()}) cannot carry ${e.name} (${i.toUpperCase()}): a body carries only lower classes (${t===`boss`?`up to large`:t===`large`?`tiny, small or medium`:t===`medium`?`tiny or small`:`nothing`}). `+(r.length?`Parts ${n} may carry: ${r.join(`, `)}.`:``)}if(r.parts?.length){if(i===`small`||i===`tiny`)return`${e.name} is ${i.toUpperCase()} and cannot be a node hub carrying children — use a medium or large design as the hub`;let t=er(r.parts,i,e.name);if(t)return t}}return null}function tr(e,t,n){if(!e)return!1;let r=!1;for(let i=e.length-1;i>=0;i--){let a=e[i],o=En(a.ref);if(!o)continue;let s=!!a.parts?.length,c=Xn[U(o)]>=Xn[t],l=s&&Xn[U(o)]<Xn.medium;if(c||l){let u=Nn().filter(e=>Xn[U(e)]<Xn[t]&&(!s||Xn[U(e)]>=Xn.medium)),d=u.reduce((e,t)=>Math.max(e,Xn[U(t)]),-1),f=u.filter(e=>Xn[U(e)]===d),p=f[Math.floor(Math.random()*f.length)];if(p)n.push(`part ${o.name} (${U(o)}) -> ${p.name} (${U(p)}): a ${t.toUpperCase()} carries only lower classes${s?` and a hub is at least medium`:``}`),a.ref=p.name,o=p;else if(l&&!c)n.push(`part ${o.name} loses its children: a ${t.toUpperCase()} cannot carry a medium hub`),delete a.parts,r=!0;else{n.push(`part ${o.name} (${U(o)}) dropped: a ${t.toUpperCase()} carries only lower classes and nothing lower exists`),e.splice(i,1),r=!0;continue}}a.parts?.length&&tr(a.parts,U(o),n)&&(r=!0)}return r}function nr(e,t){let n=e.snake;if(!n||t!==`boss`&&t!==`large`)return null;let r=Math.round(n.length),i=e=>!!En(e)?.parts?.length,a=t===`boss`?Math.floor(Pn*r):0,o=0;for(let e=0;e<r;e++)i(n.pattern[e%n.pattern.length])&&o++;if(o<=a)return null;let s=n.pattern.find(e=>En(e)&&!i(e))??`MINI`,c=[],l=0,u=[...n.pattern];for(let e=0;e<r;e++){let t=e%u.length;i(u[t])&&(l++,l>a&&(c.push(u[t]),u[t]=s))}return n.pattern=u,`snake: ${o} of ${r} segments were composite designs (at most ${a} may be) — ${c.length} pattern entr${c.length>1?`ies`:`y`} (${[...new Set(c)].join(`, `)}) now use ${s}`}function rr(e,t){let n=e.snake;if(!n)return null;if(t!==`large`&&t!==`boss`)return`only LARGE and BOSS designs can be snakes; a ${t.toUpperCase()} is a single body`;if(!n.pattern.length||n.pattern.length>40)return`snake: the pattern is 1-40 design names that REPEAT down the body, e.g. "MINI, MINI, SHOOTER x 24"`;let r=Math.round(n.length);if(r<12||r>40)return`snake: "x ${n.length}" — the number after x is the TOTAL number of segments (the pattern repeats to fill it), 12-40, about 30 typical: write "x 30"`;let i=0;for(let a=0;a<r;a++){let r=n.pattern[a%n.pattern.length],o=En(r);if(!o)return`snake: unknown design "${r}" — the pattern names existing designs (see PARTS AVAILABLE)`;if(o.name===e.name)return`snake: the head cannot be one of its own segments`;if(o.enemyClass===`boss`||o.snake)return`snake: ${o.name} cannot be a segment (bosses and snakes are not segments)`;if(Xn[U(o)]>=Xn[t])return`snake: ${o.name} (${U(o).toUpperCase()}) is too big a segment for a ${t.toUpperCase()} snake — segments are lower classes (${t===`boss`?`up to large`:`tiny, small or medium`})`;if(o.parts?.length){if(t===`large`)return`snake: ${o.name} is a composite (multi-shape) design — a LARGE snake's segments are single shapes; only a BOSS snake may carry composite segments (at most ${Math.round(Pn*100)}% of its length)`;i++}}return i>.2*r?`snake: ${i} of ${r} segments are composite designs — at most ${Math.round(Pn*100)}% (${Math.floor(Pn*r)}) may be; use single-shape designs for the rest of the pattern`:null}function ir(e){let t=En(e);return!t||t.attackCooldown<=0?!1:!t.features||t.features.includes(`fire`)}function ar(e,t){let n=new Set(e.features??[]),r=[];return(t.shoot||t.shootFrom.some(e=>e===``||!ir(e)))&&!n.has(`fire`)&&r.push(`fire`),t.dash&&!n.has(`dash`)&&r.push(`dash`),t.blink&&!n.has(`blink`)&&r.push(`blink`),t.shield&&!n.has(`shield`)&&r.push(`shield`),t.spawn&&!n.has(`summon`)&&r.push(`summon`),r.length?`the brain calls ${r.map(e=>e===`summon`?`api.spawn`:e===`fire`?`api.shoot`:`api.`+e).join(`, `)} but features does not declare ${r.map(e=>`"${e}"`).join(`, `)} — declare it (if the budget allows) or remove the call`:null}var or={tiny:.15,small:.35,medium:.8,large:2.5,boss:0},W={tiny:3,small:12,medium:40,large:120,boss:1/0},G=6;function sr(){return Math.max(G,d.stats.lastRoundDps,$t())}function cr(e){let t=U(e);if(t===`boss`)return e.maxHp;let n=sr()*or[t]*(e.toughness??1);return Math.max(1,Math.min(W[t],Math.round(n)))}function lr(e){let t=/^#([0-9a-f]{2})([0-9a-f]{2})([0-9a-f]{2})$/i.exec(e);if(!t)return null;let n=parseInt(t[1],16)/255,r=parseInt(t[2],16)/255,i=parseInt(t[3],16)/255,a=Math.max(n,r,i),o=Math.min(n,r,i),s=a-o,c=(a+o)/2,l=s===0?0:s/(1-Math.abs(2*c-1)),u=0;return s>0&&(u=a===n?(r-i)/s%6:a===r?(i-n)/s+2:(n-r)/s+4,u=(u*60+360)%360),{h:u,s:l,l:c}}function K(e){let t=lr(e);return!t||t.s<.25}function ur(e,t){let n=lr(e);if(!n||n.s<.25)return hr();let r=(n.h+28*(t+1))%360,i=Math.min(.72,n.l+.05*(t%2+1));return dr(r,Math.max(.75,n.s),i)}function q(e){let t=lr(e);return t&&t.s>=.08?t.h:null}function dr(e,t,n){let r=(1-Math.abs(2*n-1))*t,i=r*(1-Math.abs(e/60%2-1)),a=n-r/2,o=0,s=0,c=0;e<60?[o,s,c]=[r,i,0]:e<120?[o,s,c]=[i,r,0]:e<180?[o,s,c]=[0,r,i]:e<240?[o,s,c]=[0,i,r]:e<300?[o,s,c]=[i,0,r]:[o,s,c]=[r,0,i];let l=e=>Math.round((e+a)*255).toString(16).padStart(2,`0`);return`#${l(o)}${l(s)}${l(c)}`}function fr(e,t){let n=Math.abs(e-t)%360;return n>180?360-n:n}var J={red:`#ff3b3b`,crimson:`#e0203c`,scarlet:`#ff2e2e`,orange:`#ff9d2d`,amber:`#ffb830`,gold:`#ffd24d`,yellow:`#ffe14d`,lime:`#9dff3b`,green:`#5cff8f`,emerald:`#2ee06a`,teal:`#4dffdb`,cyan:`#19e6ff`,blue:`#4a7dff`,cobalt:`#3358ff`,indigo:`#6a4dff`,violet:`#9b5cff`,purple:`#b56bff`,magenta:`#ff5cf4`,pink:`#ff7ad9`,rose:`#ff5c8a`};function pr(e,t){let n=e.trim().toLowerCase(),r=null;if(r=/^#[0-9a-f]{6}$/.test(n)?n:/^#[0-9a-f]{3}$/.test(n)?`#`+n[1]+n[1]+n[2]+n[2]+n[3]+n[3]:J[n]??J[n.replace(/\s+/g,``)]??null,!r||K(r))return null;let i=q(r);return i===null||t&&mr().some(e=>fr(e,i)<25)?null:r}function mr(){let e=[];for(let t of V()){let n=q(t.def.color);n!==null&&e.push(n)}return e}function hr(e=!1){let t=mr(),n=Math.random()*360;if(t.length){let e=-1,r=Math.random()*10;for(let i=0;i<36;i++){let a=(r+i*10)%360,o=Math.min(...t.map(e=>fr(a,e)));o>e&&(e=o,n=a)}}return e?dr(n,.95,.5):dr(n,.9,.62)}function Y(e,t){return(e.offset??0)+t*p/Math.max(3,Math.round(e.sides))}function gr(e){return e.nose===`edge`?-Math.PI/Math.max(3,Math.round(e.sides)):0}function _r(e,t,n){if(t<=1)return 1;let r=Math.max(0,Math.cos(Math.max(1,Math.round(n))*e));return 1+(t-1)*r**6}function X(e){return e.aspect>1?Math.max(1,Math.round(e.aspectSymmetry)):0}function vr(e,t){let n=X(e);return{angle:n?t%n*p/n:0,radius:e.r*e.aspect}}function yr(e,t){let n=Math.max(3,Math.round(e.sides)),r=(t%n+n)%n,i=t=>{let r=(t%n+n)%n,i=Y(e,r),a=e.vertexScales?e.vertexScales[r%e.vertexScales.length]??1:1;return e.r*a*_r(i,e.aspect,e.aspectSymmetry)},a=Y(e,r)+Math.PI/n,o=(i(r)+i(r+1))/2;return{angle:a,radius:e.spikes>0?o*(1+e.spikes*1.6):xr(e,a)}}function br(e,t=!1){let n=Math.max(3,Math.round(e.sides)),r=[];for(let t=0;t<n;t++){let n=Y(e,t),i=e.vertexScales?e.vertexScales[t%e.vertexScales.length]??1:1;r.push({angle:n,radius:e.r*i*_r(n,e.aspect,e.aspectSymmetry)})}let i=X(e);for(let t=0;t<i;t++){let n=vr(e,t);r.some(e=>Math.abs((e.angle-n.angle+Math.PI)%p-Math.PI)<.001)||r.push(n)}if(t&&e.spikes>0)for(let t=0;t<n;t++){let n=yr(e,t),i=r.find(e=>Math.abs((e.angle-n.angle+Math.PI)%p-Math.PI)<.001);i?i.radius=Math.max(i.radius,n.radius):r.push(n)}for(let e of r)e.angle=(e.angle%p+p)%p;return r.sort((e,t)=>e.angle-t.angle),r}function xr(e,t){let n=br(e),r=n.length,i=n[0].angle,a=i+((t-i)%p+p)%p,o=Math.cos(a),s=Math.sin(a);for(let e=0;e<r;e++){let t=n[e],i=n[(e+1)%r],c=e+1<r?i.angle:i.angle+p;if(a<t.angle||a>=c)continue;let l=Math.cos(t.angle)*t.radius,u=Math.sin(t.angle)*t.radius,d=Math.cos(c)*i.radius,f=Math.sin(c)*i.radius,m=(d-l)*s-(f-u)*o;if(Math.abs(m)<1e-9)return(t.radius+i.radius)/2;let h=-(l*s-u*o)/m;return(l+h*(d-l))*o+(u+h*(f-u))*s}return e.r}function Sr(e){return e.r*Math.max(1,e.aspect)}function Cr(e){if(typeof e==`number`)return Number.isFinite(e)?{kind:`edge`,k:Math.round(e)}:null;let t=e.trim().toLowerCase();if(t===`all`||t===`edges`)return{kind:`all-edges`};if(t===`corners`||t===`vertices`)return{kind:`all-corners`};if(t===`tips`||t===`arms`)return{kind:`all-tips`};if(t===`spikes`)return{kind:`all-spikes`};if(t===`tipk`)return{kind:`all-tips`};if(t===`cornerk`||t===`vertexk`)return{kind:`all-corners`};if(t===`spikek`)return{kind:`all-spikes`};let n=/^tip\s*(\d+)$/.exec(t);if(n)return{kind:`tip`,k:Number(n[1])};let r=/^spike\s*(\d+)$/.exec(t);if(r)return{kind:`spike`,k:Number(r[1])};let i=/^(?:corner|vertex)\s*(\d+)$/.exec(t);if(i)return{kind:`corner`,k:Number(i[1])};let a=/^(?:edge\s*)?(\d+)$/.exec(t);return a?{kind:`edge`,k:Number(a[1])}:null}function wr(e){switch(e.kind){case`edge`:return String(e.k);case`corner`:return`corner${e.k}`;case`tip`:return`tip${e.k}`;case`spike`:return`spike${e.k}`;case`all-edges`:return`all`;case`all-corners`:return`corners`;case`all-tips`:return`tips`;case`all-spikes`:return`spikes`}}function Tr(e,t,n,r){let i=Math.max(3,Math.round(e.sides)),a={sides:i,r:n,aspect:e.aspect??1,aspectSymmetry:e.aspectSymmetry??2,spikes:e.spikes??0,vertexScales:r,offset:gr(e)},o=e=>{let t=(e%i+i)%i,o=Y(a,t);return n*(r?r[t%r.length]??1:1)*_r(o,a.aspect,a.aspectSymmetry)},s=e=>{let t=(e%i+i)%i;return{angle:Y(a,t),radius:o(t)}},c=e=>{let t=(e%i+i)%i,n=Y(a,t)+Math.PI/i;return{angle:n,radius:xr(a,n)}},l=e=>yr(a,e),u=Cr(t);if(!u)return[];let d=X(a);if(u.kind===`all-edges`)return Array.from({length:i},(e,t)=>c(t));if(u.kind===`all-corners`)return Array.from({length:i},(e,t)=>s(t));if(u.kind===`all-spikes`)return Array.from({length:i},(e,t)=>l(t));if(u.kind===`all-tips`)return Array.from({length:d},(e,t)=>vr(a,t));let f=Math.max(1,Math.round(e.symmetry??1)),p=u.kind===`tip`?d:i;if(!p)return[];let m=a.offset!==0,h=(u.kind===`edge`||u.kind===`spike`)!==m,g=e=>(u.kind===`tip`?p-e:h?p-1-e:p-e)%p,_=new Set;for(let t=0;t<f;t++){let n=((u.k+Math.round(t*p/f))%p+p)%p;_.add(n),e.mirror&&_.add((g(n)%p+p)%p)}return[..._].sort((e,t)=>e-t).map(e=>u.kind===`tip`?vr(a,e):u.kind===`corner`?s(e):u.kind===`spike`?l(e):c(e))}function Er(e,t=e.partScale??1,n=0,r,i=e.custom?8:6){if(!e.parts||!e.parts.length)return null;let a=Math.max(3,Math.round(e.sides)),o=e.radius*t,s=[{dx:0,dy:0,rot:0,sides:a,r:o,color:e.color,spikes:e.spikes??0,aspect:e.aspect??1,aspectSymmetry:e.aspectSymmetry??2,vertexScales:e.vertexScales,offset:gr(e),ref:``,depth:0}],c=new Map,l=new Map;e.parts.forEach((e,t)=>{let n=String(e.mount).toLowerCase();c.set(n,[...c.get(n)??[],t]);let r=Cr(e.mount);r&&`k`in r&&l.set(r.kind,new Set([...l.get(r.kind)??[],r.k]))});let u=e=>{let t=Cr(e);return t?.kind===`all-edges`?`edge`:t?.kind===`all-corners`?`corner`:t?.kind===`all-tips`?`tip`:t?.kind===`all-spikes`?`spike`:null};return e.parts.forEach((a,d)=>{let f=En(a.ref);if(!f||f.enemyClass===`boss`||f.name===e.name)return;let p=a.parts?.length?{...f,parts:a.parts}:f;!K(e.color)&&K(f.color)&&(p={...p,color:ur(e.color,d)});let m=c.get(String(a.mount).toLowerCase())??[d],h=m.indexOf(d),g=u(a.mount),_=g?l.get(g):void 0;Tr(e,a.mount,o,r).forEach((e,r)=>{if(_?.has(r)||m.length>1&&r%m.length!==h)return;let a=e.angle,o=p.radius*t,c=e.radius+o*.65,l=Math.cos(a)*c,u=Math.sin(a)*c;if(s.push({dx:l,dy:u,rot:a,sides:p.sides,r:o,color:p.color,spikes:p.spikes??0,aspect:p.aspect??1,aspectSymmetry:p.aspectSymmetry??2,vertexScales:p.vertexScales,offset:gr(p),ref:p.name,detach:p,depth:1}),n+1<i){let e=Er(p,t,n+1,void 0,i);if(e){let t=Math.cos(a),n=Math.sin(a);for(let r of e.slice(1))s.push({...r,dx:l+r.dx*t-r.dy*n,dy:u+r.dx*n+r.dy*t,rot:a+r.rot,detach:void 0,depth:r.depth+1})}}})}),s.length>1?s:null}function Dr(e){let t=0;for(let n of e)t=Math.max(t,Math.hypot(n.dx,n.dy)+Sr(n));return t}function Or(e,t){let n=Math.cos(e.rot),r=Math.sin(e.rot);return{x:e.x+t.dx*n-t.dy*r,y:e.y+t.dx*r+t.dy*n}}function kr(e){return(e??[]).map((e,t)=>({i:t,dx:e.dx,dy:e.dy,sides:e.sides,r:e.r,ref:e.ref,fires:e.depth>0&&ir(e.ref)}))}function Ar(e){let t=br(e,!0),n=new Float64Array(t.length*2),r=0;return t.forEach((e,t)=>{n[t*2]=Math.cos(e.angle)*e.radius,n[t*2+1]=Math.sin(e.angle)*e.radius,r=Math.max(r,e.radius)}),{verts:n,boundR:r}}function jr(e,t,n){if(!t){let{verts:t,boundR:r}=Ar({sides:e.sides,r:e.radius,aspect:e.aspect??1,aspectSymmetry:e.aspectSymmetry??2,spikes:e.spikes??0,vertexScales:n,offset:gr(e)});return[{dx:0,dy:0,rot:0,verts:t,boundR:r}]}return t.map(e=>{let{verts:t,boundR:r}=Ar({...e,vertexScales:e.depth===0?n:e.vertexScales});return{dx:e.dx,dy:e.dy,rot:e.rot,verts:t,boundR:r}})}function Mr(e){let t=0;for(let n of e)t=Math.max(t,Math.hypot(n.dx,n.dy)+n.boundR);return t}function Nr(e,t,n,r){let i=e.length/2,a=!1,o=r*r;for(let r=0,s=i-1;r<i;s=r++){let i=e[r*2],c=e[r*2+1],l=e[s*2],u=e[s*2+1];c>n!=u>n&&t<(l-i)*(n-c)/(u-c)+i&&(a=!a);let d=l-i,f=u-c,p=d*d+f*f||1,m=Math.max(0,Math.min(1,((t-i)*d+(n-c)*f)/p)),h=i+d*m-t,g=c+f*m-n;if(h*h+g*g<o)return!0}return a}function Pr(e,t,n,r){let i=Math.cos(-e.rot),a=Math.sin(-e.rot),o=n-e.x,s=r-e.y,c=o*i-s*a,l=o*a+s*i,u=c-t.dx,d=l-t.dy,f=Math.cos(-t.rot),p=Math.sin(-t.rot);return{lx:u*f-d*p,ly:u*p+d*f}}var Fr=[];function Ir(e){let t=e.llm;return t?{list:t.colliders,extent:t.extent}:{list:Fr,extent:e.r}}function Lr(e,t,n,r){let{list:i,extent:a}=Ir(e);if(!i.length){let i=e.r+r;return(t-e.x)*(t-e.x)+(n-e.y)*(n-e.y)<i*i}let o=a+r;if((t-e.x)*(t-e.x)+(n-e.y)*(n-e.y)>o*o)return!1;for(let a of i){let{lx:i,ly:o}=Pr(e,a,t,n),s=a.boundR+r;if(!(i*i+o*o>s*s)&&Nr(a.verts,i,o,r))return!0}return!1}function Rr(e,t,n){let{list:r}=Ir(e),i={d2:1/0,x:e.x,y:e.y,nx:0,ny:0};if(!r.length){let r=Math.hypot(t-e.x,n-e.y)||1,i=(t-e.x)/r,a=(n-e.y)/r;return{x:e.x+i*e.r,y:e.y+a*e.r,nx:i,ny:a}}for(let a of r){let{lx:r,ly:o}=Pr(e,a,t,n),s=a.verts,c=s.length/2;for(let t=0,n=c-1;t<c;n=t++){let c=s[t*2],l=s[t*2+1],u=s[n*2],d=s[n*2+1],f=u-c,p=d-l,m=f*f+p*p||1,h=Math.max(0,Math.min(1,((r-c)*f+(o-l)*p)/m)),g=c+f*h,_=l+p*h,v=(g-r)*(g-r)+(_-o)*(_-o);if(v<i.d2){let t=Math.sqrt(m),n=p/t,r=-f/t;n*g+r*_<0&&(n=-n,r=-r);let o=e.rot+a.rot,s=Math.cos(o),c=Math.sin(o),l=Math.cos(e.rot),u=Math.sin(e.rot);i={d2:v,x:e.x+(a.dx*l-a.dy*u)+(g*s-_*c),y:e.y+(a.dx*u+a.dy*l)+(g*c+_*s),nx:n*s-r*c,ny:n*c+r*s}}}}return{x:i.x,y:i.y,nx:i.nx,ny:i.ny}}var zr=66,Br=900,Vr=3e3,Hr=900,Ur=16,Wr=1.6,Gr=520,Kr=3.5,qr=3.5,Jr=1,Yr=40,Xr=.25,Zr=3,Z=70,Qr=5,$r=2,ei=4,ti={large:ei,medium:ei/2,small:ei/4,tiny:ei/8,boss:ei},ni=8,ri=ei,ii={tiny:0,small:0,medium:3,large:6,boss:10},ai=60,oi=.1,si=.4,ci=3,li=3,ui=4,di=1.5,fi=Kr*.5,pi=.7,mi=.5,hi=2,gi=3,_i=.08,vi=8,yi=3,bi=3,xi=2.2,Si=.75,Ci=12,wi=2,Ti=45,Ei=.28,Di=null,Oi=null,ki=new Map;function Ai(){return Oi||=URL.createObjectURL(new Blob([Xt],{type:`text/javascript`})),Oi}function ji(e){if(e.bundleUrl)return e.bundleUrl;if(!e.bundle)return null;let t=ki.get(e.bundle);return t||(t=URL.createObjectURL(new Blob([e.bundle],{type:`text/javascript`})),ki.set(e.bundle,t)),t}function Mi(){return Di||=URL.createObjectURL(new Blob([Yt],{type:`text/javascript`})),Di}function Ni(){let e=30,t=30;for(let n=0;n<8;n++){let n=h(0,3);if(n===0?(e=m(30,d.W-30),t=30):n===1?(e=m(30,d.W-30),t=d.H-30):n===2?(e=30,t=m(30,d.H-30)):(e=d.W-30,t=m(30,d.H-30)),_(e,t,d.player.x,d.player.y)>9e4)break}return{x:e,y:t}}var Pi={shoot:!1,shootFrom:[],dash:!1,blink:!1,shield:!1,spawn:!1},Fi=90,Ii=2500,Li=150,Ri=40,zi=null,Bi=null,Vi=Promise.resolve(),Hi=``;function Ui(){zi&&=(zi.terminate(),null)}function Wi(e){return{ok:!1,reason:e,moved:0,pathLen:0,shots:0,fingerprint:null,aimAlign:0,used:Pi,stateTrace:null}}function Gi(e){return new Promise(t=>{if(!zi){zi=new Worker(Mi());let e=`${Math.random().toString(36).slice(2)}${Math.random().toString(36).slice(2)}`;Hi=e,zi.postMessage({type:`nonce`,nonce:e}),zi.onmessage=e=>{let t=e.data;if(t.type!==`fatal`&&t.type!==`simResult`||t.nonce!==Hi)return;let n=Bi;if(Bi=null,!n)return;if(t.type===`fatal`){Ui(),n(Wi(String(t.error??`crashed`).slice(0,140)));return}let r=t.moved??0,i=t.pathLen??0,a=t.spread??0;n(i<Li||a<Ri?{ok:!1,reason:`barely moved (path `+Math.round(i)+`px, never further than `+Math.round(a)+`px from spawn in 6s)`,moved:r,pathLen:i,shots:t.shots??0,fingerprint:t.fingerprint??null,aimAlign:t.aimAlign??0,used:t.used??Pi,stateTrace:t.stateTrace??null}:{ok:!0,reason:``,moved:r,pathLen:i,shots:t.shots??0,fingerprint:t.fingerprint??null,aimAlign:t.aimAlign??0,used:t.used??Pi,stateTrace:t.stateTrace??null})},zi.onerror=()=>{Ui();let e=Bi;Bi=null,e?.(Wi(`worker script error`))}}let n=setTimeout(()=>{Ui();let e=Bi;Bi=null,e?.(Wi(`sim timed out (infinite loop?)`))},Ii);Bi=e=>{clearTimeout(n),t(e)};let r=kr(Er(e));if(e.program)zi.postMessage({type:`sim-fst`,fstUrl:Ai(),spec:e.program,speed:e.speed,steps:Fi,parts:r});else{let i=ji(e);if(!i){clearTimeout(n),Bi=null,t(Wi(`missing brain bundle or FST program`));return}zi.postMessage({type:`sim-bundled`,url:i,speed:e.speed,steps:Fi,parts:r})}})}function Ki(e){let t=Vi.then(()=>Gi(e));return Vi=t.then(()=>void 0,()=>void 0),t}var qi=new Map,Ji=null;function Yi(){return Ji||=(async()=>{for(let e of wn()){if(e.enemyClass===`boss`)continue;let t=await Ki(e);t.fingerprint?qi.set(e.name,t.fingerprint):B(!1,`${e.name}: roster fingerprint failed (${t.reason})`)}})().catch(e=>{Ji=null,B(!1,`roster fingerprints failed: `+String(e).slice(0,100))}),Ji}function Xi(e,t){let n=[],r=e=>!t||U(e)===t;for(let t of wn()){let i=qi.get(t.name);i&&t.name!==e&&r(t)&&n.push({name:t.name,fingerprint:i})}for(let t of V())t.success&&t.fingerprint&&t.def.name!==e&&r(t.def)&&n.push({name:t.def.name,fingerprint:t.fingerprint});return n}function Zi(e){let t=Math.max(1,Math.round(e.symmetry??1)),n=Math.max(1,Math.round(e.sides/t)),r=e.irregularity??.25,i=Array.from({length:n},()=>{let e=Math.random()*2-1;return e<0?1+e*.65*r:1+e*r});if(e.mirror)for(let e=1;e<n;e++){let t=n-e;if(t>e){let n=(i[e]+i[t])/2;i[e]=n,i[t]=n}}return Array.from({length:e.sides},(e,t)=>i[t%n])}function Qi(e,t){let n=e.vertexScales??Zi(e),r=Er(e,void 0,0,n),i=jr(e,r,n),a={type:e.builtinType??`llm`,x:t.x,y:t.y,vx:0,vy:0,r:e.radius,hp:e.maxHp,maxHp:e.maxHp,speed:e.speed,points:e.points,color:e.color,sides:e.sides,rot:0,dead:!1,orbCd:0},o={worker:new Worker(Mi()),def:e,cmds:[],vertexScales:n,sections:r,extent:Mr(i),colliders:i,fireTime:0,evasiveTime:0,kbx:0,kby:0,ready:!1,lastAck:performance.now(),lastTickSent:0,bornPerf:performance.now(),bornAt:d.time,shootTimer:1.2,recorded:!1,dvx:0,dvy:0,dashDecay:Kr,dashTrail:0,dashCd:0,blinkCd:0,shieldCd:0,shieldUntil:0,spawnBank:ri,summoner:null,hitsSinceTick:0,blinkAt:0,blinkWindup:Jr,blinkTo:null,chargeStart:0,chargeUntil:0,charged:!1,chargedAt:0,fireBank:0,burst:null,fireCooldown:null,blockedVerbs:new Set,fireTokens:Jn[U(e)],idleTime:0,driftLogged:!1};if(a.llm=o,o.worker.onmessage=e=>{if(a.llm!==o)return;let t=e.data;if(t.type===`ready`)o.ready=!0,o.lastAck=performance.now();else if(t.type===`fatal`)xa(a,String(t.error??`unknown`).slice(0,140));else if(t.type===`ok`){o.lastAck=performance.now();let e=[],n=0;for(let r of $i(t.cmds))if(ea(o,r)&&(!o.link||r.c!==`acc`&&r.c!==`vel`&&r.c!==`dash`&&r.c!==`blink`)){if(r.c===`shoot`)o.shootTimer<=0&&n<6&&o.fireTokens>=1&&ya(a,r.angle,r.speed)&&(--o.fireTokens,n++);else if(r.c===`shootHeavy`)o.shootTimer<=0&&n<6&&o.fireTokens>=yi&&ya(a,r.angle,r.speed,void 0,!0)&&(o.fireTokens-=yi,n++);else if(r.c===`burst`){if(o.shootTimer<=0&&!o.burst&&n===0&&o.fireTokens>=1&&ya(a,r.angle,r.speed)){--o.fireTokens,n++;let e=g(Math.round(r.count),1,vi)-1;e>0&&(o.burst={angle:r.angle,left:e,next:d.time+_i,speed:r.speed})}}else if(r.c===`charge`)o.chargeUntil||(o.chargeStart=d.time,o.chargeUntil=d.time+g(r.seconds,si,ci),o.charged=!1);else if(r.c===`shootFrom`){if(o.shootTimer<=0&&n<6&&o.fireTokens>=1){let e=o.sections?.[r.idx];e&&ya(a,r.angle,r.speed,Or(a,e))&&(--o.fireTokens,n++)}}else if(r.c===`dash`){if(o.dashCd<=0){o.dashCd=Wr;let e=ca(o),t=g(r.power,.2,1)*(e?di:1);o.dvx+=Math.cos(r.angle)*Gr*t,o.dvy+=Math.sin(r.angle)*Gr*t,o.dashDecay=e?fi:Kr,o.dashTrail=e?pi:0,D(a.x,a.y,a.color,e?16:8,e?260:160,2,.35)}}else if(r.c===`blink`)o.blinkCd<=0&&!o.blinkTo&&na(a,r.x,r.y,ca(o)?mi:Jr);else if(r.c===`fireRate`)o.fireCooldown=g(r.seconds,Xr,Zr);else if(r.c===`shield`){if(o.shieldCd<=0){o.shieldCd=Qr;let e=$r*(ca(o)?hi:1);o.shieldUntil=d.time+g(r.seconds,.3,e),O(a.x,a.y,a.r*1.2)}}else if(r.c===`spawn`){let e=ca(o)?gi:0;for(let t=0;t<12&&pa(a);t++){let t=fa(r.name,a);if(e<=0&&o.spawnBank<t)break;let n=ua(r.name,a,a);if(!n)break;e>0?e--:o.spawnBank-=ti[U(n.llm.def)]}}else e.push(r)}n>0&&(o.shootTimer=Math.max(Xr,o.fireCooldown??o.def.attackCooldown)+(o.burst?o.burst.left*_i:0),F.enemyShoot(),ca(o)),o.cmds=e}},o.worker.onerror=()=>xa(a,`worker script error`),e.program)o.worker.postMessage({type:`init-fst`,fstUrl:Ai(),spec:e.program});else{let t=ji(e);t?o.worker.postMessage({type:`init-bundled`,url:t}):xa(a,`missing brain bundle or FST program`)}return a}function $i(e){if(!Array.isArray(e))return[];let t=[],n=e=>typeof e==`number`&&Number.isFinite(e);for(let r of e.slice(0,64)){if(!r||typeof r!=`object`)continue;let e=r;switch(e.c){case`acc`:n(e.ax)&&n(e.ay)&&t.push({c:`acc`,ax:e.ax,ay:e.ay});break;case`vel`:n(e.vx)&&n(e.vy)&&t.push({c:`vel`,vx:e.vx,vy:e.vy});break;case`shoot`:n(e.angle)&&t.push({c:`shoot`,angle:e.angle,...n(e.speed)?{speed:e.speed}:{}});break;case`shootFrom`:n(e.idx)&&n(e.angle)&&t.push({c:`shootFrom`,idx:Math.round(e.idx),angle:e.angle,...n(e.speed)?{speed:e.speed}:{}});break;case`shootHeavy`:n(e.angle)&&t.push({c:`shootHeavy`,angle:e.angle,...n(e.speed)?{speed:e.speed}:{}});break;case`burst`:n(e.angle)&&t.push({c:`burst`,angle:e.angle,count:n(e.count)?e.count:4,...n(e.speed)?{speed:e.speed}:{}});break;case`charge`:t.push({c:`charge`,seconds:n(e.seconds)?e.seconds:1});break;case`dash`:n(e.angle)&&t.push({c:`dash`,angle:e.angle,power:n(e.power)?e.power:1});break;case`blink`:n(e.x)&&n(e.y)&&t.push({c:`blink`,x:e.x,y:e.y});break;case`shield`:t.push({c:`shield`,seconds:n(e.seconds)?e.seconds:1});break;case`spawn`:t.push({c:`spawn`,name:typeof e.name==`string`?e.name.slice(0,40):``});break;case`fireRate`:n(e.seconds)&&t.push({c:`fireRate`,seconds:e.seconds})}}return t}function ea(e,t){let n=e.def.features??[],r=null;if(t.c===`shoot`||t.c===`shootHeavy`||t.c===`burst`)r=`fire`;else if(t.c===`shootFrom`){let n=e.sections?.[t.idx];r=n&&n.depth>0&&ir(n.ref)?null:`fire`}else t.c===`dash`||t.c===`blink`||t.c===`shield`?r=t.c:t.c===`spawn`&&(r=`summon`);return!r||n.includes(r)?!0:(e.blockedVerbs.has(r)||(e.blockedVerbs.add(r),B(!1,`${e.def.name}: ignored ${r} — not in its declared features`)),!1)}function ta(e,t,n){let r=(t-e)%p;return r>Math.PI&&(r-=p),r<-Math.PI&&(r+=p),e+g(r,-n,n)}function na(e,t,n,r){let i=e.llm,a=g(t,e.r,d.W-e.r),o=g(n,e.r,d.H-e.r),s=d.player,c=Math.hypot(a-s.x,o-s.y);if(c<Z){let t=c>.5?Math.atan2(o-s.y,a-s.x):m(0,p);a=g(s.x+Math.cos(t)*Z,e.r,d.W-e.r),o=g(s.y+Math.sin(t)*Z,e.r,d.H-e.r)}Math.hypot(a-s.x,o-s.y)>Math.hypot(e.x-s.x,e.y-s.y)+Yr&&(r*=.5),i.blinkCd=qr,i.blinkTo={x:a,y:o},i.blinkWindup=r,i.blinkAt=d.time+r,O(e.x,e.y,e.r*.8)}function ra(e){let t=e.llm,n=t.blinkTo;if(!n)return;t.blinkTo=null;let r={x:e.x,y:e.y};D(r.x,r.y,e.color,14,240,2.4,.4),d.lightningFx.push({x1:r.x,y1:r.y,x2:n.x,y2:n.y,life:.16,maxLife:.16}),e.x=n.x,e.y=n.y,t.chain&&Vn(e,n.x-r.x,n.y-r.y),e.vx=0,e.vy=0,t.dvx=0,t.dvy=0,t.kbx=0,t.kby=0,d.novas.push({x:e.x,y:e.y,R:e.r*2.6,life:.35,maxLife:.35,color:e.color}),O(e.x,e.y,e.r*1.4),F.dash()}function ia(e){return e.llm?.blinkTo??null}function aa(e){let t=e.llm;return t?.blinkTo?g(1-(t.blinkAt-d.time)/t.blinkWindup,0,1):0}function oa(e){let t=e.llm;return!t||!t.chargeUntil?0:t.charged?1:g((d.time-t.chargeStart)/(t.chargeUntil-t.chargeStart),0,.999)}function sa(e){let t=e.llm;return t?.charged?g(1-(d.time-t.chargedAt)/ui,0,1):1}function ca(e){let t=e.charged;return e.charged=!1,e.chargeStart=0,e.chargeUntil=0,e.fireBank=0,t}function la(e,t){let n=En(e),r={tiny:0,small:1,medium:2,large:3,boss:4},i=t.llm?r[U(t.llm.def)]:4,a=!!n?.snake&&n.enemyClass===`large`&&i===4;return(!n||n.enemyClass===`boss`||n.enemyClass===`large`&&!a||n.parts&&!a||r[U(n)]>=i)&&(n=An()),n}function ua(e,t,n=null){let r=la(e,t),i=m(0,p),a=t.r+r.radius+6,o={x:g(t.x+Math.cos(i)*a,r.radius,d.W-r.radius),y:g(t.y+Math.sin(i)*a,r.radius,d.H-r.radius)},s=ha(r,o,{x:Math.cos(i)*160,y:Math.sin(i)*160});return s.llm&&(s.llm.summoner=n),ga(s),Tn(r)&&qt(r),O(o.x,o.y,r.radius),s}function da(e){let t=0;for(let n of d.enemies)!n.dead&&n.llm?.summoner===e&&t++;return t}function fa(e,t){return ti[U(la(e,t))]}function pa(e){return!!e.llm&&da(e)<ii[U(e.llm.def)]&&d.enemies.length<ai}function ma(e){let t=e.llm;if(!t)return!1;if(t.shieldUntil>d.time)return!0;let n=t.link?.head;return!!n&&!n.dead&&!!n.llm&&n.llm.shieldUntil>d.time}function ha(e,t,n){let r=Qi(e,t??Ni());return n&&(r.vx=n.x,r.vy=n.y),e.toughness!==void 0&&e.enemyClass!==`boss`&&(r.maxHp=cr(e),r.hp=r.maxHp),d.enemies.push(r),on(r.maxHp),e.snake&&zn(r),r}function ga(e){if(e.llm?.def.toughness!==void 0||e.llm?.def.custom)return;let t=1+Math.min(d.wave,20)*.06;e.maxHp=Math.max(1,Math.round(e.maxHp*t)),e.hp=e.maxHp}function _a(e){let t=Qi(e,Ni());return ga(t),d.enemies.push(t),e.snake&&zn(t),qt(e),k(t.x,t.y-30,e.name,e.color,16,2),F.wave(),t}function va(e){let t=e.llm,n=d.player,r=[];for(let t of d.bullets){if(t.dead)continue;let n=_(t.x,t.y,e.x,e.y);n<67600&&r.push({x:t.x,y:t.y,vx:t.vx,vy:t.vy,d2:n})}r.sort((e,t)=>e.d2-t.d2);let i=[],a=t.def.name,o=0;for(let t of d.enemies){if(t===e||t.dead)continue;let n=_(t.x,t.y,e.x,e.y);if(n<16e4){let e=t.llm?.def.name??t.type.toUpperCase();e===a&&o++,i.push({x:t.x,y:t.y,vx:t.vx,vy:t.vy,name:e,r:t.r,d2:n})}}i.sort((e,t)=>e.d2-t.d2);let s=t.hitsSinceTick;return t.hitsSinceTick=0,{x:e.x,y:e.y,vx:e.vx,vy:e.vy,hp:e.hp,maxHp:e.maxHp,age:d.time-t.bornAt,time:d.time,wave:d.wave,canShoot:t.shootTimer<=0&&t.fireTokens>=1&&!t.burst,player:{x:n.x,y:n.y,vx:n.vx,vy:n.vy,hp:n.hp,maxHp:n.maxHp,alive:n.alive},arena:{w:d.W,h:d.H},threats:r.slice(0,8).map(({x:e,y:t,vx:n,vy:r})=>({x:e,y:t,vx:n,vy:r})),name:a,allies:i.slice(0,6).map(({x:e,y:t,vx:n,vy:r,name:i,r:a})=>({x:e,y:t,vx:n,vy:r,name:i,r:a})),nearby:i.length,kin:o,hitsTaken:s,canDash:t.dashCd<=0,canBlink:t.blinkCd<=0,canShield:t.shieldCd<=0,canSpawn:t.spawnBank>=ti.tiny&&pa(e),charge:oa(e),playerAngle:n.angle,parts:kr(t.sections),stats:{dps:$t(),kills:d.stats.waveKills},avgSpawnHp:sn(),upgradeCount:Object.keys(De).reduce((e,t)=>e+(d.owned[t]||0),0)}}function ya(e,t,n,r,i=!1){let a=e.llm,o=0;for(let t of d.eBullets)!t.dead&&t.owner===e&&o++;if(o>=Ur)return!1;let s=g(n??a.def.bulletSpeed,80,480)*(i?Si:1),c=g(a.def.bulletSize??5,2,10)*(i?xi:1),l=t+m(-.03,.03),u=r?.x??e.x,f=r?.y??e.y;return d.eBullets.push({x:u,y:f,vx:Math.cos(l)*s,vy:Math.sin(l)*s,life:5,r:c,owner:e,...i?{heavy:!0,hp:bi}:{},dead:!1}),O(u,f,i?16:8),!0}function ba(e,t){let n=e.llm;if(!n)return;if(n.link){let e=n.link.head;(e.dead||!e.llm?.chain)&&(n.link=void 0,n.bornAt=d.time)}let r=!!n.link,i=r?oi:1,a=performance.now();if(!n.ready&&a-n.bornPerf>Vr){xa(e,`init timeout`);return}if(n.ready&&a-n.lastAck>Br&&a-n.lastTickSent<=Br){xa(e,`tick timeout (possible infinite loop)`);return}n.ready&&a-n.lastTickSent>=zr&&(n.lastAck>=n.lastTickSent&&(n.lastAck=a),n.lastTickSent=a,n.worker.postMessage({type:`tick`,state:va(e)})),Ee()&&(n.fireTime+=t);{let r=e.r+12,i=e.x<=r||e.x>=d.W-r||e.y<=r||e.y>=d.H-r,a=d.player.x-e.x,o=d.player.y-e.y,s=Math.hypot(a,o)||1,c=Math.hypot(e.vx,e.vy),l=s>300&&c>20&&(e.vx*a+e.vy*o)/(s*c)<-.5;(i||l)&&(n.evasiveTime+=t)}n.shootTimer=Math.max(0,n.shootTimer-t*i),n.dashCd=Math.max(0,n.dashCd-t),n.blinkCd=Math.max(0,n.blinkCd-t);let o=Jn[U(n.def)];if(n.chargeUntil&&(n.fireBank=Math.min(o*li,o*(Math.min(d.time,n.chargeUntil)-n.chargeStart)),!n.charged&&d.time>=n.chargeUntil?(n.charged=!0,n.chargedAt=d.time,O(e.x,e.y,n.extent*1.4)):n.charged&&d.time-n.chargedAt>=ui&&(ca(n),D(e.x,e.y,e.color,10,90,1.5,.4)),Math.random()<t*30)){let t=m(0,p),r=n.extent*2.4,i=.3;d.particles.push({x:e.x+Math.cos(t)*r,y:e.y+Math.sin(t)*r,vx:-Math.cos(t)*r/i,vy:-Math.sin(t)*r/i,life:i,maxLife:i,color:e.color,s:1.6,drag:0})}let s=o+n.fireBank;for(n.fireTokens=Math.min(Math.max(s,n.fireTokens),n.fireTokens+o*t*i);n.burst&&d.time>=n.burst.next;)n.fireTokens>=1&&ya(e,n.burst.angle,n.burst.speed)?(--n.fireTokens,n.burst.left--,n.burst.next+=_i,n.burst.left<=0&&(n.burst=null)):n.burst=null;if(n.blinkTo){let r=Math.exp(-12*t);e.vx*=r,e.vy*=r,n.dvx*=r,n.dvy*=r,n.kbx*=r,n.kby*=r,n.cmds=n.cmds.filter(e=>e.c!==`acc`&&e.c!==`vel`),d.time>=n.blinkAt&&ra(e)}if(n.shieldCd=Math.max(0,n.shieldCd-t*i),n.spawnBank=Math.min(ni,n.spawnBank+t*i),r)return;for(let r of n.cmds)if(r.c===`acc`)e.vx+=g(r.ax,-1,1)*Hr*t,e.vy+=g(r.ay,-1,1)*Hr*t;else if(r.c===`vel`){let t=Math.min(1,e.speed/(Math.hypot(r.vx,r.vy)||1));e.vx=r.vx*t,e.vy=r.vy*t}if(d.time-n.bornAt>=.4){let n=Math.exp(-.6*t);e.vx*=n,e.vy*=n;let r=Math.hypot(e.vx,e.vy);r>e.speed&&(e.vx*=e.speed/r,e.vy*=e.speed/r)}e.x+=n.kbx*t,e.y+=n.kby*t;let c=Math.exp(-8*t);n.kbx*=c,n.kby*=c,e.x+=n.dvx*t,e.y+=n.dvy*t;let l=Math.exp(-n.dashDecay*t);if(n.dvx*=l,n.dvy*=l,n.dashTrail>0){n.dashTrail-=t;let r=Math.atan2(-n.dvy,-n.dvx);for(let t=0;t<2;t++){let t=r+m(-.4,.4),n=m(30,120),i=m(.2,.4);d.particles.push({x:e.x+m(-3,3),y:e.y+m(-3,3),vx:Math.cos(t)*n,vy:Math.sin(t)*n,life:i,maxLife:i,color:e.color,s:m(1.5,3),drag:3})}}if(e.x+=e.vx*t,e.y+=e.vy*t,d.time-n.bornAt>=.5&&!n.blinkTo&&(n.idleTime=Math.hypot(e.vx,e.vy)+Math.hypot(n.dvx,n.dvy)>Ci?0:n.idleTime+t,n.idleTime>=wi)){let r=d.W/2,i=d.H/2,a=r-e.x,o=i-e.y,s=Math.hypot(a,o)||1;s>Ei*Math.min(d.W,d.H)&&(e.x+=a/s*Ti*t,e.y+=o/s*Ti*t,n.driftLogged||(n.driftLogged=!0,B(null,`${n.def.name}: idle at the arena edge — drifting toward the center`,!0)))}(e.x<e.r&&e.vx<0||e.x>d.W-e.r&&e.vx>0)&&(e.vx*=-.6),(e.y<e.r&&e.vy<0||e.y>d.H-e.r&&e.vy>0)&&(e.vy*=-.6),n.chain&&Un(e,t),e.x=g(e.x,e.r,d.W-e.r),e.y=g(e.y,e.r,d.H-e.r);let u=n.def.facing??`spin`;u===`player`?e.rot=ta(e.rot,Math.atan2(d.player.y-e.y,d.player.x-e.x),8*t):u===`heading`?Math.hypot(e.vx,e.vy)>12&&(e.rot=ta(e.rot,Math.atan2(e.vy,e.vx),10*t)):e.rot+=t*2}function xa(e,t){if(!e.llm)return;let n=e.llm.def.name;e.llm.chain&&Hn(e),Sa(e,{failed:!0,reason:t}),e.dead=!0,B(!1,`${n} malfunctioned in the arena: ${t}`),D(e.x,e.y,`#ff5cf4`,20,300,3.5,.6),O(e.x,e.y,24),k(e.x,e.y-e.r-12,`MALFUNCTION`,`#ff5cf4`,14,1.2),F.boom(!1)}function Sa(e,t={}){let n=e.llm;if(n){if(e.llm=void 0,!n.recorded){n.recorded=!0;let e=d.time-n.bornAt,r=!t.failed;n.def.builtinType&&un(n.fireTime),Jt(n.def.name,{success:r,ageSeconds:e,reason:t.failed?t.reason??`unknown failure`:``,fireTime:n.fireTime,evasiveTime:n.evasiveTime})}n.worker.terminate()}}function Ca(){for(let e of d.enemies)e.llm&&Sa(e,{reason:`run ended`})}var wa=.75,Ta=.2;function Ea(e,t,n=!1){if(ma(e))return D(e.x,e.y,`#9ff7ff`,3,160,1.8,.2),!1;let r=t,i=n?[]:Wn(e).filter(e=>!e.dead);if(i.length){let e=Math.min(Ta*t,wa*t/i.length);for(let t of i)r-=e,Ea(t,e,!0),t.hp<=0&&!t.dead&&Aa(t,!0)}return Zt(Math.min(r,e.hp)),e.hp-=r,e.llm&&(e.llm.hitsSinceTick+=r),!0}function Da(e,t,n){let r=mn(e),i=ha(r,{x:t,y:n}),a=r.maxHp;return d.wave>=6&&e!==`splitter`&&e!==`mini`&&e!==`swarm`&&a++,d.wave>=9&&e===`splitter`&&a++,i.hp=a,i.maxHp=a,i.speed=r.speed+Math.min(d.wave,15)*5,i}var Oa=Ni;function ka(e,t,n){let r=null,i=n===void 0?1/0:n*n;for(let n of d.enemies){if(n.dead)continue;let a=_(e,t,n.x,n.y);a<i&&(i=a,r=n)}return r}function Aa(e,t,n){Qt();let r=e.llm?.def,i=e.llm?.sections??null;if(e.llm?.chain&&Hn(e),e.llm&&Sa(e,{reason:`killed in combat`}),e.dead=!0,D(e.x,e.y,e.color,14+Math.floor(e.r),e.r*12,e.r*.45,.7),D(e.x,e.y,`#ffffff`,6,e.r*10,2.5,.3),O(e.x,e.y,e.r*1.7),d.shake=Math.min(26,d.shake+(e.r>20?9:4)),F.boom(e.r>20),t){d.combo++,d.comboTimer=2.5,d.multiplier=Math.min(1+Math.floor(d.combo/4),9);let t=e.points*d.multiplier;d.score+=t,k(e.x,e.y-e.r,`+`+t,e.color,15),He(e.x,e.y)}let a=f(`shrapnel`);if(a&&!n){let t=a>=2?8:5;for(let n=0;n<t;n++){let t=m(0,p),n=m(300,440);d.bullets.push({x:e.x,y:e.y,vx:Math.cos(t)*n,vy:Math.sin(t)*n,life:.32,r:2.5,frag:!0,front:29,dead:!1})}}if(r&&i){let t=[];for(let n of i){if(n.depth!==1||!n.detach)continue;let r=Or(e,n),i=Math.atan2(r.y-e.y,r.x-e.x)||m(0,p),a=ha(n.detach,r,{x:Math.cos(i)*160,y:Math.sin(i)*160});ga(a),Tn(n.detach)&&qt(n.detach),t.push(a)}let n=Math.round(e.maxHp*.5),r=t.reduce((e,t)=>e+t.maxHp,0)||1;for(let e of t){let t=Math.round(n*e.maxHp/r);e.maxHp+=t,e.hp+=t}}if(r?.deathEffect===`ring`){let t=r.enemyClass??`medium`,n=t===`small`||t===`tiny`?3:8,i=Math.max(120,Math.min(r.bulletSpeed,300));for(let t=0;t<n;t++){let a=t/n*p+m(-.05,.05);d.eBullets.push({x:e.x,y:e.y,vx:Math.cos(a)*i,vy:Math.sin(a)*i,life:4,r:g(r.bulletSize??5,2,10),dead:!1})}O(e.x,e.y,e.r*2)}}var ja=.6;function Ma(e){if(!Ce())return ka(d.mouse.x,d.mouse.y);let t=null,n=1/0;for(let r of d.enemies){if(r.dead)continue;let i=_(e.x,e.y,r.x,r.y);if(i>=n)continue;let a=(Math.atan2(r.y-e.y,r.x-e.x)-e.angle)%p;a>Math.PI&&(a-=p),a<-Math.PI&&(a+=p),Math.abs(a)<=ja&&(n=i,t=r)}return t??ka(e.x,e.y)}function Na(e){let t={x:e.x+Math.cos(e.angle)*14,y:e.y+Math.sin(e.angle)*14,angle:e.angle+m(-.3,.3),speed:280,vx:0,vy:0,target:Ma(e),life:3,r:5,dead:!1};t.vx=Math.cos(t.angle)*t.speed,t.vy=Math.sin(t.angle)*t.speed,d.missiles.push(t),F.missileLaunch(),O(t.x,t.y,9)}function Pa(e,t){if(e.dead)return;e.dead=!0;let n=f(`missiles`),r=n>=3?110:90,i=n>=3?4:3;O(e.x,e.y,36),D(e.x,e.y,`#ff9d2d`,30,400,4.5,.6),D(e.x,e.y,`#ffd24d`,16,320,3,.4),D(e.x,e.y,`#ffffff`,10,300,3,.3),d.shake=Math.min(26,d.shake+6);let a=f(`shrapnel`);if(a){let t=a>=2?8:5;for(let n=0;n<t;n++){let r=e.angle+(n/(t-1)-.5)+m(-.04,.04),i=m(300,440);d.bullets.push({x:e.x,y:e.y,vx:Math.cos(r)*i,vy:Math.sin(r)*i,life:.32,r:2.5,frag:!0,front:29,dead:!1})}}F.missileBoom();for(let n of d.enemies.slice()){if(n.dead)continue;let a=_(n.x,n.y,e.x,e.y);if(a<(r+n.r)*(r+n.r)){Ea(n,i);let r=Math.sqrt(a)||1;n.vx+=(n.x-e.x)/r*260,n.vy+=(n.y-e.y)/r*260,n.hp<=0&&Aa(n,t)}}}function Fa(e,t){for(let n of d.missiles)if(!n.dead){if((!n.target||n.target.dead)&&(n.target=ka(n.x,n.y)),n.target){let t=Math.atan2(n.target.y-n.y,n.target.x-n.x)-n.angle;for(;t>Math.PI;)t-=p;for(;t<-Math.PI;)t+=p;let r=7*e;n.angle+=g(t,-r,r)}if(n.speed=Math.min(760,n.speed+950*e),n.vx=Math.cos(n.angle)*n.speed,n.vy=Math.sin(n.angle)*n.speed,n.x+=n.vx*e,n.y+=n.vy*e,n.life-=e,d.particles.length<800){let e=n.x-Math.cos(n.angle)*8,t=n.y-Math.sin(n.angle)*8;d.particles.push({x:e,y:t,vx:m(-25,25)-n.vx*.04,vy:m(-25,25)-n.vy*.04,life:m(.2,.45),maxLife:.45,color:Math.random()<.55?`#8f9aab`:`#c7ced9`,s:m(1.5,3),drag:2}),Math.random()<.5&&d.particles.push({x:e,y:t,vx:m(-40,40),vy:m(-40,40),life:m(.08,.18),maxLife:.18,color:Math.random()<.5?`#ff9d2d`:`#ffd24d`,s:m(1,2.4),drag:3})}for(let e of d.enemies){if(e.dead)continue;let r=e.r+6;if(_(n.x,n.y,e.x,e.y)<r*r){Pa(n,t);break}}!n.dead&&n.life<=0&&(n.x<-60||n.x>d.W+60||n.y<-60||n.y>d.H+60?n.dead=!0:Pa(n,t))}d.missiles=d.missiles.filter(e=>!e.dead)}var Ia=[0,.14,-.14,.07,-.07,.21,-.21],La=[[1,0,0,0,0,0,0],[1,1,1,0,0,0,0],[2,1,1,0,0,0,0],[2,1,1,1,1,0,0]],Ra=7;function za(e,t){let n=[...La[Math.max(0,Math.min(3,e))]??La[0]];if(t){let e=Math.max(...Ia.filter((e,t)=>n[t]>0).map(Math.abs)),t=Ia.map((e,t)=>[Math.abs(e),t]).filter(([t,r])=>t>e+1e-9&&n[r]===0).sort((e,t)=>e[0]-t[0]);if(t.length>=2){let e=t[0][0];for(let[r,i]of t)Math.abs(r-e)<1e-9&&(n[i]+=1)}else for(let e=0;e<2;e++){let e=Math.min(...n.filter(e=>e>0)),t=n.findIndex(t=>t===e);n[t]+=1}}let r=[];return n.forEach((e,t)=>{for(let n=0;n<e;n++)r.push({off:Ia[t],lateral:(n-(e-1)/2)*Ra})}),r}function Ba(e){let t=La[Math.max(0,Math.min(3,e))]??La[0];return Ia.filter((e,n)=>t[n]>0)}function Va(e){let t=f(`sentry`);for(d.turretAngle+=e*.7;d.turretFire.length<t;)d.turretFire.push(m(0,.9));for(;d.turretAim.length<t;)d.turretAim.push(0);for(let n=0;n<t;n++){let r=(d.turretFire[n]??0)-e;d.turretFire[n]=r;let i=d.turretAngle+n*p/t,a=d.player.x+Math.cos(i)*46,o=d.player.y+Math.sin(i)*46,s=d.player.alive?ka(a,o,840):null,c=s?Math.atan2(s.y-o,s.x-a):i;if(d.turretAim[n]=c,r<=0){if(s){d.turretFire[n]=1.15*(1-.2*f(`fire`));let e=a+Math.cos(c)*13,t=o+Math.sin(c)*13;for(let n of Ba(f(`spread`))){let r=c+n;d.turretBullets.push({x:e,y:t,vx:Math.cos(r)*400,vy:Math.sin(r)*400,life:3.4,r:4,front:44,pierce:!0,dead:!1})}O(e,t,6),F.turret()}else d.turretFire[n]=.3}}}function Ha(e){let t=f(`pdefense`);if(!t||!d.player.alive||(d.pdTimer-=e,d.pdTimer>0||!d.eBullets.length))return;let n=t>=2?240:170,r=t>=2?2:1;d.pdTimer=.22,d.eBullets.sort((e,t)=>_(e.x,e.y,d.player.x,d.player.y)-_(t.x,t.y,d.player.x,d.player.y));for(let e of d.eBullets){if(r<=0)break;e.dead||_(e.x,e.y,d.player.x,d.player.y)<n*n&&(e.hp=(e.hp??1)-1,e.hp<=0&&(e.dead=!0),r--,d.lightningFx.push({x1:d.player.x,y1:d.player.y,x2:e.x,y2:e.y,life:.12,maxLife:.12}),D(e.x,e.y,`#8ef7ff`,6,160,2,.3),O(e.x,e.y,6),F.pdef())}}function Ua(e){let t=f(`laser`);if(d.laserActive=!!(t&&d.player.alive&&Ee()),!d.laserActive||(d.laserTick-=e,d.laserTick>0))return;d.laserTick=[0,.09,.06,.045][t]??.09;let n=d.player.angle,r=Le(),i=[0,5,9,12][t]??5,a=d.player.x+Math.cos(n)*r,o=d.player.y+Math.sin(n)*r;for(let e of d.enemies.slice())e.dead||y(d.player.x,d.player.y,a,o,e.x,e.y)<e.r+i&&(Ea(e,1),e.vx+=Math.cos(n)*14,e.vy+=Math.sin(n)*14,D(e.x,e.y,Re(),2,140,1.8,.2),e.hp<=0&&Aa(e,!0),Za(e.x,e.y));for(let e of d.eBullets)!e.dead&&y(d.player.x,d.player.y,a,o,e.x,e.y)<e.r+i+2&&(e.hp=(e.hp??1)-1,e.hp<=0&&(e.dead=!0),D(e.x,e.y,Re(),3,120,1.5,.2))}var Wa=3,Ga=.55*Wa,Ka=[],Q={anchorR:80,seekRange:200,seekAccel:12e3,through:40,springWhileSeeking:.35,springK:90,damp:3,maxSpeed:1600,leash:230,parentCoupling:10};function qa(){Ka=[]}function Ja(e,t){let n=d.orbAngle+e*p/t;return{x:d.player.x+Math.cos(n)*Q.anchorR,y:d.player.y+Math.sin(n)*Q.anchorR}}function Ya(){let e=f(`orbs`),t=[];for(let n=0;n<e;n++){let r=Ka[n];t.push(r?{x:r.x,y:r.y,charge:r.charge}:{...Ja(n,e),charge:0})}return t}function Xa(e){let t=f(`orbs`);if(t&&d.player.alive){Ka.length>t&&(Ka.length=t),d.orbAngle+=e*1.7;for(let n=0;n<t;n++){let r=d.player,i=Ja(n,t),a=Ka[n];a||(a={x:i.x,y:i.y,vx:0,vy:0,charge:0},Ka[n]=a),a.charge=Math.min(1,a.charge+e/(Ga*(1-.2*f(`fire`))));let o=a.charge>=1;a.vx+=(r.vx-a.vx)*Q.parentCoupling*e,a.vy+=(r.vy-a.vy)*Q.parentCoupling*e;let s=o?ka(a.x,a.y,Q.seekRange):null;if(s){let t=s.x-a.x,n=s.y-a.y,r=Math.hypot(t,n)||1,i=t+t/r*Q.through,o=n+n/r*Q.through,c=Math.hypot(i,o)||1;a.vx+=i/c*Q.seekAccel*e,a.vy+=o/c*Q.seekAccel*e}let c=Q.springK*(s?Q.springWhileSeeking:1);a.vx+=(i.x-a.x)*c*e,a.vy+=(i.y-a.y)*c*e;let l=Math.exp(-Q.damp*e);a.vx*=l,a.vy*=l;let u=Math.hypot(a.vx,a.vy);u>Q.maxSpeed&&(a.vx*=Q.maxSpeed/u,a.vy*=Q.maxSpeed/u),a.x+=a.vx*e,a.y+=a.vy*e;let p=a.x-i.x,h=a.y-i.y,g=Math.hypot(p,h);if(g>Q.leash){a.x=i.x+p/g*Q.leash,a.y=i.y+h/g*Q.leash;let e=p/g,t=h/g,n=a.vx*e+a.vy*t;n>0&&(a.vx-=n*e,a.vy-=n*t)}if(Math.random()<e*(6+14*a.charge)&&d.particles.push({x:a.x,y:a.y,vx:m(-20,20),vy:m(-20,20),life:.3,maxLife:.3,color:`#4dffdb`,s:m(1,2)*(.5+.5*a.charge),drag:3}),o){for(let e of d.enemies.slice())if(!(e.dead||e.orbCd>0)&&_(e.x,e.y,a.x,a.y)<(e.r+11)*(e.r+11)){e.orbCd=.15,a.charge=0,Ea(e,Wa);let t=Math.hypot(e.x-a.x,e.y-a.y)||1;e.vx+=(e.x-a.x)/t*260,e.vy+=(e.y-a.y)/t*260,D(e.x,e.y,`#4dffdb`,12,260,2.6,.35),O(e.x,e.y,12),e.hp<=0&&Aa(e,!0),Za(e.x,e.y);break}}}}}function Za(e,t){let n=f(`chain`);if(!n||d.chainCd>0)return;let r=[];for(let n of d.enemies){if(n.dead)continue;let i=_(n.x,n.y,e,t);i<57600&&r.push([i,n])}if(!r.length)return;r.sort((e,t)=>e[0]-t[0]),d.chainCd=.15;let i=Math.min(r.length,n);for(let[,n]of r.slice(0,i))d.lightningFx.push({x1:e,y1:t,x2:n.x,y2:n.y,life:.14,maxLife:.14}),Ea(n,1),D(n.x,n.y,`#aaddff`,4,180,2,.25),n.hp<=0&&Aa(n,!0);F.chain()}function Qa(e,t,n,r,i){d.novas.push({x:e,y:t,R:n,life:.45,maxLife:.45,color:`#9ff7ff`});for(let a of d.enemies.slice()){if(a.dead)continue;let o=_(a.x,a.y,e,t);if(o<(n+a.r)*(n+a.r)){Ea(a,r);let n=Math.sqrt(o)||1;a.vx+=(a.x-e)/n*380,a.vy+=(a.y-t)/n*380,D(a.x,a.y,`#9ff7ff`,4,200,2,.3),a.hp<=0&&Aa(a,i)}}for(let r of d.eBullets)!r.dead&&_(r.x,r.y,e,t)<n*n&&(r.dead=!0,D(r.x,r.y,`#ff5cf4`,4,140,2,.25));d.shake=Math.min(26,d.shake+4),F.nova()}function $a(e){let t=f(`nova`);t&&d.player.alive&&(d.novaTimer-=e,d.novaTimer<=0&&(d.novaTimer=t>=2?4.5:6,Qa(d.player.x,d.player.y,200,2,!0)))}var eo=0,to=!1,no=1400,ro=.22,io=26,ao=.45,oo=2,so=[],co=new Set,lo=0,uo=0;function fo(){return so}function po(){so=[],co.clear()}function mo(e){let t={x1:lo,y1:uo,x2:e.x,y2:e.y,life:ao,maxLife:ao};so.push(t);for(let n of d.enemies.slice())if(!(n.dead||co.has(n)||ma(n))&&y(t.x1,t.y1,t.x2,t.y2,n.x,n.y)<io+n.r){co.add(n),Ea(n,oo);let t=Math.hypot(n.x-e.x,n.y-e.y)||1;n.vx+=(n.x-e.x)/t*260,n.vy+=(n.y-e.y)/t*260,D(n.x,n.y,`#19e6ff`,8,220,2.5,.35),n.hp<=0&&Aa(n,!0)}}var ho=140;function go(e){let t=d.player,n=0,r=0;if((d.keys.KeyW||d.keys.ArrowUp)&&--r,(d.keys.KeyS||d.keys.ArrowDown)&&(r+=1),(d.keys.KeyA||d.keys.ArrowLeft)&&--n,(d.keys.KeyD||d.keys.ArrowRight)&&(n+=1),n||r){let e=Math.hypot(n,r);n/=e,r/=e}else{let e=xe();n=e.x,r=e.y}t.thrusting=!!(n||r),t.vx+=n*2600*e,t.vy+=r*2600*e;let i=Math.exp(-3.4*e);t.vx*=i,t.vy*=i;let a=Math.hypot(t.vx,t.vy),o=eo>0?no:520;if(a>o&&(t.vx*=o/a,t.vy*=o/a),t.x+=t.vx*e,t.y+=t.vy*e,t.x<t.r&&(t.x=t.r,t.vx=Math.abs(t.vx)*.4),t.x>d.W-t.r&&(t.x=d.W-t.r,t.vx=-Math.abs(t.vx)*.4),t.y<t.r&&(t.y=t.r,t.vy=Math.abs(t.vy)*.4),t.y>d.H-t.r&&(t.y=d.H-t.r,t.vy=-Math.abs(t.vy)*.4),Ce()){let e=Se();d.mouse.x=t.x+e.x*ho,d.mouse.y=t.y+e.y*ho}t.angle=Math.atan2(d.mouse.y-t.y,d.mouse.x-t.x),t.invuln=Math.max(0,t.invuln-e),t.fireCd-=e,t.missileCd-=e,t.triple=Math.max(0,t.triple-e),t.rapid=Math.max(0,t.rapid-e),d.dashCd=Math.max(0,d.dashCd-e),eo=Math.max(0,eo-e);for(let t of so)t.life-=e;so.length&&so[0].life<=0&&(so=so.filter(e=>e.life>0)),f(`overdrive`)&&d.combo>=8?(d.overdrive<=0&&(k(t.x,t.y-30,`OVERDRIVE`,`#ff2d6f`,16,1),F.power()),d.overdrive=3):d.overdrive=Math.max(0,d.overdrive-e);let s=f(`regen`);s&&t.hp<t.maxHp?(d.regenTimer+=e,d.regenTimer>=(s>=2?11:18)&&(d.regenTimer=0,t.hp++,k(t.x,t.y-24,`+1 HULL`,`#5cff8f`,14,1))):d.regenTimer=0,f(`aegis`)&&!t.shield&&(t.shieldTimer+=e,t.shieldTimer>=Ne()&&(t.shieldTimer=0,t.shield=!0,D(t.x,t.y,`#4dc4ff`,14,200,2.5,.4),F.power()));let c=f(`missiles`);if(c&&t.missiles<Me()&&(t.missileRegenT+=e,t.missileRegenT>=([0,6,5,4][c]??6)&&(t.missileRegenT=0,t.missiles++)),(d.keys.ShiftLeft||d.keys.ShiftRight||Te(`lb`)||Te(`lt`))&&f(`dash`)&&d.dashCd<=0&&t.alive){d.dashCd=2.2;let e=n,i=r;!e&&!i&&(e=Math.cos(t.angle),i=Math.sin(t.angle)),t.vx=e*no,t.vy=i*no,t.invuln=Math.max(t.invuln,.35),co.clear(),lo=t.x,uo=t.y;for(let n=0;n<10;n++)d.particles.push({x:t.x+m(-6,6),y:t.y+m(-6,6),vx:-e*m(60,200),vy:-i*m(60,200),life:m(.15,.35),maxLife:.35,color:`#19e6ff`,s:m(1.5,3),drag:4});F.dash(),eo=ro,to=f(`nova`)>0}if(to&&eo<=0&&(to=!1,Qa(t.x,t.y,120,1,!0)),eo>0&&f(`dash`)>=2&&t.alive&&mo(t),lo=t.x,uo=t.y,eo>0&&Math.hypot(t.vx,t.vy)>1){let e=Math.atan2(t.vy,t.vx)+Math.PI,n=2+(Math.random()*2|0);for(let r=0;r<n;r++){let n=e+m(-.45,.45),r=m(40,160);d.particles.push({x:t.x+m(-4,4),y:t.y+m(-4,4),vx:Math.cos(n)*r,vy:Math.sin(n)*r,life:m(.25,.5),maxLife:.5,color:[`#19e6ff`,`#aef9ff`,`#ffffff`][h(0,2)]??`#19e6ff`,s:m(1.5,3.5),drag:m(2,4)})}}if(t.thrusting)for(let e=0;e<2;e++){let e=t.angle+Math.PI+m(-.35,.35);d.particles.push({x:t.x+Math.cos(e)*13,y:t.y+Math.sin(e)*13,vx:Math.cos(e)*m(60,150)+t.vx*.3,vy:Math.sin(e)*m(60,150)+t.vy*.3,life:m(.12,.28),maxLife:.28,color:[`#19e6ff`,`#aef9ff`,`#ffffff`][h(0,2)]??`#19e6ff`,s:m(1.5,3.5),drag:5})}if(Ee()&&t.fireCd<=0){let e=(t.rapid>0?.075:.15)*(1-.2*f(`fire`));d.overdrive>0&&(e*=.62),t.fireCd=Math.max(.045,e);let n=-Math.sin(t.angle),r=Math.cos(t.angle);for(let e of za(f(`spread`),t.triple>0)){let i=t.angle+e.off+m(-.015,.015);d.bullets.push({x:t.x+Math.cos(t.angle)*18+n*e.lateral,y:t.y+Math.sin(t.angle)*18+r*e.lateral,vx:Math.cos(i)*950,vy:Math.sin(i)*950,life:1,r:3.5,front:44,dead:!1})}t.vx-=Math.cos(t.angle)*16,t.vy-=Math.sin(t.angle)*16,d.reticleKick=4,O(t.x+Math.cos(t.angle)*19,t.y+Math.sin(t.angle)*19,7),F.shoot(),t.missiles>0&&t.missileCd<=0&&(t.missileCd=.5,t.missiles--,Na(t))}}function _o(e,t){let n=d.player;if(!n.alive||n.invuln>0)return;if(n.shield){n.shield=!1,n.invuln=1,n.shieldTimer=0,D(n.x,n.y,`#4dc4ff`,26,320,4,.5),O(n.x,n.y,30),d.shake=Math.min(26,d.shake+8),F.shieldBreak(),f(`nova`)&&Qa(n.x,n.y,180,2,!0);return}if(n.hp--,n.hp<=0&&f(`secondwind`)&&!d.secondWindUsed){d.secondWindUsed=!0,n.hp=1+f(`hull`),n.invuln=2.5,Qa(n.x,n.y,240,3,!0),D(n.x,n.y,`#ff9d2d`,40,420,4,.8),k(n.x,n.y-40,`PHOENIX CORE!`,`#ff9d2d`,22,1.6);return}n.invuln=1.6,d.redFlash=.45,d.shake=Math.min(30,d.shake+13);let r=n.x-e,i=n.y-t,a=Math.hypot(r,i)||1;n.vx+=r/a*380,n.vy+=i/a*380,D(n.x,n.y,`#ff2d6f`,18,300,4,.5),F.hurt(),n.hp<=0&&vo()}function vo(){let e=d.player;if(e.alive=!1,D(e.x,e.y,`#19e6ff`,60,520,5,1.1),D(e.x,e.y,`#ffffff`,30,380,3.5,.6),O(e.x,e.y,46),d.shake=30,F.over(),Ca(),d.newBest=d.score>d.high,d.newBest){d.high=d.score;try{localStorage.setItem(`neonvoid_high`,String(d.high))}catch{}}d.gameOverAt=d.time,d.state=`gameover`}function yo(e){for(let t of d.bullets)t.x+=t.vx*e,t.y+=t.vy*e,t.life-=e,(t.life<=0||t.x<-40||t.x>d.W+40||t.y<-40||t.y>d.H+40)&&(t.dead=!0);for(let t of d.eBullets)t.x+=t.vx*e,t.y+=t.vy*e,t.life-=e,(t.life<=0||t.x<-40||t.x>d.W+40||t.y<-40||t.y>d.H+40)&&(t.dead=!0);for(let t of d.turretBullets)t.x+=t.vx*e,t.y+=t.vy*e,t.life-=e,(t.life<=0||t.x<-40||t.x>d.W+40||t.y<-40||t.y>d.H+40)&&(t.dead=!0)}function bo(e){let t=d.player;for(let n of d.enemies)if(n.orbCd=Math.max(0,n.orbCd-e),ba(n,e),!n.dead&&t.alive&&t.invuln<=0&&Lr(n,t.x,t.y,t.r)){_o(n.x,n.y);let e=n.llm?.def.enemyClass;if(e===`large`||e===`boss`){let e=Math.sqrt(_(n.x,n.y,t.x,t.y))||1;n.llm&&(n.llm.kbx+=(n.x-t.x)/e*140,n.llm.kby+=(n.y-t.y)/e*140),Ea(n,1),n.hp<=0&&Aa(n,!1)}else Aa(n,!1)}for(let t=0;t<d.enemies.length;t++)for(let n=t+1;n<d.enemies.length;n++){let r=d.enemies[t],i=d.enemies[n];if(!r||!i||r.dead||i.dead||r.llm?.link||i.llm?.link)continue;let a=i.x-r.x,o=i.y-r.y,s=r.r+i.r,c=a*a+o*o;if(c>.01&&c<s*s){let t=Math.sqrt(c),n=(s-t)/s*160*e*8,l=a/t,u=o/t;r.vx-=l*n,r.vy-=u*n,i.vx+=l*n,i.vy+=u*n}}}function xo(){let e=(e,t)=>{let n=Math.hypot(e.vx,e.vy)||1,r=e.x+e.vx/n*(e.front??0),i=e.y+e.vy/n*(e.front??0);for(let n of d.enemies)if(!n.dead&&!(e.pierce&&e.hit?.includes(n))&&Lr(n,r,i,e.r)){if(ma(n)){let t=Rr(n,r,i),a=t.nx,o=t.ny,s=e.vx*a+e.vy*o;s<0&&(e.vx-=2*s*a,e.vy-=2*s*o);let c=8+e.r+2,l=t.x+a*c,u=t.y+o*c,d=Math.hypot(e.vx,e.vy)||1;e.x=l-e.vx/d*(e.front??0),e.y=u-e.vy/d*(e.front??0),D(l,u,`#9ff7ff`,4,200,2,.25),O(l,u,6);return}if(e.pierce?(e.hit??=[]).push(n):e.dead=!0,Ea(n,1),n.vx+=e.vx*t,n.vy+=e.vy*t,D(r,i,n.color,5,220,2.5,.3),n.hp<=0&&Aa(n,!0,e.frag),Za(r,i),!e.pierce)return}};for(let t of d.bullets)t.dead||e(t,.04);for(let t of d.turretBullets)t.dead||e(t,.05);let t=d.player;for(let e of d.eBullets){if(e.dead||!t.alive)continue;let n=e.r+t.r;_(e.x,e.y,t.x,t.y)<n*n&&(e.dead=!0,_o(e.x,e.y))}}function So(e){let t=d.player,n=[110,200,320][f(`magnet`)]??110;for(let r of d.powerups){if(r.life-=e,r.phase+=e*2.4,r.life<=0){r.dead=!0;continue}let i=_(r.x,r.y,t.x,t.y);if(i<n*n){let n=Math.sqrt(i)||1;r.x+=(t.x-r.x)/n*240*e,r.y+=(t.y-r.y)/n*240*e}i<(t.r+15)*(t.r+15)&&(r.dead=!0,Ue(r.type),k(r.x,r.y-18,Ve[r.type].name,Ve[r.type].c,15,1.1),F.power())}}function Co(e){for(let t of d.particles){if(t.life-=e,t.life<=0){t.dead=!0;continue}let n=Math.exp(-(t.drag||0)*e);t.vx*=n,t.vy*=n,t.x+=t.vx*e,t.y+=t.vy*e}d.particles=d.particles.filter(e=>!e.dead)}function wo(e){for(let t of d.floaters)t.y-=42*e,t.life-=e;d.floaters=d.floaters.filter(e=>e.life>0)}function To(e){for(let t of d.novas)t.life-=e;d.novas=d.novas.filter(e=>e.life>0);for(let t of d.lightningFx)t.life-=e;d.lightningFx=d.lightningFx.filter(e=>e.life>0)}var Eo=.16;function Do(e){return[e.straightness,Math.min(1.5,e.meanDist/250),Math.min(1.5,e.turning*2.5),Math.min(1,e.shots/30),Math.min(1,e.abilities/2)]}var Oo=[1.2,1,1,.8,.9];function ko(e,t){let n=Do(e),r=Do(t),i=0;for(let e=0;e<n.length;e++){let t=(n[e]-r[e])*Oo[e];i+=t*t}return Math.sqrt(i)/Math.sqrt(Oo.reduce((e,t)=>e+t*t,0))}function Ao(e,t){let n=null;for(let r of t){let t=ko(e,r.fingerprint);(!n||t<n.distance)&&(n={name:r.name,distance:t})}return n&&n.distance<Eo?n:null}function jo(e){return`${e.straightness>.7?`beelines`:e.straightness>.35?`weaves in`:`circles/hovers`} at ${e.meanDist<150?`close range`:e.meanDist<300?`mid range`:`long range`}, ${e.shots===0?`no fire`:e.shots<15?`light fire`:`heavy fire`}${e.abilities?`, uses abilities`:``}`}var Mo=(e,t)=>e+Math.floor(Math.random()*(t-e+1));function No(){return{children:[]}}function Po(e,t){return{children:Array.from({length:e},t)}}function Fo(e){if(e===`large`){let e=Mo(1,4),t=Math.random()<.45?Mo(0,e-1):-1;return{children:Array.from({length:e},(e,n)=>n===t?Po(Mo(2,3),No):No())}}let t=Mo(2,4),n=Mo(0,t-1),r=Math.random()<.35?(n+1)%t:-1;return{children:Array.from({length:t},(e,t)=>t===n?Po(Mo(2,3),No):t===r?Po(2,()=>Math.random()<.5?Po(2,No):No()):No())}}function Io(e){return`(`+e.children.map(Io).sort().join(``)+`)`}function Lo(e){return{children:(e??[]).map(e=>Lo(e.parts))}}function Ro(e,t,n){let r=[`TINY`,`SMALL`,`MEDIUM`,`LARGE`,`BOSS`],i=(e===`boss`?4:3)-t;if(n){let e=Math.max(2,i);return e===2?`MEDIUM`:`${r[e]} or MEDIUM`}return i<=0?`TINY`:`TINY..${r[i]}`}function zo(e,t,n,r,i){let a=[];return e.children.forEach((o,s)=>{let c=s===e.children.length-1,l=c?`└─ `:`├─ `,u=o.children.length>0,d=o.children.some(e=>e.children.length>0)?`LARGE`:Ro(i,r+1,u),f=u?`node with ${o.children.length} children (a ${d} design as hub + its own parts)`:`leaf (a ${d} design)`;a.push(t+l+n(r,s)+`: `+f),a.push(...zo(o,t+(c?`   `:`│  `),n,r+1,i))}),a}function Bo(e,t){if(t){let t=e=>e.children.length?`?@?(${e.children.map(t).join(`, `)})`:`?@?`;return e.children.map(t).join(`, `)}let n=e=>e.children.length?`{"ref": "?", "mount": "?", "parts": [${e.children.map(n).join(`, `)}]}`:`{"ref": "?", "mount": "?"}`;return`[${e.children.map(n).join(`, `)}]`}function Vo(e,t,n=!1){return[`BODY PLAN (required — the parts tree must match this shape exactly):`,`root: your core polygon (sides/radius from the spawn call)`,...zo(e,``,(e,t)=>`${`ABCD`[e]??`X`}${t+1}`,0,t),`Fill this skeleton, replacing every "?" (mount: an edge index, cornerK, spikeK, tipK, or a group all / corners / spikes / tips; distinct within a node):`,n?`parts: ${Bo(e,!0)}   (text form: REF@MOUNT, children in parentheses)`:`parts: ${Bo(e,!1)}`,`A leaf is any existing design. A node is an existing design used as the hub with the listed children glued onto ITS edges; when the body shatters the node breaks off as that design carrying its children, and they shatter again later.`].join(`
`)}function Ho(e,t,n=!1){let r=Lo(e);return Io(r)===Io(t)?Uo(e??[])||null:`the parts tree does not match the BODY PLAN. Required: ${Wo(t)}. You sent: ${Wo(r)}. `+(n?`Fill exactly this: ${Bo(t,!0)} (children in parentheses make a node).`:`A node is a part with its own "parts" array; match the tree exactly.`)}function Uo(e){let t=new Set,n={all:`edge`,corners:`corner`,tips:`tip`,spikes:`spike`},r=e=>n[e]?n[e]:e.startsWith(`corner`)?`corner`:e.startsWith(`tip`)?`tip`:e.startsWith(`spike`)?`spike`:`edge`,i=new Set;for(let a of e){let e=String(a.mount).toLowerCase();if(t.has(e)&&!n[e])return`two parts share mount ${e} — give each part in a node a distinct position`;if(t.add(e),i.add(r(e)),a.parts){let e=Uo(a.parts);if(e)return e}}return null}function Wo(e){let t=e=>e.children.length?`node(${e.children.map(t).join(`,`)})`:`leaf`;return`${e.children.length} parts: ${e.children.map(t).join(`, `)}`}function Go(){return 1}function Ko(){return 1}var qo=[],Jo=null;function Yo(e){qo.push(e)}function Xo(e){Jo=e}function Zo(){return qo.shift()??null}function Qo(){let e=Jo;return Jo=null,e}function $o(){return qo.length}function es(){return Jo!==null}function ts(){return qo.map(e=>e.def)}var ns=`// Copyright 2026 The Google AI Edge Authors. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// ==============================================================================

// Bullet-pattern library — import into any brain module.
//
// Every helper returns an ARRAY OF ANGLES in radians. Fire them yourself:
//   import { cone, ring, aimed } from '/lib/patterns.js';
//   const base = Math.atan2(s.player.y - s.y, s.player.x - s.x);
//   for (const a of cone(base, 5, 0.7)) api.shoot(a);
//
// The engine fires at most 6 bullets per tick (a "volley") — keep counts
// <= 6 for a single volley or spread them across ticks with s.canShoot.

const TAU = Math.PI * 2;

/**
 * \`count\` angles evenly spread across \`spread\` radians, centered on \`base\`.
 * cone(aimAtPlayer, 5, 0.7) -> a 0.7-rad fan of 5 shots.
 */
export function cone(base, count, spread = 0.7) {
  const out = [];
  for (let i = 0; i < count; i++) {
    const t = count === 1 ? 0 : i / (count - 1) - 0.5;
    out.push(base + t * spread);
  }
  return out;
}

/**
 * \`count\` angles evenly spaced around the full circle.
 * ring(8) -> 8 shots, one every 45 degrees.
 */
export function ring(count, base = 0) {
  const out = [];
  for (let i = 0; i < count; i++) out.push(base + (i * TAU) / count);
  return out;
}

/** Alias of ring — a star of \`count\` points. */
export function star(count, base = 0) {
  return ring(count, base);
}

/** Angle from (x, y) toward the player. */
export function aimed(x, y, s) {
  return Math.atan2(s.player.y - y, s.player.x - x);
}

/** \`count\` angles fanned around the direction to the player. */
export function fanAt(s, count, spread = 0.5) {
  const base = Math.atan2(s.player.y - s.y, s.player.x - s.x);
  return cone(base, count, spread);
}
`,rs=`// Copyright 2026 The Google AI Edge Authors. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// ==============================================================================

// Steering library — composable movement primitives for enemy brains.
//
// Every primitive returns a steering vector {x, y} (roughly unit length).
// Blend several with weights, then drive:
//   import { toPlayer, orbit, dodge, blend, drive } from '/lib/steer.js';
//   drive(api, blend([orbit(s, 220), 1], [dodge(s), 2]));
//
// Primitives never call the api themselves, so they can be mixed freely.

/** Distance from this enemy to the player. */
export function dist(s) {
  return Math.hypot(s.player.x - s.x, s.player.y - s.y);
}

/** Angle (radians) from this enemy toward a point. */
export function angleTo(s, tx, ty) {
  return Math.atan2(ty - s.y, tx - s.x);
}

/** Unit vector from this enemy toward a point. */
export function seek(s, tx, ty) {
  const dx = tx - s.x, dy = ty - s.y;
  const d = Math.hypot(dx, dy) || 1;
  return { x: dx / d, y: dy / d };
}

/** Unit vector away from a point. */
export function flee(s, tx, ty) {
  const v = seek(s, tx, ty);
  return { x: -v.x, y: -v.y };
}

/** Straight at the player. */
export function toPlayer(s) {
  return seek(s, s.player.x, s.player.y);
}

/**
 * Circle the player at \`radius\`. dir = 1 (clockwise) or -1. \`gain\` sets how
 * hard it corrects toward the ring; the tangent component is always 1.
 */
export function orbit(s, radius, dir = 1, gain = 1.5) {
  const v = toPlayer(s);
  const d = dist(s);
  const radial = ((d - radius) / Math.max(40, radius)) * gain; // + = too far, pull in
  return { x: v.x * radial - v.y * dir, y: v.y * radial + v.x * dir };
}

/** Radial push to stay between \`min\` and \`max\` px from the player (0 inside the band). */
export function holdBand(s, min, max) {
  const d = dist(s);
  const v = toPlayer(s);
  const k = d > max ? 1 : d < min ? -1 : 0;
  return { x: v.x * k, y: v.y * k };
}

/** Sideways relative to the player: dir = 1 or -1. */
export function strafe(s, dir = 1) {
  const v = toPlayer(s);
  return { x: -v.y * dir, y: v.x * dir };
}

/**
 * Away from nearby player bullets (s.threats), weighted by closeness.
 * Returns {0,0} when nothing is inside \`radius\`.
 */
export function dodge(s, radius = 90, weight = 1.5) {
  let x = 0, y = 0;
  for (let i = 0; i < s.threats.length; i++) {
    const t = s.threats[i];
    const ox = s.x - t.x, oy = s.y - t.y;
    const d = Math.hypot(ox, oy) || 1;
    if (d < radius) {
      const w = (1 - d / radius) * weight;
      x += (ox / d) * w;
      y += (oy / d) * w;
    }
  }
  return { x, y };
}

/** A slowly rotating heading — pass a per-instance \`seed\` so each drifts differently. */
export function wander(s, seed = 0, rate = 0.7) {
  const a = seed + Math.sin(s.time * rate + seed) * 2.5 + s.time * 0.3;
  return { x: Math.cos(a), y: Math.sin(a) };
}

/** Push back from the arena walls inside \`margin\` px. */
export function stayInArena(s, margin = 60) {
  let x = 0, y = 0;
  if (s.x < margin) x += 1 - s.x / margin;
  if (s.x > s.arena.w - margin) x -= 1 - (s.arena.w - s.x) / margin;
  if (s.y < margin) y += 1 - s.y / margin;
  if (s.y > s.arena.h - margin) y -= 1 - (s.arena.h - s.y) / margin;
  return { x, y };
}

/** Toward the middle of the arena — where a waiting design should wait. */
export function toCenter(s) {
  return seek(s, s.arena.w / 2, s.arena.h / 2);
}

/** True once inside the central zone (28% of the shorter arena side from the middle). */
export function nearCenter(s) {
  return Math.hypot(s.x - s.arena.w / 2, s.y - s.arena.h / 2) < 0.28 * Math.min(s.arena.w, s.arena.h);
}

/** Toward where the player will be, given this enemy's \`speed\` stat. */
export function intercept(s, speed) {
  const d = dist(s);
  const t = Math.min(1.5, d / Math.max(40, speed));
  return seek(s, s.player.x + s.player.vx * t, s.player.y + s.player.vy * t);
}

/** Keep a gap from allies: away from any ally closer than \`spacing\`. */
export function separate(s, spacing = 40) {
  let x = 0, y = 0;
  for (let i = 0; i < s.allies.length; i++) {
    const a = s.allies[i];
    const ox = s.x - a.x, oy = s.y - a.y;
    const d = Math.hypot(ox, oy) || 1;
    if (d < spacing) {
      x += (ox / d) * (1 - d / spacing);
      y += (oy / d) * (1 - d / spacing);
    }
  }
  return { x, y };
}

/**
 * Boids: fly as a flock with the nearby allies (s.allies, or a filtered
 * list such as kin(s)) — keep \`spacing\` apart, match their heading, drift
 * toward their center, and turn away from the arena walls. {0,0} with no allies, so blend it with
 * something (a seek, a wander) to give the flock a purpose:
 * blend([flock(s, 48, kin(s)), 1], [toPlayer(s), 0.6]).
 */
export function flock(s, spacing = 48, allies = s.allies) {
  let sx = 0, sy = 0, ax = 0, ay = 0, cx = 0, cy = 0, n = 0;
  for (let i = 0; i < allies.length; i++) {
    const a = allies[i];
    const ox = s.x - a.x, oy = s.y - a.y;
    const d = Math.hypot(ox, oy) || 1;
    n++;
    if (d < spacing) {
      const w = 1 - d / spacing;
      sx += (ox / d) * w;
      sy += (oy / d) * w;
    }
    const sp = Math.hypot(a.vx, a.vy);
    if (sp > 1) {
      ax += a.vx / sp;
      ay += a.vy / sp;
    }
    cx += a.x;
    cy += a.y;
  }
  if (!n) return { x: 0, y: 0 };
  // clamped, not normalized: a settled flock (everything spaced, drifting
  // together) should steer gently, so blending it with a seek still moves.
  // A flock turns away from the arena walls on its own, so cohesion never
  // piles it up along an edge
  const wall = stayInArena(s, 90);
  const x = sx * 1.6 + (ax / n) * 1 + seek(s, cx / n, cy / n).x * 0.8 + wall.x * 1.5;
  const y = sy * 1.6 + (ay / n) * 1 + seek(s, cx / n, cy / n).y * 0.8 + wall.y * 1.5;
  const m = Math.hypot(x, y);
  return m > 1 ? { x: x / m, y: y / m } : { x, y };
}

/** The allies of this body's own design (same name). */
export function kin(s) {
  return s.allies.filter((a) => a.name === s.name);
}

/** Toward a slot beside the nearest ally (formation flying); {0,0} with no allies. */
export function escort(s, side = 1, gap = 46) {
  const a = s.allies[0];
  if (!a) return { x: 0, y: 0 };
  const sp = Math.hypot(a.vx, a.vy);
  const hx = sp > 1 ? a.vx / sp : 1, hy = sp > 1 ? a.vy / sp : 0;
  return seek(s, a.x - hy * gap * side, a.y + hx * gap * side);
}

/** Weighted sum of [vector, weight] pairs (a bare vector counts as weight 1), normalized to unit length. */
export function blend(...pairs) {
  let x = 0, y = 0;
  for (let i = 0; i < pairs.length; i++) {
    const p = pairs[i];
    if (!p) continue;
    const v = Array.isArray(p) ? p[0] : p;
    const w = Array.isArray(p) && p[1] !== undefined ? p[1] : 1;
    if (!v || typeof v.x !== 'number' || typeof v.y !== 'number') continue;
    x += v.x * w;
    y += v.y * w;
  }
  const m = Math.hypot(x, y);
  return m > 1e-6 ? { x: x / m, y: y / m } : { x: 0, y: 0 };
}

/** Feed a steering vector to api.acc, scaled by \`power\` (0-1). */
export function drive(api, v, power = 1) {
  api.acc(v.x * power, v.y * power);
}
`,is=`// Copyright 2026 The Google AI Edge Authors. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// ==============================================================================

// Tiny state machine for phased behavior — lurk, then lunge, then retreat.
//
//   import { machine } from '/lib/fsm.js';
//   const brain = machine({
//     lurk:   { update(s, api, m) { ...; if (m.elapsed(s) > 2) return 'lunge'; } },
//     lunge:  { enter(s, m) { api-free setup }, update(s, api, m) { ...; return 'lurk'; } },
//   }, 'lurk');
//   export function update(s, api) { brain.update(s, api); }
//
// A state's update returns the name of the next state (or nothing to stay).
// m.elapsed(s) is seconds in the current state; m.state is its name.

export function machine(states, initial) {
  const m = {
    state: initial,
    enteredAt: null,
    elapsed(s) {
      return m.enteredAt === null ? 0 : s.time - m.enteredAt;
    },
    go(name, s) {
      if (!states[name]) return;
      m.state = name;
      m.enteredAt = s.time;
      if (states[name].enter) states[name].enter(s, m);
    },
    update(s, api) {
      if (m.enteredAt === null) m.go(initial, s);
      const cur = states[m.state];
      const next = cur && cur.update ? cur.update(s, api, m) : undefined;
      if (typeof next === 'string' && next !== m.state) m.go(next, s);
    },
  };
  return m;
}

/** Alternate between two states on a fixed period: phase(s, 4) -> true for 2s, false for 2s. */
export function phase(s, period, duty = 0.5) {
  return (s.time % period) / period < duty;
}
`,as=`// Copyright 2026 The Google AI Edge Authors. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// ==============================================================================

// Aiming helpers — angles and firing, built on /lib/patterns.js.
//
//   import { lead, fire } from '/lib/aim.js';
//   import { cone } from '/lib/patterns.js';
//   if (s.canShoot) fire(api, cone(lead(s, 300), 3, 0.5));

/** Angle straight at the player from (fromX, fromY) — defaults to this enemy. */
export function atPlayer(s, fromX = s.x, fromY = s.y) {
  return Math.atan2(s.player.y - fromY, s.player.x - fromX);
}

/**
 * Predictive angle: where the player will be when a bullet of
 * \`bulletSpeed\` arrives. Two refinement passes are plenty.
 */
export function lead(s, bulletSpeed, fromX = s.x, fromY = s.y) {
  let tx = s.player.x, ty = s.player.y;
  for (let i = 0; i < 2; i++) {
    const t = Math.hypot(tx - fromX, ty - fromY) / Math.max(60, bulletSpeed);
    tx = s.player.x + s.player.vx * t;
    ty = s.player.y + s.player.vy * t;
  }
  return Math.atan2(ty - fromY, tx - fromX);
}

/** A sweeping angle that advances with time: spiral(s, 4) turns 4 rad/s. */
export function spiral(s, rate = 4, offset = 0) {
  return s.time * rate + offset;
}

/** Angle away from the player (for backshots while retreating). */
export function awayFromPlayer(s) {
  return atPlayer(s) + Math.PI;
}

/** Fire every angle in \`angles\` from the body center. */
export function fire(api, angles, speed) {
  for (let i = 0; i < angles.length; i++) api.shoot(angles[i], speed);
}

/** Fire every angle in \`angles\` from composite part \`i\`. */
export function fireFrom(api, i, angles, speed) {
  for (let k = 0; k < angles.length; k++) api.shootFrom(i, angles[k], speed);
}

/** Indices of composite parts that are turrets: squares whose own design fires (shootFrom on them is free). */
export function turrets(s) {
  const out = [];
  for (let i = 0; i < s.parts.length; i++) {
    const p = s.parts[i];
    if (p.sides === 4 && p.fires !== false) out.push(p.i);
  }
  return out;
}
`,os=`// Copyright 2026 The Google AI Edge Authors. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// ==============================================================================

// Timing helpers built on s.time / s.age (no setTimeout in a brain).
//
//   import { every, cooldown, pulse } from '/lib/timers.js';
//   const volley = every(1.5);          // module level: one per instance
//   export function update(s, api) {
//     if (volley(s)) { ...fires once every 1.5s... }
//     if (pulse(s, 4)) { ...true for the first half of every 4s... }
//   }

/** Returns a function that is true once every \`seconds\` (first at \`offset\`). */
export function every(seconds, offset = 0) {
  let next = null;
  return (s) => {
    if (next === null) next = s.time + offset;
    if (s.time >= next) {
      next += seconds;
      if (next < s.time) next = s.time + seconds; // skipped ticks: resync
      return true;
    }
    return false;
  };
}

/** True once this instance is older than \`seconds\`. */
export function after(seconds) {
  return (s) => s.age >= seconds;
}

/** Square wave on game time: true for the first \`duty\` fraction of each \`period\`. */
export function pulse(s, period, duty = 0.5) {
  return (s.time % period) / period < duty;
}

/** Manual cooldown: cd.ready(s) to test, cd.use(s) to start it. */
export function cooldown(seconds) {
  let readyAt = -Infinity;
  return {
    ready: (s) => s.time >= readyAt,
    use: (s) => {
      readyAt = s.time + seconds;
    },
    remaining: (s) => Math.max(0, readyAt - s.time),
  };
}
`,ss=`// Copyright 2026 The Google AI Edge Authors. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// ==============================================================================

// Behavior sequences — a small behavior-tree grammar for phased brains.
//
// A STEP is { update(s, api, ctx) -> true when finished }. Compose steps
// with sequence/loop/parallel/select, drive one with run():
//
//   import { run, loop, sequence, wait, dashAtPlayer, burst, doFor, until, select } from '/lib/behave.js';
//   import { orbit, drive } from '/lib/steer.js';
//   const brain = run(loop(
//     doFor(2.5, (s, api) => drive(api, orbit(s, 220))),   // circle for 2.5 s
//     dashAtPlayer(1),                                     // then lunge
//     burst(3, 0.25),                                      // three quick shots
//     wait(0.8),                                           // breathe
//   ));
//   export function update(s, api) { brain.update(s, api); }
//
// "Fire faster when hurt": api.setFireRate(0.25 + 1.2 * (s.hp / s.maxHp)).
// "Change modes": select([(s) => s.hp < s.maxHp / 2, ragePhase], [() => true, calmPhase]).
// Steps keep their own timers via ctx.time (game seconds) and s.age.

/** Drive a step (usually a loop) from update(); restarts it if it finishes. */
export function run(step) {
  let started = false;
  return {
    update(s, api) {
      const ctx = { time: s.time };
      if (!started) {
        started = true;
        if (step.start) step.start(s, api, ctx);
      }
      if (step.update(s, api, ctx)) {
        started = false;
      }
    },
  };
}

/** Run steps one after another; finished when the last one finishes. */
export function sequence(...steps) {
  let i = 0;
  let entered = false;
  return {
    start() {
      i = 0;
      entered = false;
    },
    update(s, api, ctx) {
      while (i < steps.length) {
        const step = steps[i];
        if (!entered) {
          entered = true;
          if (step.start) step.start(s, api, ctx);
        }
        if (!step.update(s, api, ctx)) return false;
        entered = false;
        i++;
      }
      i = 0;
      return true;
    },
  };
}

/** A sequence that restarts forever. */
export function loop(...steps) {
  const seq = sequence(...steps);
  return {
    start(s, api, ctx) {
      seq.start(s, api, ctx);
    },
    update(s, api, ctx) {
      if (seq.update(s, api, ctx)) seq.start(s, api, ctx);
      return false;
    },
  };
}

/** Run every step each tick; finished when all have finished. */
export function parallel(...steps) {
  let done = [];
  return {
    start(s, api, ctx) {
      done = steps.map(() => false);
      for (const st of steps) if (st.start) st.start(s, api, ctx);
    },
    update(s, api, ctx) {
      if (!done.length) done = steps.map(() => false);
      let all = true;
      for (let k = 0; k < steps.length; k++) {
        if (!done[k]) done[k] = !!steps[k].update(s, api, ctx);
        all = all && done[k];
      }
      return all;
    },
  };
}

/** Pick the first branch whose predicate holds when entered: select([pred, step], ...). */
export function select(...branches) {
  let active = null;
  const node = {
    start(s, api, ctx) {
      active = null;
      for (const [pred, step] of branches) {
        if (pred(s)) {
          active = step;
          if (step.start) step.start(s, api, ctx);
          break;
        }
      }
    },
    update(s, api, ctx) {
      if (!active) {
        node.start(s, api, ctx);
        if (!active) return true;
      }
      return !!active.update(s, api, ctx);
    },
  };
  return node;
}

/** Do nothing for \`seconds\`. */
export function wait(seconds) {
  let endAt = null;
  return {
    start(s) {
      endAt = s.time + seconds;
    },
    update(s) {
      if (endAt === null) endAt = s.time + seconds;
      return s.time >= endAt;
    },
  };
}

/** Run fn(s, api) every tick for \`seconds\`. */
export function doFor(seconds, fn) {
  const w = wait(seconds);
  return {
    start(s) {
      w.start(s);
    },
    update(s, api, ctx) {
      fn(s, api, ctx);
      return w.update(s);
    },
  };
}

/** Run fn(s, api) every tick until pred(s) holds. */
export function until(pred, fn) {
  return {
    update(s, api, ctx) {
      if (pred(s)) return true;
      if (fn) fn(s, api, ctx);
      return false;
    },
  };
}

/** Run fn(s, api) exactly once, then finish. */
export function once(fn) {
  return {
    update(s, api, ctx) {
      fn(s, api, ctx);
      return true;
    },
  };
}

/** Dash straight at the player (waits for the dash cooldown first). */
export function dashAtPlayer(power = 1) {
  return {
    update(s, api) {
      if (!s.canDash) return false;
      api.dash(api.aimAtPlayer(), power);
      return true;
    },
  };
}

/** Dash away from the player (retreat). */
export function dashAway(power = 1) {
  return {
    update(s, api) {
      if (!s.canDash) return false;
      api.dash(api.aimAtPlayer() + Math.PI, power);
      return true;
    },
  };
}

/**
 * Fire \`count\` volleys at the player, one per firing opportunity, \`spread\`
 * radians wide (0 = single shots). Finishes after the last volley.
 */
export function burst(count, spread = 0, shotsPerVolley = 1) {
  let fired = 0;
  return {
    start() {
      fired = 0;
    },
    update(s, api) {
      if (!s.canShoot) return false;
      const base = api.aimAtPlayer();
      for (let k = 0; k < shotsPerVolley; k++) {
        const t = shotsPerVolley === 1 ? 0 : k / (shotsPerVolley - 1) - 0.5;
        api.shoot(base + t * spread);
      }
      fired++;
      return fired >= count;
    },
  };
}

/** Blink to a point beside the player (waits for the blink cooldown). */
export function blinkBesidePlayer(distance = 160) {
  return {
    update(s, api) {
      if (!s.canBlink) return false;
      const a = Math.random() * Math.PI * 2;
      api.blink(s.player.x + Math.cos(a) * distance, s.player.y + Math.sin(a) * distance);
      return true;
    },
  };
}

/** Raise a shield for \`seconds\` (waits for the shield cooldown). */
export function shieldFor(seconds = 1) {
  return {
    update(s, api) {
      if (!s.canShield) return false;
      api.shield(seconds);
      return true;
    },
  };
}
`,cs=`// Copyright 2026 The Google AI Edge Authors. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// ==============================================================================

// FST interpreter — runs a declarative behavior program (a chain of states
// with movement, fire, entry actions and transitions) as an enemy brain.
// The director's "FST" style has the model describe an enemy in this small
// language instead of writing JavaScript; the engine turns the spec into
// \`import { runFst } from '/lib/fst.js'; export const update = runFst(SPEC)\`.
//
// SPEC = { start: "name", states: [ { name, move, fire?, enter?, next } ] }
//   move:  { kind, ...args }  kinds: seek | flee | intercept | orbit | band |
//          strafe | wander | center | hold | bounce | escort | boids
//          args: radius (orbit), min/max (band), dir (1|-1, orbit/band/strafe),
//          weave (0-1 sine sway), dodge (true: sidestep bullets), power (0.2-1),
//          spacing and kin true (boids: flock only with its own design)
//   moves: [ move, move ]  optional: several moves averaged (boids + seek =
//          a flock that drifts toward the player)
//   fire:  { kind, ...args }  kinds: none | aimed | lead | ring | fan | spiral |
//          backshot | turrets | burst | heavy
//          args: count (ring/fan/burst), spread (fan, radians),
//          rate (spiral, rad/s), range (only fire within this distance),
//          every (seconds between volleys via api.setFireRate)
//          burst: \`count\` shots down one line in quick succession (api.burst);
//          heavy: one big slow shot that point defense must zap three times
//          (api.shootHeavy, costs 3 fire tokens — charge first)
//   enter: [ { action, ...args } ]  once, on entering the state:
//          dash {toward: player|away|center, power} | blink {to: beside|away|center}
//          (a blink away from the player lands in half the wind-up)
//          | shield {seconds} | spawn {name} | fireRate {seconds}
//          | charge {seconds}: a visible wind-up that banks fire (the next
//          volley may exceed the class cap) and boosts the next ability
//   next:  [ { when, goto } ]  evaluated in order every tick (goto the same
//          state re-enters it: enter actions run again, the timer resets —
//          how a state repeats a spawn or dash every N seconds); \`when\` is one of
//          dist<N  dist>N  hp<F  hp>F  playerHp<F  playerHp>F  allies<N
//          allies>N (enemies within 400 px)  kin<N  kin>N (same design within
//          400 px — a swarm that attacks once enough of it has gathered)
//          wave<N  wave>N  after:S  watched  unwatched  hit
//          threatened (a player bullet within 120 px)  charged (the charge is
//          full)  nearCenter  farFromCenter  canDash  canBlink  canShield
//          canSpawn  chance:P (per-tick probability)  always
//          A state that charges (enter charge) leaves only through its
//          \`charged\` transition while the charge is in progress or waiting:
//          the only way out of a charging state is to finish charging.
import {
  toPlayer, flee, intercept, orbit, holdBand, strafe, wander, toCenter, nearCenter,
  dodge, blend, drive, dist, escort, flock, kin,
} from '/lib/steer.js';
import { cone, ring } from '/lib/patterns.js';
import { spiral, turrets, fireFrom } from '/lib/aim.js';

const TAU = Math.PI * 2;

function parseWhen(when) {
  const w = String(when).trim();
  let m;
  // numeric senses compared with < > <= >= = ; hp and playerHp read a
  // fraction of max when the number is 1 or less, hit points above that
  // "dist<200 && !threatened" / "hit || watched": all of / any of several
  if (w.includes('||') || w.includes('&&')) {
    const any = w.includes('||');
    const tests = w.split(any ? /\\s*\\|\\|\\s*/ : /\\s*&&\\s*/).map((p) => parseWhen(p));
    if (tests.some((t) => !t)) return null;
    return any ? (s, ctx) => tests.some((t) => t(s, ctx)) : (s, ctx) => tests.every((t) => t(s, ctx));
  }
  // "!threatened" / "not hit": the negation of any condition
  if ((m = /^(?:!|not\\s+)\\s*(.+)$/i.exec(w))) {
    const inner = parseWhen(m[1].trim());
    return inner ? (s, ctx) => !inner(s, ctx) : null;
  }
  if ((m = /^(dist|hp|playerHp|allies|kin|wave)\\s*(<=|>=|<|>|==|=)\\s*(\\d+(?:\\.\\d+)?)$/i.exec(w))) {
    const key = m[1].toLowerCase();
    const op = m[2];
    const n = +m[3];
    const read = SENSES[key];
    const cmp = op === '<' ? (v) => v < n : op === '>' ? (v) => v > n : op === '<=' ? (v) => v <= n : op === '>=' ? (v) => v >= n : (v) => v === n;
    return (s) => cmp(read(s, n));
  }
  if ((m = /^after\\s*:\\s*(\\d+(?:\\.\\d+)?)$/.exec(w))) { const t = +m[1]; return (s, ctx) => s.time - ctx.enteredAt >= t; }
  if ((m = /^chance\\s*:\\s*(\\d+(?:\\.\\d+)?)$/.exec(w))) { const p = +m[1]; return () => Math.random() < p; }
  switch (w) {
    case 'watched': return (s) => watched(s);
    case 'unwatched': return (s) => !watched(s);
    case 'hit': return (s) => s.hitsTaken > 0;
    case 'threatened': return (s) => threatened(s);
    case 'charged': return (s) => s.charge >= 1;
    case 'nearCenter': return (s) => nearCenter(s);
    case 'farFromCenter': return (s) => !nearCenter(s);
    case 'canDash': return (s) => s.canDash;
    case 'canBlink': return (s) => s.canBlink;
    case 'canShield': return (s) => s.canShield;
    case 'canSpawn': return (s) => s.canSpawn;
    case 'always': return () => true;
    default: return null;
  }
}

/** Enemies within 400 px: the uncapped count when the engine sends one, else the ally list. */
function nearby(s) {
  return typeof s.nearby === 'number' ? s.nearby : s.allies.length;
}

/** What each numeric condition reads (n is the number it is compared with, for the hp fraction rule). */
const SENSES = {
  dist: (s) => dist(s),
  hp: (s, n) => (n > 1 ? s.hp : s.hp / s.maxHp),
  playerhp: (s, n) => (n > 1 ? s.player.hp : s.player.hp / s.player.maxHp),
  allies: (s) => nearby(s),
  kin: (s) => s.kin || 0,
  wave: (s) => s.wave,
};

/** Is a player bullet within 120 px? */
function threatened(s) {
  for (let i = 0; i < s.threats.length; i++) {
    const t = s.threats[i];
    if (Math.hypot(t.x - s.x, t.y - s.y) < 120) return true;
  }
  return false;
}

/** Is the player's nose within ~35 degrees of pointing at this body? */
function watched(s) {
  const toMe = Math.atan2(s.y - s.player.y, s.x - s.player.x);
  let d = (s.playerAngle - toMe) % TAU;
  if (d > Math.PI) d -= TAU;
  if (d < -Math.PI) d += TAU;
  return Math.abs(d) < 0.6;
}

function moveVector(s, mv, ctx) {
  const dir = mv.dir === -1 ? -1 : 1;
  let v;
  switch (mv.kind) {
    case 'seek': v = toPlayer(s); break;
    case 'flee': v = flee(s, s.player.x, s.player.y); break;
    case 'intercept': v = intercept(s, mv.speed || 150); break;
    case 'orbit': v = orbit(s, mv.radius || 220, dir); break;
    case 'band': v = blend([holdBand(s, mv.min || 240, mv.max || 320), 1], [strafe(s, dir), 0.8]); break;
    case 'strafe': v = strafe(s, dir); break;
    case 'wander': v = wander(s, ctx.seed); break;
    case 'center': v = nearCenter(s) ? { x: 0, y: 0 } : toCenter(s); break;
    case 'escort': v = s.allies.length ? escort(s, dir) : toPlayer(s); break;
    case 'boids': {
      // flock with the allies in range; alone, it wanders (a lone boid
      // sitting still would be a dud at the arena edge)
      const f = flock(s, mv.spacing || 48, mv.kin ? kin(s) : s.allies);
      v = f.x || f.y ? f : wander(s, ctx.seed);
      break;
    }
    case 'bounce': {
      // straight line, reflecting off the arena walls like a billiard ball
      if (s.x < 30 && Math.cos(ctx.heading) < 0) ctx.heading = Math.PI - ctx.heading;
      if (s.x > s.arena.w - 30 && Math.cos(ctx.heading) > 0) ctx.heading = Math.PI - ctx.heading;
      if (s.y < 30 && Math.sin(ctx.heading) < 0) ctx.heading = -ctx.heading;
      if (s.y > s.arena.h - 30 && Math.sin(ctx.heading) > 0) ctx.heading = -ctx.heading;
      v = { x: Math.cos(ctx.heading), y: Math.sin(ctx.heading) };
      break;
    }
    case 'hold':
    default:
      v = { x: 0, y: 0 };
  }
  if (mv.weave) {
    const w = Math.sin(s.time * 3 + ctx.seed) * Math.min(1, mv.weave);
    v = { x: v.x - v.y * w, y: v.y + v.x * w };
  }
  if (mv.dodge) v = blend([v, 1], [dodge(s, 90, 1.5), 1.2]);
  return v;
}

function fireVolley(s, api, fr) {
  if (!fr || fr.kind === 'none' || !s.canShoot || !s.player.alive) return;
  if (fr.range && dist(s) > fr.range) return;
  const at = api.aimAtPlayer(fr.kind === 'lead' ? fr.lead || 300 : 0);
  switch (fr.kind) {
    case 'aimed':
    case 'lead': api.shoot(at); break;
    case 'ring': for (const a of ring(fr.count || 6)) api.shoot(a); break;
    case 'fan': for (const a of cone(at, fr.count || 3, fr.spread || 0.5)) api.shoot(a); break;
    case 'spiral': api.shoot(spiral(s, fr.rate || 4)); break;
    case 'backshot': api.shoot(at + Math.PI); break;
    case 'burst': api.burst(at, fr.count || 4); break;
    case 'heavy': api.shootHeavy(at); break;
    case 'turrets': {
      const guns = turrets(s).filter((i) => i !== 0);
      for (const i of guns) {
        const p = s.parts[i];
        fireFrom(api, i, [api.aimAtPlayer(0, s.x + p.dx, s.y + p.dy)]);
      }
      break;
    }
    default: break;
  }
}

function runEnter(s, api, actions) {
  for (const a of actions || []) {
    switch (a.action) {
      case 'dash': {
        const at = api.aimAtPlayer();
        const angle = a.toward === 'away' ? at + Math.PI : a.toward === 'center' ? Math.atan2(s.arena.h / 2 - s.y, s.arena.w / 2 - s.x) : at;
        api.dash(angle, a.power || 1);
        break;
      }
      case 'blink': {
        let x, y;
        if (a.to === 'center') { x = s.arena.w / 2; y = s.arena.h / 2; }
        else if (a.to === 'away') { const at = api.aimAtPlayer() + Math.PI; x = s.x + Math.cos(at) * 320; y = s.y + Math.sin(at) * 320; }
        else { const ang = Math.random() * TAU; x = s.player.x + Math.cos(ang) * (a.distance || 160); y = s.player.y + Math.sin(ang) * (a.distance || 160); }
        api.blink(x, y);
        break;
      }
      case 'shield': api.shield(a.seconds || 1); break;
      case 'charge': api.charge(a.seconds || 1); break;
      case 'spawn': api.spawn(a.name || ''); break;
      case 'fireRate': api.setFireRate(a.seconds || 1); break;
      default: break;
    }
  }
}

/** Build a brain update(s, api) from a spec. Per-instance state lives in the closure. */
export function runFst(spec) {
  const states = new Map();
  for (const st of spec.states || []) states.set(st.name, st);
  const compiled = new Map();
  for (const st of states.values()) {
    compiled.set(st.name, (st.next || []).map((t) => ({ test: parseWhen(t.when) || (() => false), goto: t.goto, when: String(t.when).trim() })));
  }
  const ctx = { current: spec.start, enteredAt: null, seed: Math.random() * TAU, heading: Math.random() * TAU, fresh: true };
  // trace: seconds spent per state and the order of transitions, read by
  // the dry run so a failure can say which state the body was stuck in
  const trace = { time: {}, path: [], last: null };
  const update = function update(s, api) {
    let st = states.get(ctx.current) || states.values().next().value;
    if (!st) return;
    if (trace.last !== null) trace.time[ctx.current] = (trace.time[ctx.current] || 0) + (s.time - trace.last);
    trace.last = s.time;
    if (!trace.path.length || trace.path[trace.path.length - 1] !== ctx.current) trace.path.push(ctx.current);
    if (ctx.fresh) {
      ctx.fresh = false;
      ctx.enteredAt = s.time;
      if (st.fire && st.fire.every) api.setFireRate(st.fire.every);
      runEnter(s, api, st.enter);
    }
    // transitions first, so a state can hand off before acting. A state
    // that started a charge leaves only through \`charged\` until the charge
    // is spent (finishing it is the only way out)
    const locked = s.charge > 0 && charges(st);
    for (const t of compiled.get(st.name) || []) {
      if (locked && t.when !== 'charged') continue;
      if (t.test(s, ctx) && states.has(t.goto)) {
        // a transition to the state itself re-enters it: the timer resets
        // and the enter actions run again ("next after:2 -> nest" in nest
        // spawns every two seconds)
        ctx.current = t.goto;
        ctx.enteredAt = s.time;
        st = states.get(t.goto);
        if (st.fire && st.fire.every) api.setFireRate(st.fire.every);
        runEnter(s, api, st.enter);
        break;
      }
    }
    const mvs = movesOf(st);
    let v;
    let power = 0;
    if (mvs.length === 1) {
      v = moveVector(s, mvs[0], ctx);
      power = mvs[0].power || 1;
    } else {
      // several moves: the average of their steering, at their mean power
      v = blend(...mvs.map((m) => [moveVector(s, m, ctx), 1]));
      for (const m of mvs) power += (m.power || 1) / mvs.length;
    }
    drive(api, v, power);
    fireVolley(s, api, st.fire);
  };
  update.trace = trace;
  update.moves = Object.fromEntries([...states.values()].map((st) => [st.name, movesOf(st).map((m) => m.kind).join('+')]));
  return update;
}

/** Does this state start a charge on entry? */
function charges(st) {
  return (st.enter || []).some((a) => a.action === 'charge');
}

/** The move list of a state: \`moves\` when given, else the single \`move\`. */
function movesOf(st) {
  if (Array.isArray(st.moves) && st.moves.length) return st.moves;
  return [st.move || { kind: 'hold' }];
}

/** Kinds and condition words the validator accepts (kept next to the interpreter). */
export const FST_MOVES = ['seek', 'flee', 'intercept', 'orbit', 'band', 'strafe', 'wander', 'center', 'hold', 'bounce', 'escort', 'boids'];
export const FST_FIRES = ['none', 'aimed', 'lead', 'ring', 'fan', 'spiral', 'backshot', 'turrets', 'burst', 'heavy'];
export const FST_ACTIONS = ['dash', 'blink', 'shield', 'spawn', 'fireRate', 'charge'];
export const FST_WHEN = ['dist<N', 'dist>N', 'hp<F', 'hp>F', 'playerHp<F', 'playerHp>F', 'allies<N', 'allies>N', 'kin<N', 'kin>N', 'wave<N', 'wave>N', 'after:S', 'chance:P', 'watched', 'unwatched', 'hit', 'threatened', 'charged', 'nearCenter', 'farFromCenter', 'canDash', 'canBlink', 'canShield', 'canSpawn', 'always'];
`,ls=new Map;function us(e,t){ls.set(e,t)}function ds(e){return ls.get(e)??null}function fs(){return[...ls.entries()].sort((e,t)=>e[0].localeCompare(t[0])).map(([e,t])=>({path:e,bytes:t.length}))}var ps=[...fn,xn,Sn];for(let e of ps)us(`/enemies/${e.name.toLowerCase()}.js`,e.code);var ms={"/lib/steer.js":rs,"/lib/fsm.js":is,"/lib/aim.js":as,"/lib/timers.js":os,"/lib/behave.js":ss,"/lib/fst.js":cs,"/lib/patterns.js":ns};for(let[e,t]of Object.entries(ms))us(e,t);var hs=`neonvoid_local_model`,gs={e4b:{id:`e4b`,label:`Gemma 4 E4B`,url:`https://huggingface.co/litert-community/gemma-4-E4B-it-litert-lm/resolve/main/gemma-4-E4B-it-web.litertlm`,bytes:0xb0f84000,thinking:!0,constrainedDecoding:!1},"26b":{id:`26b`,label:`Gemma 4 26B A4B`,url:`https://huggingface.co/litert-community/gemma-4-26B-A4B-it-litert-lm/resolve/main/gemma-4-26B-A4B-it-gpu.litertlm`,bytes:0x3acf34000,thinking:!1,constrainedDecoding:!1}},_s=(()=>{try{return localStorage.getItem(hs)===`26b`?`26b`:`e4b`}catch{return`e4b`}})();function vs(){return gs[_s]}function ys(e){_s=e;try{localStorage.setItem(hs,e)}catch{}}function bs(){return d.modelChosen&&(d.llmPhase===`ready`||d.llmPhase===`error`||d.llmPhase===`idle`)}var xs=[`auto`,`on`,`off`],Ss=`neonvoid_think_local`,Cs=(()=>{try{let e=localStorage.getItem(Ss);return e===`on`||e===`auto`?e:`off`}catch{return`off`}})(),ws=new Set;function Ts(e){return ws.add(e),()=>void ws.delete(e)}function Es(){Cs=xs[(xs.indexOf(Cs)+1)%xs.length];try{localStorage.setItem(Ss,Cs)}catch{}for(let e of ws)e()}function Ds(){return Cs===`auto`?vs().thinking:Cs===`on`}function Os(){return Cs===`auto`?`AUTO (${vs().thinking?`ON`:`OFF`})`:Cs.toUpperCase()}var ks=[{id:`e4b`,title:`GEMMA 4 E4B`,blurb:`on-device · 3 GB · quick to load`},{id:`26b`,title:`GEMMA 4 26B A4B`,blurb:`on-device · 16 GB · much smarter, same decode speed`}];function As(){return ks}function js(){return _s}var Ms={dist:`dist`,playerdist:`dist`,distance:`dist`,range:`dist`,hp:`hp`,health:`hp`,playerhp:`playerHp`,allies:`allies`,kin:`kin`,wave:`wave`},Ns={watched:`watched`,unwatched:`unwatched`,hit:`hit`,threatened:`threatened`,charged:`charged`,nearcenter:`nearCenter`,farfromcenter:`farFromCenter`,candash:`canDash`,canblink:`canBlink`,canshield:`canShield`,canspawn:`canSpawn`,always:`always`},Ps=class extends SyntaxError{constructor(e,t,n,r){super(e),this.expected=t,this.found=n,this.location=r,this.name=`SyntaxError`}format(e){let t=`Error: `+this.message;if(this.location){let n=null,r=e.find(e=>e.source===this.location.source);r&&(n=r.text.split(/\r\n|\n|\r/g));let i=this.location.start,a=this.location.source&&typeof this.location.source.offset==`function`?this.location.source.offset(i):i,o=this.location.source+`:`+a.line+`:`+a.column;if(n){let e=this.location.end,r=``.padEnd(a.line.toString().length,` `),s=n[i.line-1],c=(i.line===e.line?e.column:s.length+1)-i.column||1;t+=`
 --> `+o+`
`+r+` |
`+a.line+` | `+s+`
`+r+` | `+``.padEnd(i.column-1,` `)+``.padEnd(c,`^`)}else t+=`
 at `+o}return t}static buildMessage(e,t){function n(e){return e.codePointAt(0).toString(16).toUpperCase()}let r=Object.prototype.hasOwnProperty.call(RegExp.prototype,`unicode`)?RegExp(`[\\p{C}\\p{Mn}\\p{Mc}]`,`gu`):null;function i(e){return r?e.replace(r,e=>`\\u{`+n(e)+`}`):e}function a(e,t){return i(e.replace(t,`\\$&`).replace(/\0/g,`\\0`).replace(/\t/g,`\\t`).replace(/\n/g,`\\n`).replace(/\r/g,`\\r`).replace(/[\x00-\x0F]/g,e=>`\\x0`+n(e)).replace(/[\x10-\x1F\x7F-\x9F]/g,e=>`\\x`+n(e)))}function o(e){return a(e,/[\\"]/g)}function s(e){return a(e,/[\\\]^-]/g)}let c={literal(e){return`"`+o(e.text)+`"`},class(e){let t=e.parts.map(e=>Array.isArray(e)?s(e[0])+`-`+s(e[1]):s(e));return`[`+(e.inverted?`^`:``)+t.join(``)+`]`+(e.unicode?`u`:``)},any(){return`any character`},end(){return`end of input`},other(e){return e.description}};function l(e){return c[e.type](e)}function u(e){let t=e.map(l);if(t.sort(),t.length>0){let e=1;for(let n=1;n<t.length;n++)t[n-1]!==t[n]&&(t[e]=t[n],e++);t.length=e}switch(t.length){case 1:return t[0];case 2:return t[0]+` or `+t[1];default:return t.slice(0,-1).join(`, `)+`, or `+t[t.length-1]}}function d(e){return e?`"`+o(e)+`"`:`end of input`}return`Expected `+u(e)+` but `+d(t)+` found.`}};function Fs(e,t){t=t===void 0?{}:t;let n={},r=t.grammarSource,i={Program:yr},a=yr,o=`start`,s=`charge`,c=`dash`,l=`move`,u=`fire`,d=`api.`,f=`enter`,p=`next`,m=`goto`,h=`player`,g=`facing`,_=Y(`a comment (# ...)`),v=J(`#`,!1),y=pr([`\r`,`
`],!0,!1,!1),b=Y(`a start line (start NAME)`),x=J(`start`,!0),S=J(`:`,!1),C=J(`;`,!1),ee=Y(`a state line (NAME: move KIND ... | fire KIND ... | enter ACTION ... | next COND -> NAME)`),w=Y(`a continuation line (a clause, optionally after |)`),te=J(`|`,!1),T=Y(`a clause starting with move, fire, enter or next`),ne=J(`seek`,!0),E=J(`flee`,!0),D=J(`intercept`,!0),O=J(`orbit`,!0),k=J(`band`,!0),A=J(`strafe`,!0),j=J(`wander`,!0),M=J(`center`,!0),N=J(`hold`,!0),P=J(`bounce`,!0),re=J(`escort`,!0),F=J(`boids`,!0),I=J(`chase`,!0),ie=J(`hunt`,!0),ae=J(`approach`,!0),oe=J(`pursue`,!0),se=J(`retreat`,!0),ce=J(`circle`,!0),le=J(`drift`,!0),L=J(`roam`,!0),ue=J(`patrol`,!0),de=J(`zigzag`,!0),fe=J(`zig`,!0),pe=J(`weave`,!0),me=J(`dodge`,!0),he=J(`cross`,!0),ge=J(`charge`,!0),_e=J(`lunge`,!0),ve=J(`swarm`,!0),ye=J(`flock`,!0),be=J(`idle`,!0),xe=J(`wait`,!0),Se=J(`stop`,!0),Ce=J(`calm`,!0),we=J(`aggressive`,!0),R=J(`attack`,!0),Te=J(`evade`,!0),Ee=J(`guard`,!0),De=J(`kite`,!0),Oe=J(`dash`,!0),ke=J(`aimed`,!0),Ae=J(`lead`,!0),je=J(`ring`,!0),Me=J(`fan`,!0),Ne=J(`spiral`,!0),Pe=J(`backshot`,!0),Fe=J(`turrets`,!0),Ie=J(`burst`,!0),Le=J(`heavy`,!0),Re=J(`blink`,!0),ze=J(`shield`,!0),Be=J(`spawn`,!0),Ve=J(`fireRate`,!0),He=pr([[`A`,`Z`],[`a`,`z`],[`0`,`9`],`_`,`-`],!1,!1,!1),Ue=J(`move`,!0),We=J(`fire`,!0),Ge=J(`api.`,!0),Ke=J(`enter`,!0),qe=J(`next`,!0),Je=J(`goto`,!0),Ye=J(`to`,!0),Xe=J(`when`,!0),Ze=J(`if`,!0),Qe=J(`on`,!0),z=J(`transition`,!0),$e=Y(`an arrow (->) or goto`),et=J(`->`,!1),tt=J(`=>`,!1),nt=Y(`a condition: dist<N, dist>N, hp<F, hp>F, playerHp<F, playerHp>F, allies<N, allies>N, kin<N, kin>N, wave<N, wave>N, after:S, chance:P, watched, unwatched, hit, threatened, charged, nearCenter, farFromCenter, canDash, canBlink, canShield, canSpawn, always (or !COND / not COND, A && B, A || B)`),rt=J(`&&`,!1),it=J(`and`,!0),at=J(`||`,!1),ot=J(`or`,!0),st=J(`&`,!1),ct=J(`!`,!1),lt=J(`not`,!0),ut=J(`player`,!0),dt=J(`playerDist`,!0),B=J(`distance`,!0),ft=J(`dist`,!0),pt=J(`range`,!0),mt=J(`playerHp`,!0),ht=J(`health`,!0),gt=J(`hp`,!0),_t=J(`allies`,!0),vt=J(`kin`,!0),yt=J(`wave`,!0),bt=J(`<=`,!1),xt=J(`>=`,!1),St=J(`==`,!1),Ct=pr([[`<`,`>`]],!1,!1,!1),wt=J(`%`,!1),Tt=J(`after`,!0),Et=J(`chance`,!0),Dt=J(`.`,!1),Ot=J(`facing`,!0),kt=J(`faces`,!0),At=J(`angle`,!0),jt=J(`looking`,!0),Mt=J(`looks`,!0),Nt=J(`aiming`,!0),Pt=J(`aims`,!0),Ft=J(`=`,!1),It=pr([[`A`,`Z`],[`a`,`z`],`_`],!1,!1,!1),Lt=J(`playerFacingAway`,!0),Rt=J(`unfacing`,!0),zt=J(`notFacing`,!0),Bt=J(`unseen`,!0),Vt=J(`unobserved`,!0),Ht=J(`notWatched`,!0),Ut=J(`hidden`,!0),V=J(`playerFacing`,!0),Wt=J(`playerWatched`,!0),Gt=J(`playerWatching`,!0),Kt=J(`faced`,!0),qt=J(`seen`,!0),Jt=J(`targeted`,!0),Yt=J(`observed`,!0),Xt=J(`aimedAt`,!0),Zt=J(`watched`,!0),Qt=J(`unwatched`,!0),$t=J(`hit`,!0),en=J(`threatened`,!0),tn=J(`charged`,!0),nn=J(`nearCenter`,!0),rn=J(`farFromCenter`,!0),an=J(`canDash`,!0),on=J(`canBlink`,!0),sn=J(`canShield`,!0),cn=J(`canSpawn`,!0),ln=J(`always`,!0),un=Y(`a value (number or word)`),dn=Y(`a number`),fn=J(`-`,!1),pn=pr([[`0`,`9`]],!1,!1,!1),mn=J(`/`,!1),hn=Y(`a word`),gn=pr([[`A`,`Z`],[`a`,`z`],[`0`,`9`],`_`,`.`,`-`],!1,!1,!1),_n=Y(`a name`),vn=Y(`a line break`),yn=J(`\r
`,!1),bn=pr([`
`,`\r`],!1,!1,!1),xn=pr([` `,`	`],!1,!1,!1),Sn=mr();function Cn(e){return e}function wn(e,t){return t?[...e,t]:e}function Tn(){return null}function En(e){return{type:`start`,name:e,line:dr().start.line}}function Dn(e){return{type:`start`,name:e,line:dr().start.line}}function On(e,t){return{type:`state`,name:e,clauses:t??[],line:dr().start.line}}function kn(e,t){return t}function An(e,t){return[e,...t].join(`_`)}function jn(e){return{type:`cont`,clauses:e,line:dr().start.line}}function Mn(e,t){return t}function Nn(e,t){return[e,...t].filter(e=>e!==null)}function Pn(e,t){return{type:`move`,kind:e,tokens:t}}function Fn(e,t){return{type:`fire`,kind:e,tokens:t}}function In(e){return e.toLowerCase()}function Ln(e){return e.toLowerCase()}function Rn(e,t){return{type:`enter`,action:e,tokens:t}}function zn(e){return e.toLowerCase()===`firerate`?`fireRate`:e.toLowerCase()}function Bn(e,t){return{type:`move`,kind:e,tokens:t}}function Vn(e,t){return{type:`fire`,kind:e,tokens:t}}function Hn(e,t){return{type:`enter`,action:e,tokens:t}}function Un(e,t,n){return{type:`next-action`,when:e,action:t,tokens:n}}function Wn(e,t,n){return{type:`next-move`,when:e,kind:t,tokens:n}}function Gn(e,t,n){return{type:`next-fire`,when:e,kind:t,tokens:n}}function Kn(e,t,n){return{type:`next-fire`,when:e,kind:t,tokens:n}}function H(e,t,n){return n}function qn(e,t,n){return n?{type:`next`,when:e,goto:t,inline:n}:{type:`next`,when:e,goto:t}}function Jn(){return null}function Yn(e,t){return{type:`enter`,action:e,tokens:t}}function Xn(e,t,n){return[t,n]}function U(e,t){return t.reduce((e,[t,n])=>`${e} ${t===`&&`||t===`&`||t.toLowerCase()===`and`?`&&`:`||`} ${n}`,e)}function Zn(e){return e.startsWith(`!`)?e.slice(1):`!${e}`}function Qn(e){return e}function $n(e,t,n,r){return`${Ms[e.toLowerCase()]}${t===`==`?`=`:t}${r?n/100:n}`}function er(e,t){return`${e.toLowerCase()}:${t}`}function tr(e){return e&&/^(away|off|elsewhere|not|un|other)/i.test(e)?`unwatched`:`watched`}function nr(){return`unwatched`}function rr(){return`watched`}function ir(e){return Ns[e.toLowerCase()]}function ar(e){return e}function or(e){return Number(e)}let W=t.peg$currPos|0,G=W,sr=[{line:1,column:1}],cr=W,lr=t.peg$maxFailExpected||[],K=t.peg$silentFails|0,ur,q;if(t.startRule){if(!(t.startRule in i))throw Error(`Can't start parsing from rule "`+t.startRule+`".`);a=i[t.startRule]}function dr(){return _r(G,W)}function fr(t=W){let n=e.codePointAt(t);return n===void 0?``:String.fromCodePoint(n)}function J(e,t){return{type:`literal`,text:e,ignoreCase:t}}function pr(e,t,n,r){return{type:`class`,parts:e,inverted:t,ignoreCase:n,unicode:r}}function mr(){return{type:`any`}}function hr(){return{type:`end`}}function Y(e){return{type:`other`,description:e}}function gr(t){let n=sr[t],r;if(n)return n;if(t>=sr.length)r=sr.length-1;else for(r=t;!sr[--r];);for(n=sr[r],n={line:n.line,column:n.column};r<t;)e.charCodeAt(r)===10?(n.line++,n.column=1):n.column++,r++;return sr[t]=n,n}function _r(e,t,n){let i=gr(e),a=gr(t),o={source:r,start:{offset:e,line:i.line,column:i.column},end:{offset:t,line:a.line,column:a.column}};return n&&r&&typeof r.offset==`function`&&(o.start=r.offset(o.start),o.end=r.offset(o.end)),o}function X(e){W<cr||(W>cr&&(cr=W,lr=[]),lr.push(e))}function vr(e,t,n){return new Ps(Ps.buildMessage(e,t),e,t,n)}function yr(){let e,t,r,i,a,o,s;for(e=W,t=[];r=Xr(),r!==n;)t.push(r);for(r=[];;){if(i=W,a=br(),a!==n){for(o=[];s=Xr(),s!==n;)o.push(s);o.length<1&&(o=n),o===n?(W=i,i=n):(G=i,i=Cn(a))}else W=i,i=n;if(i===n)break;r.push(i)}for(i=br(),i===n&&(i=null),a=[];o=Xr(),o!==n;)a.push(o);return o=Qr(),o===n?(W=e,e=n):(G=e,e=wn(r,i)),e}function br(){let e;return e=xr(),e===n&&(e=Sr(),e===n&&(e=Cr(),e===n&&(e=Tr()))),e}function xr(){let t,r,i,a;if(K++,t=W,e.charCodeAt(W)===35?(r=`#`,W++):(r=n,K===0&&X(v)),r!==n){for(i=[];a=e.charAt(W),a!==``&&(q=a.charCodeAt(0),q!==13&&q!==10)?W++:(a=n,K===0&&X(y)),a!==n;)i.push(a);G=t,t=Tn()}else W=t,t=n;return K--,t===n&&(r=n,K===0&&X(_)),t}function Sr(){let t,r,i,a,s,c,l,u,d;if(K++,t=W,r=e.substr(W,5),r.toLowerCase()===o?W+=5:(r=n,K===0&&X(x)),r!==n){for(i=[];a=Z(),a!==n;)i.push(a);i.length<1&&(i=n),i===n?(W=t,t=n):(a=Yr(),a===n?(W=t,t=n):(G=t,t=En(a)))}else W=t,t=n;if(t===n){if(t=W,r=e.substr(W,5),r.toLowerCase()===o?W+=5:(r=n,K===0&&X(x)),r!==n){for(i=[];a=Z(),a!==n;)i.push(a);if(e.charCodeAt(W)===58?(a=`:`,W++):(a=n,K===0&&X(S)),a!==n){for(s=[];c=Z(),c!==n;)s.push(c);if(c=Yr(),c!==n){for(l=[];u=Z(),u!==n;)l.push(u);u=W,K++,d=Zr(),d===n&&(e.charCodeAt(W)===59?(d=`;`,W++):(d=n,K===0&&X(C)),d===n&&(d=Qr())),K--,d===n?u=n:(W=u,u=void 0),u===n?(W=t,t=n):(G=t,t=Dn(c))}else W=t,t=n}else W=t,t=n}else W=t,t=n}return K--,t===n&&(r=n,K===0&&X(b)),t}function Cr(){let t,r,i,a,o,s;if(K++,t=W,r=wr(),r!==n){for(i=[];a=Z(),a!==n;)i.push(a);if(e.charCodeAt(W)===58?(a=`:`,W++):(a=n,K===0&&X(S)),a!==n){for(o=[];s=Z(),s!==n;)o.push(s);s=Er(),s===n&&(s=null),G=t,t=On(r,s)}else W=t,t=n}else W=t,t=n;return K--,t===n&&(r=n,K===0&&X(ee)),t}function wr(){let e,t,r,i,a,o;if(e=W,t=Yr(),t!==n){for(r=[];;){for(i=W,a=[];o=Z(),o!==n;)a.push(o);if(a.length<1&&(a=n),a===n?(W=i,i=n):(o=Yr(),o===n?(W=i,i=n):(G=i,i=kn(t,o))),i===n)break;r.push(i)}G=e,e=An(t,r)}else W=e,e=n;return e}function Tr(){let t,r,i,a,o;if(K++,t=W,r=W,e.charCodeAt(W)===124?(i=`|`,W++):(i=n,K===0&&X(te)),i!==n){for(a=[];o=Z(),o!==n;)a.push(o);i=[i,a],r=i}else W=r,r=n;return r===n&&(r=null),i=Er(),i===n?(W=t,t=n):(G=t,t=jn(i)),K--,t===n&&(r=n,K===0&&X(w)),t}function Er(){let e,t,r,i,a,o,s,c;if(e=W,t=Or(),t!==n){for(r=[];;){for(i=W,a=[];o=Z(),o!==n;)a.push(o);if(o=Dr(),o!==n){for(s=[];c=Z(),c!==n;)s.push(c);c=Or(),c===n?(W=i,i=n):(G=i,i=Mn(t,c))}else W=i,i=n;if(i===n)break;r.push(i)}for(i=W,a=[];o=Z(),o!==n;)a.push(o);o=Dr(),o===n?(W=i,i=n):(a=[a,o],i=a),i===n&&(i=null),G=e,e=Nn(t,r)}else W=e,e=n;return e}function Dr(){let t,r,i,a,o,s,c,l;if(e.charCodeAt(W)===124?(t=`|`,W++):(t=n,K===0&&X(te)),t===n){if(t=W,e.charCodeAt(W)===59?(r=`;`,W++):(r=n,K===0&&X(C)),r!==n){for(i=W,K++,a=W,o=[];s=Z(),s!==n;)o.push(s);if(s=Yr(),s!==n){for(c=[];l=Z(),l!==n;)c.push(l);e.charCodeAt(W)===58?(l=`:`,W++):(l=n,K===0&&X(S)),l===n?(W=a,a=n):(o=[o,s,c,l],a=o)}else W=a,a=n;K--,a===n?i=void 0:(W=i,i=n),i===n?(W=t,t=n):(r=[r,i],t=r)}else W=t,t=n}return t}function Or(){let e;return K++,e=Ir(),e===n&&(e=Lr(),e===n&&(e=Rr(),e===n&&(e=zr(),e===n&&(e=Nr(),e===n&&(e=kr(),e===n&&(e=Ar())))))),K--,e===n&&K===0&&X(T),e}function kr(){let e,t,r;return e=W,t=jr(),t===n?(W=e,e=n):(r=Gr(),G=e,e=Pn(t,r)),e}function Ar(){let e,t,r;return e=W,t=Mr(),t===n?(W=e,e=n):(r=Gr(),G=e,e=Fn(t,r)),e}function jr(){let t,r,i,a;return t=W,r=e.substr(W,4),r.toLowerCase()===`seek`?W+=4:(r=n,K===0&&X(ne)),r===n&&(r=e.substr(W,4),r.toLowerCase()===`flee`?W+=4:(r=n,K===0&&X(E)),r===n&&(r=e.substr(W,9),r.toLowerCase()===`intercept`?W+=9:(r=n,K===0&&X(D)),r===n&&(r=e.substr(W,5),r.toLowerCase()===`orbit`?W+=5:(r=n,K===0&&X(O)),r===n&&(r=e.substr(W,4),r.toLowerCase()===`band`?W+=4:(r=n,K===0&&X(k)),r===n&&(r=e.substr(W,6),r.toLowerCase()===`strafe`?W+=6:(r=n,K===0&&X(A)),r===n&&(r=e.substr(W,6),r.toLowerCase()===`wander`?W+=6:(r=n,K===0&&X(j)),r===n&&(r=e.substr(W,6),r.toLowerCase()===`center`?W+=6:(r=n,K===0&&X(M)),r===n&&(r=e.substr(W,4),r.toLowerCase()===`hold`?W+=4:(r=n,K===0&&X(N)),r===n&&(r=e.substr(W,6),r.toLowerCase()===`bounce`?W+=6:(r=n,K===0&&X(P)),r===n&&(r=e.substr(W,6),r.toLowerCase()===`escort`?W+=6:(r=n,K===0&&X(re)),r===n&&(r=e.substr(W,5),r.toLowerCase()===`boids`?W+=5:(r=n,K===0&&X(F)),r===n&&(r=e.substr(W,5),r.toLowerCase()===`chase`?W+=5:(r=n,K===0&&X(I)),r===n&&(r=e.substr(W,4),r.toLowerCase()===`hunt`?W+=4:(r=n,K===0&&X(ie)),r===n&&(r=e.substr(W,8),r.toLowerCase()===`approach`?W+=8:(r=n,K===0&&X(ae)),r===n&&(r=e.substr(W,6),r.toLowerCase()===`pursue`?W+=6:(r=n,K===0&&X(oe)),r===n&&(r=e.substr(W,7),r.toLowerCase()===`retreat`?W+=7:(r=n,K===0&&X(se)),r===n&&(r=e.substr(W,6),r.toLowerCase()===`circle`?W+=6:(r=n,K===0&&X(ce)),r===n&&(r=e.substr(W,5),r.toLowerCase()===`drift`?W+=5:(r=n,K===0&&X(le)),r===n&&(r=e.substr(W,4),r.toLowerCase()===`roam`?W+=4:(r=n,K===0&&X(L)),r===n&&(r=e.substr(W,6),r.toLowerCase()===`patrol`?W+=6:(r=n,K===0&&X(ue)),r===n&&(r=e.substr(W,6),r.toLowerCase()===`zigzag`?W+=6:(r=n,K===0&&X(de)),r===n&&(r=e.substr(W,3),r.toLowerCase()===`zig`?W+=3:(r=n,K===0&&X(fe)),r===n&&(r=e.substr(W,5),r.toLowerCase()===`weave`?W+=5:(r=n,K===0&&X(pe)),r===n&&(r=e.substr(W,5),r.toLowerCase()===`dodge`?W+=5:(r=n,K===0&&X(me)),r===n&&(r=e.substr(W,5),r.toLowerCase()===`cross`?W+=5:(r=n,K===0&&X(he)),r===n&&(r=e.substr(W,6),r.toLowerCase()===s?W+=6:(r=n,K===0&&X(ge)),r===n&&(r=e.substr(W,5),r.toLowerCase()===`lunge`?W+=5:(r=n,K===0&&X(_e)),r===n&&(r=e.substr(W,5),r.toLowerCase()===`swarm`?W+=5:(r=n,K===0&&X(ve)),r===n&&(r=e.substr(W,5),r.toLowerCase()===`flock`?W+=5:(r=n,K===0&&X(ye)),r===n&&(r=e.substr(W,4),r.toLowerCase()===`idle`?W+=4:(r=n,K===0&&X(be)),r===n&&(r=e.substr(W,4),r.toLowerCase()===`wait`?W+=4:(r=n,K===0&&X(xe)),r===n&&(r=e.substr(W,4),r.toLowerCase()===`stop`?W+=4:(r=n,K===0&&X(Se)),r===n&&(r=e.substr(W,4),r.toLowerCase()===`calm`?W+=4:(r=n,K===0&&X(Ce)),r===n&&(r=e.substr(W,10),r.toLowerCase()===`aggressive`?W+=10:(r=n,K===0&&X(we)),r===n&&(r=e.substr(W,6),r.toLowerCase()===`attack`?W+=6:(r=n,K===0&&X(R)),r===n&&(r=e.substr(W,5),r.toLowerCase()===`evade`?W+=5:(r=n,K===0&&X(Te)),r===n&&(r=e.substr(W,5),r.toLowerCase()===`guard`?W+=5:(r=n,K===0&&X(Ee)),r===n&&(r=e.substr(W,4),r.toLowerCase()===`kite`?W+=4:(r=n,K===0&&X(De)),r===n&&(r=e.substr(W,4),r.toLowerCase()===c?W+=4:(r=n,K===0&&X(Oe))))))))))))))))))))))))))))))))))))))))),r===n?(W=t,t=n):(i=W,K++,a=Fr(),K--,a===n?i=void 0:(W=i,i=n),i===n?(W=t,t=n):(G=t,t=In(r))),t}function Mr(){let t,r,i,a;return t=W,r=e.substr(W,5),r.toLowerCase()===`aimed`?W+=5:(r=n,K===0&&X(ke)),r===n&&(r=e.substr(W,4),r.toLowerCase()===`lead`?W+=4:(r=n,K===0&&X(Ae)),r===n&&(r=e.substr(W,4),r.toLowerCase()===`ring`?W+=4:(r=n,K===0&&X(je)),r===n&&(r=e.substr(W,3),r.toLowerCase()===`fan`?W+=3:(r=n,K===0&&X(Me)),r===n&&(r=e.substr(W,6),r.toLowerCase()===`spiral`?W+=6:(r=n,K===0&&X(Ne)),r===n&&(r=e.substr(W,8),r.toLowerCase()===`backshot`?W+=8:(r=n,K===0&&X(Pe)),r===n&&(r=e.substr(W,7),r.toLowerCase()===`turrets`?W+=7:(r=n,K===0&&X(Fe)),r===n&&(r=e.substr(W,5),r.toLowerCase()===`burst`?W+=5:(r=n,K===0&&X(Ie)),r===n&&(r=e.substr(W,5),r.toLowerCase()===`heavy`?W+=5:(r=n,K===0&&X(Le)))))))))),r===n?(W=t,t=n):(i=W,K++,a=Fr(),K--,a===n?i=void 0:(W=i,i=n),i===n?(W=t,t=n):(G=t,t=Ln(r))),t}function Nr(){let e,t,r;return e=W,t=Pr(),t===n?(W=e,e=n):(r=Gr(),G=e,e=Rn(t,r)),e}function Pr(){let t,r,i,a;return t=W,r=e.substr(W,4),r.toLowerCase()===c?W+=4:(r=n,K===0&&X(Oe)),r===n&&(r=e.substr(W,5),r.toLowerCase()===`blink`?W+=5:(r=n,K===0&&X(Re)),r===n&&(r=e.substr(W,6),r.toLowerCase()===`shield`?W+=6:(r=n,K===0&&X(ze)),r===n&&(r=e.substr(W,5),r.toLowerCase()===`spawn`?W+=5:(r=n,K===0&&X(Be)),r===n&&(r=e.substr(W,6),r.toLowerCase()===s?W+=6:(r=n,K===0&&X(ge)),r===n&&(r=e.substr(W,8),r.toLowerCase()===`firerate`?W+=8:(r=n,K===0&&X(Ve))))))),r===n?(W=t,t=n):(i=W,K++,a=Fr(),K--,a===n?i=void 0:(W=i,i=n),i===n?(W=t,t=n):(G=t,t=zn(r))),t}function Fr(){let t;return t=e.charAt(W),q=t.charCodeAt(0),q>=65&&q<=90||q>=97&&q<=122||q>=48&&q<=57||q===95||q===45?W++:(t=n,K===0&&X(He)),t}function Ir(){let t,r,i,a,o;if(t=W,r=e.substr(W,4),r.toLowerCase()===l?W+=4:(r=n,K===0&&X(Ue)),r!==n){for(i=[];a=Z(),a!==n;)i.push(a);i.length<1&&(i=n),i===n?(W=t,t=n):(a=Yr(),a===n?(W=t,t=n):(o=Gr(),G=t,t=Bn(a,o)))}else W=t,t=n;return t}function Lr(){let t,r,i,a,o,s;if(t=W,r=e.substr(W,4),r.toLowerCase()===u?W+=4:(r=n,K===0&&X(We)),r!==n){for(i=[];a=Z(),a!==n;)i.push(a);i.length<1&&(i=n),i===n?(W=t,t=n):(a=e.substr(W,4),a.toLowerCase()===d?W+=4:(a=n,K===0&&X(Ge)),a===n&&(a=null),o=Yr(),o===n?(W=t,t=n):(s=Gr(),G=t,t=Vn(o,s)))}else W=t,t=n;return t}function Rr(){let t,r,i,a,o,s,c,l;if(t=W,r=e.substr(W,5),r.toLowerCase()===f?W+=5:(r=n,K===0&&X(Ke)),r!==n){for(i=[];a=Z(),a!==n;)i.push(a);if(i.length<1&&(i=n),i!==n){if(a=W,K++,o=W,s=Hr(),s!==n){for(c=[];l=Z(),l!==n;)c.push(l);l=Vr(),l===n&&(l=Dr(),l===n&&(l=Zr(),l===n&&(l=Qr()))),l===n?(W=o,o=n):(s=[s,c,l],o=s)}else W=o,o=n;K--,o===n?a=void 0:(W=a,a=n),a===n?(W=t,t=n):(o=Yr(),o===n?(W=t,t=n):(s=Gr(),G=t,t=Hn(o,s)))}else W=t,t=n}else W=t,t=n;return t}function zr(){let t,r,i,a,o,s,c,h,g,_,v,y,b,x;if(t=W,r=Br(),r!==n){if(i=Hr(),i!==n){for(a=[];o=Z(),o!==n;)a.push(o);if(o=Vr(),o!==n){for(s=[];c=Z(),c!==n;)s.push(c);if(c=W,h=e.substr(W,5),h.toLowerCase()===f?W+=5:(h=n,K===0&&X(Ke)),h!==n){for(g=[];_=Z(),_!==n;)g.push(_);g.length<1&&(g=n),g===n?(W=c,c=n):(h=[h,g],c=h)}else W=c,c=n;c===n&&(c=null),h=Pr(),h===n?(W=t,t=n):(g=Gr(),G=t,t=Un(i,h,g))}else W=t,t=n}else W=t,t=n}else W=t,t=n;if(t===n){if(t=W,r=Br(),r!==n){if(i=Hr(),i!==n){for(a=[];o=Z(),o!==n;)a.push(o);if(o=Vr(),o!==n){for(s=[];c=Z(),c!==n;)s.push(c);if(c=W,h=e.substr(W,4),h.toLowerCase()===l?W+=4:(h=n,K===0&&X(Ue)),h!==n){for(g=[];_=Z(),_!==n;)g.push(_);g.length<1&&(g=n),g===n?(W=c,c=n):(h=[h,g],c=h)}else W=c,c=n;c===n&&(c=null),h=jr(),h===n?(W=t,t=n):(g=Gr(),G=t,t=Wn(i,h,g))}else W=t,t=n}else W=t,t=n}else W=t,t=n;if(t===n){if(t=W,r=Br(),r!==n){if(i=Hr(),i!==n){for(a=[];o=Z(),o!==n;)a.push(o);if(o=Vr(),o!==n){for(s=[];c=Z(),c!==n;)s.push(c);if(c=e.substr(W,4),c.toLowerCase()===u?W+=4:(c=n,K===0&&X(We)),c!==n){for(h=[];g=Z(),g!==n;)h.push(g);h.length<1&&(h=n),h===n?(W=t,t=n):(g=e.substr(W,4),g.toLowerCase()===d?W+=4:(g=n,K===0&&X(Ge)),g===n&&(g=null),_=Yr(),_===n?(W=t,t=n):(v=Gr(),G=t,t=Gn(i,_,v)))}else W=t,t=n}else W=t,t=n}else W=t,t=n}else W=t,t=n;if(t===n){if(t=W,r=Br(),r!==n){if(i=Hr(),i!==n){for(a=[];o=Z(),o!==n;)a.push(o);if(o=Vr(),o!==n){for(s=[];c=Z(),c!==n;)s.push(c);c=Mr(),c===n?(W=t,t=n):(h=Gr(),G=t,t=Kn(i,c,h))}else W=t,t=n}else W=t,t=n}else W=t,t=n;if(t===n){if(t=W,r=Br(),r!==n){if(i=Hr(),i!==n){for(a=[];o=Z(),o!==n;)a.push(o);if(o=Vr(),o!==n){for(s=[];c=Z(),c!==n;)s.push(c);for(c=e.substr(W,4),c.toLowerCase()===p?W+=4:(c=n,K===0&&X(qe)),c===n&&(c=e.substr(W,4),c.toLowerCase()===m?W+=4:(c=n,K===0&&X(Je)),c===n&&(c=e.substr(W,2),c.toLowerCase()===`to`?W+=2:(c=n,K===0&&X(Ye)))),c===n&&(c=null),h=[];g=Z(),g!==n;)h.push(g);if(g=Yr(),g!==n){for(_=W,v=[];y=Z(),y!==n;)v.push(y);if(e.charCodeAt(W)===58?(y=`:`,W++):(y=n,K===0&&X(S)),y!==n){for(b=[];x=Z(),x!==n;)b.push(x);x=Er(),x===n?(W=_,_=n):(G=_,_=H(i,g,x))}else W=_,_=n;_===n&&(_=null),G=t,t=qn(i,g,_)}else W=t,t=n}else W=t,t=n}else W=t,t=n}else W=t,t=n;if(t===n){if(t=W,r=e.substr(W,5),r.toLowerCase()===f?W+=5:(r=n,K===0&&X(Ke)),r!==n){for(i=[];a=Z(),a!==n;)i.push(a);i.length<1&&(i=n),i===n?(W=t,t=n):(a=Hr(),a===n?(W=t,t=n):(G=t,t=Jn()))}else W=t,t=n;if(t===n){if(t=W,r=e.substr(W,4),r.toLowerCase()===p?W+=4:(r=n,K===0&&X(qe)),r!==n){for(i=[];a=Z(),a!==n;)i.push(a);i.length<1&&(i=n),i===n?(W=t,t=n):(a=Pr(),a===n?(W=t,t=n):(o=Gr(),G=t,t=Yn(a,o)))}else W=t,t=n}}}}}}return t}function Br(){let t,r,i,a;if(t=W,r=e.substr(W,4),r.toLowerCase()===p?W+=4:(r=n,K===0&&X(qe)),r===n&&(r=e.substr(W,4),r.toLowerCase()===`when`?W+=4:(r=n,K===0&&X(Xe)),r===n&&(r=e.substr(W,2),r.toLowerCase()===`if`?W+=2:(r=n,K===0&&X(Ze)),r===n&&(r=e.substr(W,2),r.toLowerCase()===`on`?W+=2:(r=n,K===0&&X(Qe)),r===n&&(r=e.substr(W,5),r.toLowerCase()===f?W+=5:(r=n,K===0&&X(Ke)),r===n&&(r=e.substr(W,10),r.toLowerCase()===`transition`?W+=10:(r=n,K===0&&X(z)),r===n&&(r=e.substr(W,4),r.toLowerCase()===m?W+=4:(r=n,K===0&&X(Je)))))))),r!==n){for(i=[];a=Z(),a!==n;)i.push(a);i.length<1&&(i=n),i===n?(W=t,t=n):(r=[r,i],t=r)}else W=t,t=n;return t===n&&(t=``),t}function Vr(){let t;return K++,e.substr(W,2)===`->`?(t=`->`,W+=2):(t=n,K===0&&X(et)),t===n&&(e.substr(W,2)===`=>`?(t=`=>`,W+=2):(t=n,K===0&&X(tt)),t===n&&(t=e.substr(W,4),t.toLowerCase()===m?W+=4:(t=n,K===0&&X(Je)))),K--,t===n&&K===0&&X($e),t}function Hr(){let t,r,i,a,o,s,c,l;if(K++,t=W,r=Ur(),r!==n){for(i=[];;){for(a=W,o=[];s=Z(),s!==n;)o.push(s);if(e.substr(W,2)===`&&`?(s=`&&`,W+=2):(s=n,K===0&&X(rt)),s===n&&(s=e.substr(W,3),s.toLowerCase()===`and`?W+=3:(s=n,K===0&&X(it)),s===n&&(e.substr(W,2)===`||`?(s=`||`,W+=2):(s=n,K===0&&X(at)),s===n&&(s=e.substr(W,2),s.toLowerCase()===`or`?W+=2:(s=n,K===0&&X(ot)),s===n&&(e.charCodeAt(W)===38?(s=`&`,W++):(s=n,K===0&&X(st)))))),s!==n){for(c=[];l=Z(),l!==n;)c.push(l);c.length<1&&(c=n),c===n?(W=a,a=n):(l=Ur(),l===n?(W=a,a=n):(G=a,a=Xn(r,s,l)))}else W=a,a=n;if(a===n)break;i.push(a)}G=t,t=U(r,i)}else W=t,t=n;return K--,t===n&&(r=n,K===0&&X(nt)),t}function Ur(){let t,r,i,a,o;if(t=W,e.charCodeAt(W)===33?(r=`!`,W++):(r=n,K===0&&X(ct)),r===n){if(r=W,i=e.substr(W,3),i.toLowerCase()===`not`?W+=3:(i=n,K===0&&X(lt)),i!==n){for(a=[];o=Z(),o!==n;)a.push(o);a.length<1&&(a=n),a===n?(W=r,r=n):(i=[i,a],r=i)}else W=r,r=n}if(r!==n){for(i=[];a=Z(),a!==n;)i.push(a);a=Ur(),a===n?(W=t,t=n):(G=t,t=Zn(a))}else W=t,t=n;if(t===n&&(t=Wr(),t===n)){if(t=W,r=e.substr(W,6),r.toLowerCase()===h?W+=6:(r=n,K===0&&X(ut)),r!==n){for(i=[];a=Z(),a!==n;)i.push(a);i.length<1&&(i=n),i===n?(W=t,t=n):(a=Ur(),a===n?(W=t,t=n):(G=t,t=Qn(a)))}else W=t,t=n}return t}function Wr(){let t,r,i,a,o,s,c,l,u,d,f,p;if(t=W,r=e.substr(W,10),r.toLowerCase()===`playerdist`?W+=10:(r=n,K===0&&X(dt)),r===n&&(r=e.substr(W,8),r.toLowerCase()===`distance`?W+=8:(r=n,K===0&&X(B)),r===n&&(r=e.substr(W,4),r.toLowerCase()===`dist`?W+=4:(r=n,K===0&&X(ft)),r===n&&(r=e.substr(W,5),r.toLowerCase()===`range`?W+=5:(r=n,K===0&&X(pt)),r===n&&(r=e.substr(W,8),r.toLowerCase()===`playerhp`?W+=8:(r=n,K===0&&X(mt)),r===n&&(r=e.substr(W,6),r.toLowerCase()===`health`?W+=6:(r=n,K===0&&X(ht)),r===n&&(r=e.substr(W,2),r.toLowerCase()===`hp`?W+=2:(r=n,K===0&&X(gt)),r===n&&(r=e.substr(W,6),r.toLowerCase()===`allies`?W+=6:(r=n,K===0&&X(_t)),r===n&&(r=e.substr(W,3),r.toLowerCase()===`kin`?W+=3:(r=n,K===0&&X(vt)),r===n&&(r=e.substr(W,4),r.toLowerCase()===`wave`?W+=4:(r=n,K===0&&X(yt))))))))))),r!==n){for(i=[];a=Z(),a!==n;)i.push(a);if(e.substr(W,2)===`<=`?(a=`<=`,W+=2):(a=n,K===0&&X(bt)),a===n&&(e.substr(W,2)===`>=`?(a=`>=`,W+=2):(a=n,K===0&&X(xt)),a===n&&(e.substr(W,2)===`==`?(a=`==`,W+=2):(a=n,K===0&&X(St)),a===n&&(a=e.charAt(W),q=a.charCodeAt(0),q>=60&&q<=62?W++:(a=n,K===0&&X(Ct))))),a!==n){for(o=[];s=Z(),s!==n;)o.push(s);s=qr(),s===n?(W=t,t=n):(e.charCodeAt(W)===37?(c=`%`,W++):(c=n,K===0&&X(wt)),c===n&&(c=null),G=t,t=$n(r,a,s,c))}else W=t,t=n}else W=t,t=n;if(t===n){if(t=W,r=e.substr(W,5),r.toLowerCase()===`after`?W+=5:(r=n,K===0&&X(Tt)),r===n&&(r=e.substr(W,6),r.toLowerCase()===`chance`?W+=6:(r=n,K===0&&X(Et))),r!==n){for(i=[];a=Z(),a!==n;)i.push(a);if(e.charCodeAt(W)===58?(a=`:`,W++):(a=n,K===0&&X(S)),a!==n){for(o=[];s=Z(),s!==n;)o.push(s);s=qr(),s===n?(W=t,t=n):(G=t,t=er(r,s))}else W=t,t=n}else W=t,t=n;if(t===n){if(t=W,r=e.substr(W,6),r.toLowerCase()===h?W+=6:(r=n,K===0&&X(ut)),r!==n){for(i=[];a=Z(),a!==n;)i.push(a);for(e.charCodeAt(W)===46?(a=`.`,W++):(a=n,K===0&&X(Dt)),a===n&&(a=null),o=[];s=Z(),s!==n;)o.push(s);if(s=e.substr(W,6),s.toLowerCase()===g?W+=6:(s=n,K===0&&X(Ot)),s===n&&(s=e.substr(W,5),s.toLowerCase()===`faces`?W+=5:(s=n,K===0&&X(kt)),s===n&&(s=e.substr(W,5),s.toLowerCase()===`angle`?W+=5:(s=n,K===0&&X(At)),s===n&&(s=e.substr(W,7),s.toLowerCase()===`looking`?W+=7:(s=n,K===0&&X(jt)),s===n&&(s=e.substr(W,5),s.toLowerCase()===`looks`?W+=5:(s=n,K===0&&X(Mt)),s===n&&(s=e.substr(W,6),s.toLowerCase()===`aiming`?W+=6:(s=n,K===0&&X(Nt)),s===n&&(s=e.substr(W,4),s.toLowerCase()===`aims`?W+=4:(s=n,K===0&&X(Pt)))))))),s!==n){for(c=[];l=Z(),l!==n;)c.push(l);for(e.substr(W,2)===`==`?(l=`==`,W+=2):(l=n,K===0&&X(St)),l===n&&(e.charCodeAt(W)===61?(l=`=`,W++):(l=n,K===0&&X(Ft))),l===n&&(l=null),u=[];d=Z(),d!==n;)u.push(d);for(d=W,f=[];p=e.charAt(W),q=p.charCodeAt(0),q>=65&&q<=90||q>=97&&q<=122||q===95?W++:(p=n,K===0&&X(It)),p!==n;)f.push(p);f.length<1&&(f=n),f===n&&(f=null),d=e.substring(d,W),G=t,t=tr(d)}else W=t,t=n}else W=t,t=n;t===n&&(t=W,r=e.substr(W,16),r.toLowerCase()===`playerfacingaway`?W+=16:(r=n,K===0&&X(Lt)),r===n&&(r=e.substr(W,8),r.toLowerCase()===`unfacing`?W+=8:(r=n,K===0&&X(Rt)),r===n&&(r=e.substr(W,9),r.toLowerCase()===`notfacing`?W+=9:(r=n,K===0&&X(zt)),r===n&&(r=e.substr(W,6),r.toLowerCase()===`unseen`?W+=6:(r=n,K===0&&X(Bt)),r===n&&(r=e.substr(W,10),r.toLowerCase()===`unobserved`?W+=10:(r=n,K===0&&X(Vt)),r===n&&(r=e.substr(W,10),r.toLowerCase()===`notwatched`?W+=10:(r=n,K===0&&X(Ht)),r===n&&(r=e.substr(W,6),r.toLowerCase()===`hidden`?W+=6:(r=n,K===0&&X(Ut)))))))),r===n?(W=t,t=n):(i=W,K++,a=Fr(),K--,a===n?i=void 0:(W=i,i=n),i===n?(W=t,t=n):(G=t,t=nr())),t===n&&(t=W,r=e.substr(W,12),r.toLowerCase()===`playerfacing`?W+=12:(r=n,K===0&&X(V)),r===n&&(r=e.substr(W,13),r.toLowerCase()===`playerwatched`?W+=13:(r=n,K===0&&X(Wt)),r===n&&(r=e.substr(W,14),r.toLowerCase()===`playerwatching`?W+=14:(r=n,K===0&&X(Gt)),r===n&&(r=e.substr(W,6),r.toLowerCase()===g?W+=6:(r=n,K===0&&X(Ot)),r===n&&(r=e.substr(W,5),r.toLowerCase()===`faced`?W+=5:(r=n,K===0&&X(Kt)),r===n&&(r=e.substr(W,4),r.toLowerCase()===`seen`?W+=4:(r=n,K===0&&X(qt)),r===n&&(r=e.substr(W,8),r.toLowerCase()===`targeted`?W+=8:(r=n,K===0&&X(Jt)),r===n&&(r=e.substr(W,8),r.toLowerCase()===`observed`?W+=8:(r=n,K===0&&X(Yt)),r===n&&(r=e.substr(W,7),r.toLowerCase()===`aimedat`?W+=7:(r=n,K===0&&X(Xt)))))))))),r===n?(W=t,t=n):(i=W,K++,a=Fr(),K--,a===n?i=void 0:(W=i,i=n),i===n?(W=t,t=n):(G=t,t=rr())),t===n&&(t=W,r=e.substr(W,7),r.toLowerCase()===`watched`?W+=7:(r=n,K===0&&X(Zt)),r===n&&(r=e.substr(W,9),r.toLowerCase()===`unwatched`?W+=9:(r=n,K===0&&X(Qt)),r===n&&(r=e.substr(W,3),r.toLowerCase()===`hit`?W+=3:(r=n,K===0&&X($t)),r===n&&(r=e.substr(W,10),r.toLowerCase()===`threatened`?W+=10:(r=n,K===0&&X(en)),r===n&&(r=e.substr(W,7),r.toLowerCase()===`charged`?W+=7:(r=n,K===0&&X(tn)),r===n&&(r=e.substr(W,10),r.toLowerCase()===`nearcenter`?W+=10:(r=n,K===0&&X(nn)),r===n&&(r=e.substr(W,13),r.toLowerCase()===`farfromcenter`?W+=13:(r=n,K===0&&X(rn)),r===n&&(r=e.substr(W,7),r.toLowerCase()===`candash`?W+=7:(r=n,K===0&&X(an)),r===n&&(r=e.substr(W,8),r.toLowerCase()===`canblink`?W+=8:(r=n,K===0&&X(on)),r===n&&(r=e.substr(W,9),r.toLowerCase()===`canshield`?W+=9:(r=n,K===0&&X(sn)),r===n&&(r=e.substr(W,8),r.toLowerCase()===`canspawn`?W+=8:(r=n,K===0&&X(cn)),r===n&&(r=e.substr(W,6),r.toLowerCase()===`always`?W+=6:(r=n,K===0&&X(ln))))))))))))),r!==n&&(G=t,r=ir(r)),t=r)))}}return t}function Gr(){let e,t,r,i;for(e=[];;){for(t=W,r=[];i=Z(),i!==n;)r.push(i);if(r.length<1&&(r=n),r===n?(W=t,t=n):(i=Kr(),i===n?(W=t,t=n):(G=t,t=ar(i))),t===n)break;e.push(t)}return e}function Kr(){let e;return K++,e=qr(),e===n&&(e=Jr()),K--,e===n&&K===0&&X(un),e}function qr(){let t,r,i,a,o,s,c,l,u,d;for(K++,t=W,r=W,i=W,e.charCodeAt(W)===45?(a=`-`,W++):(a=n,K===0&&X(fn)),a===n&&(a=null),o=[];s=e.charAt(W),q=s.charCodeAt(0),q>=48&&q<=57?W++:(s=n,K===0&&X(pn)),s!==n;)o.push(s);if(o.length<1&&(o=n),o!==n){if(s=W,e.charCodeAt(W)===46?(c=`.`,W++):(c=n,K===0&&X(Dt)),c!==n){for(l=[];u=e.charAt(W),q=u.charCodeAt(0),q>=48&&q<=57?W++:(u=n,K===0&&X(pn)),u!==n;)l.push(u);l.length<1&&(l=n),l===n?(W=s,s=n):(c=[c,l],s=c)}else W=s,s=n;s===n&&(s=null),a=[a,o,s],i=a}else W=i,i=n;if(r=i===n?i:e.substring(r,W),r!==n){if(i=W,e.charCodeAt(W)===47?(a=`/`,W++):(a=n,K===0&&X(mn)),a!==n){for(e.charCodeAt(W)===45?(o=`-`,W++):(o=n,K===0&&X(fn)),o===n&&(o=null),s=[];c=e.charAt(W),q=c.charCodeAt(0),q>=48&&q<=57?W++:(c=n,K===0&&X(pn)),c!==n;)s.push(c);if(s.length<1&&(s=n),s!==n){if(c=W,e.charCodeAt(W)===46?(l=`.`,W++):(l=n,K===0&&X(Dt)),l!==n){for(u=[];d=e.charAt(W),q=d.charCodeAt(0),q>=48&&q<=57?W++:(d=n,K===0&&X(pn)),d!==n;)u.push(d);u.length<1&&(u=n),u===n?(W=c,c=n):(l=[l,u],c=l)}else W=c,c=n;c===n&&(c=null),a=[a,o,s,c],i=a}else W=i,i=n}else W=i,i=n;i===n&&(i=null),G=t,t=or(r)}else W=t,t=n;return K--,t===n&&(r=n,K===0&&X(dn)),t}function Jr(){let t,r,i,a,o;if(K++,t=W,r=W,i=e.charAt(W),q=i.charCodeAt(0),q>=65&&q<=90||q>=97&&q<=122||q===95?W++:(i=n,K===0&&X(It)),i!==n){for(a=[];o=e.charAt(W),q=o.charCodeAt(0),q>=65&&q<=90||q>=97&&q<=122||q>=48&&q<=57||q===95||q===46||q===45?W++:(o=n,K===0&&X(gn)),o!==n;)a.push(o);i=[i,a],r=i}else W=r,r=n;return t=r===n?r:e.substring(t,W),K--,t===n&&(r=n,K===0&&X(hn)),t}function Yr(){let t,r,i,a,o;if(K++,t=W,r=W,i=e.charAt(W),q=i.charCodeAt(0),q>=65&&q<=90||q>=97&&q<=122||q===95?W++:(i=n,K===0&&X(It)),i!==n){for(a=[];o=e.charAt(W),q=o.charCodeAt(0),q>=65&&q<=90||q>=97&&q<=122||q>=48&&q<=57||q===95||q===45?W++:(o=n,K===0&&X(He)),o!==n;)a.push(o);i=[i,a],r=i}else W=r,r=n;return t=r===n?r:e.substring(t,W),K--,t===n&&(r=n,K===0&&X(_n)),t}function Xr(){let t,r,i,a,o,s;for(K++,t=W,r=[];i=Z(),i!==n;)r.push(i);if(i=Zr(),i!==n){for(a=[];o=Z(),o!==n;)a.push(o);r=[r,i,a],t=r}else W=t,t=n;if(t===n){for(t=W,r=[];i=Z(),i!==n;)r.push(i);if(e.charCodeAt(W)===59?(i=`;`,W++):(i=n,K===0&&X(C)),i!==n){for(e.charCodeAt(W)===59?(a=`;`,W++):(a=n,K===0&&X(C)),a===n&&(a=null),o=[];s=Z(),s!==n;)o.push(s);r=[r,i,a,o],t=r}else W=t,t=n}return K--,t===n&&(r=n,K===0&&X(vn)),t}function Zr(){let t;return e.substr(W,2)===`\r
`?(t=`\r
`,W+=2):(t=n,K===0&&X(yn)),t===n&&(t=e.charAt(W),q=t.charCodeAt(0),q===10||q===13?W++:(t=n,K===0&&X(bn))),t}function Z(){let t;return t=e.charAt(W),q=t.charCodeAt(0),q===32||q===9?W++:(t=n,K===0&&X(xn)),t}function Qr(){let t,r;return t=W,K++,e.length>W?(r=e.charAt(W),W++):(r=n,K===0&&X(Sn)),K--,r===n?t=void 0:(W=t,t=n),t}ur=a();let $r=ur!==n&&W===e.length;function ei(){throw ur!==n&&W<e.length&&X(hr()),vr(lr,cr<e.length?fr(cr):null,cr<e.length?_r(cr,cr+1):_r(cr,cr))}if(t.peg$library)return{peg$result:ur,peg$currPos:W,peg$FAILED:n,peg$maxFailExpected:lr,peg$maxFailPos:cr,peg$success:$r,peg$throw:$r?void 0:ei};if($r)return ur;ei()}var Is=class extends SyntaxError{constructor(e,t,n,r){super(e),this.expected=t,this.found=n,this.location=r,this.name=`SyntaxError`}format(e){let t=`Error: `+this.message;if(this.location){let n=null,r=e.find(e=>e.source===this.location.source);r&&(n=r.text.split(/\r\n|\n|\r/g));let i=this.location.start,a=this.location.source&&typeof this.location.source.offset==`function`?this.location.source.offset(i):i,o=this.location.source+`:`+a.line+`:`+a.column;if(n){let e=this.location.end,r=``.padEnd(a.line.toString().length,` `),s=n[i.line-1],c=(i.line===e.line?e.column:s.length+1)-i.column||1;t+=`
 --> `+o+`
`+r+` |
`+a.line+` | `+s+`
`+r+` | `+``.padEnd(i.column-1,` `)+``.padEnd(c,`^`)}else t+=`
 at `+o}return t}static buildMessage(e,t){function n(e){return e.codePointAt(0).toString(16).toUpperCase()}let r=Object.prototype.hasOwnProperty.call(RegExp.prototype,`unicode`)?RegExp(`[\\p{C}\\p{Mn}\\p{Mc}]`,`gu`):null;function i(e){return r?e.replace(r,e=>`\\u{`+n(e)+`}`):e}function a(e,t){return i(e.replace(t,`\\$&`).replace(/\0/g,`\\0`).replace(/\t/g,`\\t`).replace(/\n/g,`\\n`).replace(/\r/g,`\\r`).replace(/[\x00-\x0F]/g,e=>`\\x0`+n(e)).replace(/[\x10-\x1F\x7F-\x9F]/g,e=>`\\x`+n(e)))}function o(e){return a(e,/[\\"]/g)}function s(e){return a(e,/[\\\]^-]/g)}let c={literal(e){return`"`+o(e.text)+`"`},class(e){let t=e.parts.map(e=>Array.isArray(e)?s(e[0])+`-`+s(e[1]):s(e));return`[`+(e.inverted?`^`:``)+t.join(``)+`]`+(e.unicode?`u`:``)},any(){return`any character`},end(){return`end of input`},other(e){return e.description}};function l(e){return c[e.type](e)}function u(e){let t=e.map(l);if(t.sort(),t.length>0){let e=1;for(let n=1;n<t.length;n++)t[n-1]!==t[n]&&(t[e]=t[n],e++);t.length=e}switch(t.length){case 1:return t[0];case 2:return t[0]+` or `+t[1];default:return t.slice(0,-1).join(`, `)+`, or `+t[t.length-1]}}function d(e){return e?`"`+o(e)+`"`:`end of input`}return`Expected `+u(e)+` but `+d(t)+` found.`}};function Ls(e,t){t=t===void 0?{}:t;let n={},r=t.grammarSource,i={Parts:ae},a=ae,o=A(`,`,!1),s=P(`a part (REF@MOUNT, optionally followed by (children))`),c=A(`@`,!1),l=A(`(`,!1),u=A(`)`,!1),d=P(`a design name`),f=j([[`A`,`Z`],[`a`,`z`],[`0`,`9`],`_`,`-`],!1,!1,!1),p=j([` `],!1,!1,!1),m=P(`a mount (an edge index, cornerK, spikeK, tipK, all, corners, spikes or tips)`),h=j([[`A`,`Z`],[`a`,`z`],[`0`,`9`]],!1,!1,!1),g=j([` `,`	`,`\r`,`
`],!1,!1,!1),_=M();function v(e){return e}function y(e,t){return t}function b(e,t){return[e,...t]}function x(e){return``}function S(e,t,n,r){return r}function C(e,t,n,r){return[n,...r]}function ee(e,t,n){let r={ref:e.trim().toUpperCase(),mount:t};return n&&(r.parts=n.flat()),r}let w=t.peg$currPos|0,te=[{line:1,column:1}],T=w,ne=t.peg$maxFailExpected||[],E=t.peg$silentFails|0,D,O;if(t.startRule){if(!(t.startRule in i))throw Error(`Can't start parsing from rule "`+t.startRule+`".`);a=i[t.startRule]}function k(t=w){let n=e.codePointAt(t);return n===void 0?``:String.fromCodePoint(n)}function A(e,t){return{type:`literal`,text:e,ignoreCase:t}}function j(e,t,n,r){return{type:`class`,parts:e,inverted:t,ignoreCase:n,unicode:r}}function M(){return{type:`any`}}function N(){return{type:`end`}}function P(e){return{type:`other`,description:e}}function re(t){let n=te[t],r;if(n)return n;if(t>=te.length)r=te.length-1;else for(r=t;!te[--r];);for(n=te[r],n={line:n.line,column:n.column};r<t;)e.charCodeAt(r)===10?(n.line++,n.column=1):n.column++,r++;return te[t]=n,n}function F(e,t,n){let i=re(e),a=re(t),o={source:r,start:{offset:e,line:i.line,column:i.column},end:{offset:t,line:a.line,column:a.column}};return n&&r&&typeof r.offset==`function`&&(o.start=r.offset(o.start),o.end=r.offset(o.end)),o}function I(e){w<T||(w>T&&(T=w,ne=[]),ne.push(e))}function ie(e,t,n){return new Is(Is.buildMessage(e,t),e,t,n)}function ae(){let e,t,r;return e=w,L(),t=oe(),t===n?(w=e,e=n):(L(),r=ue(),r===n?(w=e,e=n):e=v(t)),e}function oe(){let t,r,i,a,s,c;if(t=w,r=se(),r!==n){for(i=[];a=w,L(),e.charCodeAt(w)===44?(s=`,`,w++):(s=n,E===0&&I(o)),s===n?(w=a,a=n):(L(),c=se(),c===n?(w=a,a=n):a=y(r,c)),a!==n;)i.push(a);t=b(r,i)}else w=t,t=n;return t}function se(){let t,r,i,a,o,d,f,p,m,h,g,_,v,y,b;if(E++,t=w,r=ce(),r!==n){if(L(),e.charCodeAt(w)===64?(i=`@`,w++):(i=n,E===0&&I(c)),i!==n){if(L(),a=le(),a===n&&(a=w,o=``,o=x(r),a=o),a!==n){if(o=w,L(),e.charCodeAt(w)===40?(d=`(`,w++):(d=n,E===0&&I(l)),d!==n){if(L(),f=oe(),f!==n){if(L(),e.charCodeAt(w)===41?(p=`)`,w++):(p=n,E===0&&I(u)),p!==n){for(m=[];h=w,L(),e.charCodeAt(w)===64?(g=`@`,w++):(g=n,E===0&&I(c)),g===n?(w=h,h=n):(L(),_=le(),_===n?(w=h,h=n):(L(),e.charCodeAt(w)===40?(v=`(`,w++):(v=n,E===0&&I(l)),v===n?(w=h,h=n):(L(),y=oe(),y===n?(w=h,h=n):(L(),e.charCodeAt(w)===41?(b=`)`,w++):(b=n,E===0&&I(u)),b===n?(w=h,h=n):h=S(r,a,f,y))))),h!==n;)m.push(h);o=C(r,a,f,m)}else w=o,o=n}else w=o,o=n}else w=o,o=n;o===n&&(o=null),t=ee(r,a,o)}else w=t,t=n}else w=t,t=n}else w=t,t=n;return E--,t===n&&(r=n,E===0&&I(s)),t}function ce(){let t,r,i,a,o,s,c,l;for(E++,t=w,r=w,i=[];a=e.charAt(w),O=a.charCodeAt(0),O>=65&&O<=90||O>=97&&O<=122||O>=48&&O<=57||O===95||O===45?w++:(a=n,E===0&&I(f)),a!==n;)i.push(a);if(i.length<1&&(i=n),i!==n){for(a=[];;){for(o=w,s=[];c=e.charAt(w),O=c.charCodeAt(0),O===32?w++:(c=n,E===0&&I(p)),c!==n;)s.push(c);if(s.length<1&&(s=n),s!==n){for(c=[];l=e.charAt(w),O=l.charCodeAt(0),O>=65&&O<=90||O>=97&&O<=122||O>=48&&O<=57||O===95||O===45?w++:(l=n,E===0&&I(f)),l!==n;)c.push(l);c.length<1&&(c=n),c===n?(w=o,o=n):(s=[s,c],o=s)}else w=o,o=n;if(o===n)break;a.push(o)}i=[i,a],r=i}else w=r,r=n;return t=r===n?r:e.substring(t,w),E--,t===n&&(r=n,E===0&&I(d)),t}function le(){let t,r,i;for(E++,t=w,r=[];i=e.charAt(w),O=i.charCodeAt(0),O>=65&&O<=90||O>=97&&O<=122||O>=48&&O<=57?w++:(i=n,E===0&&I(h)),i!==n;)r.push(i);return r.length<1&&(r=n),t=r===n?r:e.substring(t,w),E--,t===n&&(r=n,E===0&&I(m)),t}function L(){let t,r;for(t=[];r=e.charAt(w),O=r.charCodeAt(0),O===32||O===9||O===13||O===10?w++:(r=n,E===0&&I(g)),r!==n;)t.push(r);return t}function ue(){let t,r;return t=w,E++,e.length>w?(r=e.charAt(w),w++):(r=n,E===0&&I(_)),E--,r===n?t=void 0:(w=t,t=n),t}D=a();let de=D!==n&&w===e.length;function fe(){throw D!==n&&w<e.length&&I(N()),ie(ne,T<e.length?k(T):null,T<e.length?F(T,T+1):F(T,T))}if(t.peg$library)return{peg$result:D,peg$currPos:w,peg$FAILED:n,peg$maxFailExpected:ne,peg$maxFailPos:T,peg$success:de,peg$throw:de?void 0:fe};if(de)return D;fe()}var Rs=[`seek`,`flee`,`intercept`,`orbit`,`band`,`strafe`,`wander`,`center`,`hold`,`bounce`,`escort`,`boids`],zs=3,Bs=12,Vs=[`none`,`aimed`,`lead`,`ring`,`fan`,`spiral`,`backshot`,`turrets`,`burst`,`heavy`],Hs=[`dash`,`blink`,`shield`,`spawn`,`fireRate`,`charge`],Us=`dist<N, dist>N, hp<F, hp>F, playerHp<F, playerHp>F, allies<N, allies>N, kin<N, kin>N, wave<N, wave>N, after:S, chance:P, watched, unwatched, hit, threatened, charged, nearCenter, farFromCenter, canDash, canBlink, canShield, canSpawn, always`,Ws=/^(!\s*|not\s+)?((dist|hp|playerHp)\s*(<=|>=|<|>|=)\s*\d+(\.\d+)?|(allies|kin|wave)\s*(<=|>=|<|>|=)\s*\d+|after\s*:\s*\d+(\.\d+)?|chance\s*:\s*\d+(\.\d+)?|watched|unwatched|hit|threatened|charged|nearCenter|farFromCenter|canDash|canBlink|canShield|canSpawn|always)$/,Gs=e=>!!e&&typeof e==`object`&&!Array.isArray(e),$=(e,t)=>{let n=typeof e==`number`?e:typeof e==`string`&&e.trim()!==``?Number(e):NaN;return Number.isFinite(n)?n:t},Ks=e=>e===!0||e===`true`,qs={orbit:`radius`,intercept:`speed`,boids:`spacing`,band:`min`,strafe:`dir`,seek:`power`,flee:`power`,wander:`power`,bounce:`power`,weave:`weave`,zigzag:`weave`,zig:`weave`,circle:`radius`,drift:`power`,charge:`power`,lunge:`power`,dash:`power`,chase:`power`,hunt:`power`,retreat:`power`},Js={ring:`count`,fan:`count`,burst:`count`,spiral:`rate`,lead:`lead`,aimed:`range`,heavy:`range`},Ys={test(e){return(e.includes(`||`)?e.split(/\s*\|\|\s*/):e.split(/\s*&&\s*/)).every(e=>Ws.test(e.trim()))}},Xs=new Set([`radius`,`min`,`max`,`dir`,`speed`,`weave`,`power`,`spacing`,`count`,`spread`,`rate`,`range`,`every`,`lead`,`seconds`,`distance`]);function Zs(e,t,n){let r=e;if(!r.location)return`${n}: ${String(r.message??e)}`;let{line:i,column:a}=r.location.start,o=t.split(/\r?\n/)[i-1]??``;return`${n} line ${i}, column ${a}: ${String(r.message??``).replace(/\s+/g,` `)}\n  ${o}\n  ${` `.repeat(Math.max(0,a-1))}^`}function Qs(e,t){let n=e;if(!n.location)return``;let r=t.split(/\r?\n/)[n.location.start.line-1]??``,i=r.slice(n.location.start.column-1),a=r.replace(/^[^:]*:\s*/,``);for(let e of a.split(`|`)){let t=/^\s*next\s+(.+?)\s*(?:->|=>|\bgoto\b)/i.exec(e);if(!t)continue;let n=(t[1]??``).replace(/%$/,``);if(!Ys.test(n.replace(/\s+/g,``)))return`\n"${t[1]}" is not a condition. Conditions: ${Us}; !COND negates one. There is no facing, angle or speed sense: use watched/unwatched for where the player looks.`}if(i.startsWith(`,`)||!/\|/.test(a)&&a.split(/\s+/).length>3)return`
A state body is CLAUSES separated by |, not a sentence: move KIND args | fire KIND args | enter ACTION args | next COND -> STATE. For example "orbit: move orbit radius 220 dir 1 | next after:3 -> reverse". Move kinds: ${Rs.join(`, `)}; conditions: dist<N, hp<F, after:S, watched, allies>N, kin>N...`;let o=/^([A-Za-z_][A-Za-z0-9_-]*)/.exec(i);return o?`\n"${o[1]}" is not a clause. A clause starts with move, fire, enter or next; move kinds: ${Rs.join(`, `)}; fire kinds: ${Vs.join(`, `)}; actions: ${Hs.join(`, `)}.`:``}var $s=new Set([`name`,`count`,`seconds`,`toward`,`to`]);function ec(e,t){if(e!==`spawn`)return t;let n=0;for(;n<t.length&&typeof t[n]==`string`&&!$s.has(String(t[n]).toLowerCase());)n++;return n>1?[t.slice(0,n).join(` `),...t.slice(n)]:t}function tc(e){let t=[...e],n=t.length%2==1?t.shift():void 0,r={};for(let e=0;e+1<t.length;e+=2){let n=String(t[e]),i=t[e+1];r[n]=i===`true`?!0:i===`false`?!1:typeof i==`number`||!Xs.has(n)?i:Number(i)}return{positional:n,kv:r}}function nc(e){/^\s*#\s*[A-Za-z_][\w-]*\s*:\s*(move|fire|enter|next|start)\b/m.test(e)&&!/^\s*[A-Za-z_][\w-]*\s*:/m.test(e)&&(e=e.replace(/^(\s*)#\s*/gm,`$1`));let t;try{t=Fs(e,{grammarSource:`program`}).filter(e=>e!==null);let n=new Set;t=t.filter(e=>{let t=JSON.stringify({...e,line:0});return!n.has(t)&&(n.add(t),!0)})}catch(t){return Zs(t,e,`behavior program`)+Qs(t,e)}let n=[],r=new Map,i=new Map,a=[],o,s=null,c=new Set(t.flatMap(e=>e.type===`state`?[e.name]:[]));for(let e of t)e.type!==`start`&&(e.clauses=e.clauses.map(e=>{if(e.type!==`next`||e.inline||c.has(e.goto))return e;let t=e=>e.toLowerCase().replace(/[^a-z0-9]/g,``);if([...c].some(n=>t(n)===t(e.goto)))return e;for(let t of e.goto.toLowerCase().split(/[^a-z]+/)){if([`dash`,`blink`,`shield`,`spawn`,`charge`].includes(t))return{type:`next-action`,when:e.when,action:t,tokens:[]};if(Rs.includes(t)||dc[t])return{type:`next-move`,when:e.when,kind:t,tokens:[]};if([`fire`,`shoot`,`shot`].includes(t))return{type:`next-fire`,when:e.when,kind:`aimed`,tokens:[]}}return e}));for(let e=0;e<t.length;e++){let n=t[e];if(n.type!==`start`)for(let r of n.clauses)r.type===`next`&&r.inline&&(t.splice(++e,0,{type:`state`,name:r.goto,clauses:r.inline,line:n.line}),delete r.inline)}for(let e of t){if(e.type===`start`){o=e.name;continue}if(e.type===`state`){let t=n.find(t=>t.name===e.name);t?s=t:(s={name:e.name},n.push(s),r.set(e.name,[]),i.set(e.name,[]))}else if(!s)return`behavior program line ${e.line}: a clause before any state — start with "NAME: move ..."`;let t=s,c=t.name;for(let n of e.clauses)if(n.type===`next-move`){let{positional:e,kv:t}=tc(n.tokens),r=qs[n.kind];typeof e==`number`&&r&&(t[r]=e);let o={when:n.when,goto:``};i.get(c).push(o),a.push({from:c,when:n.when,action:{move:{kind:n.kind,...t}},bare:n.tokens.length===0,slot:o})}else if(n.type===`next-fire`){let{positional:e,kv:t}=tc(n.tokens),r=Js[n.kind]??`count`;typeof e==`number`&&(t[r]=e);let o={when:n.when,goto:``};i.get(c).push(o),a.push({from:c,when:n.when,action:{fire:{kind:n.kind,...t}},bare:!1,slot:o})}else if(n.type===`next-action`){let{positional:e,kv:t}=tc(ec(n.action,n.tokens)),r={};e!==void 0&&(n.action===`dash`?r.toward=String(e):n.action===`blink`?r.to=String(e):n.action===`spawn`?r.name=String(e):r.seconds=Number(e));let o={when:n.when,goto:``};i.get(c).push(o),a.push({from:c,when:n.when,action:{action:n.action,...r,...t},bare:n.tokens.length===0,slot:o})}else if(n.type===`move`||n.type===`fire`){let{positional:e,kv:r}=tc(n.tokens);if(e!==void 0){let t=(n.type===`move`?qs:Js)[n.kind]??(n.type===`move`?`power`:`count`);typeof e==`number`&&(r[t]=e)}n.type===`move`&&t.move?t.moves=[...t.moves??[t.move],{kind:n.kind,...r}]:t[n.type]={kind:n.kind,...r}}else if(n.type===`enter`){let{positional:e,kv:t}=tc(ec(n.action,n.tokens)),i={};e!==void 0&&(n.action===`dash`?i.toward=String(e):n.action===`blink`?i.to=String(e):n.action===`spawn`?i.name=String(e):i.seconds=Number(e)),r.get(c).push({action:n.action,...i,...t})}else n.type===`next`&&i.get(c).push({when:n.when,goto:n.goto})}for(let e of a){let t=n.find(t=>t.name===e.from);if(e.action.move){let a=e.action.move,o=String(a.kind);if(e.bare&&n.some(e=>e.name===o)){e.slot.goto=o;continue}let s=`${e.from}_${o}`;for(let t=2;n.some(e=>e.name===s);t++)s=`${e.from}_${o}${t}`;e.slot.goto=s;let c={name:s,move:a};t.fire&&(c.fire=t.fire),n.push(c),r.set(s,[]),i.set(s,[{when:`after:1.5`,goto:e.from}]);continue}if(e.action.fire){let a=`${e.from}_fire`;for(let t=2;n.some(e=>e.name===a);t++)a=`${e.from}_fire${t}`;e.slot.goto=a,n.push({name:a,move:t.move??{kind:`hold`},fire:e.action.fire}),r.set(a,[]),i.set(a,[{when:`after:1.5`,goto:e.from}]);continue}let a=String(e.action.action);if(e.bare&&n.some(e=>e.name===a)){e.slot.goto=a;continue}let o=`${e.from}_${a}`;for(let t=2;n.some(e=>e.name===o);t++)o=`${e.from}_${a}${t}`;e.slot.goto=o;let s=a===`charge`?`charged`:`after:0.5`,c={name:o,move:t.move??{kind:`hold`}};t.moves&&(c.moves=t.moves),t.fire&&(c.fire=t.fire),n.push(c),r.set(o,[e.action]),i.set(o,[{when:s,goto:e.from}])}for(let e of n){e.move||={kind:`hold`};let t=r.get(e.name),n=i.get(e.name);t.length&&(e.enter=t),n.length&&(e.next=n)}return n.length?{start:o??n[0].name,states:n}:`the program has no states — one "NAME: move KIND ..." line per state`}var rc={CHASER:{plan:`Fodder that just chases with a wobble.`,comment:`one state: chase`},MINI:{plan:`Tiny swarm piece; chase with a tighter wobble.`,comment:`one state: swarm`},SWARM:{plan:`Boids that gather in the middle, then attack as one wave once enough kin are near (or after 5 s, so leftovers never stall).`,comment:`gather (boids+center) -> wave at kin>4 or after 5s; wave commits`},SPLITTER:{plan:`Slow tank; drifts in, then beelines once hurt.`,comment:`drift -> beeline at half hp`},SHOOTER:{plan:`Holds a band and snipes.`,comment:`one state: band + aimed`},WEAVER:{plan:`Weaves in while dodging, fires up close.`,comment:`one state: weave + dodge`},PHASER:{plan:`Hangs back, blinks beside the player, bursts, retreats.`,comment:`hang -> jump -> burst -> retreat`},SHARD:{plan:`Circles and fires, then lunges.`,comment:`circle -> lunge, loop`},BASTION:{plan:`Slow hull; its turrets do the shooting.`,comment:`one state: advance, turrets fire`},WYRM:{plan:`Snake head: sweeps at the player in wide curves so the towed body whips across the arena; never stops.`,comment:`hunt (weave) <-> circle, always moving`}};function ic(e,t){let n=(e,t)=>Object.entries(e).filter(([e,n])=>!t.includes(e)&&n!==void 0).map(([e,t])=>`${e} ${String(t)}`).join(` `),r=[...t?[`# ${t}`]:[],`start ${e.start}`];for(let t of e.states){let e=[];for(let r of t.moves??[t.move])e.push(`move ${r.kind} ${n(r,[`kind`])}`.trim());t.fire&&e.push(`fire ${t.fire.kind} ${n(t.fire,[`kind`])}`.trim());for(let r of t.enter??[])e.push(`enter ${r.action} ${n(r,[`action`])}`.trim());for(let n of t.next??[])e.push(`next ${n.when} -> ${n.goto}`);r.push(`${t.name}: ${e.join(` | `)}`)}return r.join(`
`)}function ac(e){try{return Ls(e,{grammarSource:`parts`})}catch(t){return Zs(t,e,`parts`)}}function oc(e){return e.map(e=>`${e.ref}@${e.mount}`+(Array.isArray(e.parts)&&e.parts.length?`(${oc(e.parts)})`:``)).join(`, `)}function sc(e){let t=e.trim();if(!t)return`snake: empty — write the pattern and the length, e.g. "MINI, MINI, SHOOTER x 24"`;let n=/^(.*?)(?:\s*[x×*]\s*(\d+))?\s*$/i.exec(t),r=(n?.[1]??t).trim(),i=n?.[2]?Number(n[2]):30,a=r.split(/[,|]/).map(e=>e.trim().toUpperCase()).filter(Boolean);return a.length?a.some(e=>!/^[A-Z0-9 _-]+$/.test(e))?`snake: "${r}" — the pattern is design names separated by commas, then "x LENGTH"`:{pattern:a,length:i}:`snake: no pattern — name the designs the body repeats, e.g. "MINI, MINI, SHOOTER x 24"`}function cc(e){return`${e.pattern.join(`, `)} x ${e.length}`}function lc(e){if(typeof e==`string`){let t=e.trim();if(t.startsWith(`{`))try{e=JSON.parse(t)}catch{return`behavior looks like JSON but does not parse — use the line form instead (start NAME / NAME: move ... | next ... -> ...)`}else{let n=nc(t);if(typeof n==`string`)return n;e=n}}if(!Gs(e))return`behavior must be an object {start, states: [...]}`;let t=e.states;if(!Array.isArray(t)||t.length<1)return`behavior.states must be an array of 1-8 states`;if(t.length>Bs)return`behavior has ${t.length} states (transition targets written as moves, fires or actions count too) — at most ${Bs}; merge some`;let n=[],r=new Set;for(let e of t){if(!Gs(e)||typeof e.name!=`string`||!e.name.trim())return`every state needs a string name`;let t=e.name.trim();if(r.has(t))return`duplicate state name "${t}"`;r.add(t);let i=Array.isArray(e.moves)?e.moves:Array.isArray(e.move)?e.move:[e.move];if(i.length>zs)return`state "${t}": at most ${zs} move clauses per state`;let a=[];for(let e of i){let n=fc(e,t);if(typeof n==`string`)return n;a.push(n)}let o={name:t,move:a[0]??{kind:`hold`}};if(a.length>1&&(o.moves=a),Gs(e.fire)){let n=e.fire,r=typeof n.kind==`string`?n.kind.toLowerCase():`none`;if(r=uc[r]??r,!Vs.includes(r))return`state "${t}": unknown fire kind "${r}" — use one of ${Vs.join(`, `)}`;let i={kind:r},a=$(n.count,void 0);a!==void 0&&(i.count=Math.max(1,Math.min(8,Math.round(a))));let s=$(n.spread,void 0);s!==void 0&&(i.spread=Math.max(0,Math.min(Math.PI,s)));let c=$(n.rate,void 0);c!==void 0&&(i.rate=c);let l=$(n.range,void 0);l!==void 0&&(i.range=l);let u=$(n.every,void 0);u!==void 0&&(i.every=Math.max(.25,Math.min(3,u)));let d=$(n.lead,void 0);d!==void 0&&(i.lead=d),o.fire=i}if(e.enter!==void 0){if(!Array.isArray(e.enter))return`state "${t}": enter must be an array of actions`;let n=[];for(let r of e.enter){if(!Gs(r)||typeof r.action!=`string`)return`state "${t}": every enter entry needs an action`;let e=r.action;if(!Hs.includes(e))return`state "${t}": unknown action "${e}" — use one of ${Hs.join(`, `)}`;let i={action:e};typeof r.toward==`string`&&(i.toward=r.toward),typeof r.to==`string`&&(i.to=r.to);let a=$(r.power,void 0);a!==void 0&&(i.power=a);let o=$(r.seconds,void 0);o!==void 0&&(i.seconds=o),typeof r.name==`string`&&(i.name=r.name.toUpperCase());let s=$(r.distance,void 0);s!==void 0&&(i.distance=s),n.push(i)}o.enter=n}if(e.next!==void 0){if(!Array.isArray(e.next))return`state "${t}": next must be an array of {when, goto}`;let n=[];for(let r of e.next){if(!Gs(r)||typeof r.when!=`string`||typeof r.goto!=`string`)return`state "${t}": every next entry is {when: "<condition>", goto: "<state>"}`;let e=r.when.trim();if(!Ys.test(e))return`state "${t}": bad condition "${e}" — use dist<N, dist>N, hp<F, hp>F, playerHp<F, playerHp>F, allies<N, allies>N, kin<N, kin>N, wave<N, wave>N, after:S, chance:P, watched, unwatched, hit, threatened, charged, nearCenter, farFromCenter, canDash, canBlink, canShield, canSpawn, always`;n.push({when:e,goto:r.goto.trim()})}o.next=n}n.push(o)}for(let e of n)for(let t of e.next??[]){if(r.has(t.goto))continue;let n=pc(t.goto,r);if(n)t.goto=n;else return`state "${e.name}": goto "${t.goto}" is not a state (states: ${[...r].join(`, `)})`}let i=typeof e.start==`string`&&r.has(e.start.trim())?e.start.trim():n[0].name;for(let e of n){if((e.enter??[]).some(e=>e.action===`charge`)&&!(e.next??[]).some(t=>t.when===`charged`&&t.goto!==e.name)){let t=n.indexOf(e),r=(e.next??[]).find(t=>t.goto!==e.name)?.goto??n[t+1]?.name??n.find(t=>t!==e)?.name;if(r){e.next=[{when:`charged`,goto:r},...e.next??[]];continue}return`state "${e.name}" charges but has no "next charged -> STATE" — finishing the charge is the only way out of a charging state, so give it that transition`}let t=(e.next??[]).some(t=>t.goto!==e.name);if((e.moves??[e.move]).every(e=>e.kind===`hold`)&&!t){let t=i===e.name?n.find(t=>t!==e)?.name:i;if(t){e.next=[...e.next??[],{when:`after:2`,goto:t}];continue}return`state "${e.name}" holds still and never leaves — a body cannot stop for good or "die" by program (the program runs while it is alive; death effects are stats). Give it a move or a transition out`}}let a=[],o=()=>{let e=new Set([i]),t=[i];for(;t.length;){let r=n.find(e=>e.name===t.pop());for(let n of r?.next??[])e.has(n.goto)||(e.add(n.goto),t.push(n.goto))}return e};for(let e=0;e<n.length;e++){let e=o(),t=n.find(t=>!e.has(t.name));if(!t)break;let r=n.find(e=>e.name===i);r.next=[...r.next??[],{when:`after:2.5`,goto:t.name}],a.push(`note: no transition led to state "${t.name}", so the start state "${i}" now also goes there after 2.5 s. The design is accepted as it is — do not resend it. In future designs, give every state a way in.`)}return a.length?{start:i,states:n,notes:a}:{start:i,states:n}}var uc={mine:`aimed`,mines:`aimed`,shoot:`aimed`,shootatplayer:`aimed`,shootfrom:`turrets`,shot:`aimed`,shots:`aimed`,bullet:`aimed`,bullets:`aimed`,single:`aimed`,direct:`aimed`,snipe:`lead`,laser:`lead`,beam:`lead`,volley:`burst`,salvo:`burst`,rapid:`burst`,scatter:`fan`,spray:`fan`,spread:`fan`,shotgun:`fan`,cone:`fan`,nova:`ring`,circle:`ring`,radial:`ring`,omni:`ring`,cannon:`heavy`,big:`heavy`,slug:`heavy`,rear:`backshot`,back:`backshot`,behind:`backshot`,turret:`turrets`,off:`none`,no:`none`,hold:`none`},dc={chase:[`seek`,{}],hunt:[`seek`,{}],approach:[`seek`,{}],pursue:[`seek`,{}],charge:[`seek`,{power:1}],lunge:[`seek`,{power:1}],retreat:[`flee`,{}],circle:[`orbit`,{}],drift:[`wander`,{power:.5}],roam:[`wander`,{}],patrol:[`wander`,{}],zigzag:[`seek`,{weave:1}],zig:[`seek`,{weave:1}],weave:[`seek`,{weave:.6}],dodge:[`seek`,{dodge:!0}],cross:[`bounce`,{}],swarm:[`boids`,{}],flock:[`boids`,{}],idle:[`hold`,{}],wait:[`hold`,{}],stop:[`hold`,{}],freeze:[`hold`,{}],pause:[`hold`,{}],still:[`hold`,{}],calm:[`wander`,{power:.5}],aggressive:[`seek`,{power:1}],dash:[`seek`,{power:1}],attack:[`seek`,{}],evade:[`flee`,{dodge:!0}],guard:[`band`,{}],kite:[`band`,{}]};function fc(e,t){let n=Gs(e)?e:{kind:`hold`},r=typeof n.kind==`string`?n.kind.toLowerCase():`hold`,i=dc[r];if(i&&!Rs.includes(r)&&(r=i[0],n={...i[1],...n,kind:r}),!Rs.includes(r))return`state "${t}": unknown move kind "${r}" — use one of ${Rs.join(`, `)}`;let a={kind:r},o=$(n.radius,void 0);o!==void 0&&(a.radius=Math.max(60,Math.min(500,o)));let s=$(n.min,void 0);s!==void 0&&(a.min=Math.max(40,Math.min(600,s)));let c=$(n.max,void 0);c!==void 0&&(a.max=Math.max(60,Math.min(700,c)));let l=$(n.dir,void 0);(l===-1||l===1)&&(a.dir=l);let u=$(n.speed,void 0);u!==void 0&&(a.speed=u);let d=$(n.weave,void 0);d!==void 0&&(a.weave=Math.max(0,Math.min(1,d))),Ks(n.dodge)&&(a.dodge=!0);let f=$(n.power,void 0);f!==void 0&&(a.power=Math.max(.2,Math.min(1,f)));let p=$(n.spacing,void 0);return p!==void 0&&(a.spacing=Math.max(20,Math.min(160,p))),Ks(n.kin)&&(a.kin=!0),a}function pc(e,t){let n=e=>e.toLowerCase().replace(/[^a-z0-9]/g,``),r=n(e);if(!r)return null;let i=[...t],a=i.filter(e=>n(e)===r);if(a.length===1)return a[0];let o=i.filter(e=>n(e).startsWith(r)||r.startsWith(n(e)));if(o.length===1)return o[0];let s=i.filter(e=>n(e).includes(r)||r.includes(n(e)));return s.length===1?s[0]:null}function mc(e,t,n){let r={dash:1,blink:1,shield:1,fire:2,summon:2},i=[],a=()=>n+hc(e).reduce((e,t)=>e+r[t],0);for(;a()>t;){let t=hc(e).sort((e,t)=>r[e]-r[t])[0];if(!t)break;for(let n of e.states)t===`fire`?delete n.fire:n.enter&&=n.enter.filter(e=>e.action!==(t===`summon`?`spawn`:t));i.push(t)}return i}function hc(e){let t=new Set;for(let n of e.states){n.fire&&n.fire.kind!==`none`&&n.fire.kind!==`turrets`&&t.add(`fire`);for(let e of n.enter??[])e.action===`dash`?t.add(`dash`):e.action===`blink`?t.add(`blink`):e.action===`shield`?t.add(`shield`):e.action===`spawn`&&t.add(`summon`)}return[...t]}function gc(e,t,n){let r=e=>e.replace(/[\r\n\u2028\u2029]+/g,` `);return`// ${r(t)} — ${r(n)}\n// Behavior program interpreted by /lib/fst.js (the FST director style).
import { runFst } from '/lib/fst.js';
const SPEC = ${JSON.stringify(e,null,2)};\nexport const update = runFst(SPEC);
`}var _c=`BEHAVIOR LANGUAGE: a design is a chain of STATES. Each tick the current
state's transitions are checked in order (the first true one switches
state, running its enter actions once), then its move steers and its fire
pattern fires when the cooldown allows. Write the program as TEXT, one
state per line, clauses separated by "|", no quotes, braces or brackets,
and pass it as the \`behavior\` string of design_enemy:
  start approach
  approach: move seek weave 0.4 | fire aimed range 400 | next dist<180 -> lunge
  lunge: move seek power 1 | enter dash player | next after:0.8 -> approach
move KIND: seek (at the player) | flee | intercept (lead the player) |
  orbit radius N dir 1/-1 | band min N max N dir 1/-1 (hold a distance
  band and strafe) | strafe dir 1/-1 | wander | center (go to the middle,
  then idle) | hold | bounce (straight line, reflect off walls) | escort |
  boids (flock with nearby allies: spacing N, kin true = only its own
  design; alone it wanders).
  Any move takes weave 0-1, dodge true, power 0.2-1. Two move clauses in
  one state are averaged: "move boids | move seek power 0.6" is a flock
  that drifts at the player.
fire KIND: none | aimed | lead lead BULLETSPEED | ring count N | fan
  count N spread R | spiral rate R | backshot | turrets (fire from every
  square part — free) | burst count N (N shots down one line in quick
  succession) | heavy (one big slow shot that takes 3 point-defense zaps;
  costs 3 shots of the cap, so charge first). Add range N (fire only
  within) and every S.
enter ACTION (runs once on entering the state): dash player|away|center
  [power P] | blink beside|away|center (away = an escape: it lands in
  half the time) | shield SECONDS | spawn NAME |
  fireRate SECONDS | charge SECONDS (a visible wind-up, 0.4-3 s: banks
  one second of the fire cap per second charged, so the next burst or
  heavy can exceed the cap; and the next dash becomes a lunge, blink
  lands sooner, shield lasts twice as long, spawn brings three —
  whichever comes first spends it). A dash carries ~150 px, a charged
  dash ~450 px: charge within that range of the player, or the lunge
  falls short. A full charge nothing spends within 4 s dissipates, so
  the state after "charged" must fire or use an ability, not wait.
  Several enter clauses are fine.
next COND -> STATE: dist<N, dist>N, hp<F (fraction, or points if > 1),
  hp>F, playerHp<F, playerHp>F (the player hull, same rule), allies<N,
  allies>N (other enemies within 400 px), kin<N, kin>N (of those, the
  same design as this body), wave<N, wave>N (all of these also take
  <=, >= and =), after:S, chance:P,
  watched, unwatched, hit (took damage in the last tick — NOT death; the
  program runs only while the body is alive), threatened (a player
  bullet within 120 px), charged (the charge is full), nearCenter,
  farFromCenter, canDash, canBlink,
  canShield, canSpawn, always; !COND or "not COND" negates one
  (next !threatened -> hunt). There are no other senses (no facing,
  angle or speed): use watched/unwatched for where the player looks.
  Several next clauses, checked in order. Every state must be reached
  from the start state through transitions, or it never runs.
  A next back to the SAME state re-enters it: its enter actions run
  again and its timer resets — "nest: move hold | enter spawn MINI |
  next after:2 -> nest" spawns a MINI every two seconds.
A state that charges leaves ONLY through its "next charged -> STATE"
transition (its other transitions wait): finishing the charge is the
only way out. Charge then release, as states:
  wind: move band min 260 max 340 dir 1 | enter charge 1.5 | next charged -> release
  release: move strafe dir 1 | fire burst count 6 | next after:0.7 -> wind
parts (large/boss) are text too: SHOOTER@0, SHARD@tip1, BASTION@3(SHARD@1, MINI@all)
  — REF@MOUNT, children in parentheses.
snake (large/boss): snake: MINI, MINI, SHOOTER x 24 — this design is the head,
  the named designs repeat behind it; ~30 segments typical.
Features are read off the program: any fire but none/turrets costs
"fire", dash/blink/shield/spawn actions cost theirs. 1-8 states.
A swarm that gathers, then attacks as one wave once enough of it is near
(with a timeout, so leftovers that never fill a pack still attack):
  gather: move boids kin true | move center power 0.4 | next kin>4 -> wave | next after:5 -> wave
  wave: move boids kin true | move seek power 1
Lines starting with # are comments — use them to note the idea behind a state.
GRAMMAR (EBNF):
  program  = { line } ;   line = "start" NAME | NAME ":" clauses | clauses ;
  clauses  = clause { "|" clause } ;
  clause   = "move" KIND {key value} | "fire" KIND {key value}
           | "enter" ACTION [value] {key value} | "next" cond "->" NAME ;
  cond     = ("dist"|"hp"|"playerHp"|"allies"|"kin"|"wave") ("<"|">") NUMBER
           | ("after"|"chance") ":" NUMBER
           | "watched" | "unwatched" | "hit" | "threatened" | "charged"
           | "nearCenter" | "farFromCenter"
           | "canDash" | "canBlink" | "canShield" | "canSpawn" | "always" ;
  parts    = part { "," part } ;   part = NAME "@" MOUNT [ "(" parts ")" ] ;`,vc={CHASER:{start:`hunt`,states:[{name:`hunt`,move:{kind:`seek`,weave:.5}}]},MINI:{start:`swarm`,states:[{name:`swarm`,move:{kind:`seek`,weave:.35}}]},SWARM:{start:`gather`,states:[{name:`gather`,move:{kind:`boids`,spacing:40,kin:!0},moves:[{kind:`boids`,spacing:40,kin:!0},{kind:`center`,power:.5}],next:[{when:`kin>4`,goto:`wave`},{when:`after:5`,goto:`wave`}]},{name:`wave`,move:{kind:`boids`,spacing:40,kin:!0},moves:[{kind:`boids`,spacing:40,kin:!0},{kind:`seek`,power:1}]}]},SPLITTER:{start:`drift`,states:[{name:`drift`,move:{kind:`seek`,weave:.3,power:.9},next:[{when:`hp<0.5`,goto:`beeline`}]},{name:`beeline`,move:{kind:`intercept`,speed:75}}]},SHOOTER:{start:`snipe`,states:[{name:`snipe`,move:{kind:`band`,min:250,max:340,dir:1},fire:{kind:`aimed`,range:560}}]},WEAVER:{start:`weave`,states:[{name:`weave`,move:{kind:`seek`,weave:.8,dodge:!0},fire:{kind:`aimed`,range:380}}]},PHASER:{start:`hang`,states:[{name:`hang`,move:{kind:`band`,min:300,max:380,dir:1},next:[{when:`after:1.6`,goto:`jump`}]},{name:`jump`,move:{kind:`hold`},enter:[{action:`blink`,to:`beside`},{action:`fireRate`,seconds:.25}],next:[{when:`always`,goto:`burst`}]},{name:`burst`,move:{kind:`strafe`,dir:1},fire:{kind:`fan`,count:3,spread:.35},next:[{when:`after:0.8`,goto:`retreat`}]},{name:`retreat`,move:{kind:`flee`,power:.8},enter:[{action:`fireRate`,seconds:1.4}],next:[{when:`after:1.4`,goto:`hang`}]}]},SHARD:{start:`circle`,states:[{name:`circle`,move:{kind:`orbit`,radius:230,dir:1},fire:{kind:`aimed`,range:460},next:[{when:`after:3`,goto:`lunge`}]},{name:`lunge`,move:{kind:`seek`,power:.6},enter:[{action:`dash`,toward:`player`}],next:[{when:`after:0.8`,goto:`circle`}]}]},BASTION:{start:`advance`,states:[{name:`advance`,move:{kind:`seek`,weave:.35,power:.5},fire:{kind:`turrets`,range:520}}]},WYRM:{start:`hunt`,states:[{name:`hunt`,move:{kind:`seek`,weave:.9,power:.8},next:[{when:`after:4`,goto:`circle`}]},{name:`circle`,move:{kind:`orbit`,radius:260,dir:1},next:[{when:`after:4`,goto:`hunt`}]}]}};function yc(e){let t=vc[e];return t?JSON.parse(JSON.stringify(t)):null}var bc={movement:[{id:`orbit`,brief:`ORBIT: circle the player at a fixed radius, reversing direction every few seconds`},{id:`lurk-dash`,brief:`LURK-DASH: hang back near the arena edge, then api.dash straight at the player and retreat`,cost:H.dash},{id:`strafe-band`,brief:`STRAFE BAND: hold a distance band from the player and strafe sideways along it`},{id:`ambush`,brief:`AMBUSH: sit almost still until the player is within 260px, then charge at full speed`},{id:`spiral`,brief:`SPIRAL: approach on a tightening spiral (tangent + a small inward pull)`},{id:`retreat-hurt`,brief:`RETREAT WHEN HURT: approach while hp is high; below 50% hp flee to the far side of the arena`},{id:`escort`,brief:`ESCORT: fly in formation beside the nearest ally from s.allies; charge only when no ally is near`},{id:`zigzag`,brief:`ZIGZAG: advance in hard 90-degree switchbacks, changing direction on a timer`},{id:`bounce`,brief:`BOUNCE: fly in a straight line and reflect off arena walls like a billiard ball, never steering toward the player`},{id:`blink`,brief:`BLINK: every few seconds api.blink to a point beside the player, then drift away`,cost:H.blink},{id:`cross-arena`,brief:`CROSS: pick a point on the opposite wall, cross the arena through the player, repeat`},{id:`drift-wander`,brief:`WANDER: drift on random headings, turning toward the player only when the player faces away`},{id:`swarm`,brief:`SWARM: flock with its own kind (boids, kin) and gather in the middle; once kin>4 are near, the whole pack attacks as one wave`,classes:[`tiny`,`small`]},{id:`charge-lunge`,brief:`CHARGE-LUNGE: hold a band from the player, charge up (enter charge), then dash at the player once charged — a ~450 px lunge`,cost:H.dash},{id:`escape-blink`,brief:`ESCAPE BLINK: press the player, and blink away the moment a bullet comes close (threatened); return after a beat`,cost:H.blink},{id:`wall-runner`,brief:`WALL RUNNER: fly along the arena walls (bounce), cutting inward at the player only when unwatched`}],attack:[{id:`none`,brief:`no shooting (attackCooldown 0) — pressure comes from movement alone`,cost:0},{id:`aimed`,brief:`AIMED: single shots straight at the player`,cost:H.fire},{id:`lead`,brief:`LEAD: predictive shots aimed where the player will be (api.aimAtPlayer(bulletSpeed))`,cost:H.fire},{id:`ring`,brief:`RING: a full ring of bullets in every direction`,cost:H.fire},{id:`spiral`,brief:`SPIRAL: one shot per volley at an angle that advances every tick, sweeping the arena`,cost:H.fire},{id:`burst`,brief:`BURST: a 3-shot fan, then a long pause`,cost:H.fire},{id:`panic`,brief:`PANIC FIRE: never shoots until hp drops below half, then fires a ring every volley`,cost:H.fire},{id:`backshot`,brief:`BACKSHOT: fires away from the player while retreating, dropping bullets in its wake`,cost:H.fire},{id:`mine`,brief:`MINES: drop slow bullets (bulletSpeed 80, fire aimed) that linger where the player will pass`,cost:H.fire},{id:`turrets`,brief:`TURRETS: no fire of its own — its shooting parts fire via api.shootFrom (free); use turrets(s) from /lib/aim.js`,classes:[`large`,`boss`],cost:0},{id:`charged-burst`,brief:`CHARGED BURST: charge up (enter charge ~1.5 s) while keeping distance, then release one long burst (fire burst count 6) and back off`,cost:H.fire},{id:`heavy`,brief:`HEAVY SHOT: charge up, then fire one heavy shot (fire heavy) that point defense must zap three times; slow, deliberate`,cost:H.fire,classes:[`medium`,`large`,`boss`]},{id:`fan-close`,brief:`CLOSE FAN: no fire at range; inside 200 px a wide 5-shot fan every volley`,cost:H.fire}],gimmick:[{id:`dodge`,brief:`DODGE: sidestep incoming bullets from s.threats`},{id:`enrage`,brief:`ENRAGE: move and fire faster as hp drops`},{id:`shield-pulse`,brief:`SHIELD PULSE: api.shield for a moment whenever a threat is close`,cost:H.shield},{id:`summon`,brief:`SUMMON: api.spawn a lower-class ally every few seconds while alive`,cost:H.summon},{id:`ring-death`,brief:`RING ON DEATH: set deathEffect "ring" — a bullet ring when destroyed`,cost:H.death},{id:`phase`,brief:`PHASES: alternate a calm phase and an aggressive phase on a timer, changing both movement and fire`},{id:`coward`,brief:`COWARD: flee when the player looks at it (player angle toward it), attack from behind`},{id:`facing-freeze`,brief:`FREEZE: stop dead whenever the player is facing it (watched); move only while unwatched`},{id:`pack-courage`,brief:`PACK COURAGE: timid alone (keep distance) but bold once kin>2 are near (close in); count its own kind`},{id:`charged-shield`,brief:`CHARGED SHIELD: charge up, then raise a long shield (charged shields last twice as long) and advance behind it`,cost:H.shield},{id:`low-hull-hunter`,brief:`HUNTER: hang back while the player hull is high; when playerHp is below half, close in relentlessly`},{id:`none`,brief:`no gimmick — do the movement and attack cleanly`}]};function xc(){let e=[];for(let t of fn)t.brief&&e.push(t.brief);for(let t of V())t.def.brief&&e.push(t.def.brief);for(let t of ts())t.brief&&e.push(t.brief);return e}function Sc(e,t,n,r){let i=bc[e].filter(e=>(!e.classes||!t||e.classes.includes(t))&&(e.cost??0)<=r),a=new Map;for(let t of n)a.set(t[e],(a.get(t[e])??0)+1);let o=Math.min(...i.map(e=>a.get(e.id)??0)),s=i.filter(e=>(a.get(e.id)??0)===o);return s[Math.floor(Math.random()*s.length)]}function Cc(e){let t=xc(),n=e??`medium`,r=qn[n]-(n===`large`||n===`boss`?H.parts:0),i=Sc(`attack`,e,t,r);r-=i.cost??0;let a=Sc(`movement`,e,t,r);r-=a.cost??0;let o=Sc(`gimmick`,e,t,r),s={movement:a.id,attack:i.id,gimmick:o.id};return t.some(e=>wc(e,s))&&(s.gimmick=Sc(`gimmick`,e,[...t,s],r).id),s}function wc(e,t){return e.movement===t.movement&&e.attack===t.attack&&e.gimmick===t.gimmick}function Tc(e,t){return bc[e].find(e=>e.id===t)?.brief??t}function Ec(e){return[`DESIGN BRIEF (required — the brain must visibly do all three):`,`- movement: ${Tc(`movement`,e.movement)}`,`- attack: ${Tc(`attack`,e.attack)}`,`- gimmick: ${Tc(`gimmick`,e.gimmick)}`].join(`
`)}function Dc(e){return`${e.movement} / ${e.attack} / ${e.gimmick}`}var Oc=`modulepreload`,kc=function(e,t){return new URL(e,t).href},Ac={},jc={},Mc=function(e){return e.pathname.endsWith(`.css`)},Nc=function(e,t,n){if(t in e)return e[t];let r=n();if(!r){e[t]=void 0;return}let i=r.then(()=>{e[t]=void 0},n=>{throw delete e[t],n});return e[t]=i,i},Pc=function(e,t,n){let r=Promise.resolve();if(t&&t.length>0){let e,i=document.querySelector(`meta[property=csp-nonce]`),a=i?.nonce||i?.getAttribute(`nonce`);function o(e){return Promise.all(e.map(e=>Promise.resolve(e).then(e=>({status:`fulfilled`,value:e}),e=>({status:`rejected`,reason:e}))))}function s(e){return import.meta.resolve?new URL(import.meta.resolve(e)):new URL(e,import.meta.url)}r=o(t.map(t=>{t=kc(t,n);let r=s(t),i=Mc(r);return Nc(Ac,r.href,()=>{if(e===void 0){e={all:new Set,styles:new Set};let t=document.getElementsByTagName(`link`);for(let n=t.length-1;n>=0;n--){let r=t[n];e.all.add(r.href),r.rel===`stylesheet`&&e.styles.add(r.href)}}let t=i?e.styles:e.all,n=i?jc[r.href]:void 0;if(!n&&t.has(r.href))return;let o=document.createElement(`link`);if(o.rel=i?`stylesheet`:Oc,i||(o.as=`script`),o.crossOrigin=``,o.href=r.href,a&&o.setAttribute(`nonce`,a),n&&delete jc[r.href],n?.isConnected?n.replaceWith(o):document.head.appendChild(o),i)return new Promise((e,t)=>{let n=i=>{o.removeEventListener(`load`,n),o.removeEventListener(`error`,n),i.type===`error`?(jc[r.href]=o,t(Error(`Unable to preload CSS for ${r}`))):e(i)};o.addEventListener(`load`,n),o.addEventListener(`error`,n)})})}).filter(e=>e!==void 0))}function i(e){let t=new Event(`vite:preloadError`,{cancelable:!0});if(t.payload=e,window.dispatchEvent(t),!t.defaultPrevented)throw e}return r.then(t=>{for(let e of t||[])e.status===`rejected`&&i(e.reason);return e().catch(i)})},Fc=()=>d.state,Ic={name:`design_enemy`,description:`Create an enemy from a behavior program (see BEHAVIOR LANGUAGE) plus its stats. The engine validates the program, simulates it, checks the class budget and stages the design.`,parameters:{type:`object`,properties:{plan:{type:`string`,description:`FIRST, one or two sentences: the idea, how it satisfies the brief, and which states. Your only place to think.`},name:{type:`string`,description:`Short unique enemy name`},description:{type:`string`,description:`Scan-data blurb shown to the player`},sides:{type:`integer`,description:`Polygon sides, 3-8`},radius:{type:`number`,description:`Body radius in px, 8-30`},toughness:{type:`number`,description:`HP multiplier 0.5-1.5 on the engine-computed class hp (default 1)`},speed:{type:`number`,description:`Max speed px/s, 40-260`},points:{type:`integer`,description:`Score value, 50-600`},attackCooldown:{type:`number`,description:`Seconds between shots, 0-3 (0 = passive)`},bulletSpeed:{type:`number`,description:`Bullet speed px/s, 120-420`},irregular:{type:`boolean`,description:`On/off: a deliberately misshapen silhouette (default false; most designs are regular)`},spikes:{type:`number`,description:`Stellation 0-1: 0.3 serrated, 0.6 a star, 1 long thorns`},symmetry:{type:`integer`,description:`Rotational symmetry 2-5; omit for none`},mirror:{type:`boolean`,description:`Mirror symmetry across the nose axis (outline and single mounts reflected)`},bulletSize:{type:`number`,description:`Projectile radius px, 2-10`},aspect:{type:`number`,description:`Arm length as a multiple of radius, 1-3 (1 = plain polygon)`},aspectSymmetry:{type:`integer`,description:`Arms the aspect stretches into, 1-6 (2 = elongated, 1 = teardrop, 3+ = star); tips are mounts "tip0".."tipN-1"`},nose:{type:`string`,description:`What leads on the nose axis when facing player/heading: "corner" (vertex 0, default) or "edge" (edge 0 and its spike lead — a stellated body points a thorn forward). On a 3-sided body the edge spikes outreach the corner nose, so a spiky triangle that should point forward wants nose "edge" or spikes under 0.3`},facing:{type:`string`,description:`"spin" | "player" (nose tracks the player) | "heading" (nose follows velocity)`},deathEffect:{type:`string`,description:`none | ring (bullet ring). To release enemies on death, carry them as parts`},parts:{type:`string`,description:`Composite body as TEXT: REF@MOUNT, REF@MOUNT(CHILD@MOUNT, ...) e.g. SHOOTER@0, SHARD@tip1 (large/boss only)`},color:{type:`string`,description:`Optional colour, hex ("#ff3b3b") or a name (red, orange, gold, green, teal, cyan, blue, purple, magenta, pink...). A player request that names a colour gets it; otherwise it is used only when no design already wears that hue, else the engine assigns one`},snake:{type:`string`,description:`SNAKE body (LARGE or BOSS only): this design is the HEAD; the body is a repeated pattern of existing designs, then x and the length, e.g. "MINI, MINI, SHOOTER x 24" (4-40 segments, ~30 typical). A LARGE snake uses single-shape segments; a BOSS snake may make up to 20% of its segments composite designs. Segments follow the head; a dead segment frees everything behind it as loose enemies. Counts as carrying (cost 2)`},behavior:{type:`string`,description:`The behavior program as TEXT: one state per line, clauses separated by |, no quotes or braces — see BEHAVIOR LANGUAGE`}},required:[`name`,`description`,`sides`,`radius`,`speed`,`points`,`behavior`]}};function Lc(){return[Ic]}var Rc={name:`set_theme`,description:`Set the theme for the upcoming 10-wave set. Every design in that set will be asked to fit it.`,parameters:{type:`object`,properties:{title:{type:`string`,description:`Two or three words, e.g. "Glass Hornets", "Rust Tide"`},description:{type:`string`,description:`One sentence: who these enemies are and what makes the set feel different`},look:{type:`string`,description:`One phrase on silhouettes: sides, arms, spikes, symmetry, size`},play:{type:`string`,description:`One phrase on how they move and fight (ranges, patterns, tempo)`}},required:[`title`,`description`,`look`,`play`]}};function zc(e){let t=Ke(e),n=Ze().map(e=>`waves ${Ke(e.set).from}-${Ke(e.set).to}: ${e.title} (${e.look}; ${e.play})`),r=V().filter(e=>e.success).map(e=>e.def.name);return[`Waves ${t.from}-${t.to} are a new SET of ten waves. Invent its THEME: a coherent enemy faction or idea that the`,`whole set will be built around — every design requested during it must fit the theme in name, description,`,`silhouette (sides, arms, spikes, symmetry) and behavior (ranges, patterns, tempo). Make it distinct from the`,n.length?`previous themes: ${n.join(`; `)}.`:`unthemed opening waves (the greyscale roster).`,r.length?`Existing designs (the new set replaces them): ${r.slice(-12).join(`, `)}.`:``,`Call set_theme now with title, description, look and play.`].filter(Boolean).join(`
`)}var Bc=null;function Vc(){if(Bc)return Bc;Bc=[];for(let e of[...fn,xn]){let t=yc(e.name);if(!t)continue;let n=rc[e.name],r={...n?{plan:n.plan}:{},name:e.name,description:e.description,sides:e.sides,radius:e.radius,maxHp:e.maxHp,speed:e.speed,points:e.points,attackCooldown:e.attackCooldown,bulletSpeed:e.bulletSpeed,behavior:ic(t,n?.comment)};e.aspect!==void 0&&(r.aspect=e.aspect),e.aspectSymmetry!==void 0&&(r.aspectSymmetry=e.aspectSymmetry),e.facing!==void 0&&(r.facing=e.facing),e.parts&&(r.parts=oc(e.parts)),e.snake&&(r.snake=cc(e.snake)),Bc.push({name:`design_enemy`,args:r,response:{ok:!0,name:e.name,status:`staged`}})}return Bc}function Hc(){let e=[];for(let t of Vc())e.push({role:`assistant`,content:``,tool_calls:[{type:`function`,function:{name:t.name,arguments:t.args}}]}),e.push({role:`tool`,content:[{type:`tool_response`,name:t.name,response:t.response}]});return e}var Uc=12e3,Wc=[{label:`preface.tools (wrapped FunctionTool)`,config:()=>({preface:{messages:[{role:`system`,content:ql()},...Hc()],tools:Lc().map(e=>({type:`function`,function:e})),extra_context:{enable_thinking:Ds()}},enableConstrainedDecoding:vs().constrainedDecoding,sessionConfig:{maxOutputTokens:Uc}})},{label:`preface without tools`,config:()=>({preface:{messages:[{role:`system`,content:ql()},...Hc()],extra_context:{enable_thinking:Ds()}},sessionConfig:{maxOutputTokens:Uc}})}],Gc=new Map,Kc=e=>[...Gc.values()].filter(t=>t.mode===e).length;function qc(){return 1}var Jc=0;function Yc(e,t){d.floaters=d.floaters.filter(e=>!e.txt.startsWith(`AI DIRECTOR`)),k(d.W/2,d.H*.24,e,t,14,2.5)}var Xc=12e4,Zc=!1,Qc=!1,$c=null;async function el(){let{ensureLlmTemplate:e,resetLlmTemplate:t}=await Pc(async()=>{let{ensureLlmTemplate:e,resetLlmTemplate:t}=await import(`./llm-C92M2kTp.js`);return{ensureLlmTemplate:e,resetLlmTemplate:t}},[],import.meta.url);for(let n of Wc){let r=performance.now();try{let t=await e(n.config);return B(null,`template: conversation created (${n.label}${n.label.includes(`tools`)&&vs().constrainedDecoding?`, constrained decoding`:``})`),await t.sendMessage(`You have absorbed the reference implementations. Reply with exactly: READY`),B(!0,`template ready (${n.label}) in ${Math.round(performance.now()-r)}ms`),t}catch(e){B(!1,`template variant "${n.label}" failed: ${String(e).slice(0,100)}`),await t()}}throw Error(`all template variants failed`)}async function tl(){if(Zc||Qc){Zc=!1,Qc=!1,$c=null;let{resetLlmTemplate:e}=await Pc(async()=>{let{resetLlmTemplate:e}=await import(`./llm-C92M2kTp.js`);return{resetLlmTemplate:e}},[],import.meta.url);await e()}return $c||=el().catch(e=>{throw $c=null,e}),$c}var nl=60,rl=nl;function il(){rl=nl}function al(){let e=Math.round(30*d.stats.lastRoundDps),t=Math.min(Math.round(rl*1.5),Math.max(rl,e));return rl=t,t}function ol(){return Math.round(rl*.5)}function sl(){let e=e=>V().filter(t=>t.success&&t.def.enemyClass===e).length+ts().filter(t=>t.enemyClass===e).length+[...Gc.values()].filter(t=>t.mode===`enemy`&&t.cls===e).length;if(e(`tiny`)<1)return`tiny`;if(e(`small`)<1)return`small`;if(e(`medium`)<2)return`medium`;if(e(`large`)<1)return`large`;let t=[[`tiny`,.5],[`small`,1],[`medium`,1],[`large`,Math.min(1,.5+d.wave*.03)]],n=Math.random()*t.reduce((e,[,t])=>e+t,0);for(let[e,r]of t)if(n-=r,n<=0)return e;return`medium`}function cl(e){let t=ol();return e===`tiny`?{minRadius:5,maxRadius:9,hpMax:Math.min(3,t)}:e===`small`?{minRadius:10,maxRadius:15,hpMax:Math.min(12,t)}:e===`medium`?{minRadius:13,maxRadius:22,hpMax:Math.min(Math.round(t*.7),60)}:{minRadius:22,maxRadius:30,hpMax:t}}function ll(e){return e.mode===`boss`?`BOSS`:e.mode===`theme`?`theme for waves ${Ke(e.set).from}-${Ke(e.set).to}`:e.mode===`custom`?`requested enemy "${e.request.slice(0,40)}${e.request.length>40?`…`:``}"`:e.cls+` enemy`}var ul=[],dl=4;function fl(e){let t=e.trim().slice(0,400);t&&(d.state===`menu`||d.state===`gameover`?B(null,`start a run first — requests go to the arena`):Gc.size>=qc()?(ul.push(t),B(null,`director busy — "${t.slice(0,40)}" queued (${ul.length} waiting)`)):Cl({mode:`custom`,request:t},`manual`))}var pl=24e4,ml=0;function hl(e,t){if(Gc.has(e)){for(Gc.delete(e),t&&B(!1,t);ul.length&&Gc.size<qc()&&d.state!==`menu`&&d.state!==`gameover`&&Cl({mode:`custom`,request:ul.shift()},`manual`););Sl()}}function gl(){return V().filter(e=>e.success&&e.def.enemyClass!==`boss`).length+$o()}var _l=0,vl=0,yl=null;function bl(){_l++;let e=Math.min(3e5,15e3*2**(_l-1));vl=performance.now()+e,B(null,`director: ${_l} consecutive failure${_l>1?`s`:``} — next attempt in ${Math.round(e/1e3)}s`,!0),yl!==null&&clearTimeout(yl),yl=window.setTimeout(()=>{yl=null,Sl()},e+50)}function xl(){_l=0,vl=0}function Sl(){if(Al&&d.state!==`menu`&&d.state!==`gameover`&&!(performance.now()<vl))for(;Gc.size<qc();){let e=Xe(d.wave),t=!1;if(e!==null){if(Kc(`theme`))break;t=Cl({mode:`theme`,set:e},`auto`)}else $o()+Kc(`enemy`)<Go()?t=Cl({mode:`enemy`,cls:sl()},`auto`):!es()&&!Kc(`boss`)&&gl()>=3&&(t=Cl({mode:`boss`},`auto`));if(!t)break}}function Cl(e,t){if(d.state===`menu`||d.state===`gameover`)return!1;if(Gc.size>=qc())return t===`manual`&&B(null,`director busy — request ignored`),!1;let n=++ml;return Gc.set(n,e),El(n,e),B(null,`${t===`auto`?`buffer: `:``}${ll(e)} requested (wave ${Math.max(1,d.wave)}, buffer ${$o()}/${Go()}${es()?` + boss`:``}${Gc.size>1?`, ${Gc.size} in flight`:``})`),t===`manual`&&Yc(`AI DIRECTOR: DESIGNING ${ll(e).toUpperCase()}...`,e.mode===`boss`?`#ff4dd2`:`#c9fbff`),Hl(e.mode,e.cls,t===`manual`,n,e.mode===`theme`?e.set:void 0,e.mode===`custom`?e.request:void 0).catch(e=>{let n=String(e);/busy/i.test(n)?(Jc++,B(null,`director busy — waiting for the next request`),Jc>=2&&(Jc=0,Qc=!0,B(null,`busy streak — template will be rebuilt on the next request`))):(B(!1,`${t===`auto`?`buffer `:``}generation failed: `+n.slice(0,400)),t===`auto`&&bl(),t===`manual`&&Yc(`AI DIRECTOR OFFLINE`,`#ff5cf4`),console.error(`[llm-director]`,e))}).finally(()=>{Dl(n),hl(n,``)}),!0}var wl=new Map,Tl=2e4;function El(e,t){Dl(e),wl.set(e,setTimeout(()=>{wl.delete(e);let n=Vl.get(e);n&&(n.stopTurn=!0,n.cancelStream?.()),Qc=!0;let r=(n?.spawned??0)>0;B(r?null:!1,`generation watchdog: ${ll(t)} took over ${pl/1e3}s — ${r?`its design had landed; the rest of the turn is cut`:`the turn is cut`}`),wl.set(e,setTimeout(()=>{wl.delete(e),Gc.has(e)&&hl(e,`generation watchdog: ${ll(t)} did not stop — released the director`)},Tl))},pl))}function Dl(e){let t=wl.get(e);t!==void 0&&clearTimeout(t),wl.delete(e)}function Ol(){Cl({mode:`enemy`,cls:sl()},`manual`)}function kl(){Cl({mode:`boss`},`manual`)}var Al=!0;function jl(e){Al=e,Sl()}function Ml(){return Al}function Nl(e){return e>=10&&e%10==0}function Pl(){if(!Al)return;let e=0;for(let t=0;t<Ko();t++){let t=Zo();if(!t)break;_a(t.def),Kt(t.def.name,t.fingerprint),B(!0,`${t.def.name}: released from the buffer (wave ${d.wave})`),e++}if(e||B(null,`buffer empty at wave ${d.wave} — the director is behind`),Nl(d.wave)){let e=Qo();if(e)pu(e.def);else{let e=Mn();ha(e),Tn(e)&&qt(e),B(null,`boss wave ${d.wave} with no staged boss — ${e.name} stands in`)}}Sl()}async function Fl(e,t,n=()=>!1,r){let i=e.getReader();r?.(()=>void i.cancel().catch(()=>void 0));let a=``,o=``,s=!1;for(;;){if(n()){await i.cancel().catch(()=>void 0);break}let{done:e,value:r}=await i.read();if(e)break;let c=r.channels?.thought;c&&(o+=c,yt(`thought`,c));let l=t(r);if(l&&(a+=l,yt(`chunk`,l),Rl(a))){s=!0,await i.cancel().catch(()=>void 0);break}}return s?{full:a,thoughts:o,runaway:s}:{full:a,thoughts:o}}var Il=12e3,Ll=4;function Rl(e){if(e.length>Il)return!0;if(e.length<640)return!1;let t=e.slice(-160),n=0;for(let r=e.indexOf(t);r>=0&&n<Ll;r=e.indexOf(t,r+1))n++;return n>=Ll}Ts(()=>{Qc=!0,B(null,`thinking: ${Os()} — conversation will be rebuilt`)});function zl(e){let t=e;for(let n=2;En(t)||ts().some(e=>e.name===t);n++)t=`${e} ${n}`;return t}function Bl(e,t){let n=Object.values(e.strikes).reduce((e,t)=>e+t,0);return e.strikes[t]>=1||n>=2}var Vl=new Map;async function Hl(e,t,n,r,i,a){let o={spawned:0,lastRejection:null,program:null,stash:null,lastKey:null,repeats:0,stopTurn:!1,waivePlan:!1,programNotes:[],cancelStream:null,strikes:{plan:0,classes:0,budget:0,radius:0,snake:0}};Vl.set(r,o);try{await Wl(e,t,n,o,r,i,a)}catch(s){let c=String(s);if(o.spawned===0&&r===ml&&!Qc&&/BindingError|deleted object/i.test(c)){B(!1,`template conversation lost — rebuilding and retrying`),Qc=!0,await Wl(e,t,n,o,r,i,a);return}throw s}finally{Vl.delete(r)}}function Ul(e,t,n,r){xl();let i=zl(e.name);i!==e.name&&(B(null,`${e.name} renamed ${i}: a concurrent run took the name`),e.name=i),e.themeSet=qe(Math.max(1,d.wave)),r?n===`boss`||n===`custom`&&e.enemyClass===`boss`?pu(e):(_a(e),Kt(e.name,t)):(n===`boss`?Xo({def:e,fingerprint:t}):Yo({def:e,fingerprint:t}),Yc(`AI DIRECTOR: ${e.name} READY (${$o()}/${Go()}${es()?` + BOSS`:``})`,`#c9fbff`))}async function Wl(e,t,n,r,i,a,o){let s=performance.now();Yi();let c=e===`custom`,l=c?null:Cc(e===`boss`?`boss`:t);l&&B(null,`brief: ${Dc(l)}`);let u=!c&&(e===`boss`||t===`large`)&&Math.random()<$l()?eu(e===`boss`):null,d=u?null:e===`boss`?Fo(`boss`):t===`large`?Fo(`large`):null;d&&B(null,`body plan: ${Wo(d)}`),u&&B(null,`snake plan: ${u.length} segments, pattern of ${u.patternLen}${u.composites?`, up to ${u.composites} composite`:``}`);let f=(e,t)=>typeof e[t]==`string`?e[t].trim():``,p=()=>Fc()===`gameover`||Fc()===`menu`,m={ok:!1,error:`the run is over; stop creating enemies`},h=e===`boss`||c?6:4,g=c?dl:1,_=c?`this request's limit of ${dl} designs is reached; stop calling the tool`:`an enemy was already created; stop calling the tool`,v=async(i,a,o)=>{let s=(e,t=e)=>(r.lastRejection=e,/does not match the BODY PLAN/.test(e)?r.strikes.plan++:/cannot carry|cannot be a node hub/.test(e)?r.strikes.classes++:/feature budget exceeded/.test(e)?r.strikes.budget++:/far outside the .* window/.test(e)?r.strikes.radius++:/this request is for a SNAKE/.test(e)&&r.strikes.snake++,o(t,!1),B(!1,`${a}: ${t}`),{ok:!1,error:e});l&&(i.brief=l);let f=[...r.programNotes];if(u&&!i.snake){let t=Bl(r,`snake`)?Zl(u,e===`boss`?`boss`:`large`,i.name):null;if(!t)return s(`this request is for a SNAKE: pass the snake argument (a pattern of existing designs, then x and the length, e.g. "MINI, MINI, SHOOTER x ${u.length}"); parts on the head are optional`);i.snake=t,f.push(`snake body added: ${t.pattern.join(`, `)} x ${t.length} (the request was for a snake; pass the snake argument yourself next time)`)}if(i.snake&&i.snake.length<12&&!c){let e=u?.length??30;f.push(`snake length ${i.snake.length} -> ${e} (the number after x is the total number of segments; the pattern repeats to fill it)`),i.snake.length=e}if(i.snake&&!c){let t=nr(i,e===`boss`?`boss`:`large`);t&&f.push(t)}if(!c&&(Bl(r,`plan`)&&d&&!r.waivePlan&&(r.waivePlan=!0,B(null,`${i.name}: body plan waived — the design keeps its own parts tree`)),Bl(r,`classes`))){let n=[];tr(i.parts,e===`boss`?`boss`:t,n)&&(r.waivePlan=!0),f.push(...n)}if(c)i.custom=!0,i.enemyClass=Yl(i),i.features=[...Kn],delete i.toughness;else if(e===`boss`){let e=mu(i,r.waivePlan?null:d);if(e)return s(e+(i.program&&/feature budget exceeded/.test(e)?` Features are read off the behavior program: remove the enter clause (dash / blink / shield / spawn / charge) or the fire clause you are dropping, or the deathEffect argument.`:``))}else{let e=lu(i,t,r.waivePlan?null:d,Bl(r,`radius`));if(`error`in e)return s(e.error+(i.program&&/feature budget exceeded/.test(e.error)?` Features are read off the behavior program: remove the enter clause (dash / blink / shield / spawn / charge) or the fire clause you are dropping, or the deathEffect argument.`:``));f.push(...e.adjusted)}for(let e of f)B(null,`${i.name}: adjusted ${e}`);let h=await Ki(i);if(p())return o(`run ended during validation`,!1),m;if(!h.ok){let e=/Error|exception|undefined|null/i.test(h.reason);return s(`brain failed the 6s movement simulation: ${h.reason}.`+(h.stateTrace?` ${au(h.stateTrace)}`:e?` The brain threw — fix the code (helpers take the arguments their docs show: blend takes [vector, weight] pairs, drive takes api and a vector).`:` The enemy must actively move every tick via api.acc or api.vel.`),`simulation failed (${h.reason})`)}let _=c?null:ar(i,h.used)??iu(h,l,i.program)??(e===`boss`?null:i.program?su(i):cu(i,h));if(_)return s(_);r.spawned++,r.lastRejection=null,Ul(i,h.fingerprint,e,n);let v=n?`spawned`:`staged`;return o(v,!0),B(!0,`${i.name}: ${v}${a===i.name?``:` from ${a}`} (sim moved ${Math.round(h.moved)}px)`),{ok:!0,name:i.name,class:i.enemyClass??null,radius:i.radius,maxHp:i.maxHp,...f.length?{adjusted:f}:{},simMovedPx:Math.round(h.moved),status:n?`spawned`:`staged for an upcoming wave`,...c&&r.spawned<g?{next:`spawned. If the player's request calls for more, design the next one now (${g-r.spawned} left; ${i.name} can be a part of it); otherwise stop.`}:{}}},y=async e=>{if(p())return m;if(r.spawned>=g)return{ok:!1,error:_};let t=r.stash?{...r.stash,...e}:e,{plan:n,...i}=t,a=JSON.stringify(i);if(a===r.lastKey){if(r.repeats++,r.repeats===1&&!r.waivePlan&&/does not match the BODY PLAN/.test(r.lastRejection??``))r.waivePlan=!0,r.repeats=0,B(null,`${f(t,`name`)||f(t,`path`)}: body plan waived — the design keeps its own parts tree`);else if(r.repeats>=2)return r.stopTurn=!0,r.lastRejection=`${r.lastRejection??`the same failure`} You sent this exact design three times; it can never pass as it is. Change the design itself — a different move, state chain, parts or stats — not just the wording.`,{ok:!1,error:`STOP: this is the same design a third time; it fails the same way every time. Do not call the tool again this turn.`};else return{ok:!1,error:`you resubmitted the SAME design; it will fail the same way (${r.lastRejection??`see above`}). Change the program — a different move in the state that holds, a different transition, or a different state chain.`}}r.lastKey=a,r.repeats=0;let o=await b(t),s=!!o&&typeof o==`object`&&!Array.isArray(o)&&o.ok===!1;return r.stash=s?t:null,s&&typeof o.error==`string`&&(o.error+=` (The rest of the design is kept: resend only the fields you change.)`),o},b=async t=>{let n=f(t,`path`),i=ds(n);if(i===null)return{ok:!1,error:`no such file: ${n} — write it first with the write tool`};let a=f(t,`description`),o=yu({...t,code:i},hr(e===`boss`),h,c);return typeof o!=`string`&&r.program&&(o.program=r.program),typeof o==`string`?(r.lastRejection=o,ft(n,a,i,o,!1),B(!1,`${n}: ${o}`),{ok:!1,error:o}):v(o,n,(e,t)=>ft(o.name,a,i,e,t))},x=e=>{St(e),e.status===`started`?B(null,`tool ${e.name} running…`):e.status===`error`&&B(!1,`tool ${e.name} error: ${e.error??``}`)},S={set_theme:async e=>{if(a===void 0)return{ok:!1,error:`no theme was requested`};let t=vu(e.title,``).slice(0,40),n=vu(e.description,``).slice(0,200),i=vu(e.look,``).slice(0,160),o=vu(e.play,``).slice(0,160);if(!t||!n||!i||!o)return{ok:!1,error:`set_theme needs title, description, look and play — all non-empty strings`};Ye({set:a,title:t,description:n,look:i,play:o}),r.spawned++,xl();let s=Ke(a);return B(!0,`theme for waves ${s.from}-${s.to}: ${t} — ${n}`),Yc(`WAVES ${s.from}-${s.to}: ${t.toUpperCase()}`,`#ffd24d`),{ok:!0,set:a,title:t}},design_enemy:async n=>{if(p())return m;if(r.spawned>=g)return{ok:!1,error:_};let i=r.stash?{...r.stash,...n}:n,a=lc(i.behavior);if(typeof a==`string`)return r.stash=i,r.lastRejection=`behavior program rejected: ${a}`,B(!1,r.lastRejection),{ok:!1,error:r.lastRejection+` (The rest of the design is kept: resend only the fields you change.)`};let o=vu(i.name,`PHANTOM`).replace(/[^A-Za-z0-9 _-]/g,``).trim()||`PHANTOM`,s=vu(i.description,``),l=`/enemies/${o.toLowerCase().replace(/[^a-z0-9]+/g,`_`)}.js`,{behavior:u,...d}=i,f=e===`boss`?`boss`:t;if(f&&!c&&Bl(r,`budget`)){let e=e=>Array.isArray(e)?e.length>0:typeof e==`string`&&!/^\s*(n\/a|null|none|no|false|-|0)?\s*$/i.test(e),t=e(d.parts)||e(d.snake),n=String(d.deathEffect??`none`).toLowerCase()!==`none`,r=qn[f],i=(t?H.parts:0)+(n?H.death:0),s=mc(a,r,i),c=()=>hc(a).reduce((e,t)=>e+H[t],0);n&&i+c()>r&&(d.deathEffect=`none`,i-=H.death,s.push(`deathEffect`)),t&&!d.snake&&f!==`large`&&f!==`boss`&&i+c()>r&&(delete d.parts,s.push(`parts`)),s.length&&B(null,`${o}: trimmed to the ${f.toUpperCase()} budget — dropped ${s.join(`, `)}`)}r.programNotes=a.notes??[],delete a.notes;for(let e of r.programNotes)B(null,`${o}: ${e}`);return us(l,gc(a,o.toUpperCase(),s)),r.program=a,y({...d,path:l,features:hc(a)})}},C=(e===`theme`?[Rc]:Lc()).map(e=>{let t=S[e.name];if(!t)throw Error(`no executor for tool ${e.name}`);return{...e,execute:async e=>t(e)}}),{messageText:ee}=await Pc(async()=>{let{messageText:e}=await import(`./llm-C92M2kTp.js`);return{messageText:e}},[],import.meta.url),{AutoToolChat:w}=await Pc(async()=>{let{AutoToolChat:e}=await import(`./dist-CiYpkXrW.js`);return{AutoToolChat:e}},[],import.meta.url),te=await tl(),T=new w({engine:{createConversation:async()=>te},tools:C,recurringToolCallLimit:12,onToolProgress:x}),ne=async e=>{let t=await Fl(T.sendMessageStreaming(e),ee,()=>r.stopTurn,e=>r.cancelStream=e);return r.cancelStream=null,t.runaway&&(r.stopTurn=!0,r.lastRejection=`your reply ran away, repeating the same lines over and over, and was cut off. Call design_enemy ONCE with the complete design — every state written a single time.`,B(!1,`the reply repeated itself and was cut off after ${t.full.length} characters`)),r.stopTurn&&(Qc=!0),t},E=e===`theme`?zc(a??0):c?Xl(o??``):nu(e,t,l,d,u),D=async e=>{r.stopTurn=!1,yt(`begin`,``,0);try{return await ne(e)}catch(e){let t=String(e);if(!/parse tool call/i.test(t))throw e;return r.lastRejection=`the engine could not parse your tool call (${t.replace(/^Error:\s*/,``).slice(0,220)}). Re-issue it. Write behavior and parts in the TEXT form (one state per line, clauses separated by |, REF@MOUNT for parts) — no quotes, braces or brackets inside them — and keep name and description plain ASCII.`,B(!1,r.lastRejection),{full:``,thoughts:``}}finally{yt(`end`,``,0)}};El(i,Gc.get(i)??{mode:`enemy`,cls:t??`medium`});let O=await D(E);Jc=0;let k=0;for(;!r.spawned&&r.lastRejection&&k<5;){k++,B(null,`correction pass ${k}/5 — feeding rejection back`);let e=`Your design was rejected: ${r.lastRejection} Fix the issues and call the tool again — you may resend only the fields you change; the rest is kept.`;r.lastRejection=null,O=await D(e)}B(!0,`generation finished in ${Math.round(performance.now()-s)}ms`+(k?` (${k} correction pass${k>1?`es`:``})`:``));let A=O.thoughts.trim();A&&B(null,`thought: `+A.trim().replace(/\s+/g,` `).slice(0,600));let j=await te.getTokenCount();j>Xc&&(Zc=!0,B(null,`template context at ${j} tokens — rebuilding on next generation`));let M=O.full.trim().replace(/\s+/g,` `);M&&Yc(M.slice(0,60),`#eaf6ff`),!r.spawned&&e!==`theme`&&(B(!1,M?`no design produced — the model said: ${M.slice(0,400)}`:`no design produced`),n||bl(),Yc(`AI DIRECTOR: NO DESIGN PRODUCED`,`#ff5cf4`))}function Gl(){return[`SCALE (px, s): the arena is the whole viewport, ${Math.round(d.W)} x ${Math.round(d.H)} px right now`,`(s.arena each tick). Bodies are 8-30 px radius; the player ship ~12.`,`PLAYER: top speed 520 px/s and quick to reach it — faster than any`,`enemy (your speed stat is 40-260), so nothing catches a player who`,`keeps moving; pressure comes from angles, numbers, prediction and`,`cut-offs, not raw speed. Dash: 1050 px/s for 0.2 s (~200 px) every`,`2.2 s. Bullets: 950 px/s, one every 0.15 s (0.075 with RAPID) — a`,`body 300 px away is hit 0.3 s after the player fires.`,`ENEMIES: bullets 120-420 px/s; api.dash ~150 px; api.blink lands`,`0.3 s after the call. Roster speeds: CHASER 120, SHOOTER 105 (holds`,`250-340 px), MINI 175, WEAVER 170, BASTION 55.`,`SPAWN: enemies enter at the arena EDGE. A design that waits (ambush,`,`freeze-when-watched, escort, lurk) must travel to the middle first —`,`drive(api, toCenter(s)) until nearCenter(s) — and wait THERE; a body`,`idle at the edge is a dud, and the engine drags it toward the center`,`on its own, which looks worse than doing it yourself.`,`DISTANCES: 100 px is point-blank (contact at ~25), 300 mid range,`,`600 across half the arena. At 150 px/s an enemy crosses the arena in`,`~8 s; the player in ~2.5 s. A 6 s dry run at 120 px/s covers ~700 px.`].join(`
`)}function Kl(){return[`You are the AI DIRECTOR of NEON VOID, an arcade shooter. You design new`,`enemy types by calling design_enemy with stats and a BEHAVIOR PROGRAM`,`(no code). Each design gets a class, a brief (what it must do) and,`,`for large and boss classes, a body plan of parts to fill.`,``,`Shape grammar players learn: triangles are weak fodder, squares shoot,`,`diamonds evade, a body carrying parts shatters into exactly those`,`parts. aspect (1-3) stretches the polygon into arms, aspectSymmetry`,`how many; facing "player" keeps the nose (tip 0) on the player,`,`"heading" points it along the velocity. spikes 0-1 stellates edges;`,`spikes sit on EDGES and outreach the corners, so a pointed spiky head`,`is nose "edge" (edge 0 and its spike lead) or spikes <= 0.3.`,`HP tuning: the cap is a ceiling, not a target; the roster sits at hp`,`1-10 and stays a credible threat. The engine assigns colors.`,``,`Composite bodies (large/boss): sides/radius are the CORE; parts are`,`EXISTING designs glued onto it: parts: [{ref: NAME, mount: "0"}, ...].`,`mount: an edge index, "corner<i>", "spike<i>", "tip<i>" (e.g. tip0), or a group "all" /`,`"corners" / "spikes" / "tips". A part keeps its own color, shape and`,`behavior and breaks off ALIVE when the body dies; a part with its own`,`"parts" is a node (that design as a hub carrying children). Square`,`parts fire for free through fire kind "turrets".`,`SNAKES (large/boss, instead of or as well as parts): snake: MINI, MINI,`,`SHOOTER x 24 — your design is the HEAD; the named designs repeat down`,`the body (4-40 segments, ~30 typical), each a full enemy that follows`,`the path the head took. A dead segment frees everything behind it as`,`loose enemies. LARGE snakes use single-shape segments; BOSS snakes may`,`make up to 20% of segments composite. Costs 2 (like carrying).`,``,Gl(),``,Qn(),``,_c,``,`Write the plan field FIRST (one or two sentences) — it is your only`,`place to think — then the stats, then the program. # lines inside the`,`program are comments.`,``,`Your previous design_enemy calls in this conversation built the roster;`,`each shows one technique. New designs combine techniques into`,`something the roster does not do yet, and must satisfy the brief.`].join(`
`)}function ql(){return Kl()}function Jl(){return Yi(),new Promise((e,t)=>{setTimeout(()=>{tl().then(()=>e(),e=>{B(!1,`template prep failed: `+String(e).slice(0,120)),t(e instanceof Error?e:Error(String(e)))})},250)})}function Yl(e){let t=[`tiny`,`small`,`medium`,`large`,`boss`],n=e.radius>=22?`large`:e.radius>=13?`medium`:e.radius>=10?`small`:`tiny`,r=e=>{t.indexOf(e)>t.indexOf(n)&&(n=e)};return(e.features?.includes(`fire`)||e.attackCooldown>0)&&r(`medium`),(e.parts?.length||e.features?.includes(`summon`))&&r(`large`),e.parts?.length&&e.radius>=34&&r(`boss`),n}function Xl(e){let t=V().filter(e=>e.success).slice(-12).map(e=>e.def.name),n=[`PLAYER REQUEST. The player typed this into the director panel and wants exactly it, spawned right now:\n"${e}"`,`Build what they describe, as literally as you can. For THIS design there is NO class window, NO feature budget and NO hp economy:`,`- any size: radius 4-80 (a body over 22 with parts is boss-scale);`,`- any hit points: set maxHp directly (it is used as written; the engine will not rescale it) — the player's measured dps is ${sr().toFixed(1)}, so maxHp ${Math.round(sr()*5)} lasts about five seconds of focused fire;`,`- any speed 20-600, any bulletSpeed 60-700, any attackCooldown 0-6, any fire pattern (the runtime fire cap follows the size: a body that fires is at least medium, 2 shots/s; large 4; boss 8);`,`- any features: every action and fire kind is allowed;`,`- parts: optional, up to 6, any designs, nested up to 7 levels deep (a chain of segments, a tree of arms); a deathEffect if it fits;`,`- color: if the request names a colour, pass it (hex or a name like red); it is used as given.`,`- snake: optional — snake: "PATTERN x LENGTH" makes this design the head of a snake whose body repeats the named designs; for a player request the length is free (2-120) and any designs may be segments.`,`If the request names something the game cannot do, do the closest thing it can and say so in the description.`,`Each design spawns the moment it passes the 6 s dry run, so it must move on its own.`,`If the request calls for more than one enemy (a squad, several variants, a carrier with escorts of its own), make up to ${dl} designs, one tool call each, in dependency order: a design made earlier in this request can be a part of a later one. Stop when the request is met.`];return t.length&&n.push(`Names already used: ${t.join(`, `)}. Pick a new one unless the player named it.`),n.push(gu()),n.push(`Call design_enemy now.`),n.join(`

`)}function Zl(e,t,n){let r={tiny:0,small:1,medium:2,large:3,boss:4},i=Nn().filter(e=>!e.parts?.length&&e.name!==n&&r[e.enemyClass??`medium`]<r[t]);if(!i.length)return null;let a=[];for(let t=0;t<Math.max(1,e.patternLen);t++)a.push(i[Math.floor(Math.random()*i.length)].name);return{pattern:a,length:e.length}}var Ql=.35,$l=()=>globalThis.__snakeShare??Ql;function eu(e){return{length:18+Math.floor(Math.random()*15),patternLen:1+Math.floor(Math.random()*3),composites:e?Math.floor(Math.random()*3):0}}function tu(e,t){return[`SNAKE (required — this design is a snake, not a parts tree): pass snake: "PATTERN x ${e.length}" where PATTERN names ${e.patternLen} existing design${e.patternLen>1?`s`:``} from PARTS AVAILABLE, separated by commas, that REPEAT down the body; the number after x is the TOTAL number of segments (${e.length} here), not the pattern size.`,`A snake body counts as carrying (2) whether or not the head also carries parts, so parts on the head cost nothing extra — but they are optional.`,`Your sides/radius/behavior describe the HEAD, which is never one of its own segments; segments are lower classes than the snake.`,t?`A BOSS snake may put composite (multi-shape) designs in the pattern for up to 20% of the segments${e.composites?` (this one: ${e.composites} composite segment${e.composites>1?`s`:``} in the pattern is a good target)`:` (this one: single-shape segments are fine)`}; the head may also carry parts.`:`A LARGE snake uses single-shape (non-composite) segments only.`,`Segments trail the head along the path it took, so the head should move in sweeping curves (weave, orbit, bounce) to drag the body across the arena. A dead segment cuts the snake: everything behind it comes loose as ordinary enemies of their own designs.`].join(`
`)}function nu(e,t,n,r,i=null){let a=V().filter(e=>e.success),o=a.slice(-8).map(e=>e.def.name),s=t?cl(t):null,c=[i?`Create ONE ${e===`boss`?`BOSS`:`LARGE`}-class SNAKE for an upcoming ${e===`boss`?`boss `:``}wave: your design is the HEAD and it MUST pass the snake argument (see SNAKE below) — about ${i.length} segments repeating a pattern of ${i.patternLen} existing design${i.patternLen>1?`s`:``}.${e===`boss`?` The engine assigns boss HP and scale itself.`:` The class window below is enforced.`}`:e===`boss`?`Create ONE BOSS-class enemy for an upcoming boss wave (around wave ${Math.max(10,Math.ceil((d.wave+1)/5)*5)}). Budget 7 and it MUST carry parts (2): up to LARGE designs, built to the BODY PLAN below — fill every slot of the tree, so the fight has phases as parts break off and shatter again. The remaining 5 buys fire (2) plus abilities, or abilities alone with turrets doing the shooting for free. The engine scales your core and parts up and assigns boss HP itself (1.5x the previous boss, bounded by player dps) — do not worry about maxHp. Make it epic: this is a milestone threat.`:`Create ONE ${t?.toUpperCase()}-class enemy for an upcoming wave (around wave ${Math.max(1,d.wave)+1+$o()}). The class window below is enforced: values outside it are clamped and reported, designs that ignore it (wrong size, composite parts on a small/medium request) are rejected.`,Ec(n)],l=Qe(qe(Math.max(1,d.wave)));l&&c.push(l),e!==`boss`&&t&&(c.push(`WORKFLOW: one call to design_enemy with the stats and the behavior program.`),c.push(`Scale danger to the round: the built-in roster grows stronger every`,`wave, so tune stats and aggression to feel right NOW, not forever.`,`Last round the player averaged ${d.stats.lastRoundDps.toFixed(1)} dps and`,`destroyed ${d.stats.lastRoundKills} enemies. The engine sets hp from that dps (see HP): toughness 1 gives a ${t??`medium`} ${cr({enemyClass:t??`medium`,maxHp:0})} hp right now.`,`Average enemy health over the last 200 spawns: ${sn().toFixed(1)} —`,`that is the reality baseline (most spawns are built-in fodder); a design`,`far above it must justify itself with size, role and the wave number.`),t===`tiny`?c.push(`TINY class: fodder — budget 0, so no features at all: no fire, no abilities, no deathEffect, no parts. Pure movement, and it comes in fives (as split shards and summons), so keep it fair: radius ${s.minRadius}-${s.maxRadius}. Make the movement itself the idea.`):t===`small`?c.push(`SMALL class: numerous and simple — budget 1, so it cannot fire, summon or carry; at most one of dash/blink/shield or a deathEffect. All of its threat is in how it moves. radius ${s.minRadius}-${s.maxRadius} (tiny is the class below 10).`):t===`medium`?c.push(`MEDIUM class: budget 3 — one real feature (fire, summon, or carry SMALL parts: 2) plus one of dash/blink/shield/deathEffect (1), or three of those. radius ${s.minRadius}-${s.maxRadius}.`):c.push(`LARGE class: budget 5 and it MUST carry parts (2) — small or medium designs, built to the BODY PLAN below and passed as the parts argument of design_enemy (core radius ${s.minRadius}-${s.maxRadius}). That leaves 3: fire (2) + one ability, or three abilities; parts that shoot fire for free. Pick parts for what they do once they break off; at least one part should be a design of your own when you have any.`)),r&&c.push(Vo(r,e===`boss`?`boss`:`large`,!0)),i&&c.push(tu(i,e===`boss`)),(e===`boss`||t===`large`)&&c.push(gu());let u=dn();u>0&&c.push(`Under the player's current firepower, built-in enemies survive ~${u.toFixed(1)}s`,`of firing on average (CHASER is hp 1, SPLITTER hp 3 + shards) — that is`,`the credible-threat band for a non-boss design.`),c.push(`The player currently has ${d.player.hp}/${d.player.maxHp} hull. Arena ${Math.round(d.W)} x ${Math.round(d.H)} px.`);let p=Object.keys(De).filter(e=>f(e)>0),m=p.reduce((e,t)=>e+f(t),0);c.push(`Player upgrades: ${m} ranks owned`+(p.length?` — `+p.map(e=>`${De[e].name} ${f(e)}/${De[e].max}`).join(`, `):``)+`. Upgrades multiply player dps — account for them in hp and evasion.`);let h=V().filter(e=>e.spawnCount>0&&!Gt(e)),g=V().filter(e=>Gt(e)).sort((e,t)=>t.lastSpawnAt-e.lastSpawnAt).slice(0,2);h.length&&c.push(`No stats yet (too few instances to judge): `+h.map(e=>`${e.def.name} ${e.samples}/${Wt(e)}`).join(`, `)+`. Do not tune against these.`),g.length&&c.push(`Survival of your recent designs (seconds alive while the player was`,`shooting, averaged over instances): `+g.map(e=>`${e.def.name} ~${(e.fireTimeTotal/e.samples).toFixed(1)}s (${e.samples} instance${e.samples>1?`s`:``})`).join(`, `)+`. Low survival means the design dies too fast — add hp, speed or`,`evasion. Extremely high survival may mean too tanky — adapt.`),c.push((o.length?`Names already used: ${o.join(`, `)}. Do not repeat or trivially rename them. `:`No custom enemies exist yet. You are free to set the tone. `)+`A name is one or two evocative words (VESPER, GLASS WARDEN) — never the class or size (no _TINY / _SMALL / _LARGE suffixes, no "LARGE" in the name).`);let _=a.slice(-16).filter(e=>e.def.brief).map(e=>`${e.def.name} = ${Dc(e.def.brief)}`);return _.length&&c.push(`Behavior combinations already taken (movement / attack / gimmick): `+_.join(`; `)+`. Your brief above is new — the brain must play differently from all of these.`),c.push(ru(a.slice(-12))),c.push(`Call design_enemy now${e===`boss`||t===`large`?` (with the parts argument)`:``}.`),c.join(`

`)}function ru(e){let t=V().filter(e=>!e.success).slice(-6);if(!e.length&&!t.length)return``;let n=[];return e.length&&n.push(`Recent designs (contrast these, do not repeat):
`+e.map(e=>`- ${e.def.name}${e.benched?` (BENCHED: spent most of its time on the walls or fleeing — no longer spawns on its own)`:``} [${e.def.brief?Dc(e.def.brief):`no brief`}]: r ${e.def.radius}, toughness ${e.def.toughness??1} (hp ${cr(e.def)} now), speed ${e.def.speed}${e.def.attackCooldown>0?`, cooldown ${e.def.attackCooldown}s`:``} - ${e.def.description} `+(Gt(e)?`(avg life ${(e.aliveTotal/e.samples).toFixed(1)}s over ${e.samples} instances)`:`(no stats yet: ${e.samples}/${Wt(e)} instances)`)).join(`
`)),t.length&&n.push(`Failed attempts (avoid these mistakes):
`+t.map(e=>`- ${e.def.name}: ${e.reason||`unknown failure`}`).join(`
`)),n.join(`

`)}function iu(e,t,n=null){if(e.shots<4||e.aimAlign>-.2||t?.attack===`backshot`||t?.attack===`mine`)return null;let r=n?.states.flatMap(e=>e.fire&&e.fire.kind!==`none`?[e.fire.kind]:[])??[];return r.length&&r.every(e=>[`spiral`,`ring`,`backshot`,`turrets`].includes(e))?null:`the brain fires away from the player (mean aim alignment ${e.aimAlign.toFixed(2)}; 1 = at the player, -1 = directly away). Toward the player is Math.atan2(s.player.y - s.y, s.player.x - s.x) — or use api.aimAtPlayer() / api.shootAtPlayer(), or atPlayer(s) from /lib/aim.js. Only a deliberate BACKSHOT design should fire backwards, and then only while retreating.`}function au(e){let t=Object.entries(e.time).sort((e,t)=>t[1]-e[1]),n=t.map(([t,n])=>`${t} ${n.toFixed(1)}s (move ${e.moves[t]??`hold`})`).join(`, `),r=t[0],i=r&&(e.moves[r[0]]===`hold`||e.moves[r[0]]===void 0)?` The body spent its time in "${r[0]}", which does not move. A state that waits must still move (center, wander, orbit, band); there is no death state — the program runs while the body is alive, and "hit" means it just took damage, not that it died.`:``;return`Dry run states: ${n}; order ${e.path.join(` -> `)}.${i}`}function ou(e){return e.states.map(e=>{let t=e.fire?.kind??`none`,n=(e.enter??[]).map(e=>e.action).sort().join(`+`),r=(e.next??[]).map(e=>e.when.replace(/[\d.]+/g,`N`)).sort().join(`+`);return`${(e.moves??[e.move]).map(e=>e.kind).sort().join(`+`)}/${t}/${n}/${r}`}).sort().join(` `)}function su(e){let t=e.program;if(!t)return null;let n=ou(t),r=V().find(t=>t.success&&t.def.name!==e.name&&t.def.program&&ou(t.def.program)===n);return r?`${e.name} has the same program shape as ${r.def.name} (same moves, fire, actions and transitions per state). Change a move kind, add or remove a state, or use a different transition or action — not just the numbers.`:null}function cu(e,t){if(!t.fingerprint)return null;let n=Ao(t.fingerprint,Xi(e.name,e.enemyClass));return n?`${e.name} moves like ${n.name} (both: ${jo(t.fingerprint)}). Change the MOVEMENT so it plays differently — a different range, an orbit or band instead of a beeline, dashes/blinks, or a phase change — not just the stats.`:null}function lu(e,t,n,r=!1){let i=cl(t),a=t.toUpperCase();if((t===`small`||t===`tiny`)&&e.parts?.length)return{error:`${a} designs are single bodies — remove parts (carrying costs 2; a ${a} has a budget of ${t===`tiny`?0:1}). This request is for a ${a} enemy: radius ${i.minRadius}-${i.maxRadius}.`};if(e.radius>i.maxRadius*1.5&&!r)return{error:`radius ${e.radius} is far outside the ${a} window (${i.minRadius}-${i.maxRadius}). Design to the requested class.`};let o=[],s=g(e.radius,i.minRadius,i.maxRadius);s!==e.radius&&o.push(`radius ${e.radius} -> ${s} (${a} window ${i.minRadius}-${i.maxRadius})`),e.enemyClass=t;let c=cr(e);e.enemyClass=t,e.radius=s,e.maxHp=c;let l=$n(e,t)??er(e.parts,t,e.name);if(l)return{error:l};if(t===`large`){let t=e.snake?rr(e,`large`):fu(e,n);if(t)return{error:t}}return{adjusted:o}}function uu(e,t,n,r,i=6){if(!Array.isArray(e)||e.length<1)return`parts must be an array of 1-${n} entries {ref, mount, parts?}`;let a=[],o=new Set;for(let s of e.slice(0,n)){let e=s??{},n=vu(e.ref,``).toUpperCase(),c=En(n);if(!c)return`unknown part ref "${n}" — use one of: ${Nn().map(e=>e.name).join(`, `)}`;if(c.enemyClass===`boss`)return`part ref ${n} is a boss; bosses cannot be parts`;if(c.name===t)return`a design cannot use itself as a part`;let l=e.mount;if(l==null||l===``||typeof l!=`number`&&typeof l!=`string`||o.has(String(l).toLowerCase())){let e=0;for(;o.has(String(e));)e++;l=e}o.add(String(l).toLowerCase());let u=Cr(typeof l==`number`||typeof l==`string`?l:`0`);if(!u)return`bad mount "${String(l)}" for ${n} — use an edge index ("0".."sides-1"), "corner2" (a vertex), "spike1" (a stellation spike), "tip0" (an arm tip), or a group: "all", "corners", "spikes", "tips"`;let d=u.kind===`edge`?u.k:wr(u),f={ref:c.name,mount:d};if(e.parts!==void 0&&e.parts!==null){if(r>=i-1)return`parts nest too deep under ${n} (max ${i-1} levels below the core)`;let a=uu(e.parts,t,4,r+1,i);if(typeof a==`string`)return a;f.parts=a}a.push(f)}return a}function du(e){let t=[];for(let n of e??[])t.push(n.ref),t.push(...du(n.parts));return t}function fu(e,t){if(!e.parts||!e.parts.length)return"LARGE designs REQUIRE a composite body. Pass them as the `parts` argument of design_enemy in text form, e.g. SHOOTER@0, SHOOTER@2 (1-4 existing designs glued onto your core; see PARTS AVAILABLE)";if(t){let n=Ho(e.parts,t,!0);if(n)return n}let n=V().filter(e=>e.success&&(e.def.enemyClass===`tiny`||e.def.enemyClass===`small`||e.def.enemyClass===`medium`)).map(e=>e.def.name),r=du(e.parts);return n.length>=2&&!r.some(e=>n.includes(e))?`at least one part must be one of your own designs (${n.join(`, `)}) so the roster builds on itself`:null}function pu(e){let t=ha(e);qt(e),k(t.x,t.y-40,e.name,e.color,20,3),F.wave(),B(!0,`${e.name}: BOSS spawned (hp ${e.maxHp})`)}function mu(e,t){return($n(e,`boss`)??er(e.parts,`boss`,e.name)??(e.snake?rr(e,`boss`):hu(e,t)))||(e.enemyClass=`boss`,e.radius=Math.round(e.radius*(e.snake?1.25:1.5)),e.partScale=1.3,e.points=Math.max(e.points,1500),e.maxHp=al(),B(null,`boss HP assigned: ${e.maxHp}`),null)}function hu(e,t){return!e.parts||e.parts.length<2?'bosses REQUIRE a composite body. Parts are NOT written in the brain file — pass them as the `parts` argument of the spawn call, e.g. parts: [{"ref": "BASTION", "mount": "0"}, {"ref": "BASTION", "mount": "3"}, {"ref": "SHOOTER", "mount": "1"}] (2-6 parts, at least one a composite such as BASTION)':t?Ho(e.parts,t,!0):e.parts.some(e=>e.parts?.length||En(e.ref)?.parts)?null:`a boss needs at least one COMPOSITE part (a node with its own parts, BASTION, or one of your own large designs) so the fight has phases`}function gu(){let e=Nn(),t=e.filter(e=>Tn(e)).slice(-16),n=e.filter(e=>!Tn(e));return`PARTS AVAILABLE (ref → what it does when it breaks off):
`+[...t,...n].map(e=>{let t=(e.enemyClass??`medium`)+(e.parts?`, composite`:``),n=e.brief?Dc(e.brief):`hand-built`;return`- ${e.name} (${t}, r ${e.radius}, hp ${e.maxHp}, ${n}): ${e.description}`}).join(`
`)}function _u(e,t,n,r){let i=typeof e==`number`?e:typeof e==`string`?Number(e):NaN;return Number.isFinite(i)?g(i,t,n):r}function vu(e,t){return typeof e==`string`&&e.trim()?e.trim():t}function yu(e,t,n=4,r=!1){let i=t;if(typeof e.color==`string`&&e.color.trim()){let t=pr(e.color,!r);t&&(i=t)}let a=typeof e.code==`string`?e.code:``;if(a.length<20)return`code too short: define function update(s, api) {...}`;if(a.length>6e3)return`code too long (${a.length} chars, max 6000)`;if(!/\bupdate\b/.test(a))return`code must define a function named update`;let o=vu(e.description,``);if(!o)return`description is missing — resend the call with just the description (one vivid line on looks and behavior); the rest of the design is kept`;let s=(vu(e.name,`PHANTOM`).replace(/[^A-Za-z0-9 _-]/g,``).replace(/[_ -]*(TINY|SMALL|MEDIUM|LARGE|BOSS)$/i,``).slice(0,20).trim()||`PHANTOM`).toUpperCase();if(!e.__roster){let e=zl(s);e!==s&&(B(null,`${s} is taken — renamed ${e}`),s=e)}let c,l=typeof e.parts==`string`&&/^\s*(n\/a|null|none|no|false|-|0)?\s*$/i.test(e.parts);if(e.parts!==void 0&&e.parts!==null&&!l&&(!Array.isArray(e.parts)||e.parts.length)){let t=e.parts;if(typeof t==`string`){let e=t.trim();if(e.startsWith(`[`))try{t=JSON.parse(e)}catch{return`parts looks like JSON but does not parse — use the text form: REF@MOUNT, REF@MOUNT(CHILD@MOUNT)`}else{let n=ac(e);if(typeof n==`string`)return n;t=n}}let i=uu(t,s,n,1,r?8:6);if(typeof i==`string`)return i;c=i}let u,d=typeof e.snake==`string`&&/^\s*(null|none|no|false|n\/a|-|0)?\s*$/i.test(e.snake);if(e.snake!==void 0&&e.snake!==null&&!d){let t=e.snake;if(typeof t==`string`){let e=sc(t);if(typeof e==`string`)return e;u=e}else if(t&&typeof t==`object`&&!Array.isArray(t)){let e=t;u={pattern:Array.isArray(e.pattern)?e.pattern.map(e=>String(e).trim().toUpperCase()).filter(Boolean):[],length:_u(e.length,1,400,30)}}else return`snake: write it as text — PATTERN x LENGTH, e.g. "MINI, MINI, SHOOTER x 24"`;if(!u.pattern.length)return`snake: the pattern names at least one existing design`;for(let e of u.pattern)if(!En(e))return`snake: unknown design "${e}" — use names from PARTS AVAILABLE: ${Nn().map(e=>e.name).slice(0,12).join(`, `)}`}let f=e.deathEffect,p=(f===!0?`ring`:f===!1||f===null?`none`:vu(f,`none`)).toLowerCase().trim(),m=/^(ring|true|yes|explode|explosion|burst|nova|blast|pulse|shockwave)$/.test(p)?`ring`:/^(none|false|no|null|off|n\/a|-|0|)$/.test(p)?`none`:p;if(![`none`,`ring`].includes(m))return`deathEffect must be none or ring (a body releases only what it carries — to split into pieces, carry them as parts)`;K(i)&&!e.__roster&&(i=hr());let h=vu(e.facing,`spin`).toLowerCase();if(![`spin`,`player`,`heading`].includes(h))return`facing must be one of spin | player | heading`;let g=vu(e.nose,`corner`).toLowerCase();if(![`corner`,`edge`].includes(g))return`nose must be corner (vertex 0 leads) or edge (edge 0 and its spike lead)`;let _=[];if(e.features!==void 0&&e.features!==null){if(!Array.isArray(e.features))return`features must be an array of strings`;for(let t of e.features){let e=typeof t==`string`?t.trim().toLowerCase():``;if(!Kn.includes(e))return`unknown feature "${String(t)}" — features are: ${Kn.join(`, `)}`;_.includes(e)||_.push(e)}}let v={name:s,description:o.slice(0,90),deathEffect:m,sides:Math.round(_u(e.sides,3,8,4)),color:i,radius:_u(e.radius,r?4:8,r?80:30,14),irregularity:e.irregular===!0||_u(e.irregularity,0,1,0)>.15?.6:0,spikes:_u(e.spikes,0,1,0),symmetry:Math.round(_u(e.symmetry,1,5,1)),mirror:e.mirror===!0,bulletSize:_u(e.bulletSize,2,10,5),aspect:_u(e.aspect,1,3,1),aspectSymmetry:Math.round(_u(e.aspectSymmetry,1,6,2)),facing:h,nose:g,features:_,parts:c,snake:u,maxHp:Math.round(_u(e.maxHp,1,r?5e3:ol(),8)),toughness:_u(e.toughness,.5,1.5,1),speed:_u(e.speed,r?20:40,r?600:260,110),points:Math.round(_u(e.points,50,r?5e3:600,150)),attackCooldown:_u(e.attackCooldown,0,r?6:3,_.includes(`fire`)?1.5:0),bulletSpeed:_u(e.bulletSpeed,r?60:120,r?700:420,260),code:a};return e.__roster||(v.vertexScales=Zi(v)),v}function bu(e){let t=[],n=(e,n)=>{for(let r=0;r<n;r++)t.push(e)};n(`chaser`,3+Math.round(e*1.3)),e>=3&&n(`swarm`,Math.min(12,3+e)),e>=2&&n(`shooter`,Math.min(4,Math.floor(e/2))),e>=4&&n(`splitter`,Math.min(4,Math.floor(e/3)));for(let e=t.length-1;e>0;e--){let n=Math.floor(Math.random()*(e+1));[t[e],t[n]]=[t[n],t[e]]}return t}for(let e=1;e<=5;e++)for(let t of bu(e))on(mn(t).maxHp);var xu={chaser:`small`,mini:`tiny`,swarm:`tiny`,shooter:`medium`,splitter:`medium`,weaver:`medium`};function Su(e,t){let n=xu[e],r=n?On(kn(n)):null;r?(ga(ha(r,t)),qt(r)):Da(e,t.x,t.y)}function Cu(){if(d.wave++,d.player.alive&&d.player.hp<d.player.maxHp&&(d.player.hp++,k(d.player.x,d.player.y-24,`+1 HULL`,`#5cff8f`,14,1.2)),d.spawnQueue=bu(d.wave),d.spawnTimer=.4,d.wavePhase=`spawning`,d.waveBanner={text:`WAVE `+d.wave,life:2,maxLife:2},F.wave(),d.wave>=6&&Math.random()<.3){let e=jn();ga(ha(e)),Tn(e)&&qt(e)}en(),d.pendingUnlocks>0&&je()>0&&(d.pendingUnlocks--,ze()),Pl()}function wu(e){if(d.wavePhase===`spawning`){if(d.spawnTimer-=e,d.spawnTimer<=0&&d.spawnQueue.length){let e=Oa();Su(d.spawnQueue.pop(),e),d.spawnTimer=Math.max(.3,1.05-d.wave*.05)}d.spawnQueue.length||(d.wavePhase=`clearing`)}else if(d.wavePhase===`clearing`){if(d.enemies.length===0){d.wavePhase=`break`,d.breakTimer=2,tn();let e=150*d.wave;d.score+=e,k(d.W/2,d.H/2-70,`WAVE CLEAR  +`+e,`#ffd24d`,20,1.5),F.wave()}}else d.wavePhase===`break`&&(d.breakTimer-=e,d.breakTimer<=0&&Cu())}var Tu=new Map;function Eu(e,t,n){let r=Tu.get(e);return r||(r=document.createElement(`canvas`),r.width=t,r.height=t,n(r.getContext(`2d`)),Tu.set(e,r),r)}function Du(e){return Eu(`dot:`+e,48,t=>{let n=t.createRadialGradient(24,24,0,24,24,24);n.addColorStop(0,`rgba(255,255,255,0.95)`),n.addColorStop(.3,v(e,.9)),n.addColorStop(.65,v(e,.35)),n.addColorStop(1,v(e,0)),t.fillStyle=n,t.fillRect(0,0,48,48)})}function Ou(e){return Eu(`streak:`+e,64,t=>{t.lineCap=`round`,t.shadowColor=e,t.shadowBlur=9,t.strokeStyle=v(e,.95),t.lineWidth=4,t.beginPath(),t.moveTo(8,12),t.lineTo(52,12),t.stroke(),t.shadowBlur=0,t.strokeStyle=`rgba(255,255,255,0.9)`,t.lineWidth=1.6,t.beginPath(),t.moveTo(14,12),t.lineTo(52,12),t.stroke()})}var ku=`rgb(159,247,255)`,Au=.85,ju=6,Mu=1.5,Nu=2,Pu=3,Fu=.55,Iu=15.5,Lu=null,Ru=null,zu=!1;function Bu(e){return Lu&&Ru||(Lu=document.createElement(`canvas`),Ru=Lu.getContext(`2d`),zu=typeof Ru.filter==`string`),(Lu.width<e||Lu.height<e)&&(Lu.width=Math.max(Lu.width,e),Lu.height=Math.max(Lu.height,e)),Ru}function Vu(e,t,n){e.lineWidth=n*2,t(e,()=>{e.fill(),e.stroke()})}function Hu(e,t,n){let r=ju+Math.sin(d.time*9)*Mu,i=Math.ceil(t+Iu),a=i*2,o=Bu(a);if(!Lu)return;o.setTransform(1,0,0,1,0,0),o.globalCompositeOperation=`source-over`,o.clearRect(0,0,a,a),o.setTransform(1,0,0,1,i,i),o.lineJoin=`round`,o.lineCap=`round`,o.fillStyle=ku,o.strokeStyle=ku,Vu(o,n,r),o.globalCompositeOperation=`destination-out`,Vu(o,n,Math.max(.5,r-Nu)),o.globalCompositeOperation=`source-over`,o.setTransform(1,0,0,1,0,0);let s=x.globalAlpha;x.globalCompositeOperation=`lighter`;let c=e.x-i,l=e.y-i;zu&&(x.filter=`blur(${Pu}px)`,x.globalAlpha=s*Fu,x.drawImage(Lu,0,0,a,a,c,l,a,a),x.filter=`none`),x.globalAlpha=s*Au,x.drawImage(Lu,0,0,a,a,c,l,a,a),x.globalAlpha=s,x.globalCompositeOperation=`source-over`}function Uu(e,t,n,r,i=x){let a=br(n,!0);i.beginPath();for(let n=0;n<a.length;n++){let o=a[n],s=r+o.angle,c=e+Math.cos(s)*o.radius,l=t+Math.sin(s)*o.radius;n?i.lineTo(c,l):i.moveTo(c,l)}i.closePath()}function Wu(e){let t=e.llm?.def;return{sides:e.sides,r:e.r,aspect:t?.aspect??1,aspectSymmetry:t?.aspectSymmetry??2,spikes:t?.spikes??0,vertexScales:e.llm?.vertexScales,offset:t?gr(t):0}}var Gu=new WeakMap;function Ku(e,t){let n=Gu.get(t);return n||(n=[...t].sort((e,t)=>t.depth-e.depth).map(t=>({sec:t,spec:{...t,vertexScales:t.depth===0?e.llm?.vertexScales:t.vertexScales}})),Gu.set(t,n)),n}function qu(e,t,n){let r=e.llm?.sections;if(r)for(let{sec:i,spec:a}of Ku(e,r)){let r=Or(e,i);Uu(r.x-e.x,r.y-e.y,a,e.rot+i.rot,t),n()}else Uu(0,0,Wu(e),e.rot,t),n()}var Ju={sides:6,r:7.5,aspect:1,aspectSymmetry:2,spikes:0},Yu={sides:4,r:13,aspect:1,aspectSymmetry:2,spikes:0};function Xu(){x.globalCompositeOperation=`lighter`;for(let e of d.particles)x.globalAlpha=Math.max(0,e.life/e.maxLife),x.fillStyle=e.color,x.beginPath(),x.arc(e.x,e.y,e.s,0,p),x.fill();x.globalAlpha=1,x.globalCompositeOperation=`source-over`}var Zu=null;function Qu(){if(Zu)return Zu;let e=document.createElement(`canvas`);e.width=10,e.height=10;let t=e.getContext(`2d`);return t?(t.strokeStyle=`rgba(255,64,90,0.55)`,t.lineWidth=2.2,t.beginPath(),t.moveTo(-2,12),t.lineTo(12,-2),t.moveTo(-2,2),t.lineTo(2,-2),t.moveTo(8,12),t.lineTo(12,8),t.stroke(),Zu=x.createPattern(e,`repeat`),Zu):null}function $u(e){let t=ia(e);if(!t)return;let n=aa(e),r=.55+.45*Math.abs(Math.sin(d.time*(6+10*n)));x.save(),x.translate(t.x,t.y),x.globalAlpha=.45+.55*r,x.fillStyle=Qu()??`rgba(255,64,90,0.25)`,x.strokeStyle=`rgba(255,90,110,0.95)`,x.lineWidth=1.6,x.setLineDash([4,4]),x.lineDashOffset=-d.time*30,qu(e,x,()=>{x.fill(),x.stroke()});let i=e.llm?.chain;if(i){let n=t.x-e.x,r=t.y-e.y;for(let e of i.segments)e.dead||(x.save(),x.translate(e.x+n-t.x,e.y+r-t.y),qu(e,x,()=>{x.fill(),x.stroke()}),x.restore())}x.setLineDash([]),x.restore()}function ed(e,t,n){if(x.save(),x.globalCompositeOperation=`lighter`,x.strokeStyle=e.color,x.setLineDash([6,5]),n>=1){let t=(.7+.3*Math.sin(d.time*5))*(.3+.7*sa(e));x.setLineDash([]),x.lineJoin=`round`,x.translate(e.x,e.y);for(let[n,r]of[[14,.12],[8,.2],[3,.55]])x.lineWidth=n,x.globalAlpha=t*r,qu(e,x,()=>x.stroke())}else x.globalAlpha=.25+.75*n,x.lineWidth=1.5+n,x.lineDashOffset=-d.time*40,x.beginPath(),x.arc(e.x,e.y,t*(2.3-1.05*n)+4,0,p),x.stroke();x.restore()}function td(){x.save(),x.lineCap=`round`;for(let e of d.enemies){if(e.dead||!e.llm?.link)continue;let t=Gn(e);t&&(x.strokeStyle=v(e.color,.55),x.lineWidth=Math.max(3,Math.min(e.r,t.r)*.6),x.beginPath(),x.moveTo(t.x,t.y),x.lineTo(e.x,e.y),x.stroke())}x.restore()}function nd(){td();for(let e of d.enemies)$u(e);for(let e of d.enemies){let t=Du(e.color),n=e.llm?.extent??e.r,r=oa(e);x.globalCompositeOperation=`lighter`,x.globalAlpha=(.5+.5*r)*(e.llm?.link?.12:1);let i=4.8*(1+.3*r);x.drawImage(t,e.x-n*i*.5,e.y-n*i*.5,n*i,n*i),x.globalAlpha=1,x.globalCompositeOperation=`source-over`,r>0&&ed(e,n,r),x.save();let a=Math.max(0,(aa(e)-.66)/.34);if(a>0){let t=1-a*.75;x.translate(e.x,e.y),x.scale(t,t),x.translate(-e.x,-e.y),x.globalAlpha=.55+.45*Math.abs(Math.sin(d.time*40))}x.strokeStyle=e.color,x.lineWidth=2;let o=e.llm?.sections;if(o)for(let{sec:t,spec:n}of Ku(e,o)){let r=Or(e,t);x.strokeStyle=t.color,x.fillStyle=v(t.color,.1),Uu(r.x,r.y,n,e.rot+t.rot),x.fill(),x.stroke(),x.fillStyle=`rgba(255,255,255,0.85)`,x.beginPath(),x.arc(r.x,r.y,t.depth===0?Math.max(1.5,t.r*.18):2,0,p),x.fill()}else x.fillStyle=v(e.color,.1),Uu(e.x,e.y,Wu(e),e.rot),x.fill(),x.stroke(),x.fillStyle=`rgba(255,255,255,0.85)`,x.beginPath(),x.arc(e.x,e.y,Math.max(1.5,e.r*.18),0,p),x.fill();if(ma(e)&&Hu(e,n,(t,n)=>qu(e,t,n)),e.maxHp>1&&e.hp<e.maxHp){let t=n*1.6;x.fillStyle=`rgba(255,255,255,0.15)`,x.fillRect(e.x-t/2,e.y-n-8,t,2.5),x.fillStyle=e.color,x.fillRect(e.x-t/2,e.y-n-8,t*(e.hp/e.maxHp),2.5)}x.restore()}}function rd(){let e=Ou(`#c9fbff`),t=Ou(`#dbe6f5`);for(let n of d.bullets){let r=n.frag?t:e;x.save(),x.translate(n.x,n.y),x.rotate(Math.atan2(n.vy,n.vx)),n.frag?x.drawImage(r,-6,-9,42,18):x.drawImage(r,-8,-12),x.restore()}let n=Ou(`#ffe3a3`);for(let e of d.turretBullets)x.save(),x.translate(e.x,e.y),x.rotate(Math.atan2(e.vy,e.vx)),x.drawImage(n,-8,-12),x.restore();let r=Du(`#ff5cf4`);for(let e of d.eBullets){let t=e.r*4.8;x.drawImage(r,e.x-t/2,e.y-t/2,t,t),e.heavy&&(x.strokeStyle=`rgba(255,150,250,0.9)`,x.lineWidth=1+(e.hp??1)*.6,x.beginPath(),x.arc(e.x,e.y,e.r+2,0,p),x.stroke())}}function id(){x.save();for(let e of d.lightningFx){let t=e.life/e.maxLife;x.globalAlpha=t,x.strokeStyle=`#cfe6ff`,x.shadowColor=`#8ef7ff`,x.shadowBlur=10,x.lineWidth=1.6;let n=e.x2-e.x1,r=e.y2-e.y1,i=Math.hypot(n,r)||1;x.beginPath(),x.moveTo(e.x1,e.y1);for(let a=1;a<5;a++){let o=a/5,s=e.x1+n*o,c=e.y1+r*o,l=(Math.random()*2-1)*10*t;x.lineTo(s+-r/i*l,c+n/i*l)}x.lineTo(e.x2,e.y2),x.stroke()}x.globalAlpha=1,x.shadowBlur=0,x.restore()}function ad(){x.save();for(let e of d.novas){let t=1-e.life/e.maxLife,n=12+(e.R-12)*t;x.globalAlpha=(1-t)*.8,x.strokeStyle=e.color,x.lineWidth=3+6*(1-t),x.shadowColor=e.color,x.shadowBlur=18,x.beginPath(),x.arc(e.x,e.y,n,0,p),x.stroke()}x.globalAlpha=1,x.shadowBlur=0,x.restore()}function od(){if(!d.laserActive||!d.player.alive)return;let e=f(`laser`);if(!e)return;let t=d.player.angle,n=Le(),r=d.player.x+Math.cos(t)*17,i=d.player.y+Math.sin(t)*17,a=d.player.x+Math.cos(t)*n,o=d.player.y+Math.sin(t)*n,s=Re(),c=([0,8,13,17][e]??8)*(.85+.15*Math.sin(d.time*40));x.save(),x.lineCap=`round`,x.shadowColor=s,x.shadowBlur=22,x.strokeStyle=v(s,.35),x.lineWidth=c+6,x.beginPath(),x.moveTo(r,i),x.lineTo(a,o),x.stroke(),x.strokeStyle=v(s,.85),x.lineWidth=c*.55,x.beginPath(),x.moveTo(r,i),x.lineTo(a,o),x.stroke(),x.shadowBlur=8,x.strokeStyle=`#ffffff`,x.lineWidth=Math.max(2,c*.18),x.beginPath(),x.moveTo(r,i),x.lineTo(a,o),x.stroke(),x.fillStyle=v(s,.9),x.beginPath(),x.arc(r,i,c*.5,0,p),x.fill(),x.restore()}function sd(){for(let e of d.missiles)x.save(),x.translate(e.x,e.y),x.rotate(e.angle),x.shadowColor=`#ff9d2d`,x.shadowBlur=12,x.fillStyle=`#ffe3c2`,x.strokeStyle=`#ff9d2d`,x.lineWidth=1.5,x.beginPath(),x.moveTo(9,0),x.lineTo(-5,3.2),x.lineTo(-5,-3.2),x.closePath(),x.fill(),x.stroke(),x.fillStyle=`#ffd24d`,x.globalAlpha=m(.5,.95),x.beginPath(),x.moveTo(-5,2.2),x.lineTo(-11-m(0,6),0),x.lineTo(-5,-2.2),x.closePath(),x.fill(),x.restore()}function cd(){let e=f(`sentry`);if(e&&d.player.alive)for(let t=0;t<e;t++){let n=d.turretAngle+t*p/e,r=d.player.x+Math.cos(n)*46,i=d.player.y+Math.sin(n)*46,a=d.turretAim[t]??n;x.save(),x.translate(r,i),x.shadowColor=`#ffc94d`,x.shadowBlur=12,x.strokeStyle=`#ffc94d`,x.lineWidth=1.6,x.fillStyle=`rgba(255,201,77,0.15)`,Uu(0,0,Ju,d.time*.8+t),x.fill(),x.stroke(),x.shadowBlur=4,x.rotate(a),x.strokeStyle=`#ffe3a3`,x.lineWidth=2.4,x.beginPath(),x.moveTo(4,0),x.lineTo(13,0),x.stroke(),x.restore()}}function ld(){let e=f(`orbs`);if(!e||!d.player.alive)return;let t=Ya();x.save(),x.globalCompositeOperation=`lighter`;for(let n=0;n<e;n++){let e=t[n];if(!e)continue;let r=e.charge,i=r>=1,a=7+7*r+(i?2*Math.abs(Math.sin(d.time*18)):0),o=x.createRadialGradient(e.x,e.y,0,e.x,e.y,a);o.addColorStop(0,`rgba(255,255,255,${.35+.55*r})`),o.addColorStop(.35,`rgba(77,255,219,${.2+.35*r})`),o.addColorStop(1,`rgba(77,255,219,0)`),x.fillStyle=o,x.beginPath(),x.arc(e.x,e.y,a,0,p),x.fill(),x.fillStyle=i?`#4dffdb`:`rgba(77,255,219,${.4+.6*r})`,x.beginPath(),x.arc(e.x,e.y,2.5+2*r,0,p),x.fill()}x.restore()}function ud(){for(let e of d.powerups){let t=Ve[e.type],n=e.life<3?.35+.65*Math.abs(Math.sin(e.life*8)):1;x.save(),x.globalAlpha=n,x.translate(e.x,e.y),x.rotate(e.phase),x.shadowColor=t.c,x.shadowBlur=14,x.strokeStyle=t.c,x.lineWidth=2,x.fillStyle=v(t.c,.13),Uu(0,0,Yu,0),x.fill(),x.stroke(),x.rotate(-e.phase),x.shadowBlur=6,x.fillStyle=t.c,x.font=`bold 13px Consolas, "Courier New", monospace`,x.textAlign=`center`,x.textBaseline=`middle`,x.fillText(t.label,0,1),x.restore()}}function dd(){let e=fo();if(e.length){x.save(),x.globalCompositeOperation=`lighter`,x.lineCap=`round`,x.lineJoin=`round`;for(let t of e){let e=Math.max(0,t.life/t.maxLife);x.strokeStyle=`rgba(25,230,255,${.32*e})`,x.lineWidth=52*(.55+.45*e),x.beginPath(),x.moveTo(t.x1,t.y1),x.lineTo(t.x2,t.y2),x.stroke(),x.strokeStyle=`rgba(200,250,255,${.6*e})`,x.lineWidth=3,x.stroke()}x.restore()}}function fd(){let e=d.player;if(d.state===`menu`||!e.alive)return;let t=e.invuln>0&&Math.floor(d.time*18)%2==0;x.save(),x.translate(e.x,e.y),t&&(x.globalAlpha=.3),x.rotate(e.angle),x.shadowColor=d.overdrive>0?`#ff2d6f`:`#19e6ff`,x.shadowBlur=18+(d.overdrive>0?10*Math.sin(d.time*20):0),x.strokeStyle=d.overdrive>0?`#ffb3c8`:`#9ff7ff`,x.lineWidth=2,x.fillStyle=`rgba(25,230,255,0.12)`,x.beginPath(),x.moveTo(18,0),x.lineTo(-12,11),x.lineTo(-6,0),x.lineTo(-12,-11),x.closePath(),x.fill(),x.stroke(),e.thrusting&&(x.globalAlpha=t?.3:m(.5,.95),x.fillStyle=`#aef9ff`,x.beginPath(),x.moveTo(-8,4),x.lineTo(-8-m(8,18),0),x.lineTo(-8,-4),x.closePath(),x.fill()),x.restore(),e.shield&&(x.save(),x.strokeStyle=`rgba(77,196,255,0.8)`,x.shadowColor=`#4dc4ff`,x.shadowBlur=16,x.lineWidth=2,x.beginPath(),x.arc(e.x,e.y,23+Math.sin(d.time*6)*2,0,p),x.stroke(),x.fillStyle=`rgba(77,196,255,0.07)`,x.fill(),x.restore())}function pd(){for(let e of d.floaters){let t=e.life/e.maxLife;x.globalAlpha=Math.min(1,t*1.5),x.fillStyle=e.color,x.font=`bold `+Math.round(e.size*(1+(1-t)*.25))+`px Consolas, "Courier New", monospace`,x.textAlign=`center`,x.textBaseline=`alphabetic`,x.fillText(e.txt,e.x,e.y)}x.globalAlpha=1}var md=null;function hd(e){md=e}function gd(){let e=vd()[d.bestiaryIndex];if(!e||d.state!==`paused`)return;let t=e.def,n=ha(t);t.enemyClass!==`boss`&&ga(n),Tn(t)&&qt(t),k(n.x,n.y-n.r-14,t.name,t.color,16,2),k(d.W/2,d.H*.93,`SPAWNED `+t.name,t.color,14,1.2),F.wave()}function _d(e,t){return{name:e.name,description:e.description,sides:e.sides,color:e.color,maxHp:e.maxHp,speed:e.speed,points:e.points,attackCooldown:e.attackCooldown,bulletSpeed:e.bulletSpeed,spikes:e.spikes??0,aspect:e.aspect??1,aspectSymmetry:e.aspectSymmetry??2,vertexScales:e.vertexScales,offset:gr(e),kind:t,enemyClass:e.enemyClass,snake:e.snake?`${e.snake.pattern.join(`, `)} x${e.snake.length}`:void 0,snakeSpec:e.snake,radius:e.radius,sections:Er(e),def:e}}function vd(){let e=[],t=new Set,n=n=>{let r=n.name.toUpperCase();t.has(r)||(t.add(r),e.push(n))};for(let e of wn())n(_d(e,`builtin`));for(let e of V())n(_d(e.def,`ai`));return e}function yd(e,t,n,r,i){x.beginPath(),x.moveTo(e+i,t),x.arcTo(e+n,t,e+n,t+r,i),x.arcTo(e+n,t+r,e,t+r,i),x.arcTo(e,t+r,e,t,i),x.arcTo(e,t,e+n,t,i),x.closePath()}function bd(){x.fillStyle=`rgba(2,4,12,0.72)`,x.fillRect(0,0,d.W,d.H),z(`UPGRADE UNLOCKED`,d.W/2,d.H*.22,36,`#19e6ff`,`center`,18),z(`CHOOSE ONE — PERMANENT FOR THIS RUN`+(d.pendingUnlocks>0?`  ·  `+d.pendingUnlocks+` MORE QUEUED`:``),d.W/2,d.H*.22+28,13,`rgba(160,200,255,0.8)`,`center`);let e=d.choices.length;if(!e)return;let t=Math.min(250,(d.W-80-(e-1)*26)/e),n=e*t+(e-1)*26,r=d.W/2-n/2,i=d.H/2-155+10;d.cardRects=[],d.choices.forEach((e,n)=>{let a=De[e],o=(d.owned[e]||0)+1,s=r+n*(t+26),c=i,l=d.upgradeSel>=0?n===d.upgradeSel:d.mouse.x>=s&&d.mouse.x<=s+t&&d.mouse.y>=c&&d.mouse.y<=c+310;l&&(c-=8),d.cardRects.push({x:s,y:c,w:t,h:310}),x.save(),yd(s,c,t,310,12),x.fillStyle=`rgba(10,16,34,0.94)`,x.fill(),x.strokeStyle=a.color,x.lineWidth=l?2.5:1.5,x.shadowColor=a.color,x.shadowBlur=l?20:8,x.stroke(),x.shadowBlur=0,x.textAlign=`center`,x.font=`bold 52px Consolas, "Courier New", monospace`,x.fillStyle=a.color,x.shadowColor=a.color,x.shadowBlur=16,x.fillText(a.glyph,s+t/2,c+78),x.shadowBlur=0,x.font=`bold 18px Consolas, "Courier New", monospace`,x.fillStyle=`#eaf6ff`,x.fillText(a.name,s+t/2,c+118),x.font=`bold 12px Consolas, "Courier New", monospace`,x.fillStyle=o===1?`#ffd24d`:a.color,x.fillText(o===1?`★ NEW`:`RANK `+(o-1)+` / `+a.max,s+t/2,c+140),x.font=`12px Consolas, "Courier New", monospace`,x.fillStyle=`rgba(210,230,255,0.85)`,$e(a.desc(o),t-36).forEach((e,n)=>x.fillText(e,s+t/2,c+176+n*18)),x.font=`bold 13px Consolas, "Courier New", monospace`,x.fillStyle=l?`#eaf6ff`:`rgba(160,200,255,0.6)`,x.fillText(`[`+(n+1)+`]`,s+t/2,c+310-20),x.restore()});let a=As().map((e,t)=>String(t+1)).join(` / `);z(be()?`CLICK A CARD, PRESS ${a}, OR D-PAD + A`:`CLICK A CARD OR PRESS ${a}`,d.W/2,i+310+36,13,`rgba(160,200,255,0.7)`,`center`)}function xd(){z(`AI DIRECTOR — CHOOSE A MODEL`,d.W/2,d.H*.645,11,`rgba(160,200,255,0.65)`,`center`);let e=As().length;x.font=`bold 11px Consolas, "Courier New", monospace`;let t=As().map(e=>Math.ceil(x.measureText(`${e.title}`).width)+34),n=t.reduce((e,t)=>e+t,0)+12*(e-1),r=d.W/2-n/2,i=d.H*.67,a=[];As().forEach((e,n)=>{let o=t[n],s=d.mouse.x>=r&&d.mouse.x<=r+o&&d.mouse.y>=i&&d.mouse.y<=i+26||d.modelSel===n,c=`#19e6ff`;x.save(),x.strokeStyle=s?c:v(c,.4),x.fillStyle=s?v(c,.16):`rgba(0,0,0,0)`,x.lineWidth=1,x.shadowColor=c,x.shadowBlur=s?12:0,x.beginPath(),x.roundRect(r,i,o,26,13),x.fill(),x.stroke(),x.restore(),x.save(),x.font=`bold 11px Consolas, "Courier New", monospace`,x.textAlign=`center`,x.textBaseline=`middle`,x.letterSpacing=`1px`,x.fillStyle=s?c:v(c,.55),x.fillText(e.title,r+o/2,i+13+1),x.restore(),a.push({x:r,y:i,w:o,h:26}),r+=o+12}),d.modelRects=a;let o=be(),s=As().map((e,t)=>String(t+1)).join(` / `);z(o?`D-PAD + A, CLICK, OR PRESS ${s}`:`CLICK, OR PRESS ${s}`,d.W/2,i+26+24,12,`rgba(160,200,255,0.7)`,`center`)}function Sd(){let e=d.llmPhase;if(e===`idle`)return;let t=d.H*.645,n=d.H*.67,r=d.W/2-170,i=e=>(e/1048576).toFixed(0),a=``,o=0,s=`#19e6ff`;e===`checking`?a=`AI DIRECTOR: CHECKING CACHE`:e===`downloading`?(a=`AI DIRECTOR: DOWNLOADING ${i(d.llmLoaded)} / ${i(d.llmTotal)} MB`,o=d.llmTotal>0?d.llmLoaded/d.llmTotal:0):e===`cached`?(a=`AI DIRECTOR: MODEL CACHED`,o=1):e===`loading`?(a=`AI DIRECTOR: LOADING MODEL ${i(d.llmLoaded)} / ${i(d.llmTotal)} MB`,o=d.llmTotal>0?d.llmLoaded/d.llmTotal:0):e===`prefilling`?(a=`AI DIRECTOR: PREPARING PROMPT${d.llmMessage?`  ·  `+d.llmMessage:``}`,o=1,s=`#ffd24d`):e===`ready`?(a=`AI DIRECTOR: ONLINE`+(d.llmMessage?`  ·  `+d.llmMessage.slice(0,48):``),o=1,s=`#5cff8f`):(a=`AI DIRECTOR OFFLINE — GAME RUNS WITHOUT IT`,o=0,s=`#ff5cf4`),z(`AI DIRECTOR`,d.W/2,t,11,`rgba(160,200,255,0.65)`,`center`),x.fillStyle=`rgba(140,240,255,0.12)`,x.fillRect(r,n,340,6),x.fillStyle=s,x.shadowColor=s,x.shadowBlur=8,x.fillRect(r,n,340*Math.max(0,Math.min(1,o)),6),x.shadowBlur=0;let c=e===`error`?`rgba(255,140,235,0.85)`:e===`ready`?`rgba(92,255,143,0.9)`:`rgba(160,200,255,0.75)`;z(a+(e===`error`&&d.llmMessage?`  ·  `+d.llmMessage.slice(0,40):``),d.W/2,n+22,10,c,`center`)}function Cd(){x.fillStyle=`rgba(2,4,12,0.35)`,x.fillRect(0,0,d.W,d.H);let e=.75+.25*Math.sin(d.time*2.2);z(`NEON VOID`,d.W/2,d.H*.28,68,`#19e6ff`,`center`,8+30*e),z(`S U R V I V E   T H E   S W A R M`,d.W/2,d.H*.28+34,15,`rgba(160,200,255,0.8)`,`center`);let t=d.H*.48,n=be();if(z(n?`MOVE  —  LEFT STICK / WASD`:`MOVE  —  WASD / ARROWS`,d.W/2,t,16,`rgba(210,230,255,0.85)`,`center`),z(n?`AIM & SHOOT  —  RIGHT STICK / MOUSE`:`AIM & SHOOT  —  MOUSE / SPACE`,d.W/2,t+26,16,`rgba(210,230,255,0.85)`,`center`),z(n?`PAUSE  —  START / P / ESC`:`PAUSE  —  P / ESC`,d.W/2,t+52,16,`rgba(210,230,255,0.85)`,`center`),!d.modelChosen)xd();else{if(Sd(),x.globalAlpha=e,bs())z(n?`PRESS A OR CLICK TO START`:`CLICK OR PRESS ENTER TO START`,d.W/2,d.H*.78,20,`#eaf6ff`,`center`,10);else{let e=.55+.45*Math.abs(Math.sin(d.time*2.5));z(`WAITING FOR THE AI DIRECTOR...`,d.W/2,d.H*.78,20,`rgba(255,210,77,${e.toFixed(2)})`,`center`,10)}x.globalAlpha=1}d.high>0&&z(`BEST `+d.high.toLocaleString(),d.W/2,d.H*.78+34,15,`rgba(160,200,255,0.7)`,`center`)}function wd(){x.fillStyle=`rgba(2,4,12,0.55)`,x.fillRect(0,0,d.W,d.H),z(`GAME OVER`,d.W/2,d.H*.32,58,`#ff2d6f`,`center`,26),z(`SCORE  `+d.score.toLocaleString(),d.W/2,d.H*.32+52,26,`#eaf6ff`,`center`,8),z(`WAVE REACHED  `+d.wave+`   ·   UPGRADES  `+d.upgradeIdx,d.W/2,d.H*.32+84,16,`rgba(160,200,255,0.85)`,`center`),d.newBest?(x.globalAlpha=.7+.3*Math.sin(d.time*5),z(`★ NEW BEST ★`,d.W/2,d.H*.32+118,20,`#ffd24d`,`center`,12),x.globalAlpha=1):z(`BEST  `+d.high.toLocaleString(),d.W/2,d.H*.32+118,16,`rgba(160,200,255,0.7)`,`center`),d.time-d.gameOverAt>.8&&(x.globalAlpha=.7+.3*Math.sin(d.time*4),z(be()?`PRESS A OR CLICK TO RETRY`:`CLICK OR PRESS ENTER TO RETRY`,d.W/2,d.H*.75,18,`#eaf6ff`,`center`,8),x.globalAlpha=1)}function Td(){tt(),x.fillStyle=`rgba(2,4,12,0.5)`,x.fillRect(0,0,d.W,d.H);let e=vd(),t=e.length;d.bestiaryIndex=g(d.bestiaryIndex,0,Math.max(0,t-1)),z(`PAUSED - THREAT DATABASE`,d.W/2,d.H*.12,28,`#eaf6ff`,`center`,14);let n=e[d.bestiaryIndex];if(!n){hd(null),z(`NOTHING TO SCAN YET`,d.W/2,d.H/2,18,`rgba(160,200,255,0.8)`,`center`),z(`PRESS P OR ESC TO RESUME`,d.W/2,d.H/2+32,14,`rgba(160,200,255,0.7)`,`center`);return}let r=d.W/2,i=d.H*.32,a=58+Math.sin(d.time*2.2)*3;if(x.save(),x.shadowColor=n.color,x.shadowBlur=22,x.strokeStyle=n.color,x.lineWidth=2.5,n.snakeSpec&&Ed(n.snakeSpec).length)Dd(n,r,i,a);else if(n.sections&&n.sections.length){let e=a/Math.max(1,Dr(n.sections)),t=d.time*.9,o=Math.cos(t),s=Math.sin(t),c=[...n.sections].sort((e,t)=>t.depth-e.depth);for(let n of c){let a=r+(n.dx*o-n.dy*s)*e,c=i+(n.dx*s+n.dy*o)*e;x.strokeStyle=n.color,x.shadowColor=n.color,x.fillStyle=v(n.color,.12),Uu(a,c,{...n,r:n.r*e},t+n.rot),x.fill(),x.stroke(),x.fillStyle=`rgba(255,255,255,0.85)`,x.beginPath(),x.arc(a,c,2*e,0,p),x.fill()}}else x.fillStyle=v(n.color,.12),Uu(r,i,{sides:n.sides,r:a/Math.max(1,n.aspect),aspect:n.aspect,aspectSymmetry:n.aspectSymmetry,spikes:n.spikes,vertexScales:n.vertexScales,offset:n.offset},d.time*.9),x.fill(),x.stroke(),x.shadowBlur=0,x.fillStyle=`rgba(255,255,255,0.85)`,x.beginPath(),x.arc(r,i,5,0,p),x.fill();x.restore();let o=n.kind===`ai`?`AI-GENERATED`:`BUILT-IN`,s=n.kind===`ai`?`#ff4dd2`:`rgba(160,200,255,0.6)`,c=(n.enemyClass?n.enemyClass.toUpperCase()+` · `:``)+(n.snake?`SNAKE `+n.snake+` · `:``);z(n.name,d.W/2,d.H*.55,26,n.color,`center`,12),z(c+o,d.W/2,d.H*.55+22,11,s,`center`),x.font=`13px Consolas, "Courier New", monospace`,x.textAlign=`center`,x.textBaseline=`alphabetic`,x.fillStyle=`rgba(210,230,255,0.9)`,$e(n.description||`No scan data.`,Math.min(560,d.W-120)).forEach((e,t)=>x.fillText(e,d.W/2,d.H*.62+t*19));let l=`HP `+n.maxHp+`  ·  SPEED `+Math.round(n.speed)+`  ·  `+n.points+` PTS`;n.attackCooldown>0&&(l+=`  ·  FIRE `+n.attackCooldown.toFixed(1)+`s @ `+Math.round(n.bulletSpeed)),z(l,d.W/2,d.H*.72,13,`rgba(160,200,255,0.85)`,`center`),z(d.bestiaryIndex+1+` / `+t,d.W/2,d.H*.79,15,`#eaf6ff`,`center`,6);let u=d.W/2-85,f=d.H*.79+14,m=d.mouse.x>=u&&d.mouse.x<=u+170&&d.mouse.y>=f&&d.mouse.y<=f+30;x.save(),x.strokeStyle=m?`#ffffff`:n.color,x.fillStyle=v(n.color,m?.28:.14),x.lineWidth=1.5,x.shadowColor=n.color,x.shadowBlur=m?14:6,x.beginPath(),x.rect(u,f,170,30),x.fill(),x.stroke(),x.restore(),z(`SPAWN  [ENTER`+(be()?` / A`:``)+`]`,d.W/2,f+20,12,m?`#ffffff`:n.color,`center`),hd({x:u,y:f,w:170,h:30}),z(`W/S OR UP/DOWN TO BROWSE`,d.W/2,d.H*.85,12,`rgba(160,200,255,0.65)`,`center`),z(`P OR ESC TO RESUME`,d.W/2,d.H*.89,12,`rgba(160,200,255,0.65)`,`center`)}function Ed(e){return e.pattern.map(e=>En(e)).filter(e=>!!e)}function Dd(e,t,n,r){let i=e.snakeSpec,a=Ed(i),o=Math.max(2,Math.min(120,Math.round(i.length))),s=Math.max(4,e.radius),c=[],l=s,u=0;for(let e=0;e<o;e++){let t=a[e%a.length];u+=(l+t.radius)*Fn,c.push(u),l=t.radius}let f=d.W*.82,m=Math.min(r*.5/s,f/Math.max(1,u)),h=new Ln,g=Math.min(r*.9,40),_=d.time*1.4,y=u*m,b=t+y/2;for(let e=0;e<=160;e++){let t=e/160,r=b-y*(1-t);h.push(r,n+Math.sin(_+t*6)*g)}let S=e=>h.sample(e);x.save(),x.shadowBlur=0,x.lineCap=`round`;for(let e=0;e<o;e++){let t=S(c[e]*m),n=S((e?c[e-1]:0)*m),r=a[e%a.length];x.strokeStyle=v(r.color,.45),x.lineWidth=Math.max(2,r.radius*m*.5),x.beginPath(),x.moveTo(n.x,n.y),x.lineTo(t.x,t.y),x.stroke()}x.lineWidth=1.6;for(let e=o-1;e>=0;e--){let t=S(c[e]*m),n=a[e%a.length];x.strokeStyle=n.color,x.fillStyle=v(n.color,.14),Uu(t.x,t.y,{sides:n.sides,r:n.radius*m,aspect:n.aspect??1,aspectSymmetry:n.aspectSymmetry??2,spikes:n.spikes??0,vertexScales:n.vertexScales,offset:gr(n)},t.angle),x.fill(),x.stroke()}let C=S(0);x.shadowColor=e.color,x.shadowBlur=18,x.strokeStyle=e.color,x.lineWidth=2.5,x.fillStyle=v(e.color,.12),Uu(C.x,C.y,{sides:e.sides,r:s*m,aspect:e.aspect,aspectSymmetry:e.aspectSymmetry,spikes:e.spikes,vertexScales:e.vertexScales,offset:e.offset},C.angle),x.fill(),x.stroke(),x.shadowBlur=0,x.fillStyle=`rgba(255,255,255,0.85)`,x.beginPath(),x.arc(C.x,C.y,3.5,0,p),x.fill(),x.restore()}var Od=[`Space`,`Tab`,`ArrowUp`,`ArrowDown`,`ArrowLeft`,`ArrowRight`],kd=null;function Ad(e){let t=vd().length-1;d.bestiaryIndex=Math.min(Math.max(0,d.bestiaryIndex+e),Math.max(0,t))}function jd(){d.state===`playing`?d.state=`paused`:d.state===`paused`&&(d.state=`playing`)}function Md(e){let t=As().length;d.modelSel=d.modelSel<0?Math.max(0,As().findIndex(e=>e.id===js())):(d.modelSel+e+t)%t}function Nd(){return d.state===`menu`&&bs()}function Pd(){return d.state===`gameover`&&d.time-d.gameOverAt>.8}function Fd(e){if(ye(e),be()&&kd&&d.state!==`debug`){if(d.state===`upgrade`){let e=d.choices.length;if(!e)return;let t=R(`left`)||R(`up`),n=R(`right`)||R(`down`);if(t||n){let t=n?1:-1;d.upgradeSel=d.upgradeSel<0?n?0:e-1:(d.upgradeSel+t+e)%e}R(`a`)&&d.upgradeSel>=0&&(N(),Be(d.upgradeSel))}else R(`start`)?(N(),jd()):d.state===`paused`?(R(`down`)&&Ad(1),R(`up`)&&Ad(-1),R(`a`)&&gd()):d.state===`menu`&&!d.modelChosen?(d.modelSel<0&&be()&&(d.modelSel=Math.max(0,As().findIndex(e=>e.id===js()))),(R(`left`)||R(`up`))&&Md(-1),(R(`right`)||R(`down`))&&Md(1),R(`a`)&&d.modelSel>=0&&(N(),kd.chooseModel(As()[d.modelSel].id))):R(`a`)&&(N(),(Nd()||Pd())&&kd.startGame())}}function Id(e){kd=e,window.addEventListener(`keydown`,t=>{if(d.state===`menu`&&!d.modelChosen){if(t.code===`Digit1`||t.code===`Digit2`||t.code===`Digit3`){N();let n=As()[Number(t.code.slice(5))-1];n&&e.chooseModel(n.id);return}if(t.code===`ArrowLeft`||t.code===`KeyA`||t.code===`ArrowUp`||t.code===`KeyW`){Md(-1);return}if(t.code===`ArrowRight`||t.code===`KeyD`||t.code===`ArrowDown`||t.code===`KeyS`){Md(1);return}if((t.code===`Enter`||t.code===`Space`)&&d.modelSel>=0){N(),e.chooseModel(As()[d.modelSel].id);return}}if(d.keys[t.code]=!0,Od.includes(t.code)&&t.preventDefault(),N(),t.code===`Backquote`)Ct();else if(d.state===`debug`)Rt(t);else if(d.state===`upgrade`)t.code===`Digit1`&&Be(0),t.code===`Digit2`&&Be(1),t.code===`Digit3`&&Be(2);else{if((t.code===`KeyP`||t.code===`Escape`)&&jd(),d.state===`paused`){if(t.code===`ArrowDown`||t.code===`KeyS`){Ad(1);return}if(t.code===`ArrowUp`||t.code===`KeyW`){Ad(-1);return}if(t.code===`Enter`||t.code===`KeyE`){gd();return}}t.code===`KeyG`&&d.state===`playing`?Ol():t.code===`KeyB`&&d.state===`playing`?kl():(t.code===`Enter`||t.code===`Space`)&&(Nd()||Pd())&&e.startGame()}}),window.addEventListener(`keyup`,e=>{d.keys[e.code]=!1}),window.addEventListener(`mousemove`,e=>{e.target?.closest?.(`#llm-panel, #llm-toggle`)||(d.mouse.x=e.clientX,d.mouse.y=e.clientY,we(),d.upgradeSel=-1)}),window.addEventListener(`mousedown`,t=>{if(d.state===`menu`&&!d.modelChosen){if(t.target?.closest?.(`#llm-panel, #llm-toggle`))return;N();let n=d.modelRects.findIndex(e=>t.clientX>=e.x&&t.clientX<=e.x+e.w&&t.clientY>=e.y&&t.clientY<=e.y+e.h);n>=0&&e.chooseModel(As()[n].id)}else{if(d.state===`paused`&&md){let e=md;if(t.clientX>=e.x&&t.clientX<=e.x+e.w&&t.clientY>=e.y&&t.clientY<=e.y+e.h){gd();return}}if(!t.target?.closest?.(`#llm-panel, #llm-toggle`)){if(N(),d.state===`upgrade`)for(let e=0;e<d.cardRects.length;e++){let t=d.cardRects[e];if(t&&d.mouse.x>=t.x&&d.mouse.x<=t.x+t.w&&d.mouse.y>=t.y&&d.mouse.y<=t.y+t.h){Be(e);return}}else(Nd()||Pd())&&e.startGame(),d.mouse.down=!0}}}),window.addEventListener(`mouseup`,()=>{d.mouse.down=!1}),window.addEventListener(`wheel`,e=>{d.state===`debug`?zt(e.deltaY):d.state===`paused`&&(e.deltaY>0?Ad(1):e.deltaY<0&&Ad(-1))}),window.addEventListener(`blur`,()=>{d.state===`playing`&&(d.state=`paused`),d.mouse.down=!1;for(let e in d.keys)d.keys[e]=!1}),document.addEventListener(`contextmenu`,e=>e.preventDefault())}var Ld=null,Rd=!1;function zd(e){d.llmLoaded=e.loaded,d.llmTotal=e.total,e.phase===`ready`?Rd?(d.llmPhase=`ready`,d.llmMessage=vs().label):(Rd=!0,d.llmPhase=`prefilling`,d.llmMessage=vs().label,Jl().then(()=>{d.llmPhase=`ready`,d.llmMessage=vs().label,B(!0,`director ready (${vs().label})`)},()=>{d.llmPhase=`error`,d.llmMessage=`prompt prefill failed`})):(d.llmPhase=e.phase,d.llmMessage=e.message??``)}function Bd(){if(Ld&&Ld.phase!==`error`){zd(Ld);return}Ld={phase:`checking`,loaded:0,total:0},zd(Ld);let e=e=>{Ld=e,zd(e),e.phase===`ready`&&B(!0,`on-device model ready`)};Pc(async()=>{let{ensureLlm:e}=await import(`./llm-C92M2kTp.js`);return{ensureLlm:e}},[],import.meta.url).then(({ensureLlm:t})=>t(e)).catch(t=>{Ld?.phase!==`error`&&e({phase:`error`,loaded:0,total:0,message:String(t)}),B(!1,`model load failed: `+String(t).slice(0,120))})}function Vd(e){for(w(e),go(e),yo(e),bo(e),xo(),Fa(e,!0),Va(e),Ha(e),Ua(e),Xa(e),$a(e),So(e),wu(e),Co(e),wo(e),To(e),d.chainCd=Math.max(0,d.chainCd-e),d.combo>0&&(d.comboTimer-=e,d.comboTimer<=0&&(d.combo=0,d.multiplier=1)),d.shake*=Math.exp(-5.5*e),d.shake<.05&&(d.shake=0),d.redFlash=Math.max(0,d.redFlash-e*1.2),d.reticleKick=Math.max(0,d.reticleKick-e*30),d.waveBanner&&(d.waveBanner.life-=e,d.waveBanner.life<=0&&(d.waveBanner=null)),d.bullets=d.bullets.filter(e=>!e.dead),d.eBullets=d.eBullets.filter(e=>!e.dead),d.turretBullets=d.turretBullets.filter(e=>!e.dead),d.enemies=d.enemies.filter(e=>!e.dead),d.powerups=d.powerups.filter(e=>!e.dead);d.score>=ke();)d.upgradeIdx++,je()>0?d.pendingUnlocks++:d.score+=1e3}function Hd(e){d.laserActive=!1,w(e),Co(e),wo(e),To(e),d.shake*=Math.exp(-5.5*e),d.shake<.05&&(d.shake=0),d.redFlash=Math.max(0,d.redFlash-e*1.2),d.waveBanner&&(d.waveBanner.life-=e,d.waveBanner.life<=0&&(d.waveBanner=null))}function Ud(e){d.laserActive=!1,w(e),yo(e),bo(e),Fa(e,!1),Co(e),wo(e),To(e),d.shake*=Math.exp(-5.5*e),d.shake<.05&&(d.shake=0),d.redFlash=Math.max(0,d.redFlash-e*1.2),d.waveBanner&&(d.waveBanner.life-=e,d.waveBanner.life<=0&&(d.waveBanner=null)),d.bullets=d.bullets.filter(e=>!e.dead),d.eBullets=d.eBullets.filter(e=>!e.dead),d.turretBullets=d.turretBullets.filter(e=>!e.dead),d.enemies=d.enemies.filter(e=>!e.dead)}function Wd(){Ca(),d.score=0,d.newBest=!1,d.combo=0,d.comboTimer=0,d.multiplier=1,d.enemies=[],d.bullets=[],d.eBullets=[],d.particles=[],d.powerups=[],d.floaters=[],d.missiles=[],d.turretBullets=[],d.novas=[],d.lightningFx=[],d.owned={},d.upgradeIdx=0,d.choices=[],d.cardRects=[],d.upgradeSel=-1,d.turretAngle=0,d.turretFire=[],d.turretAim=[],d.orbAngle=0,qa(),po(),d.chainCd=0,d.novaTimer=0,d.pdTimer=0,d.regenTimer=0,d.overdrive=0,d.dashCd=0,d.secondWindUsed=!1,d.pendingUnlocks=0,d.laserActive=!1,d.laserTick=0,d.wave=0,d.spawnQueue=[],d.wavePhase=`break`,d.breakTimer=1.1,d.waveBanner=null,d.shake=0,d.redFlash=0,nn(),il(),d.player=u(d.W,d.H),d.state=`playing`}function Gd(){E(),x.save(),d.shake>.2&&x.translate(m(-d.shake,d.shake),m(-d.shake,d.shake)),Xu(),ad(),dd(),ud(),nd(),rd(),sd(),id(),od(),cd(),fd(),ld(),pd(),x.restore(),d.state===`playing`&&d.player.alive&&d.player.hp===1&&(x.fillStyle=`rgba(255,45,80,${.05+.05*Math.sin(d.time*7)})`,x.fillRect(0,0,d.W,d.H)),(d.state===`playing`||d.state===`upgrade`)&&(tt(),nt()),d.state===`paused`&&Td(),d.state===`debug`&&Bt(),d.state===`menu`&&Cd(),d.state===`gameover`&&wd(),d.state===`upgrade`&&bd(),d.redFlash>0&&(x.fillStyle=`rgba(255,40,60,${d.redFlash*.5})`,x.fillRect(0,0,d.W,d.H)),rt()}var Kd=performance.now();function qd(e){let t=Math.min((e-Kd)/1e3,.033);Kd=e,d.time+=t,Fd(t),d.state===`playing`?Vd(t):d.state===`paused`||d.state===`upgrade`||d.state===`debug`?Hd(t):Ud(t),Gd(),requestAnimationFrame(qd)}function Jd(e){d.modelChosen||(d.modelChosen=!0,ys(e),B(null,`director model chosen: ${e}`),Bd())}function Yd(){d.modelSel=be()?As().findIndex(e=>e.id===js()):-1,Id({startGame:Wd,chooseModel:Jd}),requestAnimationFrame(qd)}var Xd=c(o(((e,t)=>{function n(e){return e instanceof Map?e.clear=e.delete=e.set=function(){throw Error(`map is read-only`)}:e instanceof Set&&(e.add=e.clear=e.delete=function(){throw Error(`set is read-only`)}),Object.freeze(e),Object.getOwnPropertyNames(e).forEach(t=>{let r=e[t],i=typeof r;i!==`object`&&i!==`function`||Object.isFrozen(r)||n(r)}),e}var r=class{constructor(e){e.data===void 0&&(e.data={}),this.data=e.data,this.isMatchIgnored=!1}ignoreMatch(){this.isMatchIgnored=!0}};function i(e){return e.replace(/&/g,`&amp;`).replace(/</g,`&lt;`).replace(/>/g,`&gt;`).replace(/"/g,`&quot;`).replace(/'/g,`&#x27;`)}function a(e,...t){let n=Object.create(null);for(let t in e)n[t]=e[t];return t.forEach(function(e){for(let t in e)n[t]=e[t]}),n}var o=`</span>`,s=e=>!!e.scope,c=(e,{prefix:t})=>{if(e.startsWith(`language:`))return e.replace(`language:`,`language-`);if(e.includes(`.`)){let n=e.split(`.`);return[`${t}${n.shift()}`,...n.map((e,t)=>`${e}${`_`.repeat(t+1)}`)].join(` `)}return`${t}${e}`},l=class{constructor(e,t){this.buffer=``,this.classPrefix=t.classPrefix,e.walk(this)}addText(e){this.buffer+=i(e)}openNode(e){if(!s(e))return;let t=c(e.scope,{prefix:this.classPrefix});this.span(t)}closeNode(e){s(e)&&(this.buffer+=o)}value(){return this.buffer}span(e){this.buffer+=`<span class="${e}">`}},u=(e={})=>{let t={children:[]};return Object.assign(t,e),t},d=class e{constructor(){this.rootNode=u(),this.stack=[this.rootNode]}get top(){return this.stack[this.stack.length-1]}get root(){return this.rootNode}add(e){this.top.children.push(e)}openNode(e){let t=u({scope:e});this.add(t),this.stack.push(t)}closeNode(){if(this.stack.length>1)return this.stack.pop()}closeAllNodes(){for(;this.closeNode(););}toJSON(){return JSON.stringify(this.rootNode,null,4)}walk(e){return this.constructor._walk(e,this.rootNode)}static _walk(e,t){return typeof t==`string`?e.addText(t):t.children&&(e.openNode(t),t.children.forEach(t=>this._walk(e,t)),e.closeNode(t)),e}static _collapse(t){typeof t!=`string`&&t.children&&(t.children.every(e=>typeof e==`string`)?t.children=[t.children.join(``)]:t.children.forEach(t=>{e._collapse(t)}))}},f=class extends d{constructor(e){super(),this.options=e}addText(e){e!==``&&this.add(e)}startScope(e){this.openNode(e)}endScope(){this.closeNode()}__addSublanguage(e,t){let n=e.root;t&&(n.scope=`language:${t}`),this.add(n)}toHTML(){return new l(this,this.options).value()}finalize(){return this.closeAllNodes(),!0}};function p(e){return e?typeof e==`string`?e:e.source:null}function m(e){return _(`(?=`,e,`)`)}function h(e){return _(`(?:`,e,`)*`)}function g(e){return _(`(?:`,e,`)?`)}function _(...e){return e.map(e=>p(e)).join(``)}function v(e){let t=e[e.length-1];return typeof t==`object`&&t.constructor===Object?(e.splice(e.length-1,1),t):{}}function y(...e){return`(`+(v(e).capture?``:`?:`)+e.map(e=>p(e)).join(`|`)+`)`}function b(e){return RegExp(e.toString()+`|`).exec(``).length-1}function x(e,t){let n=e&&e.exec(t);return n&&n.index===0}var S=new RegExp(y(/\[(?:[^\\\]]|\\.)*\]/,/\(\?<(?![=!])[^>]+>/,/\(\?'[^']+'/,/\(\??/,/\\([1-9][0-9]*)/,/\\./));function C(e,{joinWith:t}){let n=0;return e.map(e=>{n+=1;let t=n,r=p(e),i=``;for(;r.length>0;){let e=S.exec(r);if(!e){i+=r;break}i+=r.substring(0,e.index),r=r.substring(e.index+e[0].length),e[0][0]===`\\`&&e[1]?i+=`\\`+String(Number(e[1])+t):(i+=e[0],(e[0]===`(`||/^\(\?[<']/.test(e[0]))&&n++)}return i}).map(e=>`(${e})`).join(t)}var ee=/\b\B/,w=`[a-zA-Z]\\w*`,te=`[a-zA-Z_]\\w*`,T=`\\b\\d+(\\.\\d+)?`,ne=`(-?)(\\b0[xX][a-fA-F0-9]+|(\\b\\d+(\\.\\d*)?|\\.\\d+)([eE][-+]?\\d+)?)`,E=`\\b(0b[01]+)`,D=`!|!=|!==|%|%=|&|&&|&=|\\*|\\*=|\\+|\\+=|,|-|-=|/=|/|:|;|<<|<<=|<=|<|===|==|=|>>>=|>>=|>=|>>>|>>|>|\\?|\\[|\\{|\\(|\\^|\\^=|\\||\\|=|\\|\\||~`,O=(e={})=>{let t=/^#![ ]*\//;return e.binary&&(e.begin=_(t,/.*\b/,e.binary,/\b.*/)),a({scope:`meta`,begin:t,end:/$/,relevance:0,"on:begin":(e,t)=>{e.index!==0&&t.ignoreMatch()}},e)},k={begin:`\\\\[\\s\\S]`,relevance:0},A={scope:`string`,begin:`'`,end:`'`,illegal:`\\n`,contains:[k]},j={scope:`string`,begin:`"`,end:`"`,illegal:`\\n`,contains:[k]},M={begin:/\b(a|an|the|are|I'm|isn't|don't|doesn't|won't|but|just|should|pretty|simply|enough|gonna|going|wtf|so|such|will|you|your|they|like|more)\b/},N=function(e,t,n={}){let r=a({scope:`comment`,begin:e,end:t,contains:[]},n);r.contains.push({scope:`doctag`,begin:`[ ]*(?=(TODO|FIXME|NOTE|BUG|OPTIMIZE|HACK|XXX):)`,end:/(TODO|FIXME|NOTE|BUG|OPTIMIZE|HACK|XXX):/,excludeBegin:!0,relevance:0});let i=y(`I`,`a`,`is`,`so`,`us`,`to`,`at`,`if`,`in`,`it`,`on`,/[A-Za-z]+['](d|ve|re|ll|t|s|n)/,/[A-Za-z]+[-][a-z]+/,/[A-Za-z][a-z]{2,}/);return r.contains.push({begin:_(/[ ]+/,`(`,i,/[.]?[:]?([.][ ]|[ ])/,`){3}`)}),r},P=N(`//`,`$`),re=N(`/\\*`,`\\*/`),F=N(`#`,`$`),I=Object.freeze({__proto__:null,APOS_STRING_MODE:A,BACKSLASH_ESCAPE:k,BINARY_NUMBER_MODE:{scope:`number`,begin:E,relevance:0},BINARY_NUMBER_RE:E,COMMENT:N,C_BLOCK_COMMENT_MODE:re,C_LINE_COMMENT_MODE:P,C_NUMBER_MODE:{scope:`number`,begin:ne,relevance:0},C_NUMBER_RE:ne,END_SAME_AS_BEGIN:function(e){return Object.assign(e,{"on:begin":(e,t)=>{t.data._beginMatch=e[1]},"on:end":(e,t)=>{t.data._beginMatch!==e[1]&&t.ignoreMatch()}})},HASH_COMMENT_MODE:F,IDENT_RE:w,MATCH_NOTHING_RE:ee,METHOD_GUARD:{begin:`\\.\\s*[a-zA-Z_]\\w*`,relevance:0},NUMBER_MODE:{scope:`number`,begin:T,relevance:0},NUMBER_RE:T,PHRASAL_WORDS_MODE:M,QUOTE_STRING_MODE:j,REGEXP_MODE:{scope:`regexp`,begin:/\/(?=[^/\n]*\/)/,end:/\/[gimuy]*/,contains:[k,{begin:/\[/,end:/\]/,relevance:0,contains:[k]}]},RE_STARTERS_RE:D,SHEBANG:O,TITLE_MODE:{scope:`title`,begin:w,relevance:0},UNDERSCORE_IDENT_RE:te,UNDERSCORE_TITLE_MODE:{scope:`title`,begin:te,relevance:0}});function ie(e,t){e.input[e.index-1]===`.`&&t.ignoreMatch()}function ae(e,t){e.className!==void 0&&(e.scope=e.className,delete e.className)}function oe(e,t){t&&e.beginKeywords&&(e.begin=`\\b(`+e.beginKeywords.split(` `).join(`|`)+`)(?!\\.)(?=\\b|\\s)`,e.__beforeBegin=ie,e.keywords=e.keywords||e.beginKeywords,delete e.beginKeywords,e.relevance===void 0&&(e.relevance=0))}function se(e,t){Array.isArray(e.illegal)&&(e.illegal=y(...e.illegal))}function ce(e,t){if(e.match){if(e.begin||e.end)throw Error(`begin & end are not supported with match`);e.begin=e.match,delete e.match}}function le(e,t){e.relevance===void 0&&(e.relevance=1)}var L=(e,t)=>{if(!e.beforeMatch)return;if(e.starts)throw Error(`beforeMatch cannot be used with starts`);let n=Object.assign({},e);Object.keys(e).forEach(t=>{delete e[t]}),e.keywords=n.keywords,e.begin=_(n.beforeMatch,m(n.begin)),e.starts={relevance:0,contains:[Object.assign(n,{endsParent:!0})]},e.relevance=0,delete n.beforeMatch},ue=[`of`,`and`,`for`,`in`,`not`,`or`,`if`,`then`,`parent`,`list`,`value`],de=`keyword`;function fe(e,t,n=de){let r=Object.create(null);return typeof e==`string`?i(n,e.split(` `)):Array.isArray(e)?i(n,e):Object.keys(e).forEach(function(n){Object.assign(r,fe(e[n],t,n))}),r;function i(e,n){t&&(n=n.map(e=>e.toLowerCase())),n.forEach(function(t){let n=t.split(`|`);r[n[0]]=[e,pe(n[0],n[1])]})}}function pe(e,t){return t?Number(t):+!me(e)}function me(e){return ue.includes(e.toLowerCase())}var he={},ge=e=>{console.error(e)},_e=(e,...t)=>{console.log(`WARN: ${e}`,...t)},ve=(e,t)=>{he[`${e}/${t}`]||(console.log(`Deprecated as of ${e}. ${t}`),he[`${e}/${t}`]=!0)},ye=Error();function be(e,t,{key:n}){let r=0,i=e[n],a={},o={};for(let e=1;e<=t.length;e++)o[e+r]=i[e],a[e+r]=!0,r+=b(t[e-1]);e[n]=o,e[n]._emit=a,e[n]._multi=!0}function xe(e){if(Array.isArray(e.begin)){if(e.skip||e.excludeBegin||e.returnBegin)throw ge(`skip, excludeBegin, returnBegin not compatible with beginScope: {}`),ye;if(typeof e.beginScope!=`object`||e.beginScope===null)throw ge(`beginScope must be object`),ye;be(e,e.begin,{key:`beginScope`}),e.begin=C(e.begin,{joinWith:``})}}function Se(e){if(Array.isArray(e.end)){if(e.skip||e.excludeEnd||e.returnEnd)throw ge(`skip, excludeEnd, returnEnd not compatible with endScope: {}`),ye;if(typeof e.endScope!=`object`||e.endScope===null)throw ge(`endScope must be object`),ye;be(e,e.end,{key:`endScope`}),e.end=C(e.end,{joinWith:``})}}function Ce(e){e.scope&&typeof e.scope==`object`&&e.scope!==null&&(e.beginScope=e.scope,delete e.scope)}function we(e){Ce(e),typeof e.beginScope==`string`&&(e.beginScope={_wrap:e.beginScope}),typeof e.endScope==`string`&&(e.endScope={_wrap:e.endScope}),xe(e),Se(e)}function R(e){function t(t,n){return new RegExp(p(t),`m`+(e.case_insensitive?`i`:``)+(e.unicodeRegex?`u`:``)+(n?`g`:``))}class n{constructor(){this.matchIndexes={},this.regexes=[],this.matchAt=1,this.position=0}addRule(e,t){t.position=this.position++,this.matchIndexes[this.matchAt]=t,this.regexes.push([t,e]),this.matchAt+=b(e)+1}compile(){this.regexes.length===0&&(this.exec=()=>null);let e=this.regexes.map(e=>e[1]);this.matcherRe=t(C(e,{joinWith:`|`}),!0),this.lastIndex=0}exec(e){this.matcherRe.lastIndex=this.lastIndex;let t=this.matcherRe.exec(e);if(!t)return null;let n=t.findIndex((e,t)=>t>0&&e!==void 0),r=this.matchIndexes[n];return t.splice(0,n),Object.assign(t,r)}}class r{constructor(){this.rules=[],this.multiRegexes=[],this.count=0,this.lastIndex=0,this.regexIndex=0}getMatcher(e){if(this.multiRegexes[e])return this.multiRegexes[e];let t=new n;return this.rules.slice(e).forEach(([e,n])=>t.addRule(e,n)),t.compile(),this.multiRegexes[e]=t,t}resumingScanAtSamePosition(){return this.regexIndex!==0}considerAll(){this.regexIndex=0}addRule(e,t){this.rules.push([e,t]),t.type===`begin`&&this.count++}exec(e){let t=this.getMatcher(this.regexIndex);t.lastIndex=this.lastIndex;let n=t.exec(e);if(this.resumingScanAtSamePosition()&&!(n&&n.index===this.lastIndex)){let t=this.getMatcher(0);t.lastIndex=this.lastIndex+1,n=t.exec(e)}return n&&(this.regexIndex+=n.position+1,this.regexIndex===this.count&&this.considerAll()),n}}function i(e){let t=new r;return e.contains.forEach(e=>t.addRule(e.begin,{rule:e,type:`begin`})),e.terminatorEnd&&t.addRule(e.terminatorEnd,{type:`end`}),e.illegal&&t.addRule(e.illegal,{type:`illegal`}),t}function o(n,r){let a=n;if(n.isCompiled)return a;[ae,ce,we,L].forEach(e=>e(n,r)),e.compilerExtensions.forEach(e=>e(n,r)),n.__beforeBegin=null,[oe,se,le].forEach(e=>e(n,r)),n.isCompiled=!0;let s=null;return typeof n.keywords==`object`&&n.keywords.$pattern&&(n.keywords=Object.assign({},n.keywords),s=n.keywords.$pattern,delete n.keywords.$pattern),s||=/\w+/,n.keywords&&=fe(n.keywords,e.case_insensitive),a.keywordPatternRe=t(s,!0),r&&(n.begin||=/\B|\b/,a.beginRe=t(a.begin),!n.end&&!n.endsWithParent&&(n.end=/\B|\b/),n.end&&(a.endRe=t(a.end)),a.terminatorEnd=p(a.end)||``,n.endsWithParent&&r.terminatorEnd&&(a.terminatorEnd+=(n.end?`|`:``)+r.terminatorEnd)),n.illegal&&(a.illegalRe=t(n.illegal)),n.contains||=[],n.contains=[].concat(...n.contains.map(function(e){return Ee(e===`self`?n:e)})),n.contains.forEach(function(e){o(e,a)}),n.starts&&o(n.starts,r),a.matcher=i(a),a}if(e.compilerExtensions||=[],e.contains&&e.contains.includes(`self`))throw Error("ERR: contains `self` is not supported at the top-level of a language.  See documentation.");return e.classNameAliases=a(e.classNameAliases||{}),o(e)}function Te(e){return e?e.endsWithParent||Te(e.starts):!1}function Ee(e){return e.variants&&!e.cachedVariants&&(e.cachedVariants=e.variants.map(function(t){return a(e,{variants:null},t)})),e.cachedVariants?e.cachedVariants:Te(e)?a(e,{starts:e.starts?a(e.starts):null}):Object.isFrozen(e)?a(e):e}var De=`11.12.0`,Oe=class extends Error{constructor(e,t){super(e),this.name=`HTMLInjectionError`,this.html=t}},ke=i,Ae=a,je=Symbol(`nomatch`),Me=7,Ne=function(e){let t=Object.create(null),i=Object.create(null),a=[],o=!0,s=`Could not find the language '{}', did you forget to load/include a language module?`,c={disableAutodetect:!0,name:`Plain text`,contains:[]},l={ignoreUnescapedHTML:!1,throwUnescapedHTML:!1,noHighlightRe:/^(no-?highlight)$/i,languageDetectRe:/\blang(?:uage)?-([\w-]+)\b/i,classPrefix:`hljs-`,cssSelector:`pre code`,languages:null,__emitter:f};function u(e){return l.noHighlightRe.test(e)}function d(e){let t=e.className+` `;t+=e.parentNode?e.parentNode.className:``;let n=l.languageDetectRe.exec(t);if(n){let t=A(n[1]);return t||(_e(s.replace(`{}`,n[1])),_e(`Falling back to no-highlight mode for this block.`,e)),t?n[1]:`no-highlight`}return t.split(/\s+/).find(e=>u(e)||A(e))}function p(e,t,n){let r=``,i=``;typeof t==`object`?(r=e,n=t.ignoreIllegals,i=t.language):(ve(`10.7.0`,`highlight(lang, code, ...args) has been deprecated.`),ve(`10.7.0`,`Please use highlight(code, options) instead.
https://github.com/highlightjs/highlight.js/issues/2277`),i=e,r=t),n===void 0&&(n=!0);let a={code:r,language:i};F(`before:highlight`,a);let o=a.result?a.result:v(a.language,a.code,n);return o.code=a.code,F(`after:highlight`,o),o}function v(e,n,i,a){let c=Object.create(null);function u(e,t){return e.keywords[t]}function d(){if(!D.keywords){k.addText(j);return}let e=0;D.keywordPatternRe.lastIndex=0;let t=D.keywordPatternRe.exec(j),n=``;for(;t;){n+=j.substring(e,t.index);let r=T.case_insensitive?t[0].toLowerCase():t[0],i=u(D,r);if(i){let[e,a]=i;if(k.addText(n),n=``,c[r]=(c[r]||0)+1,c[r]<=Me&&(M+=a),e.startsWith(`_`))n+=t[0];else{let n=T.classNameAliases[e]||e;m(t[0],n)}}else n+=t[0];e=D.keywordPatternRe.lastIndex,t=D.keywordPatternRe.exec(j)}n+=j.substring(e),k.addText(n)}function f(){if(j===``)return;let e=null;if(typeof D.subLanguage==`string`){if(!t[D.subLanguage]){k.addText(j);return}e=v(D.subLanguage,j,!0,O[D.subLanguage]),O[D.subLanguage]=e._top}else e=S(j,D.subLanguage.length?D.subLanguage:null);D.relevance>0&&(M+=e.relevance),k.__addSublanguage(e._emitter,e.language)}function p(){D.subLanguage==null?d():f(),j=``}function m(e,t){e!==``&&(k.startScope(t),k.addText(e),k.endScope())}function h(e,t){let n=1,r=t.length-1;for(;n<=r;){if(!e._emit[n]){n++;continue}let r=T.classNameAliases[e[n]]||e[n],i=t[n];r?m(i,r):(j=i,d(),j=``),n++}}function g(e,t){return e.scope&&typeof e.scope==`string`&&k.openNode(T.classNameAliases[e.scope]||e.scope),e.beginScope&&(e.beginScope._wrap?(m(j,T.classNameAliases[e.beginScope._wrap]||e.beginScope._wrap),j=``):e.beginScope._multi&&(h(e.beginScope,t),j=``)),D=Object.create(e,{parent:{value:D}}),D}function _(e,t,n){let i=x(e.endRe,n);if(i){if(e[`on:end`]){let n=new r(e);e[`on:end`](t,n),n.isMatchIgnored&&(i=!1)}if(i){for(;e.endsParent&&e.parent;)e=e.parent;return e}}if(e.endsWithParent)return _(e.parent,t,n)}function y(e){return D.matcher.regexIndex===0?(j+=e[0],1):(re=!0,0)}function b(e){let t=e[0],n=e.rule,i=new r(n),a=[n.__beforeBegin,n[`on:begin`]];for(let n of a)if(n&&(n(e,i),i.isMatchIgnored))return y(t);return n.skip?j+=t:(n.excludeBegin&&(j+=t),p(),!n.returnBegin&&!n.excludeBegin&&(j=t)),g(n,e),n.returnBegin?0:t.length}function C(e){let t=e[0],r=n.substring(e.index),i=_(D,e,r);if(!i)return je;let a=D;D.endScope&&D.endScope._wrap?(p(),m(t,D.endScope._wrap)):D.endScope&&D.endScope._multi?(p(),h(D.endScope,e)):a.skip?j+=t:(a.returnEnd||a.excludeEnd||(j+=t),p(),a.excludeEnd&&(j=t));do D.scope&&k.closeNode(),!D.skip&&!D.subLanguage&&(M+=D.relevance),D=D.parent;while(D!==i.parent);return i.starts&&g(i.starts,e),a.returnEnd?0:t.length}function ee(){let e=[];for(let t=D;t!==T;t=t.parent)t.scope&&e.unshift(t.scope);e.forEach(e=>k.openNode(e))}let w={};function te(t,r){let a=r&&r[0];if(j+=t,a==null)return p(),0;if(w.type===`begin`&&r.type===`end`&&w.index===r.index&&a===``){if(j+=n.slice(r.index,r.index+1),!o){let t=Error(`0 width match regex (${e})`);throw t.languageName=e,t.badRule=w.rule,t}return 1}if(w=r,r.type===`begin`)return b(r);if(r.type===`illegal`&&!i){let e=Error(`Illegal lexeme "`+a+`" for mode "`+(D.scope||`<unnamed>`)+`"`);throw e.mode=D,e}if(r.type===`end`){let e=C(r);if(e!==je)return e}if(r.type===`illegal`&&a===``)return r.index===n.length||(j+=`
`),1;if(P>1e5&&P>r.index*3)throw Error(`potential infinite loop, way more iterations than matches`);return j+=a,a.length}let T=A(e);if(!T)throw ge(s.replace(`{}`,e)),Error(`Unknown language: "`+e+`"`);let ne=R(T),E=``,D=a||ne,O={},k=new l.__emitter(l);ee();let j=``,M=0,N=0,P=0,re=!1;try{if(T.__emitTokens)T.__emitTokens(n,k);else{for(D.matcher.considerAll();;){P++,re?re=!1:D.matcher.considerAll(),D.matcher.lastIndex=N;let e=D.matcher.exec(n);if(!e)break;let t=te(n.substring(N,e.index),e);N=e.index+t}te(n.substring(N))}return k.finalize(),E=k.toHTML(),{language:e,value:E,relevance:M,illegal:!1,_emitter:k,_top:D}}catch(t){if(t.message&&t.message.includes(`Illegal`))return{language:e,value:ke(n),illegal:!0,relevance:0,_illegalBy:{message:t.message,index:N,context:n.slice(N-100,N+100),mode:t.mode,resultSoFar:E},_emitter:k};if(o)return{language:e,value:ke(n),illegal:!1,relevance:0,errorRaised:t,_emitter:k,_top:D};throw t}}function b(e){let t={value:ke(e),illegal:!1,relevance:0,_top:c,_emitter:new l.__emitter(l)};return t._emitter.addText(e),t}function S(e,n){n=n||l.languages||Object.keys(t);let r=b(e),i=n.filter(A).filter(M).map(t=>v(t,e,!1));i.unshift(r);let[a,o]=i.sort((e,t)=>{if(e.relevance!==t.relevance)return t.relevance-e.relevance;if(e.language&&t.language){if(A(e.language).supersetOf===t.language)return 1;if(A(t.language).supersetOf===e.language)return-1}return 0}),s=a;return s.secondBest=o,s}function C(e,t,n){let r=t&&i[t]||n;e.classList.add(`hljs`),e.classList.add(`language-${r}`)}function ee(e){let t=null,n=d(e);if(u(n))return;if(F(`before:highlightElement`,{el:e,language:n}),e.dataset.highlighted){console.log("Element previously highlighted. To highlight again, first unset `dataset.highlighted`.",e);return}if(e.children.length>0&&(l.ignoreUnescapedHTML||(console.warn(`One of your code blocks includes unescaped HTML. This is a potentially serious security risk.`),console.warn(`https://github.com/highlightjs/highlight.js/wiki/security`),console.warn(`The element with unescaped HTML:`),console.warn(e)),l.throwUnescapedHTML))throw new Oe(`One of your code blocks includes unescaped HTML.`,e.innerHTML);t=e;let r=t.textContent,i=n?p(r,{language:n,ignoreIllegals:!0}):S(r);e.innerHTML=i.value,e.dataset.highlighted=`yes`,C(e,n,i.language),e.result={language:i.language,re:i.relevance,relevance:i.relevance},i.secondBest&&(e.secondBest={language:i.secondBest.language,relevance:i.secondBest.relevance}),F(`after:highlightElement`,{el:e,result:i,text:r})}function w(e){l=Ae(l,e)}let te=()=>{E(),ve(`10.6.0`,`initHighlighting() deprecated.  Use highlightAll() now.`)};function T(){E(),ve(`10.6.0`,`initHighlightingOnLoad() deprecated.  Use highlightAll() now.`)}let ne=!1;function E(){function e(){E()}document.readyState===`loading`?(ne||window.addEventListener(`DOMContentLoaded`,e,!1),ne=!0):document.querySelectorAll(l.cssSelector).forEach(ee)}function D(n,r){let i=null;try{i=r(e)}catch(e){if(ge(`Language definition for '{}' could not be registered.`.replace(`{}`,n)),o)ge(e);else throw e;i=c}i.name||(i.name=n),t[n]=i,i.rawDefinition=r.bind(null,e),i.aliases&&j(i.aliases,{languageName:n})}function O(e){delete t[e];for(let t of Object.keys(i))i[t]===e&&delete i[t]}function k(){return Object.keys(t)}function A(e){return e=(e||``).toLowerCase(),t[e]||t[i[e]]}function j(e,{languageName:t}){typeof e==`string`&&(e=[e]),e.forEach(e=>{i[e.toLowerCase()]=t})}function M(e){let t=A(e);return t&&!t.disableAutodetect}function N(e){e[`before:highlightBlock`]&&!e[`before:highlightElement`]&&(e[`before:highlightElement`]=t=>{e[`before:highlightBlock`](Object.assign({block:t.el},t))}),e[`after:highlightBlock`]&&!e[`after:highlightElement`]&&(e[`after:highlightElement`]=t=>{e[`after:highlightBlock`](Object.assign({block:t.el},t))})}function P(e){N(e),a.push(e)}function re(e){let t=a.indexOf(e);t!==-1&&a.splice(t,1)}function F(e,t){let n=e;a.forEach(function(e){e[n]&&e[n](t)})}function ie(e){return ve(`10.7.0`,`highlightBlock will be removed entirely in v12.0`),ve(`10.7.0`,`Please use highlightElement now.`),ee(e)}Object.assign(e,{highlight:p,highlightAuto:S,highlightAll:E,highlightElement:ee,highlightBlock:ie,configure:w,initHighlighting:te,initHighlightingOnLoad:T,registerLanguage:D,unregisterLanguage:O,listLanguages:k,getLanguage:A,registerAliases:j,autoDetection:M,inherit:Ae,addPlugin:P,removePlugin:re}),e.debugMode=function(){o=!1},e.safeMode=function(){o=!0},e.versionString=De,e.regex={concat:_,lookahead:m,either:y,optional:g,anyNumberOfTimes:h};for(let e in I)typeof I[e]==`object`&&n(I[e]);return Object.assign(e,I),e},Pe=Ne({});Pe.newInstance=()=>Ne({}),t.exports=Pe,Pe.HighlightJS=Pe,Pe.default=Pe}))()).default,Zd=`[A-Za-z$_][0-9A-Za-z$_]*`,Qd=`as.in.of.if.for.while.finally.var.new.function.do.return.void.else.break.catch.instanceof.with.throw.case.default.try.switch.continue.typeof.delete.let.yield.const.class.debugger.async.await.static.import.from.export.extends.using`.split(`.`),$d=[`true`,`false`,`null`,`undefined`,`NaN`,`Infinity`],ef=`Object.Function.Boolean.Symbol.Math.Date.Number.BigInt.String.RegExp.Array.Float32Array.Float64Array.Int8Array.Uint8Array.Uint8ClampedArray.Int16Array.Int32Array.Uint16Array.Uint32Array.BigInt64Array.BigUint64Array.Set.Map.WeakSet.WeakMap.ArrayBuffer.SharedArrayBuffer.Atomics.DataView.JSON.Promise.Generator.GeneratorFunction.AsyncFunction.Reflect.Proxy.Intl.WebAssembly`.split(`.`),tf=[`Error`,`EvalError`,`InternalError`,`RangeError`,`ReferenceError`,`SyntaxError`,`TypeError`,`URIError`],nf=[`setInterval`,`setTimeout`,`clearInterval`,`clearTimeout`,`require`,`exports`,`eval`,`isFinite`,`isNaN`,`parseFloat`,`parseInt`,`decodeURI`,`decodeURIComponent`,`encodeURI`,`encodeURIComponent`,`escape`,`unescape`],rf=[`arguments`,`this`,`super`,`console`,`window`,`document`,`localStorage`,`sessionStorage`,`module`,`self`,`global`],af=[].concat(nf,ef,tf);function of(e){let t=e.regex,n=(e,{after:t})=>{let n=`</`+e[0].slice(1);return e.input.indexOf(n,t)!==-1},r=Zd,i={begin:`<>`,end:`</>`},a=/<[A-Za-z0-9\\._:-]+\s*\/>/,o={begin:/<[A-Za-z0-9\\._:-]+/,end:/\/[A-Za-z0-9\\._:-]+>|\/>/,isTrulyOpeningTag:(e,t)=>{let r=e[0].length+e.index,i=e.input[r];if(i===`<`||i===`,`){t.ignoreMatch();return}i===`>`&&(n(e,{after:r})||t.ignoreMatch());let a,o=e.input.substring(r);((a=o.match(/^\s*=/))||(a=o.match(/^\s+extends\s+/))&&a.index===0)&&t.ignoreMatch()}},s={$pattern:Zd,keyword:Qd,literal:$d,built_in:af,"variable.language":rf},c=`[0-9](_?[0-9])*`,l=`\\.(${c})`,u=`0|[1-9](_?[0-9])*|0[0-7]*[89][0-9]*`,d={className:`number`,variants:[{begin:`(\\b(${u})((${l})|\\.)?|(${l}))[eE][+-]?(${c})\\b`},{begin:`\\b(${u})\\b((${l})\\b|\\.)?|(${l})\\b`},{begin:`\\b(0|[1-9](_?[0-9])*)n\\b`},{begin:`\\b0[xX][0-9a-fA-F](_?[0-9a-fA-F])*n?\\b`},{begin:`\\b0[bB][0-1](_?[0-1])*n?\\b`},{begin:`\\b0[oO][0-7](_?[0-7])*n?\\b`},{begin:`\\b0[0-7]+n?\\b`}],relevance:0},f={className:`subst`,begin:`\\$\\{`,end:`\\}`,keywords:s,contains:[]},p={begin:".?html`",end:``,starts:{end:"`",returnEnd:!1,contains:[e.BACKSLASH_ESCAPE,f],subLanguage:`xml`}},m={begin:".?css`",end:``,starts:{end:"`",returnEnd:!1,contains:[e.BACKSLASH_ESCAPE,f],subLanguage:`css`}},h={begin:".?gql`",end:``,starts:{end:"`",returnEnd:!1,contains:[e.BACKSLASH_ESCAPE,f],subLanguage:`graphql`}},g={className:`string`,begin:"`",end:"`",contains:[e.BACKSLASH_ESCAPE,f]},_={className:`comment`,variants:[e.COMMENT(/\/\*\*(?!\/)/,`\\*/`,{relevance:0,contains:[{begin:`(?=@[A-Za-z]+)`,relevance:0,contains:[{className:`doctag`,begin:`@[A-Za-z]+`},{className:`type`,begin:`\\{`,end:`\\}`,excludeEnd:!0,excludeBegin:!0,relevance:0},{className:`variable`,begin:r+`(?=\\s*(-)|$)`,endsParent:!0,relevance:0},{begin:/(?=[^\n])\s/,relevance:0}]}]}),e.C_BLOCK_COMMENT_MODE,e.C_LINE_COMMENT_MODE]},v=[e.APOS_STRING_MODE,e.QUOTE_STRING_MODE,p,m,h,g,{match:/\$\d+/},d];f.contains=v.concat({begin:/\{/,end:/\}/,keywords:s,contains:[`self`].concat(v)});let y=[].concat(_,f.contains),b=y.concat([{begin:/(\s*)\(/,end:/\)/,keywords:s,contains:[`self`].concat(y)}]),x={className:`params`,begin:/(\s*)\(/,end:/\)/,excludeBegin:!0,excludeEnd:!0,keywords:s,contains:b},S={variants:[{match:[/class/,/\s+/,r,/\s+/,/extends/,/\s+/,t.concat(r,`(`,t.concat(/\./,r),`)*`)],scope:{1:`keyword`,3:`title.class`,5:`keyword`,7:`title.class.inherited`}},{match:[/class/,/\s+/,r],scope:{1:`keyword`,3:`title.class`}}]},C={relevance:0,match:t.either(/\bJSON/,/\b[A-Z][a-z]+([A-Z][a-z]*|\d)*/,/\b[A-Z]{2,}([A-Z][a-z]+|\d)+([A-Z][a-z]*)*/,/\b[A-Z]{2,}[a-z]+([A-Z][a-z]+|\d)*([A-Z][a-z]*)*/),className:`title.class`,keywords:{_:[...ef,...tf]}},ee={label:`use_strict`,className:`meta`,relevance:10,begin:/^\s*['"]use (strict|asm)['"]/},w={variants:[{match:[/function/,/\s+/,r,/(?=\s*\()/]},{match:[/function/,/\s*(?=\()/]}],className:{1:`keyword`,3:`title.function`},label:`func.def`,contains:[x],illegal:/%/},te={relevance:0,match:/\b[A-Z][A-Z_0-9]+\b/,className:`variable.constant`};function T(e){return t.concat(`(?!`,e.join(`|`),`)`)}let ne={match:t.concat(/\b/,T([...nf,`super`,`import`,`await`].map(e=>`${e}\\s*\\(`)),r,t.lookahead(/\s*\(/)),className:`title.function`,relevance:0},E={begin:t.concat(/\./,t.lookahead(t.concat(r,/(?![0-9A-Za-z$_(])/))),end:r,excludeBegin:!0,keywords:`prototype`,className:`property`,relevance:0},D={match:[/get|set/,/\s+/,r,/(?=\()/],className:{1:`keyword`,3:`title.function`},contains:[{begin:/\(\)/},x]},O=`(\\([^()]*(\\([^()]*(\\([^()]*\\)[^()]*)*\\)[^()]*)*\\)|`+e.UNDERSCORE_IDENT_RE+`)\\s*=>`,k={match:[/const|var|let/,/\s+/,r,/\s*/,/=\s*/,/(async\s*)?/,t.lookahead(O)],keywords:`async`,className:{1:`keyword`,3:`title.function`},contains:[x]};return{name:`JavaScript`,aliases:[`js`,`jsx`,`mjs`,`cjs`],keywords:s,exports:{PARAMS_CONTAINS:b,CLASS_REFERENCE:C},illegal:/#(?![$_A-Za-z])/,contains:[e.SHEBANG({label:`shebang`,binary:`node`,relevance:5}),ee,e.APOS_STRING_MODE,e.QUOTE_STRING_MODE,p,m,h,g,_,{match:/\$\d+/},d,C,{scope:`attr`,match:r+t.lookahead(`:`),relevance:0},k,{begin:`(`+e.RE_STARTERS_RE+`|\\b(case|return|throw)\\b)\\s*`,keywords:`return throw case`,relevance:0,contains:[_,e.REGEXP_MODE,{className:`function`,begin:O,returnBegin:!0,end:`\\s*=>`,contains:[{className:`params`,variants:[{begin:e.UNDERSCORE_IDENT_RE,relevance:0},{className:null,begin:/\(\s*\)/,skip:!0},{begin:/(\s*)\(/,end:/\)/,excludeBegin:!0,excludeEnd:!0,keywords:s,contains:b}]}]},{begin:/,/,relevance:0},{match:/\s+/,relevance:0},{variants:[{begin:i.begin,end:i.end},{match:a},{begin:o.begin,"on:begin":o.isTrulyOpeningTag,end:o.end}],subLanguage:`xml`,contains:[{begin:o.begin,end:o.end,skip:!0,contains:[`self`]}]}]},w,{beginKeywords:`while if switch catch for`},{begin:`\\b(?!function)`+e.UNDERSCORE_IDENT_RE+`\\([^()]*(\\([^()]*(\\([^()]*\\)[^()]*)*\\)[^()]*)*\\)\\s*\\{`,returnBegin:!0,label:`func.def`,contains:[x,e.inherit(e.TITLE_MODE,{begin:r,className:`title.function`})]},{match:/\.\.\./,relevance:0},E,{match:`\\$`+r,relevance:0},{match:[/\bconstructor(?=\s*\()/],className:{1:`title.function`},contains:[x]},ne,te,S,D,{match:/\$[(.]/}]}}var sf=null,cf=null,lf=null,uf=!1,df=null;Xd.registerLanguage(`javascript`,of);var ff=250;function pf(e,t,n){let r=e.scrollHeight-e.scrollTop-e.clientHeight<60;for(e.appendChild(t);e.childElementCount>ff;)e.firstElementChild?.remove();(n||r)&&(e.scrollTop=e.scrollHeight)}function mf(){return cf||=document.getElementById(`llm-panel-stream`),cf}function hf(e,t){let n=mf();if(!n)return;let r=document.createElement(`div`);r.className=e;let i=document.createElement(`span`);i.className=`time`,i.textContent=new Date().toLocaleTimeString([],{hour12:!1}),r.appendChild(i),r.appendChild(document.createTextNode(t)),pf(n,r,!1)}var gf=new Map;function _f(e,t){let n=e=>typeof t[e]==`string`?t[e]:``;return e===`design_enemy`?`Design `+(n(`name`)||`enemy`):e===`set_theme`?`Theme: `+(n(`title`)||`?`):e}function vf(e){let t=mf();if(!t)return;let n=_f(e.name,e.arguments);if(e.status===`started`){let r=document.createElement(`div`);r.className=`chip-row`;let i=document.createElement(`span`);i.className=`chip chip-running`,i.textContent=n+` …`,r.appendChild(i),pf(t,r,!0),gf.set(e.id,i);return}let r=gf.get(e.id);r&&(gf.delete(e.id),r.classList.remove(`chip-running`),e.status===`completed`?(r.classList.add(`chip-ok`),r.textContent=`✓ `+n):(r.classList.add(`chip-err`),r.textContent=`✗ `+n),t.scrollTop=t.scrollHeight,e.status===`completed`&&yf.has(e.name)&&bf())}var yf=new Set([`design_enemy`]);function bf(){uf&&xf()}function xf(){let e=lf;if(!e)return;let t=e.querySelector(`.file-view`),n=t&&df?t.scrollTop:0;e.textContent=``;let r=fs(),i=document.createElement(`div`);i.className=`file-list`;let a=r.findIndex(e=>e.path===df);a<0&&(a=0),r.forEach((e,t)=>{let n=document.createElement(`div`);n.className=`file-row`+(t===a?` active`:``),n.textContent=e.path;let r=document.createElement(`span`);r.className=`bytes`,r.textContent=e.bytes+`b`,n.appendChild(r),n.addEventListener(`click`,()=>{df=e.path,xf()}),i.appendChild(n)}),e.appendChild(i);let o=document.createElement(`div`);o.className=`file-view`;let s=r[a],c=s?.path===df;if(s){df=s.path;let e=document.createElement(`div`);e.className=`file-head`,e.textContent=s.path;let t=document.createElement(`pre`);t.className=`file-src`;let n=ds(s.path);if(n===null)t.textContent=`(file no longer exists)`;else{let e;try{e=Xd.highlight(n,{language:`javascript`}).value}catch{e=n.replace(/&/g,`&amp;`).replace(/</g,`&lt;`).replace(/>/g,`&gt;`)}t.innerHTML=e}o.appendChild(e),o.appendChild(t)}else o.textContent=`(no files)`;e.appendChild(o),c&&(o.scrollTop=n),i.children[a]?.scrollIntoView({block:`nearest`})}function Sf(e){let t=fs();t.length&&(df=t[g(Math.max(0,t.findIndex(e=>e.path===df))+e,0,t.length-1)].path,xf())}function Cf(e){uf=e===`files`,sf?.classList.toggle(`files-mode`,uf);for(let t of sf?.querySelectorAll(`.ptab`)??[])t.classList.toggle(`active`,t.dataset.tab===e);uf&&xf()}function wf(){sf=document.getElementById(`llm-panel`),cf=document.getElementById(`llm-panel-stream`),lf=document.getElementById(`llm-panel-files`);let e=document.getElementById(`llm-toggle`);if(!sf||!cf||!lf||!e)return;let t=document.getElementById(`llm-auto-toggle`),n=()=>{if(!t)return;let e=Ml();t.textContent=`AUTO: `+(e?`ON`:`OFF`),t.classList.toggle(`off`,!e)};n();let r=document.getElementById(`llm-think-toggle`),i=()=>{r&&(r.textContent=`THINK: `+Os(),r.classList.toggle(`off`,/OFF/.test(Os())))};i(),Ts(i),r?.addEventListener(`click`,Es);let a=document.getElementById(`llm-backend-toggle`),o=()=>{a&&(a.textContent=`MODEL: `+vs().id.toUpperCase())};o(),a?.addEventListener(`click`,()=>{ys(vs().id===`e4b`?`26b`:`e4b`),d.modelChosen&&(B(null,`director model: on-device ${vs().label} (applies on reload)`),d.state===`menu`&&location.reload()),o(),i()}),t?.addEventListener(`click`,()=>{jl(!Ml()),n(),B(null,`auto director `+(Ml()?`enabled`:`disabled`))});let s=document.getElementById(`llm-ask`);s?.addEventListener(`keydown`,e=>{if(e.stopPropagation(),e.key===`Enter`){let e=s.value.trim();if(!e)return;s.value=``,B(null,`player request: ${e}`),fl(e),s.blur()}else e.key===`Escape`&&s.blur()}),e.addEventListener(`click`,()=>{let e=sf.classList.toggle(`open`);document.body.classList.toggle(`panel-open`,e),window.dispatchEvent(new Event(`resize`))});for(let e of sf.querySelectorAll(`.ptab`))e.addEventListener(`click`,()=>Cf(e.dataset.tab===`files`?`files`:`log`));window.addEventListener(`keydown`,e=>{!uf||!sf?.classList.contains(`open`)||e.target instanceof HTMLElement&&e.target.tagName===`INPUT`||(e.key===`ArrowDown`?(e.preventDefault(),e.stopImmediatePropagation(),Sf(1)):e.key===`ArrowUp`&&(e.preventDefault(),e.stopImmediatePropagation(),Sf(-1)))},!0),mt(e=>{e.quiet||(e.msg.startsWith(`thought: `)?hf(`thought`,`💭 `+e.msg.slice(9)):e.ok===!0?hf(`ok`,`✓ `+e.msg):e.ok===!1?hf(`err`,`✗ `+e.msg):hf(`neutral`,`· `+e.msg))}),gt(e=>{hf(`def`,`✎ wrote ${e.name}${e.description?` — "`+e.description+`"`:``}`),bf()}),xt(vf);let c=new Map;vt((e,t,n)=>{let r=mf();if(!r)return;if(e===`begin`){let e=document.createElement(`div`);e.className=`gen`;let t=document.createElement(`div`);t.className=`genhead`,t.textContent=n>0||c.size>0?`— generating [slot ${n+1}] —`:`— generating —`;let i=document.createElement(`div`);i.className=`pthought`;let a=document.createElement(`div`);a.className=`pbody`;let o=document.createTextNode(``);a.appendChild(o),e.appendChild(t),e.appendChild(i),e.appendChild(a),pf(r,e,!0),c.set(n,{text:o,thought:i,buf:``});return}let i=c.get(n);i&&(e===`thought`?(i.buf+=t,i.thought.textContent=`💭 `+i.buf):e===`chunk`?i.text.textContent+=t:e===`end`&&c.delete(n),r.scrollTop=r.scrollHeight)})}wf(),Yd(),new URLSearchParams(window.location.search).has(`llm`)&&Pc(async()=>{let{ensureLlm:e,createLlmConversation:t,messageText:n}=await import(`./llm-C92M2kTp.js`);return{ensureLlm:e,createLlmConversation:t,messageText:n}},[],import.meta.url).then(async({ensureLlm:e,createLlmConversation:t,messageText:n})=>{await e(e=>{let t=e=>Math.round(e/1048576),n=e.total?` / ${t(e.total)} MB`:``;console.log(`[llm] ${e.phase}: ${t(e.loaded)} MB${n}`)});let r=await(await t({})).sendMessage(`Reply with exactly: NEON VOID ONLINE`);console.log(`[llm] smoke test →`,n(r))}).catch(e=>console.error(`[llm] failed:`,e));export{vs as t};