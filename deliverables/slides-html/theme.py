# ruff: noqa: E501
"""CSS and JavaScript for the HTML deck (kept apart so the slide code stays readable)."""

CSS = r"""
:root{
  --bg:#060a11; --panel:#0b121c; --panel2:#0e1724; --line:#1b2a3c; --ink:#d3e0ee; --mut:#9fb3c8;
  --dim:#8da3b9; --teal:#2dd4bf; --violet:#a78bfa; --blue:#60a5fa; --orchid:#f0abfc;
  --amber:#fbbf24; --coral:#fb7185;
  --mono:"JetBrains Mono","SF Mono",Menlo,Consolas,"DejaVu Sans Mono","Liberation Mono",monospace;
}
*{box-sizing:border-box;margin:0;padding:0}
html,body{width:100%;height:100%;background:#000;overflow:hidden;font-family:var(--mono);color:var(--ink)}
#stage{position:absolute;left:50%;top:50%;width:1600px;height:900px;transform-origin:0 0;background:var(--bg);overflow:hidden}
#stage::before{content:"";position:absolute;inset:0;pointer-events:none;z-index:50;
  background:repeating-linear-gradient(to bottom,rgba(255,255,255,.022) 0 1px,transparent 1px 3px);}
#stage::after{content:"";position:absolute;inset:0;pointer-events:none;z-index:49;
  background:radial-gradient(ellipse at 50% 45%,transparent 55%,rgba(0,0,0,.55) 100%);}
.dots{position:absolute;inset:0;background-image:radial-gradient(rgba(96,165,250,.13) 1px,transparent 1.2px);
  background-size:32px 32px;mask-image:radial-gradient(ellipse at 60% 40%,#000 0,transparent 75%)}
.slide{position:absolute;inset:0;z-index:1;padding:0 50px;opacity:0;pointer-events:none;transition:opacity .35s}
.slide.active{opacity:1;pointer-events:auto}
.hdr{position:absolute;left:50px;right:50px;top:30px;height:70px;display:flex;align-items:center;gap:22px;
  border-bottom:1px solid var(--line)}
.hdr .pr{color:var(--teal);font-size:30px;font-weight:700}
.hdr h1{font-size:32px;font-weight:700;letter-spacing:-.5px;flex:1;white-space:nowrap}
.hdr h1::after{content:"_";color:var(--teal);margin-left:6px;animation:blink 1.1s steps(1) infinite}
.owner{font-size:19px;white-space:nowrap}
.body{position:absolute;left:50px;right:50px;top:118px;bottom:64px}
.ftr{position:absolute;left:50px;right:50px;bottom:22px;display:flex;gap:18px;color:var(--mut);font-size:14px}
.ftr .src{flex:1;overflow:hidden;white-space:nowrap;text-overflow:ellipsis;color:var(--mut)}
.teal{color:var(--teal)}.violet{color:var(--violet)}.blue{color:var(--blue)}.orchid{color:var(--orchid)}
.amber{color:var(--amber)}.coral{color:var(--coral)}.mut{color:var(--mut)}.ink{color:var(--ink)}.dim{color:var(--dim)}.shade{color:#3a4c60}
.b{font-weight:700}
.bg-teal{background:rgba(45,212,191,.09)}.bg-violet{background:rgba(167,139,250,.09)}
.bg-blue{background:rgba(96,165,250,.09)}.bg-orchid{background:rgba(240,171,252,.09)}
.bg-amber{background:rgba(251,191,36,.08)}.bg-coral{background:rgba(251,113,133,.09)}
.owner.violet{x:rgba(167,139,250,.1)}.owner.teal{x:rgba(45,212,191,.1)}
.owner.blue{x:rgba(96,165,250,.1)}.owner.orchid{x:rgba(240,171,252,.1)}
pre{font-family:var(--mono);line-height:1.16;white-space:pre}
pre.g{font-size:16px}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:6px;overflow:hidden;display:flex;flex-direction:column}
.panel .bar{display:flex;align-items:center;gap:7px;padding:8px 12px;background:var(--panel2);
  border-bottom:1px solid var(--line);font-size:15px;color:var(--mut)}
.panel .bar i{width:10px;height:10px;border-radius:50%;background:var(--dim);display:inline-block}
.panel .bar i:nth-child(1){background:#fb7185}.panel .bar i:nth-child(2){background:#fbbf24}.panel .bar i:nth-child(3){background:#2dd4bf}
.panel .bar span{margin-left:8px}
.panel .pb{padding:20px 26px;font-size:24px;line-height:1.5;flex:1}
.panel.c-teal{border-color:rgba(45,212,191,.4)}.panel.c-violet{border-color:rgba(167,139,250,.4)}
.panel.c-blue{border-color:rgba(96,165,250,.4)}.panel.c-orchid{border-color:rgba(240,171,252,.4)}
.panel.c-amber{border-color:rgba(251,191,36,.45)}.panel.c-coral{border-color:rgba(251,113,133,.45)}
.grid{display:grid;gap:20px;height:100%}
.stat{padding:16px 22px;border:1px solid var(--line);background:var(--panel);border-radius:6px}
.stat .n{font-size:64px;font-weight:700;line-height:1.05;letter-spacing:-1.5px}
.stat .t{font-size:22px;color:var(--ink);line-height:1.45;margin-top:6px}
ul.l{list-style:none}
ul.l li{padding-left:26px;position:relative;margin:0 0 10px}
ul.l li::before{content:"▸";position:absolute;left:0;color:var(--teal)}
ul.x li::before{content:"✗";color:var(--coral)}
ul.ok li::before{content:"✓";color:var(--teal)}
ul.no li::before{content:"○";color:var(--amber)}
.note{color:var(--mut);font-size:19px;line-height:1.45}
.pend{border:1px dashed var(--amber);color:var(--amber);padding:8px 14px;font-size:17px;border-radius:3px;display:inline-block}
@keyframes blink{50%{opacity:0}}
@keyframes bob{0%,100%{transform:translateY(0)}50%{transform:translateY(-10px)}}
@keyframes pulse{0%,100%{opacity:.55}50%{opacity:1}}
@keyframes glance{0%,40%{transform:translateX(0)}46%,60%{transform:translateX(-7px)}66%,86%{transform:translateX(7px)}92%,100%{transform:translateX(0)}}
@keyframes lid{0%,92%,100%{opacity:1}95%{opacity:0}}
@keyframes rise{from{opacity:0;transform:translateY(14px)}to{opacity:1;transform:none}}
@keyframes glow{0%,100%{text-shadow:0 0 3px currentColor}50%{text-shadow:0 0 9px currentColor}}
.slide.active .rv{animation:rise .55s both;animation-delay:calc(var(--i,0)*70ms + 120ms)}
.tunny{animation:bob 5s ease-in-out infinite;display:inline-block}
.tunny .hood{color:#7d8fb8}
.tunny .eye{color:var(--coral);font-weight:700;text-shadow:0 0 12px rgba(251,113,133,.7)}.tunny .void{color:#0f1a2a}
.tunny .pupil{color:#080c14;background:var(--coral);display:inline-block;animation:glance 7s ease-in-out infinite,lid 7s infinite}
.tunny .tip{animation:pulse 2.2s ease-in-out infinite;font-weight:700}
.tunny .tip.violet{animation-delay:.4s}.tunny .tip.blue{animation-delay:.8s}
.tunny .tip.orchid{animation-delay:1.2s}.tunny .tip.amber{animation-delay:1.6s}
.logo .teal,.logo .blue,.logo .violet{animation:glow 4s ease-in-out infinite}.logo{line-height:1.0!important}
.cursor{display:inline-block;width:.6em;height:1.05em;background:var(--teal);vertical-align:-3px;animation:blink 1s steps(1) infinite}
#prog{position:absolute;left:0;top:0;height:3px;background:linear-gradient(90deg,var(--teal),var(--violet));z-index:60;transition:width .3s}
#ov,#nt{position:absolute;z-index:70;background:rgba(6,10,17,.96);display:none}
#ov{inset:0;padding:60px 120px;font-size:22px;line-height:1.7;columns:2;column-gap:80px}
#ov div{cursor:pointer;color:var(--mut)}#ov div:hover,#ov div.cur{color:var(--teal)}
#ov .k{color:var(--dim);display:inline-block;width:56px}
#nt{position:fixed;left:2%;right:2%;bottom:1.5vh;max-height:30vh;overflow:auto;border:1px solid var(--amber);padding:12px 18px;font-size:clamp(13px,1.7vh,19px);line-height:1.5;color:var(--ink)}
#help{position:absolute;right:20px;top:8px;z-index:60;font-size:12px;color:var(--dim)}
"""

JS = r"""
(function(){
  var slides=[].slice.call(document.querySelectorAll('.slide')), cur=0;
  var st=document.getElementById('stage'), ov=document.getElementById('ov'), nt=document.getElementById('nt');
  var pr=document.getElementById('prog');
  function fit(){var on=nt.style.display==='block',h=on?innerHeight*0.66:innerHeight;
    var s=Math.min(innerWidth/1600,h/900);
    st.style.top=on?(h/2)+'px':'50%';
    st.style.transform='scale('+s+') translate(-50%,-50%)';}
  addEventListener('resize',fit);fit();
  slides.forEach(function(s,k){var i=0;[].forEach.call(s.querySelectorAll('.rv'),function(e){e.style.setProperty('--i',i++);});
    var b=document.createElement('div');b.innerHTML=('0'+(k+1)).slice(-2)+'';});
  ov.innerHTML=slides.map(function(s,k){return '<div data-k="'+k+'"><span class="k">'+('0'+(k+1)).slice(-2)+'</span>'+s.dataset.title+'</div>';}).join('');
  ov.onclick=function(e){var d=e.target.closest('[data-k]');if(d){go(+d.dataset.k);ov.style.display='none';}};
  function go(n){n=Math.max(0,Math.min(slides.length-1,n));slides[cur].classList.remove('active');
    cur=n;slides[cur].classList.add('active');pr.style.width=(100*(cur+1)/slides.length)+'%';
    nt.innerHTML=slides[cur].dataset.notes||'';history.replaceState(null,'','#'+(cur+1));
    [].forEach.call(ov.children,function(c,k){c.classList.toggle('cur',k===cur);});}
  function full(){if(!document.fullscreenElement)document.documentElement.requestFullscreen&&document.documentElement.requestFullscreen();
    else document.exitFullscreen();}
  addEventListener('keydown',function(e){
    if(e.metaKey||e.ctrlKey||e.altKey)return;var k=e.key;
    if(ov.style.display==='block'&&k==='Escape'){ov.style.display='none';return;}
    if(['ArrowRight','ArrowDown','PageDown',' ','Enter'].indexOf(k)>=0){go(cur+1);e.preventDefault();}
    else if(['ArrowLeft','ArrowUp','PageUp','Backspace'].indexOf(k)>=0){go(cur-1);e.preventDefault();}
    else if(k==='Home')go(0);else if(k==='End')go(slides.length-1);
    else if(k==='f'||k==='F')full();
    else if(k==='g'||k==='G'||k==='Escape')ov.style.display=ov.style.display==='block'?'none':'block';
    else if(k==='n'||k==='N')nt.style.display=nt.style.display==='block'?'none':'block';fit();
  });
  var tx=null;addEventListener('touchstart',function(e){tx=e.touches[0].clientX;});
  addEventListener('touchend',function(e){if(tx===null)return;var d=e.changedTouches[0].clientX-tx;
    if(Math.abs(d)>40)go(cur+(d<0?1:-1));tx=null;});
  addEventListener('click',function(e){if(ov.style.display==='block'||e.target.closest('a'))return;
    go(cur+(e.clientX>innerWidth/2?1:-1));});
  var h=parseInt(location.hash.slice(1),10);go(h>0?h-1:0);
})();
"""
