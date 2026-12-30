(function(){
"use strict";
var reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
var CYAN="#22dcff", PINK="#ff3fd2", GOLD="#ffe04a", INK="#f2f2ec";

/* ============ marquee ============ */
var words=["Linear Regression","Gradient Descent","Decision Trees","K-Means","Neural Networks","SVM","Random Forest","PCA","Logistic Regression","Naïve Bayes","Boosting","Cross-Validation"];
var track=document.getElementById("marquee"), html="";
for(var r=0;r<2;r++) words.forEach(function(w){ html+="<span>"+w+"</span>"; });
track.innerHTML=html;

/* ============ modules ============ */
var modules=[
 ["Foundations","Vectors, probability and the loss surface — the ground every model stands on, drawn before it's derived.",["Vectors & matrices","Probability","Loss functions","Gradient descent"]],
 ["Data Preparation","Scaling, encoding and splitting, visualised on the data itself so leakage and skew stop being abstract warnings.",["Scaling","Encoding","Train / test splits","Missing values"]],
 ["Regression","Fit a line, then a curve, then watch regularisation pull coefficients back toward zero in real time.",["Linear regression","Polynomial fits","Ridge & Lasso","Residuals"]],
 ["Classification","Decision boundaries you can bend — logistic regression, SVM margins and neighbours voting on a point.",["Logistic regression","SVM","KNN","Decision trees"]],
 ["Ensembles & Tuning","Forests voting, boosters correcting each other's mistakes, and the search for hyperparameters made visible.",["Random forest","Gradient boosting","Grid search","Bagging"]],
 ["Unsupervised","Clusters forming, dimensions collapsing — structure discovered with no labels to lean on.",["K-Means","Hierarchical clustering","PCA","t-SNE"]],
 ["Evaluation","Confusion matrices, ROC curves and bias–variance, animated so the trade-offs are impossible to miss.",["Confusion matrix","ROC & AUC","Bias–variance","Cross-validation"]],
 ["Advanced","Neural networks, kernels and the ideas that carry you from classical ML toward deep learning.",["Neural networks","Kernels","Regularisation","Optimisers"]]
];
var list=document.getElementById("mod-list");
modules.forEach(function(m,i){
  var d=document.createElement("div"); d.className="mod reveal";
  var num=("0"+(i+1)).slice(-2);
  d.innerHTML=
    '<button class="mod-btn" type="button" aria-expanded="false">'+
      '<span class="mod-num">/'+num+'</span>'+
      '<span class="mod-name">'+m[0]+'</span>'+
      '<span class="mod-arrow" aria-hidden="true">+</span>'+
    '</button>'+
    '<div class="mod-body"><div><p>'+m[1]+'</p>'+
    '<div class="topics">'+m[2].map(function(t){return '<span class="chip">'+t+'</span>';}).join("")+'</div>'+
    '</div></div>';
  var btn=d.querySelector(".mod-btn");
  btn.addEventListener("click",function(){
    var open=d.classList.contains("open");
    list.querySelectorAll(".mod.open").forEach(function(o){
      o.classList.remove("open"); o.querySelector(".mod-btn").setAttribute("aria-expanded","false");
    });
    if(!open){ d.classList.add("open"); btn.setAttribute("aria-expanded","true"); }
  });
  list.appendChild(d);
});
if(list.firstChild){ list.firstChild.classList.add("open"); list.firstChild.querySelector(".mod-btn").setAttribute("aria-expanded","true"); }

/* ============ reveal + counters ============ */
function countUp(el){
  var target=+el.getAttribute("data-count"), t0=null;
  if(reduced){ el.textContent=target; return; }
  function frame(t){
    if(!t0)t0=t; var p=Math.min(1,(t-t0)/1400), e=1-Math.pow(1-p,3);
    el.textContent=Math.round(target*e);
    if(p<1) requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
}
var io=new IntersectionObserver(function(entries){
  entries.forEach(function(en){
    if(!en.isIntersecting) return;
    en.target.classList.add("in");
    en.target.querySelectorAll("[data-count]").forEach(countUp);
    if(en.target.hasAttribute("data-count")) countUp(en.target);
    io.unobserve(en.target);
  });
},{threshold:.18});
document.querySelectorAll(".reveal").forEach(function(el){ io.observe(el); });
document.querySelectorAll(".hero-stats [data-count]").forEach(function(el){
  setTimeout(function(){ countUp(el); }, 500);
});

/* ============ hero canvas ============ */
var canvas=document.getElementById("stage"), ctx=canvas.getContext("2d");
var W=0,H=0,DPR=1, mode="net", mouse={x:.5,y:.45}, t0=performance.now();

/* deterministic pseudo-random */
function rng(seed){ return function(){ seed=(seed*1664525+1013904223)>>>0; return seed/4294967296; }; }

/* decision-boundary points */
var rand=rng(42), pts=[];
for(var i=0;i<130;i++){
  var x=rand(), y=rand();
  var boundary=.5+.16*Math.sin(x*5.2);
  pts.push({x:x,y:y,cls:(y<boundary)?0:1,r:2.2+rand()*2.6,ph:rand()*6.28});
}
/* neural net layers */
var layers=[4,6,6,3], nodes=[];
layers.forEach(function(n,li){
  for(var j=0;j<n;j++) nodes.push({l:li,i:j,n:n,ph:rand()*6.28});
});
function nodePos(nd,W,H){
  var mobile=W<820;
  var x=mobile? W*(.14+nd.l*.24) : W*(.60+nd.l*.115);
  var spread=mobile? 170 : H*.52;
  var cy=mobile? 245 : H*.40;
  var y=cy + (nd.n===1?0:(nd.i/(nd.n-1)-.5)*spread);
  return {x:x,y:y};
}

function resize(){
  var r=canvas.parentElement.getBoundingClientRect();
  DPR=Math.min(2,window.devicePixelRatio||1);
  W=r.width; H=r.height;
  canvas.width=W*DPR; canvas.height=H*DPR;
  ctx.setTransform(DPR,0,0,DPR,0,0);
}
window.addEventListener("resize",resize); resize();

var hero=document.querySelector(".hero");
hero.addEventListener("pointermove",function(e){
  var r=hero.getBoundingClientRect();
  mouse.x=(e.clientX-r.left)/r.width; mouse.y=(e.clientY-r.top)/r.height;
});

var headline=document.getElementById("headline");
function parallax(){
  if(reduced) return;
  var dx=(mouse.x-.5)*14, dy=(mouse.y-.5)*9;
  headline.style.transform="translate("+dx+"px,"+dy+"px)";
}

function drawNet(t){
  var pos=nodes.map(function(nd){ return nodePos(nd,W,H); });
  /* edges */
  nodes.forEach(function(a,ai){
    nodes.forEach(function(b,bi){
      if(b.l!==a.l+1) return;
      var pa=pos[ai], pb=pos[bi];
      var pulse=.5+.5*Math.sin(t*.0011+a.ph+b.ph);
      ctx.strokeStyle="rgba(34,220,255,"+(0.05+pulse*0.13)+")";
      ctx.lineWidth=1;
      ctx.beginPath(); ctx.moveTo(pa.x,pa.y); ctx.lineTo(pb.x,pb.y); ctx.stroke();
      /* travelling signal */
      var p=((t*.00022)+(a.ph+b.ph)/6.28)%1;
      var sx=pa.x+(pb.x-pa.x)*p, sy=pa.y+(pb.y-pa.y)*p;
      ctx.fillStyle=(a.l%2? "rgba(255,63,210,.75)":"rgba(34,220,255,.8)");
      ctx.beginPath(); ctx.arc(sx,sy,1.7,0,6.29); ctx.fill();
    });
  });
  /* nodes */
  nodes.forEach(function(nd,i){
    var p=pos[i];
    var glow=.5+.5*Math.sin(t*.0016+nd.ph);
    var col=nd.l===layers.length-1?GOLD:(nd.l%2?PINK:CYAN);
    var rad=nd.l===0||nd.l===layers.length-1?6.5:5.5;
    ctx.save();
    ctx.shadowColor=col; ctx.shadowBlur=14+glow*16;
    ctx.fillStyle="#0a0a12";
    ctx.strokeStyle=col; ctx.lineWidth=1.6;
    ctx.beginPath(); ctx.arc(p.x,p.y,rad,0,6.29); ctx.fill(); ctx.stroke();
    ctx.fillStyle=col;
    ctx.beginPath(); ctx.arc(p.x,p.y,1.9,0,6.29); ctx.fill();
    ctx.restore();
  });
}

function drawBoundary(t){
  var sway=Math.sin(t*.00045)*.05+(mouse.x-.5)*.1;
  function by(x){ return .46+.15*Math.sin(x*5.2+Math.sin(t*.0003)*1.2)+sway*(x-.5); }
  /* shaded regions */
  ctx.beginPath(); ctx.moveTo(0,0);
  for(var x=0;x<=1.001;x+=.02) ctx.lineTo(x*W,by(x)*H);
  ctx.lineTo(W,0); ctx.closePath();
  ctx.fillStyle="rgba(34,220,255,.045)"; ctx.fill();
  ctx.beginPath(); ctx.moveTo(0,H);
  for(var x2=0;x2<=1.001;x2+=.02) ctx.lineTo(x2*W,by(x2)*H);
  ctx.lineTo(W,H); ctx.closePath();
  ctx.fillStyle="rgba(255,63,210,.045)"; ctx.fill();
  /* points */
  pts.forEach(function(p){
    var px=p.x*W, py=(p.y*.78+.04)*H+Math.sin(t*.001+p.ph)*3;
    var col=p.cls?PINK:CYAN;
    ctx.save(); ctx.shadowColor=col; ctx.shadowBlur=9;
    ctx.fillStyle=col; ctx.globalAlpha=.85;
    if(p.cls){ ctx.beginPath(); ctx.arc(px,py,p.r,0,6.29); ctx.fill(); }
    else{ ctx.fillRect(px-p.r,py-p.r,p.r*2,p.r*2); }
    ctx.restore();
  });
  /* boundary curve */
  ctx.save();
  ctx.shadowColor=GOLD; ctx.shadowBlur=16;
  ctx.strokeStyle=GOLD; ctx.lineWidth=2.4; ctx.beginPath();
  for(var x3=0;x3<=1.001;x3+=.01){
    var px3=x3*W, py3=by(x3)*H;
    x3===0?ctx.moveTo(px3,py3):ctx.lineTo(px3,py3);
  }
  ctx.stroke(); ctx.restore();
}

function drawDescent(t){
  var phone=W<820, cx=phone?W*.5:W*.68, cy=phone?245:H*.40, maxR=phone?Math.min(W*.3,110):Math.min(W,H)*.34;
  /* contour rings */
  for(var k=6;k>=1;k--){
    var rr=maxR*k/6, wob=1+.05*Math.sin(t*.0008+k);
    ctx.strokeStyle=k%2?"rgba(34,220,255,.20)":"rgba(255,63,210,.20)";
    ctx.lineWidth=1.2;
    ctx.beginPath();
    ctx.ellipse(cx,cy,rr*1.35*wob,rr*.78, -.35,0,6.29);
    ctx.stroke();
  }
  /* minimum */
  ctx.save(); ctx.shadowColor=GOLD; ctx.shadowBlur=22;
  ctx.fillStyle=GOLD; ctx.beginPath(); ctx.arc(cx,cy,4.5,0,6.29); ctx.fill(); ctx.restore();
  /* ball spiralling in, looping */
  var cycle=((t*.00009)%1), ang=cycle*6.28*2.6+2.2, rad=maxR*(1-cycle*.94);
  var bx=cx+Math.cos(ang)*rad*1.35, byy=cy+Math.sin(ang)*rad*.78;
  /* trail */
  ctx.strokeStyle="rgba(255,224,74,.5)"; ctx.lineWidth=1.6; ctx.beginPath();
  for(var s=0;s<=40;s++){
    var c2=Math.max(0,cycle-s*.004), a2=c2*6.28*2.6+2.2, r2=maxR*(1-c2*.94);
    var tx=cx+Math.cos(a2)*r2*1.35, ty=cy+Math.sin(a2)*r2*.78;
    s===0?ctx.moveTo(tx,ty):ctx.lineTo(tx,ty);
  }
  ctx.stroke();
  ctx.save(); ctx.shadowColor=GOLD; ctx.shadowBlur=26;
  ctx.fillStyle=GOLD; ctx.beginPath(); ctx.arc(bx,byy,8,0,6.29); ctx.fill();
  ctx.fillStyle="#050508"; ctx.beginPath(); ctx.arc(bx,byy,3,0,6.29); ctx.fill();
  ctx.restore();
}

var fade=1;
function loop(now){
  var t=now-t0;
  ctx.clearRect(0,0,W,H);
  ctx.globalAlpha=fade;
  if(mode==="net") drawNet(t);
  else if(mode==="boundary") drawBoundary(t);
  else drawDescent(t);
  ctx.globalAlpha=1;
  if(fade<1) fade=Math.min(1,fade+.03);
  parallax();
  if(!reduced) requestAnimationFrame(loop);
}
requestAnimationFrame(loop);
if(reduced){ /* one static frame */ setTimeout(function(){ loop(performance.now()+4000); },60); }

document.querySelectorAll(".modes button").forEach(function(btn){
  btn.addEventListener("click",function(){
    document.querySelectorAll(".modes button").forEach(function(b){ b.setAttribute("aria-pressed","false"); });
    btn.setAttribute("aria-pressed","true");
    mode=btn.getAttribute("data-mode"); fade=0;
    if(reduced) loop(performance.now()+4000);
  });
});

/* ============ gradient-descent playground ============ */
var svg=document.getElementById("plot");
var lrEl=document.getElementById("lr"), sxEl=document.getElementById("startx");
var lrOut=document.getElementById("lr-out"), sxOut=document.getElementById("sx-out");
var rStep=document.getElementById("r-step"), rTheta=document.getElementById("r-theta"),
    rLoss=document.getElementById("r-loss"), rStatus=document.getElementById("r-status");
var VW=640, VH=380, PAD=44;
function X(th){ return PAD+(th+3.4)/6.8*(VW-PAD*2); }
function Y(loss){ return VH-38-(loss/11)*(VH-90); }
function f(th){ return th*th; }           /* loss */
function grad(th){ return 2*th; }          /* derivative */

var theta=parseFloat(sxEl.value), step=0, trail=[], timer=null;

function fmt(n){ return (n<0?"−":"")+Math.abs(n).toFixed(2); }

function render(){
  var s="";
  /* grid */
  for(var g=0;g<=4;g++){
    var gy=Y(g*2.5);
    s+='<line x1="'+PAD+'" y1="'+gy+'" x2="'+(VW-PAD)+'" y2="'+gy+'" stroke="rgba(242,242,236,.07)"/>';
  }
  s+='<line x1="'+X(0)+'" y1="26" x2="'+X(0)+'" y2="'+(VH-38)+'" stroke="rgba(242,242,236,.12)" stroke-dasharray="3 5"/>';
  /* curve */
  var d="";
  for(var th=-3.3;th<=3.301;th+=0.08){
    d+=(th===-3.3?"M":"L")+X(th).toFixed(1)+" "+Y(f(th)).toFixed(1)+" ";
  }
  s+='<path d="'+d+'" fill="none" stroke="'+CYAN+'" stroke-width="2.6" stroke-linecap="round"/>';
  s+='<path d="'+d+'L'+X(3.3)+' '+(VH-38)+' L'+X(-3.3)+' '+(VH-38)+' Z" fill="rgba(34,220,255,.05)"/>';
  /* minimum marker */
  s+='<circle cx="'+X(0)+'" cy="'+Y(0)+'" r="4" fill="'+GOLD+'"/>';
  s+='<text x="'+X(0)+'" y="'+(VH-14)+'" fill="rgba(242,242,236,.45)" font-family="IBM Plex Mono" font-size="11" text-anchor="middle">MINIMUM θ = 0</text>';
  /* trail */
  if(trail.length>1){
    var td=trail.map(function(p,i){ return (i?"L":"M")+X(p).toFixed(1)+" "+Y(f(p)).toFixed(1); }).join(" ");
    s+='<path d="'+td+'" fill="none" stroke="rgba(255,63,210,.55)" stroke-width="1.6" stroke-dasharray="4 4"/>';
  }
  trail.forEach(function(p){
    if(Math.abs(p)<=3.4) s+='<circle cx="'+X(p)+'" cy="'+Y(f(p))+'" r="3.4" fill="'+PINK+'" opacity=".8"/>';
  });
  /* ball */
  if(Math.abs(theta)<=3.6){
    s+='<circle cx="'+X(theta)+'" cy="'+Y(f(theta))+'" r="17" fill="rgba(255,224,74,.16)"/>';
    s+='<circle cx="'+X(theta)+'" cy="'+Y(f(theta))+'" r="9" fill="'+GOLD+'"/>';
    s+='<circle cx="'+X(theta)+'" cy="'+Y(f(theta))+'" r="3.4" fill="#07070d"/>';
  }
  svg.innerHTML=s;
  rStep.textContent=step;
  rTheta.textContent=fmt(theta);
  rLoss.textContent=f(theta).toFixed(2);
}
function setStatus(txt,col){ rStatus.textContent=txt; rStatus.style.color=col||""; }
function reset(){
  stop(); theta=parseFloat(sxEl.value); step=0; trail=[theta];
  setStatus("Ready"); render();
}
function stop(){
  if(timer){ clearInterval(timer); timer=null; }
  document.getElementById("play").innerHTML="▶&nbsp; Run descent";
}
function tick(){
  var lr=parseFloat(lrEl.value);
  theta=theta-lr*grad(theta);
  step++; trail.push(theta);
  if(Math.abs(theta)>3.6||!isFinite(theta)){
    theta=Math.max(-3.6,Math.min(3.6,theta));
    setStatus("Diverged ✕",PINK); render(); stop(); return;
  }
  if(Math.abs(theta)<0.02){ setStatus("Converged ✓",CYAN); render(); stop(); return; }
  if(step>=60){ setStatus("60 steps — still going",GOLD); render(); stop(); return; }
  setStatus(lr>0.85?"Overshooting…":"Descending…");
  render();
}
document.getElementById("play").addEventListener("click",function(){
  if(timer){ stop(); setStatus("Paused"); return; }
  if(step>0&&(Math.abs(theta)<0.02||Math.abs(theta)>=3.6||step>=60)) reset();
  this.innerHTML="❚❚&nbsp; Pause";
  timer=setInterval(tick, reduced?60:340);
});
document.getElementById("reset").addEventListener("click",reset);
lrEl.addEventListener("input",function(){ lrOut.textContent=parseFloat(lrEl.value).toFixed(2); });
sxEl.addEventListener("input",function(){
  sxOut.textContent=fmt(parseFloat(sxEl.value)).replace(".0",".0");
  reset();
});
lrOut.textContent=parseFloat(lrEl.value).toFixed(2);
sxOut.textContent=fmt(parseFloat(sxEl.value));
reset();

/* ============ expansion: live gallery, tour, compare, big type, knn ============ */
var progress=document.getElementById("progress");
var bigP=document.getElementById("bigtype-p");
/* wrap big-type words */
(function(){
  function wrap(node){
    Array.prototype.slice.call(node.childNodes).forEach(function(ch){
      if(ch.nodeType===3){
        var frag=document.createDocumentFragment();
        ch.textContent.split(/(\s+)/).forEach(function(part){
          if(!part) return;
          if(/^\s+$/.test(part)){ frag.appendChild(document.createTextNode(" ")); }
          else{ var s=document.createElement("span"); s.className="w"; s.textContent=part; frag.appendChild(s); }
        });
        node.replaceChild(frag,ch);
      } else if(ch.nodeType===1){ ch.classList.add("w"); }
    });
  }
  wrap(bigP);
})();
var bigWords=bigP.querySelectorAll(".w");
function onScroll(){
  var max=document.documentElement.scrollHeight-innerHeight;
  progress.style.width=(max>0?(scrollY/max*100):0)+"%";
  var r=bigP.getBoundingClientRect();
  var p=(innerHeight*.88-r.top)/(innerHeight*.62);
  p=Math.max(0,Math.min(1,p));
  var lit=Math.round(p*bigWords.length);
  bigWords.forEach(function(w,i){ w.classList.toggle("on",i<lit); });
}
addEventListener("scroll",function(){ requestAnimationFrame(onScroll); },{passive:true});
onScroll();

/* ---- shared canvas registry: only animate what's on screen ---- */
var liveCanvases=[];
function registerCanvas(cv,draw){
  var entry={cv:cv,draw:draw,visible:false,w:0,h:0};
  function size(){
    var r=cv.getBoundingClientRect();
    if(r.width<2) return;
    var d=Math.min(2,devicePixelRatio||1);
    if(Math.abs(r.width-entry.w)>.5||Math.abs(r.height-entry.h)>.5||entry.d!==d){
      cv.width=r.width*d; cv.height=r.height*d; entry.dirty=true;
    }
    entry.w=r.width; entry.h=r.height; entry.d=d;
  }
  entry.size=size; size();
  if(entry.w) paint(entry,2600); /* first frame up front, never blank */
  new IntersectionObserver(function(es){
    entry.visible=es[0].isIntersecting;
    if(entry.visible){ size(); entry.dirty=true; if(reduced) paint(entry,2600); }
  },{threshold:.08}).observe(cv);
  liveCanvases.push(entry);
  return entry;
}
function paint(e,t){
  if(!e.w) e.size();
  if(!e.w) return;
  var c=e.cv.getContext("2d");
  c.setTransform(e.d,0,0,e.d,0,0);
  c.clearRect(0,0,e.w,e.h);
  e.draw(c,e.w,e.h,t);
}
addEventListener("resize",function(){ liveCanvases.forEach(function(e){ e.size(); e.dirty=true; }); });
if(!reduced){
  (function frame(now){
    liveCanvases.forEach(function(e){ if(e.visible&&!(e.isStatic&&!e.dirty)){ paint(e,now); e.dirty=false; } });
    requestAnimationFrame(frame);
  })(performance.now());
}

/* ---- gallery painters ---- */
var gr=rng(7);
function cloud(cx,cy,spread,n){ var a=[]; for(var i=0;i<n;i++) a.push({x:cx+(gr()+gr()-1)*spread,y:cy+(gr()+gr()-1)*spread}); return a; }
var kmPts=[].concat(cloud(.26,.32,.17,22),cloud(.72,.28,.16,22),cloud(.5,.74,.18,22));
var treePts=[]; for(var ti=0;ti<90;ti++){ var tx=gr(),ty=gr(); treePts.push({x:tx,y:ty,c:(tx<.55?(ty<.5?0:1):(ty<.68?1:0))}); }
var svmA=cloud(.3,.68,.2,26), svmB=cloud(.7,.3,.2,26);
var pcaPts=[]; for(var pi=0;pi<80;pi++){ var u=(gr()+gr()-1),v=(gr()+gr()-1)*.32;
  pcaPts.push({x:.5+u*.34*Math.cos(-.6)-v*.34*Math.sin(-.6),y:.5+u*.34*Math.sin(-.6)+v*.34*Math.cos(-.6),u:u}); }
var confVals=[[.86,.09,.05],[.07,.81,.12],[.04,.1,.86]];
var rocPts=[]; for(var ri=0;ri<=40;ri++){ var fx=ri/40; rocPts.push({x:fx,y:Math.min(1,Math.pow(fx,.32)*1.02)}); }

var painters={
  kmeans:function(c,W,H,t){
    var cols=[CYAN,PINK,GOLD];
    var cents=[0,1,2].map(function(k){
      var base=[[.26,.32],[.72,.28],[.5,.74]][k];
      return {x:(base[0]+Math.sin(t*.0006+k*2.1)*.07)*W,y:(base[1]+Math.cos(t*.0005+k*1.7)*.08)*H};
    });
    kmPts.forEach(function(p){
      var px=p.x*W,py=p.y*H,best=0,bd=1e12;
      cents.forEach(function(cn,k){ var d=(px-cn.x)*(px-cn.x)+(py-cn.y)*(py-cn.y); if(d<bd){bd=d;best=k;} });
      c.strokeStyle=cols[best]+"33"; c.lineWidth=1;
      c.beginPath(); c.moveTo(px,py); c.lineTo(cents[best].x,cents[best].y); c.stroke();
      c.fillStyle=cols[best]; c.beginPath(); c.arc(px,py,3.4,0,6.29); c.fill();
    });
    cents.forEach(function(cn,k){
      c.save(); c.shadowColor=cols[k]; c.shadowBlur=18;
      c.strokeStyle=cols[k]; c.lineWidth=2.4;
      c.beginPath(); c.arc(cn.x,cn.y,10,0,6.29); c.stroke();
      c.fillStyle=cols[k]; c.beginPath(); c.arc(cn.x,cn.y,3.4,0,6.29); c.fill(); c.restore();
    });
  },
  tree:function(c,W,H,t){
    var depth=1+Math.floor((t*.00045)%4); /* 1..4 splits reveal in a loop */
    var regions=[{x:0,y:0,w:1,h:1}];
    var splits=[{axis:"x",at:.55},{axis:"y",at:.5},{axis:"y",at:.68},{axis:"x",at:.28}];
    for(var s=0;s<depth;s++){
      var next=[];
      regions.forEach(function(rg,idx){
        if(idx===s%regions.length||regions.length<3){
          var sp=splits[s%splits.length];
          if(sp.axis==="x"&&rg.w>.18){ next.push({x:rg.x,y:rg.y,w:sp.at-rg.x>0?Math.min(rg.w,sp.at-rg.x):rg.w/2,h:rg.h});
            next.push({x:rg.x+next[next.length-1].w,y:rg.y,w:rg.w-next[next.length-1].w,h:rg.h}); }
          else if(rg.h>.18){ var hh=rg.h/2; next.push({x:rg.x,y:rg.y,w:rg.w,h:hh}); next.push({x:rg.x,y:rg.y+hh,w:rg.w,h:rg.h-hh}); }
          else next.push(rg);
        } else next.push(rg);
      });
      regions=next;
    }
    regions.forEach(function(rg,i){
      c.fillStyle=i%2?"rgba(255,63,210,.07)":"rgba(34,220,255,.07)";
      c.fillRect(rg.x*W,rg.y*H,rg.w*W,rg.h*H);
      c.strokeStyle="rgba(242,242,236,.35)"; c.lineWidth=1.4;
      c.strokeRect(rg.x*W,rg.y*H,rg.w*W,rg.h*H);
    });
    treePts.forEach(function(p){
      c.fillStyle=p.c?PINK:CYAN;
      if(p.c){ c.beginPath(); c.arc(p.x*W,p.y*H,3.2,0,6.29); c.fill(); }
      else c.fillRect(p.x*W-3,p.y*H-3,6,6);
    });
  },
  svm:function(c,W,H,t){
    var shift=Math.sin(t*.0007)*.05;
    function line(off,col,dash){
      c.save(); c.strokeStyle=col; c.lineWidth=off===0?2.6:1.4; c.setLineDash(dash||[]);
      if(off===0){ c.shadowColor=GOLD; c.shadowBlur=14; }
      c.beginPath();
      c.moveTo(W*.06,H*(.92+off+shift)); c.lineTo(W*.94,H*(.08+off+shift)); c.stroke(); c.restore();
    }
    c.fillStyle="rgba(255,224,74,.06)";
    c.beginPath(); c.moveTo(W*.06,H*(.92-.17+shift)); c.lineTo(W*.94,H*(.08-.17+shift));
    c.lineTo(W*.94,H*(.08+.17+shift)); c.lineTo(W*.06,H*(.92+.17+shift)); c.closePath(); c.fill();
    line(-.17,"rgba(242,242,236,.4)",[5,5]); line(.17,"rgba(242,242,236,.4)",[5,5]); line(0,GOLD);
    svmA.forEach(function(p){ c.fillStyle=CYAN; c.fillRect(p.x*W-3.2,p.y*H-3.2,6.4,6.4); });
    svmB.forEach(function(p){ c.fillStyle=PINK; c.beginPath(); c.arc(p.x*W,p.y*H,3.6,0,6.29); c.fill(); });
    [[.42,.72,CYAN],[.58,.3,PINK],[.5,.62,CYAN]].forEach(function(sv){
      c.strokeStyle=sv[2]; c.lineWidth=1.8;
      c.beginPath(); c.arc(sv[0]*W,(sv[1]+shift*.4)*H,10+Math.sin(t*.003)*1.6,0,6.29); c.stroke();
    });
  },
  pca:function(c,W,H,t){
    var ang=-.6, cx=W/2, cy=H/2, L=Math.min(W,H)*.46;
    var mix=.5+.5*Math.sin(t*.00055); /* 0 = original, 1 = projected */
    pcaPts.forEach(function(p){
      var ox=p.x*W, oy=p.y*H;
      var projx=cx+Math.cos(ang)*p.u*L*.74, projy=cy+Math.sin(ang)*p.u*L*.74;
      var x=ox+(projx-ox)*mix, y=oy+(projy-oy)*mix;
      if(mix>.04&&mix<.96){ c.strokeStyle="rgba(242,242,236,.14)"; c.beginPath(); c.moveTo(ox,oy); c.lineTo(x,y); c.stroke(); }
      c.fillStyle=CYAN; c.globalAlpha=.85;
      c.beginPath(); c.arc(x,y,3.2,0,6.29); c.fill(); c.globalAlpha=1;
    });
    function axis(a,len,col,label){
      c.save(); c.strokeStyle=col; c.lineWidth=2.4; c.shadowColor=col; c.shadowBlur=10;
      c.beginPath(); c.moveTo(cx-Math.cos(a)*len,cy-Math.sin(a)*len);
      c.lineTo(cx+Math.cos(a)*len,cy+Math.sin(a)*len); c.stroke(); c.restore();
      c.fillStyle=col; c.font="11px 'IBM Plex Mono'"; c.fillText(label,cx+Math.cos(a)*len+8,cy+Math.sin(a)*len+4);
    }
    axis(ang,L,GOLD,"PC1"); axis(ang+Math.PI/2,L*.42,PINK,"PC2");
  },
  confusion:function(c,W,H,t){
    var labels=["CAT","DOG","FOX"], cols=[CYAN,PINK,GOLD];
    var pad=W*.16, cell=(W-pad*1.25)/3, top=H*.14, ch=(H-top*1.5)/3;
    for(var r=0;r<3;r++) for(var col=0;col<3;col++){
      var v=confVals[r][col]*(0.92+0.08*Math.sin(t*.0016+r*2+col));
      var base=r===col?cols[r]:"#f2f2ec";
      c.globalAlpha=.1+v*.75; c.fillStyle=base;
      var x=pad+col*cell, y=top+r*ch;
      c.beginPath();
      if(c.roundRect) c.roundRect(x+3,y+3,cell-6,ch-6,10); else c.rect(x+3,y+3,cell-6,ch-6);
      c.fill(); c.globalAlpha=1;
      c.fillStyle=r===col?"#050508":"rgba(242,242,236,.75)";
      c.font="600 "+Math.max(12,cell*.24)+"px 'IBM Plex Mono'"; c.textAlign="center";
      c.fillText(Math.round(v*100)+"%",x+cell/2,y+ch/2+6); c.textAlign="left";
    }
    c.fillStyle="rgba(242,242,236,.5)"; c.font="10px 'IBM Plex Mono'";
    labels.forEach(function(l,i){
      c.textAlign="center"; c.fillText(l,pad+i*cell+cell/2,H*.1);
      c.textAlign="right"; c.fillText(l,pad-10,top+i*ch+ch/2+4); c.textAlign="left";
    });
  },
  roc:function(c,W,H,t){
    var pad=W*.14, pw=W-pad*1.5, ph=H*.72, oy=H*.86;
    c.strokeStyle="rgba(242,242,236,.25)"; c.lineWidth=1.4;
    c.beginPath(); c.moveTo(pad,oy-ph); c.lineTo(pad,oy); c.lineTo(pad+pw,oy); c.stroke();
    c.strokeStyle="rgba(242,242,236,.3)"; c.setLineDash([5,5]);
    c.beginPath(); c.moveTo(pad,oy); c.lineTo(pad+pw,oy-ph); c.stroke(); c.setLineDash([]);
    var prog=((t*.00022)%1.25); prog=Math.min(1,prog);
    var n=Math.max(2,Math.floor(rocPts.length*prog));
    c.fillStyle="rgba(255,63,210,.12)"; c.beginPath(); c.moveTo(pad,oy);
    for(var i=0;i<n;i++) c.lineTo(pad+rocPts[i].x*pw,oy-rocPts[i].y*ph);
    c.lineTo(pad+rocPts[n-1].x*pw,oy); c.closePath(); c.fill();
    c.save(); c.strokeStyle=PINK; c.lineWidth=2.8; c.shadowColor=PINK; c.shadowBlur=12;
    c.beginPath();
    for(var j=0;j<n;j++){ var X2=pad+rocPts[j].x*pw,Y2=oy-rocPts[j].y*ph; j?c.lineTo(X2,Y2):c.moveTo(X2,Y2); }
    c.stroke(); c.restore();
    var last=rocPts[n-1];
    c.fillStyle=GOLD; c.beginPath(); c.arc(pad+last.x*pw,oy-last.y*ph,5,0,6.29); c.fill();
    c.fillStyle="rgba(242,242,236,.55)"; c.font="10px 'IBM Plex Mono'";
    c.fillText("FALSE POSITIVE RATE",pad+pw*.42,H*.97);
    c.save(); c.translate(W*.05,oy-ph*.28); c.rotate(-Math.PI/2); c.fillText("TRUE POSITIVE RATE",0,0); c.restore();
    c.fillStyle=PINK; c.font="600 15px 'IBM Plex Mono'";
    c.fillText("AUC 0.94",pad+pw*.58,oy-ph*.34);
  }
};
document.querySelectorAll("[data-viz]").forEach(function(cv){
  registerCanvas(cv,painters[cv.getAttribute("data-viz")]);
});

/* ---- concept tour ---- */
var track2=document.getElementById("tour-track"), fill=document.getElementById("tour-fill");
function tourProgress(){
  var max=track2.scrollWidth-track2.clientWidth;
  fill.style.width=(max>0?12+88*(track2.scrollLeft/max):100)+"%";
}
track2.addEventListener("scroll",function(){ requestAnimationFrame(tourProgress); },{passive:true});
function tourStep(dir){
  var card=track2.querySelector(".step");
  track2.scrollBy({left:dir*(card.offsetWidth+18),behavior:reduced?"auto":"smooth"});
}
document.getElementById("tour-prev").addEventListener("click",function(){ tourStep(-1); });
document.getElementById("tour-next").addEventListener("click",function(){ tourStep(1); });
tourProgress();

/* ---- reading vs seeing ---- */
var vs=document.getElementById("vs"), vsSee=vs.querySelector(".vs-see"),
    vsHandle=document.getElementById("vs-handle"), vsRange=document.getElementById("vs-range");
function setVs(pct){
  pct=Math.max(4,Math.min(96,pct));
  vsSee.style.clipPath="inset(0 0 0 "+pct+"%)";
  vsHandle.style.left=pct+"%";
  vsRange.value=pct;
}
vsRange.addEventListener("input",function(){ setVs(+vsRange.value); });
var vsDrag=false;
function vsFromEvent(e){
  var r=vs.getBoundingClientRect();
  setVs((e.clientX-r.left)/r.width*100);
}
vs.addEventListener("pointerdown",function(e){ vsDrag=true; vs.setPointerCapture(e.pointerId); vsFromEvent(e); });
vs.addEventListener("pointermove",function(e){ if(vsDrag) vsFromEvent(e); });
vs.addEventListener("pointerup",function(){ vsDrag=false; });
vs.addEventListener("pointercancel",function(){ vsDrag=false; });
setVs(50);
registerCanvas(document.getElementById("vs-canvas"),function(c,W,H,t){
  var sway=Math.sin(t*.00045)*.05;
  function by(x){ return .48+.15*Math.sin(x*5.2+Math.sin(t*.0003)*1.2)+sway*(x-.5); }
  c.beginPath(); c.moveTo(0,0);
  for(var x=0;x<=1.001;x+=.02) c.lineTo(x*W,by(x)*H);
  c.lineTo(W,0); c.closePath(); c.fillStyle="rgba(34,220,255,.05)"; c.fill();
  c.beginPath(); c.moveTo(0,H);
  for(var x2=0;x2<=1.001;x2+=.02) c.lineTo(x2*W,by(x2)*H);
  c.lineTo(W,H); c.closePath(); c.fillStyle="rgba(255,63,210,.05)"; c.fill();
  pts.forEach(function(p){
    var px=p.x*W, py=(p.y*.82+.05)*H+Math.sin(t*.001+p.ph)*3;
    c.save(); c.shadowColor=p.cls?PINK:CYAN; c.shadowBlur=9;
    c.fillStyle=p.cls?PINK:CYAN; c.globalAlpha=.9;
    if(p.cls){ c.beginPath(); c.arc(px,py,p.r+1,0,6.29); c.fill(); }
    else c.fillRect(px-p.r-1,py-p.r-1,(p.r+1)*2,(p.r+1)*2);
    c.restore();
  });
  c.save(); c.shadowColor=GOLD; c.shadowBlur=16;
  c.strokeStyle=GOLD; c.lineWidth=2.6; c.beginPath();
  for(var x3=0;x3<=1.001;x3+=.01){ var px3=x3*W,py3=by(x3)*H; x3===0?c.moveTo(px3,py3):c.lineTo(px3,py3); }
  c.stroke(); c.restore();
});

/* ---- try it: KNN ---- */
var knnCv=document.getElementById("knn"), knnCls=0, knnPts=[];
function knnSeed(){
  var r2=rng(99); knnPts=[];
  for(var i=0;i<14;i++) knnPts.push({x:.16+r2()*.3,y:.55+r2()*.36,c:0});
  for(var j=0;j<14;j++) knnPts.push({x:.56+r2()*.32,y:.1+r2()*.36,c:1});
  knnPts.push({x:.46,y:.44,c:0},{x:.55,y:.55,c:1});
}
knnSeed();
var knnEntry=registerCanvas(knnCv,function(c,W,H){
  var colsN=56, rowsN=Math.max(20,Math.round(colsN*H/W)), cw=W/colsN, ch2=H/rowsN, aCells=0;
  for(var gy=0;gy<rowsN;gy++) for(var gx=0;gx<colsN;gx++){
    var px=(gx+.5)/colsN, py=(gy+.5)/rowsN;
    var near=knnPts.map(function(p){ return {d:(p.x-px)*(p.x-px)+(p.y-py)*(p.y-py),c:p.c}; })
      .sort(function(a,b){ return a.d-b.d; }).slice(0,3);
    var votes=near.reduce(function(s,n){ return s+(n.c?1:-1); },0);
    if(votes<0) aCells++;
    c.fillStyle=votes<0?"rgba(34,220,255,.10)":"rgba(255,63,210,.10)";
    c.fillRect(gx*cw,gy*ch2,cw+1,ch2+1);
  }
  knnPts.forEach(function(p){
    c.save(); c.shadowColor=p.c?PINK:CYAN; c.shadowBlur=10;
    c.fillStyle=p.c?PINK:CYAN;
    if(p.c){ c.beginPath(); c.arc(p.x*W,p.y*H,6,0,6.29); c.fill(); }
    else c.fillRect(p.x*W-5.5,p.y*H-5.5,11,11);
    c.restore();
    c.strokeStyle="rgba(5,5,8,.85)"; c.lineWidth=1.6;
    if(p.c){ c.beginPath(); c.arc(p.x*W,p.y*H,6,0,6.29); c.stroke(); }
    else c.strokeRect(p.x*W-5.5,p.y*H-5.5,11,11);
  });
  document.getElementById("knn-count").textContent=knnPts.length;
  document.getElementById("knn-share").textContent=Math.round(aCells/(colsN*rowsN)*100)+"%";
});
knnEntry.isStatic=true; knnEntry.dirty=true;
function knnRepaint(){ knnEntry.dirty=true; paint(knnEntry,performance.now()); knnEntry.dirty=false; }
knnCv.addEventListener("pointerdown",function(e){
  var r=knnCv.getBoundingClientRect();
  knnPts.push({x:(e.clientX-r.left)/r.width,y:(e.clientY-r.top)/r.height,c:knnCls});
  if(knnPts.length>140) knnPts.splice(0,knnPts.length-140);
  knnRepaint();
});
document.querySelectorAll(".chip-btn[data-cls]").forEach(function(b){
  b.addEventListener("click",function(){
    knnCls=+b.getAttribute("data-cls");
    document.querySelectorAll(".chip-btn[data-cls]").forEach(function(o){
      o.setAttribute("aria-pressed",o===b?"true":"false");
    });
  });
});
document.getElementById("knn-reset").addEventListener("click",function(){ knnSeed(); knnRepaint(); });
setTimeout(knnRepaint,80);
})();
