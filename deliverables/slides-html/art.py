# ruff: noqa: E501
"""JavaScript for the shaded ASCII art (tone fields): a brightness value per cell is mapped
to a character from a ramp (" .:-=+*#%@"), so shapes read as shaded, sculptural text.

Each <pre data-art="NAME" data-cols=".." data-rows=".."> is filled by the renderer called NAME.
Only the visible slide is drawn. Renderers get (t, cols, rows, bri, col) and fill two arrays:
bri (0 to 1) and col (index into COLORS).
"""

ART_CSS = r"""
.art{font-family:var(--mono);font-size:13px;line-height:13px;white-space:pre;letter-spacing:0;position:absolute}
#bg{position:absolute;left:0;top:0;font-family:var(--mono);font-size:15px;line-height:15px;white-space:pre;
  color:var(--teal);opacity:.08;z-index:0;pointer-events:none}
.a0h{color:#2dd4bf}.a0l{color:#1f9a8a}.a1h{color:#a78bfa}.a1l{color:#7660c4}.a2h{color:#60a5fa}.a2l{color:#3f7bc4}
.a3h{color:#f0abfc}.a3l{color:#b07ac0}.a4h{color:#fbbf24}.a4l{color:#b58a1a}.a5h{color:#9fb0d6}.a5l{color:#6679a6}
.a6h{color:#fb7185}.a6l{color:#b8475c}.a7h{color:#d3e0ee}.a7l{color:#62758c}
.dv{position:absolute;left:70px;top:210px;width:620px}
.dv .no{font-size:22px;color:var(--mut);margin-bottom:12px}
.dv h2{font-size:84px;line-height:1;letter-spacing:-3px;margin-bottom:22px}
.dv .who{font-size:28px;margin-bottom:28px}
.dv p{font-size:25px;line-height:1.55;color:var(--ink)}
"""

ART_JS = r"""
(function(){
var TXT={},RAMP=" .:-=+*#%@",ASP=13/7.8;
var NOISE=" .:-=+*";
function tone(b){var i=Math.floor(b*RAMP.length);return RAMP.charAt(i<0?0:i>9?9:i);}
function esc(c){return c==='<'?'&lt;':c==='&'?'&amp;':c;}
function paint(el,cols,rows,bri,col){
  var out=[];
  for(var y=0;y<rows;y++){var line='',cur='',run='';
    for(var x=0;x<cols;x++){var i=y*cols+x,b=bri[i],ch=TXT[i]||tone(b),k='';
      if(ch!==' ')k='a'+col[i]+(b>0.55?'h':'l');
      if(ch===' ')k='';
      if(k!==cur){if(run)line+=cur?'<span class="'+cur+'">'+run+'</span>':run;run='';cur=k;}
      run+=esc(ch);}
    if(run)line+=cur?'<span class="'+cur+'">'+run+'</span>':run;
    out.push(line);}
  el.innerHTML=out.join('\n');TXT={};}
function clamp(v,a,b){return v<a?a:v>b?b:v;}
function stamp(bri,col,cols,row,x,text,c){for(var i=0;i<text.length;i++){var k=row*cols+x+i;if(x+i>=0&&x+i<cols){bri[k]=0.95;col[k]=c;TXT[k]=text.charAt(i);}}}
function distSeg(px,py,ax,ay,bx,by){var dx=bx-ax,dy=by-ay,l=dx*dx+dy*dy,t=l?clamp(((px-ax)*dx+(py-ay)*dy)/l,0,1):0;
  var qx=ax+t*dx,qy=ay+t*dy,ex=px-qx,ey=py-qy;return [Math.sqrt(ex*ex+ey*ey),t,(ex*dy-ey*dx)/(Math.sqrt(l)||1)];}

var R={};
/* Tunny: hooded dome, glowing eye, five arms (teal, violet, blue, orchid, amber) */
R.tunny=function(t,cols,rows,bri,col){
  var cx=cols/2,L=[-0.5,-0.62,0.6],tips=[0.1,0.3,0.5,0.7,0.9],cc=[0,1,2,3,4];
  var arms=[];
  for(var a=0;a<5;a++){var pts=[],x0=cx+(a-2)*5,y0=40,x1=cols*tips[a],y1=rows*ASP-9;
    for(var s=0;s<=16;s++){var u=s/16,e=u*u*(3-2*u*0.6);
      var w=Math.sin(Math.PI*u)*(4+1.5*a%3)*Math.sin(u*5.5+a*1.3+t*1.5);
      pts.push([x0+(x1-x0)*e+w,y0+(y1-y0)*u]);}
    arms.push(pts);}
  var blink=(t%6.5)>6.3?0.1:1,glance=Math.sin(t*0.9)*2.2*(Math.sin(t*0.37)>0?1:0.3);
  for(var j=0;j<rows;j++)for(var i=0;i<cols;i++){
    var X=i+0.5,Y=(j+0.5)*ASP,b=0,c=5,k=j*cols+i;
    var dx=X-cx,dy=Y-21,ry=dy<0?24:17,rx=16;
    var q=(dx/rx)*(dx/rx)+(dy/ry)*(dy/ry);
    if(q<1){var nx=dx/rx,ny=dy/ry,nz=Math.sqrt(1-q);
      b=clamp(0.34+0.66*Math.max(0,nz*0.6+(-nx)*0.5+(-ny)*0.62),0,1);
      var ex=dx/9.6,ey=(Y-23)/11.5;
      if(ex*ex+ey*ey<1){b=0.07;c=7;
        var gx=(dx-glance)/8,ay=Math.abs(Y-23)/(4.6*blink+0.01),lens=Math.pow(Math.max(0,1-gx*gx),0.7);
        if(ay<lens){b=0.55+0.4*(1-ay)*(0.8+0.2*Math.sin(t*3));c=6;
          if(gx*gx*64<3.4){b=0.12;}}}}
    else if(Y>38&&Y<54&&Math.abs(dx)<8+(Y-38)*0.9){b=0.18+0.14*Math.sin(dx*1.4)+0.1*(1-(Y-38)/16);c=5;}
    if(Y>36){for(var a=0;a<5;a++){var P=arms[a],best=9,bt=0,bs=0;
        for(var s=0;s<16;s++){var d=distSeg(X,Y,P[s][0],P[s][1],P[s+1][0],P[s+1][1]);
          var r=4.4*(1-0.62*(s/16))+0.9;
          if(d[0]<r&&d[0]/r<best){best=d[0]/r;bt=s/16;bs=d[2]/r;}}
        if(best<9){var z=Math.sqrt(1-best*best),sh=0.24+0.76*clamp(z*0.7-bs*0.45*(bs>0?1:-0.4),0,1);
          if(sh>b){b=sh;c=cc[a];}}
        var e=P[16],td=Math.sqrt((X-e[0])*(X-e[0])+(Y-e[1])*(Y-e[1]));
        if(td<2.1){var pb=0.75+0.25*Math.sin(t*3+a);if(pb>b){b=pb;c=cc[a];}}}}
    bri[k]=b;col[k]=c;}
  var names=['DATA','TRAIN','ORCH','BUILD','AUDIT'];
  for(var a=0;a<5;a++)stamp(bri,col,cols,rows-2,Math.round(cols*tips[a]-names[a].length/2),names[a],cc[a]);
};
/* torus, the classic spinning donut (Platform) */
function splat(cols,rows,bri,col,pts,color,t){
  var z=new Float32Array(cols*rows);bri.fill(0);
  for(var i=0;i<pts.length;i++){var p=pts[i],xp=Math.floor(cols/2+p[0]),yp=Math.floor(rows/2-p[1]/ASP*1.0);
    if(xp<0||xp>=cols||yp<0||yp>=rows)continue;var k=yp*cols+xp;
    if(p[2]>z[k]){z[k]=p[2];bri[k]=p[3];col[k]=color;}}}
R.torus=function(t,cols,rows,bri,col){
  var A=t*0.7,B=t*0.45,cA=Math.cos(A),sA=Math.sin(A),cB=Math.cos(B),sB=Math.sin(B),pts=[],K=cols*0.17;
  for(var th=0;th<6.283;th+=0.05)for(var ph=0;ph<6.283;ph+=0.017){
    var cT=Math.cos(th),sT=Math.sin(th),cP=Math.cos(ph),sP=Math.sin(ph),cx=2+cT,cy=sT;
    var x=cx*(cB*cP+sA*sB*sP)-cy*cA*sB,y=cx*(sB*cP-sA*cB*sP)+cy*cA*cB,z=5+cA*cx*sP+cy*sA,o=1/z;
    var Lm=cP*cT*sB-cA*cT*sP-sA*sT+cB*(cA*sT-cT*sA*sP);
    pts.push([K*o*x*2.0,K*o*y*2.0,o,clamp(0.14+0.9*Math.pow(Math.max(0,Lm)/1.42,0.9),0.1,1)]);}
  splat(cols,rows,bri,col,pts,1,t);};
R.cube=function(t,cols,rows,bri,col){
  var A=0.6+0.25*Math.sin(t*0.5),B=0.7+t*0.6,cA=Math.cos(A),sA=Math.sin(A),cB=Math.cos(B),sB=Math.sin(B),pts=[],K=cols*0.33;
  var faces=[[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1]];
  for(var f=0;f<6;f++){var n=faces[f];
    for(var u=-1;u<=1;u+=0.035)for(var v=-1;v<=1;v+=0.035){
      var p=n[0]?[n[0],u,v]:n[1]?[u,n[1],v]:[u,v,n[2]],edge=Math.max(Math.abs(u),Math.abs(v))>0.93;
      function rot(q){var x=q[0]*cB+q[2]*sB,z=-q[0]*sB+q[2]*cB,y=q[1]*cA-z*sA;z=q[1]*sA+z*cA;return [x,y,z];}
      var P=rot(p),N=rot(n),o=1/(5-P[2]),Lm=-N[0]*0.4-N[1]*0.6+N[2]*-0.6;
      var br=clamp(0.25+0.75*Math.max(0,N[2]*0.5+(-N[1])*0.6+(-N[0])*0.4),0,1);
      if(N[2]<0.0)continue;
      if(edge)br=1;
      pts.push([K*o*P[0]*2.4,K*o*P[1]*2.4,o,br]);}}
  splat(cols,rows,bri,col,pts,2,t);};
/* loss surface with a ball rolling to the minimum (Training) */
R.terrain=function(t,cols,rows,bri,col){
  function h(u,v,tt){return 0.55*(u*u+v*v)+0.18*Math.sin(3*u+tt*0.5)*Math.sin(3*v-tt*0.4);}
  var cyc=(t%10)/10,ang=cyc*9+0.5,rad=0.95*Math.exp(-cyc*2.6),bx=Math.cos(ang)*rad,by=Math.sin(ang)*rad;
  for(var j=0;j<rows;j++)for(var i=0;i<cols;i++){
    var u=(i-cols/2)/(cols/2)*1.7,v=(j-rows/2)/(rows/2)*1.6,e=0.01,k=j*cols+i;
    var gx=(h(u+e,v,t)-h(u-e,v,t))/(2*e),gy=(h(u,v+e,t)-h(u,v-e,t))/(2*e),H=h(u,v,t);
    var sh=clamp(0.5-0.32*(gx*-0.6+gy*-0.7),0,1),ring=Math.abs(((H*7)%1)-0.5)<0.07?0.35:0;
    bri[k]=clamp(0.15+0.7*sh*(1-0.25*H)+ring,0,1)*clamp(1.5-Math.sqrt(u*u+v*v)*0.5,0,1);col[k]=0;
    var d=Math.sqrt((u-bx)*(u-bx)+(v-by)*(v-by)*1.0);
    if(d<0.1){bri[k]=1;col[k]=4;}}
};
/* lens: a sphere with a latitude grid and a scan band (Audit) */
R.sphere=function(t,cols,rows,bri,col){
  var cx=cols/2,cy=rows/2,Rr=Math.min(cols/2,rows*ASP/2)-2,scan=((t*0.35)%1.4)-0.2;
  for(var j=0;j<rows;j++)for(var i=0;i<cols;i++){
    var X=i+0.5-cx,Y=((j+0.5)-cy)*ASP,k=j*cols+i,q=(X*X+Y*Y)/(Rr*Rr);bri[k]=0;
    if(q>=1)continue;var nx=X/Rr,ny=Y/Rr,nz=Math.sqrt(1-q);
    var lat=Math.asin(ny),lon=Math.atan2(nx,nz)+t*0.35;
    var grid=(Math.abs(Math.sin(lon*5))<0.1||Math.abs(Math.sin(lat*7))<0.09)?0.35:0;
    var sh=clamp(0.22+0.7*Math.max(0,nz*0.6-nx*0.5-ny*0.6),0,1),band=Math.exp(-Math.pow((ny+1)/2-scan,2)*260)*0.6;
    bri[k]=clamp(sh*0.8+grid*(0.4+nz)+band,0,1);col[k]=band>0.25?7:3;
    var sx=nx-0.35,sy=ny+0.25;if(sx*sx+sy*sy<0.012){bri[k]=1;col[k]=6;}}};
/* two shaded columns (Results): base 13/25 and v3 21/25, growing in */
R.columns=function(t,cols,rows,bri,col){
  var g=1-Math.pow(1-clamp(t/1.6,0,1),3),base=rows*ASP-10,defs=[[cols*0.3,13/25,5],[cols*0.7,21/25,0]];
  bri.fill(0);
  for(var j=0;j<rows;j++)for(var i=0;i<cols;i++){var X=i+0.5,Y=(j+0.5)*ASP,k=j*cols+i;
    for(var d=0;d<2;d++){var cx=defs[d][0],h=defs[d][1]*(base-8)*g,top=base-h,w=11,dx=(X-cx)/w;
      if(Math.abs(dx)>=1)continue;var nz=Math.sqrt(1-dx*dx),sh=clamp(0.15+0.85*(nz*0.55+(-dx)*0.45+0.1),0,1);
      var capY=(Y-top)/(w*0.32),cap=dx*dx+capY*capY<1,bot=Y>base+(w*0.32)*nz,bodyBot=Y<base+(w*0.32)*nz;
      if(cap){bri[k]=0.98;col[k]=defs[d][2];}
      else if(Y>top&&bodyBot){bri[k]=sh;col[k]=defs[d][2];}}
    if(Math.abs(Y-base-3.4)<0.9&&i>3&&i<cols-3){if(bri[k]<0.2){bri[k]=0.3;col[k]=7;}}}
  stamp(bri,col,cols,rows-3,Math.round(cols*0.3-9),'base 13/25',5);
  stamp(bri,col,cols,rows-3,Math.round(cols*0.7-9),'v3 21/25 ',0);};
/* Dividers: the octopus Tunny plays with the shape. The shape is drawn on a small grid, then
   the arms are routed every frame to a contact point found on the shape's own pixels. */
var BX=26,BY=66;
function octoHead(t,cols,rows,bri,col,hx,hy,S,glance){
  var blink=(t%6.5)>6.3?0.1:1;
  var j0=Math.max(0,Math.floor((hy-26*S)/ASP)),j1=Math.min(rows-1,Math.ceil((hy+20*S)/ASP));
  var i0=Math.max(0,Math.floor(hx-17*S)),i1=Math.min(cols-1,Math.ceil(hx+17*S));
  for(var j=j0;j<=j1;j++)for(var i=i0;i<=i1;i++){
    var X=i+0.5,Y=(j+0.5)*ASP,k=j*cols+i,dx=(X-hx)/S,dy=(Y-hy)/S,ry=dy<0?24:17,rx=16;
    var q=(dx/rx)*(dx/rx)+(dy/ry)*(dy/ry);if(q>=1)continue;
    var nx=dx/rx,ny=dy/ry,nz=Math.sqrt(1-q),b=clamp(0.34+0.66*Math.max(0,nz*0.6+(-nx)*0.5+(-ny)*0.62),0,1),c=5;
    var ex=dx/9.6,ey=(dy-2)/11.5;
    if(ex*ex+ey*ey<1){b=0.07;c=7;
      var gx=(dx-glance)/8,ay=Math.abs(dy-2)/(4.6*blink+0.01),lens=Math.pow(Math.max(0,1-gx*gx),0.7);
      if(ay<lens){b=0.55+0.4*(1-ay)*(0.8+0.2*Math.sin(t*3));c=6;if(gx*gx*64<3.4)b=0.12;}}
    bri[k]=b;col[k]=c;}}
function armPts(x0,y0,x1,y1,t,ph,sag,amp){
  var pts=[],mx=(x0+x1)/2,my=(y0+y1)/2+sag,dx=x1-x0,dy=y1-y0,L=Math.sqrt(dx*dx+dy*dy)||1,nx=-dy/L,ny=dx/L,N=20;
  for(var s=0;s<=N;s++){var u=s/N,a=(1-u)*(1-u),b=2*u*(1-u),c=u*u,w=amp*Math.sin(Math.PI*u)*Math.sin(u*5+t*2.2+ph);
    pts.push([a*x0+b*mx+c*x1+nx*w,a*y0+b*my+c*y1+ny*w]);}
  return pts;}
function armDraw(t,cols,rows,bri,col,pts,color,S){
  var N=pts.length-1;
  for(var s=0;s<N;s++){var A=pts[s],B=pts[s+1],r=(4.4*(1-0.62*s/N)+0.9)*S*1.15;
    var i0=Math.max(0,Math.floor(Math.min(A[0],B[0])-r)),i1=Math.min(cols-1,Math.ceil(Math.max(A[0],B[0])+r));
    var j0=Math.max(0,Math.floor((Math.min(A[1],B[1])-r)/ASP)),j1=Math.min(rows-1,Math.ceil((Math.max(A[1],B[1])+r)/ASP));
    for(var j=j0;j<=j1;j++)for(var i=i0;i<=i1;i++){
      var d=distSeg(i+0.5,(j+0.5)*ASP,A[0],A[1],B[0],B[1]);if(d[0]>=r)continue;
      var rr=d[0]/r,z=Math.sqrt(1-rr*rr),bs=d[2]/r,sh=0.24+0.76*clamp(z*0.7-bs*0.45*(bs>0?1:-0.4),0,1);
      var k=j*cols+i;bri[k]=Math.max(0.3,sh);col[k]=color;}}
  var e=pts[N],pr=2.3*S*1.2;
  for(var j=Math.max(0,Math.floor((e[1]-pr)/ASP));j<=Math.min(rows-1,Math.ceil((e[1]+pr)/ASP));j++)
    for(var i=Math.max(0,Math.floor(e[0]-pr));i<=Math.min(cols-1,Math.ceil(e[0]+pr));i++){
      var dd=Math.sqrt((i+0.5-e[0])*(i+0.5-e[0])+((j+0.5)*ASP-e[1])*((j+0.5)*ASP-e[1]));
      if(dd<pr){var k2=j*cols+i;bri[k2]=0.8+0.2*Math.sin(t*3);col[k2]=color;}}}
/* walk from (x0,y0) toward (x1,y1) and stop on the first lit cell: the contact point */
function march(bri,cols,rows,x0,y0,x1,y1){
  for(var n=0;n<=140;n++){var u=n/140,x=x0+(x1-x0)*u,y=y0+(y1-y0)*u,i=Math.floor(x),j=Math.floor(y/ASP);
    if(i>=0&&i<cols&&j>=0&&j<rows&&bri[j*cols+i]>0.12)return [x,y];}
  return [x1,y1];}
function scene(shape,W,H,ox,oy,drive,HY){
  var sb=new Float32Array(W*H),sc=new Uint8Array(W*H),HX=22,S=0.72;
  return function(t,cols,rows,bri,col){
    BX=HX+4;BY=HY+14;
    var d=drive(t,W,H,ox,oy);
    TXT={};R[shape](d.tt,W,H,sb,sc);
    var nt={};for(var key in TXT){var kk=+key,yy=Math.floor(kk/W)+oy+d.sy,xx=kk%W+ox+d.sx;
      if(yy>=0&&yy<rows&&xx>=0&&xx<cols)nt[yy*cols+xx]=TXT[key];}
    TXT=nt;bri.fill(0);
    for(var j=0;j<H;j++)for(var i=0;i<W;i++){var v=sb[j*W+i];if(v<=0)continue;
      var jj=j+oy+d.sy,ii=i+ox+d.sx;if(jj<0||jj>=rows||ii<0||ii>=cols)continue;
      bri[jj*cols+ii]=v;col[jj*cols+ii]=sc[j*W+i];}
    var cx=ox+d.sx+W/2,cy=(oy+d.sy+H/2)*ASP,reach=d.reach(t,cx,cy,bri,cols,rows,ox+d.sx,oy+d.sy),used={};
    var glance=clamp((cx-HX)*0.1,-2.2,2.2);
    var y0=HY+19*S;
    for(var a=0;a<5;a++){
      var rch=null;for(var q=0;q<reach.length;q++)if(reach[q].a===a)rch=reach[q];
      if(rch)continue;
      var x0=HX+(a-2)*5*S,tx=HX+(a-2)*15+Math.sin(t*0.9+a)*3,ty=HY+27+Math.sin(t*1.3+a*2)*2;
      armDraw(t,cols,rows,bri,col,armPts(x0,y0,tx,ty,t,a*1.3,-3,2.5),a,S);}
    octoHead(t,cols,rows,bri,col,HX,HY,S,glance);
    for(var q=0;q<reach.length;q++){var r=reach[q],x0=HX+(r.a-2)*5*S;
      armDraw(t,cols,rows,bri,col,armPts(x0,y0,r.x,r.y,t,r.a*1.3,r.sag===undefined?4:r.sag,r.amp===undefined?3:r.amp),r.a,S);}
    if(d.after)d.after(t,cols,rows,bri,col,cx,cy);};}
/* mirror a finished scene so the octopus comes in from another side or hangs upside down */
function flipped(fn,fh,fv){
  var tb=null,tc=null;
  return function(t,cols,rows,bri,col){
    if(!tb){tb=new Float32Array(cols*rows);tc=new Uint8Array(cols*rows);}
    fn(t,cols,rows,tb,tc);
    for(var j=0;j<rows;j++)for(var i=0;i<cols;i++){
      var s=(fv?rows-1-j:j)*cols+(fh?cols-1-i:i);bri[j*cols+i]=tb[s];col[j*cols+i]=tc[s];}};}
function hit(bri,cols,rows,ax,ay,bx,by){return march(bri,cols,rows,ax,ay,bx,by);}
R.scene_platform=scene('torus',64,34,34,1,function(t){
  var s=Math.sin(t*1.7);
  return {tt:t+0.6*s,sx:Math.round(1.5*s),sy:-Math.round(1.5*Math.abs(s)),reach:function(t,cx,cy,bri,cols,rows){
    var p=hit(bri,cols,rows,BX,BY,cx-6,cy+8),p2=hit(bri,cols,rows,BX,BY,cx+2,cy+13);
    return [{a:4,x:p[0],y:p[1]},{a:2,x:p2[0],y:p2[1]},{a:3,x:cx+3*Math.sin(t*3),y:cy+2.5*Math.cos(t*3),sag:6}];}};},52);
R.scene_audit=scene('sphere',64,34,34,16,function(t){
  var ph=Math.abs(Math.sin(t*1.6));
  return {tt:t,sx:Math.round(2*Math.sin(t*0.8)),sy:-Math.round(9*ph),reach:function(t,cx,cy,bri,cols,rows){
    var p=hit(bri,cols,rows,BX,BY,cx-10,cy+22),p2=hit(bri,cols,rows,BX,BY,cx-22,cy+4);
    return [{a:4,x:p[0],y:p[1]},{a:3,x:p2[0],y:p2[1]}];}};},38);
R.scene_sandbox=flipped(scene('cube',64,34,34,3,function(t){
  var s=Math.sin(t*0.9);
  return {tt:t+0.8*s,sx:Math.round(5*s),sy:-Math.round(1.5*Math.abs(Math.sin(t*1.8))),reach:function(t,cx,cy,bri,cols,rows){
    var p=hit(bri,cols,rows,BX,BY,cx-14,cy+4),p2=hit(bri,cols,rows,BX,BY,cx-8,cy+20);
    return [{a:4,x:p[0],y:p[1]},{a:3,x:p2[0],y:p2[1]}];}};},42),true,false);
R.scene_training=flipped(scene('terrain',64,34,34,2,function(t){
  var cyc=(t%10)/10,ang=cyc*9+0.5,rad=0.95*Math.exp(-cyc*2.6),bx=Math.cos(ang)*rad,by=Math.sin(ang)*rad;
  return {tt:t,sx:0,sy:0,reach:function(t,cx,cy,bri,cols,rows,ox,oy){
    var i=ox+32+bx/1.7*32,j=oy+17+by/1.6*17,px=ox+22+6*Math.sin(t*0.8),py=(oy+24)*ASP;
    return [{a:4,x:i,y:j*ASP,sag:6},{a:3,x:px,y:py,sag:8}];},
    after:function(t,cols,rows,bri,col){}};},56),true,false);
/* faint drifting field behind every slide */
R.bg=function(t,cols,rows,bri,col){
  for(var j=0;j<rows;j++)for(var i=0;i<cols;i++){var k=j*cols+i,x=i,y=j*1.9;
    var v=Math.sin(x*0.06+t*0.3)+Math.sin(y*0.1-t*0.22)+Math.sin((x+y)*0.045+t*0.15)+Math.sin(Math.sqrt((x-120)*(x-120)+(y-60)*(y-60))*0.08-t*0.5);
    bri[k]=clamp((v-0.9)/3.1,0,0.6);col[k]=0;}};

var items=[].slice.call(document.querySelectorAll('[data-art]')).map(function(el){
  var cols=+el.dataset.cols,rows=+el.dataset.rows;
  return {el:el,fn:R[el.dataset.art],cols:cols,rows:rows,bri:new Float32Array(cols*rows),col:new Uint8Array(cols*rows),
    slide:el.closest('.slide'),t0:null,last:0,bg:el.id==='bg'};});
var still=window.matchMedia&&matchMedia('(prefers-reduced-motion: reduce)').matches;
function frame(now){
  items.forEach(function(it){
    var on=it.bg||it.slide.classList.contains('active');
    if(!on){it.t0=null;return;}
    if(it.t0===null){it.t0=now;it.last=0;}
    if(now-it.last<(it.bg?120:60))return;it.last=now;
    var t=(now-it.t0)/1000;if(it.bg)t=now/1000;
    it.fn(t,it.cols,it.rows,it.bri,it.col);
    if(it.bg){var s='';for(var y=0;y<it.rows;y++){for(var x=0;x<it.cols;x++){var b=it.bri[y*it.cols+x];s+=NOISE.charAt(Math.min(6,Math.floor(b*11)));}s+='\n';}it.el.textContent=s;}
    else paint(it.el,it.cols,it.rows,it.bri,it.col);});
  if(!still)requestAnimationFrame(frame);}
requestAnimationFrame(frame);if(still)setTimeout(function(){requestAnimationFrame(frame);},50);
})();
"""
