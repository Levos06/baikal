// ════ 3 · arc bubble matrix ════  (сетка L×N без полносвязного слоя)
(()=>{
const L=[2,3,4,6], N=[1,2,3,6];
// null = конфигурация не считалась
const V=[[0.9176,null,0.9469,0.9494],
         [0.9334,0.9454,0.9493,0.9495],
         [0.9367,null,0.9521,0.9536],
         [0.9452,null,0.9480,null]];
const FLOOR=0.9100;
obsReveal('arcmatrix',s=>{
  const rowY=i=>86+i*62, colX=j=>250+j*160, dy=j=>-18*Math.sin(Math.PI*j/3);
  L.forEach((l,i)=>{
    const d='M'+N.map((_,j)=>`${colX(j)} ${rowY(i)+dy(j)}`).join(' L ');
    el(s,'path',{d,fill:'none',stroke:PALM.TRACK,'stroke-width':1,pathLength:1,
      class:'draw',style:`animation-delay:${i*.08}s`});
    txt(s,{x:196,y:rowY(i)+3,'font-size':10.5,'font-weight':700,fill:PALM.LAB,'text-anchor':'end',
      class:'fade',style:`animation-delay:${i*.08}s`},l+' слоя');
    N.forEach((n,j)=>{
      const x=colX(j),y=rowY(i)+dy(j),vv=V[i][j];
      if(vv===null){
        el(s,'circle',{cx:x,cy:y,r:1.4,fill:PALM.QUIET,
          class:'pop',style:`animation-delay:${.2+i*.08+j*.04}s`});
        txt(s,{x,y:y+16,'font-size':7,'font-weight':600,fill:PALM.FAINT,'text-anchor':'middle',
          class:'fade',style:'animation-delay:.9s'},'не считали');
        return;
      }
      const d=(vv-FLOOR)*1000;
      const fill=vv>=0.950?INK:vv>=0.945?PALM.LAB:PALM.FAINTDATA;
      const dot=el(s,'circle',{cx:x,cy:y,r:Math.sqrt(d)*2.7,fill,
        class:'pop',style:`animation-delay:${.2+i*.08+j*.04}s`});
      tip(dot,`${l} слоя × ${n} проход(а) — P@R0.95 = ${vv.toFixed(4)}`);
      txt(s,{x,y:y-Math.sqrt(d)*2.7-7,'font-size':9,'font-weight':800,fill:PALM.TXT,
        'text-anchor':'middle',class:'fade',style:'animation-delay:.7s'},vv.toFixed(4));
    });
  });
  N.forEach((n,j)=>{
    const x=colX(j),y=86+dy(j)-34;
    txt(s,{x,y,'font-size':9,'font-weight':700,fill:PALM.LAB,'text-anchor':'middle',
      'letter-spacing':'.06em',class:'fade',style:`animation-delay:${j*.05}s`},n+' проход'+(n===1?'':'а'));
  });
  txt(s,{x:450,y:322,'font-size':7.5,'font-weight':600,fill:PALM.FAINTDATA,'text-anchor':'middle',
    'letter-spacing':'.12em',class:'fade',style:'animation-delay:1s'},
    'РАДИУС = ПРЕВЫШЕНИЕ НАД 0.9100 · ТЕМНЕЕ = ВЫШЕ');
});
})();

// ════ C8 · dumbbell queue ════  (что даёт полносвязный слой)
(()=>{
const D=[['2 слоя × 3 прохода',0.9469,0.9630],
         ['3 слоя × 3 прохода',0.9493,0.9623],
         ['6 слоёв, без петли',0.9452,0.9594],
         ['3 слоя × 2 прохода',0.9454,0.9592]];
obsReveal('dumbbell',s=>{
  const y0=i=>62+i*54,X0=150,X1=360,mapX=v=>X0+(v-0.944)/0.021*(X1-X0);
  D.forEach(([name,was,now],i)=>{
    const y=y0(i),xa=mapX(was),xb=mapX(now);
    txt(s,{x:140,y:y+3,'font-size':7.5,'font-weight':700,fill:PALM.LAB,'text-anchor':'end',
      'letter-spacing':'.04em',class:'fade',style:`animation-delay:${i*.08}s`},name);
    el(s,'line',{x1:X0-6,y1:y,x2:X1+6,y2:y,stroke:PALM.TRACK,'stroke-width':.7,
      class:'fade',style:`animation-delay:${i*.08}s`});
    const n=Math.round((now-was)*1000);
    for(let k=0;k<n;k++){
      const t=(k+.5)/n,x=xa+t*(xb-xa),yy=y+(rnd(k+1,i+3)-.5)*2.6;
      el(s,'circle',{cx:x,cy:yy,r:1.5+rnd(k+2,i+4)*.9,fill:PALM.BEAD,opacity:.85,
        class:'pop',style:`animation-delay:${.3+i*.08+k*.03}s`});
    }
    el(s,'circle',{cx:xa,cy:y,r:4.2,fill:PALM.BG,stroke:PALM.TXT,'stroke-width':1.3,
      class:'pop',style:`animation-delay:${.2+i*.08}s`});
    const after=el(s,'circle',{cx:xb,cy:y,r:4.6,fill:PALM.DATA,
      class:'pop',style:`animation-delay:${.6+i*.08}s`});
    tip(after,`${name} — без полносвязного ${was.toFixed(4)} → с ним ${now.toFixed(4)}`);
    txt(s,{x:xa-9,y:y-8,'font-size':8,'font-weight':700,fill:PALM.FAINTDATA,'text-anchor':'end',
      class:'fade',style:`animation-delay:${.3+i*.08}s`},was.toFixed(4));
    txt(s,{x:xb+9,y:y-8,'font-size':10,'font-weight':800,fill:PALM.TXT,
      class:'fade',style:`animation-delay:${.7+i*.08}s`},now.toFixed(4));
  });
  txt(s,{x:X1,y:292,'font-size':7,'font-weight':600,fill:PALM.FAINT,'text-anchor':'end',
    class:'fade'},'ЛУЧШЕ →');
  txt(s,{x:200,y:310,'font-size':7,'font-weight':600,fill:PALM.FAINTDATA,'text-anchor':'middle',
    'letter-spacing':'.1em',class:'fade',style:'animation-delay:1s'},
    'ОДНА БУСИНА = 0.001 · ПОЛЫЙ = БЕЗ СЛОЯ · ЧЁРНЫЙ = С НИМ');
});
})();

// ════ B1 · rung bars ════  (разброс по зёрнам)
(()=>{
const D=[['L2×N3 + FC',[0.9617,0.9638,0.9635],0.9630],
         ['L3×N3 + FC',[0.9636,0.9617,0.9617],0.9623],
         ['L2×N3',[0.9463,0.9476,0.9467],0.9469],
         ['L6×N1',[0.9441,0.9463,0.9453],0.9452]];
const FLOOR=0.9400;
obsReveal('seeds',s=>{
  const x0=i=>76+i*82,base=258,step=4.2,HW=17;
  D.forEach(([name,seeds,mean],i)=>{
    const x=x0(i),v=Math.round((mean-FLOOR)*1000*2);
    for(let k=0;k<v;k++){
      const y=base-k*step,w=HW-1.5+rnd(k+1,i+2)*3;
      el(s,'line',{x1:x-w,y1:y,x2:x+w,y2:y,stroke:PALM.TXT,'stroke-width':1,
        opacity:.45+rnd(k+2,i+4)*.5,class:'fade',style:`animation-delay:${i*.08+k*.008}s`});
      if(k%10===9)el(s,'circle',{cx:x+HW+5,cy:y,r:.8,fill:PALM.FAINT,
        class:'fade',style:`animation-delay:${i*.08+k*.008}s`});
    }
    seeds.forEach((sv,k)=>{
      const y=base-(sv-FLOOR)*1000*2*step;
      const dot=el(s,'circle',{cx:x+HW+12+k*7,cy:y,r:2.8,fill:PALM.BG,stroke:PALM.TXT,'stroke-width':1.2,
        class:'pop',style:`animation-delay:${.7+i*.08+k*.06}s`});
      tip(dot,`${name} — зерно ${k}: ${sv.toFixed(4)}`);
    });
    const topY=base-(v-1)*step;
    const num=txt(s,{x,y:topY-11,'font-size':10.5,'font-weight':800,fill:PALM.TXT,'text-anchor':'middle',
      class:'fade',style:`animation-delay:${.4+i*.08}s`},mean.toFixed(4));
    tip(num,`${name} — среднее по ${seeds.length} зёрнам`);
    const sp=Math.max(...seeds)-Math.min(...seeds);
    txt(s,{x,y:topY-25,'font-size':7.5,'font-weight':600,fill:PALM.LAB,'text-anchor':'middle',
      class:'fade',style:`animation-delay:${.5+i*.08}s`},'размах '+sp.toFixed(4));
    txt(s,{x,y:base+18,'font-size':7.5,'font-weight':700,fill:PALM.LAB,'text-anchor':'middle',
      'letter-spacing':'.04em',class:'fade',style:`animation-delay:${i*.08}s`},name);
  });
  el(s,'line',{x1:34,y1:base+4,x2:372,y2:base+4,stroke:PALM.GRID,'stroke-width':.8,class:'fade'});
  txt(s,{x:200,y:308,'font-size':7,'font-weight':600,fill:PALM.FAINTDATA,'text-anchor':'middle',
    'letter-spacing':'.1em',class:'fade',style:'animation-delay:.9s'},
    'ОДНА СТУПЕНЬ = 0.0005 НАД 0.9400 · ПОЛЫЙ КРУЖОК = ОТДЕЛЬНОЕ ЗЕРНО');
});
})();

// ════ C4 · plumb scatter ════  (фронт Парето: цена прохода против качества)
(()=>{
// [подпись, цена L×N, метрика, млн параметров, класс]
// класс: 0 без полносвязного · 1 полносвязный в цикле · 2 полносвязный после петли · 3 без петли
const P=[['L2×N1',2,0.9176,1.86,0],['L3×N1',3,0.9334,2.66,0],['L4×N1',4,0.9367,3.46,0],
         ['L6×N1',6,0.9452,5.05,0],['L3×N2',6,0.9454,2.66,0],['L2×N3',6,0.9469,1.86,0],
         ['L3×N3',9,0.9493,2.66,0],['L6×N3',18,0.9480,5.05,0],['L2×N6',12,0.9494,1.86,0],
         ['L3×N6',18,0.9495,2.66,0],['L4×N3',12,0.9521,3.46,0],['L4×N6',24,0.9536,3.46,0],
         ['L3×N2',6,0.9592,2.66,1],['L2×N3',6,0.9630,1.86,1],['L3×N3',9,0.9623,2.66,1],
         ['L3×N3',9,0.9569,3.46,2],['L6×N1',6,0.9594,5.05,3]];
const COL=[PALM.FAINTDATA,PALM.DATA,PALM.BEAD,PALM.HERO];
const NAMES=['без полносвязного','полносвязный в цикле','полносвязный после петли','без петли, свои веса'];
obsReveal('pareto',s=>{
  const X0=70,X1=750,base=256,mapX=c=>X0+(Math.log(c)-Math.log(2))/(Math.log(24)-Math.log(2))*(X1-X0),
        mapY=v=>base-(v-0.915)*4100, rad=m=>3.2+Math.sqrt(m)*1.9;
  // пол: логарифмические засечки по цене
  [2,3,4,6,9,12,18,24].forEach((c,g)=>{
    const x=mapX(c);
    el(s,'line',{x1:x,y1:base,x2:x,y2:base-7,stroke:PALM.FLOOR,'stroke-width':.7,
      class:'fade',style:`animation-delay:${g*.02}s`});
    txt(s,{x,y:base+17,'font-size':8.5,'font-weight':600,fill:PALM.LAB,'text-anchor':'middle',
      class:'fade'},c);
  });
  el(s,'line',{x1:X0-10,y1:base,x2:X1+10,y2:base,stroke:PALM.GRID,'stroke-width':.9,class:'fade'});
  // горизонтали по метрике
  [0.92,0.93,0.94,0.95,0.96].forEach(v=>{
    el(s,'line',{x1:X0-10,y1:mapY(v),x2:X1+10,y2:mapY(v),stroke:PALM.TRACK,'stroke-width':.6,class:'fade'});
    txt(s,{x:X0-16,y:mapY(v)+3,'font-size':8,'font-weight':600,fill:PALM.FAINT,'text-anchor':'end',
      class:'fade'},v.toFixed(2));
  });
  // фронт Парето по всем точкам: дешевле и лучше одновременно никто не бывает
  const front=P.filter(p=>!P.some(q=>q[1]<=p[1]&&q[2]>p[2])).sort((a,b)=>a[1]-b[1]);
  el(s,'path',{d:'M'+front.map(p=>`${mapX(p[1])} ${mapY(p[2])}`).join(' L '),fill:'none',
    stroke:PALM.TXT,'stroke-width':1.3,opacity:.5,pathLength:1,class:'draw',
    style:'animation-duration:1.3s;animation-delay:.5s'});
  P.forEach((p,i)=>{
    const [name,cost,v,mln,cls]=p,x=mapX(cost),y=mapY(v),onFront=front.includes(p);
    el(s,'line',{x1:x,y1:base,x2:x,y2:y,stroke:PALM.QUIET,'stroke-width':.5,
      class:'fade',style:`animation-delay:${.2+i*.03}s`});
    const dot=el(s,'circle',{cx:x,cy:y,r:rad(mln),fill:COL[cls],
      stroke:onFront?PALM.TXT:'none','stroke-width':onFront?1.4:0,
      class:'pop',style:`animation-delay:${.25+i*.03}s`});
    tip(dot,`${name} · ${NAMES[cls]} — цена ${cost}, ${mln} млн параметров, P@R0.95 = ${v.toFixed(4)}`);
  });
  // подписи: на фронте и у заметных промахов
  const LAB=[['L2×N3 + FC',6,0.9630,0,-16,'middle'],['L3×N3 + FC',9,0.9623,13,-11,'start'],
             ['L6 без петли + FC',6,0.9594,16,10,'start'],['L3×N3 + FC после петли',9,0.9569,-13,13,'end'],
             ['L4×N6',24,0.9536,0,-14,'middle'],['L4×N3',12,0.9521,0,-14,'middle'],
             ['L2×N3',6,0.9469,-12,2,'end'],['L2×N1',2,0.9176,0,-13,'middle']];
  LAB.forEach(([t,c,v,dx,dy,an])=>
    txt(s,{x:mapX(c)+dx,y:mapY(v)+dy,'font-size':8.5,'font-weight':800,fill:PALM.TXT,'text-anchor':an,
      style:`paint-order:stroke;stroke:${PALM.HALO};stroke-width:3.2px;animation-delay:1s`,
      class:'fade'},t));
  // легенда классов
  NAMES.forEach((n,k)=>{
    const lx=X0+6+k*172,ly=312;
    el(s,'circle',{cx:lx,cy:ly-3,r:5,fill:COL[k],class:'pop',style:`animation-delay:${1.1+k*.05}s`});
    txt(s,{x:lx+10,y:ly,'font-size':8.5,'font-weight':600,fill:PALM.LAB,
      class:'fade',style:`animation-delay:${1.1+k*.05}s`},n);
  });
  // легенда размера
  [[1.86,'1.9'],[3.46,'3.5'],[5.05,'5.1']].forEach(([m,l],k)=>{
    const lx=X1-104+k*46,ly=286;
    el(s,'circle',{cx:lx,cy:ly-4,r:rad(m),fill:'none',stroke:PALM.FAINT,'stroke-width':1,
      class:'pop',style:`animation-delay:${1.3+k*.05}s`});
    txt(s,{x:lx,y:ly+14,'font-size':7.5,'font-weight':600,fill:PALM.FAINT,'text-anchor':'middle',
      class:'fade',style:`animation-delay:${1.3+k*.05}s`},l);
  });
  txt(s,{x:X1-130,y:282,'font-size':7.5,'font-weight':600,fill:PALM.FAINT,'text-anchor':'end',
    class:'fade',style:'animation-delay:1.3s'},'РАЗМЕР = МЛН ПАРАМЕТРОВ');
  txt(s,{x:410,y:base+34,'font-size':8,'font-weight':600,fill:PALM.LAB,'text-anchor':'middle',
    'letter-spacing':'.06em',class:'fade'},'ЦЕНА: L × N — ПРИМЕНЕНИЙ СЛОЯ ЗА ПРЯМОЙ ПРОХОД (ЛОГ)');
  txt(s,{x:30,y:mapY(0.945),'font-size':7.5,'font-weight':600,fill:PALM.FAINT,
    transform:`rotate(-90 30 ${mapY(0.945)})`,'text-anchor':'middle','letter-spacing':'.08em',
    class:'fade'},'ЛУЧШЕ ↑');
});
})();
