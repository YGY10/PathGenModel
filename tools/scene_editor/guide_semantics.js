/* Guide semantics use metres of arc length from the Guide start. */
(function(root){
 'use strict';
 const copy=rows=>rows.map(row=>({...row}));
 function resize(rows,total){
  if(!rows?.length)return [{start_s:0,end_s:total,lane_type:'normal',in_junction:false}];
  const kept=copy(rows).filter(row=>row.start_s<total);
  if(!kept.length)return [{...rows[0],start_s:0,end_s:total}];
  kept.forEach(row=>row.end_s=Math.min(row.end_s,total));
  kept.at(-1).end_s=total;return kept;
 }
 function split(rows,index,station){
  const next=copy(rows),row=next[index];
  if(next.length>=256)throw Error('最多支持256个Guide语义区间');
  if(!row||!Number.isFinite(station)||station<=row.start_s||station>=row.end_s)
   throw Error('分割位置必须在选中区间内部');
  next.splice(index,1,{...row,end_s:station},{...row,start_s:station});return next;
 }
 function boundary(rows,index,station){
  const next=copy(rows);
  if(index<0||index>=next.length-1||!Number.isFinite(station)||station<=next[index].start_s||station>=next[index+1].end_s)
   throw Error('分界位置必须在相邻分界之间，不能产生空区间');
  next[index].end_s=station;next[index+1].start_s=station;return next;
 }
 function merge(rows,index){
  const next=copy(rows);
  if(index<0||index>=next.length-1)throw Error('该区间之后没有可删除的分界');
  next[index].end_s=next[index+1].end_s;next.splice(index+1,1);return next;
 }
 function slice(points,start,end){
  const arc=[0];for(let i=1;i<points.length;i++)arc.push(arc.at(-1)+Math.hypot(points[i][0]-points[i-1][0],points[i][1]-points[i-1][1]));
  function at(s){for(let i=1;i<arc.length;i++)if(arc[i]>=s&&arc[i]>arc[i-1]){const t=(s-arc[i-1])/(arc[i]-arc[i-1]);return points[i].map((v,k)=>points[i-1][k]+t*(v-points[i-1][k]));}return points.at(-1);}
  return [at(start),...points.filter((p,i)=>arc[i]>start&&arc[i]<end),at(end)];
 }
 function color(row){return row.in_junction?(row.lane_type==='split'?'#dc3545':'#2563eb'):(row.lane_type==='split'?'#b744ae':'#e69a17');}
 const api={resize,split,boundary,merge,slice,color};
 if(typeof module!=='undefined'&&module.exports)module.exports=api;else root.GuideSemantics=api;
})(globalThis);
