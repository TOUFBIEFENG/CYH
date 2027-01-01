import csv,numpy as np,sys,json
from pathlib import Path as P
from audit_links import check
from inference import ci
obj=check('classical0',False)
def traj(p):
 with open(p) as f:return {(r['method'],int(r['scene_id']),int(r['traj_id'])):[int(r['S']),int(r['Q'])] for r in csv.DictReader(f)}
new=traj('results/link/classical0/r4_bg2_part4_per_trajectory.csv')
old=traj('archive/rev3/results/bg2/rev3_bg2_part1_per_trajectory.csv')
oldnet=traj('archive/rev3/results/bg2/rev3_bg2_part2_per_trajectory.csv')
ids=sorted(k[1:] for k in new if k[0]=='wiener_net_s0')
for arm in ['A_shared','B']:
 for s,t in ids:
  assert old[arm+'_U_s0',s,t]==new[arm+'_fused_s0',s,t]
  assert oldnet[arm+'_pure_U_s0',s,t]==new[arm+'_net_s0',s,t]
lines=['# Rev4 开发集初筛','', '2026-12-28。复用已开发的轨迹，非独立盲测。本表真实运行 12 臂，每臂 2,240 TB。B、A_shared 为 Rev3 种子 0 权重，重放后融合及纯网均与历史逐轨 S、Q 一致。精确噪声，Stage 15 MRC。net 指无融合仍带输出能量相关 SI-NOMP 门限。fused 按种子 0 预算验证集标定。','', '|方法|四移动 SE_cp|500 双站 SE_cp|四移动首发融合后 NMSE|空行误检率|首发 BLER|','|---|---:|---:|---:|---:|---:|']
for a,v in obj.items():
 lines.append('|{}|{:.5f}|{:.5f}|{:.5f}|{:.2%}|{:.2%}|'.format(a,v['se4'],v['se500'],v['fused_nmse'],v['empty_fp'],v['bler']))
lines+=['','## 补充对照','', '下表把历史 Rev3 5 份 B 纯网逐轨结果与无须监督标定的固定解析接收机配对。解析接收机对所有模型种子共用同一组轨迹输出。区间为配对种子与分层轨迹 Bootstrap，探索性，未校正。']
for region in [range(2,6),[6]]:
 sel=[(s,t) for s,t in ids if s in region]
 x=np.array([[[oldnet[f'B_pure_U_s{i}',s,t] for s,t in sel] for i in range(5)]]+[[[new[a,s,t] for s,t in sel]]*5 for a in ['wiener_net_s0','sparse_net_s0']])
 for a,r in ci(x,np.array([s for s,t in sel]),['B','wiener','sparse']).items():
  lines.append('- {} B 相对 {} 为 {:+.2f}%，95% 区间 [{:+.2f}%, {:+.2f}%]，胜 {}/5。'.format('四移动' if len(region)>1 else '500 双站',a,r['delta'],*r['ci'],r['wins']))
lines+=['','全帧背景与实际数据导频最大复幅差为 {:.4g}。这一检验只覆盖当前完整保护带和整数时延假设。'.format(max(r['pilot_gap_max'] for r in obj.values())), '', '当前不支持 B 超过强传统方法。保留所有负结果，不用本表选择盲测候选。']
P('PILOT.md').write_text('\n'.join(lines),encoding='utf-8')
print('\n'.join(lines))

