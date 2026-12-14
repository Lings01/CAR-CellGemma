from pathlib import Path
import csv,numpy as np
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
D=Path(__file__).resolve().parent
def read(p):
 with open(p) as f:return list(csv.DictReader(f))
def emit(name,rows):
 with open(D/name,'w') as f:
  out=csv.DictWriter(f,fieldnames=list(rows[0]));out.writeheader();out.writerows(rows)
src=D/'reference_scores.csv'
p=sorted(D.glob('profile_*.csv'));assert len(p)==12
mods=['stem_memory','cytotoxicity','exhaustion','nk_like_dysfunction','proliferation','glycolysis','oxphos_mito','ifn_response']
if not src.exists():
 old=read(D.parents[1]/'data_v31/fig4_insilico_screen_v31.csv')
 emit('reference_scores.csv',[{'class':q['bio_class'],'panel_index':i+1,**{m:q['prog_raw_'+m] for m in mods}} for i,q in enumerate(old)])
R=read(src)
def score(rows):
 assert [int(r['panel_index']) for r in rows]==list(range(1,37))
 assert [r['class'] for r in rows]==[r['class'] for r in R]
 assert all('Enhancer' in r['class'] for r in rows[:24]) and all('Control' in r['class'] for r in rows[24:32])
 raw=np.array([[float(r[k]) for k in mods] for r in rows])
 return np.column_stack([raw[:32,4:7].sum(1),raw[:32,7],raw[:32,0]-raw[:32,2]])
def diff(z):
 return np.median(z[:24],axis=0)-np.median(z[24:],axis=0)
ref=score(R);co=[];stats=[]
for f in p:
 t=read(f);c=t[0]['cohort'];pr=t[0]['product']
 co.append(c);z=score(t)
 for j,lab in enumerate(['metabolic_proliferation','interferon','memory_exhaustion']):
  stats.append(dict(cohort=c,product=pr,candidates=int(t[0]['n_candidates']),metric=lab,median_candidate=np.median(z[:24,j]),median_control=np.median(z[24:,j]),contrast=diff(z)[j],original_contrast=diff(ref)[j],rank_rho=spearmanr(ref[:,j],z[:,j]).statistic,rank_candidates=spearmanr(ref[:24,j],z[:24,j]).statistic))
emit('product_contrasts.csv',stats)
cl=np.array([q['contrast'] for q in stats]).reshape(12,3);refdiff=diff(ref)
corr=np.array([[q['rank_rho'],q['rank_candidates']] for q in stats]).reshape(12,3,2)
sm=[]
for j,key in enumerate(['metabolic_proliferation','interferon','memory_exhaustion']):
 z=cl[:,j]
 groups=np.array([np.mean(z[np.array(co)==c]) for c in sorted(set(co))])
 sm.append(dict(metric=key,n=len(z),reference=refdiff[j],replication_median=np.median(z),q1=np.quantile(z,.25),q3=np.quantile(z,.75),min=z.min(),max=z.max(),same_sign_products=int(sum(z*refdiff[j]>0)),same_sign_groups=int(sum(groups*refdiff[j]>0)),median_rho=np.median(corr[:,j,0]),rho_low=np.min(corr[:,j,0]),rho_high=np.max(corr[:,j,0]),median_rho_candidates=np.median(corr[:,j,1])))
emit('product_summary.csv',sm)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7.8,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,'axes.edgecolor':'#546472','text.color':'#182e41','ytick.major.size':0,'xtick.major.size':2.7,'pdf.fonttype':42,'ps.fonttype':42})
fig=plt.figure(figsize=(180/25.4,138/25.4))
titles=['Metabolic–proliferative','Interferon response','Memory − exhaustion']
cc=['#126C87','#B65328','#614E89'];ys=11-np.arange(12)
for i,label in enumerate(['Candidate and control score differences','Agreement with the original ranking']):
 fig.text(.024,.953-i*.48,'ab'[i],weight='bold',size=11)
 fig.text(.063,.953-i*.48,label,weight='bold',size=9.4)
 for j in range(3):
  a=fig.add_axes([.202+j*.27,.617-i*.478,.227,.256])
  a.set_title(titles[j],fontsize=7.7,pad=6,weight='bold')
  a.set_ylim(-.8,11.8);a.set_yticks([10,7,4,1],labels=[co[ii] for ii in (0,3,6,9)] if j==0 else ['']*4)
  for u in [2.5,5.5,8.5]:a.axhline(u,color='#d3dde4',lw=.55)
  a.axvline(0,color='#8c9aa8',lw=.8,ls=':')
  if i==0:
   h=max(abs(np.r_[cl[:,j],refdiff[j]]))*1.22
   a.set_xlim(-h,h)
   a.axvline(refdiff[j],color='#263849',lw=1,ls=(0,(4,2)))
   a.hlines(ys,0,cl[:,j],color=cc[j],lw=.9)
   a.scatter(cl[:,j],ys,s=20,edgecolor='white',lw=.4,color=cc[j],zorder=4)
   a.set_xlabel('Median difference')
  else:
   a.set_xlim(-1.03,1.05);a.set_xticks([-1,-.5,0,.5,1],['−1','−0.5','0','0.5','1'])
   a.hlines(ys,corr[:,j,0],corr[:,j,1],color='#95a5b2',lw=.9)
   a.scatter(corr[:,j,0],ys,s=20,color=cc[j],edgecolor='white',lw=.35,zorder=3)
   a.scatter(corr[:,j,1],ys,s=18,marker='s',edgecolor='#263849',lw=.85,facecolor='white',zorder=2)
   a.set_xlabel('Spearman correlation')
fig.text(.202,.513,'Each row is one product. The dashed line marks the original screen.',fontsize=7.6)
fig.text(.202,.026,'Circles, all 32 edits. Open squares, the 24 candidate edits only.',fontsize=7.6)
for ext in ('pdf','png'):fig.savefig(D/f'Product_stability.{ext}',dpi=350)
