from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
import numpy as np,json
db=json.loads(Path('real23/zones.json').read_text())
colors=['#643746','#e4aa59','#359b92']
ink='#f2f6fc'; soft='#abc1d2'; bg='#101923'; grid='#819aab'; white='#f6fafc'; azure='#a5d4fb'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.color':ink,'axes.labelcolor':soft,'xtick.color':soft,'ytick.color':soft})
fig=plt.figure(figsize=(13,8.5),facecolor=bg)
fig.text(.065,.946,'SWOOSH  /  ВИРТУАЛЬНЫЕ КАМЕРЫ 2+2',fontsize=11,color='#83d8c9',fontweight='bold')
fig.text(.065,.885,'Что видят камеры у сетки',fontsize=31,fontweight='bold')
fig.text(.065,.842,'Вид сверху. Мяч на высоте 50 см; сетка в центре, объективы ниже ленты.',fontsize=12,color=soft)
ax=fig.add_axes([.09,.255,.29,.525]); zoom=fig.add_axes([.475,.255,.465,.525])
def draw(a,m,full=False):
 a.set_facecolor(bg)
 extent=[m['y0'],m['y1'],m['x0'],m['x1']]
 a.imshow(np.array(m['data']).reshape(m['NX'],m['NY']),extent=extent,origin='lower',interpolation='nearest',cmap=ListedColormap(colors),norm=BoundaryNorm([-.5,.5,1.5,2.5],3),aspect='auto')
 a.axhline(0,color=white,lw=2.2,alpha=.94)
 a.grid(alpha=.22,color=white,lw=.55)
 if full:
  for xx in [-6.95,6.95]: a.axhline(xx,lw=.75,color=white,alpha=.6)
  a.plot([0,0],[0,6.95],lw=.65,color=white,alpha=.6);a.plot([0,0],[-6.95,0],lw=.65,color=white,alpha=.6)
  a.set_xticks([-5,-2.5,0,2.5,5]);a.set_yticks([-10,-5,0,5,10])
  a.add_patch(Rectangle((-2.7,-1.6),5.4,3.2,fill=False,edgecolor=white,lw=1.5,ls='--'))
 else:
  a.set_xticks([-2,-1,0,1,2]);a.set_yticks([-1.5,-1,-.5,0,.5,1,1.5])
 a.add_patch(Rectangle((-.14,-(.23 if full else .047)),.28,.46 if full else .094,facecolor='#111920',edgecolor='#d8edf8',lw=1.2,zorder=6))
 for t in a.spines.values(): t.set_edgecolor('#7b95a6');t.set_linewidth(.85)
 a.set_xlabel('Поперёк корта, м',labelpad=7)
 a.set_ylabel('От сетки в глубину, м',labelpad=7)
draw(ax,db['map'][0],True);draw(zoom,db['map'][1])
ax.set_title('Весь корт',loc='left',pad=10,fontsize=15,fontweight='bold')
zoom.set_title('Увеличение: эпизод №12 на 03:16',loc='left',pad=10,fontsize=15,fontweight='bold')
def label(ax,coords,name,color=white):
 ax.annotate(name,coords,va='center',ha='center',color=color,fontsize=9,fontweight='bold',
  bbox=dict(boxstyle='round,pad=.3',facecolor=bg,alpha=.87,edgecolor='none'),zorder=11)
label(ax,(0,8.9),'ДАЛЬНЯЯ ПОЛОВИНА');label(ax,(0,-8.9),'БЛИЖНЯЯ ПОЛОВИНА')
label(zoom,(-1.64,.08),'СЕТКА')
mark=[p for p in db['trace'] if 196.02<=p['t']<=196.08]
zoom.plot([p['y'] for p in mark],[p['x'] for p in mark],color=white,lw=1.4,ls=':',alpha=.92,zorder=8)
for p in mark:
 vis=bool(p['visible']);zoom.scatter(p['y'],p['x'],s=63 if vis else 51,facecolors=white if vis else '#e7829e',edgecolors='#232732',linewidths=1.15,zorder=10)
def note(pt,where,text):
 p=next(x for x in mark if x['t']==pt)
 zoom.annotate(text,xy=(p['y'],p['x']),xytext=where,
  textcoords='data',fontsize=11,color=ink,va='center',ha='center',
  arrowprops=dict(arrowstyle='-',lw=1.1,color=white,shrinkB=7),zorder=14,
  bbox=dict(boxstyle='round,pad=.36',facecolor=bg,alpha=.94,edgecolor='#507184'))
note(196.02,(1.59,1.04),'03:16.02\nвидит П2')
note(196.06,(-.09,-.65),'03:16.04–.06\nне видит ни одна')
note(196.08,(1.57,-1.06),'03:16.08\nвидит Л2')
fig.text(.065,.16,'Сколько камер пары видят мяч:',fontsize=11,color=soft)
for x,col,lab in zip([.32,.49,.63],colors,['ни одной','одна','обе']):
 fig.patches.append(Rectangle((x,.156),.018,.021,transform=fig.transFigure,facecolor=col,edgecolor='none'))
 fig.text(x+.024,.159,lab,fontsize=11,color=ink)
fig.text(.065,.103,'Модель: камеры на 76 см, разворот ±25°, обзор каждой 110° × 90°. Только оптика, без перекрытий.',fontsize=10,color=soft)
fig.text(.065,.071,'Точки №12 взяты из реконструкции Panasonic + GoPro (высота 41–57 см). Пунктир не доказывает перелёт.',fontsize=10,color=soft)
fig.savefig('SWOOSH-camera-coverage-net.png',dpi=180,facecolor=bg)
