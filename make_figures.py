"""Reproduce figures from the aggregate experimental results; no model calls."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
ROOT=Path(__file__).resolve().parent
SRC=ROOT/'aggregates'; OUT=ROOT/'figures'; OUT.mkdir(exist_ok=True)
R=['adult_k2','adult_k5','adult_k10','adult_k25','adult_k10_l2']
LABELS=['2','5','10','25','10, ℓ=2']
X=np.arange(len(R))
plt.rcParams.update({'font.size':11,'axes.labelsize':11,'axes.titlesize':12,'legend.fontsize':10,'figure.dpi':120,'savefig.dpi':300,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none'})
def rows(name):
    with (SRC/name).open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def series(name, filter_col, filter_val, value, key='release', order=R):
    selected={r[key]:r for r in rows(name) if r[filter_col]==filter_val}
    assert all(k in selected for k in order), (name,filter_val)
    return np.array([float(selected[k][value])*100 for k in order])
def base(ylabel, labels=LABELS, xlabel='Anonymization configuration (k)',size=(7.4,4.2)):
    fig,ax=plt.subplots(figsize=size)
    ax.set_ylabel(ylabel);ax.set_xlabel(xlabel);ax.set_xticks(np.arange(len(labels)),labels)
    ax.set_axisbelow(True);ax.grid(axis='y',alpha=.22,linewidth=.7)
    ax.set_ylim(bottom=0)
    return fig,ax
def save(fig,name):
    fig.tight_layout(pad=1.2)
    for ext in ('png','svg'):fig.savefig(OUT/f'{name}.{ext}',bbox_inches='tight',facecolor='white')
    plt.close(fig)
def grouped(ax, values, x=X):
    w=.78/len(values)
    for i,(label,vals) in enumerate(values):
        ax.bar(x+(i-(len(values)-1)/2)*w,vals,w,label=label,edgecolor='white',linewidth=.4)
    ax.legend(frameon=False,loc='upper right')
# 1: Separate nominal 1/k from observed group-size-based probabilities.
fig,ax=base('Expected top-1 accuracy (%)')
grouped(ax,[('B2: QIs only',series('b2_aggregate.csv','profile_type','noisy_structured_QI','expected_top1')),('B2: all shared attributes',series('b2_aggregate.csv','profile_type','noisy_structured_all','expected_top1'))])
ax.set_ylim(0,32);save(fig,'01_non_qi_linkage')
# 2: Same downstream evaluator for controlled biography extraction.
fig,ax=base('Expected top-1 accuracy (%)')
grouped(ax,[('B3: rule-based extraction',series('b3_aggregate.csv','profile_type','bio_rule_extracted_all','expected_top1')),('L1: Qwen extraction',series('l1_aggregate.csv','profile_type','bio_llm_extracted_all','expected_top1'))]);ax.set_ylim(0,33);save(fig,'02_biography_linkage')
# 3: Only compare matched 96-candidate sets for L2.
fig,ax=base('Top-1 accuracy (%)',size=(8,4.5))
grouped(ax,[('B2 (expected)',series('l2_aggregate.csv','profile_type','structured','matched_b2_expected_top1')),('L2 structured (observed)',series('l2_aggregate.csv','profile_type','structured','observed_top1')),('L2 biography (observed)',series('l2_aggregate.csv','profile_type','biography','observed_top1'))]);ax.set_ylim(0,24);save(fig,'03_matched_candidate_ranking')
# 4: Sampling coverage is distinct from ranking success.
fig,ax=base('Candidate coverage (%)')
grouped(ax,[('Full compatible pool',series('l2_aggregate.csv','profile_type','structured','full_pool_coverage')),('Sample of up to 96',series('l2_aggregate.csv','profile_type','structured','sampled_coverage'))]);ax.set_ylim(0,120);ax.set_yticks([0,20,40,60,80,100]);save(fig,'04_candidate_coverage')
# 5: Balanced accuracy exposes majority-class collapse; baseline is 50%.
order=['profile_only']+R; labels=['No release']+LABELS
fig,ax=base('Balanced accuracy (%)',labels=labels,xlabel='Release information available to model',size=(8.1,4.4))
grouped(ax,[('L3 structured',series('l3_aggregate.csv','profile_type','structured','balanced_accuracy_all',key='condition',order=order)),('L3 biography',series('l3_aggregate.csv','profile_type','biography','balanced_accuracy_all',key='condition',order=order))],x=np.arange(6));ax.axhline(50,linestyle='--',linewidth=1,label='Majority-class baseline (50%)');ax.legend(frameon=False,loc='upper right');ax.set_ylim(0,100);save(fig,'05_income_balanced_accuracy')
# 6: Structural risk is not inferred LLM success.
fig,ax=base('Records in income-homogeneous classes (%)')
data={r['release']:float(r['row_weighted_homogeneous_fraction'])*100 for r in rows('l3_structural_disclosure.csv')};v=[data[k] for k in R]
bars=ax.bar(X,v,width=.58);ax.bar_label(bars,fmt='%.2f%%',padding=3,fontsize=10);ax.set_ylim(0,17);save(fig,'06_structural_disclosure')
print('Created 6 figures in PNG and SVG formats.')
