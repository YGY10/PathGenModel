"""Compare matched urban runs only after verifying common protocol and test IDs."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.build_urban_road_pairs import write


def compare(first,second,output):
    first,second,output=Path(first),Path(second),Path(output)
    p=[json.loads((d/'provenance.json').read_text()) for d in (first,second)]
    for key in ('config','seed','new_val','old_train','old_val','init_sha256','source_hashes'):
        if p[0][key]!=p[1][key]:raise ValueError(f'Runs are not matched: {key}')
    if {p[0]['condition'],p[1]['condition']}!={'paired','guide_follows_road'}:raise ValueError('Need one run per condition')
    with np.load(first/'test_predictions.npz') as a,np.load(second/'test_predictions.npz') as b:
        np.testing.assert_array_equal(a['ids'],b['ids'])
        np.testing.assert_allclose(a['before'],b['before'],rtol=1e-6,atol=1e-5)
    result={json.loads((d/'summary.json').read_text())['condition']:json.loads((d/'summary.json').read_text()) for d in (first,second)}
    output.mkdir(parents=True,exist_ok=False);write(output/'comparison.json',result)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(14,5),layout='constrained')
    for ax,key,title in zip(axes,('ade_valid_m','road_response_gain','guide_output_spread_m'),('Held-out ADE (m)','Road response gain (ideal 1)','Guide-induced output spread (m)')):
        names=list(result);values=[result[n]['selected'][key] for n in names]
        if any(v is None for v in values):
            ax.text(.5,.5,'Metric unavailable: inspect coverage',ha='center',transform=ax.transAxes)
        else:ax.bar(names,values,color=['#2677bf','#db8751'])
        ax.set_title(title);ax.tick_params(axis='x',rotation=12);ax.grid(axis='y',alpha=.2)
    fig.savefig(output/'comparison.png',dpi=140);plt.close(fig)
    print(json.dumps({k:dict(best_epoch=v['best_epoch'],ADE=v['selected']['ade_valid_m'],response=v['selected']['road_response_gain'],old_ADE=v['old_selected']['ade_valid_m'],passes=v['passes_registered_criteria']) for k,v in result.items()},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--paired',required=True,type=Path);p.add_argument('--control',required=True,type=Path);p.add_argument('--output-dir',required=True,type=Path)
    a=p.parse_args();compare(a.paired,a.control,a.output_dir)
