#!/usr/bin/env python3
"""Verify released scientific files and recompute reported ranking metrics."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]


def main():
    inventory = json.loads((ROOT/'data/contents.json').read_text())
    for item in inventory:
        path=ROOT/item['file']
        assert path.is_file(),item['file']
        assert hashlib.sha256(path.read_bytes()).hexdigest()==item['sha256'],item['file']
    count=0
    for path in sorted((ROOT/'results').rglob('predictions.parquet')):
        metric_path=path.with_name('metrics.csv')
        if not metric_path.exists():continue
        frame=pd.read_parquet(path)
        metrics=pd.read_csv(metric_path)
        if 'label' not in frame:continue
        y=frame.label.to_numpy(dtype=int)
        for row in metrics.itertuples(index=False):
            model={'GraphCliff-Regression':'graphcliff_regression',
                   'GraphCliff-Direct':'graphcliff_direct'}.get(row.model,row.model)
            if model not in frame.columns:continue
            score=frame[model].to_numpy(dtype=float)
            ap=average_precision_score(y,score)
            auc=roc_auc_score(y,score)
            assert np.isclose(ap,row.average_precision,atol=1e-12), (str(path.relative_to(ROOT)),model,'AP')
            assert np.isclose(auc,row.roc_auc,atol=1e-12), (str(path.relative_to(ROOT)),model,'AUC')
            count+=1
    expected=pd.read_csv(ROOT/'results/graphcliff_summary/unified_run_metrics.csv')
    for row in expected.itertuples(index=False):
        rid=f'chemistry/fold{row.fold}_seed{row.seed}' if row.dataset=='chemistry' else f'temporal/seed{row.seed}'
        directory='cei' if row.model=='CEI' else 'graphcliff'
        score={'CEI':'pair_edit_logodds','GraphCliff-Direct':'graphcliff_direct',
               'GraphCliff-Regression':'graphcliff_regression'}[row.model]
        frame=pd.read_parquet(ROOT/f'results/{directory}/{rid}/predictions.parquet')
        assert np.isclose(average_precision_score(frame.label,frame[score]),row.average_precision,atol=1e-12)
    external=pd.read_parquet(ROOT/'results/graphcliff_summary/bindingdb_graphcliff_predictions.parquet')
    for row in pd.read_csv(ROOT/'results/graphcliff_summary/bindingdb_metrics.csv').itertuples(index=False):
        assert np.isclose(average_precision_score(external.label,external[row.model]),row.average_precision,atol=1e-12)
    keys=['chem_key','endpoint','target_a','target_b','fold']
    for source,dest,predcol,outcol in [
        ('cei','bindingdb_cei','pair_edit_logodds','relational_logodds'),
        ('original_direct','bindingdb_cei','direct_symmetric_full','old_direct'),
        ('previous','bindingdb_previous','pair_edit_logodds','relational_logodds')]:
        parts=[]
        for fold in range(5):
            part=pd.read_parquet(ROOT/f'results/{source}/chemistry/fold{fold}_seed11/predictions.parquet')
            part['fold']=fold;parts.append(part)
        frozen=pd.concat(parts).groupby(keys,as_index=False)[[predcol]].mean()
        saved=pd.read_parquet(ROOT/f'results/{dest}/external_predictions.parquet')
        joined=saved.merge(frozen,on=keys,validate='many_to_one')
        assert len(joined)==len(saved)
        np.testing.assert_array_equal(joined[outcol].to_numpy(),joined[predcol].to_numpy())
    panel=pd.read_parquet(ROOT/'data/processed/panel_benchmark/panel_benchmark.parquet')
    assert panel.groupby('chem_key').fold_chemistry.nunique().eq(1).all()
    assert len(panel)==140003 and panel.chem_key.nunique()==48246
    pairs=pd.read_parquet(ROOT/'results/cycle_audit/same_document_cross_target_pairs.parquet')
    assert len(pairs)==108842
    print(json.dumps({'status':'passed','checksums':len(inventory),'metric_rows':count,
        'unified_runs':len(expected),'bindingdb_models':3,'locked_external_score_sources':'exactly_matched',
        'chemical_fold_assignment':'consistent'}))


if __name__=='__main__':main()
