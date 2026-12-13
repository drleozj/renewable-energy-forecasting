"""Extract report numbers from completed T13 tables; performs no inference."""
from pathlib import Path
import hashlib
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[7]
A = ROOT / 'revision/results/p2/analysis'
NEW = ['chronos2', 'tirex', 'moirai-small', 'moirai-base']


def main():
    frames = {}
    def read(name):
        frames[name] = pd.read_csv(A / name)
        return frames[name]
    p = read('point_summary.csv')
    s = read('point_seed.csv')
    dm = read('point_dm.csv')
    q = read('gefcom_track_summary.csv')
    scale = read('scale_point_seed.csv')
    result = dict(
        point_all_mean_positive=int((p.skill_mean > 0).sum()), point_mean_cells=len(p),
        point_all_seed_positive=int((s.skill > 0).sum()), point_seed_cells=len(s),
        per_model={},
        point_by_series=p.groupby('series').skill_mean.agg(['min', 'max']).reset_index().to_dict('records'),
        new_probability=q[q.model.isin(NEW)].to_dict('records'),
        mechanisms=read('mechanism_pattern_status.csv').to_dict('records'),
        mechanisms_exclude_load=read('mechanism_exclude_load_pattern_status.csv').to_dict('records'),
        e4_crossings=read('e4_crossings.csv').to_dict('records'),
        new_point=p[p.model.isin(NEW)].to_dict('records'),
        new_australia=read('cross_continent_summary.csv').query('model in @NEW').to_dict('records'),
    )
    for model in NEW:
        g = p[p.model == model]
        d = dm[(dm.model == model) & (dm.status == 'available')]
        result['per_model'][model] = dict(
            positive_mean_point=int((g.skill_mean > 0).sum()),
            skill_min=float(g.skill_mean.min()), skill_max=float(g.skill_mean.max()),
            positive_probability_tracks=int((q[q.model == model].pinball_skill_mean > 0).sum()),
            dm_primary={scope: dict(rows=len(v), better=int((v.significant_direction == 'model_better').sum()),
                                    worse=int((v.significant_direction == 'reference_better').sum()),
                                    not_rejected=int((v.significant_direction == 'not_rejected').sum()))
                        for scope, v in d[d.reference_scope != 'best_original_mean_single_run_RMSE_sensitivity'].groupby('reference_scope')})
    mo = scale[scale.family == 'MOIRAI']
    result['moirai_scale'] = dict(
        seed_cells=len(mo), base_better=int((mo.delta_skill_base_minus_small > 0).sum()),
        base_significantly_better=int((mo.significant_direction == 'model_better').sum()),
        base_significantly_worse=int((mo.significant_direction == 'reference_better').sum()),
        cell_means=mo.groupby(['series', 'year'])[['delta_skill_base_minus_small', 'relative_rmse_change']].mean().reset_index().to_dict('records'))
    for name in ['scale_point_summary.csv', 'scale_probability_summary.csv', 'postrelease_seed.csv',
                 'postrelease_rankings.csv', 'e4_length_summary.csv']:
        result[name[:-4]] = read(name).to_dict('records')
    result['source_sha256'] = {name: hashlib.sha256((A / name).read_bytes()).hexdigest() for name in frames}
    target = A / 'report_numbers.json'
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str) + '\n', encoding='utf-8')
    print(target)


if __name__ == '__main__':
    main()
