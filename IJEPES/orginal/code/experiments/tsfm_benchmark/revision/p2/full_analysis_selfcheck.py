"""Small deterministic checks of analysis decisions, never forecast simulation.

Synthetic values test aggregation/decision code only. No synthetic forecast or
statistical result is written as experimental evidence; only a check receipt.
"""
import json
from datetime import datetime, timezone
from unittest.mock import patch

import full_analysis as analysis
from full_analysis_io import *


def main():
    passed = []
    stochastic = pd.DataFrame([dict(model="moirai-small", seed=s, series="test", value=v)
                               for s, v in zip(SEEDS, [1., 2., 3., 4., 5.])])
    deterministic = pd.DataFrame([dict(model="chronos2", seed=42, series="test", value=7.)])
    result = analysis.summarize_seed(pd.concat([stochastic, deterministic]), ["model", "series"], ["value"])
    r = result.set_index("model")
    assert r.loc["moirai-small", "value_mean"] == 3
    np.testing.assert_allclose(r.loc["moirai-small", "value_sd"], np.sqrt(2.5))
    assert np.isnan(r.loc["chronos2", "value_sd"]) and r.loc["chronos2", "n_seeds"] == 1
    passed.append("five-seed sample SD; Chronos-2 fixed-head single run has no SD")
    for invalid in (stochastic.iloc[:-1], pd.concat([stochastic, stochastic.iloc[[0]]])):
        try:
            analysis.summarize_seed(invalid, ["model", "series"], ["value"])
        except ValueError:
            pass
        else:
            raise AssertionError("Incomplete/duplicated seed grid was accepted")
    passed.append("missing and duplicated sampling seeds rejected")
    row = analysis.dm_row(np.zeros((50, 24)), np.zeros((50, 24)))
    assert row["dm_p"] == 1 and row["significant_direction"] == "not_rejected"
    passed.append("identical-error DM explicitly non-rejection, not equivalence")
    captured = {}
    def collect(frame, name):
        captured[name] = frame.copy()
    for head_value, sample_value, expected in ((.2, -.1, "supported"), (-.2, .1, "not_supported")):
        tracks = pd.DataFrame([dict(model=m, track=t, n_seeds=len(seeds(m)), pinball_skill_mean=sample_value if m in SAMPLING else head_value, pinball_skill_sd=0.1 if m in SAMPLING else np.nan)
                               for m in MODELS for t in ZONES])
        zones = pd.DataFrame([dict(model=m, track=t, zone=z, pinball_skill=sample_value if m in SAMPLING else head_value)
                              for m in MODELS for t, zs in ZONES.items() for z in zs])
        with patch.object(analysis, "atomic_csv", collect):
            status = analysis.mechanism_tables(tracks, zones)
        assert set(status.status) == {expected}
        assert set(status.total_pair_track_contrasts) == {80, 16}
        moirai = captured["mechanism_checkpoint_track.csv"].query("model == 'moirai-small'")
        assert set(moirai.sampling_distribution) == {"parametric_distribution_mixture_samples"}
        assert len(captured["mechanism_zone_contrasts.csv"]) == 30
        primary_patterns = captured["mechanism_pattern_status.csv"].copy()
        with patch.object(analysis, "atomic_csv", collect):
            excluded = analysis.mechanism_tables(tracks, zones, exclude_load=True)
        assert set(excluded.total_pair_track_contrasts) == {60, 12} and set(excluded.total_tracks) == {3}
        assert len(captured["mechanism_exclude_load_zone_contrasts.csv"]) == 28
        assert "load" not in set(captured["mechanism_exclude_load_checkpoint_track.csv"].track)
        pd.testing.assert_frame_equal(captured["mechanism_pattern_status.csv"], primary_patterns)
    passed.append("mechanism classification and non-Chronos denominator; checkpoint rather than seed units")
    passed.append("exclude-load sensitivity has 60/12 contrasts and 14 zones; primary four-track outputs preserved")
    exposure = analysis.annotate_exposure(pd.DataFrame([dict(model=m, track=t) for m in MODELS for t in ZONES]))
    assert set(exposure.loc[exposure.known_load_training_exposure, "model"]) == {"timesfm25", "moirai-small", "moirai-base"}
    assert exposure.known_load_training_exposure.sum() == 3
    assert exposure.query("model == 'bolt-base'").pretraining_exposure_status.str.startswith("unknown").all()
    passed.append("known load exposure flags only MOIRAI/TimesFM; undisclosed Bolt corpus remains unknown")
    with patch.object(analysis, "atomic_json", lambda value, name: captured.update({name: value})):
        pending = analysis.release_tables(None, None)
    assert pending["analysis"] == "not_run" and "T14" in pending["status"]
    passed.append("missing T14 dates cannot initiate post-release statistics")
    configurations, _ = analysis.release_configurations(OUT / "release_dates_T14_primary.json")
    assert len(configurations) == 4
    assert configurations[0][1]["dates"] == {"chronos2": "2025-10-30", "tirex": "2025-05-29", "moirai-small": "2024-06-14", "moirai-base": "2024-06-14"}
    assert len({analysis.release_output_prefix(v) for _, v in configurations}) == 4
    assert analysis.release_output_prefix(configurations[0][1]) == "postrelease"
    passed.append("T14 source hashes and four date configurations validated; sensitivity prefixes cannot overwrite primary")
    inventory = [dict(model=m, seed=s, job_id=str(j), complete=True, device="cuda:0", prediction_root="revision/results/p2/full/gpu/predictions")
                 for m in NEW for s in seeds(m) for j in range(26)]
    analysis.validate_gpu_cohort(inventory)
    inventory[0]["device"] = "cpu"
    try:
        analysis.validate_gpu_cohort(inventory)
    except ValueError:
        pass
    else:
        raise AssertionError("Mixed CPU/GPU cohort accepted")
    passed.append("all-four-model 312-job GPU cohort required; one mixed CPU job rejected")
    receipt = dict(status="passed", timestamp=datetime.now(timezone.utc).isoformat(), checks=passed,
                   scope="synthetic helper checks only; no full forecast statistics produced",
                   code_sha256={relative(Path(analysis.__file__)): sha256(Path(analysis.__file__)),
                                relative(Path(__file__)): sha256(Path(__file__))})
    atomic_json(receipt, "selfcheck_receipt.json")
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
