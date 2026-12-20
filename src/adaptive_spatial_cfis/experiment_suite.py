"""Multi-dataset runner and strict imports of externally produced predictions."""
from copy import deepcopy
from pathlib import Path
import json
import numpy as np
import yaml
from .audit import new_run,write_json
from .config import load_config
from .data import read_manifest,parse_timestamp,file_sha256
from .dataset import prepare_manifest,protect_raw_output,load_frame
from .pipeline import run_training
from .experiment_report import (METHOD,PERSISTENCE,read_rows,write_rows,collect_run,
    export_comparison,typed_metrics,dataset_description)
from .evaluation.experiment_metrics import image_metrics


def import_external_predictions(path, *, method, frames, expected, color_policy):
    """Strict same-target comparison; external causality/training remain unverified.

    One CSV represents exactly ONE complete protocol, with the same cutoffs and
    horizons as our measurements. Missing/duplicate/misaligned cells are errors.
    Predictions must be raw .npy arrays with declared scale and SHA256.
    """
    if not method or method in (METHOD,PERSISTENCE):
        raise ValueError('external method needs a distinct non-reserved name')
    path = Path(path)
    rows = read_rows(path)
    required = {'protocol','cutoff','target_timestamp','horizon','image_id','prediction_path','sha256','scale'}
    if not rows or any(not required <= set(row) for row in rows):
        raise ValueError('external prediction CSV missing required columns/rows')
    protocols = {r['protocol'] for r in rows}
    if len(protocols) != 1:
        raise ValueError('one external CSV must contain exactly one protocol')
    protocol = next(iter(protocols))
    def key(r):
        return (r['protocol'],parse_timestamp(r['cutoff']),parse_timestamp(r['target_timestamp']),int(r['horizon']))
    wanted = {key(r):r for r in expected if r['method'] == METHOD and r['protocol'] == protocol}
    keys = [key(r) for r in rows]
    if len(set(keys)) != len(keys) or set(keys) != set(wanted):
        raise ValueError('external predictions must match ALL requested cutoffs/targets/horizons with no duplicates')
    lookup = {f.timestamp:i for i,f in enumerate(frames)}
    output = []
    for row,cell in zip(rows,keys):
        reference = wanted[cell]
        _,cutoff,target_time,horizon = cell
        if cutoff >= target_time or row['image_id'] != reference['image_id']:
            raise ValueError('external target/image alignment mismatch')
        prediction_path = (path.parent/row['prediction_path']).resolve()
        if prediction_path.suffix.lower() != '.npy' or not row['sha256'] or file_sha256(prediction_path) != row['sha256']:
            raise ValueError('external predictions require raw NPY and matching SHA256')
        scale = float(row['scale'])
        if scale not in (1,255):
            raise ValueError('external scale must be 1 or 255')
        prediction = np.load(prediction_path,allow_pickle=False).astype(np.float64)/scale
        index = lookup[target_time]
        # RGB conversion is the same explicit Eq.(20) used by our model.
        from .preprocessing import rgb_to_gray
        target = rgb_to_gray(load_frame(frames[index],color_policy=color_policy)[1])/255
        previous = rgb_to_gray(load_frame(frames[index-1],color_policy=color_policy)[1])/255
        result = {k:v for k,v in reference.items() if k in
            ('dataset','protocol','cutoff','target_timestamp','horizon','image_id','frame_offset','lead_minutes','origin_index','target_sha256')}
        result.update(method=method,value_origin='measured_external_prediction',
            external_causality='unverified',external_prediction_sha256=row['sha256'],
            **image_metrics(target,prediction,previous=previous))
        output.append(result)
    return output


def cost_rows(run, dataset):
    run = Path(run)
    training = json.loads((run/'training_summary.json').read_text(encoding='utf-8'))
    rows = []
    for folder,protocol in [('online','online_observed'),('recursive','recursive_predicted')]:
        metrics = typed_metrics(read_rows(run/folder/'metrics.csv'))
        rows.append(dict(dataset=dataset,method=METHOD,protocol=protocol,value_origin='measured',
            training_frames=training['training_frames'],evaluated_frames=len(metrics),
            training_seconds=training['training_seconds'],training_hours=training['training_seconds']/3600,
            structure_seconds_including_io=training['stage_timings']['structure_seconds_including_io'],
            coefficient_seconds_including_io=training['stage_timings']['coefficient_seconds_including_io'],
            inference_seconds=sum(r['inference_seconds'] for r in metrics),
            adaptation_seconds=sum(r['adaptation_seconds'] for r in metrics),
            clone_seconds=sum(r['clone_seconds'] for r in metrics),
            target_read_seconds=sum(r['target_read_seconds'] for r in metrics),
            rules_after_training=training['rule_count'],rules_used_min=min(r['rule_count'] for r in metrics),
            rules_used_max=max(r['rule_count'] for r in metrics),
            rules_used_mean=float(np.mean([r['rule_count'] for r in metrics])),
            added=sum(r['added'] for r in metrics),merged=sum(r['merged'] for r in metrics),
            dropped_old=sum(r['dropped_old'] for r in metrics),dropped_new=sum(r['dropped_new'] for r in metrics),
            evicted=sum(r['evicted'] for r in metrics),
            timing_scope='train includes IO/hash; prediction/adaptation excludes scoring/exports; clone separate; not full paper runtime',
            paper_runtime_comparable=False))
    origins = read_rows(run/'rolling_recursive/origin_timings.csv')
    rows.append(dict(dataset=dataset,method=METHOD,protocol='recursive_rolling_observed_origins',
        value_origin='measured',origin_count=len(origins),
        forecast_seconds=sum(float(r['forecast_seconds']) for r in origins),
        mean_forecast_seconds_per_origin=float(np.mean([float(r['forecast_seconds']) for r in origins])),
        observed_context_seconds=sum(float(r['observed_context_seconds']) for r in origins),
        timing_scope='forecast includes clone and recursive adaptation; excludes scoring/export; observed context separate',
        paper_runtime_comparable=False))
    return rows


def run_suite(suite_path, *, root, output=None):
    root = Path(root).resolve()
    suite_path = Path(suite_path).resolve()
    suite = yaml.safe_load(suite_path.read_text(encoding='utf-8'))
    if not isinstance(suite,dict) or set(suite)-{'model_config','horizon','origin_stride','datasets','output'}:
        raise ValueError('invalid experiment suite keys')
    datasets = suite.get('datasets')
    if not isinstance(datasets,list) or not datasets:
        raise ValueError('suite needs at least one dataset')
    identifiers = [d.get('id') for d in datasets]
    if any(not isinstance(i,str) or not i or not i.replace('_','').replace('-','').isalnum() for i in identifiers) or len(set(identifiers)) != len(identifiers):
        raise ValueError('unique dataset ids with letters/digits/underscore/hyphen required')
    resolve = lambda p:(suite_path.parent/str(p)).resolve()
    config = load_config(resolve(suite.get('model_config','variant.yaml')))
    horizon = suite.get('horizon',config['forecast']['horizon'])
    stride = suite.get('origin_stride',horizon)
    if type(horizon) is not int or horizon < 1 or type(stride) is not int or stride < 1:
        raise ValueError('positive integer horizon and stride required')
    output = Path(output) if output else resolve(suite.get('output','../outputs/experiments'))
    protect_raw_output(output)
    run = new_run(output,'experiment_suite')
    (run/'suite.yaml').write_bytes(suite_path.read_bytes())
    write_json(run/'suite_source.json',dict(path=str(suite_path),sha256=file_sha256(suite_path),
        paths_resolved_relative_to_original_suite=str(suite_path.parent),paper_parity=False))
    all_rows,costs,paths,externals,dataset_hashes,descriptions = [],[],{},[],{},[]
    for dataset in datasets:
        if set(dataset)-{'id','manifest','images','start_time','interval_minutes','region','external_predictions'}:
            raise ValueError(f'unknown dataset keys: {dataset["id"]}')
        identifier = dataset['id']
        print(f'\nDATASET: {identifier}',flush=True)
        cfg = deepcopy(config)
        cfg['forecast']['horizon'] = horizon
        if bool(dataset.get('manifest')) == bool(dataset.get('images')):
            raise ValueError('each dataset needs exactly one manifest or images folder')
        if dataset.get('manifest'):
            manifest = resolve(dataset['manifest'])
        else:
            seconds = float(dataset['interval_minutes'])*60
            if not np.isfinite(seconds) or seconds < 1 or seconds != int(seconds):
                raise ValueError('interval_minutes must give positive integer seconds')
            manifest = prepare_manifest(resolve(dataset['images']),run/f'{identifier}_manifest.csv',
                start_time=dataset['start_time'],interval_seconds=int(seconds),region=dataset.get('region',identifier))
        frames = read_manifest(manifest)
        dataset_hashes[identifier] = {f.sha256 for f in frames}
        deltas = {(b.timestamp-a.timestamp).total_seconds() for a,b in zip(frames,frames[1:])}
        if len(deltas) != 1 or next(iter(deltas)) < 1 or next(iter(deltas)) != int(next(iter(deltas))):
            raise ValueError('dataset manifest must have one positive integer cadence')
        cfg['data']['interval_seconds'] = int(next(iter(deltas)))
        measured_run = run_training(cfg,manifest,run,root=root,evaluate=True,origin_stride=stride,
                                   run_directory=run/identifier)
        paths[identifier] = str(measured_run.resolve())
        measured = collect_run(measured_run,identifier)
        for entry in dataset.get('external_predictions',[]):
            if set(entry) != {'method','csv'}:
                raise ValueError('external_predictions entries require method and csv')
            external_path = resolve(entry['csv'])
            extra = import_external_predictions(external_path,method=entry['method'],frames=frames,
                expected=measured,color_policy=cfg['data']['color_policy'])
            keys = {(r['method'],r['protocol'],r['cutoff'],r['horizon']) for r in measured}
            if any((r['method'],r['protocol'],r['cutoff'],r['horizon']) in keys for r in extra):
                raise ValueError('duplicate external method/protocol measurements')
            measured.extend(extra)
            externals.append(dict(dataset=identifier,method=entry['method'],csv=str(external_path),
                sha256=file_sha256(external_path),causality_and_training='unverified'))
        all_rows.extend(measured)
        costs.extend(cost_rows(measured_run,identifier))
        descriptions.append(dataset_description(measured_run,identifier))
    names = list(dataset_hashes)
    overlap = [dict(dataset_a=a,dataset_b=b,shared_image_hashes=len(dataset_hashes[a]&dataset_hashes[b]))
        for i,a in enumerate(names) for b in names[i+1:] if dataset_hashes[a]&dataset_hashes[b]]
    blocker = 'datasets share source image checksums; cannot treat duplicated sequences as independent datasets' if overlap else None
    write_json(run/'dataset_overlap.json',dict(overlaps=overlap,
        interpretation='No shared hash does not prove statistical independence; select independent sequences/regions.'))
    export_comparison(run,all_rows,root=root,run_paths=paths,independence_blocker=blocker)
    write_rows(run/'measured_cost.csv',costs)
    write_rows(run/'dataset_summary.csv',descriptions)
    write_json(run/'external_sources.json',externals)
    write_json(run/'run_index.json',dict(datasets=paths,horizon=horizon,origin_stride=stride,
        dataset_count=len(paths),paper_parity=False,original_dataset_verified=False))
    stats_path = run/'statistics.json'
    statistics = json.loads(stats_path.read_text(encoding='utf-8'))
    statistics.append(dict(metric='runtime',status='not_available',
        reason='matching measured whole-pipeline runtime from multiple methods is missing; paper timings are not mixed into ANOVA'))
    write_json(stats_path,statistics)
    (run/'report.md').write_text((run/'report.md').read_text(encoding='utf-8')+
        '\nmeasured_cost.csv chứa thời gian từng giai đoạn và số luật. Không cộng cả online và recursive thành một runtime bài báo.\n',encoding='utf-8')
    (Path(output)/'latest_experiment.txt').write_text(str(run.resolve())+'\n',encoding='utf-8')
    return run
