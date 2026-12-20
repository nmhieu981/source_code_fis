"""Real dataset -> trained variant -> measured causal forecasts and reports."""
import csv
from dataclasses import asdict
from pathlib import Path
import json
import sys
from time import perf_counter
import numpy as np
from PIL import Image
import yaml
from .audit import new_run, write_json, environment
from .config import require_full_model
from .data import read_manifest, parse_timestamp, file_sha256
from .dataset import chronological_split, iter_observed, load_frame, protect_raw_output
from .evaluation.metrics import evaluate_arrays
from .evaluation.experiment_metrics import image_metrics,pool_rows
from .model import AdaptiveSpatialCFIS
from .variant_plots import comparison_plot, training_and_metric_plots


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        raise ValueError('cannot write an empty measurement table')
    with Path(path).open('w',newline='',encoding='utf-8') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def initialize_variant_run(run, config, root, *, manifest=None):
    root = Path(root)
    (run/'effective_config.yaml').write_text(yaml.safe_dump(config,sort_keys=False),encoding='utf-8')
    run_environment = environment()
    run_environment['timing_scope'] = 'single-machine documented-variant pipeline; timings are wall measurements with scopes in summaries; no benchmark speedup or warmup claim'
    run_environment['memory_scope'] = 'not profiled in this pipeline; bounded image buffers are an implementation choice, not a measured whole-process RAM claim'
    write_json(run/'environment.json',run_environment)
    source = root/'paper/author_source_manifest.json'
    sources = json.loads(source.read_text(encoding='utf-8')) if source.exists() else {'paper_sources': 'unavailable in run root'}
    if source.exists():
        for name in ('primary','reference_27'):
            entry = sources[name]
            if file_sha256(root/entry['path']) != entry['sha256']:
                raise ValueError(f'paper source checksum mismatch: {name}')
    code = Path(__file__).parent
    sources['implementation_hashes'] = {str(p.relative_to(code)):file_sha256(p) for p in sorted(code.rglob('*.py'))}
    sources['fidelity_mode'] = 'documented_variant'
    sources['variant_name'] = config['project']['variant_name']
    if 'picture' in config:
        sources['pfs_sources'] = {str(path):file_sha256(root/path) for path in (
            'docs/paper/ghi_chu_hai_buoi_hop_pfs.md','docs/paper/de_xuat_nang_cap_pfs.md',
            'docs/paper/pfs_v10.md','docs/paper/Hop_buoi_1.mp4','docs/paper/Hop_buoi_2.mp4')
            if (root/path).is_file()}
    if 'picture' in config or config['project']['variant_name'] in ('thesis_integrated_v2','thesis_fwadam_plus_explicit_v3','user_abcd_fwadam_v4','user_abcd_joint_fcm_v5','user_abcd_joint_fcm_signed_v6','user_abcd_thesis_chapter2_v9'):
        supplement_path = root/'paper/supplementary_source_manifest.json'
        if supplement_path.exists():
            supplement = json.loads(supplement_path.read_text(encoding='utf-8'))
            entry = supplement['user_full_thesis']
            if file_sha256(root/entry['path']) != entry['sha256']:
                raise ValueError('full thesis checksum changed; re-audit source')
            sources['user_full_thesis'] = entry
    if 'picture' in config or config['project']['variant_name'] in ('user_abcd_fwadam_v4','user_abcd_joint_fcm_v5','user_abcd_joint_fcm_signed_v6','user_abcd_thesis_chapter2_v9'):
        formula = root/'paper/user_abcd_formula.png'
        sources['user_abcd_formula'] = dict(path=str(formula),sha256=file_sha256(formula),
            status='assumed',policy_document='docs/four_point_variant.md')
    sources['paper_parity'] = False
    if 'picture' in config or config['project']['variant_name'] in ('user_abcd_joint_fcm_v5','user_abcd_joint_fcm_signed_v6','user_abcd_thesis_chapter2_v9'):
        fcm_manifest = root/'paper/user_joint_fcm/manifest.json'
        sources['user_joint_fcm'] = json.loads(fcm_manifest.read_text(encoding='utf-8'))
        for entry in sources['user_joint_fcm']['sources']:
            if file_sha256(root/entry['path']) != entry['sha256']:
                raise ValueError('user FCM source checksum changed')
    if manifest is not None:
        sources['dataset_manifest'] = {'path':str(Path(manifest).resolve()),'sha256':file_sha256(manifest),
            'original_paper_dataset_verified':False}
        (run/'input_manifest.csv').write_bytes(Path(manifest).read_bytes())
        sidecar = Path(manifest).with_suffix(Path(manifest).suffix+'.metadata.json')
        if sidecar.exists():
            sources['dataset_manifest']['timestamp_provenance'] = json.loads(sidecar.read_text(encoding='utf-8'))
    write_json(run/'source_manifest.json',sources)
    write_json(run/'assumptions.json',{'status':'assumed','policies':config['variant']['policies'],
        'warning':'User-authorized experimental interpretation; not exact Adaptive Spatial CFIS++ or FWADAM+ reproduction.'})
    return sources


def write_integration_coverage(run,state,*,forecasts=None):
    if getattr(state,'four_point',False):
        write_json(Path(run)/'four_point_trace.json',dict(status='assumed',paper_parity=False,
            parameters=['a','b','c','d','a_prime','b_prime','c_prime','d_prime'],
            policies=state.config['variant']['policies'],settings=state.config['four_point'],
            boundary_traces=state.integration_details,
            **({'scope':'initial FCM before Adam, final bounds in picture_summary.json'} if state.picture else {})))
    if not getattr(state,'integrated',False):
        return
    fwadam = state.config['project']['variant_name'] == 'thesis_fwadam_plus_explicit_v3'
    write_json(Path(run)/'integration_coverage.json',dict(
        variant_name=state.config['project']['variant_name'],paper_parity=False,
        optimizer=state.config['variant']['policies']['optimizer'],
        optimizer_steps_executed=len(state.training_history),
        optimizer_source_calls={name:sum(r.get(name,0) for r in state.training_history)
            for name in ('linear_oracle_calls','source_moment_calls','source_update_calls')},
        usage=dict(state.integration_usage),usage_scope='live model counters; recursive clones have separate per-step counters below',
        forecast_kernel_usage=[] if forecasts is None else [dict(horizon=p.horizon,
            usage=p.diagnostics.get('integration_kernel_usage_delta',{})) for p in forecasts],
        details=state.integration_details,
        sample_windows=state.sample_windows,
        training_target_indices=sorted(state.training_target_indices or []),
        integrated=['corrected per-image FCM with source last-U/last-V return',
            'source sample-window kernel used to select causal training triples',
            'source mean/std estimation with named ddof1 policy',
            'initial gamma=.5 and h/hprime=(1,2,1)',
            'explicit [27] pentagonal domains in training/inference/review',
            'source two-region transform with explicit per-pixel variant factors',
            'source six arithmetic boundary means when merge occurs',
            'checked shared-grid overlap or explicit uncertified keep'],
        assumed=['seeded center initialization','fixed raw-coordinate histogram bins and product-Gaussian U/median keys',
            'per-pixel ray-feasible factor selection; zero firing for unreachable rays',
            'normalized L1 review and support-weighted coefficient migration/cap',
            ('global coefficients and fixed alpha; explicit FWADAM+ B05/B06/B07 conventions' if fwadam else
             'global coefficients and fixed alpha; bounded-moment optimizer rather than verified full FWADAM+'),
            'sample-tail drop with audit; zero-sigma fallback'],
        not_integrated=[('author-verified FWADAM+ P/domain/selection; executable policy is assumed' if fwadam else
                         'full FWADAM+ penalty/oracle/group schedule'),
            'unshared per-pixel beta training and alpha learning',
            'automatic source kappa/block reconstruction',
            'unambiguous Adaptive Gaussian-coordinate domain mapping'],
        scope='Actual source-kernel calls in this experimental backend; no 100-percent fidelity claim'))


def train_in_run(config, manifest, run, *, root, train_ratio=None, training_cutoff=None):
    require_full_model(config)
    frames = read_manifest(manifest,expected_interval_seconds=config['data']['interval_seconds'])
    if training_cutoff is not None:
        cutoff = parse_timestamp(training_cutoff)
        train = [f for f in frames if f.timestamp <= cutoff]
        test = [f for f in frames if f.timestamp > cutoff]
        if len(train) < 3:
            raise ValueError('training cutoff must include at least three frames')
    else:
        train,test = chronological_split(frames,config['training']['train_ratio'] if train_ratio is None else train_ratio)
    cutoff = train[-1].timestamp
    provenance = initialize_variant_run(run,config,root,manifest=manifest)
    write_json(run/'split.json',dict(training_cutoff=cutoff.isoformat(),train_ids=[f.image_id for f in train],
        test_ids=[f.image_id for f in test],split='chronological',test_labels_used_for_training=False))
    source = lambda: iter_observed(frames,cutoff=cutoff,color_policy=config['data']['color_policy'])
    def progress(row):
        if row.get('stage') == 'rule_structure':
            print(f"rule structure: {row['frames_seen']} observed training frames, {row['rule_count']} rules",file=sys.stderr,flush=True)
            return
        print(f"epoch {row['epoch']}: batch RMSE={row['mean_post_update_batch_rmse']:.6f}, rules={row['rule_count']}",file=sys.stderr,flush=True)
    started = perf_counter()
    model = AdaptiveSpatialCFIS(config).fit(source,training_cutoff=cutoff,progress=progress)
    seconds = perf_counter()-started
    checkpoint = model.save(run/'model.npz',provenance=provenance)
    if getattr(model.state,'four_point',False):
        from .domain_export import inspect
        inspect(checkpoint,run,run_directory=run/'domain_3d',loaded_model=model.state)
    if model.state.picture:
        from .picture_report import write_picture_report
        write_picture_report(run, model.state)
        write_json(run/'optimizer_trace.json',dict(optimizer='Adam PFS',paper_parity=False,
            selection=model.state.selection_summary,options=config['picture'],rows=model.state.training_history))
    write_csv(run/'training_history.csv',model.state.training_history)
    if config['project']['variant_name'] in ('thesis_fwadam_plus_explicit_v3','user_abcd_fwadam_v4','user_abcd_joint_fcm_v5','user_abcd_joint_fcm_signed_v6'):
        write_json(run/'optimizer_trace.json',dict(optimizer='FWADAM+ explicit_policy_v1',
            source='[27] Table3 Eq21-22; full thesis Fig3.3 pp79-81',
            policies=config['fwadam'],paper_parity=False,
            active_groups=['beta','h/h_prime','gamma'],alpha_trained=False,pixel_specific_beta=False,
            rows=model.state.training_history))
    if config['project']['variant_name'] == 'user_abcd_thesis_chapter2_v9':
        write_json(run/'optimizer_trace.json',dict(optimizer='Adam, thesis Algorithm 2.1 p.43',
            stages=['defuzzification_h','dependency_alpha'],beta_trained=False,paper_parity=False,
            selection=model.state.selection_summary,rows=model.state.training_history))
    write_csv(run/'training_rule_history.csv',model.state.rule_history)
    np.save(run/'last_histogram_labels.npy',model.state.last_labels,allow_pickle=False)
    if 'picture' in config or config['project']['variant_name'] in ('user_abcd_joint_fcm_v5','user_abcd_joint_fcm_signed_v6','user_abcd_thesis_chapter2_v9'):
        np.save(run/'last_fcm_labels.npy',model.state.last_labels,allow_pickle=False)
        np.save(run/'last_fcm_memberships.npy',model.state.last_fcm_memberships,allow_pickle=False)
    write_json(run/'rulebase.json',{'version':model.state.rulebase_version,'rules':[
        dict(rule_id=r.rule_id,parameters=r.parameters,support=r.support,source_image=r.source_image,
             coordinates_stored_in_checkpoint=True,
             beta=(dict(tensor='picture_beta',rule_index=j) if model.state.picture else r.beta),h=r.h,h_prime=r.h_prime,status='assumed') for j,r in enumerate(model.state.rules)],
        'gaussian_state':model.state.gaussian_state,'lineage':model.state.lineage})
    write_json(run/'training_summary.json',dict(fidelity_mode='documented_variant',paper_parity=False,
        variant_name=config['project']['variant_name'],training_frames=len(train),test_frames=len(test),
        training_pairs=len({(r['input_image'],r['target_image']) for r in model.state.training_history}),
        epochs_completed=max(r['epoch'] for r in model.state.training_history),
        training_seconds=seconds,training_seconds_scope='wall time including image reading, hashing, rule review, coefficient training; checkpoint writing excluded',
        checkpoint=str(checkpoint),checkpoint_sha256=file_sha256(checkpoint),rule_count=len(model.state.rules),
        checkpoint_selection=model.state.selection_summary,stage_timings=model.state.fit_timings))
    write_integration_coverage(run,model.state)
    return model,train,test


def export_one_prediction(result, directory, index, *, target=None):
    directory = Path(directory)
    directory.mkdir(parents=True,exist_ok=True)
    name = f'prediction_{index:05d}'
    raw, preview = directory/f'{name}.npy',directory/f'{name}.png'
    np.save(raw,result.image,allow_pickle=False)
    Image.fromarray(np.rint(np.clip(result.image,0,1)*255).astype(np.uint8)).save(preview)
    comparison = comparison_plot(target,result.image,directory,filename=f'{name}_comparison.png',
        variant_name=result.diagnostics.get('variant_name','documented_variant'),
        cutoff=result.diagnostics.get('origin_cutoff',result.cutoff.isoformat()),
        target_timestamp=result.target_timestamp.isoformat(),protocol=result.protocol,horizon=result.horizon)
    return dict(model_variant=result.diagnostics.get('variant_name','documented_variant'),prediction_file=raw.name,preview_file=preview.name,
        comparison_file=comparison.name,comparison_target_available=target is not None,sha256=file_sha256(raw),
        cutoff=result.cutoff.isoformat(),target_timestamp=result.target_timestamp.isoformat(),
        origin_cutoff=result.diagnostics.get('origin_cutoff',result.cutoff.isoformat()),
        protocol=result.protocol,horizon=result.horizon,scale=result.scale,
        rulebase_version=result.rulebase_version,height=result.image.shape[0],width=result.image.shape[1],
        out_of_range_pixels=int(np.count_nonzero((result.image < 0)|(result.image > 1))),
        preview_policy='clip_0_1_round_uint8',raw_prediction_policy='unclipped_float64')


def export_predictions(results, directory):
    rows = [export_one_prediction(result,directory,i) for i,result in enumerate(results,1)]
    write_csv(Path(directory)/'predictions.csv',rows)
    return rows


class MetricAccumulator:
    def __init__(self):
        self.sse,self.n,self.mean,self.sst = 0.,0,0.,0.

    def add(self, target, prediction):
        # Stable parallel/Welford merge, all-pixels pooling across frames.
        target = np.asarray(target)
        count, mean = target.size,float(target.mean())
        centered = float(np.sum((target-mean)**2))
        delta = mean-self.mean
        self.sst += centered + delta*delta*self.n*count/(self.n+count)
        self.mean += delta*count/(self.n+count)
        self.n += count
        self.sse += float(np.sum((target-prediction)**2))

    def result(self):
        if not self.n:
            raise ValueError('no evaluated pixels')
        return dict(rmse=float(np.sqrt(self.sse/self.n)),rmse_255=float(np.sqrt(self.sse/self.n)*255),
                    r2=1-self.sse/self.sst if self.sst else None,sse=self.sse,sst=self.sst,n=self.n,
                    scale=1,pooling='all_pixels_across_frames',raw_predictions_clipped=False)


def backtest_in_run(model, frames, directory, *, protocol='online_observed', recursive_results=None):
    directory = Path(directory)
    directory.mkdir(parents=True,exist_ok=True)
    rows, prediction_rows, accumulator, persistence_rows = [],[],MetricAccumulator(),[]
    anchor = model.state.observations[-1][0].copy()
    previous_actual = anchor
    if protocol == 'recursive_predicted':
        if recursive_results is None:
            raise ValueError('recursive predictions must be completed before loading test targets')
        by_time = {f.timestamp:f for f in frames}
        pairs = [(p,by_time[p.target_timestamp]) for p in recursive_results if p.target_timestamp in by_time]
    else:
        pairs = [(None,f) for f in frames]
    for index,(prediction,frame) in enumerate(pairs,1):
        started = perf_counter()
        if prediction is None:
            cutoff = parse_timestamp(model.state.observations[-1][1]['timestamp'])
            prediction = model.predict_next(cutoff=cutoff)
        inference_seconds = perf_counter()-started if protocol == 'online_observed' else None
        if prediction.target_timestamp != frame.timestamp:
            raise ValueError('target timestamp does not match the next forecast interval')
        # Predict BEFORE reading target. Recursive predictions were ALL completed.
        started = perf_counter()
        sample = load_frame(frame,color_policy=model.config['data']['color_policy'])
        _,target = model.state._decode(sample)
        target_read_seconds = perf_counter()-started
        metrics = image_metrics(target,prediction.image,previous=previous_actual)
        persistence = image_metrics(target,previous_actual if protocol == 'online_observed' else anchor,
                                    previous=previous_actual)
        accumulator.add(target,prediction.image)
        started = perf_counter()
        history_count = len(model.state.rule_history)
        if protocol == 'online_observed':
            model.observe(sample)  # Features for next step use this now-observed image.
        adaptation_seconds = perf_counter()-started if protocol == 'online_observed' else None
        diagnostics = prediction.diagnostics.copy()
        if protocol == 'online_observed':
            diagnostics.update(rules_after_feedback=len(model.state.rules),
                feedback_adaptation_seconds=adaptation_seconds,clone_seconds=0.,
                added=0,merged=0,dropped_old=0,dropped_new=0,evicted=0)
            if len(model.state.rule_history) > history_count:
                diagnostics.update({key:model.state.rule_history[-1][key] for key in
                    ('added','merged','dropped_old','dropped_new','evicted')})
        else:
            inference_seconds = diagnostics.get('inference_seconds')
            adaptation_seconds = diagnostics.get('feedback_adaptation_seconds')
        row = dict(image_id=frame.image_id,target_timestamp=frame.timestamp.isoformat(),
            cutoff=diagnostics.get('origin_cutoff',prediction.cutoff.isoformat()),
            input_cutoff=prediction.cutoff.isoformat(),protocol=protocol,horizon=prediction.horizon,
            rmse=metrics['rmse'],rmse_255=metrics['rmse']*255,r2=metrics['r2'],
            sse=metrics['sse'],sst=metrics['sst'],n=metrics['n'],rulebase_version=prediction.rulebase_version,
            inference_seconds=inference_seconds,target_read_seconds=target_read_seconds,
            adaptation_seconds=adaptation_seconds)
        row.update({key:metrics[key] for key in metrics if key not in row})
        row.update(rule_count=diagnostics.get('rule_count'),
            rules_after_feedback=diagnostics.get('rules_after_feedback'),
            clone_seconds=diagnostics.get('clone_seconds'),
            **{key:diagnostics.get(key) for key in ('added','merged','dropped_old','dropped_new','evicted')})
        rows.append(row)
        persistence_rows.append(dict(image_id=frame.image_id,target_timestamp=frame.timestamp.isoformat(),
            cutoff=diagnostics.get('origin_cutoff',prediction.cutoff.isoformat()),
            input_cutoff=prediction.cutoff.isoformat(),protocol=protocol,horizon=prediction.horizon,**persistence))
        prediction_rows.append(export_one_prediction(prediction,directory,index,target=target))
        previous_actual = target
    if not rows:
        raise ValueError('no matching held-out targets for evaluation')
    write_csv(directory/'predictions.csv',prediction_rows)
    write_csv(directory/'metrics.csv',rows)
    write_csv(directory/'persistence_metrics.csv',persistence_rows)
    write_json(directory/'persistence_summary.json',pool_rows(persistence_rows))
    comparison_plot(target,prediction.image,directory)
    summary = dict(accumulator.result(),frames=len(rows),protocol=protocol,paper_parity=False,
        timing_scope='separate inference/target-read/adaptation wall times; prediction file writing excluded',
        target_access_policy='predict_then_open_target',constant_target_policy='r2_null')
    summary.update(pool_rows(rows))
    summary['timing_scope'] = 'per-step inference and adaptation; clone separate; target read separate; metrics and exports excluded; recursive final step has no feedback update'
    write_json(directory/'summary.json',summary)
    return summary


def write_pipeline_report(run, *, train=None, online=None, recursive=None):
    config = yaml.safe_load((Path(run)/'effective_config.yaml').read_text(encoding='utf-8'))
    name = config['project']['variant_name']
    lines = ['# Documented experimental CFIS pipeline','',
        f'This run uses {name}. Paper/author-code parity is unverified.',
        'Assumptions: assumptions.json; effective configuration: effective_config.yaml.',
        'Raw predictions: float64 .npy in [nominal scale 0..1], NOT clipped. PNG previews are clipped.',
        'Plots: training_curve.png, forecast_errors.png; prediction_*_comparison.png contains forecast/actual/absolute error for every evaluated image. Future truth panels are explicitly unavailable. Each evaluated protocol also has last_target_comparison.png.', '']
    if train:
        lines.extend([f'Training frames: {len(train)}. Trained checkpoint: model.npz.',
                      'Training history records measured sampled batch RMSE, not a paper benchmark.', ''])
    for name,summary in [('Online observed',online),('Recursive predicted',recursive)]:
        if summary is not None:
            lines.extend([f'{name}: {summary["frames"]} measured target frames; RMSE(0..1)={summary["rmse"]:.8g}, '
                          f'RMSE(0..255)={summary["rmse_255"]:.8g}, R2={summary["r2"]}.', ''])
    lines.extend(['See source_manifest.json for image-manifest and implementation checksums.',
                  'Original research dataset/baseline equivalence is unverified. No fabricated metrics.'])
    trace_path = run/'optimizer_trace.json'
    if 'picture' in config:
        lines.extend(['',f"PFS {config['picture']['mode']} | beta scope {config['picture']['beta_scope']}",
            'Original points, no delta. Shared h and h_prime. Projected Adam on sampled final-image RMSE.',
            'All rules including singletons: picture_summary.json. Three traced pixels: picture_pixels.csv.'])
    elif trace_path.exists() and json.loads(trace_path.read_text(encoding='utf-8')).get('optimizer','').startswith('Adam'):
        lines.extend(['','Optimizer: Adam, thesis Algorithm 2.1; stage 1 h/h_prime, stage 2 alpha. Trace: optimizer_trace.json.',
            'No rule weights beta are trained (Eq2.13 has none).'])
    elif trace_path.exists():
        lines.extend(['','Optimizer: FWADAM+ explicit_policy_v1. Trace: optimizer_trace.json.',
            'Source cosine/moments/P-surrogate/linear oracle/update with explicit B05/B06/B07 policies; no BoxMoment fallback.',
            'Active groups beta/h/hprime/gamma with shared pixel coefficients; alpha remains frozen.'])
    if (run/'integration_coverage.json').exists():
        lines.extend(['','Integrated thesis-kernel run: integration_coverage.json lists actual calls, policies and source components still unsupported.'])
    if (run/'domain_3d/domain_3d.html').exists():
        lines.extend(['','ABCD 3D: [interactive view](domain_3d/domain_3d.html), [PNG](domain_3d/domain_3d.png), [point counts](domain_3d/point_counts.csv).',
            'Pixels count by projection onto the rule base (count_mode=base_projection); all pixels of the checkpoint pair are counted. Source timestamps and checkpoint hash: domain_3d/summary.json.'])
    if (run/'comparison/report.md').exists():
        lines.extend(['','Extended evaluation: comparison/report.md; measured_per_image.csv, measured_by_horizon.csv, persistence_skill.csv.',
            'Rolling recursive evaluation: rolling_recursive/metrics.csv and origin_timings.csv.'])
    training_and_metric_plots(run)
    (run/'pipeline_report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def run_training(config, manifest, output, *, root, train_ratio=None, training_cutoff=None, evaluate=False,
                 origin_stride=None, run_directory=None):
    require_full_model(config)
    protect_raw_output(output)
    if run_directory is None:
        run = new_run(output,'documented_variant_pipeline' if evaluate else 'documented_variant_train')
    else:
        # The enclosing suite already has a unique run id; avoid redundant long
        # nested names on Windows. Never reuse/overwrite a dataset directory.
        protect_raw_output(run_directory)
        run = Path(run_directory)
        run.mkdir(parents=True,exist_ok=False)
    model,train,test = train_in_run(config,manifest,run,root=root,train_ratio=train_ratio,training_cutoff=training_cutoff)
    online,recursive = None,None
    if evaluate:
        if not test:
            raise ValueError('run evaluation requires held-out frames after the training cutoff')
        cutoff = train[-1].timestamp
        recursive_results = model.forecast(cutoff=cutoff,horizon=min(config['forecast']['horizon'],len(test)),protocol='recursive_predicted')
        recursive = backtest_in_run(model,test,run/'recursive',protocol='recursive_predicted',recursive_results=recursive_results)
        from .experiment_report import rolling_backtest,build_experiment_report
        rolling_backtest(model,test,run/'rolling_recursive',horizon=config['forecast']['horizon'],
                         stride=origin_stride or config['forecast']['horizon'])
        online = backtest_in_run(model,test,run/'online')
        model.save(run/'online_final_model.npz')
        build_experiment_report(run,root=root,dataset=train[0].region)
    write_integration_coverage(run,model.state)
    write_pipeline_report(run,train=train,online=online,recursive=recursive)
    return run


def run_forecast(config, checkpoint, output, *, root, manifest=None, cutoff=None, horizon=None, protocol='recursive_predicted'):
    require_full_model(config)
    protect_raw_output(output)
    model = AdaptiveSpatialCFIS.load(checkpoint)
    if model.config != config:
        raise ValueError('forecast config differs from checkpoint; use its effective_config.yaml')
    timestamp = parse_timestamp(cutoff) if cutoff else parse_timestamp(model.state.observations[-1][1]['timestamp'])
    latest = parse_timestamp(model.state.observations[-1][1]['timestamp'])
    if timestamp < latest:
        raise ValueError('forecast cutoff precedes checkpoint observations')
    if timestamp > latest:
        if manifest is None:
            raise ValueError('a newer cutoff requires --manifest with observed images')
        frames = read_manifest(manifest,expected_interval_seconds=config['data']['interval_seconds'])
        selected = [f for f in frames if latest < f.timestamp <= timestamp]
        for sample in iter_observed(selected,cutoff=timestamp,color_policy=config['data']['color_policy']):
            model.observe(sample)
    count = config['forecast']['horizon'] if horizon is None else horizon
    if protocol == 'online_observed' and horizon is None:
        count = 1
    started = perf_counter()
    results = model.forecast(cutoff=timestamp,horizon=count,protocol=protocol)
    forecast_seconds = perf_counter()-started
    run = new_run(output,'documented_variant_forecast')
    initialize_variant_run(run,config,root,manifest=manifest)
    if getattr(model.state,'four_point',False):
        from .domain_export import inspect
        source_checkpoint = checkpoint if model.state.picture and cutoff is None else model.save(run/'domain_source_model.npz')
        inspect(source_checkpoint,run,run_directory=run/'domain_3d',loaded_model=model.state)
        if model.state.picture:
            from .picture_report import write_picture_report
            write_picture_report(run, model.state)
    export_predictions(results,run/'predictions')
    write_json(run/'forecast_summary.json',dict(checkpoint=str(checkpoint),checkpoint_sha256=file_sha256(checkpoint),
        protocol=protocol,horizon=count,cutoff=timestamp.isoformat(),forecast_seconds=forecast_seconds,
        timing_scope='forecast calculation and recursive rule adaptation; file writing excluded',
        future_targets_opened=False,paper_parity=False))
    write_integration_coverage(run,model.state,forecasts=results)
    write_pipeline_report(run)
    return run
