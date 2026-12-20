"""Measured experiment tables, causal rolling origins and paper reference tables.

Evidence: Adaptive Section V, pp.39344-39348, Figures11/13/16,
Tables9-14. Rolling origins, persistence and supplementary metrics are named
evaluation choices, not claimed author protocols or original baselines.
"""
from collections import defaultdict
from copy import deepcopy
import csv
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from .audit import write_json
from .data import parse_timestamp,file_sha256,read_manifest
from .dataset import load_frame
from .evaluation.experiment_metrics import image_metrics,pool_rows
from .evaluation.statistics import anova_with_bonferroni

METHOD = 'documented_variant'
PERSISTENCE = 'persistence_last_actual'
REQUIRED_BASELINES = ['Co-Spatial CFIS+','SeriesNet','DSFA','PFC-PFR']


def read_rows(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))


def write_rows(path, rows, *, fields=None):
    rows = list(rows)
    if fields is None:
        fields = list(dict.fromkeys(k for row in rows for k in row))
    if not fields:
        raise ValueError('empty table needs explicit columns')
    with Path(path).open('w',encoding='utf-8-sig',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def typed_metrics(rows):
    integers = {'horizon','n','dynamic_pixels','rule_count','rules_after_feedback','added','merged',
                'dropped_old','dropped_new','evicted','origin_index','frame_offset'}
    numbers = {'rmse','rmse_255','r2','sse','sst','mae','mae_255','bias','abs_error_sum',
        'error_sum','target_mean','psnr_db','dynamic_sse','dynamic_rmse','dynamic_threshold',
        'inference_seconds','adaptation_seconds','clone_seconds','target_read_seconds','lead_minutes'}
    return [{k:(None if v == '' else int(v) if k in integers else float(v))
        if k in integers|numbers else v for k,v in row.items()} for row in rows]


def rolling_backtest(model, frames, directory, *, horizon=5, stride=5):
    """Observed rolling cutoffs; each whole recursive path precedes target reads.

    Coefficients stay fixed after training. Only already observed image pairs
    adapt the live rulebase. Complete windows use equal requested horizons;
    if the entire test is shorter, one explicitly partial window is evaluated.
    No forecast arrays retained across origins or saved redundantly here.
    """
    if type(horizon) is not int or horizon < 1 or type(stride) is not int or stride < 1:
        raise ValueError('positive integer horizon and origin stride required')
    directory = Path(directory)
    directory.mkdir(parents=True,exist_ok=True)
    live = deepcopy(model)
    rows, timings,observed_index = [],[],0
    effective = min(horizon,len(frames))
    if not effective:
        raise ValueError('rolling evaluation requires held-out frames')
    starts = list(range(0,len(frames)-effective+1,stride))
    for origin_index,start in enumerate(starts,1):
        # Actual frames strictly before this origin's first target are now allowed.
        observed_started = perf_counter()
        while observed_index < start:
            live.observe(load_frame(frames[observed_index],color_policy=live.config['data']['color_policy']))
            observed_index += 1
        observed_seconds = perf_counter()-observed_started
        cutoff = parse_timestamp(live.state.observations[-1][1]['timestamp'])
        anchor = live.state.observations[-1][0].copy()
        previous_actual = anchor
        started = perf_counter()
        predictions = live.forecast(cutoff=cutoff,horizon=effective,protocol='recursive_predicted')
        forecast_seconds = perf_counter()-started
        # No target is opened until ALL predictions above are complete.
        timings.append(dict(origin_index=origin_index,cutoff=cutoff.isoformat(),horizon=effective,
            forecast_seconds=forecast_seconds,observed_context_seconds=observed_seconds,
            timing_scope='forecast includes clone, inference and recursive feedback; excludes target reads, scoring and exports'))
        for prediction,frame in zip(predictions,frames[start:start+effective]):
            if frame.timestamp != prediction.target_timestamp:
                raise ValueError('rolling target timestamp mismatch')
            _,target = live.state._decode(load_frame(frame,color_policy=live.config['data']['color_policy']))
            common = dict(protocol='recursive_rolling_observed_origins',origin_index=origin_index,
                cutoff=cutoff.isoformat(),target_timestamp=frame.timestamp.isoformat(),image_id=frame.image_id,
                target_sha256=frame.sha256,horizon=prediction.horizon,frame_offset=start+prediction.horizon,
                lead_minutes=prediction.horizon*live.config['data']['interval_seconds']/60)
            diagnostics = prediction.diagnostics
            rows.append(dict(common,method=METHOD,**image_metrics(target,prediction.image,previous=previous_actual),
                inference_seconds=diagnostics['inference_seconds'],
                adaptation_seconds=diagnostics['feedback_adaptation_seconds'],
                clone_seconds=diagnostics['clone_seconds'],rule_count=diagnostics['rule_count'],
                rules_after_feedback=diagnostics['rules_after_feedback'],
                **{k:diagnostics[k] for k in ('added','merged','dropped_old','dropped_new','evicted')}))
            rows.append(dict(common,method=PERSISTENCE,**image_metrics(target,anchor,previous=previous_actual)))
            previous_actual = target
        print(f'rolling evaluation: origin {origin_index}/{len(starts)}, {effective} steps',flush=True)
    write_rows(directory/'metrics.csv',rows)
    write_rows(directory/'origin_timings.csv',timings)
    write_json(directory/'protocol.json',dict(requested_horizon=horizon,evaluated_horizon=effective,
        origin_stride=stride,origin_count=len(starts),complete_requested_horizon=effective == horizon,
        trailing_test_frames_without_complete_window=len(frames)-(starts[-1]+effective),
        overlapping_windows=stride < effective,targets_read_after_full_forecast=True,
        supervised_test_training=False,paper_protocol_verified=False,
        note='Cutoffs receive past actual images; each path after a cutoff is fully recursive.'))
    return rows


def paper_tables(directory, root):
    """Literal printed values, manually checked against rendered PDF p.39345-47."""
    rmse = {
        'SeriesNet':[[7.359,7.187,7.221,8.977,10.045],[6.877,7.032,7.168,8.470,10.007],[7.143,7.406,7.697,8.917,10.882]],
        'DSFA':[[7.190,7.183,7.485,9.521,10.985],[5.668,6.357,6.763,8.274,12.235],[6.639,6.705,7.129,8.625,10.664]],
        'PFC-PFR':[[6.709,8.306,10.059,14.562,18.791],[6.932,8.395,11.323,15.210,18.690],[6.933,8.357,11.477,14.626,18.202]],
        'Co-Spatial CFIS+':[[3.045,6.219,6.846,7.891,9.239],[5.497,5.785,6.104,6.759,7.645],[6.430,7.059,7.620,8.698,9.695]],
        'Adaptive Spatial CFIS++':[[3.126,6.339,6.796,6.954,7.676],[5.483,5.738,6.240,6.396,6.770],[6.458,7.196,7.701,7.860,8.231]]}
    r2 = {
        'SeriesNet':[[.948,.934,.923,.922,.915],[.969,.969,.931,.933,.931],[.983,.983,.979,.978,.965]],
        'DSFA':[[.932,.924,.919,.918,.913],[.950,.941,.942,.937,.935],[.963,.960,.957,.940,.936]],
        'PFC-PFR':[[.934,.915,.892,.890,.897],[.958,.940,.926,.935,.948],[.972,.964,.958,.959,.963]],
        'Co-Spatial CFIS+':[[.980,.975,.966,.963,.960],[.987,.983,.980,.982,.981],[.984,.983,.981,.978,.976]],
        'Adaptive Spatial CFIS++':[[.964,.961,.966,.967,.966],[.966,.961,.961,.959,.963],[.960,.959,.964,.967,.966]]}
    times = {'SeriesNet':[1.582,1.501,1.423],'DSFA':[1.487,1.519,1.508],
        'PFC-PFR':[1.900,2.223,2.243],'Co-Spatial CFIS+':[1.510,1.364,1.423],
        'Adaptive Spatial CFIS++':[.986,.967,.887]}
    rules = {'PFC-PFR':[120,115,124],'Co-Spatial CFIS+':[48,48,48],'Adaptive Spatial CFIS++':[66,64,68]}
    paper = Path(root)/'paper/Adaptive_Spatial_Complex_Fuzzy_Inference_Systems_With_Complex_Fuzzy_Measures.pdf'
    checksum = file_sha256(paper) if paper.exists() else None
    write_rows(directory/'paper_reported_accuracy.csv',[dict(value_origin='paper_reported',dataset=f'Data {d+1}',
        method=method,horizon=h+1,rmse_printed=values[d][h],r2_printed=r2[method][d][h],
        rmse_scale='not_certified_against_our_pipeline',source='Adaptive p.39345 Figures11,13',source_sha256=checksum)
        for method,values in rmse.items() for d in range(3) for h in range(5)])
    write_rows(directory/'paper_reported_cost.csv',[dict(value_origin='paper_reported',dataset=f'Data {d+1}',
        method=method,time_hours=values[d],rules=rules.get(method,[None]*3)[d],
        source='Adaptive p.39345-39347 Table9,Table10,Figure16',source_sha256=checksum)
        for method,values in times.items() for d in range(3)])


def summarize_measurements(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row['dataset'],row['protocol'],row['method'],int(row['horizon']))].append(row)
    result = []
    for (dataset,protocol,method,horizon),cells in sorted(groups.items()):
        result.append(dict(dataset=dataset,protocol=protocol,method=method,horizon=horizon,
            lead_minutes=cells[0]['lead_minutes'],value_origin='measured',**pool_rows(cells)))
    return result


def measured_statistics(summary):
    """Separate tests per protocol and horizon; require a complete dataset×method table."""
    protocols = sorted({(r['protocol'],r['horizon']) for r in summary})
    output = []
    for protocol,horizon in protocols:
        group = [r for r in summary if (r['protocol'],r['horizon']) == (protocol,horizon)]
        datasets = sorted({r['dataset'] for r in group})
        methods = sorted({r['method'] for r in group})
        for metric in ('mean_frame_rmse','mean_frame_r2'):
            record = dict(protocol=protocol,horizon=horizon,metric=metric,datasets=datasets,methods=methods,
                value_origin='computed_from_measured',status='not_available')
            if len(datasets) < 2 or len(methods) < 2:
                record['reason'] = 'need at least two independent datasets and two methods; frames are not independent datasets'
            else:
                cells = {(r['dataset'],r['method']):r[metric] for r in group}
                if len(cells) != len(datasets)*len(methods) or any(v is None for v in cells.values()):
                    record['reason'] = 'incomplete dataset x method matrix or undefined metric; no imputation'
                else:
                    matrix = [[cells[d,m] for m in methods] for d in datasets]
                    try:
                        record.update(status='computed_exploratory',matrix=matrix,
                            result=anova_with_bonferroni(matrix,methods))
                    except ValueError as error:
                        record['reason'] = str(error)
            output.append(record)
    return output


def report_plots(directory, summary, measurements):
    from .variant_plots import _pyplot
    plt = _pyplot(directory)
    for metric,name in [('rmse_255','rmse_by_horizon.png'),('r2','r2_by_horizon.png')]:
        groups = defaultdict(list)
        for row in summary:
            if row['protocol'] == 'recursive_rolling_observed_origins':
                groups[row['dataset'],row['method']].append(row)
        if not groups:
            continue
        fig,ax = plt.subplots(figsize=(9,5),constrained_layout=True)
        for (dataset,method),cells in sorted(groups.items()):
            cells.sort(key=lambda r:r['horizon'])
            ax.plot([r['lead_minutes'] for r in cells],[r[metric] for r in cells],'o-',label=f'{dataset}: {method}')
        ax.set(xlabel='Forecast lead time (minutes)',ylabel=metric,
            title='Measured recursive paths from observed rolling cutoffs')
        ax.grid(alpha=.25); ax.legend(fontsize=8)
        fig.savefig(directory/name,dpi=160); plt.close(fig)
    measured = [r for r in measurements if r['method'] == METHOD and r['protocol'] == 'online_observed']
    if measured:
        fig,axes = plt.subplots(2,1,figsize=(9,6),constrained_layout=True)
        for dataset in sorted({r['dataset'] for r in measured}):
            cells = [r for r in measured if r['dataset'] == dataset]
            axes[0].plot([r['frame_offset'] for r in cells],[r.get('rule_count') for r in cells],label=dataset)
            axes[1].plot([r['frame_offset'] for r in cells],[r.get('inference_seconds') for r in cells],label=f'{dataset}: inference')
            axes[1].plot([r['frame_offset'] for r in cells],[r.get('adaptation_seconds') for r in cells],label=f'{dataset}: adaptation')
        axes[0].set(ylabel='Rules used for prediction',title='Measured online rule count and time')
        axes[1].set(xlabel='Test frame offset (all forecasts are one step)',ylabel='Wall seconds')
        for ax in axes: ax.grid(alpha=.25); ax.legend(fontsize=8)
        fig.savefig(directory/'online_rules_and_time.png',dpi=160); plt.close(fig)


def export_comparison(directory, measurements, *, root, run_paths=None, independence_blocker=None):
    directory = Path(directory)
    directory.mkdir(parents=True,exist_ok=True)
    summary = summarize_measurements(measurements)
    write_rows(directory/'measured_per_image.csv',measurements)
    write_rows(directory/'measured_by_horizon.csv',summary)
    paper_tables(directory,root)
    statistics = measured_statistics(summary)
    if independence_blocker:
        for row in statistics:
            row.update(status='not_available',reason=independence_blocker)
            row.pop('result',None)
            row.pop('matrix',None)
    write_json(directory/'statistics.json',statistics)
    skills = []
    for row in summary:
        baseline = next((b for b in summary if b['dataset'] == row['dataset'] and b['protocol'] == row['protocol']
            and b['horizon'] == row['horizon'] and b['method'] == PERSISTENCE),None)
        if baseline and row['method'] != PERSISTENCE:
            skills.append(dict(dataset=row['dataset'],protocol=row['protocol'],method=row['method'],horizon=row['horizon'],
                rmse=row['rmse'],persistence_rmse=baseline['rmse'],
                rmse_reduction_percent=100*(1-row['rmse']/baseline['rmse']) if baseline['rmse'] else None))
    write_rows(directory/'persistence_skill.csv',skills,fields=['dataset','protocol','method','horizon','rmse','persistence_rmse','rmse_reduction_percent'])
    coverage = []
    for dataset in sorted({r['dataset'] for r in measurements}):
        for name in REQUIRED_BASELINES:
            exists = any(r['dataset'] == dataset and r['method'] == name for r in measurements)
            coverage.append(dict(dataset=dataset,method=name,status='external_predictions_supplied_unverified' if exists else 'missing',
                reason='No verified author/baseline implementation bundled; paper values are not measured baseline results.'))
    write_rows(directory/'baseline_coverage.csv',coverage)
    report_plots(directory,summary,measurements)
    lines = ['# Báo cáo đánh giá và đối chiếu bài báo','',
        'Mô hình: documented_variant; chưa xác nhận tái hiện đúng thuật toán tác giả.',
        'Số tác giả công bố nằm riêng trong paper_reported_*.csv. Số đo mới nằm trong measured_*.csv.',
        'Không lấy hiệu hai bảng để kết luận tốt hơn bài: chưa đồng nhất dữ liệu, protocol và thang RMSE.','',
        '| Dataset | Protocol | Phương pháp | Bước | Số ảnh | RMSE (255) | R² gộp pixel |',
        '|---|---|---|---:|---:|---:|---:|']
    for r in summary:
        r2 = f"{r['r2']:.6f}" if r['r2'] is not None else 'không xác định'
        lines.append(f"| {r['dataset']} | {r['protocol']} | {r['method']} | {r['horizon']} | {r['frames']} | {r['rmse_255']:.5f} | {r2} |")
    lines.extend(['','Các file cần lấy:',
        '- measured_per_image.csv: từng ảnh, timestamp, sai số, thời gian và số luật.',
        '- measured_by_horizon.csv: sai số gộp pixel và trung bình sai số từng ảnh; không dùng lẫn hai cách gộp.',
        '- persistence_skill.csv: giảm RMSE so với giữ nguyên ảnh thực tế cuối; số âm nghĩa là kém hơn.',
        '- paper_reported_accuracy.csv, paper_reported_cost.csv: số in trong bài (nguồn và checksum kèm theo).',
        '- baseline_coverage.csv: các đối chứng còn thiếu hoặc dự báo ngoài chưa kiểm chứng.',
        '- statistics.json: ANOVA và Bonferroni theo dataset × phương pháp; thiếu dữ liệu thì ghi lý do.',
        '- rmse_by_horizon.png, r2_by_horizon.png, online_rules_and_time.png: biểu đồ đo được.','',
        'Online: mọi dự báo trước một bước; recursive đầu tiên: một cutoff train; rolling recursive: nhiều cutoff có ảnh thật trước cutoff.',
        'Cửa sổ rolling có thể chồng lấn nếu stride < horizon; không coi chúng là các dataset độc lập.',
        'MAE, bias, PSNR và dynamic_rmse là độ đo bổ sung, không có trong bảng gốc. Dynamic mask dùng |ảnh thật hiện tại - ảnh thật trước| >= 5/255 sau dự báo.',
        'PSNR với lỗi bằng 0 và R² với ảnh hằng được ghi null, không thay bằng số hữu hạn tùy ý.',
        'Thời gian là wall time máy hiện tại; không xác nhận tốc độ bài báo. Không có đo RAM toàn tiến trình.',
        'ANOVA không lặp không ước lượng tương tác; kiểm định là thăm dò, chưa xác nhận giả định độc lập của dataset.',
        'Dự báo ngoài chỉ được kiểm tra file/hash/shape/mốc thời gian; chưa xác minh việc huấn luyện hoặc không rò rỉ dữ liệu của mô hình ngoài.'])
    if run_paths:
        lines.extend(['','Thư mục run chi tiết:']+[f'- {name}: {path}' for name,path in run_paths.items()])
    (directory/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return summary


def collect_run(run, dataset):
    run = Path(run)
    config = __import__('yaml').safe_load((run/'effective_config.yaml').read_text(encoding='utf-8'))
    interval = config['data']['interval_seconds']
    rows = []
    for folder in ('online','recursive'):
        for method,file in [(METHOD,'metrics.csv'),(PERSISTENCE,'persistence_metrics.csv')]:
            for index,row in enumerate(typed_metrics(read_rows(run/folder/file)),1):
                row.update(dataset=dataset,method=method,value_origin='measured',frame_offset=index,
                    lead_minutes=int(row['horizon'])*interval/60)
                rows.append(row)
    for row in typed_metrics(read_rows(run/'rolling_recursive/metrics.csv')):
        row.update(dataset=dataset,value_origin='measured')
        rows.append(row)
    return rows


def build_experiment_report(run, *, root, dataset=None):
    rows = collect_run(run,dataset or Path(run).name)
    export_comparison(Path(run)/'comparison',rows,root=root)
    from .experiment_suite import cost_rows
    write_rows(Path(run)/'comparison/measured_cost.csv',cost_rows(run,dataset or Path(run).name))
    write_rows(Path(run)/'comparison/dataset_summary.csv',[dataset_description(run,dataset or Path(run).name)])
    expected = [r for r in rows if r['method'] == METHOD and r['protocol'] != 'recursive_predicted']
    for protocol in sorted({r['protocol'] for r in expected}):
        write_rows(Path(run)/f'comparison/external_prediction_template_{protocol}.csv',[
            dict(protocol=r['protocol'],cutoff=r['cutoff'],target_timestamp=r['target_timestamp'],horizon=r['horizon'],
                 image_id=r['image_id'],prediction_path='',sha256='',scale=1) for r in expected if r['protocol'] == protocol])
    return rows


def dataset_description(run, dataset):
    """Metadata only: does not open test images or change prediction state."""
    run = Path(run)
    source = json.loads((run/'source_manifest.json').read_text(encoding='utf-8'))
    frames = read_manifest(source['dataset_manifest']['path'])
    split = json.loads((run/'split.json').read_text(encoding='utf-8'))
    config = __import__('yaml').safe_load((run/'effective_config.yaml').read_text(encoding='utf-8'))
    return dict(dataset=dataset,region=frames[0].region,total_frames=len(frames),
        train_frames=len(split['train_ids']),test_frames=len(split['test_ids']),
        width=frames[0].width,height=frames[0].height,interval_minutes=config['data']['interval_seconds']/60,
        first_timestamp=frames[0].timestamp.isoformat(),last_timestamp=frames[-1].timestamp.isoformat(),
        training_cutoff=split['training_cutoff'],seed=config['project']['seed'],
        fidelity_mode='documented_variant',paper_parity=False,
        manifest_sha256=source['dataset_manifest']['sha256'])
