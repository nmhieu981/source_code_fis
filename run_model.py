"""Beginner entry point: one command for demo or an interactive dataset workflow."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
# Works with this source checkout as well as the existing editable install.
sys.path.insert(0, str(ROOT/'src'))


def main(argv=None):
    parser = argparse.ArgumentParser(description='Kiểm tra nguồn audited; chọn --mode documented_variant để chạy mô hình thực nghiệm.')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--demo',action='store_true',help='Run labeled synthetic images, no dataset required')
    mode.add_argument('--check-data',action='store_true',help='Check the configured dataset without training or prompts')
    parser.add_argument('--dataset',type=Path,default=ROOT/'data'/'picture',help='Image directory or CSV; default: data/picture')
    parser.add_argument('--start-time',help='First image timestamp with explicit timezone (folder input only)')
    parser.add_argument('--interval-minutes',type=float,help='Actual interval in minutes (folder input only)')
    parser.add_argument('--horizon',type=int,default=5,help='Recursive forecast steps (default 5)')
    parser.add_argument('--origin-stride',type=int,help='Rolling origin stride; default is horizon')
    parser.add_argument('--mode',choices=['audited','documented_variant','thesis_integrated','fwadam','four_point','fcm_abcd','thesis_ch2','pfs_a','pfs_b'],default='audited',
                        help='Default audited; the previous experimental model requires explicit documented_variant')
    parser.add_argument('--beta-scope',choices=['pixel','rule'],help='PFS only: per-pixel beta or shared across pixels')
    parser.add_argument('--epochs',type=int,help='PFS only: number of training epochs')
    args = parser.parse_args(argv)
    if args.mode == 'audited' and not args.demo and not args.check_data:
        from run_paper import main as paper_main
        return paper_main([])
    try:
        import numpy as np
        from PIL import Image
        from adaptive_spatial_cfis.audit import new_run
        from adaptive_spatial_cfis.config import load_config
        from adaptive_spatial_cfis.data import read_manifest,parse_timestamp
        from adaptive_spatial_cfis.dataset import prepare_manifest,IMAGE_SUFFIXES
        from adaptive_spatial_cfis.pipeline import run_training,run_forecast
        picture = args.mode in ('pfs_a','pfs_b')
        config_path = ROOT/'configs'/('picture_fuzzy.yaml' if picture else 'thesis_chapter2.yaml' if args.mode == 'thesis_ch2' else 'four_point_fcm_signed.yaml' if args.mode == 'fcm_abcd' else 'four_point.yaml' if args.mode == 'four_point' else 'thesis_fwadam.yaml' if args.mode == 'fwadam' else 'thesis_integrated.yaml' if args.mode == 'thesis_integrated' else 'variant.yaml')
        config = load_config(config_path)
        if picture:
            opt = config['picture']
            opt['mode'] = args.mode[-1].upper()
            if args.beta_scope:
                opt['beta_scope'] = args.beta_scope
            if args.epochs is not None:
                if args.epochs < 1:
                    raise ValueError('epochs must be positive')
                config['training']['epochs'] = args.epochs
            print(f"PFS {opt['mode']} | beta={opt['beta_scope']} | Adam RMSE | epochs={config['training']['epochs']}",flush=True)
        elif args.beta_scope or args.epochs is not None:
            raise ValueError('--beta-scope and --epochs require --mode pfs_a or pfs_b')
        if args.horizon < 1 or (args.origin_stride is not None and args.origin_stride < 1):
            raise ValueError('horizon và origin-stride phải là số nguyên dương.')
        config['forecast']['horizon'] = args.horizon
        print(f'Chạy bản thực nghiệm: {config["project"]["variant_name"]}.',flush=True)
        print(f'Cấu hình: {config_path}',flush=True)
        if args.mode in ('fwadam','four_point','fcm_abcd'):
            print('Optimizer: FWADAM+ explicit_policy_v1 (cosine -> P -> linear oracle -> source update).',flush=True)
            print('Học beta/h/h-prime/gamma; alpha còn cố định. Các quy ước nguồn nằm trong docs/fwadam_run.md.',flush=True)
        if args.mode == 'thesis_ch2':
            print('Chương 2: FCM -> ABCD -> dịch điểm delta -> Eq2.13-2.14 -> Adam h -> Adam alpha; docs/chapter2_alignment_report.md.',flush=True)
        if args.mode in ('four_point','fcm_abcd','thesis_ch2'):
            print(f'ABCD: hai kênh, mỗi kênh 4 biên; cấu hình rho/k tại {config_path}; docs/four_point_variant.md.',flush=True)
        if args.mode == 'fcm_abcd':
            print('FCM chung (amplitude, HoD): U -> V -> kiểm tra dừng; cấu hình configs/four_point_fcm_signed.yaml.',flush=True)
        if args.demo:
            print('DEMO: ảnh synthetic để thử cách chạy; không phải dataset vệ tinh thật.',flush=True)
            work = new_run(ROOT/'outputs','quickstart_DEMO_SYNTHETIC')
            images = work/'demo_images'
            images.mkdir()
            y,x = np.mgrid[:64,:64]
            for i in range(10):
                gray = np.clip(100+60*np.sin(x/10+i*.05)+30*np.cos(y/9)+i*2,0,255).astype(np.uint8)
                Image.fromarray(np.repeat(gray[...,None],3,axis=2)).save(images/f'{i:04d}.png')
            manifest = prepare_manifest(images,work/'manifest.csv',start_time='2023-01-01T00:00:00+07:00',
                interval_seconds=config['data']['interval_seconds'],region='DEMO_SYNTHETIC_ONLY')
        else:
            print('Dùng ảnh cùng khu vực, cùng kích thước, RGB hoặc xám 8-bit.',flush=True)
            dataset = args.dataset.expanduser()
            if not dataset.is_absolute():
                dataset = ROOT/dataset
            dataset = dataset.resolve()
            print(f'Dataset: {dataset}',flush=True)
            if dataset.is_file() and dataset.suffix.lower() == '.csv':
                frames = read_manifest(dataset)
                deltas = {(b.timestamp-a.timestamp).total_seconds() for a,b in zip(frames,frames[1:])}
                if len(deltas) != 1 or next(iter(deltas)) != int(next(iter(deltas))):
                    raise ValueError('Manifest phải có khoảng cách thời gian đều, tính bằng giây nguyên.')
                config['data']['interval_seconds'] = int(next(iter(deltas)))
                manifest = dataset
                import math
                minimum = math.ceil(3/config['training']['train_ratio'])
                print(f'Manifest có {len(frames)} ảnh, khoảng cách {config["data"]["interval_seconds"]/60:g} phút.',flush=True)
                if len(frames) < minimum:
                    raise ValueError(f'Chỉ có {len(frames)} ảnh; cần ít nhất {minimum} ảnh cho train/test theo cấu hình hiện tại.')
                if args.check_data:
                    print('Dataset hợp lệ để chạy huấn luyện và đánh giá.',flush=True)
                    return 0
                work = new_run(ROOT/'outputs','quickstart_dataset')
            elif dataset.is_dir():
                files = sorted(p for p in dataset.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
                print(f'Tìm thấy {len(files)} ảnh. Thứ tự theo tên file: '+', '.join(p.name for p in files[:5]),flush=True)
                shape = None
                for path in files:
                    with Image.open(path) as image:
                        if image.mode not in ('RGB','L'):
                            raise ValueError(f'{path.name}: cần ảnh RGB hoặc grayscale L 8-bit.')
                        if shape is not None and image.size != shape:
                            raise ValueError('Các ảnh phải cùng kích thước; không tự resize ảnh gốc.')
                        shape = image.size
                if shape:
                    print(f'Kích thước thật: rộng {shape[0]}, cao {shape[1]} pixel.',flush=True)
                import math
                minimum = math.ceil(3/config['training']['train_ratio'])
                if len(files) < minimum:
                    raise ValueError(f'Chỉ có {len(files)} ảnh; cần ít nhất {minimum} ảnh cho train/test theo cấu hình hiện tại. Thêm ảnh liên tiếp của cùng khu vực vào thư mục này rồi chạy lại.')
                if args.check_data:
                    print('Ảnh hợp lệ. Khi chạy model, cần thời gian ảnh đầu và khoảng cách chụp thực tế.',flush=True)
                    return 0
                print('Tên file phải từ cũ đến mới, ví dụ 0001.png, 0002.png. Không đọc timestamp từ tên file.',flush=True)
                start = args.start_time or input('Thời gian chụp ảnh đầu, ví dụ 2023-01-01T08:00:00+07:00: ').strip()
                parse_timestamp(start)
                default_minutes = config['data']['interval_seconds']/60
                if args.interval_minutes is None:
                    interval = input(f'Khoảng cách giữa hai ảnh, tính bằng phút [{default_minutes:g}]: ').strip()
                    seconds = float(interval)*60 if interval else config['data']['interval_seconds']
                else:
                    seconds = args.interval_minutes*60
                if not np.isfinite(seconds) or seconds < 1 or seconds != int(seconds):
                    raise ValueError('Khoảng cách phải dương và tương ứng số giây nguyên.')
                config['data']['interval_seconds'] = int(seconds)
                work = new_run(ROOT/'outputs','quickstart_dataset')
                manifest = prepare_manifest(dataset,work/'manifest.csv',start_time=start,
                    interval_seconds=int(seconds),region=dataset.name or 'dataset')
            else:
                raise ValueError(f'Không tìm thấy thư mục ảnh hoặc manifest: {dataset}')
        print('Bắt đầu: tạo luật -> huấn luyện -> đánh giá ảnh đã giữ lại.',flush=True)
        run = run_training(config,manifest,work/'results',root=ROOT,evaluate=True,origin_stride=args.origin_stride)
        # Online final state has now observed the last actual dataset frame.
        checkpoint = run/'online_final_model.npz'
        print('Dự báo thêm các ảnh sau ảnh cuối của dataset; không đọc ảnh tương lai.',flush=True)
        forecast = run_forecast(config,checkpoint,work/'future_forecasts',root=ROOT,
            horizon=config['forecast']['horizon'],protocol='recursive_predicted')
        from adaptive_spatial_cfis.result_view import write_result_view
        viewer,counts = write_result_view(run,forecast,work/'XEM_KET_QUA.html')
        print('\nHOÀN TẤT.',flush=True)
        print(f'MỞ FILE NÀY ĐỂ XEM SO SÁNH 3 ẢNH: {viewer}',flush=True)
        print(f'Có {counts["online"]} hình online và {counts["recursive"]} hình recursive với ảnh thực đối chiếu.',flush=True)
        print(f'Ảnh so sánh đầu tiên: {run / "online" / "prediction_00001_comparison.png"}',flush=True)
        print(f'Thư mục kết quả: {work}',flush=True)
        if (run/'domain_3d/domain_3d.html').is_file():
            print(f'Hình 3D và số điểm từng luật: {run / "domain_3d" / "domain_3d.html"}',flush=True)
        print(f'Model đã học: {run / "model.npz"}',flush=True)
        print(f'Đánh giá trên ảnh giữ lại: {run / "online" / "summary.json"}',flush=True)
        print(f'Dự báo tương lai CHƯA CÓ ẢNH THỰC (không có sai khác để so sánh): {forecast / "predictions"}',flush=True)
        print(f'Báo cáo: {run / "pipeline_report.md"}',flush=True)
        print(f'Bảng đối chiếu bài báo: {run / "comparison" / "report.md"}',flush=True)
        print('Mở file PNG để xem ảnh; .npy lưu số float64 gốc, không clip.',flush=True)
        return 0
    except KeyboardInterrupt:
        print('\nĐã dừng theo yêu cầu.',file=sys.stderr)
        return 130
    except (ValueError,OSError,EOFError,ImportError,KeyError) as error:
        print(f'LỖI: {error}',file=sys.stderr)
        print('Chạy bằng .\\.venv\\Scripts\\python.exe run_model.py hoặc thêm --demo.',file=sys.stderr)
        return 2


if __name__ == '__main__':
    if hasattr(sys.stdout,'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    raise SystemExit(main())
