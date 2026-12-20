"""Local results index: measured comparisons first, unobserved forecasts separate."""
import csv
from html import escape
import os
from pathlib import Path
from urllib.parse import quote


def write_result_view(pipeline, future, output):
    """Index existing exports only; never load targets or calculate predictions.

    Data and times come from prediction manifests, not filename guessing.
    Future panels use single-image previews and never assert available truth.
    """
    pipeline,future,output = Path(pipeline).resolve(),Path(future).resolve(),Path(output).resolve()
    output.parent.mkdir(parents=True,exist_ok=True)
    def link(path):
        relative = Path(os.path.relpath(path,output.parent)).as_posix()
        return escape(quote(relative,safe='/.:'))
    sections=[]
    if (pipeline/'picture_summary.json').is_file():
        import json
        report = json.loads((pipeline/'picture_summary.json').read_text(encoding='utf-8'))
        opt = report['options']
        sections.append(f'<section><h2>Mờ bức tranh · PFS {escape(opt["mode"])}</h2>'
            f'<p>β theo {"pixel và luật" if opt["beta_scope"] == "pixel" else "luật"} · '
            f'{len(report["rules"])} luật · {report["outside_all"]:,} / {report["pixels"]:,} pixel ngoài mọi đáy ở cặp cuối tập train.</p>'
            '<p>Bảng truy vết ghi bốn thành phần, β, W, DEF, hai nhánh và dự báo cho ba pixel mẫu. '
            'Điểm giữ nguyên tọa độ. Bảng tổng hợp tính cả luật dẹt mà hình 3D bỏ qua.</p>'
            f'<p><a href="{link(pipeline/"picture_pixels.csv")}">Truy vết cuối tập train</a> · '
            f'<a href="{link(future/"picture_pixels.csv")}">Truy vết dự báo tương lai đầu tiên</a> · '
            f'<a href="{link(pipeline/"picture_summary.json")}">Tham số và thống kê từng luật</a></p></section>')
    if (pipeline/'domain_3d/domain_3d.html').is_file():
        viewer=pipeline/'domain_3d/domain_3d.html'
        image=pipeline/'domain_3d/domain_3d.png'
        table=pipeline/'domain_3d/point_counts.csv'
        sections.append('<section id="domain-3d"><h2>Miền luật 3D và số điểm</h2>'
            '<p>Cặp ảnh cuối tập train. Pixel thuộc miền luật khi chiếu xuống rơi vào đáy luật. Đếm toàn bộ pixel; hình hiển thị mẫu.</p>'
            f'<p><a href="{link(viewer)}" target="_blank">Mở 3D: xoay và chọn luật</a> · '
            f'<a href="{link(table)}">Bảng đếm điểm từng luật</a></p>'
            f'<a href="{link(viewer)}" target="_blank"><img src="{link(image)}" alt="Miền luật ABCD trong không gian 3D"></a>'
            '</section>')
        if (future/'domain_3d/domain_3d.html').is_file():
            sections.append(f'<p><a href="{link(future/"domain_3d/domain_3d.html")}" target="_blank">'
                'Xem miền 3D tại thời điểm bắt đầu dự báo tương lai</a></p>')
    counts={}
    definitions=[('online','Online: dự đoán trước 1 bước',pipeline/'online',True),
                 ('recursive','Recursive: nhiều bước từ cuối tập train',pipeline/'recursive',True),
                 ('future','Dự báo sau ảnh cuối: chưa có ảnh thực',future/'predictions',False)]
    for key,title,directory,measured in definitions:
        with (directory/'predictions.csv').open(encoding='utf-8',newline='') as stream:
            rows=list(csv.DictReader(stream))
        cards=[]
        for index,row in enumerate(rows,1):
            if measured:
                if row.get('comparison_target_available') != 'True':
                    raise ValueError('measured comparison is missing its observed target')
                filename=row['comparison_file']
            else:
                filename=row['preview_file']
            path=(directory/filename).resolve()
            if not path.is_relative_to(directory.resolve()) or not path.is_file():
                raise ValueError('result image missing or outside protocol directory')
            stamp=escape(row['target_timestamp'])
            cutoff=escape(row.get('origin_cutoff',row['cutoff']))
            horizon=escape(str(row['horizon']))
            alt='Dự đoán, ảnh thực và sai khác' if measured else 'Dự báo tương lai chưa có ảnh thực'
            cards.append(f'<article><h3>Ảnh {index} · đích {stamp} · horizon {horizon}</h3>'
                f'<p>Cutoff: {cutoff}</p><a href="{link(path)}" target="_blank">'
                f'<img class="{key}" src="{link(path)}" alt="{alt}" loading="lazy"></a>'
                f'<p><a href="{link(path)}" target="_blank">Mở ảnh kích thước đầy đủ</a></p></article>')
        counts[key]=len(cards)
        subtitle=('Mỗi hình gồm ảnh dự đoán, ảnh thực cùng thời điểm và sai khác tuyệt đối.' if measured else
                  'Các ảnh này nằm sau ảnh cuối dataset. Chưa có ảnh thực để tính sai khác, RMSE hoặc MAE.')
        body=''.join(cards)
        if key != 'online':
            body=f'<details><summary>Xem {len(cards)} ảnh</summary>{body}</details>'
        sections.append(f'<section id="{key}"><h2>{title} ({len(cards)} ảnh)</h2><p>{subtitle}</p>{body}</section>')
    html='<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Kết quả dự đoán và đối chiếu</title><style>body{font:16px/1.5 system-ui,sans-serif;background:#eef2f6;color:#182230;margin:0}header,main{max-width:1500px;margin:auto;padding:24px}header{background:white}h1{margin-top:0}nav{display:flex;gap:20px;flex-wrap:wrap}a{color:#075cab}section{margin:24px 0}article{background:white;border:1px solid #d3dce5;border-radius:10px;padding:16px;margin:16px 0}h3{font-size:16px;margin:0}p{margin:8px 0}img{width:100%;height:auto;display:block}img.future{max-width:600px}summary{cursor:pointer;color:#075cab;font-weight:600}</style><header><h1>Ảnh dự đoán — ảnh thực — sai khác</h1><p>Để xem hình đủ ba ô, mở phần Online hoặc Recursive đã đối chiếu dưới đây.</p><p>Thời gian hiển thị theo manifest, có múi giờ; không suy ra thời gian thu nhận từ tên ảnh.</p><nav><a href="#online">Online có ảnh thực</a><a href="#recursive">Recursive có ảnh thực</a><a href="#future">Tương lai chưa có ảnh thực</a></nav></header><main>'+''.join(sections)+'</main></html>'
    with output.open('x',encoding='utf-8') as stream:
        stream.write(html)
    return output,counts
