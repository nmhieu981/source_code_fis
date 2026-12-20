"""Inspect an ABCD checkpoint's latest observed pair without retraining."""
import csv
import json
from pathlib import Path
import numpy as np

from .variant_model import VariantModel
from .four_point_rules import domain as abcd_domain, firing as abcd_firing
from .thesis_chapter2 import domain as chapter2_domain, firing as chapter2_firing, is_flat, prism_membership
from .domain_inspection import classify_points,classify_projection,count_points
from .audit import new_run,write_json,environment
from .data import file_sha256
from .dataset import protect_raw_output
from .variant_plots import _pyplot


def inspect(checkpoint, output, *, height=None, tolerance=1e-10, max_display=2500, run_directory=None, loaded_model=None):
    """height=None: base_projection policy (pixel in domain iff its vertical line
    meets the domain). height=z in [0,1]: legacy height_slice policy at that z."""
    mode = 'base_projection' if height is None else 'height_slice'
    if mode == 'height_slice' and (not np.isfinite(height) or not 0 <= height <= 1):
        raise ValueError('height in [0,1] or None required')
    if type(max_display) is not int or max_display < 1:
        raise ValueError('max_display>0 required')
    protect_raw_output(output)
    model = VariantModel.load(checkpoint) if loaded_model is None or not loaded_model.picture else loaded_model
    if model.picture and height is None:
        tolerance = 0.0  # exact PFS base test, matching picture_membership
    if not model.four_point:
        raise ValueError('requires user_abcd_fwadam_v4 checkpoint; six-boundary checkpoints are not converted')
    domain,firing = (chapter2_domain,chapter2_firing) if model.chapter2 else (abcd_domain,abcd_firing)
    previous,current = [pair[0] for pair in model.observations]
    hod = model._hod(previous,current)
    # Drawn z: the base plane z=0 for projections, else the chosen slice height.
    points = np.column_stack([hod.ravel(),current.ravel(),np.full(current.size,0. if height is None else height)])
    if run_directory is None:
        run = new_run(output,'abcd_3d')
    else:
        protect_raw_output(run_directory)
        run = Path(run_directory)
        run.mkdir(parents=True,exist_ok=False)
    selected = np.linspace(0,len(points)-1,min(max_display,len(points)),dtype=int)
    union = np.zeros(len(points),dtype=bool)
    rows,shapes,display = [],[],[]
    flat_rules = []
    for j, rule in enumerate(model.rules):
        if model.chapter2 and is_flat(rule):
            flat_rules.append(rule.rule_id)  # Zero-volume line/plane rule: no polyhedron to draw.
            continue
        shape = domain(rule)
        labels = (classify_projection(shape,points[:,:2],tolerance=tolerance) if mode == 'base_projection'
                  else classify_points(shape,points,tolerance=tolerance))
        if model.picture:
            from .picture_inference import picture_membership
            pfs = picture_membership([rule.parameters],current.ravel(),hod.ravel(),model.config['picture']['neutral_share'])
            if mode == 'base_projection':
                labels = pfs['position'][:,0]
        union |= labels >= 0
        counts = count_points(labels)
        # Direct min(mu_amplitude,mu_HoD) at the pixel itself, no Step 4.1 movement.
        membership = prism_membership(tuple(float(p) for p in rule.parameters[:8]),points[:,:2])
        positive_membership = int(np.count_nonzero(membership > 0))
        if model.picture:
            beta = model.parameters['beta'][:,j,:]
            positive = int(((pfs['q'][:,0,:]*beta).sum(axis=1) > 0).sum())
        else:
            positive = int(np.count_nonzero(firing([rule],current,hod)[:,0] > 0))
        row = dict(rule_id=rule.rule_id,**counts,positive_membership=positive_membership,positive_firing=positive)
        rows.append(row)
        shapes.append(shape)
        display.append(dict(rule_id=rule.rule_id,counts=counts,positive_membership=positive_membership,positive_firing=positive,
            vertices=shape.vertices.tolist(),faces=[[int(i) for i in face] for face in shape.faces],labels=labels[selected].tolist(),
            parameters=rule.parameters.tolist()))
        np.save(run/f'{rule.rule_id}_classification.npy',labels.reshape(current.shape),allow_pickle=False)
    if not rows and model.picture:
        write_json(run/'summary.json',dict(variant=model.config['project']['variant_name'],
            flat_rules_not_drawn=flat_rules, note='No positive-volume rules; see picture_summary.json.'))
        return run
    if not rows:
        raise ValueError('every rule has zero volume; nothing to draw in 3D')
    with (run/'point_counts.csv').open('w',newline='',encoding='utf-8') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    summary = dict(checkpoint=str(Path(checkpoint).resolve()),checkpoint_sha256=file_sha256(checkpoint),
        variant=model.config['project']['variant_name'],source_observations=[p[1] for p in model.observations],
        config=model.config,image_shape=list(current.shape),count_mode=mode,height=height,tolerance=tolerance,
        axes=['signed_HoD' if model.signed_fcm else 'absolute_HoD','amplitude','membership_height'],total_pixels=len(points),
        in_any_rule=int(union.sum()),outside_all_rules=int((~union).sum()),
        count_scope='all pixels of latest checkpoint pair; overlaps counted once in union; per-rule counts may overlap',
        display_sample=len(selected),display_sampling='evenly spaced flat pixel indices, deterministic',
        note=('base_projection: a pixel belongs to a rule iff the vertical line through (HoD, amplitude) meets the closed '
              'domain, i.e. it projects into the base rectangle; labels 1/0/-1 = inside/on edge/outside the projection. '
              'Pixels are drawn on z=0. positive_membership counts min(mu_amplitude,mu_HoD)>0 at the pixel itself; '
              'positive_firing counts firing>0 after the Step 4.1 movement and is not a domain count.'
              if mode == 'base_projection' else
              'height_slice: every pixel is placed at the chosen z and tested against the 3D domain. At z=0 contained '
              'pixels lie on the base face: boundary, not strict 3D interior. Positive firing counts are independent of height.'),
        paper_parity=False,rules=rows,flat_rules_not_drawn=flat_rules)
    if model.picture:
        summary['picture'] = True
        summary['note'] = 'PFS: positive_firing counts S_ij > 0 at original points. 3D viewer excludes flat rules.'
    write_json(run/'summary.json',summary)
    write_json(run/'environment.json',environment())
    write_json(run/'implementation_hashes.json',{p.name:file_sha256(p) for p in
        [Path(__file__),Path(__file__).with_name('domain_inspection.py'),Path(__file__).with_name('four_point_rules.py'),Path(__file__).with_name('thesis_chapter2.py'),Path(__file__).with_name('abcd_3d_view.html')]})
    np.save(run/'display_pixel_indices.npy',selected,allow_pickle=False)
    best = int(np.argmax([row['inside_including_boundary'] for row in rows]))
    plt = _pyplot(run)
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    fig = plt.figure(figsize=(11,7),layout='constrained')
    ax = fig.add_subplot(111,projection='3d')
    shape = shapes[best]
    ax.add_collection3d(Poly3DCollection([shape.vertices[list(face)] for face in shape.faces],alpha=.16,
                                       facecolor='#3c91c4',edgecolor='#246486',linewidth=.6))
    labels = np.asarray(display[best]['labels'])
    names = (('Inside base projection','On base edge','Outside') if mode == 'base_projection'
             else ('Strict interior','Boundary','Outside'))
    for value,name,color,marker in zip((1,0,-1),names,('#13824b','#d59100','#bf4050'),('o','^','x')):
        subset = points[selected][labels==value]
        if len(subset): ax.scatter(*subset.T,s=9,c=color,marker=marker,label=name,alpha=.65)
    all_xyz = np.vstack([points[selected],shape.vertices])
    for setter,axis in zip((ax.set_xlim,ax.set_ylim,ax.set_zlim),range(3)):
        low,high = all_xyz[:,axis].min(),all_xyz[:,axis].max();pad=max((high-low)*.06,.01)
        setter(low-pad,high+pad)
    ax.set(xlabel='Signed HoD (scale -1..1)' if model.signed_fcm else 'Absolute HoD (scale 0..1)',ylabel='Amplitude (scale 0..1)',zlabel='Membership height z')
    row = rows[best]
    where = 'projection onto base' if mode == 'base_projection' else f'slice z={height:g}'
    ax.set_title(f"{row['rule_id']} | {where} | in + edge: {row['inside_including_boundary']}/{len(points)}\n"
                 f"inside: {row['strictly_inside']} | edge: {row['boundary']} | outside: {row['outside']}\n"
                 f"Shown {len(selected)} pixels; counts use all pixels of checkpoint pair",fontsize=11)
    ax.legend(loc='upper left');ax.view_init(elev=24,azim=-55)
    fig.savefig(run/'domain_3d.png',dpi=150);plt.close(fig)
    payload = dict(points=points[selected].tolist(),rules=display,selected=best,summary=summary)
    template = (Path(__file__).with_name('abcd_3d_view.html')).read_text(encoding='utf-8')
    data = json.dumps(payload,ensure_ascii=False,allow_nan=False).replace('<','\\u003c')
    (run/'domain_3d.html').write_text(template.replace('__DATA__',data),encoding='utf-8')
    return run

