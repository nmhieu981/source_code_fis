"""Executable evidence audit, component experiments and honest run reports."""
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
import csv
import importlib.metadata
import json
import os
import platform
import shutil
import sys
import uuid
import numpy as np
import yaml
from .config import unresolved_fields
from .data import file_sha256
from .membership import gaussian
from .geometry.solution_space import solution_space
from .geometry.rule_domain import convex_polyhedron, box_domain
from .geometry.voxel import VoxelGrid
from .geometry.overlap import voxel_overlap, overlap_scalar
from .inference.co_spatial_cfis import infer_from_firing
from .rule_review import branch_truth_table
from .evaluation.timing import measure_stage


def write_json(path,value):
    def default(x):
        if isinstance(x,np.ndarray): return x.tolist()
        if isinstance(x,np.generic): return x.item()
        raise TypeError(type(x).__name__)
    Path(path).write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False,default=default),encoding="utf-8")


def new_run(output_root,kind):
    # UTC explicitly indicated; user-facing audit date comes from source manifest.
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run = Path(output_root)/f"{stamp}_{kind}_{uuid.uuid4().hex[:8]}"
    run.mkdir(parents=True,exist_ok=False)
    return run


def environment():
    packages = ("numpy","scipy","Pillow","PyYAML","pytest","matplotlib","adaptive-spatial-cfis")
    versions = {}
    for package in packages:
        try: versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError: versions[package] = None
    return {"python":sys.version,"executable":sys.executable,"platform":platform.platform(),"cpu":platform.processor(),
            "logical_cpu_count":os.cpu_count(),"dependencies":versions,"gpu":"not used",
            "threads_environment":{key:os.environ.get(key) for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS")},
            "timing_scope":"single-machine component validation; one timed run after one warmup; no benchmark speedup claim",
            "memory_scope":"tracemalloc allocations only; not whole-process peak RAM"}


def initialize_run(root,run,config):
    root = Path(root)
    (run/"effective_config.yaml").write_text(yaml.safe_dump(config,sort_keys=False),encoding="utf-8")
    write_json(run/"environment.json",environment())
    source = json.loads((root/"paper/author_source_manifest.json").read_text(encoding="utf-8"))
    for key in ("primary","reference_27"):
        entry = source[key]
        if file_sha256(root/entry["path"]) != entry["sha256"]:
            raise ValueError(f"source checksum mismatch for {key}; rerun source audit explicitly")
    source["implementation_hashes"] = {p.relative_to(root).as_posix():file_sha256(p) for p in sorted((root/"src").rglob("*.py"))}
    source["fixture_hashes"] = {p.relative_to(root).as_posix():file_sha256(p) for p in sorted((root/"data/fixtures").glob("*")) if p.is_file()}
    source["dependency_lock_hash"] = file_sha256(root/"requirements.lock") if (root/"requirements.lock").exists() else None
    source["git_commit"] = None
    source["git_note"] = "workspace had no Git repository; content hashes identify the actual code"
    write_json(run/"source_manifest.json",source)
    write_json(run/"availability.json",{"original_dataset":"missing","forecasts":"not produced",
               "model_metrics":"not measured","author_parity":"missing author code",
               "train_adaptation_inference_timing":"not measured","rule_counts":"not measured"})


def audit_sources(root,config,output_root):
    run = new_run(output_root,"audit")
    initialize_run(root,run,config)
    write_json(run/"audit.json",{"status":"component_validation_only","unresolved_fields":unresolved_fields(config),
                                "full_model":"blocked","reference27_full_text":"available_and_audited"})
    write_json(run/"decision_table.json",branch_truth_table())
    return run


def _comparison(reported,computed,tolerance):
    reported,computed = np.asarray(reported),np.asarray(computed)
    error = np.abs(reported-computed)
    cells = [{"row":int(index[0])+1,"column":int(index[1])+1,"paper_reported":float(reported[tuple(index)]),
              "computed_from_inputs":float(computed[tuple(index)]),"absolute_error":float(error[tuple(index)])}
             for index in np.argwhere(error > tolerance)]
    return {"max_absolute_error":float(error.max()),"tolerance":tolerance,"cells_beyond_tolerance":cells,"count":len(cells)}


def example_audit(root):
    root = Path(root)
    reported = json.loads((root/"data/fixtures/paper_reported.json").read_text())
    t = {k:np.array(v,dtype=float) for k,v in reported["tables"].items()}
    signed,absolute = t["2"]-t["1"], np.abs(t["2"]-t["1"])
    computed = {"1":t["1"],"2":t["2"],"3":absolute,"4":t["1"]/255,"5":t["2"]/255,"6":absolute/255,
                "7":gaussian(t["2"]/255,.551,.291),"8":gaussian(absolute/255,.353,.232)}
    comparisons = {k:_comparison(t[k],computed[k],0. if int(k) <= 3 else .00050000001) for k in t}
    # A rigorous envelope for m and sigma rounded to three decimals, plus reported output rounding.
    rounded_parameter_audit = {}
    for key,x,m,sigma in (("7",computed["5"],.551,.291),("8",computed["6"],.353,.232)):
        nearest = np.maximum(np.abs(x-m)-.0005,0)
        farthest = np.abs(x-m)+.0005
        low = np.exp(-.5*(farthest/(sigma-.0005))**2)-.0005
        high = np.exp(-.5*(nearest/(sigma+.0005))**2)+.0005
        bad = (t[key] < low) | (t[key] > high)
        rounded_parameter_audit[key] = {"count_outside_rounding_envelope":int(bad.sum()),
            "cells":[{"row":int(i)+1,"column":int(j)+1,"reported":float(t[key][i,j]),
                       "allowed_min":float(low[i,j]),"allowed_max":float(high[i,j])} for i,j in np.argwhere(bad)]}
    volumes = reported["volumes"]
    actual = [volumes["intersection"]/volumes[k] for k in ("actual_p","actual_q")]
    voxel = [volumes["intersection"]/volumes[k] for k in ("voxel_p","voxel_q")]
    ref = json.loads((root/"data/fixtures/reference27_reported.json").read_text())
    ref_result = infer_from_firing(np.array(ref["current"]),np.array(ref["firing"]),ref["beta"],
                                   ref["real_boundaries"],ref["hod_boundaries"],ref["h"],ref["h"],ref["gamma"])
    ref_diff = {name:{"paper_reported":ref[name+"_reported"],"computed_from_inputs":ref_result[name],
                      "max_abs_error":float(np.max(np.abs(np.array(ref[name+"_reported"])-ref_result[name])))}
                for name in ("interpolation","def_amplitude","def_hod","combined")}
    return {"kind":"component_validation","paper_reported":reported,"computed_from_inputs":computed,
            "table_comparisons":comparisons,"gaussian_rounding_envelope":rounded_parameter_audit,
            "signed_hod_vs_table3":_comparison(t["3"],signed,0),"signed_hod":signed,
            "omega_from_computed_memberships":solution_space(computed["7"],computed["8"]),
            "volume_ratios":{"paper_reported":volumes["ratios_reported"],"computed_from_paper_actual_denominators":actual,
                            "computed_from_paper_voxel_denominators":voxel,"decision_epsilon_0_8":"keep_both",
                            "our_measured":None,"reason":"Adaptive vertices/axis mapping unresolved"},
            "reference27_inference_from_supplied_firing":ref_diff,"author_code_parity":"not available"}


def geometry_experiment(run, *, max_voxels_per_chunk=100_000):
    """Synthetic pyramid with independent analytic S*h/3 oracle; not paper regions."""
    v = np.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0],[.5,.5,1]])
    pyramid = convex_polyhedron(v,[(0,1,2,3),(0,1,4),(1,2,4),(2,3,4),(3,0,4)],
                               interior=[.5,.5,.25],evidence="synthetic square pyramid with S=1,h=1; volume=1/3")
    box = box_domain([0,0,0],[1,1,1])
    records,timings = [],[]
    for theta in (.1,.05,.02,.01):
        grid = VoxelGrid.from_bounds([[0,1],[0,1],[0,1]],theta)
        voxel_overlap(pyramid,box,grid,max_voxels_per_chunk=max_voxels_per_chunk)  # explicit warmup
        with measure_stage(timings,f"voxel_theta_{theta}",io_included=False):
            result = voxel_overlap(pyramid,box,grid,max_voxels_per_chunk=max_voxels_per_chunk)
        record = {"theta":theta,"cells":grid.size,"max_voxels_per_chunk":max_voxels_per_chunk,"analytic_volume":1/3,"our_measured_volume":result.volume_p,
                  "relative_error_analytic_denominator":abs(result.volume_p-1/3)/(1/3),
                  "eq13_error_voxel_denominator":abs(1-(1/3)/result.volume_p),"grid_signature":grid.signature}
        if theta == .1:
            with measure_stage(timings,"scalar_reference_theta_0.1",io_included=False):
                scalar = overlap_scalar(pyramid,box,grid)
            record["scalar_reference_volume"] = scalar.volume_p
            if not np.isclose(result.volume_p,scalar.volume_p,rtol=1e-12,atol=1e-12):
                raise AssertionError("scalar/vector parity failed")
        records.append(record)
    for filename,rows in (("geometry_sensitivity.csv",records),("stage_timings.csv",timings)):
        fields = list(dict.fromkeys(key for row in rows for key in row))
        with (run/filename).open("w",newline="",encoding="utf-8") as stream:
            writer = csv.DictWriter(stream,fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    os.environ.setdefault("MPLCONFIGDIR", str((run/".matplotlib").resolve()))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes = plt.subplots(1,2,figsize=(10,4),layout="constrained")
    axes[0].plot([r["theta"] for r in records],[r["our_measured_volume"] for r in records],"o-",label="Voxel estimate")
    axes[0].axhline(1/3,color="black",linestyle="--",label="Analytic volume 1/3")
    axes[0].set(xlabel="Cell width theta",ylabel="Volume",title="Synthetic pyramid: component validation")
    axes[0].legend()
    axes[1].plot([r["theta"] for r in records],[100*r["relative_error_analytic_denominator"] for r in records],"o-")
    axes[1].set(xlabel="Cell width theta",ylabel="Absolute relative error (%)",title="Measured sensitivity; no monotonicity assumed")
    fig.savefig(run/"geometry_sensitivity.png",dpi=160)
    plt.close(fig)
    return records


def reproduce_example(root,config,output_root):
    run = new_run(output_root,"component_validation")
    initialize_run(root,run,config)
    report = example_audit(root)
    write_json(run/"example_audit.json",report)
    write_json(run/"computed_from_inputs.json",report["computed_from_inputs"])
    write_json(run/"decision_table.json",branch_truth_table())
    geometry = geometry_experiment(run,max_voxels_per_chunk=config["geometry"]["max_voxels_per_chunk"])
    write_json(run/"geometry_audit.json",geometry)
    make_report(run)
    return run


def make_report(run):
    run = Path(run)
    audit = json.loads((run/"example_audit.json").read_text(encoding="utf-8"))
    geometry = json.loads((run/"geometry_audit.json").read_text())
    lines = ["# Component validation report","", "This run validates independent kernels. It is not an exact reproduction or a trained forecast.","",
             "Both full PDFs are available. Author repositories were inaccessible (HTTP 404); original datasets, parity and end-to-end training remain unavailable.","",
             "## Adaptive Tables 1-8","","|Table|Max absolute error|Cells beyond printed rounding tolerance|","|---|---:|---:|"]
    for k,v in audit["table_comparisons"].items():
        lines.append(f"|{k}|{v['max_absolute_error']:.8g}|{v['count']}|")
    lines += ["","Tables 1-2 are transcribed inputs, not recalculated images. Table 3 uses explicit absolute-difference diagnostics; this does not resolve A01.",
              "Gaussian parameters were used exactly as printed. JSON records each discrepancy and a separate envelope allowing 0.0005 rounding in m/sigma and output.","",
              "## Quantities kept separate","","|Quantity|paper_reported|computed_from_paper|our_measured|","|---|---|---|---|",
              f"|Overlap ratios, actual denominators|0.074, 0.157|{audit['volume_ratios']['computed_from_paper_actual_denominators']}|not measured|",
              f"|Overlap ratios, voxel denominators|0.074, 0.157|{audit['volume_ratios']['computed_from_paper_voxel_denominators']}|not measured|",
              "|Forecast RMSE/R2/runtime|See original paper|not recomputed from original data|not measured|","",
              "## Reference [27] inference","","Reported firing strengths are inputs to Eqs.(12)-(18). These results validate arithmetic only, not the missing exterior-point transformation or author-code parity.","",
              "|Intermediate|Maximum absolute difference from printed result|","|---|---:|"]
    for key,value in audit["reference27_inference_from_supplied_firing"].items():
        lines.append(f"|{key}|{value['max_abs_error']:.8g}|")
    lines += ["","## Geometry validation","","Synthetic square pyramid, analytic volume=1/3. This is not a guessed Adaptive rule shape.","",
              "|theta|our_measured volume|relative error (analytic denominator)|","|---|---:|---:|"]
    for row in geometry:
        lines.append(f"|{row['theta']}|{row['our_measured_volume']:.9g}|{row['relative_error_analytic_denominator']:.6%}|")
    lines += ["","![Geometry sensitivity](geometry_sensitivity.png)","",
              "stage_timings.csv contains actual elapsed component times and peak traced allocations, excludes I/O, one warmup/one measurement. These measurements do not support the paper's speedup claims.","",
              "## Remaining work requiring scientific evidence","",
              "Resolve histogram bins/key/U, signed-vs-absolute HoD, Adaptive coordinate mapping, exterior shift, parameter comparisons and merge coefficient propagation, FWADAM+ feasible set/selection/penalty singularities, and original data/protocol. See docs/ambiguity_register.md and docs/final_audit.md.","",
              "No fabricated predictions, benchmark metrics, dataset manifest, rule counts, or optimizer parity are emitted."]
    (run/"reproduction_report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    return run/"reproduction_report.md"
