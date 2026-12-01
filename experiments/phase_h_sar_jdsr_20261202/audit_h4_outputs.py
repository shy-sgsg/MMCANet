"""独立复核 Phase H4 配对评价、bootstrap、checkpoint 与访问门控。"""
from __future__ import annotations
import argparse, csv, hashlib, json
from pathlib import Path
from typing import Any
import numpy as np
from experiments.phase_h_sar_jdsr_20261202.phase_h_protocols import verify_frozen_protocol

PACKAGE = Path(__file__).resolve().parent
REPO = PACKAGE.parents[1]
DEFAULT_PROTOCOL = REPO / "protocols/mmcanet_phase_h/phase_h_noise_robustness_v1_cuda.json"
DEFAULT_RUN = PACKAGE / "evidence/h4_noise_adaptation_20261202_cuda_v1"
REGIMES = ("L4_only", "L1_only", "mixed_equal")
METRICS = ("psnr_db", "rmse", "mae", "ssim", "edge_correlation", "edge_strength_absolute_ratio_deviation", "flat_region_mae", "background_mae", "bright_point_signed_mean_bias", "bright_point_absolute_mean_bias", "bright_point_pixel_mae", "prediction_clipped_fraction")
CONTRASTS = (("D_minus_A_L1", "mixed_equal", "L4_only", 1), ("C_minus_A_L1", "L1_only", "L4_only", 1), ("D_minus_A_L4", "mixed_equal", "L4_only", 4))

def read_json(path: Path) -> dict[str, Any]: return json.loads(path.read_text(encoding="utf-8"))
def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f: return list(csv.DictReader(f))
def sha(path: Path) -> str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""): h.update(block)
    return h.hexdigest()
def value(row: dict[str,str], metric: str) -> float:
    x=abs(float(row["edge_strength_ratio"])-1.0) if metric=="edge_strength_absolute_ratio_deviation" else float(row[metric])
    if not np.isfinite(x): raise ValueError(f"非有限指标：{metric}")
    return x
def estimate(rows, *, regime_a, regime_b, metric, look, seeds, groups, seed, resamples):
    values={}
    for row in rows:
        if row["regime"] not in (regime_a,regime_b) or int(row["looks"])!=look: continue
        key=(row["regime"],int(row["seed"]),int(row["group_id"]))
        if key in values: raise ValueError(f"重复统计键：{key}")
        values[key]=value(row,metric)
    expected={(reg,sd,group) for reg in (regime_a,regime_b) for sd in seeds for group in groups}
    if values.keys()!=expected: raise ValueError(f"统计配对不完整：{metric}/{look}")
    matrix=np.asarray([[values[(regime_a,sd,g)]-values[(regime_b,sd,g)] for g in groups] for sd in seeds],dtype=np.float64)
    rng=np.random.default_rng(seed)
    si=rng.integers(0,len(seeds),size=(resamples,len(seeds)))
    gi=rng.integers(0,len(groups),size=(resamples,len(groups)))
    draws=matrix[si[:,:,None],gi[:,None,:]].mean(axis=(1,2))
    lo,hi=np.percentile(draws,(2.5,97.5))
    return {"mean_difference":float(matrix.mean()),"ci95_lower":float(lo),"ci95_upper":float(hi),"per_seed_mean":{str(sd):float(matrix[i].mean()) for i,sd in enumerate(seeds)}}
def close(a,b): return bool(np.isclose(float(a),float(b),rtol=0,atol=1e-12))
def audit(run:Path, protocol_path:Path):
    protocol_bytes=protocol_path.read_bytes(); protocol=json.loads(protocol_bytes); run_manifest=read_json(run/"run_manifest.json")
    frozen=read_json(run/"all_checkpoints_frozen.json"); lock=read_json(run/"evaluation_open_lock.json")
    summary=read_json(run/"h4_statistical_summary.json"); decision=read_json(run/"h4_machine_decision.json")
    prefreeze=read_json(run/"pre_evaluation_gate_freeze.json"); source_hashes=read_json(run/"source_hashes.json")
    protocol_sha=verify_frozen_protocol(protocol.get("protocol_id", ""),protocol_bytes); seeds=[int(x) for x in protocol["training"]["seeds"]]
    start,stop=protocol["groups"]["evaluation"]["group_ids_half_open"]; groups=list(range(start,stop))
    looks=[int(x) for x in protocol["groups"]["evaluation"]["looks"]]
    if run_manifest["protocol_sha256"]!=protocol_sha or frozen["protocol_sha256"]!=protocol_sha or lock["protocol_sha256"]!=protocol_sha or prefreeze["protocol_sha256"]!=protocol_sha: raise ValueError("H4 protocol hash 不匹配")
    if source_hashes.get("protocol_sha256")!=protocol_sha or source_hashes.get("metric_contract_sha256")!=run_manifest.get("metric_contract_sha256"): raise ValueError("H4 source hash 清单的协议/metric contract 指纹不匹配")
    if prefreeze.get("evaluation_groups_generated") is not False or prefreeze.get("all_checkpoints_required_before_evaluation") is not True: raise ValueError("pre-evaluation freeze 不符合一次性开门要求")
    if run_manifest.get("group_roles_disjoint") is not True or run_manifest.get("h1_evaluation_groups_reused") is not False: raise ValueError("H4 group role/reuse flags 异常")
    if run_manifest.get("test_set_accessed") is not False or run_manifest.get("test_set_used") is not False or run_manifest.get("historical_test_or_confirmation_payload_accessed") is not False: raise ValueError("run manifest 保护访问 flags 异常")
    snapshot_manifest_path=run/"source_snapshot_manifest.json"
    snapshot_records={}
    if snapshot_manifest_path.exists():
        snapshot_manifest=read_json(snapshot_manifest_path)
        snapshot_records={item["path"]:item["sha256"] for item in snapshot_manifest.get("files",[])}
    for rel, expected_hash in source_hashes["code_source_sha256"].items():
        snapshot=run/"source_snapshot"/rel
        source_path=snapshot if snapshot.is_file() else REPO/rel
        if sha(source_path)!=expected_hash: raise ValueError(f"H4 运行源码 hash 不匹配：{rel}")
        if rel in snapshot_records and snapshot_records[rel]!=expected_hash: raise ValueError(f"H4 源码快照 manifest 与运行 hash 不一致：{rel}")
    if set(snapshot_records)-set(source_hashes["code_source_sha256"]): raise ValueError("H4 源码快照 manifest 含协议外文件")
    if frozen.get("all_checkpoints_frozen") is not True or frozen.get("checkpoint_count")!=len(REGIMES)*len(seeds): raise ValueError("H4 checkpoint freeze 不完整")
    if lock.get("open_count")!=1 or not lock.get("all_checkpoints_frozen") or not lock.get("must_not_be_repeated_or_used_for_tuning"): raise ValueError("评价开门次数/冻结条件不合规")
    if sorted(lock["evaluation_group_ids"])!=groups or sorted(lock["looks"])!=sorted(looks): raise ValueError("评价开门组/looks 与协议不一致")
    for field in ("test_set_accessed","test_set_used","historical_confirmation_payload_accessed","historical_confirmation_payload_used"):
        if lock.get(field) is not False: raise ValueError(f"访问保护字段异常：{field}")
    expected_cp={(reg,int(sd)) for reg in REGIMES for sd in seeds}; found=set(); cp_audit=[]
    for item in frozen["checkpoints"]:
        key=(item["method"],int(item["seed"]))
        if key not in expected_cp or key in found: raise ValueError(f"checkpoint key 异常：{key}")
        found.add(key); path=run/item["path"]
        observed=sha(path)
        if observed!=item["sha256"]: raise ValueError(f"checkpoint hash 不匹配：{path}")
        cp_audit.append({"regime":key[0],"seed":key[1],"sha256":observed})
    if found!=expected_cp: raise ValueError("checkpoint regime/seed 集合不完整")
    stage_rows=read_csv(run/"training_stage_summary.csv")
    if len(stage_rows)!=len(expected_cp) or {(r["regime"],int(r["seed"])) for r in stage_rows}!=expected_cp: raise ValueError("训练阶段记录集合不完整")
    if any(int(r["updates"])!=int(protocol["training"]["updates_per_regime_seed"]) for r in stage_rows): raise ValueError("训练更新数与冻结协议不同")
    expected_manifest_keys={(g,l) for g in groups for l in looks}
    for role in ("h4_evaluation_input_manifest.csv","h4_evaluation_mask_manifest.csv"):
        path=run/"manifests"/role; manifest=read_csv(path)
        keys={(int(r["group_id"]),int(r["looks"])) for r in manifest}
        if keys!=expected_manifest_keys or len(manifest)!=len(expected_manifest_keys): raise ValueError(f"evaluation {role} 覆盖异常")
    msum=read_json(run/"evaluation_manifest_summary.json")
    for k in ("input_path","mask_path"):
        path=run/msum[k]
        if sha(path)!=msum[k.replace("path","sha256")]: raise ValueError(f"evaluation manifest hash 不匹配：{k}")
    rows=read_csv(run/"evaluation_per_group_metrics.csv")
    expected={(reg,sd,g,look) for reg,valid_looks in (("L4_only",(1,4)),("L1_only",(1,)),("mixed_equal",(1,4))) for sd in seeds for g in groups for look in valid_looks}
    observed=set(); scene_by_group={}
    for row in rows:
        if row.get("method")!="EDSR_joint": raise ValueError("H4 evaluation method 字段异常")
        key=(row["regime"],int(row["seed"]),int(row["group_id"]),int(row["looks"]))
        if key in observed or key not in expected: raise ValueError(f"重复或协议外逐组指标：{key}")
        observed.add(key)
        old_scene=scene_by_group.setdefault(key[2],row["scene_type"])
        if old_scene!=row["scene_type"]: raise ValueError(f"同一 group 的 scene_type 不配对：{key[2]}")
        for metric in METRICS: value(row,metric)
    if observed!=expected or len(rows)!=1920: raise ValueError(f"评价行不完整：expected={len(expected)}, actual={len(rows)}")
    seed=int(protocol["decision_rules"]["seed"]); resamples=int(protocol["decision_rules"]["resamples"])
    comps={}
    for label,a,b,look in CONTRASTS:
        comps[label]={metric:estimate(rows,regime_a=a,regime_b=b,metric=metric,look=look,seeds=seeds,groups=groups,seed=seed,resamples=resamples) for metric in ("psnr_db",*protocol["decision_rules"]["guardrails"].keys())}
    for label,_,_,_ in CONTRASTS:
        for metric,e in comps[label].items():
            official=summary["comparisons"][label][metric]
            for field in ("mean_difference","ci95_lower","ci95_upper"):
                if not close(e[field],official[field]): raise ValueError(f"獨立 bootstrap 與官方摘要不一致：{label}/{metric}/{field}")
    rules=protocol["decision_rules"]; primary=comps["D_minus_A_L1"]; shift=comps["C_minus_A_L1"]; retention=comps["D_minus_A_L4"]
    def guards(comp):
        out={}
        for metric,rule in rules["guardrails"].items():
            v=comp[metric][rule["endpoint"]]; bound=float(rule.get("min",rule.get("max")))
            out[metric]=v>=bound if "min" in rule else v<=bound
        return out
    pg=guards(primary); sg=guards(shift); rg=guards(retention)
    primary_ok=(primary["psnr_db"]["mean_difference"]>=float(rules["l1_gain_mean_min_db"]) and primary["psnr_db"]["ci95_lower"]>float(rules["l1_gain_ci95_lower_gt_db"]) and all(pg.values()))
    shift_ok=(shift["psnr_db"]["mean_difference"]>=float(rules["l1_gain_mean_min_db"]) and shift["psnr_db"]["ci95_lower"]>float(rules["l1_gain_ci95_lower_gt_db"]) and all(sg.values()))
    retention_ok=(retention["psnr_db"]["ci95_lower"]>=float(rules["l4_retention_ci95_lower_gt_db"]) and all(rg.values()))
    if decision["mixed_training_l1_gain_supported"]!=primary_ok or decision["training_noise_mismatch_supported"]!=shift_ok or decision["mixed_training_l4_retention_supported"]!=retention_ok: raise ValueError("独立 decision 与机器决策不一致")
    return {"schema_version":1,"audit_status":"PASS","audit_script_sha256":sha(Path(__file__)),"protocol_id":protocol["protocol_id"],"protocol_sha256":protocol_sha,"evaluation_integrity":{"rows":len(rows),"unique_keys":len(observed),"expected_rows":len(expected),"seeds":seeds,"groups":len(groups),"looks":looks,"evaluation_open_count":lock["open_count"],"test_set_accessed":False,"historical_confirmation_payload_accessed":False,"evaluation_input_manifest_sha256":sha(run/msum["input_path"]),"evaluation_mask_manifest_sha256":sha(run/msum["mask_path"]),"run_source_hashes_match":True,"verified_source_hash_count":len(source_hashes["code_source_sha256"]),"prefreeze_group_access_was_false":True},"checkpoint_integrity":{"count":len(cp_audit),"all_hashes_match":True,"checkpoints":cp_audit},"independent_bootstrap":{"seed":seed,"resamples":resamples,"comparisons":comps},"independent_decisions":{"mixed_training_l1_gain_supported":primary_ok,"training_noise_mismatch_supported":shift_ok,"mixed_training_l4_retention_supported":retention_ok,"guardrails":{"D_minus_A_L1":pg,"C_minus_A_L1":sg,"D_minus_A_L4":rg},"matches_machine_decision":True}}
def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("--run-dir",type=Path,default=DEFAULT_RUN); p.add_argument("--protocol",type=Path,default=DEFAULT_PROTOCOL); p.add_argument("--output",type=Path)
    a=p.parse_args(); result=audit(a.run_dir.resolve(),a.protocol.resolve()); out=a.output.resolve() if a.output else a.run_dir.resolve()/"h4_independent_audit.json"
    if out.exists(): raise FileExistsError(f"拒绝覆盖既有审计文件：{out}")
    out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"audit_status":result["audit_status"],"output":str(out),"decisions":result["independent_decisions"]},ensure_ascii=False,indent=2))
if __name__=="__main__": main()
