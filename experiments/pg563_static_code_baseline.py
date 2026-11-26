"""PG-563-SCB: deterministic file-only candidate evidence, no model runtime.

The frozen PG-561 candidate universe is read from authenticated metadata only.
Tensor rebuilds in the anonymous cache are discarded by a restricted decoder;
no storage bytes, model checkpoints, or package code are loaded/executed.
"""
from __future__ import annotations

import ast
from bisect import bisect_left
from collections import Counter, OrderedDict, defaultdict, deque
from datetime import datetime, timezone
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import pickle
import random
import statistics
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.cpg_engine.ast_dataflow import NodeType
from app.real_cpg_capacity_projection import _region_specs, _build_region, _line_starts, _exact_region, FUNCTION_TYPES
from app.research_ranking_metrics import roc_auc, summarize_ranking
import tree_sitter
import tree_sitter_javascript

EXPERIMENT = "PG-563-SCB-R1"
CACHE = Path("E:/blackboxanalyze-archive-20260909/pg561-resumable-cache-v1")
OUT = ROOT / "artifacts/pg563-static-code"
SEEDS = (55901, 55902, 55903)
ARMS = ("B0_STATIC", "B1_BINDING", "B2_WEAK_THRESHOLD", "B2_LABEL_SHUFFLE", "B2_NO_CHANGED_LINE")
REGION_BYTES = 20000
PARENTS = ("pg561_fss_report_v1", "pg561_fss_audit_v1", "pg561_fss_dataset_v1",
           "pg562_candidate_label_preflight_v5", "pg562_full_pair_diff_truth_v2")
FEATURES = ("effect", "dynamic_write", "call", "guard_context", "local_cfg_reachable", "source_sink_dfg")
PROMOTION = {k: False for k in ("training_promotion_allowed", "memory_promotion_allowed", "payload_catalog_promotion_allowed", "vulnerability_claim_allowed", "production_ready")}


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()


def read(path, verified=False):
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    if verified:
        assert d.get("content_sha256") == digest({k: v for k, v in d.items() if k != "content_sha256"}), str(path)
    return d


def write_new(path, body):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    d = dict(body)
    d["content_sha256"] = digest(body)
    with path.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(d, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
    return d


def guard_runtime(event, args):
    if event in {"socket.connect", "socket.bind", "socket.getaddrinfo", "subprocess.Popen", "os.system", "os.posix_spawn"}:
        raise RuntimeError("PG563 file-only boundary: " + event)
    if event == "import" and str(args[0]).split(".")[0] in {"torch", "transformers", "tensorflow", "onnxruntime", "sentence_transformers", "psycopg", "psycopg2"}:
        raise RuntimeError("PG563 prohibited runtime: " + str(args[0]))


def discard_tensor(*args):
    return None


class MetadataDecoder(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ("collections", "OrderedDict"):
            return OrderedDict
        if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
            return discard_tensor
        if module == "torch" and name in {"BoolStorage", "FloatStorage", "LongStorage"}:
            return str
        raise pickle.UnpicklingError("forbidden metadata global: " + module + "." + name)

    def persistent_load(self, pid):
        if not isinstance(pid, tuple) or pid[0] != "storage":
            raise pickle.UnpicklingError("not anonymous storage metadata")
        return None


def candidate_refs(manifest, expected):
    path = CACHE / manifest["cache_file"]
    assert manifest["cache_sha256"] == expected["anonymous_cache_sha256"] == sha(path)
    assert manifest["projection_digest"] == expected["projection_digest"]
    with zipfile.ZipFile(path) as z:
        data = z.read(next(n for n in z.namelist() if n.endswith("/data.pkl")))
    meta = MetadataDecoder(io.BytesIO(data)).load()
    assert meta["schema_version"] == "pg561-anonymous-shard-cache-v2"
    refs = list(dict.fromkeys(tuple(r) for r in meta["candidate_refs"]))
    assert len(refs) == expected["full_unique_candidate_count"]
    return refs


def adapters_from_literals():
    result = {}
    for name, symbol in (("pg547_oracle_pilot.py", "ADAPTERS"), ("pg548_oracle_expansion.py", "ADAPTERS"), ("pg554_real_pair_preflight.py", "EJS_ADAPTER")):
        tree = ast.parse((ROOT / "experiments" / name).read_text(encoding="utf-8"))
        for node in tree.body:
            names = [n.id for n in node.targets if isinstance(n, ast.Name)] if isinstance(node, ast.Assign) else [node.target.id] if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) else []
            if symbol in names:
                value = ast.literal_eval(node.value)
                for a in [value] if isinstance(value, dict) else value:
                    result[(a["package"], a["cve_id"])] = {k: a[k] for k in ("candidate_file", "candidate_target_lines")}
    assert len(result) == 8
    return result


def preflight():
    docs = {n: read(ROOT / "research" / (n + ".json"), True) for n in PARENTS}
    report, audit, dataset, pre, truth = (docs[n] for n in PARENTS)
    assert report["completed_runs"] == report["expected_runs"] == 9
    assert not audit["mismatches"] and audit["report_file_sha256"] == sha(ROOT / "research/pg561_fss_report_v1.json")
    assert audit["dataset_file_sha256"] == report["dataset_sha256"] == sha(ROOT / "research/pg561_fss_dataset_v1.json")
    assert pre["lineage"]["diff_truth_sha256"] == sha(ROOT / "research/pg562_full_pair_diff_truth_v2.json")
    assert pre["counts"]["diff_truth_nonempty_pairs"] == 78 and pre["counts"]["diff_truth_empty_pairs"] == 6
    assert dataset["split_contract"]["holdout_fit_count"] == 0
    counts = Counter(p["split"] for p in dataset["pairs"])
    assert counts["train"] == 72 and counts["dev"] == 12
    holdout = {p["pair_id"] for p in dataset["pairs"] if p["oracle_holdout"]}
    assert len(holdout) == 8 and not holdout.intersection(r["pair_id"] for r in pre["rows"])
    assert {r["pair_id"]: r["split"] for r in pre["rows"]} == {r["pair_id"]: r["split"] for r in dataset["pairs"] if not r["oracle_holdout"]}
    return docs


def graph_features(graph, complete_scopes=None):
    """Local may-reachability and same-scope def-use, never a runtime proof."""
    nodes = graph.nodes
    roots = {n.node_id for n in nodes.values() if n.node_type == NodeType.FUNCTION_DEF}
    if graph.entry_node_id is not None:
        roots.add(graph.entry_node_id)
    reachable = set(roots)
    todo = deque(roots)
    while todo:
        for nid in nodes[todo.popleft()].cfg_next:
            if nid in nodes and nid not in reachable:
                reachable.add(nid)
                todo.append(nid)
    sources = {n.node_id for n in nodes.values() if n.node_type in {NodeType.PARAMETER, NodeType.SOURCE_INPUT} and n.node_id in reachable}
    edges = defaultdict(list)
    reaching_cache = {}
    def reaches(use, variable):
        key = (use.node_id, variable)
        if key in reaching_cache:
            return reaching_cache[key]
        found, visited = set(), set()
        pending = list(use.cfg_prev)
        while pending:
            nid = pending.pop()
            if nid in visited or nid not in nodes:
                continue
            visited.add(nid)
            n = nodes[nid]
            if n.scope_qualname != use.scope_qualname:
                continue
            if variable in n.var_defs:
                found.add(nid)
            else:
                pending.extend(n.cfg_prev)
        reaching_cache[key] = found
        return found
    for n in nodes.values():
        for parent in n.dfg_sources:
            if parent in nodes and nodes[parent].scope_qualname == n.scope_qualname:
                variables = set(nodes[parent].var_defs).intersection(n.var_uses)
                if any(parent in reaches(n, variable) for variable in variables):
                    edges[parent].append(n.node_id)
    bound = set(sources)
    todo = deque(sources)
    while todo:
        for nid in edges[todo.popleft()]:
            if nid not in bound and nid in reachable:
                bound.add(nid)
                todo.append(nid)
    rows = []
    # Wrapped/chunked functions may have invented entry context: abstain on
    # their semantic features while preserving their static observations.
    for n in nodes.values():
        fact = n.semantic_fact
        effect = n.node_type in {NodeType.ASSIGNMENT, NodeType.STATE_MUTATION, NodeType.SINK_OPERATION, NodeType.RETURN_VAL, NodeType.CALL_EXPR}
        dynamic = bool(fact.get("computed_lhs") or fact.get("dynamic_key"))
        state = "reachable" if n.node_id in reachable else "unreachable"
        if complete_scopes is not None and n.scope_qualname not in complete_scopes:
            state = "unknown_region_context"
        features = [int(effect), int(dynamic), int(n.node_type == NodeType.CALL_EXPR), int(bool(n.control_dependencies)), int(state == "reachable"), int(effect and n.node_id in bound and state == "reachable")]
        rows.append({"key": (n.line_num, n.end_line, n.node_type.value), "features": features, "state": state,
                     "function": n.scope_qualname or "<module>", "bytes": [n.start_byte, n.end_byte]})
    return rows


def parse_features(source):
    parser = tree_sitter.Parser(tree_sitter.Language(tree_sitter_javascript.language()))
    syntax = parser.parse(source)
    specs, stats = _region_specs(source, syntax.root_node, REGION_BYTES)
    if len(source) <= REGION_BYTES:
        specs = [_exact_region(source, 0, len(source), "whole_file")]
    function_spans = set()
    stack = [syntax.root_node]
    while stack:
        node = stack.pop()
        if node.type in FUNCTION_TYPES:
            function_spans.add((node.start_byte, node.end_byte))
        stack.extend(node.named_children)
    starts = _line_starts(source)
    rows = []
    failures = []
    kinds = Counter()
    for i, spec in enumerate(specs):
        built = _build_region(source, "anonymous.js", spec, 0, starts)
        kinds[spec.kind] += 1
        if built.graph is None:
            failures.append({"region": i, "error": built.error})
        else:
            complete_scopes = None if spec.kind == "whole_file" else {
                n.scope_qualname for n in built.graph.nodes.values()
                if n.node_type == NodeType.FUNCTION_DEF and (n.start_byte, n.end_byte) in function_spans}
            rows.extend(graph_features(built.graph, complete_scopes))
    # A grammar error is never silently accepted as known reachability.
    if syntax.root_node.has_error:
        for row in rows:
            row["state"] = "unknown_syntax"
            row["features"][4:] = [0, 0]
    return {"rows": rows, "region_kinds": dict(kinds), "failures": failures, "region_stats": stats, "syntax_error": syntax.root_node.has_error}


def feature_protocol():
    return digest({str(p): sha(ROOT / p) for p in ("experiments/pg563_static_code_baseline.py", "app/cpg_engine/javascript_cpg.py", "app/cpg_engine/ast_dataflow.py", "app/real_cpg_capacity_projection.py")})


def prepare(docs):
    dataset = docs[PARENTS[2]]
    manifests = {}
    for path in sorted((CACHE / "manifests").glob("*.json")):
        m = read(path, True)
        manifests[(m["pair_id"], m["side"], m["cache_sha256"])] = m
    sources = {(r["package"], r["cve_id"]): r for r in read(ROOT / "research/pg543_dist_manifest_v1.json")["rows"]}
    fixed = {(r["package"], r["cve_id"]): r for r in read(ROOT / "research/pg544_fixed_manifest_v1.json")["rows"]}
    protocol = feature_protocol()
    records = []
    for pi, pair in enumerate(dataset["pairs"]):
        record = {k: pair[k] for k in ("pair_id", "package", "cve_id", "split", "oracle_holdout")}
        for side, manifest_rows in (("source", sources), ("fixed", fixed)):
            manifest = manifests[(pair["pair_id"], side, pair[side]["anonymous_cache_sha256"])]
            refs = candidate_refs(manifest, pair[side])
            tree = (ROOT / manifest_rows[(pair["package"], pair["cve_id"])]["extracted_path"]).resolve()
            by_file = defaultdict(list)
            for ref in refs:
                by_file[ref[0]].append(ref)
            features = {}
            file_rows = []
            for relative, file_refs in by_file.items():
                path = (tree / relative).resolve()
                assert path.is_relative_to(tree) and path.suffix in {".js", ".cjs", ".mjs"}
                source = path.read_bytes()
                source_hash = hashlib.sha256(source).hexdigest()
                cached = OUT / "features" / (digest([protocol, source_hash]) + ".json.gz")
                if cached.exists():
                    with gzip.open(cached, "rt", encoding="utf-8") as f:
                        parsed = json.load(f)
                else:
                    parsed = parse_features(source)
                    cached.parent.mkdir(parents=True, exist_ok=True)
                    with gzip.open(cached, "xt", encoding="utf-8") as f:
                        json.dump(parsed, f, separators=(",", ":"))
                keyed = defaultdict(list)
                for row in parsed["rows"]:
                    keyed[tuple(row["key"])].append(row)
                for ref in file_refs:
                    matched = keyed.get(tuple(ref[1:]), [])
                    if not matched:
                        typ = ref[3]
                        feat = [int(typ in {"Assignment", "StateMutation", "SinkOperation", "ReturnVal", "CallExpr"}), 0, int(typ == "CallExpr"), 0, 0, 0]
                        features[ref] = {"features": feat, "state": "unknown_mapping", "function": None, "bytes": None}
                    else:
                        signatures = {(tuple(r["features"]), r["state"], r["function"], tuple(r["bytes"])) for r in matched}
                        if len(signatures) == 1:
                            features[ref] = {k: matched[0][k] for k in ("features", "state", "function", "bytes")}
                        else:
                            features[ref] = {"features": [max(r["features"][i] for r in matched) for i in range(4)] + [0, 0], "state": "unknown_ambiguous_span", "function": None, "bytes": None}
                file_rows.append({"file": relative, "source_sha256": source_hash, "source_path": str(path), "feature_path": str(cached), "feature_sha256": sha(cached), "syntax_error": parsed["syntax_error"], "region_kinds": parsed["region_kinds"], "region_failure_count": len(parsed["failures"])})
            record[side] = {"refs": refs, "items": [features[r] for r in refs], "files": file_rows, "candidate_sha256": digest(refs), "parent_cache_sha256": manifest["cache_sha256"]}
        records.append(record)
        print(f"[PG563 features] {pi+1}/92 {pair['pair_id']} source={len(record['source']['refs'])} fixed={len(record['fixed']['refs'])}", flush=True)
    return records


def score(item, arm):
    f = item["features"]
    base = f[0] + f[1] + 0.5*f[2] + 0.25*f[3]
    if arm == "B0_STATIC":
        return base
    if item["state"] != "reachable":
        return 0.0
    return base + 0.5*f[4] + 2*f[5]


def ap_tied(scores, labels):
    """Threshold-group AP avoids favorable stable-order ties (same as PR steps)."""
    groups = defaultdict(lambda: [0, 0])
    for s, y in zip(scores, labels):
        groups[s][0] += int(y)
        groups[s][1] += 1
    total = sum(labels)
    if not total:
        return 0.0
    tp = count = 0
    area = 0.0
    for s in sorted(groups, reverse=True):
        pos, n = groups[s]
        tp += pos
        count += n
        area += pos/total * tp/count
    return area


def overlap(ref, anchors, tolerance=0):
    # PG562 emits sorted line arrays; preflight checks that contract.
    lines = anchors.get(ref[0], ())
    index = bisect_left(lines, ref[1]-tolerance)
    return index < len(lines) and lines[index] <= ref[2]+tolerance


def calibrate(records, truth, arm, seed):
    fit = [r for r in records if r["split"] in {"train", "dev"} and not r["oracle_holdout"]]
    assert len(fit) == 84
    tree_threshold = math.nextafter(max(statistics.mean(score(i, arm) for i in r["fixed"]["items"]) for r in fit if r["split"] == "dev"), math.inf)
    rows = {"train": [], "dev": []}
    exclusions = []
    for r in fit:
        anchors = truth.get((r["package"], r["cve_id"]), {})
        labels = [int(overlap(ref, anchors)) for ref in r["source"]["refs"]]
        if not any(labels) or all(labels):
            exclusions.append({"pair_id": r["pair_id"], "reason": "empty_or_no_contrast", "anchor_count": sum(map(len, anchors.values()))})
            continue
        if arm == "B2_LABEL_SHUFFLE":
            random.Random(str(seed)+r["pair_id"]).shuffle(labels)
        rows[r["split"]].extend(zip((score(i, arm) for i in r["source"]["items"]), labels))
    # Fixed small scalar grid; train nominates balanced-accuracy maximum,
    # dev resolves ties. No coefficient learning or neural training weights.
    grid = sorted({s for values in rows.values() for s, _ in values} | {6.0})
    def quality(threshold, values):
        pos = sum(y for _, y in values)
        neg = len(values)-pos
        return ((sum(s >= threshold and y for s, y in values)/pos if pos else 0) + (sum(s < threshold and not y for s, y in values)/neg if neg else 0))/2
    selected = max(grid, key=lambda t: (quality(t, rows["train"]), quality(t, rows["dev"]), t))
    return {"tree_threshold": tree_threshold, "candidate_threshold": selected, "fit_pair_ids": [r["pair_id"] for r in fit], "holdout_fit_count": 0, "weak_labels_are_reviewed_roots": False, "train_balanced_accuracy": quality(selected, rows["train"]), "dev_balanced_accuracy": quality(selected, rows["dev"]), "excluded": exclusions}


def rank_summary(scores, refs, anchors, items, tolerance=0):
    relevance = [3 if overlap(ref, anchors, tolerance) else 0 for ref in refs]
    result = summarize_ranking(scores, relevance, ks=(1, 5, 10, 25))
    result["coverage"] = bool(any(relevance))
    return result


def evaluate(records, adapters, arm, seed, calibration, shuffled_features=False):
    rows = []
    for r in records:
        if not r["oracle_holdout"]:
            continue
        a = adapters[(r["package"], r["cve_id"])]
        anchors = {a["candidate_file"]: a["candidate_target_lines"]}
        ss = []
        for side in ("source", "fixed"):
            items = list(r[side]["items"])
            if shuffled_features:
                random.Random(str(seed)+r["pair_id"]+side).shuffle(items)
            ss.append([score(i, arm) for i in items])
        scores, fixed_scores = ss
        side = r["source"]
        exact = rank_summary(scores, side["refs"], anchors, side["items"])
        near = rank_summary(scores, side["refs"], anchors, side["items"], 3)
        file_scores = defaultdict(list)
        funcs = defaultdict(list)
        relevant_funcs = set()
        for ref, item, s in zip(side["refs"], side["items"], scores):
            file_scores[ref[0]].append(s)
            if item["function"] is not None:
                key = (ref[0], item["function"])
                funcs[key].append(s)
                if overlap(ref, anchors):
                    relevant_funcs.add(key)
        file_metric = summarize_ranking([max(v) for v in file_scores.values()], [int(k in anchors) for k in file_scores], ks=(1,5))
        function_metric = summarize_ranking([max(v) for v in funcs.values()], [int(k in relevant_funcs) for k in funcs], ks=(1,5)) if relevant_funcs else None
        v, f = statistics.mean(scores), statistics.mean(fixed_scores)
        threshold = calibration["tree_threshold"]
        order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
        rows.append({"pair_id": r["pair_id"], "package": r["package"], "vulnerable_score": v, "fixed_score": f,
                     "target_direction_correct": v > f, "fixed_false_allow": f >= threshold, "vulnerable_allow": v >= threshold,
                     "exact": exact, "near": near, "file": file_metric, "function": function_metric,
                     "function_label_kind": "parser_scope_containing_existing_oracle_lines_not_reviewed_function_root",
                     "candidate_states": dict(Counter(i["state"] for i in side["items"])),
                     "top_candidates": [{"ref": side["refs"][i], "score": scores[i], **side["items"][i]} for i in order[:25]],
                     "weak_threshold_selected_candidates": sum(s >= calibration["candidate_threshold"] and item["state"] == "reachable" for s,item in zip(scores,side["items"]))})
    values = [s for r in rows for s in (r["vulnerable_score"], r["fixed_score"])]
    labels = [1, 0]*len(rows)
    mean = lambda key, sub=None: statistics.mean(r[sub][key] if sub else r[key] for r in rows)
    fp = sum(r["fixed_false_allow"] for r in rows)
    from app.research_ranking_metrics import average_precision
    metrics = {"pair_direction_rate": mean("target_direction_correct"), "negative_false_allow_count": fp,
               "fixed_control_clean_rate": 1-fp/len(rows), "risk_roc_auc": roc_auc(values, labels),
               "risk_average_precision": average_precision(values, labels), "risk_auprc_tie_grouped": ap_tied(values, labels),
               "zero_fp_vulnerable_recall": mean("vulnerable_allow") if fp == 0 else 0.0,
               "exact_mrr": mean("mrr", "exact"), "median_rank": statistics.median(r["exact"]["review_cost"] for r in rows),
               "exact_ndcg_at_5": mean("ndcg_at_5", "exact"), "target_coverage_rate": mean("coverage", "exact"),
               "review_at_5": mean("recall_at_5", "exact"), "file_mrr": mean("mrr", "file"), "near_mrr": mean("mrr", "near"),
               "function_mrr": statistics.mean(r["function"]["mrr"] if r["function"] else 0 for r in rows),
               "function_evaluable_count": sum(r["function"] is not None for r in rows)}
    for k in (1, 5, 10, 25):
        metrics[f"review_at_{k}"] = mean(f"recall_at_{k}", "exact")
    return {"rows": rows, "metrics": metrics}


def main():
    sys.addaudithook(guard_runtime)
    docs = preflight()
    assert all(lines == sorted(lines) for r in docs[PARENTS[4]]["records"] for lines in r["truth"].values())
    lineage = {n: sha(ROOT / "research" / (n+".json")) for n in PARENTS}
    reuse_path = ROOT / "research/pg563_scb_evidence_reuse_receipt_v1.json"
    reuse = read(reuse_path, True) if reuse_path.exists() else None
    plan = {"experiment_id": EXPERIMENT, "created_at": datetime.now(timezone.utc).isoformat(), "arms": ARMS, "seeds": SEEDS,
            "lineage": lineage, "feature_protocol": feature_protocol(), "features": FEATURES, "region_bytes": REGION_BYTES,
            "b0_formula": "effect + dynamic_write + .5 call + .25 guard_context",
            "b1_formula": "reachable ? B0 + .5 local_cfg_reachable + 2 source_sink_dfg : 0",
            "b2": "Same B1 ranking; train weak-label balanced accuracy threshold, dev tie-break; fixed-dev-only package threshold",
            "changed_line_ablation": "changed-line never enters feature vector; B2_NO_CHANGED_LINE is an identity negative control",
            "capability_gates": {"coverage": 1.0, "worst_exact_mrr": 0.5, "worst_review_at_5": 0.75, "worst_direction": 0.75, "worst_auroc": 0.75, "worst_zero_fp_recall": 0.5, "feature_shuffle_mrr_drop": 0.05},
            "scope": "file_only_candidate_evidence", "promotion": PROMOTION,
            "evidence_reuse_receipt_sha256": sha(reuse_path) if reuse else None,
            "anchor_membership": "equivalent sorted-line binary search"}
    plan_path = ROOT / "research/pg563_scb_plan_v1.json"
    if plan_path.exists():
        old = read(plan_path, True)
        assert old["feature_protocol"] == plan["feature_protocol"] and old["lineage"] == lineage, "frozen plan drift"
    else:
        write_new(plan_path, plan)
    OUT.mkdir(parents=True, exist_ok=True)
    evidence_path = OUT / "candidate_evidence_v1.json.gz"
    if reuse:
        tree = ast.parse(Path(__file__).read_text(encoding="utf-8"))
        functions = {n.name: digest(ast.dump(n, include_attributes=False)) for n in tree.body
                     if isinstance(n, ast.FunctionDef) and n.name in reuse["unchanged_semantic_functions"]}
        assert functions == reuse["unchanged_semantic_functions"], "source-feature or score semantics changed"
        assert sha(evidence_path) == reuse["evidence_sha256"]
        with gzip.open(evidence_path, "rt", encoding="utf-8") as f:
            records = json.load(f)
        assert len(records) == 92
        print("[PG563 reuse] 92/92 prepared pairs, verified immutable feature evidence", flush=True)
    else:
        records = prepare(docs)
        with gzip.open(evidence_path, "xt", encoding="utf-8") as f:
            json.dump(records, f, ensure_ascii=False, separators=(",", ":"))
    adapters = adapters_from_literals()
    truth = {(r["package"], r["cve_id"]): r["truth"] for r in docs[PARENTS[4]]["records"]}
    runs = []
    for arm in ARMS:
        for seed in SEEDS:
            calibration = calibrate(records, truth, arm, seed)
            result = evaluate(records, adapters, arm, seed, calibration)
            shuffled = evaluate(records, adapters, arm, seed, calibration, True)
            weak = []
            for r in records:
                if r["oracle_holdout"]:
                    continue
                anchors = truth.get((r["package"], r["cve_id"]), {})
                if not any(anchors.values()):
                    weak.append({"pair_id": r["pair_id"], "split": r["split"], "status": "empty_anchor", "exact": None, "near": None})
                    continue
                scores = [score(i, arm) for i in r["source"]["items"]]
                weak.append({"pair_id": r["pair_id"], "split": r["split"], "status": "weak_release_diff_not_reviewed_root",
                             "exact": rank_summary(scores, r["source"]["refs"], anchors, r["source"]["items"]),
                             "near": rank_summary(scores, r["source"]["refs"], anchors, r["source"]["items"], 3)})
            runs.append({"arm": arm, "seed": seed, "calibration": calibration, **result, "weak_anchors": weak,
                         "feature_shuffle": {"metrics": shuffled["metrics"], "mrr_drop": result["metrics"]["exact_mrr"]-shuffled["metrics"]["exact_mrr"],
                                             "interpretation": "feature-to-candidate correspondence permutation; not proof of vulnerability causality"}})
            print(f"[PG563 evaluate] {len(runs)}/15 {arm} seed={seed} MRR={result['metrics']['exact_mrr']:.4f}", flush=True)
    parent = docs[PARENTS[0]]
    deltas = []
    for run in runs:
        for a in parent["runs"]:
            if a["seed"] == run["seed"]:
                deltas.append({"arm": run["arm"], "parent_arm": a["arm"], "seed": run["seed"], "delta": {k: run["metrics"][k]-a["oracle"][k] for k in ("exact_mrr", "review_at_5", "pair_direction_rate", "risk_roc_auc", "risk_average_precision", "zero_fp_vulnerable_recall")}})
    all_items = [i for r in records for side in ("source", "fixed") for i in r[side]["items"]]
    states = Counter(i["state"] for i in all_items)
    gates = {"candidate_universe_preserved": True, "holdout_firewall": True,
             "mrr": min(r["metrics"]["exact_mrr"] for r in runs if r["arm"] in ARMS[:3]) >= .5,
             "review": min(r["metrics"]["review_at_5"] for r in runs if r["arm"] in ARMS[:3]) >= .75,
             "direction": min(r["metrics"]["pair_direction_rate"] for r in runs if r["arm"] in ARMS[:3]) >= .75,
             "auroc": min(r["metrics"]["risk_roc_auc"] for r in runs if r["arm"] in ARMS[:3]) >= .75,
             "zero_fp": min(r["metrics"]["zero_fp_vulnerable_recall"] for r in runs if r["arm"] in ARMS[:3]) >= .5,
             "causal_drop": min(r["feature_shuffle"]["mrr_drop"] for r in runs if r["arm"] in ARMS[:3]) >= .05}
    report = {"experiment_id": EXPERIMENT, "created_at": datetime.now(timezone.utc).isoformat(), "status": "completed_static_code_baseline_quarantine",
              "completed_runs": len(runs), "expected_runs": 15, "completed_pair_sides": len(records)*2, "expected_pair_sides": 184,
              "lineage": lineage, "plan_sha256": sha(plan_path), "runner_sha256": sha(Path(__file__)), "evidence_path": str(evidence_path), "evidence_sha256": sha(evidence_path),
              "coverage": {"candidate_count": len(all_items), "candidate_states": dict(states), "b1_semantic_coverage": states["reachable"]/len(all_items), "unknown_unreachable_abstain": True},
              "runs": runs, "pg561_deltas": deltas, "gates": gates, "capability_gate": False,
              "worst_run": min(({"arm": r["arm"], "seed": r["seed"], **r["metrics"]} for r in runs), key=lambda r: (r["exact_mrr"], r["pair_direction_rate"])),
              "limitations": ["Only candidate evidence; no CVE, vulnerability confirmation, exploitability or production claim.",
                  "Release-diff anchors are weak labels, not reviewed roots; empty/ambiguous samples are not fabricated.",
                  "CFG means intraprocedural may-reachability from a function entry, not proof that the application calls it.",
                  "DFG is same-scope parser def-use; heap aliases, dynamic calls and cross-region relations remain unknown.",
                  "All frozen candidates remain ranked; unknown/unreachable semantic candidates score zero and abstain from B1/B2 selection.",
                  "B2 scalar calibration cannot change MRR: no fitted coefficients or model weights. No changed-line feature exists, so its ablation is identity.",
                  "PG561 risk_average_precision uses stable ties; delta uses that same metric. Also report tie-grouped AUPRC.",
                  "Fixed-control clean means no candidate package flag on stored fixed sources; no behavior executed.",
                  "Function labels derive from candidate lines and parser scopes; they are not independently reviewed function roots."],
              "next_decision": "quarantine; review exact candidate/span mapping and unknown contexts before expanding deterministic semantics; do not promote",
              "runtime_policy": {"network_calls": 0, "package_code_executions": 0, "lifecycle_scripts_executed": False, "docker_started": False, "wire_created": 0, "payloads_generated": 0, "local_postgresql_persistence": False, "model_training_started": False, "neural_runtime_loaded": any(n.split('.')[0] in {'torch','transformers','tensorflow'} for n in sys.modules)},
              "artifact_persistence": {"mode": "file_only_explicit", "database_first": False, "file_fallback": False}, "promotion": PROMOTION, "local_only": True}
    assert not report["runtime_policy"]["neural_runtime_loaded"]
    assert lineage == {n: sha(ROOT / "research" / (n+".json")) for n in PARENTS}
    write_new(ROOT / "research/pg563_scb_report_v1.json", report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
