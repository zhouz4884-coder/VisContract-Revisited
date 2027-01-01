"""R16 S4.4. Read only the pinned R15 F01 public development score summaries.

python -B r15_bridge.py /path/to/R15/F01 [--output /path/to/bridge_report.json]
"""
import argparse
import csv
import hashlib
import io
import json
import math
import zipfile
from collections import Counter
from pathlib import Path
from statistics import fmean


F01 = Path(__file__).resolve().parents[2] / "R15" / "F01"
OUTPUT = Path(__file__).resolve().parents[1] / "private" / "bridge_report.json"
CSV_SHA = "b9de4eb6fa1bd3d4a1d0724f3919d3b9aafed0bb46ef8f20849680f6967ed3a2"
MEMBER_SHA = {"E":"9c36604db5e18e24590b8c28d05a708e29c345b1ecb1e941d9962f7b4fdcb5c0",
              "Q":"d54a2bf1e256399abe73f5eeaa925eac27893c9af63b28c411167009e0f82033"}
ARMS = {"E":("BF", "GL", "GG", "unit_GL", "unit_GG"),
        "Q":("BF", "raw", "half", "full", "unit_raw", "unit_half", "unit_full", "equal", "head", "dKN")}
N = 96


def verify(ok, why):
    if not ok:
        raise ValueError(why)


def read(root):
    data = (root / "public" / "new_scores.csv").read_bytes()
    verify(hashlib.sha256(data).hexdigest() == CSV_SHA, "F01 score file mismatch")
    scores = {}
    for row in csv.DictReader(io.StringIO(data.decode("utf-8-sig"))):
        k = row["model"], int(row["j"]), row["arm"]
        verify(k not in scores, "duplicate score key")
        scores[k] = {f:float(v) for f,v in row.items() if f not in ("j","model","arm")}
    expected = {(m,j,a) for m in ARMS for j in range(N) for a in ARMS[m]}
    verify(set(scores)==expected, "score coverage differs")
    records = {}
    with zipfile.ZipFile(root / "records.zip") as archive:
        for m in ARMS:
            digest = hashlib.sha256()
            records[m] = []
            for j in range(N):
                name = f"public/new{m}/{j:03}.json"
                raw = archive.read(name)
                digest.update((hashlib.sha256(raw).hexdigest()+"  "+name+"\n").encode())
                r = json.loads(raw)
                verify((r["model"],r["j"])==(m,j) and set(r["arms"])==set(ARMS[m]),
                       "mismatched public member")
                for a,arm in r["arms"].items():
                    score = scores[m,j,a]
                    verify(all(math.isfinite(v) for v in score.values()), "nonfinite score")
                    verify(score["U"]==min(score["first"],score["second"]) and
                           0<=score["U"]<=max(score["first"],score["second"])<=100,
                           "dual-question U identity failed")
                    verify(score["both"]==score["exact1"]*score["exact2"], "joint exact mismatch")
                    verify(all(score[k]==arm[k] for k in ("cut1","cut2","same1","KL1")),
                           "score file and member disagree")
                    verify(all(arm["cut"+str(i+1)] in (0,1) and
                               (not arm["cut"+str(i+1)] or step==24)
                               for i,step in enumerate(arm["steps"])), "cut/steps mismatch")
                records[m].append(r)
            verify(digest.hexdigest()==MEMBER_SHA[m], "public members differ from pinned records")
            verify(len({r["input"] for r in records[m]})==N, "nonunique input digests")
    verify(all(e["input"]==q["input"] for e,q in zip(records["E"],records["Q"])),
           "different public inputs")
    for r in records["E"]:
        verify(r["first"]["same"]==(r["fork"]!=0) and
               (r["split"] is None)==(r["fork"] is None) and
               (r["split"] is None or r["split"]["prefix_length"]==r["fork"]),
               "recorded fork inconsistent with prefix")
    return scores, records


def fork(rows, field):
    steps = [r[field] for r in rows]
    return dict(no_recorded_fork=steps.count(None), at_zero=steps.count(0),
                later=sum(k is not None and k>0 for k in steps))


def summarize(scores, records):
    out = {}
    for model,rows in records.items():
        arms = {}
        for a in ARMS[model]:
            obs = [r["arms"][a] for r in rows]
            s = [scores[model,j,a] for j in range(N)]
            cuts = [sum(v[k] for v in obs) for k in ("cut1","cut2")]
            arms[a] = dict(U=fmean(v["U"] for v in s),
                           first=fmean(v["first"] for v in s),
                           second=fmean(v["second"] for v in s),
                           both_exact=sum(int(v["both"]) for v in s),
                           cut=cuts, both_uncut=sum(not (v["cut1"] or v["cut2"]) for v in obs),
                           diagnostic_agrees=sum(v["diagnostic"]["agrees"] for v in obs),
                           same=[sum(v[k] for v in obs) for k in ("same1","same2")])
        out[model] = dict(n=N, arms=arms, fork=fork(rows,"fork"),
                          raw_N_counts=dict(sorted(Counter(r["N"] for r in rows).items())))
        if model=="Q":
            out[model]["unit_fork"] = fork(rows,"unit_fork")
    return out


def report(root):
    scores, records = read(root)
    return dict(
        scope="R16 S4.4，R15 F01 公开开发双问的描述性复核。没有新增推理，不计入 R16 检验。",
        decision="不具备四问机制对照条件。保留原双问 U 和分叉、截断汇总，不构造四问，不把 GL/GG 的 U 差解释为 R16 写入或读取效应。",
        sources=dict(release="R15/F01", scores="public/new_scores.csv", sha256=CSV_SHA,
                     archive="records.zip", members="public/new{E,Q}/{000..095}.json",
                     member_list_sha256=MEMBER_SHA,
                     digest_rule="Each model separately, SHA256 of ascending sha256sum-format lines.",
                     score_rows=len(scores), paired_input_digests=N),
        definitions=dict(U="逐记录 min(first, second)，0–100。表内为 96 条记录均值，first/second 是问题得分。",
                         both_exact="两问都精确命中的记录数。cut、same 按第一问和第二问分别计数。",
                         stop="cut=1 的记录均为 24 步。both_uncut 只计未标截断的双问。无原始 EOS 记录，不能按 R16 的 8 词元停止协议重判。",
                         fork="原始 fork 字段按空值、0、正值计数。E 的分叉位置与 split.prefix_length 一致，first.same 与 fork 不等于 0 一致。",
                         layout="raw_N_counts 仅保留 N 的数值分布。未提供自然与受控版式标签或配对关系。",
                         answer_space="只见双问分数、精确命中、截断和相同标志。首词是否落入合法答案集合不可核验，diagnostic_agrees 与 same 均不能替代。",
                         alignment="输入摘要能在 E、Q 间配对。无同事实四问、共同候选词元及位置、逐候选分数矩阵。不可计算 m、Γ、物理 d 或等曝光读出对照。"),
        legal_first_token=None, natural_layout_contrast=None, comparable_four_question_sets=0,
        models=summarize(scores,records))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=F01)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    result = report(args.root)
    payload = (json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n").encode()
    args.output.parent.mkdir(exist_ok=True,parents=True)
    if args.output.exists():
        verify(args.output.read_bytes()==payload, "refusing to replace another report")
    else:
        with args.output.open("xb") as f:
            f.write(payload)
    print(json.dumps(dict(verified_rows=result["sources"]["score_rows"],
                          comparable_four_question_sets=result["comparable_four_question_sets"],
                          sha256=hashlib.sha256(payload).hexdigest())))
