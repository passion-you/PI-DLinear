"""Bounded related-work search with a journal of draft, debug, and improve actions."""

import argparse
import hashlib
import json
import os
import re
import sys
import time
import xml.etree.ElementTree as ET
from datetime import date
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

if __package__:
    from .screening import FEATURES, analyze, classify
else:
    from screening import FEATURES, analyze, classify

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "evidence" / "agent-run.json"
ATOM = {"a": "http://www.w3.org/2005/Atom"}


def fetch(url, payload=None, key=None):
    headers = {"User-Agent": "PI-DLinear-Course-Research/1.0"}
    if payload is not None:
        headers["Content-Type"] = "application/json"
    if key:
        headers["Authorization"] = f"Bearer {key}"
    data = None if payload is None else json.dumps(payload).encode()
    with urlopen(Request(url, data=data, headers=headers), timeout=12) as response:
        return response.read()


def clean(value):
    return " ".join(re.sub(r"<[^>]+>", " ", value or "").split())


def entry(title, url, year, abstract, source, identifier=None):
    return dict(title=clean(title), url=url, year=year, abstract=clean(abstract),
                source=source, identifier=identifier or url)


def crossref(query):
    params = urlencode({"query.bibliographic": query, "rows": 6,
                        "select": "title,DOI,published,abstract,URL"})
    data = json.loads(fetch(f"https://api.crossref.org/works?{params}"))
    return [
        entry(item["title"][0], f'https://doi.org/{item["DOI"]}',
              str(item.get("published", {}).get("date-parts", [[""]])[0][0]),
              item.get("abstract", ""), "Crossref", item["DOI"])
        for item in data["message"]["items"] if item.get("title") and item.get("DOI")
    ]


def arxiv(query):
    params = urlencode({"search_query": query, "max_results": 6,
                        "sortBy": "relevance"})
    root = ET.fromstring(fetch(f"https://export.arxiv.org/api/query?{params}"))
    return [
        entry(item.findtext("a:title", "", ATOM),
              item.findtext("a:id", "", ATOM).replace("http:", "https:", 1),
              item.findtext("a:published", "", ATOM)[:4],
              item.findtext("a:summary", "", ATOM), "arXiv",
              item.findtext("a:doi", "", {**ATOM, "arxiv": "http://arxiv.org/schemas/atom"}))
        for item in root.findall("a:entry", ATOM)
        if item.findtext("a:title", "", ATOM) != "Error"
    ]


def title_key(title):
    return re.sub(r"[^a-z0-9]+", "", title.lower())


def score(record, focus):
    body = f'{record["title"]} {record["abstract"]}'.lower()
    if not any(term in body for term in focus["required_any"]):
        return 0
    return sum(bool(re.search(r"\b" + re.escape(term) + r"\b", body))
               for term in focus["terms"])


def evidence_text(value):
    return " ".join(value.split()).replace("|", "&#124;").replace("[", "&#91;").replace("]", "&#93;")


def choose_query(focus, engine, attempt, journal):
    options = focus[engine]
    tried = {e.get("query") for e in journal if e.get("engine") == engine}
    fallback = next((q for q in options if q not in tried), None)
    if not fallback:
        return None
    endpoint = os.environ.get("AGENT_PLAN_URL")
    if not endpoint or attempt == 0:
        return fallback
    prompt = dict(task=focus["name"], options=options,
                  previous_queries=[step["query"] for step in journal if "query" in step])
    payload = {
        "model": os.environ.get("AGENT_PLAN_MODEL", "local-model"),
        "messages": [
            {"role": "system", "content": "Pick one query for the research task. "
             "Return only its zero-based integer index. Prefer an untried query."},
            {"role": "user", "content": json.dumps(prompt, ensure_ascii=False)},
        ],
        "temperature": 0,
    }
    try:
        response = json.loads(fetch(endpoint, payload, os.environ.get("AGENT_PLAN_KEY")))
        selection = int(response["choices"][0]["message"]["content"].strip())
        if 0 <= selection < len(options) and options[selection] not in prompt["previous_queries"]:
            return options[selection]
    except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
        journal.append({"action": "debug", "focus": focus["name"],
                        "detail": f"Planner fallback ({type(error).__name__})"})
    return fallback


def search(focuses, budget):
    records = {}
    seen_ids = set()
    journal = []
    # The first pass drafts one query per branch; later passes address the least-covered branch.
    progress = [0] * len(focuses)
    coverage = [0] * len(focuses)
    engines = {"crossref": crossref, "arxiv": arxiv}
    for step in range(budget):
        ranked = sorted(range(len(focuses)), key=lambda i: (progress[i] > 0, coverage[i], progress[i], i))
        query = None
        for idx in ranked:
            focus, prior = focuses[idx], progress[idx]
            for engine in (("crossref", "arxiv") if prior % 2 == 0 else ("arxiv", "crossref")):
                query = choose_query(focus, engine, prior // 2, journal)
                if query:
                    break
            if query:
                break
        if not query:
            break  # Budget is an upper bound. Do not pay for duplicate requests.
        action = "draft" if prior == 0 else "improve"
        progress[idx] += 1
        event = dict(step=step + 1, focus=focus["name"], action=action,
                     engine=engine, query=query)
        for retry in range(2):
            try:
                results = engines[engine](query)
                break
            except (HTTPError, URLError, TimeoutError, ValueError, ET.ParseError) as error:
                transient = not isinstance(error, HTTPError) or error.code in {429, 500, 502, 503, 504}
                journal.append({**event, "action": "debug", "retry": retry,
                                "detail": str(error)[:180]})
                results = []
                if retry or not transient:
                    break
                time.sleep(2)
        selected = []
        for record in results:
            name = title_key(record["title"])
            unique_id = record["identifier"].lower().rstrip("/")
            relevance = score(record, focus)
            if relevance < focus["minimum"] or not name:
                continue
            if name in records or unique_id in seen_ids:
                continue
            records[name] = {**record, "relevance": relevance, "focus": focus["name"]}
            seen_ids.add(unique_id)
            selected.append(record["url"])
        # Background material stays inspectable but cannot make a branch look covered.
        direct = sum(classify(r)[0] in {"forecast", "control"}
                     for r in records.values() if r["url"] in selected)
        coverage[idx] += direct
        journal.append({**event, "received": len(results), "selected": selected, "direct": direct})
        if engine == "arxiv" and step + 1 < budget:
            time.sleep(3)
    return sorted(records.values(), key=lambda item: -item["relevance"]), journal


def automatic_sections(result):
    """Derive all screening and follow-up statements from this run, never the reviewed list."""
    groups = {"forecast": "直接相关", "control": "直接相关", "adjacent": "相邻工作", "excluded": "排除"}
    rows = result["candidates"]
    direct = [r for r in rows if r["group"] in {"forecast", "control"}]
    lines = [
        "## 候选文献筛选", "",
        "程序先按检索分支的关键词筛选并去重，再要求同一题名或同一摘要句中同时出现 GPU 或数据中心场景，"
        "以及功率预测或传感器故障、配电测量、功率限制等任务线索。芯片功耗与热设计研究另列为相邻工作。"
        "只在算力或耗时说明里提到 GPU 的工作容易误入第一轮，第二轮旨在减少这类误判。", "",
        "| 编号 | 文献 | 检索步骤 | 判断 | 程序依据 |", "| --- | --- | ---: | --- | --- |",
    ]
    for row in rows:
        title = evidence_text(row["title"])
        why = evidence_text(row["reason"]) + ("，无摘要" if not row["has_abstract"] else "")
        lines.append(f'| {row["id"]} | [{title}]({row["url"]}) | {row["step"] or "—"} '
                     f'| {groups[row["group"]]} | {why} |')
    if not rows:
        lines.append("| — | 无候选文献 | — | 待补查 | 检查查询及网络状态 |")
    lines += [
        "", "## 技术特征对照", "",
        "只核对直接相关候选。命中栏列出首次匹配的原词及位置，待核栏表示未匹配或缺少摘要。"
        "题名和摘要无法替代全文，关键词共现也不能证明两种技术具有相同的机制。", "",
        "| 技术特征 | 题名或摘要命中 | 待核文献 |", "| --- | --- | --- |",
    ]
    for key, (name, _, _) in FEATURES.items():
        matches, unknown = [], []
        for row in direct:
            hit = row["hits"].get(key)
            if hit:
                field = "题名" if hit["field"] == "title" else "摘要"
                matches.append(f'{row["id"]} {field}「{evidence_text(hit["term"])}」')
            else:
                unknown.append(row["id"])
        lines.append(f'| {name} | {"、".join(matches) or "未命中"} | {"、".join(unknown) or "—"} |')
    lines += [
        "", "## 创新方向筛选", "",
        "程序仅在**同一条记录**出现所需全部术语时提示重合。不同论文各自命中一项，不会被合并视作同一方法。", "",
        "| 待检查的构想 | 共现证据 | 建议 |", "| --- | --- | --- |",
    ]
    for decision in result["decisions"]:
        refs = "、".join(decision["sources"])
        suggestion = "已有重合线索，不宜单独作为创新点，先核对原文" if refs else "资料不足，需查全文与其他来源"
        lines.append(f'| {decision["idea"]} | {refs or "未找到单篇共现"} | {suggestion} |')
    lines += ["", "### 建议补查的关键词", "",
              "以下检索式由当前证据缺口生成，本次未执行。新检索结果可能改变筛选判断。", ""]
    for item in result["next_queries"]:
        key = item["feature"]
        name = FEATURES[key][0] if key in FEATURES else "联合机制"
        lines.append(f'- {name}　`{item["query"]}`')
    if not result["next_queries"]:
        lines.append("已找到术语共现记录，下一步应核对原文的输入、约束、控制动作和实验设定。")
    return lines


def manual_table(rows):
    lines = ["| 来源 | 已公开的技术 | 对候选方案的约束 |", "| --- | --- | --- |"]
    for item in rows:
        lines.append(f'| [{evidence_text(item["label"])}]({item["url"]}) | '
                     f'{evidence_text(item["finding"])} | {evidence_text(item["boundary"])} |')
    return lines


def render(config, snapshot, result, args):
    def relative(path, to):
        return Path(os.path.relpath(path.resolve(), to.resolve())).as_posix()

    def link(label, path):
        return f"[{label}]({quote(relative(path, args.report.parent), safe='/.-_')})"

    source = (args.snapshot or SOURCE) if args.offline else args.journal
    journal_links = [link("原始检索日志", source)]
    if args.analysis:
        journal_links.append(link("分析结果", args.analysis))
    journal_links.extend([link("筛选规则", HERE / "screening.py"), link("检索程序", HERE / "agent.py")])
    replay = f'py -3.12 research_agent/agent.py --offline --as-of {result["analysis_date"]}'
    if source.resolve() != SOURCE.resolve():
        replay += f' --snapshot "{relative(source, HERE.parent)}"'
    if args.config.resolve() != (HERE / "topic.json").resolve():
        replay += f' --config "{relative(args.config, HERE.parent)}"'
    replay += ' --report replay.md --analysis replay.json'
    rows, counts = result["candidates"], result["counts"]
    direct = counts.get("forecast", 0) + counts.get("control", 0)
    journal = snapshot["events"]
    queries = sum("received" in item for item in journal)
    overlap = sum(item["reviewed"] for item in rows)
    mode = "离线重放，未发起新请求" if result["replay"] else "在线检索"
    vetted = config["reviewed"]
    papers = [s for s in vetted if "patents.google.com/" not in s["url"]]
    patents = [s for s in vetted if "patents.google.com/" in s["url"]]
    lines = [
        "# GPU 功率预测相关工作进展综述", "",
        f'原始检索日期 {snapshot["date"]}，分析日期 {result["analysis_date"]}。本次为{mode}。', "",
        config["task"], "",
        f"**检索结果**　{queries} 次查询合计返回 {result['received']} 条记录，返回数按次累加。"
        f"经关键词初筛和去重后保留 {len(rows)} 篇候选。二次筛选得到 {direct} 篇直接相关论文、"
        f"{counts.get('adjacent', 0)} 篇相邻工作，排除 {counts.get('excluded', 0)} 篇。", "",
        "[研究进展](#研究进展) · [检索过程](#检索过程) · [候选筛选](#候选文献筛选) · "
        "[特征对照](#技术特征对照) · [方向筛选](#创新方向筛选) · [重放方法](#重放方法)", "",
        "## 研究进展", "",
        f'以下内容来自 {link("人工复核笔记", args.config)}，由程序汇总。'
        f"其中 {overlap} 条与检索候选的 DOI 或 arXiv 链接重合，不能重复计数。", "",
        *config.get("synthesis", []), "",
        *manual_table(papers), "",
    ]
    if patents:
        lines += [f"<details><summary>补充参考 · 人工复核的 {len(patents)} 件专利公开文本</summary>",
                  "", *manual_table(patents), "", "</details>", ""]
    lines += [
        "## 检索过程", "",
        "初次查询（draft）覆盖各分支，改进查询（improve）优先补查覆盖较少的分支。"
        "出现请求错误时记录恢复过程（debug）。表中“新增”指该次查询首次纳入候选池的记录，不代表最终相关篇数。",
        "", "| 步骤 | 决策 | 分支 | 工具 | 查询或恢复信息 | 返回 / 新增 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for event in journal:
        state = f'{event["received"]} / {len(event["selected"])}' if "received" in event else "—"
        lines.append(f'| {event.get("step", "—")} | {event["action"]} | {event["focus"]} | '
                     f'{event.get("engine", "planner")} | '
                     f'{evidence_text(event.get("detail", event.get("query", "")))} | {state} |')
    if not journal:
        lines.append("| — | — | — | — | 无查询记录 | — |")
    lines += ["", *automatic_sections(result), "", "## 重放方法", "",
              "在仓库根目录用 Python 3.12 运行，仅需标准库。离线模式从原日志读取候选与事件，并用当前规则重新分析。"
              "原日志保留初筛后的候选，无法恢复未保存的检索结果。", "",
              "```powershell",
              replay,
              "py -3.12 -m unittest discover -s research_agent -p test_*.py", "```", "",
              " · ".join(journal_links), "",
              "分析文件记录候选编号、首次检索步骤以及命中词在原始题名或摘要中的起止字符位置。"
              "字符位置从 0 开始，结束位置不包含在内。新一轮在线检索将按直接相关的新增数调度分支，"
              "因此与按初筛入选数调度的旧日志可能不同。", "",
              "## 迭代后的候选创新", "",
              link("课程创新原型与实测", HERE.parent / "innovation.md") + " · " +
              link("逐项现有技术对照", HERE / "prior_art.md"), "",
              "以下为本课程项目的方案与验证计划。程序的术语筛查只用于选择核对重点。"
              "当前原型只验证部分环节，完整机架控制效果及专利新颖性仍待核实。", "",
              "\n\n".join(config["decision"]), "", "### 后续验证计划", "",
              "\n\n".join(config["validation"]), ""]
    return "\n".join(lines)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8", newline="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "topic.json")
    parser.add_argument("--report", type=Path, default=Path("agent_progress.md"))
    parser.add_argument("--journal", type=Path, help="save search events or a copy of the replay")
    parser.add_argument("--analysis", type=Path, help="save matched terms, offsets and suggestions")
    parser.add_argument("--budget", type=int, choices=range(1, 17), default=8, metavar="1..16")
    parser.add_argument("--as-of", type=date.fromisoformat, default=date.today())
    parser.add_argument("--offline", action="store_true", help="reanalyze saved candidates without network calls")
    parser.add_argument("--snapshot", type=Path, help="source journal for --offline (default: evidence/agent-run.json)")
    args = parser.parse_args()
    if args.snapshot and not args.offline:
        parser.error("--snapshot requires --offline")
    if not args.offline and not args.journal:
        args.journal = Path("agent_run.json")
    source = args.snapshot or SOURCE
    outputs = [p.resolve() for p in (args.report, args.journal, args.analysis) if p]
    if len(set(outputs)) != len(outputs) or args.config.resolve() in outputs:
        parser.error("report, journal, analysis and config must use separate paths")
    if args.offline and source.resolve() in outputs:
        parser.error("replay must not overwrite the input journal")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if not config["focuses"]:
        parser.error("config must include at least one focus")
    if args.offline:
        snapshot = json.loads(source.read_text(encoding="utf-8"))
        if args.as_of < date.fromisoformat(snapshot["date"]):
            parser.error("analysis cannot precede the source search")
    else:
        candidates, journal = search(config["focuses"], args.budget)
        snapshot = dict(date=str(args.as_of), offline=False, events=journal, candidates=candidates)
    result = analyze(snapshot["candidates"], snapshot["events"], config["reviewed"])
    # Normalize JSON keys/whitespace so Windows and Unix checkouts yield the same fingerprint.
    source_json = json.dumps(snapshot, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    result.update(analysis_date=str(args.as_of), source_date=snapshot["date"], replay=args.offline,
                  source_json_sha256=hashlib.sha256(source_json.encode("utf-8")).hexdigest())
    if args.analysis:
        write_json(args.analysis, result)
    if args.journal:
        write_json(args.journal, {**snapshot, "offline": True, "replayed_on": str(args.as_of)}
                   if args.offline else snapshot)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(render(config, snapshot, result, args), encoding="utf-8", newline="\n")
    print(f'{len(snapshot["candidates"])} candidates, {result["counts"]}, {len(config["reviewed"])} reviewed sources')
    print(f"Report: {args.report}")
    if not args.offline and not result["received"]:
        print("All online queries returned zero records or failed. Review the journal.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
