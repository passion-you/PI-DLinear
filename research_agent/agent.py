"""Bounded related-work search with a journal of draft, debug, and improve actions."""

import argparse
import json
import os
import re
import sys
import time
import xml.etree.ElementTree as ET
from datetime import date
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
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
    endpoint = os.environ.get("AGENT_PLAN_URL")
    if not endpoint or attempt == 0:
        return options[attempt % len(options)]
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
    return options[attempt % len(options)]


def search(focuses, budget, offline=False):
    records = {}
    seen_ids = set()
    journal = []
    # The first pass drafts one query per branch; later passes address the least-covered branch.
    progress = [0] * len(focuses)
    coverage = [0] * len(focuses)
    engines = {"crossref": crossref, "arxiv": arxiv}
    for step in range(0 if offline else budget):
        idx = min(range(len(focuses)), key=lambda i: (progress[i] > 0, coverage[i], progress[i], i))
        focus = focuses[idx]
        prior = progress[idx]
        engine = "crossref" if prior % 2 == 0 else "arxiv"
        query = choose_query(focus, engine, prior // 2, journal)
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
        coverage[idx] += len(selected)
        journal.append({**event, "received": len(results), "selected": selected})
        if engine == "arxiv" and step + 1 < budget:
            time.sleep(3)
    return sorted(records.values(), key=lambda item: -item["relevance"]), journal


def render(config, online, journal, as_of, offline):
    lines = [
        "# 相关工作检索 Agent 进展综述", "",
        f"检索记录日期 {as_of}。模式：{'离线证据回放' if offline else '在线检索'}。",
        "", "## 研究任务", "", config["task"], "",
        "## 检索过程", "",
        "| 步骤 | 决策 | 分支 | 工具 | 查询或恢复信息 | 返回 / 新增 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for event in journal:
        state = f'{event["received"]} / {len(event["selected"])}' if "received" in event else "—"
        lines.append(f'| {event.get("step", "—")} | {event["action"]} | {event["focus"]} | '
                     f'{event.get("engine", "planner")} | '
                     f'{evidence_text(event.get("detail", event.get("query", "")))} | {state} |')
    if not journal:
        lines.append("| — | replay | 全部分支 | 证据快照 | 无网络请求 | — |")
    lines += ["", "## 人工核对的近邻工作", "",
              "| 来源 | 已公开的技术 | 对候选方案的约束 |",
              "| --- | --- | --- |"]
    for item in config["reviewed"]:
        lines.append(f'| [{evidence_text(item["label"])}]({item["url"]}) | '
                     f'{evidence_text(item["finding"])} | {evidence_text(item["boundary"])} |')
    lines += ["", "## 在线候选记录", "",
              "以下结果按分支关键词匹配排序，标题与元数据用于人工筛选。", ""]
    lines += [
        f'- [{evidence_text(item["title"])}]({item["url"]})，{item["year"] or "年份待核"}，'
        f'{item["source"]}，{item["focus"]}，关键词命中 {item["relevance"]}。'
        for item in online
    ]
    if not online:
        lines.append("本次运行没有生成在线候选记录。")
    lines += ["", "## 迭代后的候选创新", "", *config["decision"], "",
              "## 验证设计及证据边界", "", *config["validation"], ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "topic.json")
    parser.add_argument("--report", type=Path, default=Path("agent_progress.md"))
    parser.add_argument("--journal", type=Path, default=Path("agent_run.json"))
    parser.add_argument("--budget", type=int, choices=range(1, 17), default=8,
                        metavar="1..16")
    parser.add_argument("--as-of", type=date.fromisoformat, default=date.today())
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if not config["focuses"]:
        parser.error("config must include at least one focus")
    online, journal = search(config["focuses"], args.budget, args.offline)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.journal.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(render(config, online, journal, args.as_of, args.offline),
                           encoding="utf-8")
    args.journal.write_text(json.dumps({"date": str(args.as_of), "offline": args.offline,
                                        "events": journal, "candidates": online},
                                       ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{len(online)} online candidates, {len(config['reviewed'])} reviewed sources")
    print(f"Report: {args.report} | Journal: {args.journal}")
    if not args.offline and not any(event.get("received", 0) for event in journal):
        print("All online queries returned zero records or failed. Review the journal.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
