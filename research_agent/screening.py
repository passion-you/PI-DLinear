"""Conservative, explainable title/abstract screening. No network or model required."""

import re
from collections import Counter


DOMAIN = r"\b(?:GPUs?|graphics processing units?|data[- ]?cent(?:er|re)s?|AIDCs?)\b"
DEVICE = r"\b(?:CPUs?|(?:MP)?SoCs?|processors?|chips?)\b"
POWER = r"\b(?:power|wattage|electrical demand)\b"
PREDICT = r"\b(?:forecast(?:s|ing|ed)?|predict(?:s|ing|ion|ions|ive|ed)?)\b"

# Match *terms* only. The last column contains search seeds, not claims of novelty.
FEATURES = {
    "interval": ("区间预测", r"\b(?:prediction intervals?|conformal prediction|predictive intervals?)\b",
                 '"power forecasting" "prediction interval"'),
    "thermal": ("热引导", r"\b(?:thermal[- ](?:guided|guidance|aware|constraint[s]?)|temperature[- ]guided)\b",
                '"power forecasting" "thermal constraint"'),
    "nodes": ("双热节点", r"\b(?:two[- ]node|dual[- ]node|2R2C|coupled thermal nodes)\b",
              '"GPU memory" "thermal model" "two-node"'),
    "fault": ("传感器故障", r"\b(?:sensor (?:bias|faults?|drift|failures?)|faulty sensors?|telemetry faults?)\b",
              '"temperature sensor" "fault isolation"'),
    "multiple": ("多假设或集合估计", r"\b(?:multiple[- ](?:models?|hypotheses)|set[- ]membership|fault hypotheses)\b",
                 '"sensor bias" "set membership" "fault tolerant control"'),
    "meter": ("配电测量", r"\b(?:PDUs?|power distribution units?|rack[- ]level power meters?)\b",
              '"power distribution unit" "thermal model" "sensor bias"'),
    "budget": ("功率预算或限制", r"\b(?:power (?:budget(?:s|ing)?|caps?|capping|reservations?)|power[- ]limited)\b",
               '"power budget" "temperature sensor" "robust control"'),
    "increment": ("共享或恒定增量", r"\b(?:shared|common|constant) (?:power )?increment\b",
                  '"thermal constraints" "power allocation" "common increment"'),
    "binding": ("约束定位", r"\b(?:binding|active|limiting) constraints?\b",
                '"power budget" "binding constraint" "temperature"'),
}

# A candidate can trigger a warning only if *that record alone* contains all terms.
IDEAS = (
    ("只给 GPU 功率预测增加区间", {"interval"}),
    ("只把热引导和区间预测组合", {"thermal", "interval"}),
    ("只用多假设识别温度传感器异常", {"fault", "multiple"}),
    ("在多种故障解释下计算共享功率增量并定位限制来源", {"fault", "multiple", "budget", "increment", "binding"}),
)


def has(pattern, text):
    return bool(re.search(pattern, text, flags=re.I))


def feature_hits(item):
    """Preserve exact, zero-based character spans in the source journal."""
    hits = {}
    for key, (_, pattern, _) in FEATURES.items():
        for field in ("title", "abstract"):
            match = re.search(pattern, item.get(field) or "", flags=re.I)
            if match:
                hits[key] = dict(field=field, start=match.start(), end=match.end(),
                                 term=match.group())
                break
    return hits


def classify(item):
    """Require task + domain in the same title or sentence to reduce GPU-as-tool hits."""
    title = item["title"]
    for i, sentence in enumerate([title, *re.split(r"(?<=[.!?])\s+", item.get("abstract") or "")]):
        source = "题名" if i == 0 else f"摘要第 {i} 句"
        domain = re.search(DOMAIN, sentence, flags=re.I)
        if not domain:
            continue
        power = re.search(POWER, sentence, flags=re.I)
        prediction = re.search(PREDICT, sentence, flags=re.I)
        if power and prediction:
            return "forecast", f"{source}共现 {domain.group()}、{power.group()}、{prediction.group()}"
        for key in ("fault", "meter", "budget"):
            term = re.search(FEATURES[key][1], sentence, flags=re.I)
            if term:
                return "control", f"{source}共现 {domain.group()}、{term.group()}"
    if has(f"{DOMAIN}|{DEVICE}", title) and has(r"\b(?:thermal|temperature|power|energy)\b", title):
        return "adjacent", "题名指向芯片热或功率研究，未定位目标预测或控制任务"
    return "excluded", "未满足场景与任务共现规则，GPU 可能只用于计算"


def canonical(url):
    clean = url.lower().rstrip("/")
    return re.sub(r"v\d+$", "", clean) if "arxiv.org/abs/" in clean else clean


def analyze(candidates, events, reviewed):
    steps = {url: e.get("step") for e in events for url in e.get("selected", [])}
    known = {canonical(item["url"]) for item in reviewed}
    rows = []
    for number, item in enumerate(candidates, 1):
        group, reason = classify(item)
        rows.append(dict(id=f"R{number:02}", title=item["title"], url=item["url"],
                         step=steps.get(item["url"]), group=group, reason=reason,
                         has_abstract=bool(item.get("abstract")),
                         reviewed=canonical(item["url"]) in known,
                         hits=feature_hits(item) if group in {"forecast", "control"} else {}))
    retained = [r for r in rows if r["group"] in {"forecast", "control"}]
    decisions = []
    for idea, required in IDEAS:
        support = [r["id"] for r in retained if required.issubset(r["hits"])
                   and ("interval" not in required or r["group"] == "forecast")]
        decisions.append(dict(idea=idea, requires=sorted(required), sources=support))
    missing = [key for key in FEATURES if not any(key in r["hits"] for r in retained)]
    queries = [dict(feature=key, query="GPU data center " + FEATURES[key][2]) for key in missing]
    if not missing and not decisions[-1]["sources"]:
        queries.append(dict(feature="joint", query='GPU "fault hypotheses" "common increment" "power budget"'))
    return dict(counts=dict(Counter(r["group"] for r in rows)),
                received=sum(e.get("received", 0) for e in events),
                candidates=rows, decisions=decisions, next_queries=queries)
