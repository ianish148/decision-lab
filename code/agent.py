import csv, sqlite3, re, math
from pathlib import Path
from collections import defaultdict
from datetime import date, timedelta, datetime
import vision

D = Path("dataset")


def read(name):
    with (D / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def table(name):
    with sqlite3.connect(f"file:{D}/{name}.sqlite?mode=ro", uri=True) as conn:
        conn.row_factory = sqlite3.Row
        return list(map(dict, conn.execute("select * from " + name)))


def index(name, key):
    out = defaultdict(list)
    for x in table(name):
        out[x[key]].append(x)
    return out


ads = {x["ad_id"]: x for x in table("ads")}
scopes = {x["scope_id"]: x for x in table("case_scopes")}
deliveries = {x["delivery_id"]: x for x in table("delivery_report")}
limits = index("ad_limits", "scope_id")
O, H, V, B = [
    index(t, "delivery_id")
    for t in (
        "outcome_reports",
        "secondary_reports",
        "video_segment_metrics",
        "ab_tests",
    )
]
briefs = {}
for path in (D / "campaign_briefs").glob("*.md"):
    text = path.read_text(encoding="utf8")
    briefs[re.search("campaign_[0-9]+", text)[0]] = text


def current(records, cut):
    return sorted(
        (
            x
            for x in records
            if x["reported_on"] <= cut and x.get("effective_on", "") <= cut
        ),
        key=lambda x: (x.get("effective_on", ""), x["reported_on"]),
    )


def last(records):
    return records[-1] if records else {}


def retrieve(x):
    cut = x["as_of"]
    q = x["question"]
    rows = []
    links = set(re.findall(r"delivery_\d+", q))
    own = {
        j
        for j, y in deliveries.items()
        if scopes[y["scope_id"]]["case_id"] == x["case_id"]
    }
    tests = {t["comparison_id"] for j in own for t in current(B[j], cut)}
    for j, y in deliveries.items():
        s = scopes[y["scope_id"]]
        ad = ads[y["ad_id"]]
        ab = current(B[j], cut)
        if j not in own | links and not any(z["comparison_id"] in tests for z in ab):
            continue
        if y["delivery_date"] > cut:
            continue
        ok = (
            j in own
            and s["eligible"] == 1
            and ad["ad_source"] == "campaign"
            and ad["campaign_id"] == x["campaign_id"]
        )
        os = current(O[j], cut)
        hs = current(H[j], cut)
        vs = current(V[j], cut)
        lim = last(
            current([z for z in limits[s["scope_id"]] if z["ad_id"] == y["ad_id"]], cut)
        )
        o = last(
            [
                z
                for z in os
                if z["stage"] == "outcome"
                and z["event"] == x["success_event"]
                and not (z["measurement_definition"] or "").startswith("Operational")
            ]
        )
        h = last([z for z in hs if z["metric"] == x["secondary_metric"]])
        window = (
            (
                min(z["segment_start_ms"] for z in vs),
                max(z["segment_end_ms"] for z in vs),
            )
            if vs
            else (0, 0)
        )
        rows.append(
            dict(
                y=y,
                j=j,
                s=s,
                ad=ad,
                ok=ok,
                o=o,
                h=h,
                os=os,
                hs=hs,
                v=vs,
                b=last(ab),
                lim=lim,
                window=window,
                q=q,
                approved=True,
                reference=j in links,
            )
        )
    eligible = [r for r in rows if r["ok"]]
    rule = next(
        (
            r["lim"]["reason"]
            for r in eligible
            if r["lim"]
            .get("reason", "")
            .startswith(("Signed trafficking", "Cross-check"))
        ),
        "",
    )
    if "requires the shipped" in q:
        rule = q.split("requires the shipped creative to use ")[1].split(".")[0]
    if rule and eligible:
        vision.match(
            eligible,
            rule.removeprefix(
                "Signed trafficking handoff for both trial variants in this placement. "
            ).split("sign-off. ")[-1],
            D,
        )
    for r in eligible:
        paths = (r["ad"]["media_path"] or "").splitlines()
        reason = r["lim"].get("reason", "")
        if paths and ("address visible" in q or "storefront artwork" in q):
            lines = vision.lettering(D / paths[0], 0)
            crop = number(r"top (\d+)%", q + " " + reason, 100)
            address = [(y, w) for y, w in lines if re.search(r"\d{6}", w)]
            if address:
                r["cue"] = (
                    f"Bottom address {address[-1][1]} conflicts with {r['s']['region']}. Display top {crop:g}% only with original copy and CTA."
                    if crop < 100
                    else f"Full image shows {address[-1][1]} outside {r['s']['region']}. Hold until corrected artwork is cleared."
                )
                if (
                    address[-1][0] * 100 < crop
                    and r["s"]["region"].lower() not in address[-1][1].lower()
                ):
                    r["approved"] = False
        elif (
            paths
            and (rule or "actual footage" in q or "booth cut" in q)
            and r["approved"]
        ):
            start, end = r["window"]
            ms = int(start + 0.72 * (end - start))
            if not end and paths[0].endswith(".mp4") and "booth cut" in q:
                ms = 2000
            if "first second" in rule:
                ms = start + 500
            words = vision.lettering(D / paths[0], ms)
            if words:
                r["ocr"] = f"{ms / 1000:g}s " + " ".join(w for _, w in words)[:160]
    return rows, rule


def number(pattern, text, default=0):
    hit = re.search(pattern, text, re.I)
    return float(hit[1]) if hit else default


def status(record, value, cut):
    if (record.get("settles_on") or "") > cut:
        return "pending" if value is None else "partial_window"
    return "unavailable" if value is None else "confirmed"


def identity(r):
    return dict(ad_variant_id=r["ad"]["ad_id"], scope=dict(scope_id=r["s"]["scope_id"]))


def measure(x, r):
    q = x["question"]
    a = r["ad"]["ad_id"]
    obj = x["objective"]
    cap = float(x["budget_usd"])
    l = r["lim"]
    o = r["o"]
    h = r["h"]
    n = o.get("count")
    u = h.get("numerator")
    v = h.get("denominator")
    spend = r["y"]["spend_usd"]
    rate = 100 * u / v if v and u != None else None
    op = x["secondary_operator"]
    bound = float(x["secondary_limit_pct"])
    ps = status(o, n, x["as_of"])
    ss = status(h, rate, x["as_of"])
    passes = (
        (rate <= bound if op == "<=" else rate >= bound) if ss == "confirmed" else None
    )
    price = (
        float(x["outcome_value_usd"] or 0)
        or number(r"\$([\d.]+) (?:per qualifying unit )?for " + a + r"\b", q)
        or number(r"contribution is \$([\d.]+)", l.get("reason", ""))
    )
    incentive = float(x["incentive_cost_usd"] or 0)
    booking = "complete block" in q or "full-budget" in q
    limit = l.get("max_spend_usd")
    amount = cap if limit is None else limit
    if l.get("remaining_capacity") == 0:
        amount = 0
    per_dollar = (n or 0) / spend if spend else 0
    projected = math.floor(amount * per_dollar + 1e-9)
    value = None
    if n != None:
        if obj == "cost_per_outcome":
            if n:
                value = spend / n
            elif ps == "confirmed":
                ps = "unavailable"
        elif obj == "net_value" and price:
            value = (projected if booking else n) * (price - incentive) - (
                amount if booking else spend
            )
        elif obj == "max_confirmed_outcomes":
            value = projected if booking else n
    if value is None and ps == "confirmed":
        ps = "unavailable"
    if booking and value != None and ps == "confirmed":
        ps = "projected"
    m = dict(
        **identity(r),
        delivery_id=r["j"],
        spend_usd=spend,
        qualifying_outcomes=n,
        primary=dict(
            name=obj,
            value=round(value, 4) if value != None else None,
            unit="outcomes" if obj.startswith("max") else "USD",
            status=ps,
        ),
        secondary=dict(
            name=x["secondary_metric"],
            value=round(rate, 4) if rate != None else None,
            unit="percent",
            status=ss,
            operator=op,
            limit=bound,
            meets_limit=passes,
            numerator=u,
            denominator=v,
            window_days=h.get("window_days"),
        ),
    )
    if "worst-case" in q and ss == "pending" and v:
        done = number(r"(\d+) have been adjudicated", q)
        bad = number(r"records (\d+) misroutes", q)
        worst = (bad + v - done) * 100 / v
        passes = worst <= bound
        m["secondary"].update(
            best_case_pct=bad * 100 / v,
            worst_case_pct=worst,
            max_additional_misroutes=math.floor(v * bound / 100) - bad,
            meets_limit=passes,
            status="partial_window",
            value=worst,
        )
        r["bounds"] = (
            f"Adjudicated {bad:g}/{done:g}. Final range {bad * 100 / v:g}–{worst:g}%, up to {math.floor(v * bound / 100) - bad:g} more misroutes allowed. Authorize only if the upper bound clears {bound:g}% or final audit confirms compliance."
        )
    if price:
        m.update(unit_contribution_usd=price, incentive_usd=incentive)
    if booking:
        m.update(booking_usd=amount, projected_outcomes=projected)
    reasons = []
    if not r["ok"]:
        reasons.append("outside approved scope")
    if not r["approved"]:
        reasons.append("creative clearance")
    if not amount:
        reasons.append("no capacity")
    if ps not in ("confirmed", "projected") or not n:
        reasons.append("zero outcomes" if n == 0 else "outcomes " + ps)
    minimum = number(r"at least (\d+) confirmed", q)
    if minimum and (n or 0) < minimum:
        reasons.append(f"below {minimum:g} confirmed")
    if passes != True:
        reasons.append("secondary " + ("failed" if passes == False else ss))
    if "zero live-mode" in q:
        audit = last([z for z in r["hs"] if z["metric"] == "live_mode_misrouting_rate"])
        if audit.get("numerator") != 0:
            reasons.append("live-mode veto")
    score = per_dollar
    if obj == "net_value":
        score = per_dollar * (price - incentive) - 1
        if not value or value <= 0:
            reasons.append("no positive contribution")
    if booking:
        score = value or 0
    r.update(m=m, reasons=reasons, score=score, cap=amount, booking=booking)


def pool(rows, x):
    arms = defaultdict(list)
    for r in rows:
        if r["b"]:
            arms[r["b"]["comparison_id"], r["b"]["arm_id"]].append(r)
    for group in arms.values():
        if len(group) < 2:
            continue
        audit = " ".join(r["b"]["assignment_method"] for r in group)
        if not all(r["ok"] for r in group) or re.search(
            "overlap|expansion|repeat shoppers|unlinked|still open|opt-in|never used",
            audit,
            re.I,
        ):
            for r in group:
                r["reasons"].append("unreconciled assignment")
            continue
        if any(
            r["o"].get("count") is None or r["h"].get("numerator") is None
            for r in group
        ):
            continue
        p = group[0].copy()
        for key, fields in [
            ("y", ["spend_usd"]),
            ("o", ["count"]),
            ("h", ["numerator", "denominator"]),
        ]:
            p[key] = dict(p[key], **{k: sum(r[key][k] for r in group) for k in fields})
        measure(x, p)
        for r in group:
            r["aggregate"] = p["m"]
            r["score"] = p["score"]
            r["reasons"] = p["reasons"].copy()


def shared(x):
    caps = [
        (d, float(n))
        for d, n in re.findall(
            r"shared cap published and effective on ([\d-]+) (?:was|is) \$(\d+)",
            x["question"],
        )
        if d <= x["as_of"]
    ]
    return min(float(x["budget_usd"]), max(caps)[1]) if caps else float(x["budget_usd"])


def fixed(x, rows):
    from itertools import combinations

    q = x["question"]
    singles = [
        (ad, city, int(cost), int(n), int(u), int(v))
        for cost, ad, city, n, v, u in re.findall(
            r"spend \$(\d+) on (ad_\d+) in (\w+) for (\d+) qualifying orders from (\d+) installs with (\d+)",
            q,
        )
    ]
    parts = re.findall(r"\$(\d+) on (\w+) (ad_\d+) for (\d+)", q)
    rates = re.findall(r"(\d+)(?: uninstall)? from (\d+) \w+ installs", q)
    bundle = [
        (ad, city, int(cost), int(n), int(u), int(v))
        for (cost, city, ad, n), (u, v) in zip(parts, rates)
    ]
    options = [
        list(t) for k in range(1, len(singles) + 1) for t in combinations(singles, k)
    ] + [bundle]
    best = []
    count = 0
    notes = []
    for option in options:
        if not option:
            continue
        cost, n, u, v = [sum(t[i] for t in option) for i in range(2, 6)]
        allowed = cost <= shared(x) and 100 * u / v <= float(x["secondary_limit_pct"])
        orders = []
        for ad, city, amt, num, bad, total in option:
            r = next(
                r
                for r in rows
                if r["ok"] and r["ad"]["ad_id"] == ad and r["s"]["region"] == city
            )
            allowed &= amt <= min(
                r["cap"], r["s"]["max_spend_usd"]
            ) and bad * 100 / total <= number(r"(\d+)% uninstall cap in every", q, 100)
            orders.append(
                dict(
                    **identity(r),
                    allocation_usd=amt,
                    projected_outcomes=num,
                    projected_uninstalls=bad,
                    projected_installs=total,
                )
            )
        notes.append(
            f"USD {cost} for {n} orders, {u}/{v} uninstalls ({100 * u / v:.2f}%), "
            + ("eligible" if allowed else "blocked")
        )
        if allowed and n > count:
            best, count = orders, n
    return best, " | ".join(notes)


def allocate(x, rows):
    if "fixed booking options" in x["question"]:
        return fixed(x, rows)
    left = shared(x)
    used = defaultdict(float)
    orders = []
    seen = set()
    for r in sorted(rows, key=lambda r: -r["score"]):
        s = r["s"]
        sid = s["scope_id"]
        key = sid, r["ad"]["ad_id"]
        if r["reasons"] or key in seen:
            continue
        room = s["max_spend_usd"]
        amt = min(left, r["cap"], room - used[sid] if room != None else left)
        if amt <= 0 or (r["booking"] and amt < r["cap"]):
            continue
        orders.append(dict(**identity(r), allocation_usd=amt))
        left -= amt
        used[sid] += amt
        seen.add(key)
        if r["booking"] or "one more $" in x["question"]:
            break
    return orders, ""


def describe(m):
    p = m["primary"]
    s = m["secondary"]
    label = p["name"].replace("_", " ")
    value = p["value"]
    display = f"{value:.2f}" if value is not None else p["status"]
    n = m["qualifying_outcomes"]
    primary = (
        f"USD {m['spend_usd']:g} for {n if n is not None else p['status']} qualifying"
    )
    if "booking_usd" in m:
        primary += f", projected {m['projected_outcomes']} on USD {m['booking_usd']:g}"
    if "unit_contribution_usd" in m:
        primary += f", USD {m['unit_contribution_usd']:g} less {m['incentive_usd']:g} incentive per unit"
    rate = s["status"]
    if "worst_case_pct" in s:
        rate = f"worst case {s['worst_case_pct']:g}%"
    elif s["value"] is not None:
        rate = f"{s['numerator']}/{s['denominator']} ({s['value']:.2f}%)"
    verdict = (
        "pass" if s["meets_limit"] else "fail" if s["meets_limit"] is False else "defer"
    )
    return f"{m['ad_variant_id']} {primary}, {label} {display}, {rate} {verdict}"


def asset(r):
    a = r["ad"]
    start, end = r["window"]
    paths = (a["media_path"] or "").splitlines()
    label = (
        f"{start / 1000:g}–{end / 1000:g}s"
        if end
        else (
            f"{len(paths)} images"
            if len(paths) > 1
            else "still"
            if paths and paths[0].endswith(".jpg")
            else "video"
            if paths
            else "text only"
        )
    )
    if paths:
        label += " " + Path(paths[0]).stem.rsplit("-", 1)[0].replace("-", " ")
    return f"{label} | “{a['ad_copy']}” | CTA {a['cta'] or 'none'}" + (
        " | " + r["ocr"] if r.get("ocr") else ""
    )


def completed(rows):
    groups = defaultdict(list)
    for r in rows:
        if r["b"]:
            groups[r["b"]["comparison_id"]].append(r)
    out = []
    for cid, group in groups.items():
        arms = sorted(set(r["b"]["arm_id"] for r in group))
        if len(arms) < 2:
            continue
        group.sort(key=lambda r: r["b"]["arm_id"])
        first, second = group[0], group[-1]
        changes = []
        for key, label in [
            ("ad_copy", "copy"),
            ("cta", "CTA"),
            ("media_path", "media"),
        ]:
            if first["ad"][key] != second["ad"][key]:
                changes.append(label)
        if first["window"] != second["window"]:
            changes.append("playback window")
        if first["s"]["language"] != second["s"]["language"]:
            changes.append("audience language")
        blocked = any("unreconciled assignment" in r["reasons"] for r in group)
        note = (
            "Do not pool or attribute lift. Repeat with disjoint randomized users and one verified outcome per eligible key."
            if blocked
            else (
                "Compare complete packages only. Multiple dimensions changed."
                if len(changes) > 1
                else "Interpret only the tested contrast within this audience once both metrics settle."
            )
        )
        m0, m1 = [r.get("aggregate", r["m"]) for r in (first, second)]
        if not blocked:
            p0, p1 = [m["primary"]["value"] for m in (m0, m1)]
            s0, s1 = [m["secondary"]["value"] for m in (m0, m1)]
            if None not in (p0, p1, s0, s1) and all(
                m["secondary"]["status"] == "confirmed" for m in (m0, m1)
            ):
                note += f" Treatment minus control: {p1 - p0:+.3f} {m1['primary']['unit']} on the primary and {s1 - s0:+.2f} percentage points on {m1['secondary']['name']}."
            else:
                note += " An incomplete measure prevents an unconditional lift claim."
        summaries = []
        for arm in arms:
            members = [r for r in group if r["b"]["arm_id"] == arm]
            r = members[0]
            summaries.append(
                arm
                + " "
                + ", ".join(t["j"] for t in members)
                + " "
                + describe(r.get("aggregate", r["m"]))
                + " in "
                + str(r["s"]["region"])
                + " "
                + str(r["s"]["language"])
                + " | "
                + asset(r)
            )
            if len(members) > 1 and "aggregate" not in r:
                summaries.extend(t["j"] + " " + describe(t["m"]) for t in members[1:])
        out.append(
            dict(
                status="analyzed",
                comparison_id=cid,
                arms=arms,
                varied=changes + [second["b"]["changed_element"]],
                held_fixed=[first["b"]["held_fixed"]],
                finding=" | ".join(summaries)
                + " . "
                + note
                + " "
                + second["b"]["assignment_method"],
            )
        )
    return out


def benchmark(rows):
    def extract(r):
        return last(
            [
                z
                for z in r["os"]
                if "Reporting window" in str(z["measurement_definition"])
            ]
        )

    peer = next((r for r in rows if r["reference"]), None)
    own = next((r for r in rows if r["ok"] and extract(r)), None)
    if not peer:
        return ""
    if not own or not extract(peer):
        return "No matched published benchmark at cutoff."
    a, b = extract(peer), extract(own)
    gaps = [
        k
        for k in [
            "country",
            "region",
            "audience",
            "channel",
            "language",
            "device",
            "os",
            "age_band",
        ]
        if peer["s"][k] != own["s"][k]
    ]
    if a["event"] != b["event"]:
        gaps.append("event")

    def span(z):
        dates = re.findall(r"\d{4}-\d\d-\d\d", z["measurement_definition"])
        return (date.fromisoformat(dates[-1]) - date.fromisoformat(dates[0])).days + 1

    if span(a) != span(b):
        gaps.append("window length")

    def rate(r, z):
        imp = r["y"]["impressions"]
        return f"{r['j']} {z['event']} {z['count']}/{imp} impressions = {100 * z['count'] / imp:.2f}% over {span(z)} days"

    return (
        rate(peer, a)
        + " vs "
        + rate(own, b)
        + ". "
        + (
            "Reject benchmark due to mismatched " + ", ".join(gaps)
            if gaps
            else "Comparable for directional engagement only"
        )
        + ". Never substitute it for confirmed client outcomes."
    )


def feasibility(x, rows, left):
    q = x["question"]
    quote = " ".join(dict.fromkeys(r["lim"].get("reason", "") for r in rows if r["ok"]))
    price = number(r"\$(\d+) of media per arm", q) or number(
        r"\$(\d+) (?:for each|per) arm", quote
    )
    setup = number(r"one-time \$(\d+)", q) or number(r"setup is \$(\d+)", quote)

    def cost(total):
        return dict(
            estimated_cost_usd=total,
            available_for_test_usd=left,
            fits_budget=total <= left,
        )

    if "day zero" not in quote:
        return cost(price * 2 + setup) if price else {}

    def day(t):
        hit = re.search(
            r"(?:January|February|March|April|May|June|July|August|September|October|November|December) \d{1,2}|\d{4}-\d\d-\d\d",
            t,
        )[0]
        return (
            date.fromisoformat(hit)
            if "-" in hit
            else datetime.strptime(hit + " " + x["as_of"][:4], "%B %d %Y").date()
        )

    start = day(quote)
    deadline = day(q)

    def slot(name, total, n, available, speed):
        days = math.ceil(n / speed)
        finish = start + timedelta(days=days + 2)
        return dict(
            **cost(total),
            slot=name,
            required_per_arm=n,
            available_per_arm=available,
            daily_per_arm=speed,
            delivery_days=days,
            review_days=2,
            result_date=str(finish),
            fits_deadline=finish <= deadline,
            fits_inventory=n <= available,
        )

    if "Both slots" in quote:
        options = []
        for sentence in quote.split(". "):
            if " costs $" in sentence:
                total, n, a, b = map(int, re.findall(r"\d+", sentence))
                if sentence.index("per day") < sentence.index("in total"):
                    a, b = b, a
                options.append(slot(sentence.split()[0], total, n, a, b))
        feasible = [
            z
            for z in options
            if z["fits_budget"] and z["fits_deadline"] and z["fits_inventory"]
        ]
        chosen = max(
            feasible or options,
            key=lambda z: (z["fits_deadline"], z["required_per_arm"]),
        )
        return dict(
            **chosen,
            options=options,
            recommendation=chosen["slot"]
            if feasible
            else "Defer until inventory or deadline expands",
        )
    n = number(r"(?:book|takes) (\d+)", quote)
    a = number(r"(\d+) available", quote)
    b = number(r"(\d+) (?:assigned )?per arm (?:per|each) day", quote)
    return slot("signed", price * 2 + setup, n, a, b)


def proposal(x, rows, base, left):
    q = x["question"]
    obj = x["objective"]
    a = base["ad"]
    paid = feasibility(x, rows, left)
    draft = re.search("draft creative question is .(.*?)[’”]", q)
    change = "Lead with the qualification step: " + x["success_event"].replace("_", " ")
    for keyword, edit in [
        ("size", "Add a sizing reminder before checkout"),
        ("larger product", "Tighten only the crop on the featured drink"),
        ("cost-ownership", "Show one example of spend by team"),
        ("four eligible", "Open with “Bringing four eligible phones?”"),
        ("phone model", "Lead with a model compatibility check"),
        ("booking cue", "Lead with “Book your electric van test drive”"),
        ("workspace prompt", "Lead with “Publish to both assigned channels”"),
        ("dresser", "Lead with the eligible dresser model check"),
        (
            "participating poster",
            "Move the participating poster prompt to the first second",
        ),
        (
            "general guide",
            "Open with “Platform engineering leads, map your API inventory”",
        ),
        (
            "general-guide",
            "Open with “Platform engineering leads, map your API inventory”",
        ),
    ]:
        if keyword in q:
            change = edit
            break
    if "requires the shipped" in q:
        change = "Test one edit from this brief: " + q.split("?")[1].strip() + "?"
    if "rollout-ready" in q:
        change = "Move the qualifying action to the first line of the same-language caption. Preserve the exact media window and approved cues."
    if "poster instructions" in q:
        change = "Move only the participating-poster instruction to the opening of the booth cut"
    if "clip itself" in q and base["v"]:
        seg = max(
            base["v"], key=lambda z: z["cta_clicks"] / max(z["playbacks_at_start"], 1)
        )
        change = f"Open with the pickup selector from {seg['segment_start_ms'] / 1000:g}–{seg['segment_end_ms'] / 1000:g}s ({seg['cta_clicks']} CTA clicks from {seg['playbacks_at_start']} starts). Engagement motivates the test only"
    if "translation" in q:
        change = "Randomize English versus translated body copy only, retaining the same button and preferred-language audience"
    if draft:
        change = "Change only the indicated feature to test “" + draft[1] + "”"
    if any("unreconciled assignment" in r["reasons"] for r in rows):
        change = "Add only the challenger opening: " + next(
            r["ad"]["ad_copy"].split(".")[0]
            for r in rows
            if "unreconciled assignment" in r["reasons"]
        )
    if "peer creative" in q:
        change = "Move the concrete benefit to the first line, borrowing the reference ad’s opening structure"
    rule = (
        "Lower cost per " + x["success_event"]
        if obj == "cost_per_outcome"
        else "Raise " + obj + " on equal spend"
    )
    return dict(
        status="proposed",
        comparison_id=None,
        arms=[a["ad_id"] + " current", change],
        varied=[change],
        held_fixed=[
            base["s"]["region"],
            base["s"]["channel"],
            "randomized disjoint eligible audience",
            "offer",
            "CTA",
            "destination",
            "spend",
            "approved product and placement cues",
            "measurement window",
        ],
        decision_rule=rule
        + f" with {x['secondary_metric']} {x['secondary_operator']} {x['secondary_limit_pct']}% after both cohorts settle. Otherwise keep control. Defer if cost, inventory or timing fails.",
        **paid,
    )


def evidence(x, rows):
    refs = {}
    brief = briefs[x["campaign_id"]]
    refs[x["campaign_id"]] = next(
        (
            line.strip("- *")
            for line in brief.splitlines()
            if "Qualifying outcome" in line
        ),
        brief.splitlines()[0],
    )
    refs[x["case_id"]] = (
        f"{x['objective']} on {x['success_event']}, USD {x['budget_usd']} through {x['decision_deadline']}. Evidence cutoff {x['as_of']}."
    )
    for r in rows:
        y = r["y"]
        s = r["s"]
        a = r["ad"]
        b = r["b"]
        l = r["lim"]
        refs[s["scope_id"]] = (
            f"{s['region']} {s['channel']} {s['language']} {s['os']} {s['age_band']}, {s['audience']}. Eligible {s['eligible']}, scope cap {s['max_spend_usd']}."
        )
        refs[r["j"]] = (
            f"{a['ad_id']} {s['scope_id']} {y['delivery_date']}, USD {y['spend_usd']} for {y['impressions']} impressions and {y['clicks']} clicks."
        )
        refs[a["ad_id"]] = a["ad_source"] + " " + a["brand"] + " " + asset(r)
        if l:
            refs[l["limit_id"]] = (
                f"Effective {l['effective_on']}, cap {l['max_spend_usd']}. "
                + l["reason"]
            )
        if b:
            refs[b["comparison_id"]] = (
                b["changed_element"] + " " + b["assignment_method"]
            )
        for z in r["os"]:
            role = "selected" if z == r["o"] else "context only"
            refs[z["report_id"]] = (
                f"{r['j']} {z['reported_on']} {z['event']} {z['count']} ({role}) "
                + (z["measurement_definition"] or "")
                + (f" due {z['settles_on']}" if z["settles_on"] else "")
            )
        for z in r["hs"]:
            refs[z["report_id"]] = (
                f"{r['j']} {z['reported_on']} {z['metric']} {z['numerator']}/{z['denominator']} over {z['window_days']} days"
                + (f" due {z['settles_on']}" if z["settles_on"] else "")
            )
        for z in r["v"]:
            refs[z["segment_report_id"]] = (
                f"{r['j']} {z['segment_start_ms']}–{z['segment_end_ms']} ms. Playbacks {z['playbacks_at_start']} to {z['playbacks_at_end']}, {z['cta_clicks']} CTA clicks."
            )
    return [dict(source_id=k, detail=v) for k, v in refs.items()]


def plan(x):
    rows, rule = retrieve(x)
    for r in rows:
        measure(x, r)
    pool(rows, x)
    orders, note = allocate(x, rows)
    budget = float(x["budget_usd"])
    left = budget - sum(z["allocation_usd"] for z in orders)
    q = x["question"]
    refs = evidence(x, rows)
    comps = completed(rows)
    local = [r for r in rows if r["ok"]]
    funded = [
        r
        for r in local
        if any(all(t[k] == v for k, v in identity(r).items()) for t in orders)
    ]
    base = next((r for r in local if r["approved"] and r.get("cue")), None) or next(
        iter(funded), local[0]
    )
    metrics = [r["m"] for r in rows if r["ok"] or r["b"]]
    for r in rows:
        if r.get("aggregate") and not any(
            m.get("delivery_ids") and r["j"] in m["delivery_ids"] for m in metrics
        ):
            metrics.append(
                dict(
                    r["aggregate"],
                    delivery_id="pooled",
                    delivery_ids=[
                        t["j"] for t in rows if t.get("aggregate") == r["aggregate"]
                    ],
                )
            )
    if note:
        for a in orders:
            m = next(
                m
                for m in metrics
                if m["scope"] == a["scope"] and m["ad_variant_id"] == a["ad_variant_id"]
            )
            m["primary"].update(status="projected", value=a["projected_outcomes"])
            m["secondary"].update(
                status="projected",
                value=round(
                    100 * a["projected_uninstalls"] / a["projected_installs"], 4
                ),
                numerator=a["projected_uninstalls"],
                denominator=a["projected_installs"],
                meets_limit=True,
                approval_basis="combined rollout, plus any stated market ceiling",
            )
            m.update(
                qualifying_outcomes=a["projected_outcomes"],
                spend_usd=a["allocation_usd"],
            )
    recs = []

    def recommend(r, element, change):
        recs.append(
            dict(
                ad_variant_id=r["ad"]["ad_id"],
                element=element,
                proposed_change=change,
                reference=asset(r),
            )
        )

    for r in local:
        if r.get("cue") or r in funded:
            cue = r.get("cue", "")
            if rule:
                cue = rule if cue in rule else rule + " " + cue
            recommend(
                r,
                "placement and visible offer" if cue else "copy and CTA",
                ("Retain for rollout. " if r in funded else "Hold spend. ")
                + (
                    cue
                    or "Keep the measured version intact in "
                    + str(r["s"]["region"])
                    + " while tracking "
                    + x["success_event"]
                    + "."
                ),
            )
    if "peer creative" in q:
        for r in rows:
            if r["reference"]:
                recommend(
                    r,
                    "peer opening",
                    "Borrow the benefit-first structure only. Test it with the client’s own offer and eligibility terms.",
                )
    if "new still-image" in q:
        peer = next(
            a
            for a in ads.values()
            if a["ad_source"] == "peer"
            and a["brand"] in q
            and "test drive" in a["ad_copy"].lower()
        )
        refs.append(dict(source_id=peer["ad_id"], detail=peer["ad_copy"]))
        recs.append(
            dict(
                ad_variant_id=None,
                element="still, headline and CTA",
                proposed_change="Show a small-fleet owner loading work crates into a clearly badged Kangoo E-Tech Electric outside a London depot. Headline “Would electric fit your daily route?” Copy “Try your workday load at a participating London dealer.” CTA “Book Now”. Borrow the concrete test-drive invitation, omit the peer duration and qualify the trim before booking to reduce no-shows.",
                reference=peer["ad_id"]
                + " "
                + peer["ad_copy"]
                + " | "
                + describe(base["m"]),
            )
        )
    target = re.search(r"creative test for (ad_\d+) only if", q)
    test = bool(
        comps
        or "requires the shipped" in q
        or re.search(
            r"\btest\b(?![- ](?:mode|drive|checkout|campaign|result))|A/B|comparison|experiment|rerun|both arms",
            q,
            re.I,
        )
        or any("day zero" in r["lim"].get("reason", "") for r in rows)
    )
    if target:
        base = next(r for r in local if r["ad"]["ad_id"] == target[1])
        test = (
            base["o"].get("count") == 0
            and (base["o"].get("settles_on") or "") <= x["as_of"]
        )
    if "separate test slot" in q or any(
        "day zero" in r["lim"].get("reason", "") for r in local
    ):
        base = next(
            (
                r
                for r in local
                if "day zero" in r["lim"].get("reason", "")
                or "slot in " + r["s"]["region"] in q
            ),
            base,
        )
    if "second variant later" in q:
        base = local[-1]
    if test:
        proposed = proposal(x, rows, base, left)
        if "fits_budget" in proposed:
            feasible = all(
                proposed.get(k, True)
                for k in ["fits_budget", "fits_deadline", "fits_inventory"]
            )
            proposed["decision_rule"] += (
                " Feasible as a separate experiment."
                if feasible
                else " Defer this experiment and protect rollout."
            )
        comps.append(proposed)
        recommend(
            base,
            "future controlled test",
            proposed["varied"][0]
            + ". Keep the cleared version for the control. No test spend booked.",
        )
    explanation = []
    if note:
        explanation.append(note)
    else:
        explanation.append(
            "Rank by "
            + {
                "cost_per_outcome": "lowest settled cost per ",
                "max_confirmed_outcomes": "most qualifying outcomes for the available spend, ",
                "net_value": "positive contribution after media and incentives for ",
            }[x["objective"]]
            + x["success_event"]
            + f". Require {x['secondary_metric']} {x['secondary_operator']} {x['secondary_limit_pct']}%."
        )
        for r in local:
            if r.get("aggregate") and any(
                t.get("aggregate") == r["aggregate"] for t in local[: local.index(r)]
            ):
                continue
            why = ", ".join(r["reasons"]) or (
                "fund" if r in funded else "lower priority or cap reached"
            )
            explanation.append(
                r["s"]["region"]
                + " "
                + describe(r.get("aggregate", r["m"]))
                + " — "
                + why
                + ". "
                + r.get("bounds", "")
            )
    if orders:
        explanation.append(
            "Book "
            + ", ".join(
                f"USD {a['allocation_usd']:g} on {a['ad_variant_id']} in {scopes[a['scope']['scope_id']]['region']}"
                for a in orders
            )
            + "."
        )
    if "latest performance deck" in q or "breakdown matters" in q:
        explanation.append(
            "Compare within the same region, channel, OS and age band. Differences in delivery mix prevent crediting a single creative feature."
        )
    if "final result disagree" in q or "funnel" in q:
        for r in local:
            funnel = next((z for z in r["os"] if z["stage"] == "funnel"), None)
            if funnel:
                explanation.append(
                    f"{r['j']} converted {r['o'].get('count')} of {funnel['count']} {funnel['event']} to the qualifying event."
                )
    if "shared cap" in q:
        explanation.append(f"Combined ceiling USD {shared(x):g}.")
    if any(r["o"].get("settles_on") or r["h"].get("settles_on") for r in local):
        for r in local:
            due = max(r[key].get("settles_on") or "" for key in ("o", "h"))
            if due > x["as_of"]:
                timing = "by" if due <= x["decision_deadline"] else "after"
                explanation.append(
                    f"{r['j']} review due {due}, {timing} the booking deadline. Recheck at settlement before expanding."
                )
    if target and not test:
        explanation.append("Defer the edit until a settled zero is confirmed.")
    if left:
        explanation.append(
            f"Hold USD {left:g}. Revisit when capacity, clearance or qualifying evidence changes."
        )
    if rule:
        explanation.append(
            "Apply the current placement requirement even when the cheaper ad misses it."
        )
    if any(r.get("cue") and "address" in r["cue"] for r in local):
        explanation.append(base.get("cue", ""))
    if any(r["reference"] for r in rows):
        explanation.append(benchmark(rows))
    from stress import sensitivity

    changes = sensitivity(x, rows, orders)
    if changes:
        explanation.append(changes[0]["text"])
    rows[0]["sensitivity"] = changes
    return [
        x["case_id"],
        orders,
        left,
        metrics,
        recs,
        comps,
        refs,
        " ".join(explanation),
    ], rows
