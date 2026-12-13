"""Independent checks against retrieved records and the serialized recommendation."""

import math, re
from collections import Counter


def verify(x, out, rows):
    case, orders, left, metrics, creative, comparisons, refs, reason = out
    issues = []

    def check(condition, why):
        if not condition:
            issues.append(why)

    ids = {z["source_id"] for z in refs}
    check(x["campaign_id"] in ids and bool(rows), "missing brief or deliveries")
    check(
        abs(sum(a["allocation_usd"] for a in orders) + left - float(x["budget_usd"]))
        < 0.001
        and left >= 0,
        "budget conservation",
    )
    cutoff = x["as_of"]
    used = Counter()
    for r in rows:
        check(r["j"] in ids and r["s"]["scope_id"] in ids, "missing scope evidence")
        for t in r["os"] + r["hs"] + r["v"] + [r["b"], r["lim"]]:
            check(
                t.get("reported_on", "") <= cutoff
                and t.get("effective_on", "") <= cutoff,
                "future record",
            )
        for t in [r["o"], r["h"]]:
            if t:
                check(
                    t["report_id"] in ids and t["delivery_id"] == r["j"],
                    "broken report join",
                )
        if not r["ok"]:
            continue
        m = next((m for m in metrics if m["delivery_id"] == r["j"]), None)
        check(m is not None, "missing metric")
        if not m or "fixed booking options" in x["question"]:
            continue
        p = m["primary"]
        if p["status"] in ("confirmed", "projected"):
            check(p["value"] is not None, "missing decision value")
        if x["objective"] == "net_value" and m.get("qualifying_outcomes") is not None:
            check("unit_contribution_usd" in m, "missing signed price")
            # Independently associate currency tokens with the nearest ad mention.
            if "per qualifying unit" in x["question"]:
                prefix = x["question"].partition(r["ad"]["ad_id"])[0]
                prices = re.findall(r"[$]([0-9]+(?:[.][0-9]+)?)", prefix)
                check(
                    bool(prices)
                    and float(prices[-1]) == m.get("unit_contribution_usd"),
                    "contribution mismatch",
                )
        s = m["secondary"]
        n = r["o"].get("count")
        spend = r["y"]["spend_usd"]
        check(
            m["qualifying_outcomes"] == n
            and (not r["o"] or r["o"]["event"] == x["success_event"]),
            "event mismatch",
        )
        if p["value"] != None:
            quantity = (
                math.floor(m["booking_usd"] * n / spend + 1e-9)
                if "booking_usd" in m
                else n
            )
            expected = spend / n if p["name"] == "cost_per_outcome" else quantity
            if p["name"] == "net_value":
                expected = quantity * (
                    m.get("unit_contribution_usd", 0) - m.get("incentive_usd", 0)
                ) - m.get("booking_usd", spend)
            check(abs(expected - p["value"]) < 0.0001, "primary calculation")
        if s["status"] == "confirmed":
            rate = 100 * r["h"]["numerator"] / r["h"]["denominator"]
            check(
                abs(rate - s["value"]) < 0.0001
                and s["meets_limit"]
                == (
                    rate <= s["limit"] if s["operator"] == "<=" else rate >= s["limit"]
                ),
                "secondary calculation",
            )
    for a in orders:
        sid = a["scope"]["scope_id"]
        amt = a["allocation_usd"]
        used[sid] += amt
        rs = [
            r
            for r in rows
            if r["s"]["scope_id"] == sid and r["ad"]["ad_id"] == a["ad_variant_id"]
        ]
        check(bool(rs), "unknown placement")
        for r in rs:
            check(
                r["s"]["eligible"] == 1
                and r["s"]["case_id"] == case
                and r["ad"]["ad_source"] == "campaign"
                and r["approved"],
                "ineligible",
            )
            check(
                amt > 0
                and (
                    r["s"]["max_spend_usd"] == None
                    or used[sid] <= r["s"]["max_spend_usd"]
                )
                and (
                    r["lim"].get("max_spend_usd") == None
                    or amt <= r["lim"]["max_spend_usd"]
                ),
                "cap",
            )
            if "projected_installs" not in a:
                check(
                    not r["reasons"]
                    and r.get("aggregate", r["m"])["secondary"]["meets_limit"] is True,
                    "funding veto",
                )
    if orders and "projected_installs" in orders[0]:
        check(
            100 * sum(a["projected_uninstalls"] for a in orders)
            <= float(x["secondary_limit_pct"])
            * sum(a["projected_installs"] for a in orders),
            "combined projection",
        )
    for z in creative:
        check(
            z["ad_variant_id"] is None
            or z["ad_variant_id"] in ids
            and bool(z["reference"]),
            "creative evidence",
        )
    for z in comparisons:
        if z["status"] == "analyzed":
            check(
                z["comparison_id"] in ids
                and len(z["arms"]) >= 2
                and all(a in z["finding"] for a in z["arms"]),
                "arm coverage",
            )
        else:
            check(
                len(z["arms"]) == 2
                and z["held_fixed"]
                and x["secondary_metric"] in z["decision_rule"],
                "test design",
            )
            if "fits_budget" in z:
                check(
                    z["fits_budget"] == (z["estimated_cost_usd"] <= left)
                    and z["available_for_test_usd"] == left,
                    "test budget",
                )
            if "result_date" in z:
                check(
                    z["delivery_days"] >= 1
                    and z["review_days"] > 0
                    and "fits_deadline" in z,
                    "test timing",
                )
    ceilings = [
        (d, int(n))
        for d, n in re.findall(
            r"shared cap published and effective on ([0-9-]+) (?:was|is) \$(\d+)",
            x["question"],
        )
        if d <= cutoff
    ]
    if ceilings:
        check(sum(used.values()) <= max(ceilings)[1], "shared ceiling")
    for r in rows:
        if not r["ok"]:
            continue
        valid = [
            z
            for z in r["os"]
            if z["event"] == x["success_event"]
            and z["stage"] == "outcome"
            and "operational dashboard" not in str(z["measurement_definition"]).lower()
        ]
        secondary = [z for z in r["hs"] if z["metric"] == x["secondary_metric"]]
        for selected, group in [(r["o"], valid), (r["h"], secondary)]:
            if group:
                check(
                    selected.get("reported_on") == max(z["reported_on"] for z in group),
                    "stale report",
                )
        if r.get("similarity") is not None:
            check(
                r["approved"]
                == (
                    r["similarity"]
                    == max(t.get("similarity", -100) for t in rows if t["ok"])
                ),
                "ambiguous media choice",
            )
        if r["b"] and any(
            t["b"]
            and t["b"]["comparison_id"] == r["b"]["comparison_id"]
            and t["b"]["arm_id"] != r["b"]["arm_id"]
            for t in rows
        ):
            check(
                any(z["comparison_id"] == r["b"]["comparison_id"] for z in comparisons),
                "missing completed test",
            )
    # Pairwise exchange check for divisible spend: no funded dollar should be
    # movable to another placement with a higher return and spare capacity.
    if "fixed booking options" not in x["question"] and not any(
        r["booking"] for r in rows
    ):

        def marginal(r):
            m = r.get("aggregate", r["m"])
            yield_rate = m["qualifying_outcomes"] / m["spend_usd"]
            if x["objective"] == "net_value":
                return (
                    yield_rate
                    * (m.get("unit_contribution_usd", 0) - m.get("incentive_usd", 0))
                    - 1
                )
            return yield_rate

        viable = [r for r in rows if not r["reasons"]]
        for candidate in viable:
            sid = candidate["s"]["scope_id"]
            current = sum(
                a["allocation_usd"]
                for a in orders
                if a["scope"]["scope_id"] == sid
                and a["ad_variant_id"] == candidate["ad"]["ad_id"]
            )
            if current >= candidate["cap"]:
                continue
            room = candidate["s"]["max_spend_usd"]
            spare = room is None or used[sid] < room
            if (
                spare
                and left > 0
                and not ceilings
                and "one more $" not in x["question"]
            ):
                check(False, "unexplained reserve")
            for a in orders:
                funded = next(
                    (
                        t
                        for t in viable
                        if t["s"]["scope_id"] == a["scope"]["scope_id"]
                        and t["ad"]["ad_id"] == a["ad_variant_id"]
                    ),
                    None,
                )
                if funded and (spare or a["scope"]["scope_id"] == sid):
                    check(
                        marginal(funded) + 1e-8 >= marginal(candidate),
                        "dominated spend",
                    )
    return sorted(set(issues))


def key(orders):
    return sorted(
        (z["ad_variant_id"], z["scope"]["scope_id"], z["allocation_usd"])
        for z in orders
    )
