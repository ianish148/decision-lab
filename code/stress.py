"""Decision sensitivity under explicit, hypothetical changes to evidence."""

from fractions import Fraction
from math import floor, ceil


def key(a):
    return a["scope"]["scope_id"], a["ad_variant_id"]


def signature(orders):
    return sorted((key(a), a["allocation_usd"]) for a in orders)


def summarize(orders, budget):
    amounts = [
        f"USD {a['allocation_usd']:g} on {a['ad_variant_id']} in {a['scope']['scope_id']}"
        for a in orders
    ]
    reserve = budget - sum(a["allocation_usd"] for a in orders)
    if reserve:
        amounts.append(f"reserve USD {reserve:g}")
    return ", ".join(amounts)


def sensitivity(x, rows, orders):
    from agent import allocate, measure, pool, identity

    if "fixed booking options" in x["question"]:
        return []
    funded = {key(a) for a in orders}
    budget = float(x["budget_usd"])
    ceiling = x["secondary_operator"] == "<="
    limit = Fraction(x["secondary_limit_pct"]) / 100
    results = []
    for i, r in enumerate(rows):
        k = key(identity(r))
        if not r["ok"] or "aggregate" in r:
            continue
        h = r["h"]
        if r["m"]["secondary"]["status"] != "confirmed":
            continue
        u, v = h["numerator"], h["denominator"]
        boundary = floor(limit * v) if ceiling else ceil(limit * v)
        adverse = 1 if ceiling else -1
        # Find the closest failing numerator for a funded placement, or
        # the first passing numerator for an otherwise eligible alternative.
        if k in funded:
            target = boundary + adverse
        elif r["reasons"] == ["secondary failed"]:
            target = boundary
        else:
            continue
        if not 0 <= target <= v or u == target:
            continue

        def rerun(n):
            trial = [{k: v for k, v in t.items() if k != "aggregate"} for t in rows]
            trial[i]["h"] = dict(h, numerator=n)
            for t in trial:
                measure(x, t)
            pool(trial, x)
            return allocate(x, trial)[0]

        alternate = rerun(target)
        if signature(alternate) == signature(orders):
            continue
        neighbor = target - (1 if target > u else -1)
        assert signature(rerun(neighbor)) == signature(orders)
        results.append(
            dict(
                delivery=r["j"],
                report=h["report_id"],
                ad=k[1],
                scope=k[0],
                before=u,
                after=target,
                denominator=v,
                delta=abs(target - u),
                funded=k in funded,
                alternative=alternate,
                text=f"If {h['metric'].replace('_', ' ')} on {r['j']} were {target}/{v} ({target * 100 / v:.2f}%) instead of {u}/{v}, holding other results fixed, "
                + summarize(alternate, budget)
                + ".",
            )
        )
    return sorted(results, key=lambda t: (t["delta"], not t["funded"]))


def oracle(x, rows, orders):
    """Optimize independently conditional on retrieved eligibility and caps."""
    from scipy.optimize import linprog
    from agent import shared, identity

    if "fixed booking options" in x["question"]:
        return {"method": "bundle enumeration"}
    allowed = {}
    for r in rows:
        if r["reasons"]:
            continue
        k = key(identity(r))
        if k in allowed:
            continue
        m = r.get("aggregate", r["m"])
        productivity = m["qualifying_outcomes"] / m["spend_usd"]
        if x["objective"] == "net_value":
            productivity = (
                productivity
                * (m["unit_contribution_usd"] - float(x["incentive_cost_usd"] or 0))
                - 1
            )
        capacity = min(float(x["budget_usd"]), r["cap"])
        allowed[k] = (productivity, capacity, r["s"]["max_spend_usd"], m)
    if not allowed:
        return dict(method="empty feasible set", gap=0 if not orders else 1)
    if any(t["booking"] for t in rows):
        choices = {
            k: v[3]["primary"]["value"]
            for k, v in allowed.items()
            if v[3]["booking_usd"]
            <= min(shared(x), v[2] if v[2] != None else shared(x))
        }
        achieved = sum(choices.get(key(a), 0) for a in orders)
        return dict(
            method="indivisible enumeration",
            gap=max([0] + list(choices.values())) - achieved,
        )
    limits = {k[0]: v[2] for k, v in allowed.items() if v[2] != None}
    constraints = [[1] * len(allowed)] + [
        [int(k[0] == sid) for k in allowed] for sid in limits
    ]
    solution = linprog(
        [-v[0] for v in allowed.values()],
        A_ub=constraints,
        b_ub=[shared(x), *limits.values()],
        bounds=[(0, v[1]) for v in allowed.values()],
        method="highs",
    )
    assert solution.success
    achieved = sum(allowed[key(a)][0] * a["allocation_usd"] for a in orders)
    return dict(
        method="HiGHS LP",
        gap=round(-solution.fun - achieved, 8),
        objective=round(achieved, 6),
    )


def replay(x, rows, orders):
    """Inject synthetic evidence in memory, restore all source indexes even on failure."""
    import agent

    target = next(r for r in rows if r["ok"])
    j = target["j"]
    original = agent.O[j]
    fake = dict(
        report_id="synthetic_future",
        delivery_id=j,
        stage="outcome",
        event=x["success_event"],
        count=10**8,
        measurement_definition=None,
        settles_on=None,
        reported_on="9999-12-31",
    )
    try:
        agent.O[j] = original + [fake]
        future, _ = agent.retrieve(x)
        safe = not any(
            t["report_id"] == fake["report_id"] for r in future for t in r["os"]
        )
        for t in future:
            agent.measure(x, t)
        agent.pool(future, x)
        same = signature(agent.allocate(x, future)[0]) == signature(orders)
    finally:
        agent.O[j] = original
    # Change only a reporting proxy, leaving spend and qualifying reports untouched.
    proxy = [dict(t, y=dict(t["y"], clicks=t["y"]["impressions"])) for t in rows]
    for t in proxy:
        agent.measure(x, t)
    agent.pool(proxy, x)
    return dict(
        future_excluded=safe and same,
        clicks_invariant=signature(agent.allocate(x, proxy)[0]) == signature(orders),
    )
