"""Mutation tests on a dynamically selected worked example."""

from copy import deepcopy
import unittest
from agent import plan, read
from evaluation.main import verify


class Controls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        for x in read("sample_marketing_requests.csv"):
            out, rows = plan(x)
            if (
                out[1]
                and any(z["status"] == "analyzed" for z in out[5])
                and not verify(x, out, rows)
            ):
                cls.fixture = (x, out, rows)
                break
        else:
            raise AssertionError("No clean experimental fixture")

    def setUp(self):
        self.x, self.out, self.rows = deepcopy(self.fixture)

    def issues(self):
        return verify(self.x, self.out, self.rows)

    def test_clean(self):
        self.assertEqual(self.issues(), [])

    def test_budget(self):
        self.out[1][0]["allocation_usd"] += 1
        self.assertIn("budget conservation", self.issues())

    def test_future(self):
        next(r for r in self.rows if r["os"])["os"][0]["reported_on"] = "9999-01-01"
        self.assertIn("future record", self.issues())

    def test_incomplete_experiment(self):
        self.out[5].clear()
        self.assertIn("missing completed test", self.issues())

    def test_false_cost(self):
        m = next(m for m in self.out[3] if m["primary"]["value"] is not None)
        m["primary"]["value"] += 1
        self.assertIn("primary calculation", self.issues())

    def test_missing_evidence(self):
        self.out[6].clear()
        self.assertIn("missing brief or deliveries", self.issues())

    def test_price_required(self):
        x = dict(self.x, objective="net_value")
        self.assertIn("missing signed price", verify(x, self.out, self.rows))

    def test_null_confirmed(self):
        next(m for m in self.out[3] if m["primary"]["status"] == "confirmed")[
            "primary"
        ]["value"] = None
        self.assertIn("missing decision value", self.issues())


class DecisionTests(unittest.TestCase):
    def fixture(self, op="<="):
        from agent import measure, allocate

        x = dict(
            question="We pay $4 per qualifying unit for ad_801 and $9 for ad_802.",
            objective="net_value",
            incentive_cost_usd="",
            outcome_value_usd="",
            secondary_operator=op,
            secondary_limit_pct="10" if op == "<=" else "90",
            secondary_metric="test_rate",
            budget_usd="100",
            as_of="2026-05-01",
        )
        rows = []
        for ident, n in [("ad_801", 40), ("ad_802", 30)]:
            r = dict(
                ad=dict(ad_id=ident),
                o=dict(count=n),
                h=dict(
                    numerator=10 if op == "<=" else 90,
                    denominator=100,
                    metric="test_rate",
                    report_id=ident,
                ),
                y=dict(spend_usd=100),
                lim={},
                ok=True,
                approved=True,
                b={},
                j=ident,
                s=dict(scope_id="market", max_spend_usd=100),
            )
            measure(x, r)
            rows.append(r)
        return x, rows, allocate(x, rows)[0]

    def test_compact_price_beats_volume(self):
        x, rs, orders = self.fixture()
        self.assertEqual(orders[0]["ad_variant_id"], "ad_802")
        self.assertEqual(rs[1]["m"]["primary"]["value"], 170)

    def test_both_threshold_directions(self):
        from stress import sensitivity

        for op, n in [("<=", 11), (">=", 89)]:
            x, rows, orders = self.fixture(op)
            switch = sensitivity(x, rows, orders)[0]
            self.assertEqual(switch["after"], n)
            self.assertEqual(switch["alternative"][0]["ad_variant_id"], "ad_801")

    def test_oracle_rejects_wrong_allocation(self):
        from stress import oracle

        x, rows, orders = self.fixture()
        self.assertEqual(oracle(x, rows, orders)["gap"], 0)
        orders[0]["ad_variant_id"] = "ad_801"
        self.assertEqual(oracle(x, rows, orders)["gap"], 110)

    def test_equal_input_order_irrelevant(self):
        from agent import allocate

        x, rs, orders = self.fixture()
        self.assertEqual(allocate(x, list(reversed(rs)))[0], orders)


if __name__ == "__main__":
    unittest.main()
