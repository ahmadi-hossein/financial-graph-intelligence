"""Synthetic data generator for the Financial Graph Intelligence MVP.

Generates a small but realistic corporate/financial universe:

  companies, persons, addresses, ownership edges (incl. multi-layer
  indirect ownership), directorships (with history, so management churn
  is visible), contracts, invoices, payments and settlements.

A set of risk scenarios is PLANTED deterministically and recorded in
``ground_truth.json`` so the detectors can be evaluated honestly:

  (a) two apparently independent companies linked by indirect ownership
      through a holding company AND by a shared director;
  (b) duplicate payments (the same invoice paid twice);
  (c) invoice-vs-payment amount mismatches;
  (d) abnormal settlement delays;
  (e) a rapid series of management changes at one company;
  (f) a circular (cyclic) ownership structure;
  (g) duplicate person records (same national id, name spelling variant)
      to exercise entity resolution.

Everything is synthetic. No real person, company or bank data is used.
Deterministic: a fixed seed reproduces byte-identical output.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

SEED = 42
BASE_DATE = date(2025, 1, 6)  # a Monday

FIRST_NAMES = [
    "Arash", "Sara", "Mehdi", "Niloofar", "Reza", "Maryam", "Kaveh", "Leila",
    "Omid", "Shirin", "Babak", "Anahita", "Farhad", "Roya", "Saman", "Tara",
    "Navid", "Elham", "Pouya", "Mina", "Dariush", "Yasaman", "Hamed", "Negar",
]
LAST_NAMES = [
    "Karimi", "Hosseini", "Mohammadi", "Rahimi", "Azizi", "Moradi", "Jafari",
    "Ahmadi", "Sadeghi", "Nazari", "Ebrahimi", "Kazemi", "Shams", "Vahidi",
    "Rostami", "Farhadi", "Naderi", "Salimi", "Qasemi", "Zamani",
]
COMPANY_STEMS = [
    "Paya", "Novin", "Sadra", "Arman", "Tosee", "Kian", "Radin", "Pars",
    "Mehr", "Saman", "Diba", "Rayan", "Omid", "Negin", "Tara", "Vira",
]
COMPANY_KINDS = [
    "Trading", "Logistics", "Foods", "Textiles", "Pharma Distribution",
    "Construction", "IT Services", "Auto Parts", "Packaging", "Chemicals",
]
STREETS = [
    "Valiasr Ave", "Mirdamad Blvd", "Shariati St", "Jordan St", "Saadat Abad Blvd",
    "Pasdaran Ave", "Fereshteh St", "Velenjak St", "Argentina Sq", "Vanak St",
]


@dataclass
class Generator:
    rng: random.Random = field(default_factory=lambda: random.Random(SEED))
    companies: list[dict] = field(default_factory=list)
    persons: list[dict] = field(default_factory=list)
    addresses: list[dict] = field(default_factory=list)
    ownership: list[dict] = field(default_factory=list)
    directorships: list[dict] = field(default_factory=list)
    contracts: list[dict] = field(default_factory=list)
    invoices: list[dict] = field(default_factory=list)
    payments: list[dict] = field(default_factory=list)
    ground_truth: dict = field(default_factory=dict)

    # ------------------------------------------------------------------ ids
    def _next_company_id(self) -> int:
        return len(self.companies) + 1

    def _next_person_id(self) -> int:
        return len(self.persons) + 1

    # ------------------------------------------------------------- builders
    def add_address(self, city: str = "Tehran") -> int:
        aid = len(self.addresses) + 1
        self.addresses.append({
            "address_id": aid,
            "street": self.rng.choice(STREETS),
            "plaque": self.rng.randint(1, 180),
            "city": city,
        })
        return aid

    def add_person(self, first: str | None = None, last: str | None = None,
                   national_id: str | None = None) -> int:
        pid = self._next_person_id()
        first = first or self.rng.choice(FIRST_NAMES)
        last = last or self.rng.choice(LAST_NAMES)
        if national_id is None:
            national_id = f"00{self.rng.randint(10000000, 99999999)}"
        self.persons.append({
            "person_id": pid,
            "full_name": f"{first} {last}",
            "national_id": national_id,
        })
        return pid

    def add_company(self, name: str, address_id: int | None = None,
                    industry: str | None = None) -> int:
        cid = self._next_company_id()
        if address_id is None:
            address_id = self.add_address()
        self.companies.append({
            "company_id": cid,
            "name": name,
            "registration_no": f"REG-{410000 + cid * 37}",
            "industry": industry or self.rng.choice(COMPANY_KINDS),
            "address_id": address_id,
            "founded_year": self.rng.randint(2008, 2023),
            "declared_capital": self.rng.choice([5, 10, 20, 50, 100]) * 1_000_000,
        })
        return cid

    def add_ownership(self, owner_type: str, owner_id: int, company_id: int,
                      share_pct: float, since: date | None = None) -> None:
        self.ownership.append({
            "owner_type": owner_type,          # 'company' or 'person'
            "owner_id": owner_id,
            "company_id": company_id,
            "share_pct": round(float(share_pct), 2),
            "since": (since or BASE_DATE - timedelta(days=900)).isoformat(),
        })

    def add_director(self, person_id: int, company_id: int, role: str,
                     start: date, end: date | None = None) -> None:
        self.directorships.append({
            "person_id": person_id,
            "company_id": company_id,
            "role": role,
            "start_date": start.isoformat(),
            "end_date": end.isoformat() if end else "",
        })

    def add_payment_chain(self, payer: int, payee: int, amount: int,
                          issue: date, *, pay_lag_days: int | None = None,
                          settle_delay_days: int | None = None,
                          paid_amount: int | None = None) -> dict:
        """Create contract + invoice + payment (+settlement) and return ids."""
        cid = len(self.contracts) + 1
        due_days = 14
        self.contracts.append({
            "contract_id": cid, "buyer_id": payer, "seller_id": payee,
            "amount": amount, "signed_date": (issue - timedelta(days=5)).isoformat(),
            "due_days": due_days,
        })
        iid = len(self.invoices) + 1
        self.invoices.append({
            "invoice_id": iid, "contract_id": cid, "issuer_id": payee,
            "payer_id": payer, "amount": amount,
            "issue_date": issue.isoformat(),
        })
        pay_lag_days = self.rng.randint(1, 6) if pay_lag_days is None else pay_lag_days
        pay_date = issue + timedelta(days=pay_lag_days)
        due_date = pay_date + timedelta(days=due_days)
        if settle_delay_days is None:
            settle_delay_days = int(max(0, self.rng.gauss(2.0, 1.5)))
        settle_date = due_date + timedelta(days=settle_delay_days)
        pid = len(self.payments) + 1
        self.payments.append({
            "payment_id": pid, "invoice_id": iid, "payer_id": payer,
            "payee_id": payee, "amount": paid_amount if paid_amount is not None else amount,
            "payment_date": pay_date.isoformat(),
            "due_date": due_date.isoformat(),
            "settlement_date": settle_date.isoformat(),
            "settlement_delay_days": settle_delay_days,
            "channel": self.rng.choice(["bank_transfer", "cheque", "pos"]),
        })
        return {"contract_id": cid, "invoice_id": iid, "payment_id": pid}

    # ------------------------------------------------------------ population
    def build_population(self, n_companies: int = 46, n_persons: int = 80) -> None:
        rng = self.rng
        # A shared pool of addresses; a few are deliberately shared by 2-3
        # unrelated companies (registered-agent style addresses) - normal,
        # only a weak signal on its own.
        shared_addresses = [self.add_address() for _ in range(5)]

        company_ids = []
        for i in range(n_companies):
            name = f"{rng.choice(COMPANY_STEMS)} {rng.choice(COMPANY_KINDS)} {i + 1}"
            addr = rng.choice(shared_addresses) if rng.random() < 0.25 else None
            company_ids.append(self.add_company(name, address_id=addr))

        person_ids = [self.add_person() for _ in range(n_persons)]

        # Ordinary directorships: 2-3 directors per company. Persons are
        # drawn preferring those with no directorship yet, so casual
        # director-sharing stays the exception, not the norm.
        director_load = {pid: 0 for pid in person_ids}

        def pick_director() -> int:
            fresh = [p for p in person_ids if director_load[p] == 0]
            pool = fresh if fresh and rng.random() < 0.8 else person_ids
            pid = rng.choice(pool)
            director_load[pid] += 1
            return pid

        for cid in company_ids:
            for role in ("CEO", "Board Member"):
                self.add_director(pick_director(), cid, role,
                                  BASE_DATE - timedelta(days=rng.randint(400, 900)))
            if rng.random() < 0.4:
                self.add_director(pick_director(), cid, "Board Member",
                                  BASE_DATE - timedelta(days=rng.randint(300, 800)))

        # Ordinary ownership: most companies are owned by 1-3 persons;
        # a minority have a corporate shareholder.
        for cid in company_ids:
            remaining = 100.0
            owners = rng.sample(person_ids, rng.randint(1, 3))
            for j, pid in enumerate(owners):
                share = remaining if j == len(owners) - 1 else round(rng.uniform(15, 60), 1)
                share = min(share, remaining)
                remaining -= share
                self.add_ownership("person", pid, cid, share)
            if rng.random() < 0.18 and remaining > 5:
                other = rng.choice([c for c in company_ids if c != cid])
                self.add_ownership("company", other, cid, min(remaining, 25.0))

        # Ordinary commerce: contracts/invoices/payments between companies.
        for _ in range(150):
            payer, payee = rng.sample(company_ids, 2)
            amount = rng.choice([8, 12, 25, 40, 65, 90, 140, 220, 350]) * 1_000_000
            issue = BASE_DATE + timedelta(days=rng.randint(0, 300))
            self.add_payment_chain(payer, payee, amount, issue)

    # ------------------------------------------------------------- scenarios
    def plant_scenarios(self) -> None:
        rng = self.rng
        gt: dict = {}

        # ---- (a) hidden link: indirect ownership + shared director --------
        holding = self.add_company("Sadra Holding Group")
        alpha = self.add_company("Arman Trading 101")   # appears independent
        beta = self.add_company("Kian Logistics 102")    # appears independent
        hidden_owner = self.add_person("Dariush", "Vahidi")
        shared_director = self.add_person("Sara", "Nazari")
        # person -> holding -> {alpha, beta}: two layers of indirect ownership
        self.add_ownership("person", hidden_owner, holding, 85.0)
        self.add_ownership("company", holding, alpha, 70.0)
        self.add_ownership("company", holding, beta, 65.0)
        # decoy small public shareholders so the companies look unrelated
        self.add_ownership("person", self.add_person(), alpha, 30.0)
        self.add_ownership("person", self.add_person(), beta, 35.0)
        d0 = BASE_DATE - timedelta(days=500)
        self.add_director(shared_director, alpha, "CEO", d0)
        self.add_director(shared_director, beta, "Board Member", d0)
        self.add_director(hidden_owner, holding, "CEO", d0)
        gt["hidden_link"] = {
            "company_a": alpha, "company_b": beta, "holding_company": holding,
            "hidden_owner_person": hidden_owner,
            "shared_director_person": shared_director,
            "effective_stake_a": 0.85 * 0.70,   # 0.595
            "effective_stake_b": 0.85 * 0.65,   # 0.5525
        }

        # ---- (f) circular ownership --------------------------------------
        cyc = [self.add_company(n) for n in
               ("Rayan Packaging 201", "Diba Chemicals 202", "Negin Foods 203")]
        self.add_ownership("company", cyc[0], cyc[1], 40.0)
        self.add_ownership("company", cyc[1], cyc[2], 40.0)
        self.add_ownership("company", cyc[2], cyc[0], 40.0)
        for c in cyc:
            self.add_ownership("person", self.add_person(), c, 60.0)
            self.add_director(self.add_person(), c, "CEO", d0)
        gt["ownership_cycle"] = {"companies": cyc}

        # ---- commerce for the scenario companies (so they have flows) -----
        normal_companies = [c["company_id"] for c in self.companies[:46]]
        for comp in (alpha, beta):
            for _ in range(6):
                counterparty = rng.choice(normal_companies)
                amount = rng.choice([30, 55, 80, 120]) * 1_000_000
                issue = BASE_DATE + timedelta(days=rng.randint(0, 300))
                if rng.random() < 0.5:
                    self.add_payment_chain(comp, counterparty, amount, issue)
                else:
                    self.add_payment_chain(counterparty, comp, amount, issue)
        # a direct money flow alpha -> beta (path tracing target)
        self.add_payment_chain(alpha, beta, 95_000_000,
                               BASE_DATE + timedelta(days=120))

        # ---- (b) duplicate payments ---------------------------------------
        dup_ids = []
        for _ in range(6):
            payer, payee = rng.sample(normal_companies, 2)
            amount = rng.choice([45, 70, 110]) * 1_000_000
            issue = BASE_DATE + timedelta(days=rng.randint(10, 280))
            first = self.add_payment_chain(payer, payee, amount, issue)
            # second payment against the SAME invoice, 1-3 days later
            orig = self.payments[first["payment_id"] - 1]
            dup_id = len(self.payments) + 1
            pay_date = date.fromisoformat(orig["payment_date"]) + timedelta(days=rng.randint(1, 3))
            due = pay_date + timedelta(days=14)
            self.payments.append({
                "payment_id": dup_id, "invoice_id": first["invoice_id"],
                "payer_id": payer, "payee_id": payee, "amount": amount,
                "payment_date": pay_date.isoformat(), "due_date": due.isoformat(),
                "settlement_date": (due + timedelta(days=2)).isoformat(),
                "settlement_delay_days": 2, "channel": orig["channel"],
            })
            dup_ids.append(dup_id)
        gt["duplicate_payments"] = {"payment_ids": dup_ids}

        # ---- (c) amount mismatches ----------------------------------------
        mismatch_ids = []
        for _ in range(6):
            payer, payee = rng.sample(normal_companies, 2)
            amount = rng.choice([60, 85, 130, 200]) * 1_000_000
            factor = rng.choice([0.72, 0.8, 1.25, 1.4])   # paid != invoiced
            issue = BASE_DATE + timedelta(days=rng.randint(10, 280))
            res = self.add_payment_chain(payer, payee, amount, issue,
                                         paid_amount=int(amount * factor))
            mismatch_ids.append(res["payment_id"])
        gt["amount_mismatches"] = {"payment_ids": mismatch_ids}

        # ---- (d) abnormal settlement delays -------------------------------
        delay_ids = []
        for _ in range(6):
            payer, payee = rng.sample(normal_companies, 2)
            amount = rng.choice([35, 50, 95, 160]) * 1_000_000
            issue = BASE_DATE + timedelta(days=rng.randint(10, 240))
            res = self.add_payment_chain(payer, payee, amount, issue,
                                         settle_delay_days=rng.randint(45, 90))
            delay_ids.append(res["payment_id"])
        gt["settlement_delays"] = {"payment_ids": delay_ids}

        # ---- (e) rapid management changes ---------------------------------
        churn_company = self.add_company("Vira IT Services 301")
        self.add_ownership("person", self.add_person(), churn_company, 100.0)
        start = BASE_DATE + timedelta(days=30)
        churn_persons = []
        for k in range(5):  # five CEOs in 48 days
            p = self.add_person()
            churn_persons.append(p)
            s = start + timedelta(days=12 * k)
            e = start + timedelta(days=12 * (k + 1)) if k < 4 else None
            self.add_director(p, churn_company, "CEO", s, e)
        gt["management_churn"] = {
            "company_id": churn_company, "person_ids": churn_persons,
            "changes_in_window": 5, "window_days": 60,
        }

        # ---- (g) duplicate person records (entity resolution) -------------
        dup_persons = []
        base = self.persons[0]
        variant_id = self.add_person(national_id=base["national_id"])
        # spelling variant of the same name, same national id
        self.persons[variant_id - 1]["full_name"] = base["full_name"] + "i"
        some_company = normal_companies[0]
        self.add_director(variant_id, some_company, "Board Member",
                          BASE_DATE - timedelta(days=200))
        dup_persons.append({"canonical_id": base["person_id"],
                            "variant_id": variant_id,
                            "national_id": base["national_id"]})
        gt["duplicate_persons"] = dup_persons

        self.ground_truth = gt

    # ------------------------------------------------------------------ run
    def run(self) -> "Generator":
        self.build_population()
        self.plant_scenarios()
        return self

    def frames(self) -> dict[str, pd.DataFrame]:
        return {
            "companies": pd.DataFrame(self.companies),
            "persons": pd.DataFrame(self.persons),
            "addresses": pd.DataFrame(self.addresses),
            "ownership": pd.DataFrame(self.ownership),
            "directorships": pd.DataFrame(self.directorships),
            "contracts": pd.DataFrame(self.contracts),
            "invoices": pd.DataFrame(self.invoices),
            "payments": pd.DataFrame(self.payments),
        }

    def write(self, out_dir: str | Path) -> Path:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        for name, df in self.frames().items():
            df.to_csv(out / f"{name}.csv", index=False)
        (out / "ground_truth.json").write_text(
            json.dumps(self.ground_truth, indent=2, ensure_ascii=False),
            encoding="utf-8")
        return out


def generate(out_dir: str | Path) -> dict:
    """Generate the full synthetic dataset; returns the ground truth dict."""
    gen = Generator().run()
    gen.write(out_dir)
    return gen.ground_truth


if __name__ == "__main__":
    import sys
    target = sys.argv[1] if len(sys.argv) > 1 else "data"
    gt = generate(target)
    print(f"Wrote synthetic dataset to {target}")
    print("Planted scenarios:", ", ".join(gt.keys()))
