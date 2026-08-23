#!/usr/bin/env python3
"""Generate the sample document set in sample_docs/.

The PDFs are committed to the repo so a judge can clone, ingest and ask
questions without generating anything. This script exists so the corpus is
reproducible and easy to extend.

The set is deliberately awkward in the ways real SME paperwork is awkward: the
same supplier appears under a slightly different name on the invoice than in the
contract, one amount is written in words as well as figures, the expense summary
is a table rather than prose, and the meeting notes are ungrammatical. A corpus
of clean, uniform documents would flatter the retriever and teach us nothing.

    python scripts/make_sample_docs.py

Requires reportlab (dev-only): pip install -r requirements-dev.txt
"""
from __future__ import annotations

from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from reportlab.lib import colors

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "sample_docs"
# Documents held back from the baseline index and added live during the demo, so
# the "add a document, ask again, remove it, ask again" sequence is reproducible
# rather than improvised.
DEMO = ROOT / "demo_docs"

styles = getSampleStyleSheet()
H = ParagraphStyle("H", parent=styles["Heading1"], fontSize=15, spaceAfter=10)
H2 = ParagraphStyle("H2", parent=styles["Heading2"], fontSize=12, spaceAfter=6)
P = ParagraphStyle("P", parent=styles["BodyText"], fontSize=9.5, leading=14)


def build(name: str, flow: list, out: Path | None = None) -> None:
    out = out or OUT
    out.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(out / name),
        pagesize=A4,
        leftMargin=22 * mm,
        rightMargin=22 * mm,
        topMargin=20 * mm,
        bottomMargin=20 * mm,
        title=name,
    )
    doc.build(flow)
    print(f"  {name}")


def para(text: str, style=P) -> Paragraph:
    return Paragraph(text, style)


def money_table(rows: list[list[str]], widths=(85 * mm, 30 * mm, 35 * mm)) -> Table:
    t = Table(rows, colWidths=widths)
    t.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    return t


# ── 1. Supply agreement ──────────────────────────────────────────────────────
def supplier_agreement() -> None:
    build(
        "supply_agreement_sahel_rice.pdf",
        [
            para("SUPPLY AGREEMENT", H),
            para(
                "This Agreement is made on 14 February 2026 between "
                "<b>Sahel Rice Trading SARL</b>, of Zone Industrielle Bassa, Douala, "
                "Cameroon (the \"Supplier\"), and <b>Marché Bonanjo Provisions</b>, of "
                "142 Rue Joffre, Bonanjo, Douala, Cameroon (the \"Buyer\")."
            ),
            Spacer(1, 6),
            para("1. Goods", H2),
            para(
                "The Supplier shall supply parboiled long-grain rice in 50 kg sacks, "
                "grade B, moisture content not exceeding 14%."
            ),
            para("2. Price", H2),
            para(
                "The unit price is XAF 24,500 per 50 kg sack, fixed for the first six "
                "months of this Agreement. Thereafter the price may be revised once per "
                "quarter on thirty (30) days written notice."
            ),
            para("3. Minimum order", H2),
            para(
                "The Buyer undertakes to purchase not less than 200 sacks per calendar "
                "month. Orders below this quantity attract a small-order surcharge of "
                "XAF 60,000 per delivery."
            ),
            PageBreak(),
            para("4. Payment terms", H2),
            para(
                "Payment shall be made within <b>thirty (30) days</b> of the date of "
                "invoice, by bank transfer to the account nominated by the Supplier. "
                "A discount of two percent (2%) applies to invoices settled within ten "
                "(10) days of the invoice date."
            ),
            para(
                "Amounts outstanding after the thirty day period accrue interest at "
                "<b>1.5% per month</b>, calculated daily, until settled in full."
            ),
            para("5. Delivery", H2),
            para(
                "Delivery is to the Buyer's warehouse at Zone Bassa, Douala, within "
                "seven (7) working days of a confirmed order. Risk passes to the Buyer "
                "on unloading."
            ),
            para("6. Term and termination", H2),
            para(
                "This Agreement runs for twelve (12) months from the date above and "
                "renews automatically for further twelve month periods unless either "
                "party gives sixty (60) days written notice."
            ),
            Spacer(1, 10),
            para(
                "Signed: A. Diallo, Director, Sahel Rice Trading SARL — "
                "N. Etoundi, Proprietor, Marché Bonanjo Provisions"
            ),
        ],
    )


# ── 2 & 3. Invoices ──────────────────────────────────────────────────────────
def invoices() -> None:
    build(
        "invoice_SRT_2026_0142.pdf",
        [
            para("INVOICE", H),
            # Note the trading-name mismatch against the contract: the retriever has
            # to bridge "Sahel Rice Trading SARL" and "Sahel Rice Trdg."
            para(
                "<b>Sahel Rice Trdg. SARL</b><br/>Zone Industrielle Bassa, Douala<br/>"
                "Taxpayer no. M071612345678P"
            ),
            Spacer(1, 8),
            para(
                "Invoice number: SRT/2026/0142<br/>"
                "Invoice date: 3 June 2026<br/>"
                "Due date: 3 July 2026<br/>"
                "Bill to: Marché Bonanjo Provisions, 142 Rue Joffre, Douala"
            ),
            Spacer(1, 10),
            money_table(
                [
                    ["Description", "Qty", "Amount (XAF)"],
                    ["Parboiled rice, 50 kg sack, grade B", "240", "5,880,000"],
                    ["Delivery, Bassa warehouse", "1", "0"],
                    ["Subtotal", "", "5,880,000"],
                    ["VAT 19.25%", "", "1,131,900"],
                    ["Total due", "", "7,011,900"],
                ]
            ),
            Spacer(1, 10),
            para(
                "Seven million eleven thousand nine hundred francs CFA. "
                "Payment terms: 30 days net. Early settlement discount of 2% applies "
                "if paid on or before 13 June 2026."
            ),
        ],
    )
    build(
        "invoice_KM_2026_0087.pdf",
        [
            para("INVOICE", H),
            para(
                "<b>Kribi Millers Ltd</b><br/>Route de Kribi, Edéa, Cameroon<br/>"
                "Taxpayer no. M082209876543X"
            ),
            Spacer(1, 8),
            para(
                "Invoice number: KM/2026/0087<br/>"
                "Invoice date: 19 May 2026<br/>"
                "Due date: 18 June 2026<br/>"
                "Bill to: Marché Bonanjo Provisions, Douala"
            ),
            Spacer(1, 10),
            money_table(
                [
                    ["Description", "Qty", "Amount (XAF)"],
                    ["Maize flour, 25 kg sack", "150", "1,725,000"],
                    ["Palm oil, 20 L jerrican", "40", "1,040,000"],
                    ["Subtotal", "", "2,765,000"],
                    ["VAT 19.25%", "", "532,263"],
                    ["Total due", "", "3,297,263"],
                ]
            ),
            Spacer(1, 10),
            para(
                "Payment terms: 45 days from invoice date. Late payment penalty 2% per "
                "month. Bank: Afriland First Bank, Douala."
            ),
        ],
    )


# ── 4. Warehouse lease ───────────────────────────────────────────────────────
def lease() -> None:
    build(
        "warehouse_lease_bassa.pdf",
        [
            para("LEASE AGREEMENT — COMMERCIAL WAREHOUSE", H),
            para(
                "Between <b>Sté Immobilière Wouri</b> (the Lessor) and "
                "<b>Marché Bonanjo Provisions</b> (the Lessee), dated 1 January 2026."
            ),
            para("Premises", H2),
            para(
                "Warehouse unit 4B, 320 square metres, Zone Industrielle Bassa, Douala, "
                "together with non-exclusive use of the loading yard."
            ),
            para("Rent", H2),
            para(
                "Monthly rent of XAF 450,000, payable in advance on or before the fifth "
                "(5th) day of each month. Rent is reviewed annually, capped at an "
                "increase of 7% per review."
            ),
            para("Deposit", H2),
            para(
                "A security deposit equal to three (3) months rent, being XAF 1,350,000, "
                "was paid on signature and is refundable on expiry less any deductions "
                "for damage."
            ),
            para("Term", H2),
            para(
                "Three (3) years from 1 January 2026, with an option to renew for a "
                "further three years exercisable by written notice not less than ninety "
                "(90) days before expiry."
            ),
            para("Utilities and repairs", H2),
            para(
                "The Lessee is responsible for electricity, water and internal repairs. "
                "The Lessor is responsible for the roof, external walls and structural "
                "repairs."
            ),
        ],
    )


# ── 5. Meeting notes (deliberately messy) ────────────────────────────────────
def customer_notes() -> None:
    build(
        "customer_notes_ngozi.pdf",
        [
            para("Notes — customer visits", H),
            para("kept by N. Etoundi, not typed up properly, sorry", P),
            Spacer(1, 8),
            para("<b>11 March 2026 — Mama Ngozi (Bonabéri stall)</b>", P),
            para(
                "wants 30 sacks rice every 2 weeks not monthly. asked about credit — "
                "said we can do 14 days after 3 months of on-time payment, she agreed. "
                "complained the March delivery arrived wet, 2 sacks spoiled, we replaced "
                "them free. she wants palm oil too if price is under 26,000 the jerrican."
            ),
            Spacer(1, 6),
            para("<b>2 April 2026 — Mama Ngozi follow up</b>", P),
            para(
                "credit arrangement working. she paid the March invoice in 12 days. "
                "asked again about palm oil, Kribi Millers quoted 26,000 so it is just "
                "over her limit. told her we will look for another supplier."
            ),
            Spacer(1, 6),
            para("<b>18 April 2026 — Chez Fatou restaurant</b>", P),
            para(
                "new customer, small orders, 10 sacks a month, pays cash on delivery. "
                "no credit. wants a receipt each time for her accountant."
            ),
            Spacer(1, 6),
            para("<b>7 May 2026 — Mama Ngozi</b>", P),
            para(
                "she is opening a second stall at Deido in August, will need maybe 50 "
                "sacks a fortnight from then. need to check with Sahel if they can hold "
                "the 24,500 price if we go over 400 sacks a month."
            ),
        ],
    )


# ── 6. Quarterly expenses ────────────────────────────────────────────────────
def expenses() -> None:
    build(
        "expenses_q2_2026.pdf",
        [
            para("EXPENSE SUMMARY — Q2 2026 (April–June)", H),
            para("Marché Bonanjo Provisions — prepared 4 July 2026", P),
            Spacer(1, 10),
            money_table(
                [
                    ["Category", "Month", "Amount (XAF)"],
                    ["Stock purchases — rice", "April", "4,900,000"],
                    ["Stock purchases — rice", "May", "5,145,000"],
                    ["Stock purchases — rice", "June", "5,880,000"],
                    ["Stock purchases — flour and oil", "May", "2,765,000"],
                    ["Warehouse rent", "April", "450,000"],
                    ["Warehouse rent", "May", "450,000"],
                    ["Warehouse rent", "June", "450,000"],
                    ["Transport and fuel", "Quarter", "1,180,000"],
                    ["Wages — 3 staff", "Quarter", "2,340,000"],
                    ["Electricity and water", "Quarter", "365,000"],
                    ["Generator maintenance", "June", "185,000"],
                    ["Mobile money and bank charges", "Quarter", "97,500"],
                    ["Total", "", "24,207,500"],
                ]
            ),
            Spacer(1, 10),
            para(
                "Largest single category is stock purchases at XAF 18,690,000, being "
                "77% of quarterly expenditure. Rent is fixed at XAF 1,350,000 per "
                "quarter. Transport rose 18% against Q1 2026 following the fuel price "
                "increase in April."
            ),
        ],
    )


# ── 7. Generator maintenance contract ────────────────────────────────────────
def maintenance() -> None:
    build(
        "generator_maintenance_contract.pdf",
        [
            para("MAINTENANCE CONTRACT — STANDBY GENERATOR", H),
            para(
                "Between <b>Douala Power Services</b> (the Contractor) and "
                "<b>Marché Bonanjo Provisions</b> (the Client), effective 1 March 2026."
            ),
            para("Equipment", H2),
            para("One 30 kVA diesel standby generator, serial DPS-30-11842, installed at the Bassa warehouse."),
            para("Scope", H2),
            para(
                "Quarterly servicing comprising oil and filter change, coolant check, "
                "battery test and load test. Emergency call-out within 24 hours of "
                "notification during business hours."
            ),
            para("Charges", H2),
            para(
                "Annual fee of XAF 740,000 payable in four quarterly instalments of "
                "XAF 185,000, each due on the first day of the quarter. Parts are "
                "charged separately at cost plus 15%."
            ),
            para("Exclusions", H2),
            para(
                "Fuel, alternator rewinding and damage caused by operator error are "
                "excluded. Response outside business hours attracts a call-out fee of "
                "XAF 45,000."
            ),
            para("Term", H2),
            para("Twelve months, renewable by agreement. Either party may terminate on 30 days notice."),
        ],
    )


# ── 8. Microfinance loan ─────────────────────────────────────────────────────
def loan() -> None:
    build(
        "microfinance_loan_agreement.pdf",
        [
            para("LOAN AGREEMENT", H),
            para(
                "Between <b>Crédit du Littoral SA</b>, a licensed microfinance institution "
                "of Avenue de Gaulle, Douala (the \"Lender\"), and "
                "<b>Marché Bonanjo Provisions</b> (the \"Borrower\"), dated 1 April 2026."
            ),
            para("1. Facility", H2),
            para(
                "The Lender advances a working capital facility of "
                "<b>XAF 8,000,000</b> for the purchase of stock."
            ),
            para("2. Term and repayment", H2),
            para(
                "Eighteen (18) months from the date of this Agreement. The Borrower shall "
                "repay <b>XAF 512,000</b> monthly, due on the tenth (10th) day of each "
                "month. The final repayment falls due on 10 September 2027."
            ),
            para("3. Interest", H2),
            para("Interest accrues at fourteen percent (14%) per annum, fixed for the full term."),
            para("4. Security", H2),
            para(
                "The Borrower pledges the stock of rice, flour and palm oil held at the "
                "Bassa warehouse, unit 4B, declared to the Lender at a value of "
                "XAF 12,000,000. The Borrower shall keep the pledged stock insured "
                "against fire, flood and theft for not less than XAF 20,000,000 for the "
                "duration of this Agreement, and shall produce the policy on request."
            ),
            para("5. Guarantee", H2),
            para(
                "N. Etoundi guarantees the Borrower's obligations personally and without "
                "limitation."
            ),
            para("6. Early repayment", H2),
            para(
                "The Borrower may repay the facility in full at any time after the first "
                "six (6) months, subject to an early settlement fee of two percent (2%) of "
                "the balance then outstanding. Repayment within the first six months is "
                "not permitted."
            ),
            para("7. Default", H2),
            para(
                "If two (2) consecutive monthly repayments are missed, the whole of the "
                "outstanding balance becomes immediately due and the Lender may enforce "
                "the pledge over the stock without further notice."
            ),
        ],
    )


# ── 9. Stock insurance policy ────────────────────────────────────────────────
def insurance() -> None:
    build(
        "stock_insurance_policy.pdf",
        [
            para("COMMERCIAL STOCK INSURANCE — POLICY SCHEDULE", H),
            para(
                "<b>Wouri Général Assurances</b><br/>"
                "Policy number: WGA/COM/2026/4471<br/>"
                "Insured: Marché Bonanjo Provisions<br/>"
                "Period of cover: 1 April 2026 to 31 March 2027"
            ),
            para("Property insured", H2),
            para(
                "Stock of rice, maize flour and palm oil held at the Bassa warehouse, "
                "unit 4B, Zone Industrielle Bassa, Douala."
            ),
            para("Sum insured", H2),
            para("XAF 20,000,000. Annual premium XAF 340,000, payable in one instalment."),
            para("Perils covered", H2),
            para(
                "Fire and lightning. Flood and storm. Burglary involving forcible entry to "
                "the premises. Accidental impact by vehicles."
            ),
            para("Exclusions", H2),
            para(
                "This policy does <b>not</b> cover: water damage entering through the roof, "
                "walls or windows, unless the defect was reported to the Insurer in writing "
                "within fourteen (14) days of discovery; theft where there is no evidence of "
                "forcible entry; deterioration caused by inherent vice, vermin or improper "
                "storage; and loss of profit or consequential loss of any kind."
            ),
            para("Deductible", H2),
            para("XAF 250,000 for each and every claim."),
            para("Claims procedure", H2),
            para(
                "The Insured must notify the Insurer within five (5) working days of any "
                "event likely to give rise to a claim, and must not dispose of damaged stock "
                "before inspection."
            ),
        ],
    )


# ── 10. Customs clearing invoice ─────────────────────────────────────────────
def customs() -> None:
    build(
        "customs_clearing_invoice.pdf",
        [
            para("CLEARING AGENT INVOICE", H),
            para(
                "<b>Wouri Transit &amp; Clearing SARL</b><br/>"
                "Rue du Port, Douala<br/>"
                "Invoice reference: WTC/2026/1180<br/>"
                "Date: 12 June 2026"
            ),
            Spacer(1, 8),
            para(
                "Consignment: 480 sacks parboiled rice, 50 kg, container MSKU4471203, "
                "discharged at the Port of Douala on 12 June 2026. "
                "Bill to: Marché Bonanjo Provisions."
            ),
            Spacer(1, 10),
            money_table(
                [
                    ["Charge", "", "Amount (XAF)"],
                    ["Customs duty", "", "1,176,000"],
                    ["VAT on imported goods", "", "1,131,900"],
                    ["Clearing agent's fee", "", "185,000"],
                    ["Port handling", "", "240,000"],
                    ["Total payable", "", "2,732,900"],
                ]
            ),
            Spacer(1, 10),
            para("Storage and demurrage", H2),
            para(
                "The consignment attracts <b>seven (7) free storage days</b> from the date "
                "of discharge. Free storage on this container therefore expires on "
                "<b>19 June 2026</b>. Thereafter demurrage of XAF 12,000 per container per "
                "day is charged by the terminal and will be invoiced separately."
            ),
            para(
                "Payment of this invoice is due on presentation. Containers are not "
                "released until customs duty and VAT are settled in full."
            ),
        ],
    )


# ── 11. Supplier price increase notice (demo: added live) ────────────────────
def price_increase() -> None:
    build(
        "supplier_price_increase_notice.pdf",
        [
            para("NOTICE OF PRICE REVISION", H),
            para(
                "<b>Sahel Rice Trading SARL</b><br/>Zone Industrielle Bassa, Douala<br/>"
                "5 August 2026"
            ),
            Spacer(1, 8),
            para("To: Marché Bonanjo Provisions, 142 Rue Joffre, Bonanjo, Douala"),
            Spacer(1, 8),
            para(
                "Dear Madam, Sir,<br/><br/>"
                "We write to notify you of a revision to the unit price of parboiled "
                "long-grain rice supplied under our Supply Agreement of 14 February 2026."
            ),
            para(
                "The price per 50 kg sack will increase from <b>XAF 24,500</b> to "
                "<b>XAF 26,000</b>, an increase of XAF 1,500 per sack. The revised price "
                "takes effect on <b>15 September 2026</b> and applies to orders placed on "
                "or after that date."
            ),
            para(
                "This letter constitutes the thirty (30) days written notice of price "
                "revision required under clause 2 of the Supply Agreement. Orders placed "
                "before 15 September 2026 remain at the existing price of XAF 24,500 per "
                "sack. All other terms of the Agreement are unchanged."
            ),
            para(
                "The revision follows sustained increases in freight and import costs. We "
                "remain grateful for your custom."
            ),
            Spacer(1, 10),
            para("A. Diallo<br/>Director, Sahel Rice Trading SARL"),
        ],
        out=DEMO,
    )


# ── 12. Invoice applying the new price early (demo: added live) ─────────────
def early_price_invoice() -> None:
    build(
        "invoice_SRT_2026_0169.pdf",
        [
            para("INVOICE", H),
            para(
                "<b>Sahel Rice Trdg. SARL</b><br/>Zone Industrielle Bassa, Douala<br/>"
                "Taxpayer no. M071612345678P"
            ),
            Spacer(1, 8),
            para(
                "Invoice number: SRT/2026/0169<br/>"
                "Invoice date: 20 August 2026<br/>"
                "Due date: 19 September 2026<br/>"
                "Bill to: Marché Bonanjo Provisions, 142 Rue Joffre, Douala"
            ),
            Spacer(1, 10),
            money_table(
                [
                    ["Description", "Qty", "Amount (XAF)"],
                    ["Parboiled rice, 50 kg sack, grade B", "200", "5,200,000"],
                    ["Subtotal", "", "5,200,000"],
                    ["VAT 19.25%", "", "1,001,000"],
                    ["Total due", "", "6,201,000"],
                ]
            ),
            Spacer(1, 10),
            para(
                "Unit price applied: <b>XAF 26,000</b> per 50 kg sack. "
                "Payment terms: 30 days net."
            ),
        ],
        out=DEMO,
    )


def main() -> None:
    print(f"writing baseline documents to {OUT}")
    supplier_agreement()
    invoices()
    lease()
    customer_notes()
    expenses()
    maintenance()
    loan()
    insurance()
    customs()
    print(f"writing demo documents to {DEMO}")
    price_increase()
    early_price_invoice()
    print("done")


if __name__ == "__main__":
    main()
