# AskBiz Store — Privacy Policy

**Effective Date:** January 1, 2026  
**Data Protection Contact:** privacy@askbiz-store.example  

---

## 1. Scope & Fictional Store Notice

This Privacy Policy describes how **AskBiz Store** collects, uses, retains, and safeguards customer personal data when shopping on our website or interacting with our AI customer support assistant. All customer records in AskBiz environments are synthetic/fictional demonstration data.

---

## 2. Information We Collect

1. **Account & Identity Data:** Full name, email address, city, country, and account creation timestamp.
2. **Order & Fulfillment Data:** Order IDs, line items, shipping method, promised/actual delivery dates, and shipping destination.
3. **Payment Metadata:** Payment method type (`credit_card`, `debit_card`, `paypal`, `gift_card`), transaction amount, payment status, and tokenized payment processor references. AskBiz **never stores full credit card numbers (PAN) or CVV security codes**; payment processing is handled by a PCI-DSS Level 1 certified provider.
4. **Support & Chat Logs:** Customer support messages, AI assistant tool-call metadata, and warranty claim attachments.
5. **Technical & Cookie Data:** Session cookies required for cart persistence, plus optional analytics cookies (disabled when Global Privacy Control or opt-out is active).

---

## 3. How We Use & Share Personal Data

AskBiz uses personal data strictly to process orders, arrange shipping, prevent fraud, handle returns/warranty claims, and answer customer support inquiries.

- **No Sale of Personal Data:** AskBiz **never sells or rents** customer personal information to data brokers, advertisers, or third parties.
- **Limited Service Providers:** Data is shared strictly on a need-to-know basis with:
  - Shipping and logistics carriers (name, city, country, tracking updates).
  - Payment processors and fraud-detection partners.
  - Cloud infrastructure providers operating under executed Data Processing Agreements (DPAs).

---

## 4. Data Retention Schedule

| Data Category | Retention Period | Post-Retention Action |
|---|---|---|
| Order, invoice, and payment audit records | **7 years** | Purged or cryptographically anonymized after statutory tax/audit window |
| Inactive customer accounts (no orders or logins) | **36 months (3 years)** | Flagged for deletion notice; anonymized **30 days** later if unconfirmed |
| AI chat transcripts & RAG retrieval logs | **90 calendar days** | Automatically purged from operational logs |
| Warranty claim photos & videos | **36 months** (or warranty expiration + **90 days**) | Permanently deleted |
| Marketing email opt-out requests | Honored within **48 hours** (max **2 business days**) | Suppression flag retained to prevent re-subscription |

---

## 5. Your Privacy Rights

Depending on your jurisdiction (including GDPR in the EU/UK and CCPA/CPRA in California), you have the right to:

- **Right to Access:** Request a copy of the personal data AskBiz holds about you.
- **Right to Rectification:** Correct inaccurate profile details (`full_name`, `email`, `city`, `country`).
- **Right to Erasure ("Right to be Forgotten"):** Request deletion of your account and personal profile. Note that transaction totals required by tax/accounting laws are retained in anonymized form for the **7-year** statutory retention period.
- **Right to Data Portability:** Export your account and order history in machine-readable **JSON or CSV** format.
- **Response Timeline:** Verified privacy requests are fulfilled within **30 calendar days** (extendable once by **15 days** with written notice for complex requests).

---

## 6. Security Controls & Least-Privilege Access

- **Encryption:** All external traffic uses **TLS 1.3**; stored databases, backups, and document embeddings are encrypted at rest using **AES-256**.
- **Analytical & AI Access Isolation:** Automated analytical queries run through a restricted read-only database role (`askbiz_readonly`) limited exclusively to business tables with a **5,000 ms** statement timeout and zero write privileges or access to internal system tables.
- **Breach Notification:** In the event of a confirmed personal data breach affecting customer records, AskBiz notifies affected users and relevant supervisory authorities within **72 hours** of discovery.

---

## 7. Children's Privacy

AskBiz does not knowingly collect personal data from individuals under **16 years of age** (or under **13 years of age** in the United States). If we learn that minor personal data has been submitted without verifiable parental consent, we delete the record within **72 hours** of verification.
