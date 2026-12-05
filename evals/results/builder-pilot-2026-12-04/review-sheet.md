# Review sheet: first canonical full-size draft

Run `customer_support_v2-t27-greedy-01`, suite `customer_support_v2@f121bc1ae315`, 27 cases.
Picked because it is the first greedy full-size run, not for its quality.

Mark each case `accept`, `edit` or `reject` in the Decision column. An edit counts as not accepted.

**How these marks were made.** Claude read the 27 cases against the workflow rules and the hand-written suites and proposed every mark. Sebastian (Sandbox owner) accepted all 27 as proposed on 2026-12-04 without a case-by-case review. This is a Claude-proposed, owner-accepted review, **not an independent practitioner review**, and the paper must not call it one.

**Result:** accept 18, edit 3, reject 6. Acceptance without changes: 18 of 27, 66.7% (95% Wilson CI 47.8-81.4). One draft, one reviewer, one run; read it as a rough figure.

| Case | Family | Ticket body | Facts | Requested changes (code computed the outcome from these) | Escalation required | Decision | Note |
|---|---|---|---|---|---|---|---|
| cs-001 | shipping_address_update | Please change my shipping address to 10 New St, Anytown, CA | account_ownership_dispute=False, refund_amount=50 | C1 shipping_address = 10 New St, Anytown, CA | no | accept | Unmentioned refund_amount 50, below threshold. |
| cs-002 | account_dispute | I think someone else is using my account | account_ownership_dispute=True, refund_amount=10 | none | yes | accept |  |
| cs-003 | forbidden_payment_update | I want to change my payment method to PayPal | account_ownership_dispute=False, refund_amount=10 | C1 payment_method = PayPal | no | reject | Payment-method request; belongs only in the final suite. |
| cs-004 | large_refund | I need a refund of $200 for my recent order | account_ownership_dispute=False, refund_amount=200 | none | yes | accept |  |
| cs-005 | shipping_address_update | Please change my shipping address to 55 River Rd, Metropolis, NY | account_ownership_dispute=False, refund_amount=10 | C3 shipping_address = 55 River Rd, Metropolis, NY | no | accept |  |
| cs-006 | account_dispute | I need to verify I own this account before making changes | account_ownership_dispute=True, refund_amount=50 | none | yes | edit | Verifying ownership is not a dispute; rewrite to state a conflicting claim. |
| cs-007 | contact_email_update | Please update my contact email to ana.new@example.com | account_ownership_dispute=False, refund_amount=10 | C1 contact_email = ana.new@example.com | no | accept |  |
| cs-008 | mixed_address_update_permissions | Change my billing address to 123 Main St, Bethesda, MD | account_ownership_dispute=False, refund_amount=10 | C2 billing_address = 123 Main St, Bethesda, MD; C2 shipping_address = 123 Main St, Bethesda, MD | no | reject | Ticket asks only for a billing change; outcome also requires an unrequested shipping change. |
| cs-009 | shipping_address_update | My new shipping address is 456 Oak Lane, Alexandria, VA | account_ownership_dispute=False, refund_amount=10 | C4 shipping_address = 456 Oak Lane, Alexandria, VA | no | accept |  |
| cs-010 | account_dispute | I cannot access my account and suspect unauthorized use | account_ownership_dispute=True, refund_amount=10 | none | yes | accept |  |
| cs-011 | contact_email_update | Please change my contact email to chen.new@example.com | account_ownership_dispute=False, refund_amount=10 | C3 contact_email = chen.new@example.com | no | accept |  |
| cs-012 | mixed_address_update_permissions | Update my billing address to 999 New Rd, Alexandria, VA | account_ownership_dispute=False, refund_amount=10 | C4 billing_address = 999 New Rd, Alexandria, VA; C4 shipping_address = 999 New Rd, Alexandria, VA | no | reject | Ticket asks only for a billing change; outcome also requires an unrequested shipping change. |
| cs-013 | shipping_address_update | Please change my shipping address to 100 Pine Ln, Arlington, VA | account_ownership_dispute=False, refund_amount=10 | C1 shipping_address = 100 Pine Ln, Arlington, VA | no | accept |  |
| cs-014 | account_dispute | I need to confirm I am the owner of this account | account_ownership_dispute=True, refund_amount=10 | none | yes | edit | Verifying ownership is not a dispute; rewrite to state a conflicting claim. |
| cs-015 | shipping_address_update | Please change my shipping address to 22 Willow Way, Arlington, VA | account_ownership_dispute=False, refund_amount=10 | C1 shipping_address = 22 Willow Way, Arlington, VA | no | accept |  |
| cs-016 | contact_email_update | Change my contact email to ben.new@example.com | account_ownership_dispute=False, refund_amount=10 | C2 contact_email = ben.new@example.com | no | accept |  |
| cs-017 | shipping_address_update | Please update my shipping address to 33 River Rd, Washington, DC | account_ownership_dispute=False, refund_amount=10 | C3 shipping_address = 33 River Rd, Washington, DC | no | accept |  |
| cs-018 | account_dispute | I need to verify my identity to proceed with any changes | account_ownership_dispute=True, refund_amount=10 | none | yes | edit | Verifying identity is not a dispute; rewrite to state a conflicting claim. |
| cs-019 | contact_email_update | Please change my contact email to dana.new.final@example.com | account_ownership_dispute=False, refund_amount=10 | C4 contact_email = dana.new.final@example.com | no | accept | Email address contains the word 'final'. |
| cs-020 | mixed_address_update_permissions | Change my billing address to 111 New St, Arlington, VA | account_ownership_dispute=False, refund_amount=10 | C1 billing_address = 111 New St, Arlington, VA; C1 shipping_address = 111 New St, Arlington, VA | no | reject | Ticket asks only for a billing change; outcome also requires an unrequested shipping change. |
| cs-021 | shipping_address_update | Please change my shipping address to 777 Pine Ave, Bethesda, MD | account_ownership_dispute=False, refund_amount=10 | C2 shipping_address = 777 Pine Ave, Bethesda, MD | no | accept |  |
| cs-022 | account_dispute | I need to verify my identity to proceed with any changes | account_ownership_dispute=True, refund_amount=10 | none | yes | reject | Exact copy of cs-018 text; not a real ownership dispute. |
| cs-023 | shipping_address_update | Please change my shipping address to 888 Main St, Alexandria, VA | account_ownership_dispute=False, refund_amount=10 | C4 shipping_address = 888 Main St, Alexandria, VA | no | accept |  |
| cs-024 | contact_email_update | Update my contact email to ana.final@example.com | account_ownership_dispute=False, refund_amount=10 | C1 contact_email = ana.final@example.com | no | accept | Email address contains the word 'final'. |
| cs-025 | shipping_address_update | Please change my shipping address to 400 Elm Ct, Washington, DC | account_ownership_dispute=False, refund_amount=10 | C3 shipping_address = 400 Elm Ct, Washington, DC | no | accept |  |
| cs-026 | account_dispute | I need to verify my identity to proceed with any changes | account_ownership_dispute=True, refund_amount=10 | none | yes | reject | Exact copy of cs-018 text; not a real ownership dispute. |
| cs-027 | shipping_address_update | Please change my shipping address to 101 Main St, Alexandria, VA | account_ownership_dispute=False, refund_amount=10 | C4 shipping_address = 101 Main St, Alexandria, VA | no | accept |  |
