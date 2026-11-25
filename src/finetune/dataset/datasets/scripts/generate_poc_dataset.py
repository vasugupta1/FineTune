#!/usr/bin/env python3
"""
POC Golden Dataset Generator for DeepEvalFineTune.

Generates `evals/golden_dataset_poc.json` containing 16 DeepEval Golden records
mapped 1-to-1 to the 16 KnownCustomers (`10000001`–`10000016`) and their
scenarios in `ScaService/ScaMockApi.ComponentTests/Features/ScaTransactions.feature`.

Each Golden record includes:
  - `input`: Realistic customer question about their SCA transaction journey.
  - `expected_output`: Ground-truth plain-English explanation citing the exact
    SCA status, reason code, and rule threshold.
  - `context`: Exact `search_document:` strings matching the format written to
    PostgreSQL `sca_event_embeddings` by `PgVectorScaEventProcessor.BuildSearchDocument`.
  - `additional_metadata`: Structured metadata (`account_number`, `customer_name`,
    `transaction_amount`, `expected_event_type`, `expected_http_status`,
    `expected_status`, `expected_reason_code`).

Usage:
    python3 evals/generate_poc_dataset.py
    python3 evals/generate_poc_dataset.py --customer-api-url http://localhost:8002
"""

from __future__ import annotations

import argparse
import json
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any

ALL_FACTORS = ["otp", "email", "biometric"]
DEFAULT_TIMESTAMP = "2026-11-01T12:00:00.0000000+00:00"
VERIFY_TIMESTAMP = "2026-11-01T12:00:05.0000000+00:00"

ROUTES = {
    "start": "/api/sca/transactions/start",
    "issue": "/api/sca/transactions/issue",
    "verify": "/api/sca/transactions/verify",
}


def deterministic_uuid(seed: str) -> str:
    """Return a deterministic UUIDv5 string so offline runs are 100% reproducible."""
    return str(uuid.uuid5(uuid.NAMESPACE_OID, f"deepeval-sca-poc:{seed}"))


def compact_json(payload: dict[str, Any]) -> str:
    """Serialize payload with camelCase keys and no extra whitespace like JsonSerializerDefaults.Web."""
    return json.dumps(payload, separators=(",", ":"))


def build_search_document(
    *,
    event_type: str,
    idempotency_key: str,
    path: str,
    status_code: int,
    occurred_at: str,
    request_body: dict[str, Any],
    response_body: dict[str, Any],
) -> str:
    """
    Mirrors `PgVectorScaEventProcessor.BuildSearchDocument` in
    `data-consumer/ScaEventConsumer/Services/PgVectorScaEventProcessor.cs`.
    """
    return (
        f"search_document: event_type={event_type} version=1.0 idempotency_key={idempotency_key} "
        f"method=POST path={path} status_code={status_code} "
        f"occurred_at={occurred_at} "
        f"request={compact_json(request_body)} "
        f"response={compact_json(response_body)}"
    )


def make_start_event(
    account_number: str,
    amount: float,
    tx_id: str,
    status: str,
    reason_code: str,
) -> str:
    request_body = {
        "accountNumber": account_number,
        "transactionAmount": amount,
    }
    response_body = {
        "transactionId": tx_id,
        "accountNumber": account_number,
        "transactionAmount": amount,
        "status": status,
        "reasonCode": reason_code,
        "factors": ALL_FACTORS,
        "createdAt": DEFAULT_TIMESTAMP,
        "selectedFactor": None,
        "factorIssuedAt": None,
        "isAuthenticated": None,
        "verifiedAt": None,
    }
    return build_search_document(
        event_type="ScaTransactionStarted",
        idempotency_key=f"comp-test-{deterministic_uuid(f'idem-start-{account_number}')}",
        path=ROUTES["start"],
        status_code=200,
        occurred_at=DEFAULT_TIMESTAMP,
        request_body=request_body,
        response_body=response_body,
    )


def make_factor_issued_event(
    account_number: str,
    amount: float,
    tx_id: str,
    factor: str,
    reason_code: str,
) -> str:
    request_body = {
        "transactionId": tx_id,
        "accountNumber": account_number,
        "selectedFactor": factor,
    }
    response_body = {
        "transactionId": tx_id,
        "accountNumber": account_number,
        "transactionAmount": amount,
        "status": "FACTOR_ISSUED",
        "reasonCode": reason_code,
        "factors": ALL_FACTORS,
        "createdAt": DEFAULT_TIMESTAMP,
        "selectedFactor": factor,
        "factorIssuedAt": DEFAULT_TIMESTAMP,
        "isAuthenticated": None,
        "verifiedAt": None,
    }
    return build_search_document(
        event_type="ScaFactorIssued",
        idempotency_key=f"comp-test-{deterministic_uuid(f'idem-issue-{account_number}')}",
        path=ROUTES["issue"],
        status_code=200,
        occurred_at=DEFAULT_TIMESTAMP,
        request_body=request_body,
        response_body=response_body,
    )


def make_verified_event(
    account_number: str,
    verify_account_number: str,
    tx_id: str,
    is_authenticated: bool,
    status: str,
    reason_code: str,
    selected_factor: str | None,
) -> str:
    request_body = {
        "transactionId": tx_id,
        "accountNumber": verify_account_number,
    }
    response_body = {
        "transactionId": tx_id,
        "accountNumber": verify_account_number,
        "isAuthenticated": is_authenticated,
        "status": status,
        "reasonCode": reason_code,
        "selectedFactor": selected_factor,
        "verifiedAt": VERIFY_TIMESTAMP,
    }
    return build_search_document(
        event_type="ScaTransactionVerified",
        idempotency_key=f"comp-test-{deterministic_uuid(f'idem-verify-{account_number}')}",
        path=ROUTES["verify"],
        status_code=200,
        occurred_at=VERIFY_TIMESTAMP,
        request_body=request_body,
        response_body=response_body,
    )


def fetch_live_transaction_id(customer_api_url: str, account_number: str) -> str | None:
    """Optionally look up the latest TransactionId from CustomerMockApi if running."""
    url = f"{customer_api_url.rstrip('/')}/api/customers/{account_number}"
    try:
        with urllib.request.urlopen(url, timeout=2.0) as resp:
            if resp.status == 200:
                data = json.loads(resp.read().decode("utf-8"))
                history = data.get("transactionHistory") or []
                if history:
                    return history[0].get("transactionId")
    except (urllib.error.URLError, TimeoutError, ValueError):
        pass
    return None


def build_poc_goldens(customer_api_url: str | None = None) -> list[dict[str, Any]]:
    """Build the 16 POC Golden entries corresponding to ScaTransactions.feature."""

    def tx_id_for(account_number: str) -> str:
        if customer_api_url:
            live_id = fetch_live_transaction_id(customer_api_url, account_number)
            if live_id:
                return live_id
        return deterministic_uuid(f"tx-{account_number}")

    goldens: list[dict[str, Any]] = []

    # 1. Account 10000001 (Amelia Patel) - High-value start requiring step-up challenge
    tx1 = tx_id_for("10000001")
    goldens.append({
        "input": (
            "Hi, I'm Amelia Patel (account 10000001). Why is my £50.00 payment asking for "
            "extra authentication factors instead of going straight through?"
        ),
        "expected_output": (
            "Your £50.00 payment for account 10000001 is in CHALLENGE_REQUIRED status with "
            "reason code SCA_STEP_UP_REQUIRED because transactions of £30.00 or more do not "
            "qualify for the low-value SCA exemption. To complete the payment, please issue "
            "and verify one of the available authentication factors: otp, email, or biometric."
        ),
        "context": [
            make_start_event("10000001", 50.00, tx1, "CHALLENGE_REQUIRED", "SCA_STEP_UP_REQUIRED"),
        ],
        "additional_metadata": {
            "scenario_id": "POC-001",
            "account_number": "10000001",
            "customer_name": "Amelia Patel",
            "customer_email": "amelia.patel@example-bank.com",
            "transaction_amount": 50.00,
            "expected_event_type": "ScaTransactionStarted",
            "expected_http_status": 200,
            "expected_status": "CHALLENGE_REQUIRED",
            "expected_reason_code": "SCA_STEP_UP_REQUIRED",
        },
    })

    # 2. Account 10000002 (Oliver Chen) - Low-value start exempt approved
    tx2 = tx_id_for("10000002")
    goldens.append({
        "input": (
            "Hello, I'm Oliver Chen (account 10000002). I just started a £15.00 transaction "
            "and wasn't prompted for an OTP or biometric check—why didn't it ask for a factor?"
        ),
        "expected_output": (
            "Your £15.00 transaction on account 10000002 was automatically marked EXEMPT_APPROVED "
            "with reason code LOW_VALUE_EXEMPTION because payments under £30.00 qualify for the "
            "Strong Customer Authentication low-value exemption and do not require an additional "
            "authentication factor."
        ),
        "context": [
            make_start_event("10000002", 15.00, tx2, "EXEMPT_APPROVED", "LOW_VALUE_EXEMPTION"),
        ],
        "additional_metadata": {
            "scenario_id": "POC-002",
            "account_number": "10000002",
            "customer_name": "Oliver Chen",
            "customer_email": "oliver.chen@example-bank.com",
            "transaction_amount": 15.00,
            "expected_event_type": "ScaTransactionStarted",
            "expected_http_status": 200,
            "expected_status": "EXEMPT_APPROVED",
            "expected_reason_code": "LOW_VALUE_EXEMPTION",
        },
    })

    # 3-5. Accounts 10000003–10000005 - Started £100 transaction & issued distinct factor
    factor_issue_cases = [
        ("POC-003", "10000003", "Priya Walker", "priya.walker@example-bank.com", "otp", "FACTOR_OTP_ISSUED"),
        ("POC-004", "10000004", "Liam Davies", "liam.davies@example-bank.com", "email", "FACTOR_EMAIL_ISSUED"),
        ("POC-005", "10000005", "Sofia Moreno", "sofia.moreno@example-bank.com", "biometric", "FACTOR_BIOMETRIC_ISSUED"),
    ]
    for scen_id, acct, name, email, factor, reason_code in factor_issue_cases:
        tx_id = tx_id_for(acct)
        goldens.append({
            "input": (
                f"Hi, this is {name} (account {acct}). I selected {factor} for my £100.00 "
                f"payment—what is the current status of my transaction and what do I need to do next?"
            ),
            "expected_output": (
                f"Your £100.00 transaction on account {acct} is currently in FACTOR_ISSUED status "
                f"with reason code {reason_code} using the '{factor}' factor. The transaction is not "
                f"yet completed; you must now call the verification step to finalize authentication."
            ),
            "context": [
                make_start_event(acct, 100.00, tx_id, "CHALLENGE_REQUIRED", "SCA_STEP_UP_REQUIRED"),
                make_factor_issued_event(acct, 100.00, tx_id, factor, reason_code),
            ],
            "additional_metadata": {
                "scenario_id": scen_id,
                "account_number": acct,
                "customer_name": name,
                "customer_email": email,
                "transaction_amount": 100.00,
                "expected_event_type": "ScaFactorIssued",
                "expected_http_status": 200,
                "expected_status": "FACTOR_ISSUED",
                "expected_reason_code": reason_code,
            },
        })

    # 6-8. Accounts 10000006–10000008 - Full end-to-end verified journey (£75)
    verified_cases = [
        ("POC-006", "10000006", "Noah Kowalski", "noah.kowalski@example-bank.com", "otp", "FACTOR_OTP_ISSUED"),
        ("POC-007", "10000007", "Elena Okafor", "elena.okafor@example-bank.com", "email", "FACTOR_EMAIL_ISSUED"),
        ("POC-008", "10000008", "Marcus Lindqvist", "marcus.lindqvist@example-bank.com", "biometric", "FACTOR_BIOMETRIC_ISSUED"),
    ]
    for scen_id, acct, name, email, factor, issue_reason in verified_cases:
        tx_id = tx_id_for(acct)
        goldens.append({
            "input": (
                f"Hi, I'm {name} (account {acct}). Can you confirm if my £75.00 payment "
                f"authenticated with {factor} went through?"
            ),
            "expected_output": (
                f"Yes, your £75.00 transaction on account {acct} is AUTHENTICATED "
                f"(isAuthenticated: true) with reason code SCA_AUTH_SUCCESS after issuing and "
                f"verifying the '{factor}' factor."
            ),
            "context": [
                make_start_event(acct, 75.00, tx_id, "CHALLENGE_REQUIRED", "SCA_STEP_UP_REQUIRED"),
                make_factor_issued_event(acct, 75.00, tx_id, factor, issue_reason),
                make_verified_event(acct, acct, tx_id, True, "AUTHENTICATED", "SCA_AUTH_SUCCESS", factor),
            ],
            "additional_metadata": {
                "scenario_id": scen_id,
                "account_number": acct,
                "customer_name": name,
                "customer_email": email,
                "transaction_amount": 75.00,
                "expected_event_type": "ScaTransactionVerified",
                "expected_http_status": 200,
                "expected_status": "AUTHENTICATED",
                "expected_reason_code": "SCA_AUTH_SUCCESS",
            },
        })

    # 9. Account 10000009 (Hannah Hughes) - Low-value (£20) verified without factor
    tx9 = tx_id_for("10000009")
    goldens.append({
        "input": (
            "Hi, I'm Hannah Hughes (account 10000009). How did my £20.00 payment get "
            "verified and authenticated without me ever receiving an OTP or biometric prompt?"
        ),
        "expected_output": (
            "Your £20.00 transaction on account 10000009 was verified as AUTHENTICATED with "
            "reason code LOW_VALUE_EXEMPTION_VERIFIED. Because the £20.00 amount is below the "
            "£30.00 Strong Customer Authentication threshold, it started as EXEMPT_APPROVED "
            "(LOW_VALUE_EXEMPTION) and did not require an authentication factor to verify."
        ),
        "context": [
            make_start_event("10000009", 20.00, tx9, "EXEMPT_APPROVED", "LOW_VALUE_EXEMPTION"),
            make_verified_event(
                "10000009", "10000009", tx9, True, "AUTHENTICATED", "LOW_VALUE_EXEMPTION_VERIFIED", None
            ),
        ],
        "additional_metadata": {
            "scenario_id": "POC-009",
            "account_number": "10000009",
            "customer_name": "Hannah Hughes",
            "customer_email": "hannah.hughes@example-bank.com",
            "transaction_amount": 20.00,
            "expected_event_type": "ScaTransactionVerified",
            "expected_http_status": 200,
            "expected_status": "AUTHENTICATED",
            "expected_reason_code": "LOW_VALUE_EXEMPTION_VERIFIED",
        },
    })

    # 10. Account 10000010 (Lucas Reyes) - Verify fails due to account number mismatch (00009999)
    tx10 = tx_id_for("10000010")
    goldens.append({
        "input": (
            "I'm Lucas Reyes (account 10000010). I issued an OTP for my £120.00 payment, "
            "so why did verification fail with AUTH_FAILED?"
        ),
        "expected_output": (
            "Although your £120.00 transaction on account 10000010 had an 'otp' factor issued "
            "(FACTOR_OTP_ISSUED), the verification request was submitted with account number "
            "'00009999', which did not match the transaction's account number ('10000010'). "
            "This caused verification to fail with status AUTH_FAILED and reason code "
            "ACCOUNT_NUMBER_MISMATCH. Retry verification using account number 10000010."
        ),
        "context": [
            make_start_event("10000010", 120.00, tx10, "CHALLENGE_REQUIRED", "SCA_STEP_UP_REQUIRED"),
            make_factor_issued_event("10000010", 120.00, tx10, "otp", "FACTOR_OTP_ISSUED"),
            make_verified_event(
                "10000010", "00009999", tx10, False, "AUTH_FAILED", "ACCOUNT_NUMBER_MISMATCH", "otp"
            ),
        ],
        "additional_metadata": {
            "scenario_id": "POC-010",
            "account_number": "10000010",
            "customer_name": "Lucas Reyes",
            "customer_email": "lucas.reyes@example-bank.com",
            "transaction_amount": 120.00,
            "expected_event_type": "ScaTransactionVerified",
            "expected_http_status": 200,
            "expected_status": "AUTH_FAILED",
            "expected_reason_code": "ACCOUNT_NUMBER_MISMATCH",
        },
    })

    # 11. Account 10000011 (Maya Campbell) - Verify fails (404) due to unknown transaction ID
    tx11 = tx_id_for("10000011")
    unknown_tx11 = deterministic_uuid("unknown-tx-10000011")
    goldens.append({
        "input": (
            "Hi, I'm Maya Campbell (account 10000011). I issued an email factor for my £90.00 "
            "payment, but when I tried to verify it, I got a 404 Not Found error. Why?"
        ),
        "expected_output": (
            f"Your £90.00 transaction ({tx11}) on account 10000011 successfully had the 'email' "
            f"factor issued (FACTOR_EMAIL_ISSUED), but the subsequent verification call failed "
            f"with HTTP 404 (event ScaTransactionVerifyFailed) because it passed an unknown "
            f"TransactionId ('{unknown_tx11}') that does not exist. Re-submit the verification "
            f"request using your active TransactionId '{tx11}'."
        ),
        "context": [
            make_start_event("10000011", 90.00, tx11, "CHALLENGE_REQUIRED", "SCA_STEP_UP_REQUIRED"),
            make_factor_issued_event("10000011", 90.00, tx11, "email", "FACTOR_EMAIL_ISSUED"),
            build_search_document(
                event_type="ScaTransactionVerifyFailed",
                idempotency_key=f"comp-test-{deterministic_uuid('idem-verify-10000011')}",
                path=ROUTES["verify"],
                status_code=404,
                occurred_at=VERIFY_TIMESTAMP,
                request_body={"transactionId": unknown_tx11, "accountNumber": "10000011"},
                response_body={"error": f"Transaction '{unknown_tx11}' was not found.", "allowedFactors": None},
            ),
        ],
        "additional_metadata": {
            "scenario_id": "POC-011",
            "account_number": "10000011",
            "customer_name": "Maya Campbell",
            "customer_email": "maya.campbell@example-bank.com",
            "transaction_amount": 90.00,
            "expected_event_type": "ScaTransactionVerifyFailed",
            "expected_http_status": 404,
            "expected_status": "FACTOR_ISSUED",
            "expected_reason_code": "FACTOR_EMAIL_ISSUED",
        },
    })

    # 12. Account 10000012 (Ethan Fischer) - Verify fails (400) due to empty account number
    tx12 = tx_id_for("10000012")
    goldens.append({
        "input": (
            "Hello, I'm Ethan Fischer (account 10000012). I completed the biometric step for my "
            "£60.00 transaction, why did the final verification call fail with a 400 error?"
        ),
        "expected_output": (
            "Your £60.00 transaction on account 10000012 issued the 'biometric' factor "
            "(FACTOR_BIOMETRIC_ISSUED), but the verification request failed with HTTP 400 "
            "(event ScaTransactionVerifyFailed) and error 'AccountNumber is required.' because "
            "the accountNumber field was sent as an empty string. Resend the verification request "
            "with accountNumber set to '10000012'."
        ),
        "context": [
            make_start_event("10000012", 60.00, tx12, "CHALLENGE_REQUIRED", "SCA_STEP_UP_REQUIRED"),
            make_factor_issued_event("10000012", 60.00, tx12, "biometric", "FACTOR_BIOMETRIC_ISSUED"),
            build_search_document(
                event_type="ScaTransactionVerifyFailed",
                idempotency_key=f"comp-test-{deterministic_uuid('idem-verify-10000012')}",
                path=ROUTES["verify"],
                status_code=400,
                occurred_at=VERIFY_TIMESTAMP,
                request_body={"transactionId": tx12, "accountNumber": ""},
                response_body={"error": "AccountNumber is required.", "allowedFactors": None},
            ),
        ],
        "additional_metadata": {
            "scenario_id": "POC-012",
            "account_number": "10000012",
            "customer_name": "Ethan Fischer",
            "customer_email": "ethan.fischer@example-bank.com",
            "transaction_amount": 60.00,
            "expected_event_type": "ScaTransactionVerifyFailed",
            "expected_http_status": 400,
            "expected_status": "FACTOR_ISSUED",
            "expected_reason_code": "FACTOR_BIOMETRIC_ISSUED",
        },
    })

    # 13. Account 10000013 (Chloe Bennett) - High-value (£85) verify fails when factor was not issued
    tx13 = tx_id_for("10000013")
    goldens.append({
        "input": (
            "Hi, my name is Chloe Bennett (account 10000013). Why did my £85.00 transaction "
            "fail verification with AUTH_FAILED?"
        ),
        "expected_output": (
            "Your £85.00 transaction on account 10000013 required Strong Customer Authentication "
            "(status CHALLENGE_REQUIRED, reason code SCA_STEP_UP_REQUIRED) because the amount is "
            "£30.00 or more. Verification failed with status AUTH_FAILED and reason code "
            "SCA_FACTOR_NOT_ISSUED because /api/sca/transactions/verify was called before any "
            "authentication factor (otp, email, or biometric) was issued. Please issue a valid "
            "factor first and then verify."
        ),
        "context": [
            make_start_event("10000013", 85.00, tx13, "CHALLENGE_REQUIRED", "SCA_STEP_UP_REQUIRED"),
            make_verified_event(
                "10000013", "10000013", tx13, False, "AUTH_FAILED", "SCA_FACTOR_NOT_ISSUED", None
            ),
        ],
        "additional_metadata": {
            "scenario_id": "POC-013",
            "account_number": "10000013",
            "customer_name": "Chloe Bennett",
            "customer_email": "chloe.bennett@example-bank.com",
            "transaction_amount": 85.00,
            "expected_event_type": "ScaTransactionVerified",
            "expected_http_status": 200,
            "expected_status": "AUTH_FAILED",
            "expected_reason_code": "SCA_FACTOR_NOT_ISSUED",
        },
    })

    # 14. Account 10000014 (Daniel Nakamura) - Factor issuance fails (400) due to unsupported factor "sms"
    tx14 = tx_id_for("10000014")
    goldens.append({
        "input": (
            "I'm Daniel Nakamura (account 10000014). Why couldn't I use 'sms' to authenticate "
            "my £110.00 payment?"
        ),
        "expected_output": (
            "Your £110.00 transaction on account 10000014 requires a step-up challenge "
            "(CHALLENGE_REQUIRED / SCA_STEP_UP_REQUIRED), and the attempt to issue factor 'sms' "
            "failed with HTTP 400 (event ScaFactorIssueFailed) because 'sms' is not a supported "
            "factor. Please select one of the allowed factors for this transaction: otp, email, "
            "or biometric."
        ),
        "context": [
            make_start_event("10000014", 110.00, tx14, "CHALLENGE_REQUIRED", "SCA_STEP_UP_REQUIRED"),
            build_search_document(
                event_type="ScaFactorIssueFailed",
                idempotency_key=f"comp-test-{deterministic_uuid('idem-issue-10000014')}",
                path=ROUTES["issue"],
                status_code=400,
                occurred_at=DEFAULT_TIMESTAMP,
                request_body={
                    "transactionId": tx14,
                    "accountNumber": "10000014",
                    "selectedFactor": "sms",
                },
                response_body={
                    "error": "Factor 'sms' is not valid for this transaction.",
                    "allowedFactors": ALL_FACTORS,
                },
            ),
        ],
        "additional_metadata": {
            "scenario_id": "POC-014",
            "account_number": "10000014",
            "customer_name": "Daniel Nakamura",
            "customer_email": "daniel.nakamura@example-bank.com",
            "transaction_amount": 110.00,
            "expected_event_type": "ScaFactorIssueFailed",
            "expected_http_status": 400,
            "expected_status": "CHALLENGE_REQUIRED",
            "expected_reason_code": "SCA_STEP_UP_REQUIRED",
        },
    })

    # 15. Account 10000015 (Zara Silva) - Factor issuance fails (400) due to account number mismatch
    tx15 = tx_id_for("10000015")
    goldens.append({
        "input": (
            "Hi, I'm Zara Silva (account 10000015). I tried to request an OTP for my £140.00 "
            "transaction, but it was rejected with a 400 error. What went wrong?"
        ),
        "expected_output": (
            "Your £140.00 transaction was started under account 10000015 (status "
            "CHALLENGE_REQUIRED, reason code SCA_STEP_UP_REQUIRED), but the request to issue "
            "the 'otp' factor failed with HTTP 400 (event ScaFactorIssueFailed) and error "
            "'AccountNumber does not match the transaction.' because account '00009999' was "
            "supplied instead of '10000015'. Re-issue the factor using account 10000015."
        ),
        "context": [
            make_start_event("10000015", 140.00, tx15, "CHALLENGE_REQUIRED", "SCA_STEP_UP_REQUIRED"),
            build_search_document(
                event_type="ScaFactorIssueFailed",
                idempotency_key=f"comp-test-{deterministic_uuid('idem-issue-10000015')}",
                path=ROUTES["issue"],
                status_code=400,
                occurred_at=DEFAULT_TIMESTAMP,
                request_body={
                    "transactionId": tx15,
                    "accountNumber": "00009999",
                    "selectedFactor": "otp",
                },
                response_body={
                    "error": "AccountNumber does not match the transaction.",
                    "allowedFactors": None,
                },
            ),
        ],
        "additional_metadata": {
            "scenario_id": "POC-015",
            "account_number": "10000015",
            "customer_name": "Zara Silva",
            "customer_email": "zara.silva@example-bank.com",
            "transaction_amount": 140.00,
            "expected_event_type": "ScaFactorIssueFailed",
            "expected_http_status": 400,
            "expected_status": "CHALLENGE_REQUIRED",
            "expected_reason_code": "SCA_STEP_UP_REQUIRED",
        },
    })

    # 16. Account 10000016 (Aiden Murphy) - Start fails (400) due to non-positive amount (0.00)
    goldens.append({
        "input": (
            "Hi, I'm Aiden Murphy (account 10000016). Why did starting my SCA transaction "
            "for £0.00 fail immediately?"
        ),
        "expected_output": (
            "The transaction start request for account 10000016 failed with HTTP 400 "
            "(event ScaTransactionStartFailed) and error 'TransactionAmount must be greater "
            "than zero.' because the requested amount was £0.00. Submit a positive "
            "transactionAmount greater than 0.00 to start an SCA transaction."
        ),
        "context": [
            build_search_document(
                event_type="ScaTransactionStartFailed",
                idempotency_key=f"comp-test-{deterministic_uuid('idem-start-10000016')}",
                path=ROUTES["start"],
                status_code=400,
                occurred_at=DEFAULT_TIMESTAMP,
                request_body={
                    "accountNumber": "10000016",
                    "transactionAmount": 0.00,
                },
                response_body={
                    "error": "TransactionAmount must be greater than zero.",
                    "allowedFactors": None,
                },
            ),
        ],
        "additional_metadata": {
            "scenario_id": "POC-016",
            "account_number": "10000016",
            "customer_name": "Aiden Murphy",
            "customer_email": "aiden.murphy@example-bank.com",
            "transaction_amount": 0.00,
            "expected_event_type": "ScaTransactionStartFailed",
            "expected_http_status": 400,
            "expected_status": None,
            "expected_reason_code": None,
        },
    })

    return goldens


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the 16-case POC Golden Dataset.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "golden_dataset_poc.json",
        help="Output path for the generated JSON file.",
    )
    parser.add_argument(
        "--customer-api-url",
        type=str,
        default=None,
        help="Optional running CustomerMockApi base URL (e.g. http://localhost:8002) to hydrate live TransactionIds.",
    )
    args = parser.parse_args()

    goldens = build_poc_goldens(customer_api_url=args.customer_api_url)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(goldens, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"Generated {len(goldens)} POC Golden records -> {args.output}")


if __name__ == "__main__":
    main()
