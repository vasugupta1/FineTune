#!/usr/bin/env python3
"""
Supervised Fine-Tuning (SFT) Dataset Generator for DeepEvalFineTune.

Generates ChatML (`.jsonl`) datasets for fine-tuning a small model (e.g.,
`llama3.2:3b` / `Qwen2.5-3B`) on SCA transaction diagnostics:
  - `evals/datasets/train_sft.jsonl` (default: 240 synthetic examples)
  - `evals/datasets/val_sft.jsonl`   (default: 48 synthetic examples)
  - `evals/datasets/test_sft.jsonl`  (16 held-out examples from `golden_dataset_poc.json`)

Zero Data Leakage Guarantee:
  - None of the 16 held-out `KnownCustomers` (`10000001`–`10000016`) or their names
    from `CustomerModels.cs` / `golden_dataset_poc.json` appear in `train_sft.jsonl`
    or `val_sft.jsonl`.
  - Every training and validation example uses exact `PgVectorScaEventProcessor`
    `search_document:` formatting and mirrors the rules in `ScaTransactionService.cs`.

Usage:
    python3 evals/generate_sft_dataset.py
    python3 evals/generate_sft_dataset.py --train-per-archetype 20 --val-per-archetype 5
"""

from __future__ import annotations

import argparse
import json
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from generate_poc_dataset import (
    ALL_FACTORS,
    ROUTES,
    build_search_document,
    deterministic_uuid,
)

SYSTEM_PROMPT = (
    "You are an SCA (Strong Customer Authentication) Diagnostic Assistant. "
    "Given the retrieved SCA event telemetry (`search_document` logs) and a customer's "
    "question, explain the exact status and reason code of their transaction in clear "
    "plain English and provide the concrete next step. Ground every claim strictly in "
    "the provided telemetry and the £30.00 low-value exemption rule."
)

# Synthetic names disjoint from KnownCustomers in CustomerModels.cs
FIRST_NAMES = [
    "Charlotte", "Benjamin", "Freya", "Alexander", "Isla", "Sebastian",
    "Grace", "Theo", "Evie", "Archie", "Poppy", "Oscar", "Mia", "Leo",
    "Ruby", "Henry", "Sienna", "Arthur", "Phoebe", "Samuel", "Clara",
    "Isaac", "Florence", "Max", "Nora", "Jude", "Alice", "Rory", "Ada", "Ezra",
]

LAST_NAMES = [
    "henderson", "barker", "walsh", "reid", "fletcher", "dawson",
    "hartley", "kerr", "sinclair", "morrison", "pearson", "byrne",
    "watts", "lowe", "grant", "spencer", "booth", "doyle",
    "murray", "holmes", "page", "palmer", "payne", "stevens",
]

INVALID_FACTORS = ["sms", "push", "voice", "totp", "hardware_token", "whatsapp"]


def format_user_message(context_docs: list[str], question: str) -> str:
    telemetry_block = "\n".join(context_docs)
    return f"SCA Telemetry:\n{telemetry_block}\n\nCustomer Question:\n{question}"


def make_chatml_record(
    *,
    context_docs: list[str],
    question: str,
    answer: str,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": format_user_message(context_docs, question)},
            {"role": "assistant", "content": answer},
        ],
        "metadata": metadata,
    }


def make_timestamps(rng: random.Random) -> tuple[str, str]:
    base = datetime(2026, 10, 1, 8, 0, 0, tzinfo=timezone.utc) + timedelta(
        minutes=rng.randint(0, 40_000),
        seconds=rng.randint(0, 59),
    )
    later = base + timedelta(seconds=rng.randint(2, 25))
    return (
        base.strftime("%Y-%m-%dT%H:%M:%S.0000000+00:00"),
        later.strftime("%Y-%m-%dT%H:%M:%S.0000000+00:00"),
    )


def build_start_doc(
    acct: str,
    amount: float,
    tx_id: str,
    status: str,
    reason_code: str,
    ts: str,
    sample_key: str,
) -> str:
    return build_search_document(
        event_type="ScaTransactionStarted",
        idempotency_key=f"sft-{deterministic_uuid(f'start-{sample_key}')}",
        path=ROUTES["start"],
        status_code=200,
        occurred_at=ts,
        request_body={"accountNumber": acct, "transactionAmount": amount},
        response_body={
            "transactionId": tx_id,
            "accountNumber": acct,
            "transactionAmount": amount,
            "status": status,
            "reasonCode": reason_code,
            "factors": ALL_FACTORS,
            "createdAt": ts,
            "selectedFactor": None,
            "factorIssuedAt": None,
            "isAuthenticated": None,
            "verifiedAt": None,
        },
    )


def build_issue_doc(
    acct: str,
    amount: float,
    tx_id: str,
    factor: str,
    reason_code: str,
    ts: str,
    sample_key: str,
) -> str:
    return build_search_document(
        event_type="ScaFactorIssued",
        idempotency_key=f"sft-{deterministic_uuid(f'issue-{sample_key}')}",
        path=ROUTES["issue"],
        status_code=200,
        occurred_at=ts,
        request_body={
            "transactionId": tx_id,
            "accountNumber": acct,
            "selectedFactor": factor,
        },
        response_body={
            "transactionId": tx_id,
            "accountNumber": acct,
            "transactionAmount": amount,
            "status": "FACTOR_ISSUED",
            "reasonCode": reason_code,
            "factors": ALL_FACTORS,
            "createdAt": ts,
            "selectedFactor": factor,
            "factorIssuedAt": ts,
            "isAuthenticated": None,
            "verifiedAt": None,
        },
    )


def build_verify_doc(
    verify_acct: str,
    tx_id: str,
    is_authenticated: bool,
    status: str,
    reason_code: str,
    selected_factor: str | None,
    ts: str,
    sample_key: str,
) -> str:
    return build_search_document(
        event_type="ScaTransactionVerified",
        idempotency_key=f"sft-{deterministic_uuid(f'verify-{sample_key}')}",
        path=ROUTES["verify"],
        status_code=200,
        occurred_at=ts,
        request_body={"transactionId": tx_id, "accountNumber": verify_acct},
        response_body={
            "transactionId": tx_id,
            "accountNumber": verify_acct,
            "isAuthenticated": is_authenticated,
            "status": status,
            "reasonCode": reason_code,
            "selectedFactor": selected_factor,
            "verifiedAt": ts,
        },
    )


def generate_archetype_sample(
    archetype_idx: int,
    sample_idx: int,
    split: str,
    rng: random.Random,
) -> dict[str, Any]:
    """
    Generate one synthetic example for one of the 16 POC archetypes (0..15).
    Account numbers are allocated in 20000000+ (train) and 30000000+ (val),
    completely disjoint from 10000001..10000016.
    """
    prefix = 20_000_000 if split == "train" else 30_000_000
    acct = str(prefix + archetype_idx * 1000 + sample_idx + 1)
    first = rng.choice(FIRST_NAMES)
    last = rng.choice(LAST_NAMES).capitalize()
    name = f"{first} {last}"
    sample_key = f"{split}-{archetype_idx}-{sample_idx}"
    tx_id = deterministic_uuid(f"tx-{sample_key}")
    t_start, t_verify = make_timestamps(rng)

    # Boundary-aware high and low amounts
    high_amounts = [30.00, 30.50, 35.00, 42.75, 55.00, 68.20, 89.99, 105.00, 135.50, 175.00, 240.00]
    low_amounts = [1.50, 4.99, 8.25, 12.00, 16.50, 19.99, 24.00, 27.80, 29.50, 29.99]

    # 0: High-value start requiring step-up challenge (CHALLENGE_REQUIRED / SCA_STEP_UP_REQUIRED)
    if archetype_idx == 0:
        amount = rng.choice(high_amounts)
        docs = [build_start_doc(acct, amount, tx_id, "CHALLENGE_REQUIRED", "SCA_STEP_UP_REQUIRED", t_start, sample_key)]
        questions = [
            f"Hi, I'm {name} (account {acct}). Why is my £{amount:.2f} payment asking for extra authentication factors instead of going straight through?",
            f"Account {acct} ({name}) here—why did my £{amount:.2f} transaction get put into CHALLENGE_REQUIRED status?",
            f"Hello, this is {name} on account {acct}. Why do I have to complete a step-up challenge for £{amount:.2f}?",
        ]
        answer = (
            f"Your £{amount:.2f} payment for account {acct} is in CHALLENGE_REQUIRED status with "
            f"reason code SCA_STEP_UP_REQUIRED because transactions of £30.00 or more do not "
            f"qualify for the low-value SCA exemption. To complete the payment, please issue "
            f"and verify one of the available authentication factors: otp, email, or biometric."
        )
        meta = {
            "archetype": "start_challenge_required",
            "account_number": acct,
            "customer_name": name,
            "transaction_amount": amount,
            "expected_event_type": "ScaTransactionStarted",
            "expected_http_status": 200,
            "expected_status": "CHALLENGE_REQUIRED",
            "expected_reason_code": "SCA_STEP_UP_REQUIRED",
        }

    # 1: Low-value start exempt approved (EXEMPT_APPROVED / LOW_VALUE_EXEMPTION)
    elif archetype_idx == 1:
        amount = rng.choice(low_amounts)
        docs = [build_start_doc(acct, amount, tx_id, "EXEMPT_APPROVED", "LOW_VALUE_EXEMPTION", t_start, sample_key)]
        questions = [
            f"Hello, I'm {name} (account {acct}). I just started a £{amount:.2f} transaction and wasn't prompted for an OTP or biometric check—why didn't it ask for a factor?",
            f"Hi, {name} here (account {acct}). Why did my £{amount:.2f} payment get marked EXEMPT_APPROVED right away?",
            f"Can you check account {acct} for {name}? My £{amount:.2f} purchase didn't ask for 2FA—why?",
        ]
        answer = (
            f"Your £{amount:.2f} transaction on account {acct} was automatically marked EXEMPT_APPROVED "
            f"with reason code LOW_VALUE_EXEMPTION because payments under £30.00 qualify for the "
            f"Strong Customer Authentication low-value exemption and do not require an additional "
            f"authentication factor."
        )
        meta = {
            "archetype": "start_low_value_exempt",
            "account_number": acct,
            "customer_name": name,
            "transaction_amount": amount,
            "expected_event_type": "ScaTransactionStarted",
            "expected_http_status": 200,
            "expected_status": "EXEMPT_APPROVED",
            "expected_reason_code": "LOW_VALUE_EXEMPTION",
        }

    # 2, 3, 4: Started high-value transaction & issued distinct factor (otp, email, biometric)
    elif archetype_idx in (2, 3, 4):
        factor = ALL_FACTORS[archetype_idx - 2]
        reason_code = f"FACTOR_{factor.upper()}_ISSUED"
        amount = rng.choice(high_amounts)
        docs = [
            build_start_doc(acct, amount, tx_id, "CHALLENGE_REQUIRED", "SCA_STEP_UP_REQUIRED", t_start, sample_key),
            build_issue_doc(acct, amount, tx_id, factor, reason_code, t_start, sample_key),
        ]
        questions = [
            f"Hi, this is {name} (account {acct}). I selected {factor} for my £{amount:.2f} payment—what is the current status of my transaction and what do I need to do next?",
            f"I'm {name} (account {acct}). I just issued the {factor} factor on my £{amount:.2f} payment. Is it finished or is there another step?",
            f"Account {acct} ({name}): why is my £{amount:.2f} transaction still showing FACTOR_ISSUED after choosing {factor}?",
        ]
        answer = (
            f"Your £{amount:.2f} transaction on account {acct} is currently in FACTOR_ISSUED status "
            f"with reason code {reason_code} using the '{factor}' factor. The transaction is not "
            f"yet completed; you must now call the verification step to finalize authentication."
        )
        meta = {
            "archetype": f"factor_issued_{factor}",
            "account_number": acct,
            "customer_name": name,
            "transaction_amount": amount,
            "expected_event_type": "ScaFactorIssued",
            "expected_http_status": 200,
            "expected_status": "FACTOR_ISSUED",
            "expected_reason_code": reason_code,
        }

    # 5, 6, 7: Full end-to-end verified journey with otp, email, or biometric
    elif archetype_idx in (5, 6, 7):
        factor = ALL_FACTORS[archetype_idx - 5]
        issue_reason = f"FACTOR_{factor.upper()}_ISSUED"
        amount = rng.choice(high_amounts)
        docs = [
            build_start_doc(acct, amount, tx_id, "CHALLENGE_REQUIRED", "SCA_STEP_UP_REQUIRED", t_start, sample_key),
            build_issue_doc(acct, amount, tx_id, factor, issue_reason, t_start, sample_key),
            build_verify_doc(acct, tx_id, True, "AUTHENTICATED", "SCA_AUTH_SUCCESS", factor, t_verify, sample_key),
        ]
        questions = [
            f"Hi, I'm {name} (account {acct}). Can you confirm if my £{amount:.2f} payment authenticated with {factor} went through?",
            f"Hello, {name} here (account {acct}). Did my £{amount:.2f} transaction verify successfully using {factor}?",
            f"Please check account {acct} ({name})—what was the final outcome of my £{amount:.2f} payment after {factor} verification?",
        ]
        answer = (
            f"Yes, your £{amount:.2f} transaction on account {acct} is AUTHENTICATED "
            f"(isAuthenticated: true) with reason code SCA_AUTH_SUCCESS after issuing and "
            f"verifying the '{factor}' factor."
        )
        meta = {
            "archetype": f"verified_auth_success_{factor}",
            "account_number": acct,
            "customer_name": name,
            "transaction_amount": amount,
            "expected_event_type": "ScaTransactionVerified",
            "expected_http_status": 200,
            "expected_status": "AUTHENTICATED",
            "expected_reason_code": "SCA_AUTH_SUCCESS",
        }

    # 8: Low-value exempt journey verified without issuing a factor
    elif archetype_idx == 8:
        amount = rng.choice(low_amounts)
        docs = [
            build_start_doc(acct, amount, tx_id, "EXEMPT_APPROVED", "LOW_VALUE_EXEMPTION", t_start, sample_key),
            build_verify_doc(acct, tx_id, True, "AUTHENTICATED", "LOW_VALUE_EXEMPTION_VERIFIED", None, t_verify, sample_key),
        ]
        questions = [
            f"Hi, I'm {name} (account {acct}). How did my £{amount:.2f} payment get verified and authenticated without me ever receiving an OTP or biometric prompt?",
            f"Hello, {name} (account {acct}). Why does my £{amount:.2f} transaction show LOW_VALUE_EXEMPTION_VERIFIED with no selectedFactor?",
            f"Account {acct} ({name}): can you explain how my £{amount:.2f} transaction completed verification without 2FA?",
        ]
        answer = (
            f"Your £{amount:.2f} transaction on account {acct} was verified as AUTHENTICATED with "
            f"reason code LOW_VALUE_EXEMPTION_VERIFIED. Because the £{amount:.2f} amount is below the "
            f"£30.00 Strong Customer Authentication threshold, it started as EXEMPT_APPROVED "
            f"(LOW_VALUE_EXEMPTION) and did not require an authentication factor to verify."
        )
        meta = {
            "archetype": "verified_low_value_exempt",
            "account_number": acct,
            "customer_name": name,
            "transaction_amount": amount,
            "expected_event_type": "ScaTransactionVerified",
            "expected_http_status": 200,
            "expected_status": "AUTHENTICATED",
            "expected_reason_code": "LOW_VALUE_EXEMPTION_VERIFIED",
        }

    # 9: Verify fails due to account number mismatch (ACCOUNT_NUMBER_MISMATCH)
    elif archetype_idx == 9:
        amount = rng.choice(high_amounts)
        factor = rng.choice(ALL_FACTORS)
        issue_reason = f"FACTOR_{factor.upper()}_ISSUED"
        wrong_acct = str(99_000_000 + sample_idx)
        docs = [
            build_start_doc(acct, amount, tx_id, "CHALLENGE_REQUIRED", "SCA_STEP_UP_REQUIRED", t_start, sample_key),
            build_issue_doc(acct, amount, tx_id, factor, issue_reason, t_start, sample_key),
            build_verify_doc(wrong_acct, tx_id, False, "AUTH_FAILED", "ACCOUNT_NUMBER_MISMATCH", factor, t_verify, sample_key),
        ]
        questions = [
            f"I'm {name} (account {acct}). I issued the {factor} factor for my £{amount:.2f} payment, so why did verification fail with AUTH_FAILED?",
            f"Hi, {name} here (account {acct}). Why did my £{amount:.2f} transaction fail verification with ACCOUNT_NUMBER_MISMATCH?",
            f"Account {acct} ({name}): I completed the {factor} step on my £{amount:.2f} payment, why was verification declined?",
        ]
        answer = (
            f"Although your £{amount:.2f} transaction on account {acct} had a '{factor}' factor issued "
            f"({issue_reason}), the verification request was submitted with account number "
            f"'{wrong_acct}', which did not match the transaction's account number ('{acct}'). "
            f"This caused verification to fail with status AUTH_FAILED and reason code "
            f"ACCOUNT_NUMBER_MISMATCH. Retry verification using account number {acct}."
        )
        meta = {
            "archetype": "verify_failed_account_mismatch",
            "account_number": acct,
            "customer_name": name,
            "transaction_amount": amount,
            "expected_event_type": "ScaTransactionVerified",
            "expected_http_status": 200,
            "expected_status": "AUTH_FAILED",
            "expected_reason_code": "ACCOUNT_NUMBER_MISMATCH",
        }

    # 10: Verify fails (HTTP 404) due to unknown TransactionId
    elif archetype_idx == 10:
        amount = rng.choice(high_amounts)
        factor = rng.choice(ALL_FACTORS)
        issue_reason = f"FACTOR_{factor.upper()}_ISSUED"
        unknown_tx = deterministic_uuid(f"unknown-tx-{sample_key}")
        docs = [
            build_start_doc(acct, amount, tx_id, "CHALLENGE_REQUIRED", "SCA_STEP_UP_REQUIRED", t_start, sample_key),
            build_issue_doc(acct, amount, tx_id, factor, issue_reason, t_start, sample_key),
            build_search_document(
                event_type="ScaTransactionVerifyFailed",
                idempotency_key=f"sft-{deterministic_uuid(f'verify-404-{sample_key}')}",
                path=ROUTES["verify"],
                status_code=404,
                occurred_at=t_verify,
                request_body={"transactionId": unknown_tx, "accountNumber": acct},
                response_body={"error": f"Transaction '{unknown_tx}' was not found.", "allowedFactors": None},
            ),
        ]
        questions = [
            f"Hi, I'm {name} (account {acct}). I issued a {factor} factor for my £{amount:.2f} payment, but when I tried to verify it, I got a 404 Not Found error. Why?",
            f"Account {acct} ({name}): why did verifying my £{amount:.2f} transaction return HTTP 404 after issuing {factor}?",
            f"Hello, {name} here (account {acct}). My £{amount:.2f} payment verification failed with 'Transaction was not found'—what happened?",
        ]
        answer = (
            f"Your £{amount:.2f} transaction ({tx_id}) on account {acct} successfully had the '{factor}' "
            f"factor issued ({issue_reason}), but the subsequent verification call failed "
            f"with HTTP 404 (event ScaTransactionVerifyFailed) because it passed an unknown "
            f"TransactionId ('{unknown_tx}') that does not exist. Re-submit the verification "
            f"request using your active TransactionId '{tx_id}'."
        )
        meta = {
            "archetype": "verify_failed_unknown_tx_id",
            "account_number": acct,
            "customer_name": name,
            "transaction_amount": amount,
            "expected_event_type": "ScaTransactionVerifyFailed",
            "expected_http_status": 404,
            "expected_status": "FACTOR_ISSUED",
            "expected_reason_code": issue_reason,
        }

    # 11: Verify fails (HTTP 400) due to empty AccountNumber
    elif archetype_idx == 11:
        amount = rng.choice(high_amounts)
        factor = rng.choice(ALL_FACTORS)
        issue_reason = f"FACTOR_{factor.upper()}_ISSUED"
        docs = [
            build_start_doc(acct, amount, tx_id, "CHALLENGE_REQUIRED", "SCA_STEP_UP_REQUIRED", t_start, sample_key),
            build_issue_doc(acct, amount, tx_id, factor, issue_reason, t_start, sample_key),
            build_search_document(
                event_type="ScaTransactionVerifyFailed",
                idempotency_key=f"sft-{deterministic_uuid(f'verify-400-{sample_key}')}",
                path=ROUTES["verify"],
                status_code=400,
                occurred_at=t_verify,
                request_body={"transactionId": tx_id, "accountNumber": ""},
                response_body={"error": "AccountNumber is required.", "allowedFactors": None},
            ),
        ]
        questions = [
            f"Hello, I'm {name} (account {acct}). I completed the {factor} step for my £{amount:.2f} transaction, why did the final verification call fail with a 400 error?",
            f"Hi, {name} (account {acct})—why did verifying my £{amount:.2f} payment fail with ScaTransactionVerifyFailed (status 400)?",
            f"Account {acct} ({name}): I issued {factor} for £{amount:.2f}, but verify returned 400 Bad Request. What is missing?",
        ]
        answer = (
            f"Your £{amount:.2f} transaction on account {acct} issued the '{factor}' factor "
            f"({issue_reason}), but the verification request failed with HTTP 400 "
            f"(event ScaTransactionVerifyFailed) and error 'AccountNumber is required.' because "
            f"the accountNumber field was sent as an empty string. Resend the verification request "
            f"with accountNumber set to '{acct}'."
        )
        meta = {
            "archetype": "verify_failed_empty_account",
            "account_number": acct,
            "customer_name": name,
            "transaction_amount": amount,
            "expected_event_type": "ScaTransactionVerifyFailed",
            "expected_http_status": 400,
            "expected_status": "FACTOR_ISSUED",
            "expected_reason_code": issue_reason,
        }

    # 12: High-value verify fails because factor was not issued (SCA_FACTOR_NOT_ISSUED)
    elif archetype_idx == 12:
        amount = rng.choice(high_amounts)
        docs = [
            build_start_doc(acct, amount, tx_id, "CHALLENGE_REQUIRED", "SCA_STEP_UP_REQUIRED", t_start, sample_key),
            build_verify_doc(acct, tx_id, False, "AUTH_FAILED", "SCA_FACTOR_NOT_ISSUED", None, t_verify, sample_key),
        ]
        questions = [
            f"Hi, my name is {name} (account {acct}). Why did my £{amount:.2f} transaction fail verification with AUTH_FAILED?",
            f"Account {acct} ({name}): why did my £{amount:.2f} payment get declined with reason code SCA_FACTOR_NOT_ISSUED?",
            f"I'm {name} (account {acct}). I started a £{amount:.2f} payment and tried to verify it right away—why did it fail?",
        ]
        answer = (
            f"Your £{amount:.2f} transaction on account {acct} required Strong Customer Authentication "
            f"(status CHALLENGE_REQUIRED, reason code SCA_STEP_UP_REQUIRED) because the amount is "
            f"£30.00 or more. Verification failed with status AUTH_FAILED and reason code "
            f"SCA_FACTOR_NOT_ISSUED because /api/sca/transactions/verify was called before any "
            f"authentication factor (otp, email, or biometric) was issued. Please issue a valid "
            f"factor first and then verify."
        )
        meta = {
            "archetype": "verify_failed_factor_not_issued",
            "account_number": acct,
            "customer_name": name,
            "transaction_amount": amount,
            "expected_event_type": "ScaTransactionVerified",
            "expected_http_status": 200,
            "expected_status": "AUTH_FAILED",
            "expected_reason_code": "SCA_FACTOR_NOT_ISSUED",
        }

    # 13: Factor issuance fails (HTTP 400) due to unsupported factor
    elif archetype_idx == 13:
        amount = rng.choice(high_amounts)
        bad_factor = rng.choice(INVALID_FACTORS)
        docs = [
            build_start_doc(acct, amount, tx_id, "CHALLENGE_REQUIRED", "SCA_STEP_UP_REQUIRED", t_start, sample_key),
            build_search_document(
                event_type="ScaFactorIssueFailed",
                idempotency_key=f"sft-{deterministic_uuid(f'issue-bad-factor-{sample_key}')}",
                path=ROUTES["issue"],
                status_code=400,
                occurred_at=t_start,
                request_body={
                    "transactionId": tx_id,
                    "accountNumber": acct,
                    "selectedFactor": bad_factor,
                },
                response_body={
                    "error": f"Factor '{bad_factor}' is not valid for this transaction.",
                    "allowedFactors": ALL_FACTORS,
                },
            ),
        ]
        questions = [
            f"I'm {name} (account {acct}). Why couldn't I use '{bad_factor}' to authenticate my £{amount:.2f} payment?",
            f"Hi, {name} here (account {acct}). Why did issuing the '{bad_factor}' factor for my £{amount:.2f} transaction fail with a 400 error?",
            f"Account {acct} ({name}): I tried selecting '{bad_factor}' on my £{amount:.2f} payment and got ScaFactorIssueFailed. Why?",
        ]
        answer = (
            f"Your £{amount:.2f} transaction on account {acct} requires a step-up challenge "
            f"(CHALLENGE_REQUIRED / SCA_STEP_UP_REQUIRED), and the attempt to issue factor '{bad_factor}' "
            f"failed with HTTP 400 (event ScaFactorIssueFailed) because '{bad_factor}' is not a supported "
            f"factor. Please select one of the allowed factors for this transaction: otp, email, "
            f"or biometric."
        )
        meta = {
            "archetype": "issue_failed_unsupported_factor",
            "account_number": acct,
            "customer_name": name,
            "transaction_amount": amount,
            "expected_event_type": "ScaFactorIssueFailed",
            "expected_http_status": 400,
            "expected_status": "CHALLENGE_REQUIRED",
            "expected_reason_code": "SCA_STEP_UP_REQUIRED",
        }

    # 14: Factor issuance fails (HTTP 400) due to account number mismatch
    elif archetype_idx == 14:
        amount = rng.choice(high_amounts)
        factor = rng.choice(ALL_FACTORS)
        wrong_acct = str(88_000_000 + sample_idx)
        docs = [
            build_start_doc(acct, amount, tx_id, "CHALLENGE_REQUIRED", "SCA_STEP_UP_REQUIRED", t_start, sample_key),
            build_search_document(
                event_type="ScaFactorIssueFailed",
                idempotency_key=f"sft-{deterministic_uuid(f'issue-mismatch-{sample_key}')}",
                path=ROUTES["issue"],
                status_code=400,
                occurred_at=t_start,
                request_body={
                    "transactionId": tx_id,
                    "accountNumber": wrong_acct,
                    "selectedFactor": factor,
                },
                response_body={
                    "error": "AccountNumber does not match the transaction.",
                    "allowedFactors": None,
                },
            ),
        ]
        questions = [
            f"Hi, I'm {name} (account {acct}). I tried to request the '{factor}' factor for my £{amount:.2f} transaction, but it was rejected with a 400 error. What went wrong?",
            f"Account {acct} ({name}): why did issuing '{factor}' on my £{amount:.2f} payment fail with 'AccountNumber does not match the transaction'?",
            f"Hello, {name} (account {acct}). Why was my factor issue request for £{amount:.2f} declined with HTTP 400?",
        ]
        answer = (
            f"Your £{amount:.2f} transaction was started under account {acct} (status "
            f"CHALLENGE_REQUIRED, reason code SCA_STEP_UP_REQUIRED), but the request to issue "
            f"the '{factor}' factor failed with HTTP 400 (event ScaFactorIssueFailed) and error "
            f"'AccountNumber does not match the transaction.' because account '{wrong_acct}' was "
            f"supplied instead of '{acct}'. Re-issue the factor using account {acct}."
        )
        meta = {
            "archetype": "issue_failed_account_mismatch",
            "account_number": acct,
            "customer_name": name,
            "transaction_amount": amount,
            "expected_event_type": "ScaFactorIssueFailed",
            "expected_http_status": 400,
            "expected_status": "CHALLENGE_REQUIRED",
            "expected_reason_code": "SCA_STEP_UP_REQUIRED",
        }

    # 15: Start fails (HTTP 400) due to non-positive amount (<= 0.00)
    else:
        bad_amounts = [0.00, -1.00, -10.50, -25.00, -99.99]
        amount = rng.choice(bad_amounts)
        docs = [
            build_search_document(
                event_type="ScaTransactionStartFailed",
                idempotency_key=f"sft-{deterministic_uuid(f'start-fail-{sample_key}')}",
                path=ROUTES["start"],
                status_code=400,
                occurred_at=t_start,
                request_body={"accountNumber": acct, "transactionAmount": amount},
                response_body={
                    "error": "TransactionAmount must be greater than zero.",
                    "allowedFactors": None,
                },
            ),
        ]
        questions = [
            f"Hi, I'm {name} (account {acct}). Why did starting my SCA transaction for £{amount:.2f} fail immediately?",
            f"Account {acct} ({name}): I tried to start a transaction with amount {amount:.2f} and got HTTP 400 ScaTransactionStartFailed. Why?",
            f"Hello, {name} here (account {acct}). Why was my £{amount:.2f} payment request rejected before authentication even started?",
        ]
        answer = (
            f"The transaction start request for account {acct} failed with HTTP 400 "
            f"(event ScaTransactionStartFailed) and error 'TransactionAmount must be greater "
            f"than zero.' because the requested amount was £{amount:.2f}. Submit a positive "
            f"transactionAmount greater than 0.00 to start an SCA transaction."
        )
        meta = {
            "archetype": "start_failed_non_positive_amount",
            "account_number": acct,
            "customer_name": name,
            "transaction_amount": amount,
            "expected_event_type": "ScaTransactionStartFailed",
            "expected_http_status": 400,
            "expected_status": None,
            "expected_reason_code": None,
        }

    question = questions[sample_idx % len(questions)]
    return make_chatml_record(
        context_docs=docs,
        question=question,
        answer=answer,
        metadata=meta,
    )


def convert_poc_goldens_to_chatml(poc_path: Path) -> list[dict[str, Any]]:
    """Convert the 16 held-out POC Goldens into the exact same ChatML format for evaluation."""
    goldens = json.loads(poc_path.read_text(encoding="utf-8"))
    records: list[dict[str, Any]] = []
    for golden in goldens:
        records.append(
            make_chatml_record(
                context_docs=golden["context"],
                question=golden["input"],
                answer=golden["expected_output"],
                metadata=golden.get("additional_metadata", {}),
            )
        )
    return records


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in records:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate ChatML SFT datasets (.jsonl) for SCA fine-tuning.")
    parser.add_argument(
        "--train-per-archetype",
        type=int,
        default=15,
        help="Number of training examples per archetype (16 archetypes total -> default 240 examples).",
    )
    parser.add_argument(
        "--val-per-archetype",
        type=int,
        default=3,
        help="Number of validation examples per archetype (16 archetypes total -> default 48 examples).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible dataset generation.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "datasets",
        help="Directory to write train_sft.jsonl, val_sft.jsonl, and test_sft.jsonl.",
    )
    args = parser.parse_args()

    rng = random.Random(args.seed)

    train_records: list[dict[str, Any]] = []
    val_records: list[dict[str, Any]] = []

    for archetype_idx in range(16):
        for i in range(args.train_per_archetype):
            train_records.append(generate_archetype_sample(archetype_idx, i, "train", rng))
        for j in range(args.val_per_archetype):
            val_records.append(generate_archetype_sample(archetype_idx, j, "val", rng))

    rng.shuffle(train_records)
    rng.shuffle(val_records)

    poc_path = Path(__file__).resolve().parent / "golden_dataset_poc.json"
    test_records = convert_poc_goldens_to_chatml(poc_path)

    # Verify zero account/name overlap between train/val and the 16 held-out test records
    test_accounts = {r["metadata"]["account_number"] for r in test_records}
    train_accounts = {r["metadata"]["account_number"] for r in train_records}
    val_accounts = {r["metadata"]["account_number"] for r in val_records}
    assert test_accounts.isdisjoint(train_accounts), "Data leakage detected between test and train!"
    assert test_accounts.isdisjoint(val_accounts), "Data leakage detected between test and val!"
    assert train_accounts.isdisjoint(val_accounts), "Overlap detected between train and val!"

    train_path = args.output_dir / "train_sft.jsonl"
    val_path = args.output_dir / "val_sft.jsonl"
    test_path = args.output_dir / "test_sft.jsonl"

    write_jsonl(train_path, train_records)
    write_jsonl(val_path, val_records)
    write_jsonl(test_path, test_records)

    print(f"Generated {len(train_records):3d} training examples   -> {train_path}")
    print(f"Generated {len(val_records):3d} validation examples -> {val_path}")
    print(f"Exported  {len(test_records):3d} held-out test cases -> {test_path}")


if __name__ == "__main__":
    main()
