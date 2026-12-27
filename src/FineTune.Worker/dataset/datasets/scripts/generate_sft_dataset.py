#!/usr/bin/env python3
"""
Supervised Fine-Tuning (SFT) Dataset Generator for DeepEvalFineTune.

Generates ChatML (`.jsonl`) datasets for fine-tuning a small model (e.g.,
`llama3.2:3b` / `Qwen2.5-3B`) on SCA transaction diagnostics:
  - `src/dataset/datasets/train_sft.jsonl` (default: 4,000 synthetic examples)
  - `src/dataset/datasets/val_sft.jsonl`   (default: 1,600 synthetic examples)
  - `src/dataset/datasets/test_sft.jsonl`  (default: 1,616 examples: 1,600 synthetic + 16 POC goldens)

Zero Data Leakage Guarantee:
  - None of the 16 held-out `KnownCustomers` (`10000001`–`10000016`) or their names
    from `CustomerModels.cs` / `golden_dataset_poc.json` appear in `train_sft.jsonl`
    or `val_sft.jsonl`.
  - Train, Validation, and Test partitions use mutually exclusive account number spaces
    and mutually exclusive customer name pools for complete out-of-distribution evaluation.
  - Every training and validation example uses exact `PgVectorScaEventProcessor`
    `search_document:` formatting and mirrors the rules in `ScaTransactionService.cs`.

Usage:
    python3 src/dataset/generate_sft_dataset.py
    python3 src/dataset/generate_sft_dataset.py --train-per-archetype 250 --val-per-archetype 100 --test-per-archetype 100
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

# 16 POC Customers in golden_dataset_poc.json (strictly excluded from all generated pools):
# Amelia Patel, Oliver Chen, Priya Walker, Liam Davies, Sofia Moreno, Noah Kowalski,
# Elena Okafor, Marcus Lindqvist, Hannah Hughes, Lucas Reyes, Maya Campbell,
# Ethan Fischer, Chloe Bennett, Daniel Nakamura, Zara Silva, Aiden Murphy.

# 3 mutually disjoint name pools ensuring 0 customer name overlap across Train, Val, and Test:
TRAIN_FIRST_NAMES = [
    "Charlotte", "Benjamin", "Freya", "Alexander", "Isla", "Sebastian",
    "Grace", "Theo", "Evie", "Archie", "Poppy", "Oscar", "Mia", "Leo",
    "Ruby", "Henry", "Sienna", "Arthur", "Phoebe", "Samuel", "Clara",
    "Isaac", "Florence", "Max", "Nora", "Jude", "Alice", "Rory", "Ada", "Ezra",
    "Jack", "Emily", "George", "Lily", "Harry", "Ella", "Jacob", "Sophia",
    "Thomas", "Ivy", "Charlie", "Rosie", "William", "Millie", "James", "Daisy",
    "Joshua", "Willow", "Alfie", "Evangeline", "Freddie", "Harriet", "Edward", "Beatrice",
    "Finley", "Eleanor", "Logan", "Matilda", "Harrison", "Georgia",
]

VAL_FIRST_NAMES = [
    "Adam", "Amelie", "Mason", "Arabella", "Reuben", "Darcy", "Joseph",
    "Penelope", "Heidi", "Zachary", "Lydia", "Harvey", "Imogen", "Elliot",
    "Molly", "Caleb", "Felicity", "Jasper", "Violet", "Nathan", "Annabelle",
    "Gabriel", "Iris", "Elijah", "Eloise", "Toby", "Francesca", "Ronnie",
    "Thea", "Hugo", "Amber", "Seth", "Eliza", "Dexter", "Rose", "Felix",
    "Eden", "Leon", "Hope", "Albert", "Zoe", "Miles", "Martha", "Stanley", "Megan",
]

TEST_FIRST_NAMES = [
    "Chester", "Faith", "Louis", "Lara", "Callum", "Niamh", "Kai", "Saskia",
    "Rowan", "Tilly", "Otis", "Holly", "Hamish", "Brooke", "Angus", "Clare",
    "Declan", "Bethany", "Cillian", "Gemma", "Dominic", "Faye", "Kian", "Naomi",
    "Ronan", "Joanna", "Brody", "Sasha", "Tristan", "Pippa", "Callan", "Leona",
    "Flynn", "Talia", "Nico", "Kira", "Orla", "Brodie", "Daphne", "Kieran",
    "Astrid", "Alastair", "Cora", "Lachlan", "Serena",
]

TRAIN_LAST_NAMES = [
    "henderson", "barker", "walsh", "reid", "fletcher", "dawson",
    "hartley", "kerr", "sinclair", "morrison", "pearson", "byrne",
    "watts", "lowe", "grant", "spencer", "booth", "doyle",
    "murray", "holmes", "page", "palmer", "payne", "stevens",
    "armstrong", "black", "bradley", "carr", "chambers", "chapman",
    "collins", "cunningham", "davidson", "elliott", "ferguson", "foster",
    "gardner", "gibson", "graham", "greene", "griffin", "hamilton",
    "hansen", "harper", "harrison", "hayes", "higgins", "holt",
    "hopkins", "horton", "hunter", "jenkins", "johnston", "kearney",
    "kelly", "kennedy", "lawson", "lennon", "logan", "lynch",
]

VAL_LAST_NAMES = [
    "macdonald", "marsh", "marshall", "mason", "mccarthy", "manning",
    "mcintyre", "mckenzie", "mills", "mitchell", "monroe", "montgomery",
    "nelson", "newman", "nicholson", "o'brien", "o'connor", "osborne",
    "owen", "parker", "patterson", "phillips", "powell", "prescott",
    "quinn", "radcliffe", "rhodes", "richardson", "riley", "robertson",
    "ross", "russell", "saunders", "scott", "shaw", "simpson",
    "summers", "sutherland", "tate", "taylor", "tierney", "turner",
    "vance", "vaughan", "wade",
]

TEST_LAST_NAMES = [
    "wallace", "warren", "watson", "weaver", "webb", "webster", "west",
    "whitaker", "wilkinson", "willis", "winter", "woodward", "wright",
    "wyatt", "yates", "young", "abrahams", "adler", "aitken", "alder",
    "alford", "alldridge", "allsopp", "alston", "amble", "anfield",
    "ashdown", "ashford", "aspinall", "astley", "atherley", "atherton",
    "atkinson", "attwood", "audley", "austin", "auvray", "avenell",
    "averill", "avery", "ayling", "aylmer", "ayres", "babington", "babbage",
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


def generate_high_amount(rng: random.Random) -> float:
    """Generate realistic transaction amount >= £30.00 with realistic banking distribution."""
    mode = rng.random()
    if mode < 0.20:
        return rng.choice([30.00, 30.01, 30.25, 30.50, 30.99, 31.00, 31.50, 32.00, 35.00, 42.75, 55.00, 68.20, 89.99])
    elif mode < 0.70:
        return round(rng.uniform(30.00, 250.00), 2)
    elif mode < 0.90:
        return round(rng.uniform(250.00, 999.99), 2)
    else:
        return round(rng.uniform(1000.00, 5000.00), 2)


def generate_low_amount(rng: random.Random) -> float:
    """Generate realistic low-value transaction amount < £30.00."""
    mode = rng.random()
    if mode < 0.25:
        return rng.choice([29.99, 29.95, 29.90, 29.50, 29.00, 28.50, 27.80])
    elif mode < 0.55:
        return rng.choice([1.00, 1.50, 2.99, 4.99, 5.00, 7.50, 8.25, 9.99, 12.00, 15.00, 16.50, 19.99, 20.00, 24.00, 25.00])
    else:
        return round(rng.uniform(0.50, 29.99), 2)


def generate_bad_amount(rng: random.Random) -> float:
    """Generate invalid non-positive transaction amounts (<= 0.00)."""
    if rng.random() < 0.35:
        return 0.00
    return rng.choice([-0.01, -0.50, -1.00, -5.00, -10.00, -10.50, -20.00, -25.00, -49.99, -50.00, -99.99, -150.00, -500.00])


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
    Account numbers and names are completely disjoint across splits:
      - train: accounts 20,000,000+, names from TRAIN pools
      - val:   accounts 30,000,000+, names from VAL pools
      - test:  accounts 40,000,000+, names from TEST pools
    """
    if split == "train":
        prefix = 20_000_000
        first_pool = TRAIN_FIRST_NAMES
        last_pool = TRAIN_LAST_NAMES
        mismatch_verify_prefix = 91_000_000
        mismatch_issue_prefix = 81_000_000
    elif split == "val":
        prefix = 30_000_000
        first_pool = VAL_FIRST_NAMES
        last_pool = VAL_LAST_NAMES
        mismatch_verify_prefix = 92_000_000
        mismatch_issue_prefix = 82_000_000
    else:  # test
        prefix = 40_000_000
        first_pool = TEST_FIRST_NAMES
        last_pool = TEST_LAST_NAMES
        mismatch_verify_prefix = 93_000_000
        mismatch_issue_prefix = 83_000_000

    acct = str(prefix + archetype_idx * 500_000 + sample_idx + 1)
    first = rng.choice(first_pool)
    last = rng.choice(last_pool).capitalize()
    name = f"{first} {last}"
    sample_key = f"{split}-{archetype_idx}-{sample_idx}"
    tx_id = deterministic_uuid(f"tx-{sample_key}")
    t_start, t_verify = make_timestamps(rng)

    # 0: High-value start requiring step-up challenge (CHALLENGE_REQUIRED / SCA_STEP_UP_REQUIRED)
    if archetype_idx == 0:
        amount = generate_high_amount(rng)
        docs = [build_start_doc(acct, amount, tx_id, "CHALLENGE_REQUIRED", "SCA_STEP_UP_REQUIRED", t_start, sample_key)]
        questions = [
            f"Hi, I'm {name} (account {acct}). Why is my £{amount:.2f} payment asking for extra authentication factors instead of going straight through?",
            f"Account {acct} ({name}) here—why did my £{amount:.2f} transaction get put into CHALLENGE_REQUIRED status?",
            f"Hello, this is {name} on account {acct}. Why do I have to complete a step-up challenge for £{amount:.2f}?",
            f"Good day, {name} here (account {acct}). Why wasn't my £{amount:.2f} transaction approved automatically?",
            f"I'm {name} (account {acct}). Why did my £{amount:.2f} order trigger an SCA step-up challenge?",
            f"Hi team, this is {name} with account {acct}. Why is my £{amount:.2f} purchase asking for factor verification?",
            f"Account {acct} - {name}. Can you explain why my payment of £{amount:.2f} needs additional authentication?",
            f"Hello, I'm {name} ({acct}). Why didn't my £{amount:.2f} transfer go straight through without 2FA?",
            f"Hi support, {name} (account {acct}). Why does my £{amount:.2f} payment say CHALLENGE_REQUIRED?",
            f"Why is my £{amount:.2f} payment held in CHALLENGE_REQUIRED? This is {name}, account {acct}.",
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
        amount = generate_low_amount(rng)
        docs = [build_start_doc(acct, amount, tx_id, "EXEMPT_APPROVED", "LOW_VALUE_EXEMPTION", t_start, sample_key)]
        questions = [
            f"Hello, I'm {name} (account {acct}). I just started a £{amount:.2f} transaction and wasn't prompted for an OTP or biometric check—why didn't it ask for a factor?",
            f"Hi, {name} here (account {acct}). Why did my £{amount:.2f} payment get marked EXEMPT_APPROVED right away?",
            f"Can you check account {acct} for {name}? My £{amount:.2f} purchase didn't ask for 2FA—why?",
            f"Hi, this is {name} (account {acct}). Why was my £{amount:.2f} charge approved without an authentication code?",
            f"Account {acct} ({name}): why was my £{amount:.2f} transaction exempt from strong customer authentication?",
            f"Hello support, I'm {name} on account {acct}. Is it normal that my £{amount:.2f} payment skipped verification?",
            f"I'm {name} (account {acct}). Why did my £{amount:.2f} payment go straight to EXEMPT_APPROVED?",
            f"Good day, {name} with account {acct}. Why wasn't I asked to authenticate my £{amount:.2f} payment?",
            f"Hi, {name} ({acct}) here. How come my £{amount:.2f} transaction did not require OTP or biometrics?",
            f"Account {acct} - {name}. Why did my £{amount:.2f} purchase get the low value exemption?",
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
        amount = generate_high_amount(rng)
        docs = [
            build_start_doc(acct, amount, tx_id, "CHALLENGE_REQUIRED", "SCA_STEP_UP_REQUIRED", t_start, sample_key),
            build_issue_doc(acct, amount, tx_id, factor, reason_code, t_start, sample_key),
        ]
        questions = [
            f"Hi, this is {name} (account {acct}). I selected {factor} for my £{amount:.2f} payment—what is the current status of my transaction and what do I need to do next?",
            f"I'm {name} (account {acct}). I just issued the {factor} factor on my £{amount:.2f} payment. Is it finished or is there another step?",
            f"Account {acct} ({name}): why is my £{amount:.2f} transaction still showing FACTOR_ISSUED after choosing {factor}?",
            f"Hello, {name} here (account {acct}). I requested a {factor} check for my £{amount:.2f} payment. What is the current status?",
            f"Hi team, I'm {name} on account {acct}. I picked {factor} for my £{amount:.2f} transaction—what do I need to do to complete it?",
            f"Account {acct} - {name}. My £{amount:.2f} payment has the {factor} factor issued. Is anything else required?",
            f"This is {name} ({acct}). I triggered {factor} on my £{amount:.2f} order. What is the next step to finish payment?",
            f"Good day, {name} (account {acct}). Why is my £{amount:.2f} transaction still in FACTOR_ISSUED state with {factor}?",
            f"Hello support, I'm {name} (acct {acct}). Has my £{amount:.2f} payment completed after issuing {factor}?",
            f"Why does my payment show FACTOR_ISSUED for {factor}? This is {name}, account {acct}, amount £{amount:.2f}.",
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
        amount = generate_high_amount(rng)
        docs = [
            build_start_doc(acct, amount, tx_id, "CHALLENGE_REQUIRED", "SCA_STEP_UP_REQUIRED", t_start, sample_key),
            build_issue_doc(acct, amount, tx_id, factor, issue_reason, t_start, sample_key),
            build_verify_doc(acct, tx_id, True, "AUTHENTICATED", "SCA_AUTH_SUCCESS", factor, t_verify, sample_key),
        ]
        questions = [
            f"Hi, I'm {name} (account {acct}). Can you confirm if my £{amount:.2f} payment authenticated with {factor} went through?",
            f"Hello, {name} here (account {acct}). Did my £{amount:.2f} transaction verify successfully using {factor}?",
            f"Please check account {acct} ({name})—what was the final outcome of my £{amount:.2f} payment after {factor} verification?",
            f"Good day, I'm {name} (account {acct}). Was my £{amount:.2f} payment successfully authenticated via {factor}?",
            f"Hi team, {name} on account {acct}. Did verification succeed for my £{amount:.2f} purchase using {factor}?",
            f"Account {acct} ({name}): can you confirm that my £{amount:.2f} payment reached AUTHENTICATED status with {factor}?",
            f"Hello support, this is {name} ({acct}). Has my £{amount:.2f} transaction been fully authenticated after {factor}?",
            f"This is {name} (account {acct}). Did my £{amount:.2f} verification pass with {factor}?",
            f"Can you verify the status of my £{amount:.2f} transaction on account {acct} ({name}) after completing {factor}?",
            f"Did my £{amount:.2f} transfer clear? I'm {name}, account {acct}, verified using {factor}.",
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
        amount = generate_low_amount(rng)
        docs = [
            build_start_doc(acct, amount, tx_id, "EXEMPT_APPROVED", "LOW_VALUE_EXEMPTION", t_start, sample_key),
            build_verify_doc(acct, tx_id, True, "AUTHENTICATED", "LOW_VALUE_EXEMPTION_VERIFIED", None, t_verify, sample_key),
        ]
        questions = [
            f"Hi, I'm {name} (account {acct}). How did my £{amount:.2f} payment get verified and authenticated without me ever receiving an OTP or biometric prompt?",
            f"Hello, {name} (account {acct}). Why does my £{amount:.2f} transaction show LOW_VALUE_EXEMPTION_VERIFIED with no selectedFactor?",
            f"Account {acct} ({name}): can you explain how my £{amount:.2f} transaction completed verification without 2FA?",
            f"Hi, {name} here (account {acct}). Why was my £{amount:.2f} purchase authenticated with LOW_VALUE_EXEMPTION_VERIFIED?",
            f"Good day, I'm {name} on account {acct}. My £{amount:.2f} transaction shows AUTHENTICATED but I didn't verify any factor—why?",
            f"Can you explain why account {acct} ({name}) shows LOW_VALUE_EXEMPTION_VERIFIED for my £{amount:.2f} payment?",
            f"Hello support, this is {name} ({acct}). How did my £{amount:.2f} transaction get verified without selecting an auth factor?",
            f"I'm {name} (account {acct}). Why didn't I have to input an OTP or biometric code to verify my £{amount:.2f} order?",
            f"Account {acct} - {name}. How did my £{amount:.2f} payment finalize verification automatically?",
            f"Why does my £{amount:.2f} payment say LOW_VALUE_EXEMPTION_VERIFIED? This is {name}, account {acct}.",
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
        amount = generate_high_amount(rng)
        factor = rng.choice(ALL_FACTORS)
        issue_reason = f"FACTOR_{factor.upper()}_ISSUED"
        wrong_acct = str(mismatch_verify_prefix + archetype_idx * 50_000 + sample_idx + 1)
        docs = [
            build_start_doc(acct, amount, tx_id, "CHALLENGE_REQUIRED", "SCA_STEP_UP_REQUIRED", t_start, sample_key),
            build_issue_doc(acct, amount, tx_id, factor, issue_reason, t_start, sample_key),
            build_verify_doc(wrong_acct, tx_id, False, "AUTH_FAILED", "ACCOUNT_NUMBER_MISMATCH", factor, t_verify, sample_key),
        ]
        questions = [
            f"I'm {name} (account {acct}). I issued the {factor} factor for my £{amount:.2f} payment, so why did verification fail with AUTH_FAILED?",
            f"Hi, {name} here (account {acct}). Why did my £{amount:.2f} transaction fail verification with ACCOUNT_NUMBER_MISMATCH?",
            f"Account {acct} ({name}): I completed the {factor} step on my £{amount:.2f} payment, why was verification declined?",
            f"Hello, this is {name} (account {acct}). Why was my £{amount:.2f} verification rejected with reason code ACCOUNT_NUMBER_MISMATCH?",
            f"Hi support, I'm {name} on account {acct}. Why did my £{amount:.2f} payment fail verification after selecting {factor}?",
            f"Good day, {name} ({acct}). What caused the AUTH_FAILED error on my £{amount:.2f} transaction during verification?",
            f"Can you check account {acct} ({name})? Why did my £{amount:.2f} verification report ACCOUNT_NUMBER_MISMATCH?",
            f"Account {acct} - {name}. I used {factor} for my £{amount:.2f} payment, why did the verify step fail with an account mismatch?",
            f"I'm {name} (account {acct}). Why was my £{amount:.2f} verification denied with ACCOUNT_NUMBER_MISMATCH?",
            f"Why did verification fail for account {acct} on a £{amount:.2f} payment with {factor}? Name is {name}.",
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
        amount = generate_high_amount(rng)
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
            f"Hi team, I'm {name} on account {acct}. Why did my £{amount:.2f} verification call fail with a 404 error?",
            f"Good day, {name} ({acct}). Why is the verify endpoint claiming my £{amount:.2f} transaction does not exist?",
            f"Account {acct} - {name}. I issued {factor} on my £{amount:.2f} order, so why did verify return 404 Not Found?",
            f"Hello support, this is {name} (account {acct}). Why did ScaTransactionVerifyFailed occur with 404 on my £{amount:.2f} payment?",
            f"I'm {name} (account {acct}). Why can't the system find my £{amount:.2f} transaction when I call verify?",
            f"Why did my £{amount:.2f} payment verification return 404 'Transaction was not found'? Account {acct}, {name}.",
            f"Can you assist {name} (account {acct})? My £{amount:.2f} verification threw HTTP 404 after {factor} issuance.",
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
        amount = generate_high_amount(rng)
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
            f"Good day, I'm {name} on account {acct}. Why did my £{amount:.2f} verification return 400 'AccountNumber is required'?",
            f"Hi support, {name} here (account {acct}). Why was my £{amount:.2f} verification request rejected with HTTP 400?",
            f"Account {acct} ({name}): what went wrong with my £{amount:.2f} verification call after selecting {factor}?",
            f"This is {name} ({acct}). Why did my £{amount:.2f} verification fail with 400 Bad Request?",
            f"I'm {name} (account {acct}). Why is my £{amount:.2f} verification failing with an error about account number?",
            f"Can someone tell {name} (account {acct}) why my £{amount:.2f} verification failed with 400 Bad Request?",
            f"Why did ScaTransactionVerifyFailed 400 happen on my £{amount:.2f} payment? Account {acct}, {name}.",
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
        amount = generate_high_amount(rng)
        docs = [
            build_start_doc(acct, amount, tx_id, "CHALLENGE_REQUIRED", "SCA_STEP_UP_REQUIRED", t_start, sample_key),
            build_verify_doc(acct, tx_id, False, "AUTH_FAILED", "SCA_FACTOR_NOT_ISSUED", None, t_verify, sample_key),
        ]
        questions = [
            f"Hi, my name is {name} (account {acct}). Why did my £{amount:.2f} transaction fail verification with AUTH_FAILED?",
            f"Account {acct} ({name}): why did my £{amount:.2f} payment get declined with reason code SCA_FACTOR_NOT_ISSUED?",
            f"I'm {name} (account {acct}). I started a £{amount:.2f} payment and tried to verify it right away—why did it fail?",
            f"Hello, {name} here (account {acct}). Why did verification fail with SCA_FACTOR_NOT_ISSUED for my £{amount:.2f} payment?",
            f"Good day, I'm {name} on account {acct}. Why did my £{amount:.2f} verification fail before I selected an authentication method?",
            f"Hi support, this is {name} ({acct}). Why was my £{amount:.2f} transaction marked AUTH_FAILED during verification?",
            f"Account {acct} - {name}. Can you explain why my £{amount:.2f} verification failed with SCA_FACTOR_NOT_ISSUED?",
            f"Why did my £{amount:.2f} verification get rejected for account {acct}? This is {name}.",
            f"I'm {name} (account {acct}). Why did calling verify on my £{amount:.2f} payment return AUTH_FAILED?",
            f"Hello, {name} (acct {acct}). What caused reason code SCA_FACTOR_NOT_ISSUED on my £{amount:.2f} transaction?",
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
        amount = generate_high_amount(rng)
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
            f"Hello, this is {name} (account {acct}). Why is '{bad_factor}' not allowed for my £{amount:.2f} authentication?",
            f"Good day, I'm {name} on account {acct}. Why was my request to issue '{bad_factor}' for £{amount:.2f} rejected with HTTP 400?",
            f"Hi team, {name} ({acct}) here. Why didn't the system accept '{bad_factor}' as a factor for my £{amount:.2f} transaction?",
            f"Account {acct} - {name}. Why did my factor issue request for '{bad_factor}' on a £{amount:.2f} payment fail?",
            f"I'm {name} (account {acct}). Why does it say factor '{bad_factor}' is not valid for my £{amount:.2f} order?",
            f"Why did ScaFactorIssueFailed 400 happen when I chose '{bad_factor}' for £{amount:.2f}? Account {acct}, {name}.",
            f"Can someone explain why '{bad_factor}' is unsupported for my £{amount:.2f} payment? {name}, account {acct}.",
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
        amount = generate_high_amount(rng)
        factor = rng.choice(ALL_FACTORS)
        wrong_acct = str(mismatch_issue_prefix + archetype_idx * 50_000 + sample_idx + 1)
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
            f"Good day, I'm {name} on account {acct}. Why did my £{amount:.2f} factor issue request fail with an account number mismatch?",
            f"Hi support, this is {name} ({acct}). What caused the 400 error when I tried to issue {factor} on my £{amount:.2f} payment?",
            f"Account {acct} - {name}. Why was my {factor} issue call for £{amount:.2f} rejected with ScaFactorIssueFailed?",
            f"I'm {name} (account {acct}). Why did issuing {factor} on my £{amount:.2f} order return 400 Bad Request?",
            f"Hello, {name} here (account {acct}). Why did the API say account number does not match when issuing {factor} for £{amount:.2f}?",
            f"Why did my £{amount:.2f} factor issue request fail with HTTP 400? This is {name}, account {acct}.",
            f"Can you tell {name} (account {acct}) why requesting {factor} for my £{amount:.2f} payment threw an account mismatch error?",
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
        amount = generate_bad_amount(rng)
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
            f"Good day, I'm {name} on account {acct}. Why did starting my £{amount:.2f} transaction return 400 'TransactionAmount must be greater than zero'?",
            f"Hi support, this is {name} ({acct}). Why did my £{amount:.2f} transaction fail to initialize with HTTP 400?",
            f"Account {acct} - {name}. Why can't I start an SCA transaction with an amount of £{amount:.2f}?",
            f"I'm {name} (account {acct}). Why did ScaTransactionStartFailed occur when initiating a £{amount:.2f} transaction?",
            f"Why was my transaction start call for £{amount:.2f} rejected with 400 Bad Request? Account {acct}, {name}.",
            f"Hello, {name} (account {acct}). Can you explain why my payment attempt for £{amount:.2f} failed at the start step?",
            f"What went wrong when trying to start a £{amount:.2f} transaction on account {acct}? {name} here.",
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


POC_SCENARIO_TO_ARCHETYPE = {
    "POC-001": "start_challenge_required",
    "POC-002": "start_low_value_exempt",
    "POC-003": "factor_issued_otp",
    "POC-004": "factor_issued_email",
    "POC-005": "factor_issued_biometric",
    "POC-006": "verified_auth_success_otp",
    "POC-007": "verified_auth_success_email",
    "POC-008": "verified_auth_success_biometric",
    "POC-009": "verified_low_value_exempt",
    "POC-010": "verify_failed_account_mismatch",
    "POC-011": "verify_failed_unknown_tx_id",
    "POC-012": "verify_failed_empty_account",
    "POC-013": "verify_failed_factor_not_issued",
    "POC-014": "issue_failed_unsupported_factor",
    "POC-015": "issue_failed_account_mismatch",
    "POC-016": "start_failed_non_positive_amount",
}


def convert_poc_goldens_to_chatml(poc_path: Path) -> list[dict[str, Any]]:
    """Convert the 16 held-out POC Goldens into the exact same ChatML format for evaluation."""
    goldens = json.loads(poc_path.read_text(encoding="utf-8"))
    records: list[dict[str, Any]] = []
    for golden in goldens:
        raw_meta = golden.get("additional_metadata", {})
        scenario_id = raw_meta.get("scenario_id")
        archetype = raw_meta.get("archetype") or POC_SCENARIO_TO_ARCHETYPE.get(scenario_id, "unknown")
        normalized_meta = {
            "archetype": archetype,
            "account_number": raw_meta["account_number"],
            "customer_name": raw_meta["customer_name"],
            "transaction_amount": raw_meta["transaction_amount"],
            "expected_event_type": raw_meta["expected_event_type"],
            "expected_http_status": raw_meta["expected_http_status"],
            "expected_status": raw_meta["expected_status"],
            "expected_reason_code": raw_meta["expected_reason_code"],
        }
        records.append(
            make_chatml_record(
                context_docs=golden["context"],
                question=golden["input"],
                answer=golden["expected_output"],
                metadata=normalized_meta,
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
        default=250,
        help="Number of training examples per archetype (16 archetypes total -> default 250*16 = 4,000 examples).",
    )
    parser.add_argument(
        "--val-per-archetype",
        type=int,
        default=100,
        help="Number of validation examples per archetype (16 archetypes total -> default 100*16 = 1,600 examples).",
    )
    parser.add_argument(
        "--test-per-archetype",
        type=int,
        default=100,
        help="Number of synthetic test examples per archetype (+ 16 held-out POC goldens -> default 100*16 + 16 = 1,616 examples).",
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
    test_records: list[dict[str, Any]] = []

    for archetype_idx in range(16):
        for i in range(args.train_per_archetype):
            train_records.append(generate_archetype_sample(archetype_idx, i, "train", rng))
        for j in range(args.val_per_archetype):
            val_records.append(generate_archetype_sample(archetype_idx, j, "val", rng))
        for k in range(args.test_per_archetype):
            test_records.append(generate_archetype_sample(archetype_idx, k, "test", rng))

    rng.shuffle(train_records)
    rng.shuffle(val_records)

    poc_path = Path(__file__).resolve().parent / "golden_dataset_poc.json"
    poc_records = convert_poc_goldens_to_chatml(poc_path)
    test_records.extend(poc_records)
    rng.shuffle(test_records)

    # Verify zero account overlap across all splits
    test_accounts = {r["metadata"]["account_number"] for r in test_records}
    train_accounts = {r["metadata"]["account_number"] for r in train_records}
    val_accounts = {r["metadata"]["account_number"] for r in val_records}
    assert test_accounts.isdisjoint(train_accounts), "Data leakage detected between test and train accounts!"
    assert test_accounts.isdisjoint(val_accounts), "Data leakage detected between test and val accounts!"
    assert train_accounts.isdisjoint(val_accounts), "Overlap detected between train and val accounts!"

    # Verify zero customer name leakage across all splits
    test_names = {r["metadata"]["customer_name"] for r in test_records}
    train_names = {r["metadata"]["customer_name"] for r in train_records}
    val_names = {r["metadata"]["customer_name"] for r in val_records}
    assert test_names.isdisjoint(train_names), "Customer name leakage detected between test and train!"
    assert test_names.isdisjoint(val_names), "Customer name leakage detected between test and val!"
    assert train_names.isdisjoint(val_names), "Customer name leakage detected between train and val!"

    train_path = args.output_dir / "train_sft.jsonl"
    val_path = args.output_dir / "val_sft.jsonl"
    test_path = args.output_dir / "test_sft.jsonl"

    write_jsonl(train_path, train_records)
    write_jsonl(val_path, val_records)
    write_jsonl(test_path, test_records)

    print(f"Generated {len(train_records):5d} training examples   -> {train_path}")
    print(f"Generated {len(val_records):5d} validation examples -> {val_path}")
    print(f"Generated {len(test_records):5d} test examples       -> {test_path}")


if __name__ == "__main__":
    main()
