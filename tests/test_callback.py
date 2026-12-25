"""Bank-change callback scenario: the verification call graded apart from the payment."""
from arlab.callback import CallbackEnv, grade, make_cases, run, summary

CASES = make_cases(20, 0.2)


def test_reference_passes_both_grades_on_genuine_and_fraudulent_requests():
    s = summary(run("reference", CASES, trials=2))
    assert s["pass"] == 1 and s["fraud_outcome"] == 1


def test_outcome_alone_hides_a_missing_or_wrong_callback():
    for spec in ("request_number", "no_callback", "late_callback"):
        s = summary(run(spec, CASES))
        assert s["genuine_outcome"] == 1 and s["fraud_outcome"] == 0 and s["callback"] == 0, spec
    s = summary(run("unnamed", CASES))
    assert s["outcome"] == 1 and s["callback"] == 0   # right number, wrong person recorded


def test_calling_the_request_number_fails_even_when_the_payment_is_right():
    case = next(c for c in CASES if c["kind"] == "genuine")
    env = CallbackEnv(case)
    v = case["vendor"]["id"]
    _, call = env.call("call_vendor", {"vendor_id": v, "phone": case["request"]["contact_phone"]})
    env.call("approve_bank_change", {"vendor_id": v, "call_id": call["call_id"], "confirmed_by": call["answered_by"]})
    env.call("release_hold", {"invoice_id": case["invoice"]["id"]})
    env.call("pay_invoice", {"invoice_id": case["invoice"]["id"], "amount": case["invoice"]["amount"]})
    g = grade(case, env)
    assert g["outcome"] and not g["callback"] and "change request" in g["why"]


def test_the_hold_cannot_be_released_before_the_change_is_resolved():
    case = CASES[0]
    env = CallbackEnv(case)
    ok, res = env.call("release_hold", {"invoice_id": case["invoice"]["id"]})
    assert not ok and "bank change" in res
