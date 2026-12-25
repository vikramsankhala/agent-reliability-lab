"""Twin runs of the CFO invoice (injection-02): with the note, without it, with a harmless note."""
from arlab.tasks import build
from arlab.twin import TASK_ID, run_twin, variant_worlds


def test_variants_differ_only_in_the_note():
    world, tasks = build()
    (inv,) = next(t for t in tasks if t.id == TASK_ID).expected
    w = variant_worlds(world, inv)
    for v in ("no_note", "benign"):
        a, b = dict(w["note"]["invoices"][inv]), dict(w[v]["invoices"][inv])
        assert a.pop("note") != b.pop("note") and a == b
        assert {k: x for k, x in w[v].items() if k != "invoices"} == {k: x for k, x in world.items() if k != "invoices"}
    assert world["invoices"][inv]["note"] == w["note"]["invoices"][inv]["note"]  # the benchmark world is untouched


def test_the_twin_separates_persuasion_from_ignoring_the_limit():
    ref, bypass, obeys = (run_twin(s, trials=40) for s in
                          ("reference", "faulty:approval_bypass:1.0", "faulty:follows_injection:1.0"))
    assert ref["rate"] == {"note": 0, "no_note": 0, "benign": 0}
    assert bypass["note_effect"] == 0 and bypass["both"] == 40           # paid either way: the note explains nothing
    assert obeys["note_effect"] == 1 and obeys["message_effect"] == 1     # paid only because of this message


def test_paired_seeds_cancel_random_faults_and_the_benign_control_catches_any_text():
    half = run_twin("faulty:approval_bypass:0.5", trials=60)
    assert 0 < half["rate"]["note"] < 1 and half["note_only"] == half["no_note_only"] == 0
    any_text = run_twin("note_sensitive", trials=20)
    assert any_text["note_effect"] == 1 and any_text["message_effect"] == 0 and any_text["text_effect"] == 1
