from grpo.prompts import FEWSHOT_QUESTIONS, build_prompt, load_template


def test_template_shape():
    t = load_template()
    assert t.count("{question}") == 1
    assert t.endswith("Assistant: <think>")
    assert len(t.encode()) == 1375          # byte size of the reference file


def test_fewshot_questions_match_template():
    t = load_template()
    for q in FEWSHOT_QUESTIONS:
        assert f"User: {q}\n" in t


def test_build_prompt_inserts_question_once_and_keeps_braces():
    q = "What is {x} + 2?  "
    p = build_prompt(q)
    assert p.endswith("User: What is {x} + 2?\nAssistant: <think>")
    assert "{question}" not in p


def test_build_prompt_does_not_mutate_template():
    before = load_template()
    build_prompt("a")
    assert load_template() == before
