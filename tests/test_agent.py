from codeagent.agent import ask, verify_citations
from codeagent.llm import LLMResponse, ScriptedLLM, ToolCall


def test_agent_loop_calls_tools_then_verifies_citations(index):
    llm = ScriptedLLM([
        LLMResponse(None, [ToolCall("c1", "find_symbol", {"name": "hash_password"}),
                           ToolCall("c2", "grep", {"pattern": "sha256"})]),
        LLMResponse("Passwords are hashed with salted SHA-256 in `src/auth.py:10-12`. "
                    "Also see `src/nope.py:1-3` and `src/auth.py:900-901`."),
    ])
    result = ask("How are passwords hashed?", index, llm, max_steps=4)
    assert result.steps == 1 and len([m for m in llm.calls if "check statements" not in m[0]["content"]]) == 2
    assert [t["name"] for t in result.tool_calls] == ["find_symbol", "grep"]
    by_path = {(c["path"], c["start"]): c for c in result.citations}
    assert by_path[("src/auth.py", 10)]["valid"] and by_path[("src/auth.py", 10)]["grounded"]
    assert not by_path[("src/nope.py", 1)]["valid"]
    assert not by_path[("src/auth.py", 900)]["valid"]
    # tool results were sent back to the model, linked to their calls
    tool_msgs = [m for m in llm.calls[1] if m["role"] == "tool"]
    assert {m["tool_call_id"] for m in tool_msgs} == {"c1", "c2"}


def test_budget_forces_a_final_answer_without_tools(index):
    looping = [LLMResponse(None, [ToolCall(f"c{i}", "search_code", {"query": "cache"})]) for i in range(5)]
    llm = ScriptedLLM([*looping[:2], LLMResponse("Done: `crates/core/src/lib.rs:1-3`")])
    result = ask("loop forever", index, llm, max_steps=2)
    assert result.steps == 2
    assert result.answer.startswith("Done")
    assert any(c[-1]["content"].startswith("Tool budget used up") for c in llm.calls)


def test_tool_errors_are_reported_not_raised(index):
    llm = ScriptedLLM([LLMResponse(None, [ToolCall("x", "read_file", {"path": "../../secrets"})]),
                       LLMResponse("I could not read that file.")])
    result = ask("read secrets", index, llm)
    errors = [ev for ev in result.trace if ev["type"] == "tool_result" and not ev["ok"]]
    assert len(errors) == 1


def test_citation_parser_ignores_urls_and_host_ports(index):
    text = "Runs on 127.0.0.1:8000 and http://localhost:3000; logic in src/auth.py:22 (`api/routes.js:4`)."
    cites = verify_citations(text, index, {})
    assert {(c["path"], c["start"]) for c in cites} == {("src/auth.py", 22), ("api/routes.js", 4)}
    assert all(c["valid"] and not c["grounded"] for c in cites)


def test_history_is_passed_to_the_model(index):
    llm = ScriptedLLM([LLMResponse("ok")])
    ask("and the go server?", index, llm, history=[{"role": "user", "content": "what is this repo?"},
                                                    {"role": "assistant", "content": "A sample service."}])
    roles = [m["role"] for m in llm.calls[0]]
    assert roles == ["system", "user", "assistant", "user"]
    assert "sample_repo" in llm.calls[0][0]["content"]  # repo profile is in the system prompt
