"""What happens around a run of the agent, the same in every UI.

A UI turns what you type into runs of the agent (golem.agent) and shows the
events. A few decisions sit between the two and have nothing to do with how
anything is shown; they live here so the REPL and the web UI make them alike.
"""

from __future__ import annotations

from golem.agent import Agent, RunResult
from golem.conversation import Conversation
from golem.messages import Message, StopReason

# Sent when you ask for a cut-off reply to be continued. Prefilling the reply
# would be neater, but current Anthropic models don't allow it.
CONTINUE = ("[Your last reply was cut off by the output limit. Carry on from exactly where it stopped, "
            "without repeating anything.]")

TAKEN_BACK = ("Your message has been taken out of the conversation, so it won't be sent again. "
              "Rephrase it, or try another model with /model.")


def continue_question(result: RunResult, agent: Agent) -> str | None:
    """If the run stopped short in a way that can be carried on, the question to ask; else None."""
    if result.stop_reason == "max_turns":
        n = agent.max_turns
        return f"That's {n} model calls, the most for one prompt (max_turns). Carry on for another {n}?"
    if result.stop_reason is StopReason.MAX_TOKENS:
        return f"The reply was cut off at the output limit ({agent.max_tokens:,} tokens). Continue it?"
    return None


def prepare_continue(result: RunResult, conversation: Conversation) -> None:
    """Before carrying on: a cut-off reply needs asking to continue; max_turns just goes on."""
    if result.stop_reason is StopReason.MAX_TOKENS:
        conversation.add_user_text(CONTINUE)


def take_back_refused(conversation: Conversation, before: list[Message], sent: list[Message]) -> bool:
    """If the very first reply to a prompt was declined, take the prompt back out. True if it was.

    Otherwise it stays at the end of the history, and the next thing you type
    is sent along with it, to be declined again. Only when nothing else has
    changed since it was added: taking back the last message is safe, where
    rewriting earlier ones would not be.
    """
    if conversation.messages == sent:
        conversation.rewrite(before)
        return True
    return False
