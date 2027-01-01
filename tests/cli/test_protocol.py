"""The messages between the command and the processes of the agents."""

import os
import threading
from typing import Any

from agenttrial.cli import protocol


def through_a_pipe(*messages: dict[str, Any], cut: int = 0) -> list[dict[str, Any]]:
    """What arrives, with the last `cut` bytes lost."""
    data = b"".join(map(protocol.pack, messages))
    data = data[: len(data) - cut]
    read, write = os.pipe()

    def send() -> None:  # in a thread: more than a pipe holds
        protocol.write(write, data)
        os.close(write)

    sender = threading.Thread(target=send)
    sender.start()
    found = []
    while (message := protocol.receive(read)) is not None:
        found.append(message)
    sender.join()
    os.close(read)
    return found


def test_messages_arrive_as_they_were_sent():
    odd = {
        "text": "a\ud83d b\ud83d\ude00 \U0001f600 \x00\r\n\u2028",  # surrogates are not joined
        "large": "x" * 3_000_000,
        "number": 10**400,
    }
    assert through_a_pipe(odd, {"type": "bye"}) == [odd, {"type": "bye"}]


def test_half_a_message_is_the_end():
    assert through_a_pipe({"type": "one"}, {"type": "two"}, cut=3) == [{"type": "one"}]
    assert through_a_pipe({"type": "one"}, cut=20) == []
