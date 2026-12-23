"""Validate playback speed before starting either gateway command."""

import sys

import pytest

from redaction_gateway import client, leaktest, replay


@pytest.mark.parametrize("command, args", [(replay, ["gateway-replay", "PLN-01"]), (leaktest, ["gateway-leaktest"])])
@pytest.mark.parametrize("speed", ["0", "-2", "nan", "inf", "bad"])
def test_invalid_speed(monkeypatch, capsys, command, args, speed):
    monkeypatch.setattr(sys, "argv", [*args, "--speed", speed])
    monkeypatch.setattr(command, "run", lambda _: pytest.fail("invalid speed reached runtime"))
    with pytest.raises(SystemExit) as exc:
        command.main()
    assert exc.value.code == 2
    assert "--speed" in capsys.readouterr().err


def test_fractional_speed():
    assert client.positive_float("0.5") == 0.5
