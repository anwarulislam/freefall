import asyncio
from pathlib import Path

import pytest

from freefall.cli import _vendor_has_key
from freefall.config import Config
from freefall.providers import Frame, Message, ProviderError, get_provider


def collect(spec="codex:default"):
    async def run():
        p = get_provider(spec)
        return [s async for s in p.stream([Message("user", "describe")], images=[Frame(b"test", 1, 1, 0)])]
    return asyncio.run(run())


def test_codex_uses_chatgpt_and_only_returns_final_answer(tmp_path, monkeypatch):
    cli = tmp_path / "codex"
    cli.write_text("""#!/bin/sh
set -eu
if [ "$1" = login ]; then echo 'Logged in using ChatGPT' >&2; exit 0; fi
test -z "${OPENAI_API_KEY:-}"
test "$1" = exec
echo "click 5 6"
while [ "$#" -gt 0 ]; do
    case "$1" in
        --image) test "$(cat "$2")" = test; echo "$2" > "$HOME/image" ;;
        --output-last-message) reply="$2" ;;
        --model=*) echo "$1" > "$HOME/model" ;;
    esac
    shift
done
grep -q describe
echo 'done "ok"' > "$reply"
""")
    cli.chmod(0o700)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PATH", f"{tmp_path}:/usr/bin:/bin")
    monkeypatch.setenv("OPENAI_API_KEY", "secret")
    assert _vendor_has_key(Config(), "codex:default")
    assert collect() == ['done "ok"\n']
    assert not (tmp_path / "model").exists()
    assert not Path((tmp_path / "image").read_text().strip()).exists()
    assert collect("codex:chosen") == ['done "ok"\n']
    assert (tmp_path / "model").read_text().strip() == "--model=chosen"


def test_codex_rejects_api_login_before_sending_prompt(tmp_path, monkeypatch):
    cli = tmp_path / "codex"
    cli.write_text('#!/bin/sh\nif [ "$1" = login ]; then echo "Logged in using an API key"; else touch "$HOME/called"; fi\n')
    cli.chmod(0o700)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PATH", f"{tmp_path}:/usr/bin:/bin")
    with pytest.raises(ProviderError, match="codex login"):
        collect()
    assert not (tmp_path / "called").exists()
