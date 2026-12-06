import socket
import pytest

@pytest.fixture(autouse=True)
def no_external_network(monkeypatch):
    original=socket.getaddrinfo
    def guarded(host,*args,**kwargs):
        if host not in (None,'localhost','127.0.0.1','::1'):
            raise RuntimeError('External network forbidden in offline reconstruction tests')
        return original(host,*args,**kwargs)
    monkeypatch.setattr(socket,'getaddrinfo',guarded)

# Historical integration artifacts are intentionally not redistributed.
def pytest_ignore_collect(collection_path, config):
    return collection_path.name == "test_phase_isolation.py" and not (collection_path.parent.parent / "tools/rebuttal_run.py").exists()

def pytest_collection_modifyitems(config, items):
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    required = {
        "test_official_parser_parity": "references/phase6_sources/persona_inference.py",
        "test_official_locomo_speakers_caption_final_flush": "data/official/locomo/data/locomo10.json",
        "test_official_clock_speaker_caption_conversion": "data/official/locomo/data/locomo10.json",
        "test_upstream_unmodified": "reports/upstream_manifest.json",
    }
    for item in items:
        artifact = required.get(item.name)
        if artifact and not (root / artifact).exists():
            item.add_marker(pytest.mark.skip(reason="Historical external artifact not shipped: " + artifact))
