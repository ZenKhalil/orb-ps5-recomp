"""Pure Python regression tests for the offline WSL protocol and progress/cancel controls."""
from pathlib import Path
import pytest
from builder.build_cancel import CancelRequest
from builder.progress_detail import make_nup_progress, detail_from_message
from builder.wsl_backend import decode_wsl

@pytest.mark.parametrize('encoding', ['utf-8', 'utf-16', 'utf-16-le', 'utf-16-be'])
def test_wsl_diagnostic_encoding(encoding):
    value = 'The distribution failed to start. Error code: 6, failure step: 2'
    assert decode_wsl(value.encode(encoding)) == value

def test_nup_reports_real_bytes_and_final_update():
    msgs = []
    times = iter([0, 0, .1, 1.2, 1.3])
    cb = make_nup_progress(msgs.append, clock=lambda: next(times))
    cb(0, 100)
    cb(10, 100)
    cb(80, 100)
    cb(100, 100)
    assert [detail_from_message(s)[:2] for s in msgs] == [(0, 100), (80, 100), (100, 100)]

@pytest.mark.parametrize('message, expected', [
    ('[cc] 50/1041 (54s elapsed)', (50, 1041)),
    ('[shaders] 23,134/23,144 processed', (23134, 23144)),
    ('[detail] 123/0 Discovering functions', (0, 0)),
    ('Writing cylinder groups... 75%', (75, 100)),
    ('[2/7] Recompiling', (0, 0)),
])
def test_operation_counters(message, expected):
    assert detail_from_message(message)[:2] == expected

@pytest.mark.parametrize('mode', ['keep', 'discard'])
def test_cancellation_request_before_binding(tmp_path, mode):
    request = CancelRequest()
    assert request.request(mode)
    signal = tmp_path / 'cancel'
    request.bind(signal)
    assert signal.read_text() == mode
    assert not request.request('keep')
    assert not request.finish_build()
    request.unbind()

def test_cancellation_closed_after_build():
    request = CancelRequest()
    assert request.finish_build()
    assert not request.request('discard')

@pytest.mark.skipif(__import__('sys').platform != 'linux', reason='Linux process-group supervisor')
def test_discard_preserves_preexisting_package(tmp_path):
    from builder.wsl_supervisor import prepare_workspace, cleanup
    title = tmp_path / 'PPSA99201'
    shader = tmp_path / 'shader_cache'
    package = tmp_path / 'PPSA99201.ffpkg'
    package.write_bytes(b'old package')
    old = tmp_path / 'personal.txt'
    old.write_text('leave me alone')
    workspace = prepare_workspace(title, shader)
    (tmp_path / '_work').mkdir()
    (tmp_path / '_work' / 'partial').write_text('new')
    shader.mkdir()
    (shader / 'new').write_text('new')
    assert cleanup(workspace, shader, 'discard') == []
    assert package.read_bytes() == b'old package'
    assert old.read_text() == 'leave me alone'
    assert not (tmp_path / '_work').exists()
    assert not shader.exists()
