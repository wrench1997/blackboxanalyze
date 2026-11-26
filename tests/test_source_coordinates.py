import pytest

from app.browser_source_analysis import javascript_surfaces
from app.cpg_engine.javascript_cpg import JavaScriptCPGBuilder
from app.cpg_engine.source_coordinates import ByteCoordinates


def test_byte_coordinates_preserve_utf8_crlf_and_trailing_newline():
    source = "雪\r\n甲乙\n".encode()
    coordinates = ByteCoordinates(source)
    assert coordinates.point(0) == (0, 0)
    assert coordinates.point(3) == (0, 3)  # CR remains in the byte column.
    assert coordinates.point(4) == (0, 4)  # LF ends the first line.
    assert coordinates.point(5) == (1, 0)
    assert coordinates.point(8) == (1, 3)
    assert coordinates.point(len(source)) == (2, 0)
    assert ByteCoordinates(b"").point(0) == (0, 0)


@pytest.mark.parametrize("offset", [-1, 4, True, "0", None])
def test_byte_coordinates_reject_non_source_offsets(offset):
    with pytest.raises(ValueError, match="invalid_source_byte_offset"):
        ByteCoordinates(b"abc").point(offset)


def test_browser_surfaces_keep_byte_columns_after_multibyte_prefix():
    prefix = 'const 甲="雪"; '
    source = (prefix + 'node.textContent=输入;\r\nnode.innerHTML=输入;').encode()
    assert javascript_surfaces(source)['surfaces'] == [
        {'category': 'dom_text_write', 'line': 1, 'column': len(prefix.encode()) + 1},
        {'category': 'dom_markup_write', 'line': 2, 'column': 1},
    ]


@pytest.mark.parametrize("language, parameter", [("javascript", "输入"), ("typescript", "输入: string")])
def test_javascript_and_typescript_cpg_spans_keep_exact_lines(language, parameter):
    source = f'// 雪\r\nfunction render({parameter}) {{\r\n const 文本="雪";\r\n node.textContent=输入;\r\n return 输入;\r\n}}\r\n'
    raw = source.encode()
    graph = JavaScriptCPGBuilder(source, language=language).build()
    assert not graph.diagnostics
    assert len(graph.nodes) >= 5
    for node in graph.nodes.values():
        assert 0 <= node.start_byte <= node.end_byte <= len(raw)
        assert node.line_num == raw[:node.start_byte].count(b"\n") + 1
        assert node.end_line == raw[:node.end_byte].count(b"\n") + 1
