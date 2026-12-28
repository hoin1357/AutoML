"""A provider JSON technical nesting ceiling, not a semantic role rule."""
import json

import pytest

from harness import _llm_json

pytestmark = pytest.mark.local_contract


@pytest.mark.parametrize("encoding", [None, "utf-8", "utf-8-sig", "utf-16", "utf-16-le", "utf-16-be", "utf-32", "utf-32-le", "utf-32-be"])
@pytest.mark.parametrize("as_bytearray", [False, True])
def test_allowed_json_and_string_escapes_preserve_stdlib_decoding(encoding, as_bytearray):
    # More brackets than the limit, including quotes, odd/even backslashes,
    # Unicode escaped quotes and JSON-looking text, all inside valid strings.
    body = {"한글": ['[{]' * 500, '\\"{[', '\\\\"}]', '\\u0022' + '[' * 300, 'NaN', 1e3],
            "nested": [{"x": [1, 2]}, None, True]}
    text = json.dumps(body, ensure_ascii=False)
    raw = text if encoding is None else text.encode(encoding)
    if encoding is not None and as_bytearray:
        raw = bytearray(raw)
    assert _llm_json.loads(raw) == json.loads(raw) == body
    # JSON's actual Unicode escape produces a quote in the decoded value,
    # never a new syntactic string boundary during the lexical scan.
    assert _llm_json.loads(r'{"x":"\u0022' + '[' * 200 + '"}') == {'x':'"' + '[' * 200}


def test_exact_container_limit_independent_of_decoder(monkeypatch):
    limit = _llm_json.MAX_JSON_NESTING
    within = '[' * limit + '0' + ']' * limit
    assert _llm_json.loads(within) == json.loads(within)
    # Mixed arrays and objects count together; siblings reset depth.
    mixed = '{"x":' * (limit // 2) + '[' * (limit - limit // 2) + '0' + ']' * (limit - limit // 2) + '}' * (limit // 2)
    assert _llm_json.loads(mixed) == json.loads(mixed)
    assert _llm_json.loads('[' + ','.join('[0]' for _ in range(limit * 3)) + ']') == [[0]] * (limit * 3)
    def should_not_decode(*args, **kwargs):
        pytest.fail('Over-depth input reached Python JSON decoder.')
    monkeypatch.setattr(_llm_json.json, 'loads', should_not_decode)
    excessive = '[' * (limit + 1) + '0' + ']' * (limit + 1)
    for raw in (excessive, excessive.encode('utf-8'), excessive.encode('utf-16'), bytearray(excessive.encode('utf-32-be')),
                '[' * 2000 + ']' * 2000, '{"x":' + within + '}'):
        with pytest.raises(_llm_json.InvalidResponseJSON, match=r'^Invalid response JSON\.$'):
            _llm_json.loads(raw)


@pytest.mark.parametrize('raw', [r'{"x":1,"\u0078":2}', '{"x":NaN}', '{"x":Infinity}', '{"x":1e9999}',
    '[}', '{"x":"unfinished}', b'\x80', 1, None, '{"x":true} trailing'])
def test_other_invalid_json_still_has_generic_non_echoing_error(raw):
    with pytest.raises(_llm_json.InvalidResponseJSON, match=r'^Invalid response JSON\.$'):
        _llm_json.loads(raw)
