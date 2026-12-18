from app.job_records import strip_nul


def test_strip_nul_removes_nul_in_nested_parameters():
    params = {
        'input': ['ok', 'bad\x00text'],
        'messages': [{'role': 'user', 'content': 'a\x00b'}],
        'n\x00ame': 1,
        'flag': True,
    }
    assert strip_nul(params) == {
        'input': ['ok', 'badtext'],
        'messages': [{'role': 'user', 'content': 'ab'}],
        'name': 1,
        'flag': True,
    }


def test_strip_nul_leaves_clean_values_untouched():
    params = {'prompt': '正常文字', 'n': 3, 'x': None}
    assert strip_nul(params) == params
