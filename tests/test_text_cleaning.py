from text_utils import MAX_CHARS, clean_text


def test_lowercases_and_collapses_whitespace():
    assert clean_text("  NullPointer   Exception\n\tON Save ") == "nullpointer exception on save"


def test_removes_jira_code_blocks():
    text = "Crash on start {code}val x = foo(){code} please fix"
    assert clean_text(text) == "crash on start please fix"


def test_removes_noformat_blocks():
    assert "trace" not in clean_text("Error {noformat}trace line{noformat} here")


def test_removes_stack_trace_lines():
    text = "Job fails\n  at org.apache.spark.Foo.bar(Foo.scala:10)\nafter upgrade"
    assert clean_text(text) == "job fails after upgrade"


def test_replaces_urls():
    assert clean_text("See https://issues.apache.org/jira/browse/X-1 for details") == "see url for details"


def test_non_string_returns_empty():
    assert clean_text(None) == ""
    assert clean_text(float("nan")) == ""
    assert clean_text(123) == ""


def test_long_text_is_truncated():
    assert len(clean_text("a" * (MAX_CHARS + 500))) == MAX_CHARS


def test_unicode_is_kept():
    assert clean_text("Query fails for column नाम 🚀") == "query fails for column नाम 🚀"
