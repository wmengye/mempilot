"""工具层测试。

这些测试描述工具层应该具备的基础行为。
以后增强工具时，这个文件可以帮我们确认有没有破坏基本约定。
"""

from pathlib import Path

import pytest

from pi_python_lite import tools
from pi_python_lite.tools import edit_file, find_files, get_weather, grep_text, list_files, read_file, run_bash, write_file


def test_read_file_reads_text(tmp_path: Path) -> None:
    (tmp_path / "hello.txt").write_text("one\ntwo\nthree", encoding="utf-8")

    assert read_file("hello.txt", cwd=tmp_path) == "one\ntwo\nthree"


def test_read_file_supports_offset_and_limit(tmp_path: Path) -> None:
    (tmp_path / "hello.txt").write_text("one\ntwo\nthree", encoding="utf-8")

    assert read_file("hello.txt", offset=2, limit=1, cwd=tmp_path) == "two"


def test_read_file_rejects_non_positive_offset(tmp_path: Path) -> None:
    (tmp_path / "hello.txt").write_text("one", encoding="utf-8")

    with pytest.raises(ValueError, match="offset must be a positive integer"):
        read_file("hello.txt", offset=0, cwd=tmp_path)


def test_read_file_stays_inside_workspace(tmp_path: Path) -> None:
    outside = tmp_path.parent / "outside.txt"
    outside.write_text("secret", encoding="utf-8")

    with pytest.raises(ValueError, match="path must stay inside workspace"):
        read_file(str(outside), cwd=tmp_path)


def test_write_file_creates_parent_directories(tmp_path: Path) -> None:
    write_file("nested/hello.txt", "hello", cwd=tmp_path)

    assert (tmp_path / "nested" / "hello.txt").read_text(encoding="utf-8") == "hello"


def test_edit_file_replaces_unique_text(tmp_path: Path) -> None:
    target = tmp_path / "hello.txt"
    target.write_text("one\ntwo\nthree", encoding="utf-8")

    result = edit_file("hello.txt", "two", "TWO", cwd=tmp_path)

    assert result.startswith("edited ")
    assert target.read_text(encoding="utf-8") == "one\nTWO\nthree"


def test_edit_file_rejects_empty_old_text(tmp_path: Path) -> None:
    (tmp_path / "hello.txt").write_text("hello", encoding="utf-8")

    with pytest.raises(ValueError, match="old_text must not be empty"):
        edit_file("hello.txt", "", "new", cwd=tmp_path)


def test_edit_file_requires_existing_text(tmp_path: Path) -> None:
    (tmp_path / "hello.txt").write_text("hello", encoding="utf-8")

    with pytest.raises(ValueError, match="old_text was not found"):
        edit_file("hello.txt", "missing", "new", cwd=tmp_path)


def test_edit_file_requires_unique_match(tmp_path: Path) -> None:
    (tmp_path / "hello.txt").write_text("repeat\nrepeat\n", encoding="utf-8")

    with pytest.raises(ValueError, match="old_text must match exactly once"):
        edit_file("hello.txt", "repeat", "new", cwd=tmp_path)


def test_edit_file_stays_inside_workspace(tmp_path: Path) -> None:
    outside = tmp_path.parent / "outside-edit.txt"
    outside.write_text("secret", encoding="utf-8")

    with pytest.raises(ValueError, match="path must stay inside workspace"):
        edit_file(str(outside), "secret", "changed", cwd=tmp_path)


def test_run_bash_returns_exit_code(tmp_path: Path) -> None:
    output = run_bash("python --version", cwd=tmp_path)

    assert "[exit_code=0]" in output
    assert "Python" in output


def test_list_files_lists_directory_entries(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("a", encoding="utf-8")
    (tmp_path / "nested").mkdir()

    output = list_files(".", cwd=tmp_path)

    assert "a.txt" in output
    assert "nested/" in output


def test_find_files_matches_name_or_relative_path(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "app.py").write_text("print('hi')", encoding="utf-8")
    (tmp_path / "README.md").write_text("hello", encoding="utf-8")

    assert find_files("*.py", cwd=tmp_path) == "src/app.py"
    assert find_files("src/*.py", cwd=tmp_path) == "src/app.py"


def test_grep_text_finds_matches_with_line_numbers(tmp_path: Path) -> None:
    (tmp_path / "hello.txt").write_text("alpha\nbeta\nalphabet", encoding="utf-8")

    output = grep_text("alpha", cwd=tmp_path)

    assert "hello.txt:1: alpha" in output
    assert "hello.txt:3: alphabet" in output


def test_get_weather_formats_current_weather(monkeypatch: pytest.MonkeyPatch) -> None:
    responses = [
        {
            "results": [
                {
                    "name": "北京",
                    "admin1": "北京市",
                    "country": "中国",
                    "latitude": 39.9075,
                    "longitude": 116.3972,
                }
            ]
        },
        {
            "current": {
                "time": "2026-07-02T18:00",
                "temperature_2m": 31.2,
                "apparent_temperature": 34.0,
                "weather_code": 1,
                "wind_speed_10m": 8.5,
            },
            "current_units": {
                "temperature_2m": "°C",
                "apparent_temperature": "°C",
                "wind_speed_10m": "km/h",
            },
        },
    ]

    def fake_get_json(url: str) -> dict:
        return responses.pop(0)

    monkeypatch.setattr(tools, "_get_json", fake_get_json)

    output = get_weather("北京")

    assert "位置：北京, 北京市, 中国" in output
    assert "天气：大部晴朗" in output
    assert "温度：31.2°C" in output


def test_get_weather_rejects_unknown_location(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tools, "_get_json", lambda url: {"results": []})

    with pytest.raises(ValueError, match="location not found"):
        get_weather("not-a-real-place")
