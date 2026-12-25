import pytest

from orbital_worlds.cli import main
from orbital_worlds.data import checksums


def test_a_manifest_finds_missing_changed_and_extra_files(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "x.bin").write_bytes(b"\x00" * 3_000_000)
    (tmp_path / "y.json").write_text('{"day": "2026-09-22"}', encoding="utf-8")
    out, n = checksums.write(tmp_path)
    assert n == 2 and out.name == "SHA256SUMS"
    # the sha256sum format: "<hash>  <path>", sorted, forward slashes
    lines = out.read_text(encoding="utf-8").splitlines()
    assert [line.split("  ")[1] for line in lines] == ["a/x.bin", "y.json"]
    assert lines[1].split("  ")[0] == checksums.file_sha256(tmp_path / "y.json")
    assert checksums.verify(tmp_path) == {"missing": [], "changed": [], "extra": []}

    (tmp_path / "y.json").write_text('{"day": "2026-09-23"}', encoding="utf-8")
    (tmp_path / "a" / "x.bin").unlink()
    (tmp_path / "z.txt").write_text("new", encoding="utf-8")
    assert checksums.verify(tmp_path) == {"missing": ["a/x.bin"], "changed": ["y.json"],
                                          "extra": ["z.txt"]}  # fmt: skip


def test_the_command_fails_on_a_changed_file(tmp_path, capsys):
    folder = tmp_path / "product"
    folder.mkdir()
    (folder / "own.png").write_bytes(b"png")
    manifest = tmp_path / "product.sha256"
    assert main(["checksums", "write", str(folder), "--manifest", str(manifest)]) == 0
    assert main(["checksums", "verify", str(folder), "--manifest", str(manifest)]) == 0
    (folder / "own.png").write_bytes(b"PNG")
    assert main(["checksums", "verify", str(folder), "--manifest", str(manifest)]) == 1
    assert "changed: own.png" in capsys.readouterr().out


def test_a_malformed_manifest_is_refused(tmp_path):
    (tmp_path / "SHA256SUMS").write_text("not a manifest\n", encoding="utf-8")
    with pytest.raises(ValueError):
        checksums.verify(tmp_path)
