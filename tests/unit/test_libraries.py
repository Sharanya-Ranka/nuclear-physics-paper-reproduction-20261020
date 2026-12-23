import io
import tarfile
import zipfile

import numpy as np
import pytest

from tests.unit.test_endf6 import material_text
from vauterin_repro.sources import endf6, libraries as lib
from vauterin_repro.sources.download import ChecksumMismatchError, LockFile


class Response:
    def __init__(self, content, status=200, length=None):
        self.content, self.status_code = content, status
        self.headers = {"Content-Length": str(length or len(content))}

    def raise_for_status(self):
        assert self.status_code == 200


# last lines of a real file (TENDL-2023, Y-89)
END = f"\n{'':66}   0 0  0    0\n{'':66}  -1 0  0    0\n".encode()


def fake_session(monkeypatch, response):
    monkeypatch.setattr(lib.requests.Session, "get", lambda *_, **__: response)


def test_names():
    assert lib.tendl_name(28, 60) == "Ni060" and lib.tendl_name(92, 238) == "U238"


def test_truncated_downloads_are_refused(tmp_path, monkeypatch):
    lock = LockFile(tmp_path / "lock.json")
    fake_session(monkeypatch, Response(b"x" * 100 + END, length=5000))
    with pytest.raises(OSError, match="incomplete"):
        lib.fetch_tendl(["Ni-60"], tmp_path, lock, 1)
    fake_session(monkeypatch, Response(b"x" * 500))  # full length, but no end record
    with pytest.raises(OSError, match="incomplete"):
        lib.fetch_tendl(["Ni-60"], tmp_path, lock, 1)
    assert not list(tmp_path.rglob("*.tendl"))


def test_complete_download_is_recorded(tmp_path, monkeypatch):
    lock = LockFile(tmp_path / "lock.json")
    fake_session(monkeypatch, Response(b"x" * 100 + END))
    lib.fetch_tendl(["Ni-60"], tmp_path, lock, 1)
    assert (tmp_path / "tendl2023/g-Ni060.tendl").is_file()
    assert list(lock.entries) == ["tendl2023/g-Ni060.tendl"]


def test_a_wrong_archive_is_refused(tmp_path):
    folder = tmp_path / "libraries"
    folder.mkdir()
    (folder / "iaea-pd2019.tar.gz").write_bytes(b"something else")
    with pytest.raises(ChecksumMismatchError):
        lib.available_archives(tmp_path, LockFile(tmp_path / "lock.json"))


def test_zip_tar_and_nested_zip_give_the_same_text(tmp_path):
    text = material_text()
    plain, nested, tar = (tmp_path / n for n in ("a.zip", "b.zip", "c.tar.gz"))
    with zipfile.ZipFile(plain, "w") as z:
        z.writestr("dir/g_pb208.endf", text)
        z.writestr("readme.txt", "hello")
    with zipfile.ZipFile(nested, "w") as z:
        z.write(plain, "a.zip")
    with tarfile.open(tar, "w:gz") as t:
        info = tarfile.TarInfo("x/g.dat")
        info.size = len(text)
        t.addfile(info, io.BytesIO(text.encode()))
    for path in (plain, nested, tar):
        assert list(lib.archive_texts(path)) == [text]


def test_reduced_curve():
    (curve,), (row,) = lib.reduce_text(material_text())
    at = curve.set_index("energy_mev")
    assert at.loc[19.0, "gamma_n_mb"] == pytest.approx(300)
    assert at.loc[7.9, "gamma_n_mb"] == 0 and at.loc[19.0, "mt5_mb"] == pytest.approx(500)
    assert row["mt5"] and not row["mt4"] and row["origin"] == "MT5 x yield"
    assert np.allclose(np.diff(curve["energy_mev"]), 0.1)


def test_single_files_in_a_folder_replace_the_archive(tmp_path):
    folder = tmp_path / "libraries" / "endfb-viii.1-gammas"
    folder.mkdir(parents=True)
    text = "x" * 66 + "1451" + " 1  451    1\n"
    with zipfile.ZipFile(folder / "g_one.zip", "w") as z:
        z.writestr("one.endf", text)
    (folder / "g_two.endf").write_text(text)
    lock = LockFile(tmp_path / "lock.json")
    found = lib.available_archives(tmp_path, lock)
    assert found == {"ENDF/B-VIII.1": folder}
    assert list(lib.archive_texts(folder)) == [text, text]
    (folder / "g_two.endf").write_text("changed")
    with pytest.raises(ChecksumMismatchError):
        lib.available_archives(tmp_path, lock)


def test_a_whole_library_in_one_file_is_cut_into_materials():
    end = " " * 66 + "   0 0  0    0\n"
    one = material_text() + end
    two = one.replace(" 8.22080+4", " 8.22060+4").replace("   1 1451", "   2 1451")
    whole = (
        "title".ljust(66) + "   1 0  0    0\n" + one + two + " " * 66 + "  -1 0  0    0\n"
    ).encode()
    parts = list(lib.split_materials(whole))
    assert len(parts) == 2
    assert b"".join(parts) == whole[: whole.rindex(b" " * 66 + b"  -1")]
    assert list(lib.split_materials(material_text().encode())) == [material_text().encode()]


def test_transitions_to_single_states_add_up():
    text = material_text(with_mt4=True)
    levels = text.replace(" 3  4", " 350")
    e = np.array([10.0, 20.0])
    direct, _ = next(iter(endf6.read_materials(text))).gamma_n(e)
    summed, origin = next(iter(endf6.read_materials(levels))).gamma_n(e)
    assert origin == "MT50-91"
    np.testing.assert_allclose(summed, direct)
