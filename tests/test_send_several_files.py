import hashlib
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tests.test_send_verification import db, prepared, row  # noqa: F401  (db is a fixture)
from wechat_ai_bot.rpa.action_handlers import SendFileAction, send_file_handler
from wechat_ai_bot.rpa.action_handlers.send_file_handler import MERGE_LABEL, SendFileHandler
from wechat_ai_bot.utils import helpers
from wechat_ai_bot.weixin.message_classes import MessageType


def md5(data):
    return hashlib.md5(data).hexdigest()


@pytest.fixture
def files(tmp_path):
    paths = []
    for index in range(3):
        path = tmp_path / f"{index}.png"
        path.write_bytes(bytes([index]))
        paths.append(str(path))
    return paths


def image(local_id, data):
    return row(local_id=local_id, server_id=100 + local_id, kind=MessageType.Image, text=f'<msg><img md5="{md5(data)}"/></msg>')


def test_several_images_are_confirmed_only_when_all_arrived(db, files):  # noqa: F811
    verifier, action = prepared(db, SendFileAction(target="Alice", file_paths=files))
    db.get_messages_by_username.return_value = [image(2, b"\0"), image(3, b"\1")]
    assert verifier.check(action) is None
    db.get_messages_by_username.return_value = [image(4, b"\2"), image(3, b"\1"), image(2, b"\0")]
    assert verifier.check(action)["server_ids"] == ["102", "103", "104"]


def test_the_same_picture_twice_needs_two_messages(db, files):  # noqa: F811
    verifier, action = prepared(db, SendFileAction(target="Alice", file_paths=[files[0], files[0]]))
    db.get_messages_by_username.return_value = [image(2, b"\0")]
    assert verifier.check(action) is None


@pytest.mark.parametrize("kind, text", [
    (MessageType.Video, '<msg><videomsg md5="other" rawmd5="{}"/></msg>'),
    (MessageType.Video, '<msg><videomsg md5="{}"/></msg>'),
    (MessageType.Emoji, '<msg><emoji md5="{}"/></msg>'),
])
def test_video_and_sticker_rows_confirm_a_file_send(db, files, kind, text):  # noqa: F811
    verifier, action = prepared(db, SendFileAction(target="Alice", file_path=files[1]))
    db.get_messages_by_username.return_value = [row(kind=kind, text=text.format(md5(b"\0")))]
    assert verifier.check(action) is None
    db.get_messages_by_username.return_value = [row(kind=kind, text=text.format(md5(b"\1")))]
    assert verifier.check(action)["server_id"] == "123"


def test_clipboard_holds_every_file_in_order(monkeypatch, files):
    run = Mock()
    monkeypatch.setattr(helpers.subprocess, "run", run)
    helpers.copy_files_to_clipboard(files)
    assert run.call_args.kwargs["input"].decode().split("\r\n") == [f"file://{path}" for path in files]


def handler(monkeypatch, labels):
    click = Mock()
    monkeypatch.setattr(send_file_handler.pyautogui, "click", click)
    monkeypatch.setattr(send_file_handler.pyautogui, "hotkey", Mock())
    monkeypatch.setattr(send_file_handler.time, "sleep", Mock())
    monkeypatch.setattr(send_file_handler, "copy_files_to_clipboard", Mock(return_value=True))
    monkeypatch.setattr(send_file_handler, "copy_file_to_clipboard", Mock(return_value=True))
    result = object.__new__(SendFileHandler)
    result.logger = Mock()
    result.window_manager = Mock(action_delay=0, get_message_region=Mock(return_value=[300, 60, 700, 600]),
                                 refresh_window_geometry=Mock(return_value={"x": 0, "y": 0, "width": 1000, "height": 800}))
    result.controller = SimpleNamespace(window_manager=result.window_manager, message_sender=Mock())
    result.image_processor, result.ui_helper = Mock(), Mock()
    result.ocr_processor = Mock(process_image=Mock(
        return_value=[{"label": label, "pixel_bbox": [400, 100, 500, 120]} for label in labels]))
    return result, click


def test_merge_box_is_ticked_below_the_messages(monkeypatch, files):
    work, click = handler(monkeypatch, ["发送(S)", "口" + MERGE_LABEL])
    action = SendFileAction(target="Alice", file_paths=files, merge_display=True)
    work.execute(action)
    assert work.image_processor.take_screenshot.call_args.kwargs["region"] == [300, 660, 700, 140]
    click.assert_called_once_with(750, 770)
    assert action.execution_result["merged"] is True


@pytest.mark.parametrize("label", ["发送(S)", "合并展示", "我刚才点了" + MERGE_LABEL])
def test_other_text_is_never_clicked_and_images_still_go_out(monkeypatch, files, label):
    work, click = handler(monkeypatch, [label])
    action = SendFileAction(target="Alice", file_paths=files, merge_display=True)
    assert work.execute(action)
    click.assert_not_called()
    assert action.execution_result["merged"] is False


def test_two_images_do_not_look_for_the_box(monkeypatch, files):
    work, _ = handler(monkeypatch, [MERGE_LABEL])
    action = SendFileAction(target="Alice", file_paths=files[:2], merge_display=True)
    work.execute(action)
    assert "merged" not in action.execution_result


def test_ninety_nine_images_get_more_time_and_rows(db, files):  # noqa: F811
    one, _ = prepared(db, SendFileAction(target="Alice", file_path=files[0]))
    many, _ = prepared(db, SendFileAction(target="Alice", file_paths=[files[0]] * 99))
    assert (one.extra_wait, one.row_count) == (0, 100)
    assert many.extra_wait >= 290 and many.row_count >= 200
    assert db.get_messages_by_username.call_args.kwargs["count"] == many.row_count


def test_a_late_merge_box_is_found_for_many_images(monkeypatch, files):
    work, click = handler(monkeypatch, [])
    box = [{"label": MERGE_LABEL, "pixel_bbox": [400, 100, 500, 120]}]
    work.ocr_processor.process_image.side_effect = [[], [], box]
    action = SendFileAction(target="Alice", file_paths=files * 33, merge_display=True)
    assert work.execute(action)
    click.assert_called_once()
    assert action.execution_result["merged"] is True
