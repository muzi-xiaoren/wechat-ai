import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import wechat_ai_bot.utils.mouse as pyautogui
from wechat_ai_bot.rpa.accessibility import label_sources
from wechat_ai_bot.rpa.editor import enabled_send_button
from wechat_ai_bot.rpa.action_handlers.base_handler import (
    BaseActionHandler,
    RPAAction,
    RPAActionType,
)
from wechat_ai_bot.utils.helpers import copy_file_to_clipboard, copy_files_to_clipboard

MERGE_LABEL = "发送后合并展示照片"
MIN_MERGED_IMAGES = 3


@dataclass
class SendFileAction(RPAAction):
    file_path: str = field(default="")
    target: str = field(default="")
    is_chatroom: bool = field(default=False)
    # Several files go out in one compose, in this order. file_path is then ignored.
    file_paths: list[str] = field(default_factory=list)
    # Tick 「发送后合并展示照片」 so WeChat shows the images as one set.
    merge_display: bool = field(default=False)

    def __post_init__(self):
        self.action_type = RPAActionType.SEND_FILE
        self.is_send_message = True

    @property
    def paths(self) -> list[str]:
        return list(self.file_paths) or [self.file_path]


class SendFileHandler(BaseActionHandler):
    """Send local files by pasting file URIs into the current WeChat chat."""

    def _tick_merge(self) -> bool:
        """Click the checkbox left of the merge label. False when it is not on screen.

        Only the strip between the message list and the send button is read, so chat
        text that mentions the label cannot be taken for the control.
        """
        region = self.window_manager.get_message_region()
        geometry = self.window_manager.refresh_window_geometry()
        if not region or not geometry:
            return False
        top = region[1] + region[3]
        height = geometry["y"] + geometry["height"] - top
        if height <= 0:
            return False
        strip = [region[0], top, region[2], height]
        shot = self.image_processor.take_screenshot(region=strip)
        if shot is None:
            return False
        # A generator: the screenshot is only read when the controls do not have the box.
        for item in (item for items in label_sources(
                self.window_manager, self.ocr_processor, shot, strip) for item in items):
            label = re.sub(r"[^\u4e00-\u9fff]", "", str(item.get("label", "")))
            box = item.get("pixel_bbox")
            # OCR may read the checkbox itself as one more character.
            if box and label.endswith(MERGE_LABEL) and len(label) <= len(MERGE_LABEL) + 1:
                x1, y1, x2, y2 = box
                pyautogui.click(region[0] + int((x1 + x2) / 2), top + int((y1 + y2) / 2))
                time.sleep(max(0.3, self.controller.window_manager.action_delay))
                return True
        self.logger.warning("Merge checkbox not found")
        return False

    def _tick_merge_again(self, count: int) -> bool:
        """The checkbox appears late when many images were pasted."""
        for _ in range(min(5, count // 10)):
            time.sleep(2.0)
            if self._tick_merge():
                return True
        return False

    def execute(self, action: SendFileAction) -> bool:
        try:
            paths = [Path(item).expanduser() for item in action.paths]
            for path in paths:
                if not path.exists() or not path.is_file():
                    self.logger.error("File does not exist: %s", path)
                    return False
            if not action.target:
                self.logger.error("SendFileAction target is empty")
                return False
            if not self.window_manager.switch_session(action.target):
                action.execution_result["send_attempted"] = False  # nothing was typed yet
                return False
            if not self.controller.message_sender.clear_input_box():
                return False
            copied = (copy_file_to_clipboard(str(paths[0])) if len(paths) == 1
                      else copy_files_to_clipboard([str(path) for path in paths]))
            if not copied:
                self.logger.error("Failed to copy %d file(s) to clipboard", len(paths))
                return False
            time.sleep(0.1)
            pyautogui.hotkey("ctrl", "v")
            if len(paths) == 1:
                # The editor was empty, so the button turns green when the file is in it.
                for _ in range(10):
                    time.sleep(0.1)
                    if enabled_send_button(self.window_manager):
                        break
            else:
                time.sleep(max(1.0, 0.05 * len(paths), self.controller.window_manager.action_delay))
            if action.merge_display and len(paths) >= MIN_MERGED_IMAGES:
                # Not an error: the images still go out, only not as one set.
                action.execution_result["merged"] = self._tick_merge() or self._tick_merge_again(len(paths))
            return self.ui_helper.click_send_button()
        finally:
            self._cleanup()
