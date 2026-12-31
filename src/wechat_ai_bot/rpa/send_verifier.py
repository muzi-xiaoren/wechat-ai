"""Read-only confirmation of outgoing messages; never repeat a send."""

from __future__ import annotations

import hashlib
import re
import time
from pathlib import Path
from xml.etree import ElementTree

from wechat_ai_bot.rpa.rpa_action import RPAActionType
from wechat_ai_bot.weixin.message_classes import MessageType
from wechat_ai_bot.weixin.message_content import chat_message_text


SEND_ACTIONS = {RPAActionType.SEND_TEXT_MESSAGE, RPAActionType.SEND_FILE, RPAActionType.SEND_VOICE}
NO_RETRY = (
    "Do not automatically resend. Check get_rpa_result and recent messages first; "
    "an unconfirmed send may still appear later and resending can duplicate it."
)


class SendVerificationError(RuntimeError):
    pass


def filehelper_username_for_title(title: str | None) -> str | None:
    return "filehelper" if title in ("文件传输助手", "File Transfer Assistant") else None


def exact_contact_usernames(db, title: str, *, reserve_filehelper: bool = False) -> set[str]:
    # The database search also returns fuzzy matches.
    candidates = {
        contact.username
        for contact in db.get_contact_by_display_name(title)
        if title in {
            str(getattr(contact, field, "") or "")
            for field in ("username", "display_name", "remark", "nick_name", "alias")
        }
    }
    if reserve_filehelper and (filehelper := filehelper_username_for_title(title)):
        # The built-in title is localized, independently of the contact row.
        candidates.add(filehelper)
    return candidates


class SendVerifier:
    """Match a new, server-acknowledged row in the intended conversation.

    A local pending row or an old identical message is not confirmation. Media
    must match the original content hash; a new unrelated image is insufficient.
    If WeChat transforms the media and no matching hash is available, fail closed.
    """

    def __init__(self, db, *, timeout=10.0, poll_interval=0.2):
        self.db = db
        self.timeout = timeout
        self.poll_interval = poll_interval

    def prepare(self, action):
        if self.db is None or not self.db.is_available:
            raise SendVerificationError("Database unavailable; send was not attempted")
        self.sender = str(self.db.user_info.account or "")
        if not self.sender:
            raise SendVerificationError("Cannot identify the sending account; send was not attempted")
        self.username = self._resolve_target(action)
        self.file_md5s = []
        self.file_sizes = {}
        if action.action_type == RPAActionType.SEND_FILE:
            for item in action.paths:
                with Path(item).expanduser().open("rb") as stream:
                    self.file_md5s.append(hashlib.file_digest(stream, "md5").hexdigest())
                    self.file_sizes[self.file_md5s[-1]] = stream.seek(0, 2)
        # Many files take longer to upload, and other people may write in between.
        extra = max(0, len(self.file_md5s) - 1)
        self.extra_wait = 3.0 * extra
        self.row_count = 100 + 2 * extra
        rows = self._rows()
        self.watermarks = {}
        for row in rows:
            path, local_id = self._identity(row)
            self.watermarks[path] = max(self.watermarks.get(path, 0), local_id)
        self.started_at = time.time()

    def _resolve_target(self, action):
        target = action.target_username or action.target
        direct = self.db.get_contact_by_username(target)
        if direct:
            return direct.username
        if action.target_username:
            raise SendVerificationError("Recipient username unavailable; send was not attempted")
        exact = exact_contact_usernames(self.db, target)
        if len(exact) != 1:
            raise SendVerificationError("Recipient is missing or ambiguous; send was not attempted")
        return exact.pop()

    def _rows(self):
        if not self.db.is_available:
            raise SendVerificationError("Database unavailable during send verification")
        return self.db.get_messages_by_username(
            self.username, count=self.row_count, order="desc", refresh_if_missing=True,
        )

    @staticmethod
    def _identity(row):
        return str(row[17]), int(row[0])

    def verify(self, action):
        deadline = time.monotonic() + self.timeout + self.extra_wait
        while True:
            result = self.check(action)
            if result:
                return result
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise SendVerificationError("No matching new sent message found before verification timeout")
            # Only the read is polled. The UI send is never retried.
            time.sleep(min(self.poll_interval, remaining))

    def check(self, action):
        """One read. The confirmation, or None while there is none.

        Also usable after verify() timed out: a large upload is acknowledged late.
        """
        matches = []
        waiting = list(self.file_md5s)
        # Oldest first, so several files are reported in the order they were sent.
        for row in sorted(self._rows(), key=lambda item: item[3] or 0):
            path, local_id = self._identity(row)
            if local_id <= self.watermarks.get(path, 0):
                continue
            if float(row[5] or 0) < int(self.started_at):
                continue
            # Pending/failed sends may already have a local row. Require a
            # server ID as well as content before reporting success.
            if int(row[1] or 0) <= 0:
                continue
            sender = self.db.get_contact_by_sender_id(row[4], row[17])
            if not sender or sender.username != self.sender:
                continue
            if action.action_type == RPAActionType.SEND_FILE:
                found = next((item for item in waiting if item in self._file_hashes(row)), None)
                if found is None:
                    found = self._reencoded_video(row, waiting)
                if found is None:
                    continue
                waiting.remove(found)
            elif not self._matches(action, row):
                continue
            matches.append({
                "verified": True,
                "verification": "database",
                "recipient_username": self.username,
                "local_id": local_id,
                "server_id": str(row[1]),
            })
        if not matches or waiting:
            return None
        if action.action_type == RPAActionType.SEND_VOICE:
            if len(matches) != 1:
                raise SendVerificationError("Multiple matching voice messages; delivery is ambiguous")
            matches[0].update(verification="database_voice_metadata", audio_content_verified=False)
        # Text: the newest match, as when rows were read newest first.
        result = dict(matches[-1] if not self.file_md5s else matches[0])
        if len(self.file_md5s) > 1:
            result["server_ids"] = [item["server_id"] for item in matches]
        return result

    def _matches(self, action, row):
        text = chat_message_text(
            row[12], row[15], chat_username=self.username, sender_username=self.sender,
        )
        if action.action_type == RPAActionType.SEND_VOICE:
            if row[2] != MessageType.Audio or not action.recording_seconds:
                return False
            try:
                root = ElementTree.fromstring(text)
                voice = root if root.tag == "voicemsg" else root.find(".//voicemsg")
                duration = int(voice.get("voicelength", "0")) / 1000 if voice is not None else 0
            except (ElementTree.ParseError, ValueError):
                return False
            # WeChat re-encodes microphone input, so the source file hash cannot
            # match. This is explicitly metadata verification, not audio identity.
            return duration > 0 and abs(duration - action.recording_seconds) <= 2
        if action.action_type == RPAActionType.SEND_TEXT_MESSAGE:
            if row[2] == MessageType.Quote:
                # WeChat stores a quote reply as an appmsg whose reply text is
                # not exposed by chat_message_text. A new self-sent quote row
                # after the send watermark is the strongest DB evidence there
                # is; only a quoted send may claim it, and the RPA queue
                # serializes our sends, so another quote row cannot race in.
                return bool(action.quote_message)
            if row[2] not in (MessageType.Text, MessageType.Text2):
                return False
            if action.at_user_name:
                name = str(action.at_user_name).strip().lstrip("@").strip()
                # Native mention chips may include a leading U+2005 separator.
                text = text.removeprefix("\u2005")
                # A mention must be present; a suffix/substring match is unsafe.
                match = re.match(r"^@" + re.escape(name) + r"[\u2005 \t]", text)
                if not match:
                    return False
                text = text[match.end():]
            return text.replace("\r\n", "\n") == action.content.replace("\r\n", "\n")
        return False

    def _reencoded_video(self, row, waiting):
        """WeChat re-encodes some videos (HEVC for example), so neither hash is ours. It still records the size of
        the original as rawlength, less a few hundred bytes of metadata that it drops before sending."""
        if row[2] != MessageType.Video:
            return None
        text = chat_message_text(
            row[12], row[15], chat_username=self.username, sender_username=self.sender,
        )
        try:
            sizes = [int(node.get("rawlength") or 0) for node in ElementTree.fromstring(text).iter("videomsg")]
        except (ElementTree.ParseError, ValueError):
            return None
        fits = [item for item in waiting if any(0 <= self.file_sizes[item] - size <= 1024 for size in sizes if size)]
        return fits[0] if len(fits) == 1 else None

    def _file_hashes(self, row):
        """Content hashes WeChat recorded for a sent image, video, sticker or file."""
        kinds = {MessageType.Image: "img", MessageType.Video: "videomsg", MessageType.Emoji: "emoji"}
        if row[2] not in (*kinds, MessageType.File, MessageType.FileWait, MessageType.GifFile):
            return set()
        text = chat_message_text(
            row[12], row[15], chat_username=self.username, sender_username=self.sender,
        )
        try:
            root = ElementTree.fromstring(text)
        except ElementTree.ParseError:
            return set()
        if row[2] in kinds:
            # A re-encoded video may carry the original hash in rawmd5 instead of md5.
            hashes = [node.get(name, "") for node in root.iter(kinds[row[2]]) for name in ("md5", "rawmd5")]
        else:
            hashes = [
                node.text or ""
                for attach in root.iter("appattach")
                for tag in ("md5", "filemd5", "emoticonmd5")
                for node in attach.iter(tag)
            ]
            if not any(value.strip() for value in hashes):
                # WeChat 4.1 also stores the file hash directly under appmsg.
                # Do not scan arbitrary descendants: quoted/embedded messages
                # can contain hashes for a different attachment.
                appmsgs = [root] if root.tag == "appmsg" else root.findall("appmsg")
                hashes = [
                    node.text or ""
                    for appmsg in appmsgs
                    for tag in ("md5", "filemd5")
                    for node in appmsg.findall(tag)
                ]
        return {value.strip().lower() for value in hashes if value.strip()}
