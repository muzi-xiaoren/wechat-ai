"""HTTP interface for a chat program that follows every conversation.

MCP tools suit an assistant that looks things up now and then. A program that answers
messages needs to read each one exactly once and to send without guessing a recipient:

- GET  /bridge/status                                  account, database and window state
- GET  /bridge/chats                                   newest local_id per conversation and database
- GET  /bridge/messages?username=&db=&after=&limit=    rows after a local_id, with the full XML
- GET  /bridge/contact?username=&room=                 names of one contact, room nickname included
- GET  /bridge/members?room=                           members of a group
- GET  /bridge/media?username=&server_id=&db=          the image, video or file of one message
- POST /bridge/upload?name=                            raw body; returns a path for /bridge/action
- POST /bridge/action                                  text, files, voice, pat, transcribe
- GET  /bridge/result?action_id=                       result of an earlier action, re-checked if unconfirmed

Same login as the dashboard. Sending also needs WECHAT_AI_MCP_WRITE_ENABLED=true and the
dashboard mutation header.
"""

from __future__ import annotations

import os
import re
import shutil
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any
from uuid import uuid4

from wechat_ai_bot.mcp import debug
from wechat_ai_bot.mcp.dispatchers import QueueCommandDispatcher
from wechat_ai_bot.rpa.rpa_action import RPAActionType
from wechat_ai_bot.rpa.send_verifier import exact_contact_usernames
from wechat_ai_bot.services.core.wechat_dat import WeChatDatError, parse_dat_file
from wechat_ai_bot.weixin.message_classes import MessageType
from wechat_ai_bot.weixin.message_content import chat_message_text, contact_in_chat, message_content_text
from wechat_ai_bot.weixin.parser.audio_parser import audio_transcript

UPLOAD_ROOT = Path("/config/bridge-uploads")
UPLOAD_LIMIT = 512 * 1024 * 1024
UPLOAD_KEEP_SECONDS = 24 * 3600
ACTIONS_KEPT = 300
MAX_FILES = 99  # what the phone app lets one pick; the desktop client's own limit is not documented
MAX_WAIT = 900.0


class BridgeError(Exception):
    def __init__(self, code: str, status: int = 400):
        super().__init__(code)
        self.code, self.status = code, status


class Bridge:
    def __init__(self, bot: Any, config: Any = None):
        self.bot, self.config = bot, config
        self.actions: OrderedDict[str, Any] = OrderedDict()

    @property
    def db(self) -> Any:
        db = getattr(self.bot, "database_service", None)
        if db is None or not db.is_available:
            raise BridgeError("database_unavailable", 503)
        return db

    # ---- reading -------------------------------------------------------
    def status(self) -> dict[str, Any]:
        db = getattr(self.bot, "database_service", None)
        user = getattr(self.bot, "user_info", None)
        return {
            "account": str(getattr(user, "account", "") or ""),
            "database": bool(db is not None and db.is_available),
            "window": bool(getattr(self.bot, "chat_window_ready", False)),
            "write_enabled": _write_enabled(),
        }

    def chats(self) -> list[dict[str, Any]]:
        db = self.db
        db._refresh_message_maps_if_needed()
        return [
            {"username": username, "db": str(path), "last_local_id": db._max_local_id(path, table)}
            for path, table, username in db._message_tables()
        ]

    def messages(self, username: str, db_path: str, after: int, limit: int) -> list[dict[str, Any]]:
        db, path = self.db, Path(db_path)
        table = db._table_for_username(path, username)
        if not table:
            raise BridgeError("conversation_not_found", 404)
        rows = db.execute_query(
            path,
            f"select {db._message_column_sql()} from {db._q(table)} where local_id > ? order by local_id asc limit ?",
            (after, limit),
        )
        return [self.message(username, db._normalize_message_row(row, path)) for row in rows]

    def message(self, username: str, row: tuple) -> dict[str, Any]:
        db = self.db
        sender = db.get_contact_by_sender_id(row[4], row[17])
        name = str(getattr(sender, "username", "") or "") or db._sender_username_by_id(Path(row[17]), int(row[4] or 0))
        shown = contact_in_chat(db, sender, username)
        local_type = int(row[2] or 0)
        item = {
            "local_id": row[0], "server_id": str(row[1] or ""), "db": row[17], "username": username,
            # An app message keeps its subtype in the upper half.
            "type": local_type & 0xFFFFFFFF, "app_type": local_type >> 32,
            "create_time": row[5], "status": row[6],
            "sender": name, "sender_display": str(getattr(shown, "display_name", "") or name),
            "outgoing": bool(name) and name == str(getattr(db.user_info, "account", "") or ""),
            "content": chat_message_text(row[12], row[15], chat_username=username, sender_username=name),
            "source": message_content_text(row[11], row[16]),
        }
        if item["type"] == MessageType.Audio:
            item["transcript"] = audio_transcript(item["content"], row[14])
        return item

    def contact(self, username: str, room: str = "") -> dict[str, Any]:
        db = self.db
        contact = db.ensure_contact(username)
        if contact is None:
            raise BridgeError("contact_not_found", 404)
        shown = contact_in_chat(db, contact, room) if room else contact
        return {**debug._contact_payload(contact), "shown_as": str(getattr(shown, "display_name", "") or username)}

    def members(self, room: str) -> list[dict[str, Any]]:
        db = self.db
        return [
            {"username": item.username,
             "display_name": str(contact_in_chat(db, item, room).display_name or item.username)}
            for item in db.get_room_member_list(room)
        ]

    def media(self, username: str, server_id: str, db_path: str) -> dict[str, Any]:
        """{'path'} for a plain file or {'data'} for a decoded image, best copy first."""
        db = self.db
        row = db.get_message_by_server_id(server_id, Path(db_path), username)
        if not row:
            raise BridgeError("message_not_found", 404)
        factory = getattr(self.bot, "message_factory_service", None)
        message = factory.create_message((db._table_for_username(Path(db_path), username), row)) if factory else None
        keys = ("path",) if row[2] != MessageType.Image else ("path", "thumb_path")
        for key in keys:
            raw = str(getattr(message, key, "") or "")
            for candidate in debug._base64_media_path_candidates(raw) if raw else []:
                path = debug._resolve_dashboard_media_path(db, candidate)
                if not path or not path.is_file():
                    continue
                try:
                    info = parse_dat_file(path)
                    if info is None:
                        return {"path": path, "media_type": debug._guess_file_media_type(path), "tier": "file"}
                    result, _, _ = debug._decode_dat_media(
                        path, info, getattr(db, "user_info", None), bot=self.bot, config=self.config)
                except (WeChatDatError, OSError):
                    continue
                return {"data": result.data, "media_type": result.media_type, "tier": debug.image_tier(path)}
        raise BridgeError("media_not_downloaded", 404)

    # ---- sending -------------------------------------------------------
    def target(self, username: str) -> dict[str, Any]:
        """The chat is opened by its displayed name, so that name must belong to it alone."""
        db = self.db
        contact = db.get_contact_by_username(username) or db.ensure_contact(username)
        if contact is None:
            raise BridgeError("contact_not_found", 404)
        shown = str(getattr(contact, "display_name", "") or username)
        if exact_contact_usernames(db, shown, reserve_filehelper=True) - {username}:
            raise BridgeError("ambiguous_recipient_name", 409)
        return {"target": shown, "target_username": username, "username": username, "nickname": shown,
                "is_chatroom": username.endswith("@chatroom")}

    def action(self, body: dict[str, Any]) -> dict[str, Any]:
        if not _write_enabled():
            raise BridgeError("write_disabled", 403)
        if getattr(self.bot, "rpa_task_queue", None) is None:
            raise BridgeError("queue_unavailable", 503)
        kind = str(body.get("kind") or "")
        username = str(body.get("username") or "")
        try:
            wait = max(0.0, min(float(body.get("wait", 20)), MAX_WAIT))
        except (TypeError, ValueError):
            raise BridgeError("invalid_wait") from None
        dispatcher = QueueCommandDispatcher(self.bot, getattr(self.bot, "user_info", None))
        data = self.target(username)
        if kind == "text":
            text = body.get("text")
            if not isinstance(text, str) or not text:
                raise BridgeError("text_required")
            mention = str(body.get("mention") or "")
            action = dispatcher._message_action({
                **data, "local_type": MessageType.Text, "message_content": text,
                "at_list": [self.contact(mention, username)["shown_as"]] if mention else [],
                "quote_message": str(body.get("quote") or ""),
            })
        elif kind in ("files", "voice"):
            paths = [self._uploaded(item) for item in body.get("paths") or []]
            if not 1 <= len(paths) <= (1 if kind == "voice" else MAX_FILES):
                raise BridgeError("invalid_paths")
            if kind == "voice":
                from wechat_ai_bot.rpa.voice_audio import prepare_voice

                try:
                    paths = [str(prepare_voice(str(Path(paths[0]).parent), file_path=paths[0])[0])]
                except (ValueError, OSError, RuntimeError):
                    raise BridgeError("invalid_audio") from None
            action = dispatcher._rpa_action(
                (RPAActionType.SEND_VOICE if kind == "voice" else RPAActionType.SEND_FILE).value,
                {**data, "file_path": paths[0], "file_paths": paths if len(paths) > 1 else [],
                 "merge_display": bool(body.get("merge"))})
        elif kind == "pat":
            member = str(body.get("member") or username)
            action = dispatcher._rpa_action(
                RPAActionType.PAT.value,
                {**data, "user_name": self.contact(member, username if data["is_chatroom"] else "")["shown_as"]})
        elif kind == "transcribe":
            action = dispatcher._rpa_action(
                RPAActionType.TRANSCRIBE_VOICE.value,
                {**data, "server_id": str(body.get("server_id") or ""), "message_db_path": str(body.get("db") or ""),
                 "timeout": 20})
        else:
            raise BridgeError("unknown_kind")
        self.actions[action.action_id] = action
        while len(self.actions) > ACTIONS_KEPT:
            self.actions.popitem(last=False)
        return _brief(dispatcher._dispatch_action_wait(action, wait))

    def result(self, action_id: str) -> dict[str, Any]:
        service = getattr(self.bot, "rpa_service", None)
        if service is None:
            raise BridgeError("queue_unavailable", 503)
        saved = _brief(service.get_result(action_id))
        action = self.actions.get(action_id)
        verifier = getattr(action, "verifier", None)
        if saved["status"] == "failed" and saved["send_attempted"] and verifier is not None:
            # Uploads can be acknowledged long after the click. This only reads.
            try:
                late = verifier.check(action)
            except Exception:
                late = None
            if late:
                saved.update(status="executed", verified=True, server_id=late["server_id"],
                             server_ids=late.get("server_ids") or [late["server_id"]], error="")
        return saved

    # ---- uploads -------------------------------------------------------
    @staticmethod
    def _uploaded(value: Any) -> str:
        path = Path(str(value or "")).resolve()
        if not path.is_relative_to(UPLOAD_ROOT.resolve()) or not path.is_file():
            raise BridgeError("not_an_upload")
        return str(path)

    @staticmethod
    def new_upload(name: str) -> Path:
        UPLOAD_ROOT.mkdir(parents=True, exist_ok=True)
        UPLOAD_ROOT.chmod(0o755)
        for old in UPLOAD_ROOT.iterdir():
            if old.is_dir() and time.time() - old.stat().st_mtime > UPLOAD_KEEP_SECONDS:
                shutil.rmtree(old, ignore_errors=True)
        clean = re.sub(r"[\x00-\x1f/\\]", "", name).strip(". ") or "file.bin"
        if len(clean.encode()) > 255:
            raise BridgeError("name_too_long")
        folder = UPLOAD_ROOT / uuid4().hex
        # WeChat runs as another user and must be able to read the pasted file.
        folder.mkdir(mode=0o755)
        folder.chmod(0o755)
        return folder / clean


def _write_enabled() -> bool:
    return str(os.environ.get("WECHAT_AI_MCP_WRITE_ENABLED", "")).strip().lower() in ("1", "true", "yes", "on")


def _brief(raw: dict[str, Any]) -> dict[str, Any]:
    result = {**raw, **(raw.get("result") or {})}
    server = str(result.get("server_id") or "")
    return {
        "action_id": str(raw.get("action_id") or ""), "status": str(raw.get("status") or "unknown"),
        "verified": bool(result.get("verified")), "send_attempted": bool(result.get("send_attempted")),
        "server_id": server, "server_ids": result.get("server_ids") or ([server] if server else []),
        "merged": result.get("merged"), "quoted": result.get("quoted"),
        "transcript": str(result.get("voice_to_text") or ""), "error": str(result.get("error") or "")[:200],
    }


def register_bridge_routes(mcp: Any, bot: Any, config: Any) -> Bridge:
    from starlette.concurrency import run_in_threadpool
    from starlette.requests import Request
    from starlette.responses import FileResponse, JSONResponse, Response

    bridge = Bridge(bot, config)

    def route(path: str, method: str = "GET"):
        def add(work):
            @mcp.custom_route(path, methods=[method], include_in_schema=False)
            async def handler(request: Request) -> Response:
                refused = debug._require_dashboard_auth(request)
                if refused is None and method == "POST":
                    refused = debug._require_dashboard_mutation_header(request)
                if refused is not None:
                    return refused
                try:
                    return await work(request)
                except BridgeError as exc:
                    return JSONResponse({"ok": False, "error": exc.code}, status_code=exc.status)
                except Exception as exc:
                    # The message may quote a chat; the type is enough here.
                    return JSONResponse({"ok": False, "error": type(exc).__name__}, status_code=500)
            return handler
        return add

    def number(request: Request, name: str, default: int, low: int, high: int) -> int:
        try:
            return max(low, min(int(request.query_params.get(name, default)), high))
        except ValueError:
            raise BridgeError(f"invalid_{name}") from None

    async def answer(key: str, work, *args) -> Response:
        # Database reads and waiting for the screen must not hold up other requests.
        return JSONResponse({"ok": True, key: await run_in_threadpool(work, *args)})

    @route("/bridge/status")
    async def status(request):
        return await answer("status", bridge.status)

    @route("/bridge/chats")
    async def chats(request):
        return await answer("chats", bridge.chats)

    @route("/bridge/messages")
    async def messages(request):
        query = request.query_params
        return await answer("messages", bridge.messages, query.get("username", ""), query.get("db", ""),
                            number(request, "after", 0, 0, 2**62), number(request, "limit", 100, 1, 300))

    @route("/bridge/contact")
    async def contact(request):
        return await answer("contact", bridge.contact, request.query_params.get("username", ""),
                            request.query_params.get("room", ""))

    @route("/bridge/members")
    async def members(request):
        return await answer("members", bridge.members, request.query_params.get("room", ""))

    @route("/bridge/media")
    async def media(request):
        query = request.query_params
        found = await run_in_threadpool(
            bridge.media, query.get("username", ""), query.get("server_id", ""), query.get("db", ""))
        headers = {"X-Media-Tier": found["tier"], "Cache-Control": "no-store"}
        if "path" in found:
            return FileResponse(found["path"], media_type=found["media_type"], headers=headers)
        return Response(found["data"], media_type=found["media_type"], headers=headers)

    @route("/bridge/upload", "POST")
    async def upload(request):
        path, size = bridge.new_upload(request.query_params.get("name", "")), 0
        try:
            with path.open("xb") as stream:
                async for chunk in request.stream():
                    size += len(chunk)
                    if size > UPLOAD_LIMIT:
                        raise BridgeError("too_large", 413)
                    stream.write(chunk)
            if not size:
                raise BridgeError("empty_file")
            path.chmod(0o644)
        except BaseException:
            shutil.rmtree(path.parent, ignore_errors=True)
            raise
        return JSONResponse({"ok": True, "path": str(path), "size": size})

    @route("/bridge/action", "POST")
    async def action(request):
        try:
            body = await request.json()
        except ValueError:
            raise BridgeError("invalid_json") from None
        if not isinstance(body, dict):
            raise BridgeError("invalid_json")
        return await answer("action", bridge.action, body)

    @route("/bridge/result")
    async def result(request):
        return await answer("action", bridge.result, request.query_params.get("action_id", ""))

    return bridge
