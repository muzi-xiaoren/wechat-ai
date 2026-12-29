import hashlib
import sqlite3
import time
from pathlib import Path
from queue import Queue
from types import SimpleNamespace

import pytest
from starlette.testclient import TestClient

from tests.test_debug_routes import dashboard_auth_env, dashboard_auth_headers, dashboard_mutation_headers, temporary_env
from wechat_ai_bot.mcp import bridge as bridge_module
from wechat_ai_bot.mcp.app import create_app
from wechat_ai_bot.models import UserInfo
from wechat_ai_bot.rpa.rpa_action import RPAActionType
from wechat_ai_bot.services.core.linux_database_service import MESSAGE_COLUMNS

DB = "/message_0.db"
ROOM = "1@chatroom"


class FakeDatabase:
    is_available = True

    def __init__(self):
        self.user_info = UserInfo(account="me")
        self.conn = sqlite3.connect(":memory:", check_same_thread=False)
        self.people = {
            name: SimpleNamespace(username=name, display_name=shown, is_chatroom=name.endswith("@chatroom"))
            for name, shown in {"me": "Me", "alice": "Alice", "sam1": "Sam", "sam2": "Sam", ROOM: "Group"}.items()
        }
        self.ids = {1: "me", 2: "alice"}
        for name in ("alice", ROOM):
            columns = ", ".join(f'"{column}"' for column in MESSAGE_COLUMNS)
            self.conn.execute(f'create table "{self.table(name)}" ({columns})')

    @staticmethod
    def table(name):
        return "Msg_" + hashlib.md5(name.encode()).hexdigest()

    def add(self, chat, local_id, content, *, sender=2, kind=1, server_id=None, source=""):
        self.conn.execute(
            f'insert into "{self.table(chat)}" values ({", ".join("?" * len(MESSAGE_COLUMNS))})',
            (local_id, server_id or 9000 + local_id, kind, local_id, sender, int(time.time()), 0, 0, 0, 0, 0,
             source, content, None, None, 0, 0))

    def _refresh_message_maps_if_needed(self): pass
    def _message_tables(self): return [(Path(DB), self.table(name), name) for name in ("alice", ROOM)]
    def _max_local_id(self, path, table):
        return self.conn.execute(f'select coalesce(max(local_id), 0) from "{table}"').fetchone()[0]
    def _table_for_username(self, path, name): return self.table(name) if name in ("alice", ROOM) else ""
    def _message_column_sql(self): return ", ".join(f'"{column}"' for column in MESSAGE_COLUMNS)
    def _q(self, name): return f'"{name}"'
    def execute_query(self, path, sql, params=()): return self.conn.execute(sql, params).fetchall()
    def _normalize_message_row(self, row, path): return tuple(row[:17]) + (str(path),)
    def _sender_username_by_id(self, path, sender_id): return self.ids.get(sender_id, "stranger")
    def get_contact_by_sender_id(self, sender_id, path=None): return self.people.get(self.ids.get(sender_id))
    def get_contact_by_username(self, name): return self.people.get(name)
    ensure_contact = get_contact_by_username
    def get_contact_by_display_name(self, shown): return [p for p in self.people.values() if p.display_name == shown]
    def get_contact_in_room(self, room, name):
        person = self.people.get(name)
        return SimpleNamespace(**{**vars(person), "display_name": "Ali in group"}) if name == "alice" else person
    def get_room_member_list(self, room): return [self.people["alice"], self.people["me"]]
    def get_message_by_server_id(self, server_id, path, name, fresh=False):
        rows = self.conn.execute(f'select * from "{self.table(name)}" where server_id=?', (int(server_id),)).fetchall()
        return self._normalize_message_row(rows[0], path) if rows else None


class FakeService:
    def __init__(self): self.results = {}
    def track_action(self, action): self.results[action.action_id] = {"action_id": action.action_id, "status": "queued"}
    def get_result(self, action_id): return self.results.get(action_id, {"action_id": action_id, "status": "unknown"})


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setattr(bridge_module, "UPLOAD_ROOT", tmp_path / "uploads")
    db = FakeDatabase()
    bot = SimpleNamespace(database_service=db, user_info=db.user_info, rpa_task_queue=Queue(), rpa_service=FakeService(),
                          chat_window_ready=True, message_factory_service=None)
    with dashboard_auth_env(), temporary_env(WECHAT_AI_MCP_WRITE_ENABLED="true"):
        app = create_app(db.user_info, {}, bot=bot)
        yield SimpleNamespace(db=db, bot=bot, client=TestClient(app.streamable_http_app()))


def get(setup, path, **params):
    return setup.client.get(path, params=params, headers=dashboard_auth_headers())


def act(setup, **body):
    return setup.client.post("/bridge/action", json={"wait": 0, **body}, headers=dashboard_mutation_headers())


def upload(setup, name="a.png", data=b"data"):
    return setup.client.post("/bridge/upload", params={"name": name}, content=data, headers=dashboard_mutation_headers())


def test_every_route_needs_the_login(setup):
    for path in ("status", "chats", "messages", "contact", "members", "media", "result"):
        assert setup.client.get(f"/bridge/{path}").status_code == 401
    for path in ("upload", "action"):
        assert setup.client.post(f"/bridge/{path}").status_code == 401
        assert setup.client.post(f"/bridge/{path}", headers=dashboard_auth_headers()).status_code == 403


def test_status_and_heads(setup):
    setup.db.add("alice", 7, "hi")
    assert get(setup, "/bridge/status").json()["status"] == {
        "account": "me", "database": True, "window": True, "write_enabled": True}
    heads = {item["username"]: item["last_local_id"] for item in get(setup, "/bridge/chats").json()["chats"]}
    assert heads == {"alice": 7, ROOM: 0}


def test_messages_after_a_local_id_keep_full_content_and_source(setup):
    setup.db.add(ROOM, 1, "alice:\nold")
    setup.db.add(ROOM, 2, "alice:\n<msg>" + "x" * 5000 + "</msg>", kind=(57 << 32) | 49, source="<atuserlist>me</atuserlist>")
    setup.db.add(ROOM, 3, "mine", sender=1)
    rows = get(setup, "/bridge/messages", username=ROOM, db=DB, after=1).json()["messages"]
    assert [row["local_id"] for row in rows] == [2, 3]
    first, second = rows
    assert (first["type"], first["app_type"], len(first["content"])) == (49, 57, 5011)
    assert (first["sender"], first["sender_display"], first["outgoing"]) == ("alice", "Ali in group", False)
    assert first["source"] == "<atuserlist>me</atuserlist>" and second["outgoing"] is True


def test_sender_missing_from_contacts_keeps_its_username(setup):
    setup.db.add(ROOM, 1, "hi", sender=5)
    row = get(setup, "/bridge/messages", username=ROOM, db=DB).json()["messages"][0]
    assert row["sender"] == "stranger" and row["outgoing"] is False


def test_unknown_conversation_and_bad_numbers(setup):
    assert get(setup, "/bridge/messages", username="nobody", db=DB).status_code == 404
    assert get(setup, "/bridge/messages", username="alice", db=DB, after="x").json()["error"] == "invalid_after"


def test_text_goes_to_the_username_with_mention_and_quote(setup):
    assert act(setup, kind="text", username=ROOM, text="hello", mention="alice").json()["action"]["status"] == "queued"
    action = setup.bot.rpa_task_queue.get_nowait()
    assert (action.target, action.target_username, action.content) == ("Group", ROOM, "hello")
    assert action.at_user_name == "Ali in group" and action.is_chatroom
    act(setup, kind="text", username="alice", text="yes", quote="question")
    assert setup.bot.rpa_task_queue.get_nowait().quote_message == "question"


def test_shared_display_name_is_refused_before_queueing(setup):
    response = act(setup, kind="text", username="sam1", text="private")
    assert response.status_code == 409 and response.json()["error"] == "ambiguous_recipient_name"
    assert setup.bot.rpa_task_queue.empty()


def test_sending_needs_the_write_switch(setup):
    with temporary_env(WECHAT_AI_MCP_WRITE_ENABLED="false"):
        assert act(setup, kind="text", username="alice", text="x").status_code == 403
    assert setup.bot.rpa_task_queue.empty()


def test_uploaded_images_are_queued_in_order_as_one_action(setup):
    paths = [upload(setup, f"{i}.png", bytes([i + 1])).json()["path"] for i in range(3)]
    act(setup, kind="files", username="alice", paths=paths, merge=True)
    action = setup.bot.rpa_task_queue.get_nowait()
    assert action.action_type == RPAActionType.SEND_FILE
    assert action.paths == paths and action.merge_display is True


def test_only_uploads_can_be_sent(setup, tmp_path):
    other = tmp_path / "secret"
    other.write_text("x")
    for path in (str(other), str(tmp_path / "uploads" / ".." / "secret"), ""):
        assert act(setup, kind="files", username="alice", paths=[path]).json()["error"] == "not_an_upload"


def test_upload_name_cannot_leave_its_folder_and_empty_is_removed(setup, tmp_path):
    path = Path(upload(setup, "../../evil.sh").json()["path"])
    assert path.parent.parent == tmp_path / "uploads" and "/" not in path.name
    before = set((tmp_path / "uploads").iterdir())
    assert upload(setup, data=b"").json()["error"] == "empty_file"
    assert set((tmp_path / "uploads").iterdir()) == before


def test_upload_limit(setup, monkeypatch):
    monkeypatch.setattr(bridge_module, "UPLOAD_LIMIT", 3)
    assert upload(setup).status_code == 413


def test_late_acknowledgement_turns_a_failed_send_into_executed(setup):
    action_id = act(setup, kind="text", username="alice", text="hello").json()["action"]["action_id"]
    action = setup.bot.rpa_task_queue.get_nowait()
    setup.bot.rpa_service.results[action_id] = {
        "action_id": action_id, "status": "failed", "send_attempted": True, "error": "timeout"}
    found = []
    action.verifier = SimpleNamespace(check=lambda _: found[0] if found else None)
    assert get(setup, "/bridge/result", action_id=action_id).json()["action"]["status"] == "failed"
    found.append({"server_id": "55"})
    result = get(setup, "/bridge/result", action_id=action_id).json()["action"]
    assert (result["status"], result["verified"], result["server_id"]) == ("executed", True, "55")


def test_send_that_never_started_is_not_rechecked(setup):
    action_id = act(setup, kind="text", username="alice", text="hello").json()["action"]["action_id"]
    setup.bot.rpa_task_queue.get_nowait().verifier = SimpleNamespace(check=lambda _: pytest.fail("must not read"))
    setup.bot.rpa_service.results[action_id] = {"action_id": action_id, "status": "failed", "send_attempted": False}
    assert get(setup, "/bridge/result", action_id=action_id).json()["action"]["status"] == "failed"


def test_media_returns_the_file_or_says_it_is_not_downloaded(setup, tmp_path, monkeypatch):
    video = tmp_path / "v.mp4"
    video.write_bytes(b"video-bytes")
    setup.db.add("alice", 4, "<msg/>", kind=43)
    setup.bot.message_factory_service = SimpleNamespace(create_message=lambda item: SimpleNamespace(path=str(video)))
    monkeypatch.setattr(bridge_module.debug, "_resolve_dashboard_media_path", lambda db, path: Path(path))
    response = get(setup, "/bridge/media", username="alice", server_id="9004", db=DB)
    assert response.content == b"video-bytes" and response.headers["x-media-tier"] == "file"
    setup.bot.message_factory_service = SimpleNamespace(create_message=lambda item: SimpleNamespace(path=""))
    assert get(setup, "/bridge/media", username="alice", server_id="9004", db=DB).json()["error"] == "media_not_downloaded"


def test_contact_and_members_use_the_group_nickname(setup):
    assert get(setup, "/bridge/contact", username="alice", room=ROOM).json()["contact"]["shown_as"] == "Ali in group"
    assert get(setup, "/bridge/members", room=ROOM).json()["members"][0] == {
        "username": "alice", "display_name": "Ali in group"}
