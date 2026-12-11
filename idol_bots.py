# -*- coding: utf-8 -*-
"""
学マス アイドルbot（クラウド常駐版 / discord.py）

アイドルごとに1体のbotが、自分のチャンネルの中だけで会話する。
- コマンドも自動投稿もなし。チャンネルに書き込まれたらキャラの口調で返事する。
- 最初にチャンネルへ入ったときだけ挨拶する（再起動では言わない）。
- 頭脳は Gemini API（環境変数 GEMINI_API_KEY）。
- トークンはアイドルごとに環境変数から読む（personas.py の env_token）。

1つのプロセスで全員分を同時に常駐させる。
Render の無料 Web Service はポートを開かないと起動扱いにならないため、
ヘルスチェック用の小さな HTTP サーバーも一緒に立てる。
"""
import asyncio
import os
import sys
import threading
from collections import deque
from http.server import BaseHTTPRequestHandler, HTTPServer

import aiohttp
import discord

from personas import COMMON_RULES, PERSONAS

sys.stdout.reconfigure(line_buffering=True)  # Renderのログにすぐ出るように

GUILD_ID = 1580153237699432450  # サーバー（学マス）
OFFICE_CHANNEL_ID = 1580870855465111622  # 「事務所」（フォーラムチャンネル）。会話はこの中のアイドル名スレッドで行う
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-flash-latest").strip()
HISTORY_LIMIT = 20  # 会話履歴として保持する発言数


async def gemini_reply(persona_text: str, history: list[dict], api_key: str) -> str | None:
    """Gemini API で返事を生成する。失敗したら None。

    無料枠の分間上限（429）に当たることがあるため、その場合は少し待って再試行する。
    キーはアイドルごとに分けられる（GEMINI_API_KEY_<名前> があれば優先）。
    """
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{GEMINI_MODEL}:generateContent?key={api_key}"
    )
    payload = {
        "systemInstruction": {"parts": [{"text": persona_text + COMMON_RULES}]},
        "contents": history,
        "generationConfig": {"temperature": 0.9, "maxOutputTokens": 300},
    }
    for attempt in range(4):
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(url, json=payload, timeout=aiohttp.ClientTimeout(total=30)) as resp:
                    if resp.status == 429 or resp.status >= 500:
                        print(f"Gemini API 一時エラー: HTTP {resp.status}（{attempt + 1}回目）")
                        await asyncio.sleep(5 * (attempt + 1))
                        continue
                    if resp.status != 200:
                        print(f"Gemini API エラー: HTTP {resp.status} {await resp.text()}")
                        return None
                    data = await resp.json()
            parts = data["candidates"][0]["content"]["parts"]
            text = "".join(p.get("text", "") for p in parts).strip()
            return text or None
        except Exception as e:
            print(f"Gemini API 呼び出し失敗: {e}（{attempt + 1}回目）")
            await asyncio.sleep(3 * (attempt + 1))
    return None


class IdolBot(discord.Client):
    def __init__(self, conf: dict):
        intents = discord.Intents.default()
        intents.message_content = True  # Developer Portal 側でも MESSAGE CONTENT INTENT をONにすること
        super().__init__(intents=intents)
        self.conf = conf
        suffix = conf["env_token"].removeprefix("TOKEN_")
        self.api_key = os.environ.get(f"GEMINI_API_KEY_{suffix}", "").strip() or GEMINI_API_KEY
        self.channel_id: int | None = None
        self.history: deque = deque(maxlen=HISTORY_LIMIT)
        self.lock = asyncio.Lock()
        self.greeted = False

    async def on_ready(self):
        print(f"ログイン完了: {self.user}（{self.conf['name']}）")
        guild = self.get_guild(GUILD_ID)
        if guild is None:
            print(f"{self.conf['name']}: サーバーが見つかりません")
            return
        office = guild.get_channel(OFFICE_CHANNEL_ID)
        if office is None:
            print(f"{self.conf['name']}: 「事務所」チャンネルが見つかりません")
            return
        # 「事務所」の中に自分の名前のスレッドを探す（アーカイブ済みも含む）
        thread = discord.utils.get(office.threads, name=self.conf["name"])
        if thread is None:
            async for archived in office.archived_threads(limit=100):
                if archived.name == self.conf["name"]:
                    thread = archived
                    break
        created = False
        if thread is None:
            try:
                result = await office.create_thread(
                    name=self.conf["name"],
                    content=self.conf["greeting"],
                    auto_archive_duration=10080,  # 7日
                )
                thread = result.thread
                created = True
                print(f"{self.conf['name']}: 「事務所」にスレッドを作成しました")
            except discord.Forbidden:
                print(f"{self.conf['name']}: スレッド作成の権限がありません")
                return
        elif thread.archived:
            await thread.edit(archived=False)
        self.channel_id = thread.id
        # 会話履歴を直近の発言から復元し、自分の発言が無ければ初回挨拶をする
        past = [msg async for msg in thread.history(limit=HISTORY_LIMIT)]
        past.reverse()
        self.greeted = created or any(msg.author.id == self.user.id for msg in past)
        for msg in past:
            self._remember(msg)
        if not self.greeted:
            await thread.send(self.conf["greeting"])
            self.greeted = True
            print(f"{self.conf['name']}: 初回挨拶を投稿しました")

    def _remember(self, msg: discord.Message):
        if not msg.content:
            return
        if self.user is not None and msg.author.id == self.user.id:
            self.history.append({"role": "model", "parts": [{"text": msg.content}]})
        elif not msg.author.bot:
            name = msg.author.display_name
            self.history.append({"role": "user", "parts": [{"text": f"{name}：{msg.content}"}]})

    async def on_message(self, msg: discord.Message):
        if self.channel_id is None or msg.channel.id != self.channel_id:
            return
        if msg.author.bot:  # 自分も含め、bot同士では会話しない
            return
        if not msg.content.strip():
            return
        async with self.lock:
            self._remember(msg)
            async with msg.channel.typing():
                reply = await gemini_reply(self.conf["persona"], list(self.history), self.api_key)
            if reply is None:
                reply = "ごめんね、今ちょっと考えがまとまらなくて……もう一回言ってくれる？"
            sent = await msg.channel.send(reply[:1900])
            self._remember(sent)


class _HealthHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.end_headers()
        self.wfile.write(b"gakumas idol bots are running")

    def do_HEAD(self):
        # UptimeRobot (無料プラン) は HEAD で死活確認するため 200 を返す
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.end_headers()

    def log_message(self, *args):
        pass


def start_health_server():
    port = int(os.environ.get("PORT", "10000"))
    server = HTTPServer(("0.0.0.0", port), _HealthHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"ヘルスチェック用サーバー起動: port {port}")


async def main():
    if not GEMINI_API_KEY:
        print("GEMINI_API_KEY が未設定です。")
        sys.exit(1)
    clients = []
    for conf in PERSONAS:
        token = os.environ.get(conf["env_token"], "").strip()
        if token.startswith("Bot "):
            token = token[4:].strip()
        if not token:
            print(f"{conf['name']}: 環境変数 {conf['env_token']} が未設定のためスキップします")
            continue
        clients.append((conf, token))
    if not clients:
        print("起動できるbotが1体もありません。")
        sys.exit(1)
    await asyncio.gather(*(IdolBot(conf).start(token) for conf, token in clients))


if __name__ == "__main__":
    start_health_server()
    asyncio.run(main())
